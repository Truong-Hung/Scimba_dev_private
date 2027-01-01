import copy
import logging
import os
import shutil

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.data_sampler import DataSampler
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocDataResidual

# import scimba_jax
from scimba_jax.physical_models.elliptic_pde.laplacians import (
    LaplacianDirichletND,
    LaplacianResidual,
)

N_COLLOC = 11
N_BC_COLLOC = 12
N_LAYERS_ENG = [4, 4]


# Collocation count used only by the "all optimizers" sweep (`solve()`, called
# from test_projectors_all_parameters/test_projectors_last_layer_frozen/
# test_projectors_last_layer_active): kept separate from N_COLLOC (shared with
# save/load reproducibility checks that are sensitive to the exact sample
# count) so it can be shrunk without perturbing those.
# Measured (CPU, scimba.random.key(0)) at n_colloc=3, n_epochs=2, N_LAYERS=[2, 2]: the
# smallest per-optimizer parameter movement across every optimizer in
# OPTS/test_projectors_all_parameters/test_projectors_last_layer_frozen/
# test_projectors_last_layer_active was ~3e-3 (Adam) against the
# scimba.xp.allclose default threshold (rtol=1e-5) -- comfortably (>100x) clear of
# the "did it move" assertion, so 3 was kept instead of the previous 5.
def f_rhs(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def get_key_model_space_sampler(n_layers: list[int]):
    domain_x = [(-1.0, 1.0), (-1.0, 1.0)]
    dx = Square2D(domain_x, is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(dx)], bc=True)

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=n_layers, key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
    )
    model = LaplacianDirichletND(
        dx, lambda *args: f_rhs(*args), bc="weak", model_type="x"
    )

    return key, model, space, sampler


def test_projector_flatten_unflatten():
    """Test flatten/unflatten for JAX pytree."""
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler)

    # What carries arrays is traced (best_loss holds JAX arrays: children, not
    # aux_data); the sampler, the evaluator and the functions are static. By
    # leaf identity, not by position: the order is the generic flatten's.
    leaves, treedef = scimba.tree_util.tree_flatten(pinn)
    leaf_ids = {id(leaf) for leaf in leaves}
    for traced in (pinn.best_loss, pinn.key, pinn.space, pinn.optimizer):
        assert {id(leaf) for leaf in scimba.tree_util.tree_leaves(traced)} <= leaf_ids
    for static in (pinn.sampler, pinn.evaluator, pinn.losses_function):
        assert not any(leaf is static for leaf in leaves)
    restored = scimba.tree_util.tree_unflatten(treedef, leaves)

    # Static fields: the very objects. Pytree fields: rebuilt by the round
    # trip, with the same structure and the very same arrays.
    assert restored.model is pinn.model
    assert restored.sampler is pinn.sampler
    assert restored.one_loss_by_equation is pinn.one_loss_by_equation
    assert restored.evaluator is pinn.evaluator
    assert restored.losses_function is pinn.losses_function
    assert restored.grad_loss_function is pinn.grad_loss_function
    for name in ("space", "losses", "optimizer", "best_loss", "key"):
        before, after = getattr(pinn, name), getattr(restored, name)
        assert scimba.tree_util.tree_structure(
            after
        ) == scimba.tree_util.tree_structure(before)
        assert all(
            a is b
            for a, b in zip(
                scimba.tree_util.tree_leaves(after),
                scimba.tree_util.tree_leaves(before),
            )
        )


def test_projector_scimba_tree_map():
    """Test compatibility with scimba.tree_util.tree_map.

    A PRNG key is an array leaf but must not be scaled: the guard scales the
    floating leaves only, and passes the key through, untouched (a typed
    ``key<fry>`` on JAX, an int64 tensor on torch).
    """
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler)

    scaled_pinn = scimba.tree_util.tree_map(
        lambda x: (
            x * 0.9
            if isinstance(x, scimba.xp.ndarray)
            and scimba.xp.issubdtype(x.dtype, scimba.xp.floating)
            else x
        ),
        pinn,
    )

    assert isinstance(scaled_pinn, Projector)
    assert scaled_pinn.key.dtype == scimba.random.key(0).dtype
    assert scaled_pinn.key is pinn.key


def test_projector_ravel_pytree():
    """Test compatibility with ravel_pytree.

    The projector's PRNG key cannot be ravelled (``key<fry>`` has no numeric
    dtype), and the library never ravels a whole projector: it ravels the
    active part of the space, exactly as `_evaluation` does. The key stays a
    leaf of the projector, out of the parameter vector.
    """
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler)

    active, frozen = pinn.partition(pinn.space)
    params, unravel = scimba.ravel(active)
    params_scaled = params * 0.9
    new_space = pinn.combine(unravel(params_scaled), frozen)
    new_pinn = copy.copy(pinn)
    new_pinn.space = new_space

    assert isinstance(new_pinn, Projector)
    assert new_pinn.key.dtype == scimba.random.key(0).dtype
    assert new_pinn.key is pinn.key


def test_project_refuses_an_unknown_keyword():
    """An optimiser setting given to ``project`` is an error, not a no-op.

    ``project`` used to take ``**kwargs`` and read only its tqdm options, so
    ``project(..., matrix_regularization=1e-5)`` or ``n_dl=1`` (for
    ``n_dl_colloc``) ran silently with the defaults: 24 such calls were found
    in the examples. Optimiser settings belong to the ``Projector``.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler)
    with pytest.raises(TypeError, match="matrix_regularization"):
        pinn.project(key, space, 1, N_COLLOC, matrix_regularization=1e-5)
    with pytest.raises(TypeError, match="n_dl"):
        pinn.project(key, space, 1, N_COLLOC, n_dl=1)


def test_a_right_hand_side_of_the_wrong_size_is_refused():
    """``f_rhs`` of size 2 for a size-1 residual: an error, not a broadcast.

    The MSE broadcast ``(n, 1) - (n, 2)`` silently (magnetostatic_2d wrote
    ``lambda x: x * 0.0`` in 2D); only the analytic ENG gradient raised.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    label = next(iter(model.physical_residuals))
    model.physical_residuals[label].f_rhs = lambda x: x * 0.0
    pinn = Projector(model, space, sampler)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    with pytest.raises(ValueError, match="components per point"):
        pinn.evaluate_loss(space, sample_dict)


def test_projector_refuses_an_unknown_option():
    """A misspelled optimiser option is an error, not the default.

    Four examples spelled ``matrix_regularization`` wrong and ran with the
    default; eleven more passed options no class reads.
    """
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    with pytest.raises(TypeError, match="matrix_reguarization"):
        Projector(model, space, sampler, matrix_reguarization=5e-4)
    with pytest.raises(TypeError, match="learning_rate"):
        Projector(model, space, sampler, optimizer="SS-BFGS", learning_rate=1e-3)
    Projector(model, space, sampler, matrix_regularization=5e-4)
    Projector(model, space, sampler, optimizer="Adam", learning_rate=1e-3)


def test_a_projector_does_not_keep_its_space_alive():
    """The evaluator keeps the space's key, not the space.

    The evaluator lives on in the losses' lru cache and in jit caches: holding
    the space there kept every space a run built (an FWI ladder: each stage's
    preconditioners, 0.5-1 GB) until the end of the process.
    """
    import gc
    import weakref

    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    projector = Projector(model, space, sampler, optimizer="Adam")
    assert projector.evaluator.approximation is None
    alive = weakref.ref(space)
    del projector, space
    gc.collect()
    assert alive() is None


@pytest.mark.skipif(
    scimba.get_backend() != "jax",
    reason="JAX only: counts JAX compilations (weak types)",
)
def test_a_weakly_typed_parameter_compiles_the_step_once():
    """``scimba.xp.array(0.1)`` is weakly typed; the updated parameter is not.

    Without canonicalisation the step's cache key changes after the first
    epoch and ``one_step`` compiles twice (13 s / 30 s on the learned-mapping
    examples).
    """
    key, model, space, sampler = get_key_model_space_sampler([2])
    space = scimba.tree.map(
        lambda x: (
            scimba.xp.broadcast_to(scimba.xp.asarray(0.1), x.shape)
            if scimba.xp.issubdtype(x.dtype, scimba.xp.floating)
            else x
        ),
        space,
    )
    assert any(getattr(x, "weak_type", False) for x in scimba.tree.leaves(space))

    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            key, trained = Projector(model, space, sampler).project(key, space, 3, 3, 3)
            first = sum(m.startswith("Compiling jit(_scan_train)") for m in messages)
            # Training again -- the same problem, the trained space -- reuses
            # the executable: the step is no longer a closure rebuilt per call.
            trained.project(key, trained.space, 3, 3, 3)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert first == 1
    assert sum(m.startswith("Compiling jit(_scan_train)") for m in messages) == 1


@pytest.mark.parametrize("keep", [False, True])
def test_the_logarithmic_grid_can_keep_the_current_point(keep):
    """Along an ascent direction every step of the grid raises the loss.

    By default the grid still takes its best step (measured 114.6 -> 115.4);
    with ``linesearch_keep_current`` it takes ``eta = 0`` and the loss stays.
    """
    key, model, space, sampler = get_key_model_space_sampler([4])
    pinn = Projector(model, space, sampler, linesearch_keep_current=keep)
    optimizer = pinn.optimizer
    _, sample = pinn.sample_all_vars(key, 20, 20)
    active, frozen = optimizer.partition(space)
    theta, _ = scimba.ravel(active)

    def loss(th):
        return optimizer.loss_batched_on_theta_fn(th[None], frozen, sample)["total"][0]

    grad = scimba.grad(loss)(theta)
    ascent = -50.0 * grad / scimba.xp.linalg.norm(grad)
    eta, new_loss, _ = optimizer.linesearch_fn(space, grad, ascent, sample)
    if keep:
        assert eta == 0.0
        assert new_loss["total"] == loss(theta)
    else:
        assert eta > 0.0
        assert new_loss["total"] > loss(theta)


def test_projector_load_not_existing(tmp_path):
    """Test loads for non existing directory."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler)

    location = str(tmp_path) + "/"
    expected_location = os.path.abspath(location + "test/")
    if os.path.exists(expected_location):
        shutil.rmtree(expected_location)
    assert not os.path.exists(expected_location)

    with pytest.warns(UserWarning):
        n_epochs, loaded_pinn = pinn.load(
            __file__,
            postfix="postfix",
            path=location,
            folder_name="test/",
            verbose=True,
        )

    assert n_epochs == 0
    assert scimba.xp.size(loaded_pinn.losses.losses_history["total"], 0) == 0


def test_projector_save_load_non_trained(tmp_path):
    """Test saves/loads for non trained projectors."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler)

    location = str(tmp_path) + "/"
    expected_location = os.path.abspath(location + "test/")
    if os.path.exists(expected_location):
        shutil.rmtree(expected_location)
    assert not os.path.exists(expected_location)

    # assert save does not modify losses
    saved_loss = pinn.losses
    pinn.save(
        __file__, postfix="postfix", path=location, folder_name="test/", verbose=True
    )
    assert pinn.losses is saved_loss

    assert os.path.exists(expected_location)

    n_epochs, loaded_pinn = pinn.load(
        __file__,
        postfix="postfix",
        path=location,
        folder_name="test/",
        verbose=True,
    )

    assert n_epochs == 0
    assert isinstance(loaded_pinn, Projector)
    assert scimba.xp.size(loaded_pinn.losses.losses_history["total"], 0) == 0

    assert pinn.losses is saved_loss


def test_eng_grad_from_jactheta_matches_autodiff():
    """The analytic MSE gradient (J^T r) must match the autodiff gradient.

    With ``grad_from_jactheta=True`` the ENG optimizer assembles the loss
    gradient from the same per-point Jacobians used for the Gram matrix
    instead of a separate autodiff pass; for the (quadratic) MSE losses the
    two must agree to machine precision, and a full update step must produce
    the same loss and parameters as the default path.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler, grad_from_jactheta=True)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    g_auto = pinn.grad_loss_function(space, sample_dict)
    _, g_jtr = pinn.optimizer.gram_and_grad_function(space, sample_dict)
    assert g_auto.shape == g_jtr.shape
    assert scimba.xp.allclose(g_auto, g_jtr, rtol=1e-9, atol=1e-12)

    # one full update step must match the default (autodiff) path
    pinn_ref = Projector(model, space, sampler)
    loss_ref, space_ref, _ = pinn_ref.optimizer.update(space, sample_dict)
    loss_new, space_new, _ = pinn.optimizer.update(space, sample_dict)
    assert scimba.xp.allclose(loss_ref["total"], loss_new["total"], rtol=1e-8)
    params_ref, _ = scimba.ravel(space_ref)
    params_new, _ = scimba.ravel(space_new)
    assert scimba.xp.allclose(params_ref, params_new, rtol=1e-6, atol=1e-10)


def test_eng_grad_from_jactheta_scalar_rhs():
    """A scalar ``f_rhs`` (``(N,)``) against an ``(N, 1)`` residual.

    The loss normalises both sides to ``(N, size)`` (issue #470); the analytic
    gradient subtracted them raw, so ``(N, 1) - (N,)`` broadcast to ``(N, N)``
    and crashed the ENG step of ``bi_material_electrostatic_2d``. The rhs
    varies in space, so a wrong broadcast could not pass by accident.
    """
    key, _, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    model = LaplacianDirichletND(
        domain, lambda *args: f_rhs(*args)[0], bc="weak", model_type="x"
    )
    pinn = Projector(model, space, sampler, grad_from_jactheta=True)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    g_auto = pinn.grad_loss_function(space, sample_dict)
    _, g_jtr = pinn.optimizer.gram_and_grad_function(space, sample_dict)
    assert scimba.xp.allclose(g_auto, g_jtr, rtol=1e-9, atol=1e-12)


class _ShiftedLaplacianResidual(LaplacianResidual):
    """``-laplacian(rho) + shift``, ``shift`` pre-computed from the network."""

    def construct_residual(self, *vars, precomputed=None):
        shift = (precomputed or {}).get("shift", 0.0)
        return super().construct_residual(*vars) + shift


class _ShiftedLaplacian(LaplacianDirichletND):
    """A model whose residual VALUE reads its pre-computation."""

    def __init__(self, domain, f):
        super().__init__(domain, f, bc="weak", model_type="x")
        label = self.main_domain.get_label()
        self.physical_residuals[label] = _ShiftedLaplacianResidual(
            domain, f, model_type="x"
        )

    def pre_computation_without_diff(self, field, samples=None):
        points = samples[self.main_domain.get_label()][0]
        values = field.create_variables()[0].vmap_on_physical_variables()(field, points)
        return {"shift": 3.0 + scimba.xp.mean(values)}


def test_eng_grad_from_jactheta_sees_the_pre_computation():
    """The analytic gradient reads the same pre-computed values as the loss.

    It is built on the residual VALUE; without the pre-computed values the
    residual falls back on its defaults (here ``shift = 0``) and the gradient
    is wrong -- measured 1.4e-4 relative on the Grad-Shafranov PINN, whose
    default ``psi_axis`` is -1.
    """
    key, _, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    model = _ShiftedLaplacian(domain, lambda *args: f_rhs(*args))
    pinn = Projector(model, space, sampler, grad_from_jactheta=True)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    g_auto = pinn.grad_loss_function(space, sample_dict)
    _, g_jtr = pinn.optimizer.gram_and_grad_function(space, sample_dict)
    assert scimba.xp.allclose(g_auto, g_jtr, rtol=1e-9, atol=1e-12)


def test_anagram_residual_sees_the_pre_computation():
    """ANaGRAM's direction is built on the residual VALUES: with the loss's
    pre-computed values, not the residual's defaults.

    The shifted model's interior residual is the plain one plus the
    pre-computed shift; its boundary rows are the plain ones.
    """
    key, plain_model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    shifted_model = _ShiftedLaplacian(domain, lambda *args: f_rhs(*args))
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    plain = Projector(plain_model, space, sampler, optimizer="ANaGRAM").optimizer
    shifted = Projector(shifted_model, space, sampler, optimizer="ANaGRAM").optimizer
    r_plain = plain._functional_gradient(space, sample_dict)
    r_shifted = shifted._functional_gradient(space, sample_dict)
    shift = shifted_model.pre_computation_without_diff(space, sample_dict)["shift"]
    n_interior = sample_dict[shifted_model.main_domain.get_label()][0].shape[0]
    labels = list(shifted_model.physical_residuals)
    interior_first = labels[0] == shifted_model.main_domain.get_label()
    interior = slice(0, n_interior) if interior_first else slice(-n_interior, None)
    # The rows are loss-scaled: sqrt(w / N) with the default weight 1.
    scaled_shift = shift / scimba.xp.sqrt(n_interior)
    difference = r_shifted - r_plain
    assert scimba.xp.allclose(
        difference[interior], scaled_shift, rtol=1e-12, atol=1e-14
    )
    assert scimba.xp.sum(scimba.xp.abs(difference)) == pytest.approx(
        float(scimba.xp.abs(scaled_shift)) * n_interior, rel=1e-12
    )


def test_eng_grad_from_jactheta_is_on_by_default_for_mse_only():
    """``"auto"``: the analytic gradient is exact for MSE, and only for MSE."""
    from scimba_jax.nonlinear_approximation.optimizers.losses import ScimbaMAE

    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    assert Projector(model, space, sampler).optimizer.grad_from_jactheta
    losses = {label: (ScimbaMAE(),) for label in model.physical_residuals}
    assert not Projector(
        model, space, sampler, losses=losses
    ).optimizer.grad_from_jactheta
    assert not Projector(
        model, space, sampler, grad_from_jactheta=False
    ).optimizer.grad_from_jactheta


def test_eng_gram_solvers_match():
    """The three Gram solvers must produce the same natural gradient.

    The regularized Gram matrix is SPD, so ``cholesky``, ``lu`` and ``qr``
    solve the same well-posed system: the preconditioned gradients must
    agree up to solver round-off.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    grads = {}
    for solver in ["cholesky", "lu", "qr"]:
        pinn = Projector(model, space, sampler, gram_solver=solver)
        cur_grad = pinn.grad_loss_function(space, sample_dict)
        grads[solver], _ = pinn.optimizer.preconditioned_grad(
            space, cur_grad, sample_dict
        )

    ref = grads["qr"]
    scale = scimba.xp.linalg.norm(ref)
    assert scimba.xp.linalg.norm(grads["cholesky"] - ref) / scale < 1e-6
    assert scimba.xp.linalg.norm(grads["lu"] - ref) / scale < 1e-6


@pytest.mark.parametrize("assembly", ["gemm", "symmetric"])
def test_eng_gram_assembly_is_the_formula(assembly):
    """The Gram is ``sum_labels (1/N) sum_i w_i J_i^T J_i + eps I``."""
    from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
        _residual_jacobians,
    )

    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    opt = Projector(model, space, sampler, gram_assembly=assembly).optimizer
    gram = opt.gram_matrix_function(space, sample_dict)

    reference = opt.matrix_regularization * scimba.xp.eye(opt.n_theta)
    for key_, _, _, _, jac, n_colloc in _residual_jacobians(
        opt.evaluator, space, sample_dict, opt.partition, opt.combine, {}
    ):
        weights = opt.losses.get_weights(key_)
        for i in range(jac.shape[1]):
            reference += weights[i] / n_colloc * jac[:, i, :].T @ jac[:, i, :]
    scale = scimba.xp.linalg.norm(reference)
    assert scimba.xp.linalg.norm(gram - reference) / scale < 1e-12


@pytest.mark.parametrize("blocks", [1, 2, 3])
def test_eng_gram_assembly_symmetric_is_the_gemm(blocks):
    """The upper-triangle blocks and their transposes ARE ``A^T A``."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    gemm = Projector(model, space, sampler, gram_assembly="gemm")
    symmetric = Projector(
        model, space, sampler, gram_assembly="symmetric", gram_blocks=blocks
    )
    gram_gemm = gemm.optimizer.gram_matrix_function(space, sample_dict)
    gram_sym = symmetric.optimizer.gram_matrix_function(space, sample_dict)
    # Same dot products in another order: 9e-16 apart at |G| = 30 (measured).
    assert scimba.xp.max(scimba.xp.abs(gram_sym - gram_gemm)) <= 1e-13 * scimba.xp.max(
        scimba.xp.abs(gram_gemm)
    )
    assert scimba.xp.allclose(gram_sym, gram_sym.T)


def test_eng_matrix_regularization_scaling_default_and_invalid():
    """``matrix_regularization_scaling`` defaults to ``"identity"`` and is validated."""
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    default = Projector(model, space, sampler).optimizer
    assert default.matrix_regularization_scaling == "identity"
    for scaling in ("identity", "relative", "diag"):
        opt = Projector(
            model, space, sampler, matrix_regularization_scaling=scaling
        ).optimizer
        assert opt.matrix_regularization_scaling == scaling
    with pytest.raises(AssertionError):
        Projector(model, space, sampler, matrix_regularization_scaling="nope")


@pytest.mark.parametrize("scaling", ["identity", "relative", "diag"])
def test_eng_matrix_regularization_scaling_damping(scaling):
    """The damping added to the Gram follows ``matrix_regularization_scaling``.

    ``identity``: ``eps * I``; ``relative``: ``eps * max(diag G) * I``;
    ``diag``: ``eps * diag(G)`` with the diagonal floored at
    ``_DAMPING_FLOOR * max(diag G)``.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    eps = 1e-2
    opt = Projector(
        model,
        space,
        sampler,
        matrix_regularization=eps,
        matrix_regularization_scaling=scaling,
    ).optimizer

    def expected_damping(gram):
        diag = scimba.xp.diagonal(gram)
        eye = scimba.xp.eye(gram.shape[0])
        if scaling == "identity":
            return eps * eye
        if scaling == "relative":
            return eps * scimba.xp.max(diag) * eye
        floored = scimba.xp.maximum(diag, opt._DAMPING_FLOOR * scimba.xp.max(diag))
        return eps * scimba.xp.diag(floored)

    # a zero diagonal entry (a parameter the residual does not see) is floored
    gram = scimba.xp.array([[4.0, 1.0], [1.0, 0.0]])
    assert scimba.xp.allclose(
        opt._regularised_gram(gram) - gram, expected_damping(gram)
    )

    # the assembled Gram gets the same damping
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    opt0 = Projector(
        model,
        space,
        sampler,
        matrix_regularization=0.0,
        matrix_regularization_scaling=scaling,
    ).optimizer
    gram0 = opt0.gram_matrix_function(space, sample_dict)
    damped = opt.gram_matrix_function(space, sample_dict)
    assert scimba.xp.allclose(
        damped - gram0, expected_damping(gram0), rtol=1e-10, atol=1e-16
    )


def test_eng_adaptive_matrix_regularization_requires_armijo_or_strong_wolfe():
    """Adaptive regularization needs a linesearch with a step-acceptance signal.

    Armijo and strong-Wolfe both report one (backtracking / zoom count and
    whether the loss decreased); the logarithmic-grid linesearch does not,
    so construction should fail fast instead of silently no-op'ing.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    with pytest.warns(UserWarning):
        Projector(
            model,
            space,
            sampler,
            linesearch="logarithmic_grid",
            adaptive_matrix_regularization=True,
        )

    # both of these should construct without raising
    Projector(
        model,
        space,
        sampler,
        linesearch="armijo",
        adaptive_matrix_regularization=True,
    )
    Projector(
        model,
        space,
        sampler,
        linesearch="strong-wolfe",
        adaptive_matrix_regularization=True,
    )


def test_eng_adaptive_matrix_regularization_update_formula():
    """The Levenberg-Marquardt-style update matches its documented formula.

    Stubs out ``linesearch_with_diagnostics_fn`` to return controlled
    ``(nbsteps, loss_has_decreased)`` diagnostics, so the multiplicative
    update on ``matrix_regularization`` -- decrease on a fast success,
    increase on failure, unchanged on a slow success, clamped at the floor
    -- can be checked exactly instead of relying on real training dynamics.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    def make_stub(nbsteps, loss_has_decreased):
        def stub(space, cur_loss, cur_grad, search_direction, sample_dict):
            return (
                scimba.xp.array(1.0),
                cur_loss,
                space,
                scimba.xp.array(nbsteps),
                scimba.xp.array(loss_has_decreased),
            )

        return stub

    # fast success (nbsteps <= 1): regularization shrinks
    pinn = Projector(
        model,
        space,
        sampler,
        linesearch="armijo",
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-2,
        adaptive_matrix_regularization_decrease=0.5,
    )
    opt = pinn.optimizer
    opt.linesearch_with_diagnostics_fn = make_stub(0, True)
    _, _, new_opt = opt.update_with_adaptive_matrix_regularization(space, sample_dict)
    assert scimba.xp.allclose(new_opt.matrix_regularization, 5e-3)

    # slow success (nbsteps > 1): regularization is unchanged
    opt.linesearch_with_diagnostics_fn = make_stub(3, True)
    _, _, new_opt = opt.update_with_adaptive_matrix_regularization(space, sample_dict)
    assert scimba.xp.allclose(new_opt.matrix_regularization, 1e-2)

    # failure (loss did not decrease): regularization grows
    pinn = Projector(
        model,
        space,
        sampler,
        linesearch="armijo",
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-2,
        adaptive_matrix_regularization_increase=10.0,
    )
    opt = pinn.optimizer
    opt.linesearch_with_diagnostics_fn = make_stub(5, False)
    _, _, new_opt = opt.update_with_adaptive_matrix_regularization(space, sample_dict)
    assert scimba.xp.allclose(new_opt.matrix_regularization, 1e-1)

    # floor: shrinkage is clamped at adaptive_matrix_regularization_min
    pinn = Projector(
        model,
        space,
        sampler,
        linesearch="armijo",
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-2,
        adaptive_matrix_regularization_decrease=0.5,
        adaptive_matrix_regularization_min=8e-3,
    )
    opt = pinn.optimizer
    opt.linesearch_with_diagnostics_fn = make_stub(0, True)
    _, _, new_opt = opt.update_with_adaptive_matrix_regularization(space, sample_dict)
    assert scimba.xp.allclose(new_opt.matrix_regularization, 8e-3)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX only: counts JAX traces")
def test_eng_adaptive_matrix_regularization_pytree_and_no_retrace():
    """Adaptive regularization survives a pytree round-trip and avoids retraces.

    ``matrix_regularization`` must be a traced leaf (not aux_data): since it
    changes every epoch, keeping it as aux_data would make the epoch-level
    ``scimba.jit`` retrace on every call.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(
        model,
        space,
        sampler,
        linesearch="armijo",
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-2,
    )

    children, aux_data = pinn.optimizer.tree_flatten()
    restored = pinn.optimizer.__class__.tree_unflatten(aux_data, children)
    assert scimba.xp.allclose(
        restored.matrix_regularization, pinn.optimizer.matrix_regularization
    )
    assert restored.adaptive_matrix_regularization
    assert (
        restored.initial_matrix_regularization
        == pinn.optimizer.initial_matrix_regularization
    )

    trace_count = [0]

    def one_step(space, key, optimizer):
        trace_count[0] += 1
        key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
        new_loss, new_space, optimizer = optimizer.update(space, sample_dict)
        return new_loss, new_space, key, optimizer

    one_step_jit = scimba.jit(one_step)

    new_space, new_opt = space, pinn.optimizer
    regs = [float(new_opt.matrix_regularization)]
    for _ in range(6):
        _, new_space, key, new_opt = one_step_jit(new_space, key, new_opt)
        regs.append(float(new_opt.matrix_regularization))

    assert trace_count[0] == 1, "matrix_regularization as a leaf must not retrace"
    assert all(r >= pinn.optimizer.adaptive_matrix_regularization_min for r in regs)


def test_eng_reset_matrix_regularization():
    """``reset_matrix_regularization`` restores the construction-time value."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(
        model,
        space,
        sampler,
        linesearch="armijo",
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-2,
    )
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    opt = pinn.optimizer
    for _ in range(5):
        _, _, opt = opt.update(space, sample_dict)

    reset_opt = opt.reset_matrix_regularization()
    assert scimba.xp.allclose(reset_opt.matrix_regularization, 1e-2)


def test_eng_optimizer_construction_inside_scan():
    """Building an ENGOptimizer inside a traced `scimba.lax.scan` must not fail.

    Regression test: ``DiscretePINN.solve`` builds a fresh ``Projector`` (hence
    a fresh ``ENGOptimizer``) at every time step, inside the body of a
    ``scimba.lax.scan`` time loop. Any ``float(...)`` call on a value built
    during ``ENGOptimizer.__init__`` (e.g. ``matrix_regularization``) raises
    ``scimba.errors.ConcretizationTypeError`` under trace, even when the value
    is only ever a compile-time constant such as the default
    ``matrix_regularization=1e-6`` -- a plain ``scimba.xp.asarray`` of a python
    literal is still an abstract tracer while a function is being traced.
    """
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)

    def scan_body(carry, _):
        key = carry
        pinn = Projector(model, space, sampler)
        key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
        new_loss, _, _ = pinn.optimizer.update(space, sample_dict)
        return key, new_loss["total"]

    key = scimba.random.key(1)
    _, losses = scimba.lax.scan(scan_body, key, None, length=3)
    assert scimba.xp.all(scimba.xp.isfinite(losses))


def test_eng_adaptive_matrix_regularization_construction_inside_scan():
    """Same as above, but with adaptive regularization enabled.

    Exercises the exact line that raised the ``ConcretizationTypeError``
    (``self.initial_matrix_regularization = float(self.matrix_regularization)``
    before the fix), and checks that ``matrix_regularization`` can still be
    carried across scan iterations afterwards.
    """
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)

    def scan_body(carry, _):
        reg, key = carry
        pinn = Projector(
            model,
            space,
            sampler,
            linesearch="armijo",
            adaptive_matrix_regularization=True,
            matrix_regularization=reg,
        )
        key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
        _, _, opt = pinn.optimizer.update(space, sample_dict)
        return (opt.matrix_regularization, key), opt.matrix_regularization

    key = scimba.random.key(1)
    (final_reg, _), reg_history = scimba.lax.scan(
        scan_body, (scimba.xp.asarray(1e-2), key), None, length=3
    )
    assert scimba.xp.isfinite(final_reg)
    assert reg_history.shape == (3,)


# ── resample=False: one sample for the whole training ───────────────────────

N_EPOCHS_FIXED = 6


def _adam_projector():
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    return key, Projector(model, space, sampler, optimizer="Adam"), space


def _history(projector):
    return scimba.xp.asarray(projector.losses.losses_history["total"])


def test_fixed_sample_is_drawn_once_and_kept_across_chunks():
    """``resample=False`` trains on the sample drawn before the first epoch.

    Oracle: the same Adam updates applied by hand to that one sample, drawn
    with the projector's own sampling function. ``scan_chunk=2`` splits the 6
    epochs in 3 compiled calls, so the sample must survive chunk boundaries.
    The returned key must have advanced by exactly that one draw.
    """
    key, pinn, space = _adam_projector()
    new_key, trained = pinn.project(
        key,
        space,
        N_EPOCHS_FIXED,
        N_COLLOC,
        N_BC_COLLOC,
        scan_chunk=2,
        resample=False,
    )

    key_after_draw, sample = pinn.build_sample_func(N_COLLOC, N_BC_COLLOC)(key)
    step = scimba.jit(lambda opt, sp, s: opt.update(sp, s))
    optimizer, current, expected = pinn.optimizer, space, []
    for _ in range(N_EPOCHS_FIXED):
        loss, current, optimizer = step(optimizer, current, sample)
        expected.append(loss["total"])

    assert scimba.xp.array_equal(new_key, key_after_draw)
    assert scimba.xp.allclose(_history(trained), scimba.xp.stack(expected), rtol=1e-6)


def test_resampling_stays_the_default():
    """No argument and ``resample=True`` are the same training; ``False`` is not."""
    key, pinn, space = _adam_projector()
    runs = {}
    for name, kwargs in [
        ("default", {}),
        ("true", {"resample": True}),
        ("false", {"resample": False}),
    ]:
        _, trained = pinn.project(
            key, space, N_EPOCHS_FIXED, N_COLLOC, N_BC_COLLOC, **kwargs
        )
        runs[name] = _history(trained)
    assert scimba.xp.array_equal(runs["default"], runs["true"])
    assert not scimba.xp.allclose(runs["default"], runs["false"])


def test_project_scan_takes_the_same_fixed_sample():
    """``project_scan(resample=False)`` and ``project(resample=False)`` agree."""
    key, pinn, space = _adam_projector()
    _, by_chunks = pinn.project(
        key, space, N_EPOCHS_FIXED, N_COLLOC, N_BC_COLLOC, resample=False
    )
    _, by_scan = pinn.project_scan(
        key, space, N_EPOCHS_FIXED, N_COLLOC, N_BC_COLLOC, resample=False
    )
    assert scimba.xp.allclose(_history(by_chunks), _history(by_scan), rtol=1e-6)


# ── ENG line searches: options from [Bensaid Poette Turpault 2024] ──────────


def _eng(**kwargs):
    """An ENG projector, its space and one sample."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    return Projector(model, space, sampler, **kwargs), space, sample_dict


def _search_inputs(pinn, space, sample_dict):
    """``(cur_loss, cur_grad)`` at ``space``, as ENG's update computes them."""
    opt = pinn.optimizer
    return opt.losses_function(space, sample_dict), opt.grad_loss_function(
        space, sample_dict
    )


def _theta(space):
    return scimba.ravel(space)[0]


def test_keep_current_is_the_armijo_default():
    """Armijo defaults to keeping the point; the other searches accept the default."""
    armijo, _, _ = _eng(linesearch="armijo")
    assert armijo.optimizer.linesearch_on_failure == "keep_current"
    historical, _, _ = _eng(linesearch="armijo", linesearch_on_failure="learning_rate")
    assert historical.optimizer.linesearch_on_failure == "learning_rate"
    _eng(linesearch="strong-wolfe")  # must not raise


def test_classical_eng_gains_no_leaf():
    """Without the warm start, the optimizer's pytree is what it was."""
    classical, _, _ = _eng(linesearch="armijo")
    warm, _, _ = _eng(linesearch="armijo", linesearch_warm_start=True)
    assert classical.optimizer.linesearch_eta is None
    assert (
        len(scimba.tree_util.tree_leaves(warm.optimizer))
        == len(scimba.tree_util.tree_leaves(classical.optimizer)) + 1
    )


@pytest.mark.parametrize("mode", ["learning_rate", "keep_current"])
def test_armijo_on_an_ascent_direction(mode):
    """No trial passes along ``+grad``: the fallback decides what happens.

    ``"learning_rate"`` takes a step of relative length 0.02 anyway,
    ``eta = 0.02 (1 + |theta|) / |direction|``, and the loss rises;
    ``"keep_current"`` keeps the current point.
    """
    pinn, space, sample_dict = _eng(linesearch="armijo", linesearch_on_failure=mode)
    cur_loss, cur_grad = _search_inputs(pinn, space, sample_dict)
    eta, new_loss, new_space, _, decreased = (
        pinn.optimizer.linesearch_with_diagnostics_fn(
            space, cur_loss, cur_grad, -cur_grad, sample_dict
        )
    )
    assert not bool(decreased)
    if mode == "learning_rate":
        assert float(eta) == pytest.approx(_fallback_step(space, -cur_grad))
        assert float(new_loss["total"]) > float(cur_loss["total"])
    else:
        assert float(eta) == 0.0
        assert scimba.xp.array_equal(_theta(new_space), _theta(space))
        assert float(new_loss["total"]) == float(cur_loss["total"])


def _fallback_step(space, direction):
    """The ``"learning_rate"`` fallback: a step of relative length 0.02."""
    norm = scimba.xp.linalg.norm
    return 0.02 * (1.0 + float(norm(_theta(space)))) / float(norm(direction))


@pytest.mark.parametrize("mode", ["learning_rate", "keep_current"])
def test_armijo_step_accepted_at_the_last_trial(mode):
    """With ``nb_max_steps=0`` the first trial is also the last one.

    A short step along ``-grad`` passes Armijo at ``eta = 1``. The historical
    fallback still counts it as a failure (``nbsteps >= nb_max_steps``) and
    replaces it by its relative step; ``"keep_current"`` keeps it.
    """
    pinn, space, sample_dict = _eng(
        linesearch="armijo", nb_max_steps=0, linesearch_on_failure=mode
    )
    cur_loss, cur_grad = _search_inputs(pinn, space, sample_dict)
    eta, _, _, _, decreased = pinn.optimizer.linesearch_with_diagnostics_fn(
        space, cur_loss, cur_grad, 1e-3 * cur_grad, sample_dict
    )
    expected = (
        _fallback_step(space, 1e-3 * cur_grad) if mode == "learning_rate" else 1.0
    )
    assert float(eta) == pytest.approx(expected)
    assert bool(decreased)


@pytest.mark.parametrize("linesearch", ["armijo", "strong-wolfe"])
def test_warm_start_is_where_the_search_starts(linesearch):
    """A short step along ``-grad`` passes at the first trial, whatever it is.

    So the search returns its starting step exactly: 0.25 when it is given
    0.25, 1 without the argument (the historical start).
    """
    pinn, space, sample_dict = _eng(linesearch=linesearch)
    cur_loss, cur_grad = _search_inputs(pinn, space, sample_dict)
    search = pinn.optimizer.linesearch_with_diagnostics_fn
    direction = 1e-3 * cur_grad
    start = scimba.xp.asarray(0.25, dtype=cur_grad.dtype)
    warm = search(space, cur_loss, cur_grad, direction, sample_dict, start)
    cold = search(space, cur_loss, cur_grad, direction, sample_dict)
    assert float(warm[0]) == 0.25
    assert float(cold[0]) == 1.0


def test_warm_start_remembers_the_accepted_step():
    """After an update, the next search starts at ``min(2 eta, 1)``."""
    pinn, space, sample_dict = _eng(linesearch="armijo", linesearch_warm_start=True)
    opt = pinn.optimizer
    assert float(opt._linesearch_start()) == 1.0
    _, new_space, new_opt = opt.update(space, sample_dict)
    eta = float(new_opt.linesearch_eta)
    # the step taken is eta times ENG's direction, and eta is a power of 1/2
    assert 0.0 < eta <= 1.0
    assert scimba.xp.log2(eta) == scimba.xp.round(scimba.xp.log2(eta))
    assert float(new_opt._linesearch_start()) == pytest.approx(min(2.0 * eta, 1.0))


def test_warm_start_keeps_the_adaptive_regularization_working():
    """With the warm start, "the Gram is trusted" is read on the step, not on trials.

    The stub reports 5 backtracking steps but an accepted step of 0.5: from a
    warm start that is still half the natural-gradient step, so the
    regularization shrinks. At 0.25 it stays. ``matrix_regularization`` and
    its initial value must still be the last two leaves, and the accepted step
    must be stored. The rule is ``"nbsteps"``, the one that reads "trusted";
    the default ``"gated"`` reads the trial count and leaves it at 5 steps.
    """
    pinn, space, sample_dict = _eng(
        linesearch="armijo",
        linesearch_warm_start=True,
        adaptive_matrix_regularization=True,
        adaptive_matrix_regularization_rule="nbsteps",
        matrix_regularization=1e-2,
        adaptive_matrix_regularization_decrease=0.5,
    )

    def make_stub(eta):
        def stub(space, cur_loss, cur_grad, direction, sample_dict, eta_start):
            return (
                scimba.xp.array(eta),
                cur_loss,
                space,
                scimba.xp.array(5),
                scimba.xp.array(True),
            )

        return stub

    opt = pinn.optimizer
    for eta, expected in [(0.5, 5e-3), (0.25, 1e-2)]:
        opt.linesearch_with_diagnostics_fn = make_stub(eta)
        _, _, new_opt = opt.update_with_adaptive_matrix_regularization(
            space, sample_dict
        )
        assert scimba.xp.allclose(new_opt.matrix_regularization, expected)
        assert float(new_opt.linesearch_eta) == eta
        leaves = scimba.tree_util.tree_leaves(new_opt)
        assert scimba.xp.allclose(leaves[-2], expected)
        assert scimba.xp.allclose(leaves[-1], 1e-2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"linesearch": "strong-wolfe", "linesearch_warm_start": True},
        {
            "linesearch": "armijo",
            "linesearch_warm_start": True,
            "linesearch_on_failure": "keep_current",
            "adaptive_matrix_regularization": True,
        },
        {
            "linesearch": "strong-wolfe",
            "linesearch_warm_start": True,
            "linesearch_max_step": 2.0,
            "adaptive_matrix_regularization": True,
        },
    ],
)
def test_line_search_options_train_under_scan(kwargs):
    """Every combination traces, trains and keeps a finite loss."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    pinn = Projector(model, space, sampler, **kwargs)
    _, trained = pinn.project(key, space, 4, N_COLLOC, N_BC_COLLOC, scan_chunk=2)
    assert scimba.xp.all(
        scimba.xp.isfinite(scimba.xp.asarray(trained.losses.losses_history["total"]))
    )


def test_line_search_options_are_refused_where_they_do_nothing():
    """The warm start needs a search that starts somewhere; the fallback, Armijo."""
    with pytest.raises(AssertionError):
        _eng(linesearch="logarithmic_grid", linesearch_warm_start=True)
    with pytest.raises(AssertionError):
        _eng(linesearch="strong-wolfe", linesearch_on_failure="keep_current")


def test_eng_gram_weights_separate_the_metric_from_the_loss():
    """``gram_weights``: a label weighs in the Gram and not in the loss, or the reverse.

    On the Laplacian model of the other ENG tests (an interior and a boundary
    label): with loss weights ``(1, 0)`` and ``gram_weights`` ``(0, 3)`` the Gram
    is the one of the boundary alone at weight 3 (checked against loss weights
    ``(0, 3)`` and no knob), and it differs from the Gram of the loss weights.
    """
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
    a, b = list(model.physical_residuals)[:2]

    def gram(weights, gram_weights):
        sizes = {k: model.physical_residuals[k].size for k in model.physical_residuals}
        pinn = Projector(
            model,
            space,
            sampler,
            weights={k: [weights.get(k, 1.0)] * sizes[k] for k in sizes},
            gram_weights=(
                None
                if gram_weights is None
                else {k: (gram_weights.get(k, 1.0),) * sizes[k] for k in sizes}
            ),
        )
        return pinn.optimizer.gram_matrix_function(space, sample_dict)

    with_knob = gram({a: 1.0, b: 0.0}, {a: 0.0, b: 3.0})
    reference = gram({a: 0.0, b: 3.0}, None)
    assert scimba.xp.allclose(with_knob, reference, rtol=1e-12, atol=1e-14)
    assert not scimba.xp.allclose(with_knob, gram({a: 1.0, b: 0.0}, None))
    with pytest.raises(ValueError):
        Projector(
            model, space, sampler, gram_weights={a: (1.0,)}, grad_from_jactheta=True
        )


def test_a_projector_built_alike_compiles_nothing():
    """A new ``Projector`` on the same model and space, with a sampler built
    again identically, reuses the training of the first one: its losses,
    evaluator and samplers compare by value (notes/projectors.md)."""
    key, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)

    def train(sampler):
        _, trained = Projector(model, space, sampler).project(key, space, 2, 8, 8)
        return trained.losses.losses_history["total"]

    first = train(sampler)
    again = []
    count = scimba.count_compilations(
        lambda: again.append(train(TensorizedSampler([DomainSampler(domain)])))
    )
    assert count == 0
    assert scimba.xp.array_equal(first, again[0])


def test_other_weights_are_another_loss():
    """The value equality of the loss covers its weights: no shared function."""
    _, model, space, sampler = get_key_model_space_sampler(N_LAYERS_ENG)
    labels = {**model.physical_residuals}

    def built(w):
        weights = {k: [w] * labels[k].size for k in labels}
        return Projector(model, space, sampler, weights=weights)

    one, two = built(1.0), built(2.0)
    assert one.losses_function is built(1.0).losses_function
    assert one.losses_function is not two.losses_function
    _, sample = sampler.sample(scimba.random.key(0), N_COLLOC, N_BC_COLLOC)
    assert scimba.xp.allclose(
        two.evaluate_loss(space, sample), 2 * one.evaluate_loss(space, sample)
    )


def _data_fit(x):
    """A projector fitting ``sin(3 x)`` at the points ``x``, built from scratch."""
    data = (x, scimba.xp.sin(3 * x))
    model = AbstractPhysicalModel(time_domain=(0.0, 1.0))
    model.add_data_residual(
        "data", CollocDataResidual(1, "x", data=data, batchable_args=True)
    )
    sampler = TensorizedSampler(
        [UniformParametricSampler([(0.0, 1.0)])],
        model_type="x",
        bc=False,
        ic=False,
        domain_vars=[],
        data_samplers={"data": DataSampler(data)},
    )
    network = MLP(in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    space = ApproximationSpace({"x": 1}, [(network, "scalar", None)], model_type="x")
    return Projector(model, space, sampler, optimizer="Adam")


@pytest.mark.parametrize("resample", [False, True])
def test_new_data_of_the_same_size_compiles_nothing(resample):
    """The data of a ``DataSampler`` are traced leaves, not constants.

    Trained after the data ``a``, the projector on ``b`` compiles nothing, and
    trains on ``b``: its best loss is the loss of its space on ``b``.
    """
    rng = np.random.default_rng(0)
    xa, xb = (scimba.xp.asarray(rng.uniform(-1.0, 1.0, (16, 1))) for _ in "ab")

    def train(projector):
        _, trained = projector.project(
            scimba.random.key(0), projector.space, 3, 0, 0, 0, 16, resample=resample
        )
        return trained

    train(_data_fit(xa))
    projector = _data_fit(xb)
    out = []
    count = scimba.count_compilations(lambda: out.append(train(projector)))
    assert count == 0
    _, sample = projector.sample_all_vars(scimba.random.key(0), 0, 0, 0, 16)
    best = scimba.xp.min(out[0].losses.losses_history["total"])
    assert scimba.xp.allclose(best, projector.evaluate_loss(out[0].space, sample))
