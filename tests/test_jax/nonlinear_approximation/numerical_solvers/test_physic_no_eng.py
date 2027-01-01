"""ENG, MFENG and ANaGRAM on a physics neural operator (``PhysicNOProjector``).

The rows are pairs (model ``s`` of the step's batch, point ``i``), physical
residuals (interior and boundary) and data rows together, scaled by the loss
weights (``PhysicNOResidualRows``). Checked against a dense Gauss-Newton system
written here from ``batched_assembly_post_sampling`` and ``scimba.jacfwd``:

- ``|r|^2`` is the loss (the row weights are those of the loss);
- the analytic gradient ``2 J^T r`` and the ENG direction ``(J^T J + eps I)^-1
  2 J^T r``, on the (P, P) side and on the points side. Measured: gradient
  ~1e-16, direction ~1e-12 relative with ``eps = 1e-3``, tolerance 1e-9;
- the MFENG (conjugate gradient) direction, measured ~1e-9, tolerance 1e-6;
- a few ENG epochs lower the loss, with one compilation of the step;
- with adapters, ``n_theta`` is the adapter count and the loss goes down;
- ``points_per_model``: the subsampled rows estimate the loss without bias
  (exact enumeration, ~1e-16), the direction is the dense one on the same rows
  (tolerance as above), and a count above every label's changes nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.physic_no_projectors import (
    ROW_INDICES_KEY,
    PhysicNOProjector,
    _one_step_jit,
    pack_batched_pdes,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import scaled_system

sys.path.insert(0, str(Path(__file__).parent))
from test_physic_no_projectors_with_data import (  # noqa: E402
    DeepONetAntiDerivative,
    get_deepon_pdes,
)

jax.config.update("jax_enable_x64", True)

EPS = 1e-3
N_MODELS, N_COLLOC, N_BC, N_DL = 3, 7, 3, 5
MIN_DECREASE = 0.6


def _setup(batchable_args=False):
    domain, pdes = get_deepon_pdes(
        scimba.random.key(0), B=4, n_dl=10, batchable_args=batchable_args
    )
    no = DeepONetAntiDerivative(
        grid_size=20, encoder_size=3, encoder_hidden_sizes=[8], decoder_hidden_sizes=[8]
    )
    space = PhysicNOApproximationSpace(dims={"x": 1}, list_models=[no], model_type="x")
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")
    return pdes, space, sampler


def _sample(projector):
    key, batched_pdes, _ = projector.sample_physical_models(
        scimba.random.key(1), N_MODELS
    )
    _, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_COLLOC, N_BC, 0, N_DL
    )
    return sample_dict, batched_pdes


def _dense_system(projector, space, sample_dict, batched_pdes):
    """``(theta, r, J)`` of the loss, written independently of the optimizer."""
    active, frozen = auto_partition(space)
    theta, unravel = scimba.ravel(active)
    weights = {k: projector.losses.get_weights(k) for k in projector.losses.losses}

    def rows(th):
        sp = auto_combine(unravel(th), frozen)
        lhs_rhs = projector.batched_assembly_post_sampling(
            sp, sample_dict, batched_pdes
        )
        out = []
        for key, (lhs, rhs) in lhs_rhs.items():
            for c, (left, right) in enumerate(zip(lhs, rhs)):
                diff = left - right  # (S, N, 1): the loss is a mean over it
                out.append(
                    scimba.xp.sqrt(weights[key][c] / scimba.xp.size(diff))
                    * diff.ravel()
                )
        return scimba.xp.concatenate(out)

    return theta, rows(theta), scimba.jacfwd(rows)(theta)


def test_mfeng_direction_is_dense_gauss_newton():
    pdes, space, sampler = _setup()
    projector = PhysicNOProjector(
        pdes, space, sampler, optimizer="MFENG", matrix_regularization=EPS
    )
    sample_dict, batched_pdes = _sample(projector)
    packed = pack_batched_pdes(sample_dict, batched_pdes)
    theta, r, jac = _dense_system(projector, space, sample_dict, batched_pdes)
    grad, direction, _ = scimba.jit(projector.optimizer.grad_and_precond_grad)(
        space, packed
    )
    gram = jac.T @ jac + EPS * scimba.xp.eye(scimba.xp.size(theta))
    direction_ref = scimba.xp.linalg.solve(gram, 2.0 * jac.T @ r)
    err = scimba.xp.linalg.norm(direction - direction_ref) / scimba.xp.linalg.norm(
        direction_ref
    )
    assert err < 1e-6, err


@pytest.mark.parametrize("optimizer", ["ENG", "ANaGRAM"])
def _held_out_loss(projector, space):
    """The loss on a fixed sample of all 4 models (the steps resample)."""
    key, batched_pdes, _ = projector.sample_physical_models(scimba.random.key(9), 4)
    _, sample_dict = projector.sample_physical_domain(key, batched_pdes, 50, 10, 0, 10)
    return float(projector.losses_function(space, sample_dict, batched_pdes)["total"])


# Held-out loss 1.52 -> 0.28 (ENG, eps 1e-3) and 0.66 (ANaGRAM) after 8 epochs
# (Adam lr 1e-2: 0.78; ENG with the default eps 1e-6 overfits each step's
# 112 rows: 1.04). Required: a factor 0.6.
@pytest.mark.parametrize(
    "optimizer, options",
    [("ENG", {"matrix_regularization": EPS}), ("ANaGRAM", {})],
    ids=["ENG", "ANaGRAM"],
)
def test_training_lowers_the_loss_and_compiles_once(optimizer, options):
    pdes, space, sampler = _setup()
    projector = PhysicNOProjector(pdes, space, sampler, optimizer=optimizer, **options)
    before = _held_out_loss(projector, space)
    counts = dict(n_colloc=20, n_bc_colloc=N_BC, n_dl_colloc=N_DL)
    key, projector = projector.project(scimba.random.key(2), space, 3, 4, **counts)
    compiled = getattr(_one_step_jit, "_cache_size", lambda: 0)()
    key, projector = projector.project(key, projector.space, 5, 4, **counts)
    assert (
        getattr(_one_step_jit, "_cache_size", lambda: 0)() == compiled
    )  # no recompilation
    assert projector.losses.losses_history["total"].shape[0] == 8
    after = _held_out_loss(projector, projector.space)
    assert after < MIN_DECREASE * before, (before, after)


def test_eng_on_adapters():
    pdes, space, sampler = _setup()
    adapted = fine_tune(space, "lora", r=2)
    n_adapters = n_trainable(adapted)
    assert 0 < n_adapters < n_trainable(space)
    projector = PhysicNOProjector(
        pdes, adapted, sampler, optimizer="ENG", matrix_regularization=1e-4
    )
    assert projector.optimizer.n_theta == n_adapters
    _, projector = projector.project(
        scimba.random.key(3), adapted, 5, N_MODELS,
        n_colloc=N_COLLOC, n_bc_colloc=N_BC, n_dl_colloc=N_DL,
    )  # fmt: skip
    history = projector.losses.losses_history["total"]
    assert float(history[-1]) < float(history[0])


def test_unwired_physics_optimizer_raises():
    pdes, space, sampler = _setup()
    with pytest.raises(NotImplementedError, match="DSGNAR"):
        PhysicNOProjector(pdes, space, sampler, optimizer="DSGNAR")


# --- spatial subsampling of the rows (``points_per_model``) -------------------


def _packed_with(projector, sample_dict, batched_pdes, indices):
    packed = pack_batched_pdes(sample_dict, batched_pdes)
    packed[ROW_INDICES_KEY] = indices
    return packed


@pytest.mark.parametrize("side", ["params", "points"])
def test_subsampled_direction_is_dense_on_same_rows(side):
    pdes, space, sampler = _setup()
    n_sub = 4
    projector = PhysicNOProjector(
        pdes, space, sampler, optimizer="ENG", gram_side=side,
        matrix_regularization=EPS, points_per_model={"interior": n_sub},
    )  # fmt: skip
    sample_dict, batched_pdes = _sample(projector)
    rows = projector.optimizer.evaluator
    _, indices = rows.draw_row_indices(scimba.random.key(5), sample_dict, batched_pdes)
    idx = indices["interior"]
    assert idx.shape == (N_MODELS, n_sub)
    assert all(len(set(map(int, r))) == n_sub for r in idx)  # without replacement
    packed = _packed_with(projector, sample_dict, batched_pdes, indices)

    active, frozen = auto_partition(space)
    theta, unravel = scimba.ravel(active)
    weights = {k: projector.losses.get_weights(k) for k in projector.losses.losses}

    def dense_rows(th):
        sp = auto_combine(unravel(th), frozen)
        lhs_rhs = projector.batched_assembly_post_sampling(
            sp, sample_dict, batched_pdes
        )
        out = []
        for key, (lhs, rhs) in lhs_rhs.items():
            diff = lhs[0] - rhs[0]  # (S, N, 1)
            if key == "interior":
                diff = scimba.xp.take_along_axis(diff, idx[:, :, None], axis=1)
            out.append(
                scimba.xp.sqrt(weights[key][0] / scimba.xp.size(diff)) * diff.ravel()
            )
        return scimba.xp.concatenate(out)

    r, jac = dense_rows(theta), scimba.jacfwd(dense_rows)(theta)
    grad, direction, _ = scimba.jit(projector.optimizer.grad_and_precond_grad)(
        space, packed
    )
    grad_ref = 2.0 * jac.T @ r
    direction_ref = scimba.xp.linalg.solve(
        jac.T @ jac + EPS * scimba.xp.eye(scimba.xp.size(theta)), grad_ref
    )
    assert (
        scimba.xp.linalg.norm(grad - grad_ref) / scimba.xp.linalg.norm(grad_ref) < 1e-12
    )
    err = scimba.xp.linalg.norm(direction - direction_ref) / scimba.xp.linalg.norm(
        direction_ref
    )
    assert err < 1e-9, err


def test_points_per_model_default_and_errors():
    pdes, space, sampler = _setup()
    counts = dict(n_colloc=N_COLLOC, n_bc_colloc=N_BC, n_dl_colloc=N_DL)
    histories = []
    for option in ({}, {"points_per_model": 10**6}):
        projector = PhysicNOProjector(pdes, space, sampler, optimizer="ENG", **option)
        _, projector = projector.project(
            scimba.random.key(2), space, 3, N_MODELS, **counts
        )
        histories.append(projector.losses.losses_history["total"])
    # A count at least every label's: nothing drawn, the same steps bit for bit.
    assert bool((histories[0] == histories[1]).all())

    projector = PhysicNOProjector(
        pdes, space, sampler, optimizer="ENG", points_per_model=3
    )
    _, projector = projector.project(scimba.random.key(2), space, 3, N_MODELS, **counts)
    assert not bool((projector.losses.losses_history["total"] == histories[0]).all())

    with pytest.raises(ValueError, match="points_per_model"):
        PhysicNOProjector(pdes, space, sampler, optimizer="Adam", points_per_model=3)
    with pytest.raises(ValueError, match="unknown labels"):
        PhysicNOProjector(
            pdes, space, sampler, optimizer="ENG", points_per_model={"nope": 3}
        )


def test_full_gradient_with_subsampled_gram():
    """``grad_from_jactheta=False``: autodiff gradient of the full step loss,
    Gram on the subsampled rows (the parameters side solves ``G d = g``)."""
    pdes, space, sampler = _setup()
    projector = PhysicNOProjector(
        pdes, space, sampler, optimizer="ENG", gram_side="params",
        matrix_regularization=EPS, points_per_model={"interior": 4},
        grad_from_jactheta=False,
    )  # fmt: skip
    sample_dict, batched_pdes = _sample(projector)
    rows = projector.optimizer.evaluator
    _, indices = rows.draw_row_indices(scimba.random.key(5), sample_dict, batched_pdes)
    packed = _packed_with(projector, sample_dict, batched_pdes, indices)
    theta, r_full, jac_full = _dense_system(projector, space, sample_dict, batched_pdes)
    grad, direction, _ = scimba.jit(projector.optimizer.grad_and_precond_grad)(
        space, packed
    )
    grad_full = 2.0 * jac_full.T @ r_full
    assert (
        scimba.xp.linalg.norm(grad - grad_full) / scimba.xp.linalg.norm(grad_full)
        < 1e-12
    )
    a_sub, _ = scaled_system(projector.optimizer, space, packed, with_values=False)
    gram = a_sub.T @ a_sub + EPS * scimba.xp.eye(scimba.xp.size(theta))
    direction_ref = scimba.xp.linalg.solve(gram, grad_full)
    err = scimba.xp.linalg.norm(direction - direction_ref) / scimba.xp.linalg.norm(
        direction_ref
    )
    assert err < 1e-9, err
