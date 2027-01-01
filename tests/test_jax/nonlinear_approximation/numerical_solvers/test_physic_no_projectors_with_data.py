from __future__ import annotations

import copy

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.neural_operator.physic_no.abstract_deeponet import AbstractDeepONet
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.physic_no_projectors import (
    PhysicNOProjector,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    ScimbaWeightedLoss,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    ScimbaAdam,
    ScimbaLBfgs,
    ScimbaSsBfgs,
    ScimbaSsBroyden,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
)
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAY_TYPE,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.model_sampler import ModelSampler
from scimba_jax.physical_models.ode.anti_derivative import (
    AntiDerivative1D,
    AntiDerivative1DResidual,
    make_grf_and_antiderivative,
)
from scimba_jax.utils.functional_fields import (
    make_functional_field_class,
)
from scimba_jax.utils.scimba_pytree import trainable


class DeepONetAntiDerivative(AbstractDeepONet):
    # Donnee, pas parametre : en children (batchable), role declare.
    grid = trainable(False)

    def __init__(
        self,
        grid_size: int = 100,
        encoder_size: int = 5,
        encoder_hidden_sizes: list[int] = [40, 40, 40],
        decoder_hidden_sizes: list[int] = [40, 40],
        activation: str = "tanh",
    ):
        self.grid = scimba.xp.linspace(0, 1, grid_size)
        super().__init__(
            in_size=1,
            model_size=1,
            encoder_size=encoder_size,
            encoder_hidden_sizes=encoder_hidden_sizes,
            decoder_hidden_sizes=decoder_hidden_sizes,
            model_type="x",
            activation=activation,
            type_model="scalar",
        )

    def pre_encoder_size(self) -> int:
        return scimba.xp.size(self.grid, 0)

    def pre_encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        assert physical_model.main_domain is not None
        label = physical_model.main_domain.get_label()
        residual = physical_model.physical_residuals[label]
        jitted_evaluator = scimba.jit(scimba.vmap(lambda x: residual.f_rhs(x)))
        return scimba.lax.stop_gradient(jitted_evaluator(self.grid))


# ---------------------------------------------------------------------------
# Constants for tests
# ---------------------------------------------------------------------------
N_dof_deepon = 100  # grid_size for DeepONet (matches encoder input)
B_total = 10
N_query = 10
N_query_bc = 5
N_query_dl = 10  # data collocation points per sample
batch_size = 2

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_deepon_pdes(key, B: int = B_total, n_dl: int = 20, batchable_args=False):
    """Create a small set of AntiDerivative1D PDEs with data for testing."""
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_x.set_boundaries_dict({"bc zero": ["bc left"]})

    keys = scimba.random.split(key, B + 1)
    key, subkeys = keys[0], keys[1:]
    fs_Fs = [make_grf_and_antiderivative(subkey) for subkey in subkeys]

    x_data = scimba.xp.stack(
        [scimba.xp.linspace(0, 1, n_dl) for _ in range(B)], axis=0
    )[..., None]
    y_data = scimba.xp.stack(
        [scimba.vmap(fs_Fs[i][1])(x_data[i, ...]) for i in range(B)], axis=0
    )
    fClass = make_functional_field_class("f")
    pdes = [
        AntiDerivative1D(
            main_domain=domain_x,
            f_rhs=fClass(fs_Fs[i][0]),
            data=(x_data[i], y_data[i]),
            batchable_args=batchable_args,
        )
        for i in range(B)
    ]

    return domain_x, pdes


def get_deepon_space():
    no = DeepONetAntiDerivative(
        grid_size=20,
        encoder_size=3,
        encoder_hidden_sizes=[16, 16],
        decoder_hidden_sizes=[16, 16],
    )
    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[no],
        model_type="x",
    )
    return no, space


# ===========================================================================
# Tests – initialization
# ===========================================================================


def test_no_projector_initialize():
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_data_sampler = TensorizedSampler(
        [DomainSampler(domain)],
        bc=True,
        model_type="x",
    )

    projector = PhysicNOProjector(
        pdes,
        space,
        x_data_sampler,
    )

    assert projector.space is space
    assert projector.domain_sampler is x_data_sampler
    assert isinstance(projector.model_sampler, ModelSampler)
    assert set(projector.domain_sampler.batched_data_samplers.keys()) == {"data"}
    assert projector.one_loss_by_equation
    assert not projector.only_data
    assert set(projector.losses.losses.keys()) == {"interior", "bc zero", "data"}


def test_no_projector_initialize_default_weights():
    """Test that default weights are correctly set for physics + data residuals."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    # Physics residuals get weight 1.0 (interior) and 10.0 (boundary/Dirichlet)
    assert projector.losses.losses["interior"][0].weight == 1.0
    assert projector.losses.losses["bc zero"][0].weight == 10.0
    # Data residuals get weight 1.0
    assert projector.losses.losses["data"][0].weight == 1.0


def test_no_projector_initialize_custom_weights():
    """Test that custom weights override defaults."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    custom_weights = {"interior": [2.0], "bc zero": [5.0], "data": [3.0]}
    projector = PhysicNOProjector(pdes, space, x_sampler, weights=custom_weights)

    assert projector.losses.losses["interior"][0].weight == 2.0
    assert projector.losses.losses["bc zero"][0].weight == 5.0
    assert projector.losses.losses["data"][0].weight == 3.0


def test_no_projector_initialize_invalid_weights():
    """Test that missing/incorrect weights raise ValueError."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    # Missing "data" key
    with pytest.raises(ValueError):
        PhysicNOProjector(
            pdes, space, x_sampler, weights={"interior": [1.0], "bc zero": [10.0]}
        )

    # Wrong length for "data" (should be 1)
    with pytest.raises(ValueError):
        PhysicNOProjector(
            pdes,
            space,
            x_sampler,
            weights={"interior": [1.0], "bc zero": [10.0], "data": [1.0, 2.0]},
        )


def test_no_projector_optimizer_types():
    """Test that all supported optimizer strings produce the correct opt instances."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector_adam = PhysicNOProjector(pdes, space, x_sampler, optimizer="Adam")
    assert isinstance(projector_adam.optimizer, ScimbaAdam)
    projector_lbfgs = PhysicNOProjector(pdes, space, x_sampler, optimizer="L-BFGS")
    assert isinstance(projector_lbfgs.optimizer, ScimbaLBfgs)
    projector_ssbfgs = PhysicNOProjector(pdes, space, x_sampler, optimizer="SS-BFGS")
    assert isinstance(projector_ssbfgs.optimizer, ScimbaSsBfgs)
    projector_ssbroysden = PhysicNOProjector(
        pdes, space, x_sampler, optimizer="SS-Broyden"
    )
    assert isinstance(projector_ssbroysden.optimizer, ScimbaSsBroyden)

    with pytest.raises(NotImplementedError):
        PhysicNOProjector(pdes, space, x_sampler, optimizer="NotAnOptimizer")


# ===========================================================================
# Tests – Pytree operations
# ===========================================================================


def test_no_projector_flatten_unflatten():
    """Test tree_flatten / tree_unflatten roundtrip."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    children, aux_data = projector.tree_flatten()
    restored = PhysicNOProjector.tree_unflatten(aux_data, children)

    assert isinstance(restored, PhysicNOProjector)
    assert restored.domain_sampler is projector.domain_sampler
    assert restored.model_sampler is projector.model_sampler
    assert restored.one_loss_by_equation == projector.one_loss_by_equation
    assert restored.losses_function is projector.losses_function
    assert restored.grad_loss_function is projector.grad_loss_function
    assert restored.best_loss is projector.best_loss


def test_no_projector_jax_tree_map():
    """Test compatibility with scimba.tree_util.tree_map."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    scaled_projector = scimba.tree_util.tree_map(
        lambda x: (
            x * 0.9
            if isinstance(x, scimba.xp.ndarray)
            and scimba.xp.issubdtype(x.dtype, scimba.xp.floating)  # not the key
            else x
        ),
        projector,
    )

    assert isinstance(scaled_projector, PhysicNOProjector)
    assert scaled_projector.key.dtype == scimba.random.key(0).dtype
    assert scaled_projector.key is projector.key


def test_no_projector_ravel_pytree():
    """Test compatibility with scimba.flatten_util.ravel_pytree."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    active, frozen = projector.partition(projector.space)
    params, unravel_fn = scimba.ravel(active)
    params_scaled = params * 0.9
    new_space = projector.combine(unravel_fn(params_scaled), frozen)
    new_projector = copy.copy(projector)
    new_projector.space = new_space

    assert isinstance(new_projector, PhysicNOProjector)
    assert new_projector.key.dtype == scimba.random.key(0).dtype
    assert new_projector.key is projector.key


# ===========================================================================
# Tests – sampling
# ===========================================================================


def test_no_projector_sample_physical_models():
    """Test sampling a batch of physical models."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)

    assert isinstance(batched_pdes, AntiDerivative1D)
    assert hasattr(batched_pdes, "data_residuals")
    assert "data" in batched_pdes.data_residuals


def test_no_projector_sample_physical_domain():
    """Test sampling domain points including data points."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10, batchable_args=False)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    # Should have interior, boundary, and data keys
    assert "interior" in sample_dict
    assert "bc zero" in sample_dict
    assert "data" in sample_dict

    # Physical samples are not batched
    assert sample_dict["interior"][0].shape == (N_query, 1)
    assert sample_dict["bc zero"][0].shape == (N_query_bc, 1)
    # Data samples ARE batched when PDEs have data residuals
    assert sample_dict["data"][0].shape == (N_query_dl, 1)
    assert sample_dict["data"][1].shape == (batch_size, N_query_dl, 1)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10, batchable_args=True)
    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )
    assert sample_dict["data"][0].shape == (batch_size, N_query_dl, 1)
    assert sample_dict["data"][1].shape == (batch_size, N_query_dl, 1)


# ===========================================================================
# Tests – assembly
# ===========================================================================


def test_no_projector_assembly_post_sampling():
    """Test assembly of LHS/RHS tuples for a single model with data."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    # Split sample_dict into physical and data parts (like the existing test does)
    data_args_dict = {}
    data_vals_dict = {}
    nsample_dict = {}
    for label in batched_pdes.data_residuals:
        data_args_dict[label] = sample_dict[label][:-1]
        data_vals_dict[label] = sample_dict[label][-1]
    for label in batched_pdes.physical_residuals:
        nsample_dict[label] = sample_dict[label]

    # Unbatch data for single-model assembly
    data_vals_dict0 = {
        key: data_vals_dict[key][0, ...] for key in data_vals_dict.keys()
    }

    lhs_rhs_dict = projector.assembly_post_sampling(
        space, nsample_dict, pdes[0], data_args_dict, data_vals_dict0
    )

    # Should have interior, bc zero, and data keys
    assert set(lhs_rhs_dict.keys()) == {"interior", "bc zero", "data"}
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict.values())

    # Each tuple is (LHS, RHS)
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["interior"])
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["bc zero"])
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["data"])

    # Check shapes - note: interior and data have shape (n, 1), bc has (n, 1)
    assert all(el[0].shape == (N_query, 1) for el in lhs_rhs_dict["interior"])
    assert all(el[0].shape == (N_query_bc, 1) for el in lhs_rhs_dict["bc zero"])
    for el in lhs_rhs_dict["data"]:
        print(el[0].shape)
    assert all(el[0].shape == (N_query_dl, 1) for el in lhs_rhs_dict["data"])


def test_no_projector_batched_assembly_post_sampling():
    """Test batched assembly over a batch of models with data."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    lhs_rhs_dict = projector.batched_assembly_post_sampling(
        space, sample_dict, batched_pdes
    )

    assert set(lhs_rhs_dict.keys()) == {"interior", "bc zero", "data"}
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict.values())

    # Batch dimension should be batch_size for physical residuals
    # Note: interior and data have shape (batch, n, 1), bc has (batch, n, 1, 1)
    assert all(
        el[0].shape == (batch_size, N_query, 1) for el in lhs_rhs_dict["interior"]
    )
    assert all(
        el[0].shape == (batch_size, N_query_bc, 1) for el in lhs_rhs_dict["bc zero"]
    )
    # Data residuals are also batched
    assert all(
        el[0].shape == (batch_size, N_query_dl, 1) for el in lhs_rhs_dict["data"]
    )


def test_no_projector_assembly():
    """Test the full assembly pipeline (sample + assemble)."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, lhs_rhs_dict = projector.assembly(
        key, space, batch_size, N_query, N_query_bc, n_dl=N_query_dl
    )

    assert set(lhs_rhs_dict.keys()) == {"interior", "bc zero", "data"}
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict.values())
    assert all(
        el[0].shape == (batch_size, N_query, 1) for el in lhs_rhs_dict["interior"]
    )
    assert all(
        el[0].shape == (batch_size, N_query_bc, 1) for el in lhs_rhs_dict["bc zero"]
    )
    assert all(
        el[0].shape == (batch_size, N_query_dl, 1) for el in lhs_rhs_dict["data"]
    )


# ===========================================================================
# Tests – loss functions
# ===========================================================================


def test_no_projector_build_losses_function():
    """Test building and evaluating the losses function."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    lf = projector.build_losses_function()
    assert callable(lf)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    losses = lf(space, sample_dict, batched_pdes)
    assert isinstance(losses, dict)
    assert set(losses.keys()) == {"interior", "bc zero", "data", "total"}
    assert all(isinstance(el, scimba.xp.ndarray) for el in losses.values())
    assert losses["total"].shape == tuple()  # scalar
    assert losses["interior"].shape == (1,)
    assert losses["bc zero"].shape == (1,)
    assert losses["data"].shape == (1,)


def test_no_projector_build_grad_loss_function():
    """Test building and evaluating the gradient of the loss function."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    no, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    glf = projector.build_grad_loss_function()
    assert callable(glf)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    grad = glf(space, sample_dict, batched_pdes)
    assert isinstance(grad, scimba.xp.ndarray)
    # grad shape should match total number of dofs in the DeepONet
    assert grad.shape == (no.ndof(),)


def test_no_projector_evaluate_loss():
    """Test evaluate_loss method."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    total_loss = projector.evaluate_loss(space, batched_pdes, sample_dict)

    assert isinstance(total_loss, scimba.xp.ndarray)
    assert total_loss.shape == tuple()  # scalar
    assert total_loss >= 0.0  # loss should be non-negative (MSE)


def test_no_projector_evaluate_losses():
    """Test evaluate_losses method returning per-component losses."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    losses_dict = projector.evaluate_losses(space, batched_pdes, sample_dict)

    assert isinstance(losses_dict, dict)
    assert set(losses_dict.keys()) == {"interior", "bc zero", "data", "total"}
    assert all(isinstance(el, scimba.xp.ndarray) for el in losses_dict.values())


def test_no_projector_evaluate_grad_loss():
    """Test evaluate_grad_loss method."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    no, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc, n_dl=N_query_dl
    )

    grad = projector.evaluate_grad_loss(space, batched_pdes, sample_dict)

    assert isinstance(grad, scimba.xp.ndarray)
    assert grad.shape == (no.ndof(),)


# ===========================================================================
# Tests – one-step optimization
# ===========================================================================


def test_no_projector_build_one_step_optim():
    """Test building and running one optimization step."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=4, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    one_step = projector.build_one_step_optim(
        batch_size, N_query, N_query_bc, n_dl_colloc=N_query_dl
    )
    assert callable(one_step)

    key = scimba.random.key(0)

    new_loss, new_space, new_key, new_opt = one_step(space, key, projector.optimizer)

    assert isinstance(new_loss, dict)
    assert set(new_loss.keys()) == {"interior", "bc zero", "data", "total"}
    assert all(isinstance(el, scimba.xp.ndarray) for el in new_loss.values())

    assert isinstance(new_space, PhysicNOApproximationSpace)
    assert new_space is not space

    assert isinstance(new_opt, AbstractOptimizer)
    assert new_opt is not projector.optimizer

    assert isinstance(new_key, scimba.xp.ndarray)
    assert new_key is not key


# ===========================================================================
# Tests – full project loop
# ===========================================================================


# ===========================================================================
# Tests – save / load
# ===========================================================================


def test_no_projector_load_nonexistent():
    """Test loading from a non-existent directory returns a copy of self."""
    import tempfile
    import warnings

    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    with tempfile.TemporaryDirectory() as tmpdir:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            n_epochs, loaded_projector = projector.load("nonexistent", path=tmpdir)

        assert n_epochs == 0
        assert isinstance(loaded_projector, PhysicNOProjector)


# ===========================================================================
# Tests – evaluate (model evaluation)
# ===========================================================================


def test_no_projector_evaluate():
    """Test evaluating the trained approximation at specific points."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    no, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    # Evaluate at a few test points
    x_test = scimba.xp.linspace(0, 1, 5)[:, None]
    result = projector.evaluate(pdes[0], x_test)

    assert isinstance(result, scimba.xp.ndarray)
    assert result.shape == (5, 1)


# ===========================================================================
# Tests – data residual structure
# ===========================================================================


def test_pde_data_residual_structure():
    """Verify that PDEs with data have the expected data_residuals structure."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=3, n_dl=15)

    # Each PDE should have exactly one data residual
    for pde in pdes:
        assert isinstance(pde, AntiDerivative1D)
        assert "data" in pde.data_residuals
        assert isinstance(pde.data_residuals["data"], CollocDataResidual)
        assert pde.data_residuals["data"].size == 1

        # Physical residuals should still be present
        assert "interior" in pde.physical_residuals
        assert "bc zero" in pde.physical_residuals
        assert isinstance(pde.physical_residuals["interior"], AntiDerivative1DResidual)
        assert isinstance(pde.physical_residuals["bc zero"], DirichletResidual)


def test_projector_data_sampler_config():
    """Test that the domain sampler is correctly configured with data samplers."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=3, n_dl=15)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    # The domain sampler should have a "data" batched data sampler
    assert "data" in projector.domain_sampler.batched_data_samplers


def test_projector_losses_dict_keys():
    """Test that the losses dict has the correct keys for physics + data."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=3, n_dl=15)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    # Should have physics losses + data loss
    assert "interior" in projector.losses.losses
    assert "bc zero" in projector.losses.losses
    assert "data" in projector.losses.losses

    # Each should be a tuple of ScimbaWeightedLoss
    assert isinstance(projector.losses.losses["interior"][0], ScimbaWeightedLoss)
    assert isinstance(projector.losses.losses["bc zero"][0], ScimbaWeightedLoss)
    assert isinstance(projector.losses.losses["data"][0], ScimbaWeightedLoss)

    # And also ProjectorLosses should have the right keys
    assert set(projector.losses.losses.keys()) == {"interior", "bc zero", "data"}


def test_projector_best_loss_initial():
    """Test that best_loss is initialized correctly."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    projector = PhysicNOProjector(pdes, space, x_sampler)

    assert isinstance(projector.best_loss, dict)
    assert set(projector.best_loss.keys()) == {"interior", "bc zero", "data", "total"}
    # Initial best loss should be infinity (nothing trained yet)
    assert scimba.xp.isinf(projector.best_loss["total"])


def test_projector_only_data_flag():
    """Test the only_data flag behavior."""
    key = scimba.random.key(0)

    domain, pdes = get_deepon_pdes(key, B=2, n_dl=10)

    _, space = get_deepon_space()

    x_sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")

    # Default: only_data=False
    projector = PhysicNOProjector(pdes, space, x_sampler)
    assert not projector.only_data

    # Explicit only_data=True
    projector_data_only = PhysicNOProjector(pdes, space, x_sampler, only_data=True)
    assert projector_data_only.only_data

    # With only_data=True, physics losses should not be present
    assert "data" in projector_data_only.losses.losses
    assert "interior" not in projector_data_only.losses.losses
    assert "bc zero" not in projector_data_only.losses.losses
