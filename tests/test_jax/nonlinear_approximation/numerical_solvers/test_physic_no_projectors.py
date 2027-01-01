from __future__ import annotations

import copy
from typing import Callable

import pytest

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    AbstractPhysicNO,
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.physic_no_projectors import (
    KEY_TYPE,
    PhysicNOProjector,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    ProjectorLosses,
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
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    F_RHS_TYPE,
    NDARRAY_TYPE,
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.model_sampler import ModelSampler
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
    make_functional_field_class,
)
from scimba_jax.utils.scimba_pytree import (
    dynamic,
    trainable,
)


def solve_reaction_diffusion_fd(
    grid: NDARRAY_TYPE, tau: NDARRAY_TYPE, D: Callable, a: Callable, f: Callable
) -> NDARRAY_TYPE:
    # dof shape (N,1) → each f(x) returns (1,) → .ravel() forces (N,)
    f_h = scimba.vmap(f)(grid).ravel()  # (N,)
    a_h = scimba.vmap(a)(grid).ravel()  # (N,)
    d_h = scimba.vmap(D)(grid).ravel()  # (N,)

    h = scimba.xp.squeeze(grid[1] - grid[0])  # grid step

    # Line i : -D_i/h² u_{i-1} + (2D_i/h² + a_i) u_i - D_i/h² u_{i+1} = f_i
    diag_main = 2.0 * d_h / h**2 + tau * a_h  # (N,)
    diag_lower = -d_h[1:] / h**2  # (N-1,) — under the diagonal
    diag_upper = -d_h[:-1] / h**2  # (N-1,) — over the diagonal

    A = (
        scimba.xp.diag(diag_main, 0)
        + scimba.xp.diag(diag_lower, -1)
        + scimba.xp.diag(diag_upper, 1)
    )  # (N, N)
    # print("A: ", A)

    return scimba.xp.linalg.solve(A, f_h)  # (N,) — values at inner nodes


def _build_d_default(size: int) -> NDARRAYS_FUNC_TYPE:
    def d_one(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.ones((size,), dtype=scimba.xp.float64)

    return d_one


def _build_a_default(size: int) -> NDARRAYS_FUNC_TYPE:
    def a_zeros(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.zeros((size,), dtype=scimba.xp.float64)

    return a_zeros


F_TYPE = NDARRAYS_FUNC_TYPE | AbstractFunctionalField | None


class ReactionDiffusion1DResidual(InteriorResidual):
    D: AbstractFunctionalField = dynamic()
    a: AbstractFunctionalField = dynamic()

    def __init__(
        self,
        domain: VolumetricDomain,
        D: F_TYPE = None,
        a: F_TYPE = None,
        f_rhs: F_TYPE = None,
        model_type="x",
    ):
        super().__init__(
            domain=domain, size=1, model_type=model_type, f_rhs=f_rhs
        )  # 0 righthand side
        self.D = self._construct_d_a(D, _build_d_default)
        self.a = self._construct_d_a(a, _build_a_default)

    def _construct_d_a(
        self, func: F_TYPE, default: Callable
    ) -> AbstractFunctionalField:
        if isinstance(func, AbstractFunctionalField):
            return func
        else:
            functional_field_class = make_functional_field_class("auto")
            if func is None:
                return functional_field_class(default(1))
            else:
                return functional_field_class(func)

    def construct_residual(
        self, *rho: PARAM_FUNC_TYPE, precomputed: dict | None = None
    ) -> PARAM_FUNC_TYPE:
        rho_ = rho[0]
        assert isinstance(rho_, ParamScalarFunction)
        lap = rho_.laplacian("x")

        def nd(x):
            return self.D(x)

        def na(x):
            return self.a(x)

        return -lap * nd + rho_ * na


class ReactionDiffusionDirichlet1D(AbstractPhysicalModel):
    def __init__(
        self,
        main_domain: VolumetricDomain,
        D: F_TYPE = None,
        a: F_TYPE = None,
        f_rhs: F_RHS_TYPE = None,
        f_bc_rhs: F_RHS_TYPE = None,
        model_type="x",
    ):
        super().__init__(main_domain=main_domain)
        assert isinstance(self.main_domain, VolumetricDomain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): ReactionDiffusion1DResidual(
                domain=main_domain, D=D, a=a, f_rhs=f_rhs, model_type=model_type
            ),
        }
        for boundary in self.boundaries:
            self.physical_residuals[boundary] = DirichletResidual(
                domain=self.boundaries[boundary],
                model_type=model_type,
                f_rhs=f_bc_rhs,
            )


class DFsolver(AbstractPhysicNO):
    """
    Pytree : fd_solver, sigma ∈ children  (dynamiques, différentiables)
             rien en aux_data
    """

    # ⚠ Explicitly False, and it HAS to be: an approximation space declares
    # its models trainable, so anything inside one inherits that status.
    # A field that must escape it says so -- declaring only the exceptions.
    grid: NDARRAY_TYPE = trainable(False)  # the discretisation: data, batchable
    # ⚠ Declared, not selected by a hand-written partition: these two are the
    # only reals the optimiser may move here.
    tau: NDARRAY_TYPE = trainable(True)
    sigma: NDARRAY_TYPE = trainable(True)

    def __init__(self, grid: NDARRAY_TYPE, tau: float = 1.0, sigma: float = 1.0):
        super().__init__(model_type="x", model_size=1, type_model="scalar")

        self.grid = grid
        self.tau = scimba.xp.array(tau, dtype=scimba.xp.float64)
        self.sigma = scimba.xp.array(sigma, dtype=scimba.xp.float64)

    def ndof(self) -> int:
        return 2

    def alpha_shape(self) -> tuple[int, ...]:
        return self.grid.shape

    def beta_shape(self) -> tuple[int, ...]:
        return self.alpha_shape()

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        assert isinstance(physical_model, ReactionDiffusionDirichlet1D)
        assert physical_model.main_domain is not None
        label = physical_model.main_domain.get_label()
        residual = physical_model.physical_residuals[label]
        assert isinstance(residual, ReactionDiffusion1DResidual)
        jitted_solve = scimba.jit(solve_reaction_diffusion_fd)
        return jitted_solve(
            grid=self.grid,
            tau=scimba.xp.array(self.tau),
            D=residual.D,
            a=residual.a,
            f=residual.f_rhs,
        )

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        # x : (d_x,), dof : (N, d_x) → diffs : (N, d_x)
        x = args[0]
        diffs = x - self.grid
        G = scimba.xp.exp(
            -scimba.xp.sum(diffs**2, axis=-1) / (2.0 * self.sigma**2)
        )  # (N,)
        return scimba.xp.sum(beta * G, keepdims=True)  # (1,)

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return alpha


N_dof = 64
d_x = 1
B_total = 10
N_query = 10
N_query_bc = 20
batch_size = 2
d_u = 1


def get_pdes(B=B_total):
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)

    fClass = make_functional_field_class("f")
    DClass = make_functional_field_class("D")
    aClass = make_functional_field_class("a")

    pdes = [
        ReactionDiffusionDirichlet1D(
            main_domain=domain_x,
            D=DClass(lambda x, i=i: scimba.xp.exp(-i * x) + 0.1),
            a=aClass(lambda x, i=i: 1.0 + 0.5 * scimba.xp.cos(i * x)),
            f_rhs=fClass(lambda x, i=i: scimba.xp.sin((i + 1) * scimba.xp.pi * x)),
        )
        for i in range(B)
    ]

    return domain_x, pdes


def get_model_space(N_grid=N_dof, dim_x=d_x):
    dof = scimba.xp.linspace(0, 1, N_grid + 2)[1:-1].reshape(N_dof, dim_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )
    return model, space


def test_no_projectors_init():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    assert projector.space is space
    assert projector.domain_sampler is x_sampler
    assert isinstance(projector.model_sampler, ModelSampler)
    assert projector.one_loss_by_equation
    assert isinstance(projector.losses, ProjectorLosses)
    assert "interior" in projector.losses.losses
    assert "boundary" in projector.losses.losses
    assert isinstance(projector.losses.losses["interior"][0], ScimbaWeightedLoss)
    assert isinstance(projector.losses.losses["boundary"][0], ScimbaWeightedLoss)
    assert projector.losses.losses["interior"][0].weight == 1.0
    assert projector.losses.losses["boundary"][0].weight == 10.0

    assert callable(projector.losses_function)
    assert callable(projector.grad_loss_function)
    assert isinstance(projector.optimizer, ScimbaAdam)
    assert isinstance(projector.best_loss, dict)

    with pytest.raises(ValueError):
        PhysicNOProjector(pdes, space, x_sampler, weights={"interior": 1.0})

    projector = PhysicNOProjector(pdes, space, x_sampler, optimizer="Adam")
    assert isinstance(projector.optimizer, ScimbaAdam)

    projector = PhysicNOProjector(pdes, space, x_sampler, optimizer="L-BFGS")
    assert isinstance(projector.optimizer, ScimbaLBfgs)

    projector = PhysicNOProjector(pdes, space, x_sampler, optimizer="SS-BFGS")
    assert isinstance(projector.optimizer, ScimbaSsBfgs)

    projector = PhysicNOProjector(pdes, space, x_sampler, optimizer="SS-Broyden")
    assert isinstance(projector.optimizer, ScimbaSsBroyden)

    with pytest.raises(NotImplementedError):
        PhysicNOProjector(pdes, space, x_sampler, optimizer="NotAnOptimizer")

    projector = PhysicNOProjector(pdes, space, x_sampler)


def test_no_projectors_unflatten():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    children, aux_data = projector.tree_flatten()
    restored = PhysicNOProjector.tree_unflatten(aux_data, children)

    # 5 champs declares `dynamic()` + `model_sampler`, dynamique parce qu'il
    # porte les modeles batches (donc du `scimba.xp`). Il etait `static()` : ses
    # tableaux partaient alors en constantes de compilation, et c'est
    # exactement ce qui empeche un sampler de tirer.
    assert len(children) == 6

    assert isinstance(restored, PhysicNOProjector)
    assert restored.domain_sampler is projector.domain_sampler
    assert restored.model_sampler is projector.model_sampler
    assert restored.one_loss_by_equation == projector.one_loss_by_equation
    assert restored.losses_function is projector.losses_function
    assert restored.grad_loss_function is projector.grad_loss_function
    assert restored.best_loss is projector.best_loss


def test_no_projectors_scimba_tree_map():
    """Test compatibility with scimba.tree_util.tree_map.

    A PRNG key is a ``jnp.ndarray`` leaf but must not be scaled: the guard
    passes it through, untouched.
    """
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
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


def test_no_projectors_ravel_pytree():
    """Test compatibility with scimba.ravel.

    The projector's PRNG key cannot be ravelled (``key<fry>`` has no numeric
    dtype), and the library never ravels a whole projector: it ravels the
    active part of the space. The key stays a leaf, out of the parameter
    vector.
    """
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    active, frozen = projector.partition(projector.space)
    params, unravel = scimba.ravel(active)
    params_scaled = params * 0.9
    new_space = projector.combine(unravel(params_scaled), frozen)
    new_projector = copy.copy(projector)
    new_projector.space = new_space

    assert isinstance(new_projector, PhysicNOProjector)
    assert new_projector.key.dtype == scimba.random.key(0).dtype
    assert new_projector.key is projector.key


def test_no_projectors_sample_physical_domain():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    key = scimba.random.key(0)

    key, batched_pdes, idx = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc
    )

    assert list(sample_dict.keys()) == ["interior", "boundary"]
    assert sample_dict["interior"][0].shape == (N_query, 1)
    assert sample_dict["boundary"][0].shape == (N_query_bc, 1)


def test_no_projectors_sample_physical_models():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    key = scimba.random.key(0)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)

    assert isinstance(batched_pdes, ReactionDiffusionDirichlet1D)


def test_no_projectors_assembly_post_sampling():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    key = scimba.random.key(0)

    key, batched_pdes, _ = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc
    )

    data_args_dict = {}
    data_vals_dict = {}
    nsample_dict = {}
    for label in batched_pdes.data_residuals:
        data_args_dict[label] = sample_dict[label][:-1]
        data_vals_dict[label] = sample_dict[label][-1]
    for label in batched_pdes.physical_residuals:
        nsample_dict[label] = sample_dict[label]

    lhs_rhs_dict = projector.assembly_post_sampling(
        space, nsample_dict, pdes[0], data_args_dict, data_vals_dict
    )

    assert list(lhs_rhs_dict.keys()) == ["interior", "boundary"]
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict.values())
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["interior"])
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["boundary"])
    # for el in lhs_rhs_dict["interior"]:
    # print("el[0].shape: ", el[0].shape)
    # print(el.shape)
    assert all(el[0].shape == (N_query, 1) for el in lhs_rhs_dict["interior"])
    assert all(el[0].shape == (N_query_bc, 1) for el in lhs_rhs_dict["boundary"])


def test_no_projectors_batched_assembly_post_sampling():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    key = scimba.random.key(0)

    key, batched_pdes, idx = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc
    )

    lhs_rhs_dict = projector.batched_assembly_post_sampling(
        space, sample_dict, batched_pdes
    )

    assert len(list(lhs_rhs_dict.keys())) == 2
    assert "interior" in lhs_rhs_dict
    assert "boundary" in lhs_rhs_dict
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict.values())
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["interior"])
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["boundary"])
    # for el in lhs_rhs_dict["interior"]:
    #     print("el: ", el)
    # print(el[0].shape)
    assert all(
        el[0].shape == (batch_size, N_query, 1) for el in lhs_rhs_dict["interior"]
    )
    assert all(
        el[0].shape == (batch_size, N_query_bc, 1) for el in lhs_rhs_dict["boundary"]
    )


def test_no_projectors_batched_assembly():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    key = scimba.random.key(0)

    _, lhs_rhs_dict = projector.assembly(key, space, batch_size, N_query, N_query_bc)

    assert len(list(lhs_rhs_dict.keys())) == 2
    assert "interior" in lhs_rhs_dict
    assert "boundary" in lhs_rhs_dict
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict.values())
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["interior"])
    assert all(isinstance(el, tuple) for el in lhs_rhs_dict["boundary"])
    # for el in lhs_rhs_dict["interior"]:
    #     print("el: ", el)
    # print(el[0].shape)
    assert all(
        el[0].shape == (batch_size, N_query, 1) for el in lhs_rhs_dict["interior"]
    )
    assert all(
        el[0].shape == (batch_size, N_query_bc, 1) for el in lhs_rhs_dict["boundary"]
    )


def test_no_projectors_build_losses_function():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    lf = projector.build_losses_function()
    assert callable(lf)

    key = scimba.random.key(0)

    key, batched_pdes, idx = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc
    )

    losses = lf(space, sample_dict, batched_pdes)
    assert isinstance(losses, dict)
    assert len(list(losses.keys())) == 3
    assert "interior" in losses
    assert "boundary" in losses
    assert "total" in losses
    assert all(isinstance(el, NDARRAY_TYPE) for el in losses.values())
    assert losses["total"].shape == tuple()
    assert losses["interior"].shape == (1,)
    assert losses["boundary"].shape == (1,)


def test_no_projectors_build_grad_loss_function():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    # Everything active -- what `default_partition` still does, and what the
    # library did for every space before roles were declared.
    projector = PhysicNOProjector(
        pdes, space, x_sampler, partition=default_partition, combine=default_combine
    )

    glf = projector.build_grad_loss_function()
    assert callable(glf)

    key = scimba.random.key(0)

    key, batched_pdes, idx = projector.sample_physical_models(key, batch_size)
    key, sample_dict = projector.sample_physical_domain(
        key, batched_pdes, N_query, N_query_bc
    )

    grad = glf(space, sample_dict, batched_pdes)
    assert isinstance(grad, NDARRAY_TYPE)
    assert grad.shape == (N_dof + 2,)

    # And the declared regime, now the default: `tau` and `sigma`, nothing else.
    # `grid` is 64 of the 66 reals above, and it is data.
    projector = PhysicNOProjector(pdes, space, x_sampler)
    glf = projector.build_grad_loss_function()
    grad = glf(space, sample_dict, batched_pdes)
    assert grad.shape == (2,)


def test_no_projectors_build_one_step_optim():
    domain_x, pdes = get_pdes()
    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    _, space = get_model_space()
    projector = PhysicNOProjector(pdes, space, x_sampler)

    one_step = projector.build_one_step_optim(batch_size, N_query, N_query_bc)
    assert callable(one_step)

    key = scimba.random.key(0)

    new_loss, new_space, new_key, new_opt = one_step(space, key, projector.optimizer)

    assert isinstance(new_loss, dict)
    assert len(list(new_loss.keys())) == 3

    assert isinstance(new_space, PhysicNOApproximationSpace)
    assert new_space is not space

    assert isinstance(new_opt, AbstractOptimizer)
    assert new_opt is not projector.optimizer

    assert isinstance(new_key, KEY_TYPE)
    assert new_key is not key

    # one_step(space, key, projector.optimizer)
