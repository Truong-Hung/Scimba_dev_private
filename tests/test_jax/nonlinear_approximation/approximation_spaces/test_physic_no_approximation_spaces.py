from __future__ import annotations

from typing import Callable

import pytest

import scimba

# from jax.flatten_util import ravel_pytree
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    AbstractPhysicNO,
    PhysicNOApproximationSpace,
    physic_no_post_processing,
    physic_no_pre_processing,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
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
from scimba_jax.utils.functional_fields import (
    AbstractFunctionalField,
    make_functional_field_class,
)
from scimba_jax.utils.scimba_pytree import dynamic, trainable


def solve_reaction_diffusion_fd(
    grid: NDARRAY_TYPE, tau: NDARRAY_TYPE, D: Callable, a: Callable, f: Callable
) -> NDARRAY_TYPE:
    # print(">>> TRACING solve_reaction_diffusion_fd")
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

    def tree_flatten(self):
        parent_children, parent_aux_data = super().tree_flatten()
        child_aux_data = {
            "parent_aux_data": parent_aux_data,
        }
        children = (self.D, self.a) + parent_children
        return children, child_aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = super(ReactionDiffusion1DResidual, cls).tree_unflatten(
            aux_data["parent_aux_data"], children[2:]
        )
        obj.D = children[0]
        obj.a = children[1]
        return obj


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

    # La grille est une DONNEE, pas un parametre : `trainable(False)` la met
    # en children (batchable) au lieu de l'aux_data (constante de
    # compilation), et dit son role au lieu de le deduire de l'emplacement.
    grid: NDARRAY_TYPE = trainable(False)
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

    def tree_flatten(self):
        parent_children, parent_aux_data = super().tree_flatten()
        child_aux_data = {
            "grid": self.grid,
            "parent_aux_data": parent_aux_data,
        }
        children = (
            self.tau,
            self.sigma,
        ) + parent_children
        return children, child_aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: dict, children: tuple) -> DFsolver:
        obj = super(DFsolver, cls).tree_unflatten(
            aux_data["parent_aux_data"], children[2:]
        )
        assert isinstance(obj, DFsolver)
        obj.tau = children[0]
        obj.sigma = children[1]
        obj.grid = aux_data["grid"]
        return obj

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

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return alpha

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        # x : (d_x,), dof : (N, d_x) → diffs : (N, d_x)
        x = args[0]
        diffs = x - self.grid
        G = scimba.xp.exp(
            -scimba.xp.sum(diffs**2, axis=-1) / (2.0 * self.sigma**2)
        )  # (N,)
        return scimba.xp.sum(beta * G, keepdims=True)  # (1,)


d_x = 1
N_dof = 64
N_dof2 = 32


def test_abstract_neural_operator_init():
    dof = scimba.xp.linspace(0, 1, N_dof + 2)[1:-1].reshape(N_dof, d_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)
    assert model.model_type == "x"
    assert model.model_size == 1
    assert model.type_model == "scalar"


def test_abstract_neural_operator_unflatten():
    dof = scimba.xp.linspace(0, 1, N_dof + 2)[1:-1].reshape(N_dof, d_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    children, aux_data = model.tree_flatten()
    restored = DFsolver.tree_unflatten(aux_data, children)

    assert restored.model_type is model.model_type
    assert restored.model_size is model.model_size
    assert restored.type_model is model.type_model


def test_abstract_neural_operator_jax_tree_map():
    """Test compatibility with scimba.tree_util.tree_map."""
    dof = scimba.xp.linspace(0, 1, N_dof + 2)[1:-1].reshape(N_dof, d_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    scaled_model = scimba.tree_util.tree_map(
        lambda x: x * 0.9 if isinstance(x, scimba.xp.ndarray) else x, model
    )

    assert isinstance(scaled_model, DFsolver)


def test_abstract_neural_operator_ravel_pytree():
    """Test compatibility with scimba.ravel."""
    dof = scimba.xp.linspace(0, 1, N_dof + 2)[1:-1].reshape(N_dof, d_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    params, unravel = scimba.ravel(model)
    params_scaled = params * 0.9
    new_model = unravel(params_scaled)

    assert isinstance(new_model, DFsolver)


B_total = 5


def test_neural_operator_approximation_space_init():
    dof = scimba.xp.linspace(0, 1, N_dof + 2)[1:-1].reshape(N_dof, d_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )

    assert isinstance(space, AbstractApproxSpace)
    assert space.dims == {"x": 1, "mu": 0, "t": 0}
    assert space.models == [model]
    assert space.types_models == ["scalar"]
    assert space.size_models == [1]
    assert space.pre_processings == [physic_no_pre_processing]
    assert space.post_processings == [physic_no_post_processing]
    assert space.ndof == 2

    N_dof2 = 32
    dof2 = scimba.xp.linspace(0, 1, N_dof2 + 2)[1:-1].reshape(N_dof2, d_x)
    model2 = DFsolver(grid=dof2, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model, model2],
        model_type="x",
    )

    assert space.types_models == ["scalar"] * 2
    assert space.size_models == [1] * 2
    assert space.pre_processings == [physic_no_pre_processing] * 2
    assert space.post_processings == [physic_no_post_processing] * 2
    assert space.ndof == 2 * 2

    with pytest.raises(ValueError):
        space = PhysicNOApproximationSpace(
            dims={"x": 1},
            list_models=[model, model2],
            model_type="x",
            pre_processing=[physic_no_pre_processing] * 3,
        )


def get_model_space(N_grid=N_dof, dim_x=d_x):
    dof = scimba.xp.linspace(0, 1, N_grid + 2)[1:-1].reshape(N_dof, dim_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model],
        model_type="x",
    )
    return model, space


def get_models_space_2(N_grid=N_dof, N_grid2=N_dof2, dim_x=d_x):
    dof = scimba.xp.linspace(0, 1, N_grid + 2)[1:-1].reshape(N_grid, dim_x)
    model = DFsolver(grid=dof, tau=0.001, sigma=0.1)

    dof2 = scimba.xp.linspace(0, 1, N_grid2 + 2)[1:-1].reshape(N_grid2, d_x)
    model2 = DFsolver(grid=dof2, tau=0.001, sigma=0.1)

    space = PhysicNOApproximationSpace(
        dims={"x": 1},
        list_models=[model, model2],
        model_type="x",
    )
    return [model, model2], space


def get_one_pde():
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)

    def D(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.exp(-2 * args[0]) + 0.1

    def a(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return 1.0 + 0.5 * scimba.xp.cos(2 * args[0])

    def f_rhs(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.sin((2 + 1) * scimba.xp.pi * args[0])

    pde = ReactionDiffusionDirichlet1D(
        main_domain=domain_x,
        D=D,
        a=a,
        f_rhs=f_rhs,
    )

    return domain_x, pde


def test_neural_operator_approximation_space_compute_ndof():
    _, space = get_model_space()

    assert space.compute_ndof() == 2

    _, space2 = get_models_space_2()

    assert space2.compute_ndof() == 4


def test_neural_operator_approximation_space_get_intermediate_values_shapes():
    model, space = get_model_space()

    shapes = space.get_intermediate_values_shapes()
    assert isinstance(shapes, tuple) and all(isinstance(sh, tuple) for sh in shapes)
    assert len(shapes) == 1

    assert shapes[0] == model.alpha_shape()

    models, space2 = get_models_space_2()
    shapes = space2.get_intermediate_values_shapes()

    assert len(shapes) == 2

    assert shapes[0] == models[0].alpha_shape()
    assert shapes[1] == models[1].alpha_shape()


def test_neural_operator_approximation_space_get_intermediate_values():
    _, space = get_model_space(N_grid=N_dof, dim_x=d_x)

    _, pde = get_one_pde()

    alphas = space.get_intermediate_values(pde)
    assert isinstance(alphas, tuple) and len(alphas) == 1
    assert alphas[0].shape == (N_dof,)

    _, space2 = get_models_space_2(N_grid=N_dof, N_grid2=N_dof2, dim_x=d_x)

    alphas = space2.get_intermediate_values(pde)
    assert isinstance(alphas, tuple) and len(alphas) == 2
    assert alphas[0].shape == (N_dof,)
    assert alphas[1].shape == (N_dof2,)


def test_neural_operator_approximation_space_create_variables():
    _, space = get_model_space(N_grid=N_dof, dim_x=d_x)
    variables = space.create_variables()

    assert isinstance(variables, tuple) and all(
        isinstance(var, ParamFunction) for var in variables
    )

    assert len(variables) == 1

    var = variables[0]
    assert var.dims == {"x": 1, "beta": d_x * N_dof, "mu": 0, "t": 0}
    assert var.f_type == "x_beta"

    domain_x, pde = get_one_pde()

    alphas = space.get_intermediate_values(pde)

    x_sampler = TensorizedSampler([DomainSampler(domain_x)], bc=True, model_type="x")
    key = scimba.random.key(0)

    N_COLLOC = 5
    N_BC_COLLOC = 6
    key, x_batches = x_sampler.sample(key, N_COLLOC, N_BC_COLLOC)

    res = scimba.vmap(var, in_axes=(None, 0, None))(
        space, *(x_batches["interior"] + alphas)
    )
    assert res.shape == (N_COLLOC, 1)


def test_neural_operator_approximation_space_unflatten():
    _, space = get_model_space(N_grid=N_dof, dim_x=d_x)

    children, aux_data = space.tree_flatten()
    restored = PhysicNOApproximationSpace.tree_unflatten(aux_data, children)

    assert isinstance(restored, PhysicNOApproximationSpace)


def test_neural_operator_approximation_space_jax_tree_map():
    """Test compatibility with scimba.tree_util.tree_map."""
    _, space = get_model_space(N_grid=N_dof, dim_x=d_x)

    scaled_space = scimba.tree_util.tree_map(
        lambda x: x * 0.9 if isinstance(x, scimba.xp.ndarray) else x, space
    )

    assert isinstance(scaled_space, PhysicNOApproximationSpace)


def test_neural_operator_approximation_space_ravel_pytree():
    """Test compatibility with scimba.ravel."""
    _, space = get_model_space(N_grid=N_dof, dim_x=d_x)

    params, unravel = scimba.ravel(space)
    params_scaled = params * 0.9
    new_space = unravel(params_scaled)

    assert isinstance(new_space, PhysicNOApproximationSpace)
