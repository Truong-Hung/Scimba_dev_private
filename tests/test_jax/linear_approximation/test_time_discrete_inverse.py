"""Reverse mode through the time loops, against a central finite difference.

FEM: a diffusivity ``softplus(MLP(x))`` read through ``get_fields`` in the
spatial weak form, implicit Euler (each stage an adjoint solve). DG: a
constant ``k = exp(log_k)``, explicit RK4 and implicit Euler (its stages a
``GalerkinStage``, solved and differentiated as every stationary Galerkin
problem). Both as in the ``1d_heat_inverse_*`` examples, at the smallest size
that still runs every branch: a handful of cells and steps.
"""

import copy

import jax
import jax.flatten_util
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.time_discrete.butcher_tableau import (
    build_implicit_euler_tableau,
    build_rk4_tableau,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

jax.config.update("jax_enable_x64", True)

X_OBS = scimba.xp.asarray(np.linspace(0.2, 0.8, 4)[:, None])


def u0(x):
    return scimba.xp.sin(scimba.xp.pi * x)


def _basis(n_cells, order, local):
    mesh = cartesian_mesh(n_cells=[n_cells], quad_order=order + 2)
    return AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )


def _readings(variables, history):
    reader = copy.copy(variables)
    reader.dofsl = history[-1]
    return reader.evaluate(X_OBS)[:, 0]


def _check(objective, params):
    active, frozen = auto_partition(params)
    theta, unravel = scimba.ravel(active)

    def f(t):
        return objective(auto_combine(unravel(t), frozen))

    grad = scimba.jit(scimba.grad(f))(theta)
    direction = scimba.random.normal(scimba.random.key(3), theta.shape)
    eps = 1e-5
    fd = (f(theta + eps * direction) - f(theta - eps * direction)) / (2 * eps)
    # measured equal to 8 digits on both (2026-10-23)
    np.testing.assert_allclose(float(grad @ direction), float(fd), rtol=1e-6)
    return int(scimba.xp.size(theta))


class _LearnedDiffusion(AbstractWeakForm):
    def __init__(self, k):
        super().__init__(dim=1)
        self.k = k

    def bilinear_form(self, u, v):
        return self.get_fields()["k"] * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0


def test_grad_through_the_fem_time_loop_with_a_learned_field():
    """The scheme itself is the pytree: the stage forms reach the field.

    Twice through ``jit(grad)`` (in ``_check``, then the finite difference):
    the template stage scheme is concrete and prepared, so no tracer is cached
    and the stage solves keep one structure between solve and adjoint.
    """
    variables = VariablesFE(basis=_basis(6, 1, local_lagrange_basis), nb_variables=1)
    network = MLP(in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    k = ApproximationSpace(
        {"x": 1},
        [(network, "scalar", None)],
        post_processing=lambda *a: scimba.nn.softplus(a[0]),
    )
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=_LearnedDiffusion(k),
        variables=variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.01,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    start = scheme.initialize(u0)

    def objective(scheme) -> NDARRAY_TYPE:
        _, history = scheme.solve(start, t0=0.0, nt=8, no_tqdm=True)
        return scimba.xp.sum(_readings(scheme.variables, history) ** 2)

    n = _check(objective, scheme)
    assert n == sum(
        int(scimba.xp.size(leaf)) for leaf in scimba.tree_util.tree_leaves(network)
    )


class _ConstantDiffusion(AbstractWeakForm):
    log_k: NDARRAY_TYPE = trainable(True)

    def __init__(self, log_k):
        super().__init__(dim=1)
        self.log_k = scimba.xp.asarray(log_k)

    def bilinear_form(self, u, v):
        return scimba.xp.exp(self.log_k) * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0

    def get_fields(self, pde_accessor=None):
        log_k = self.log_k
        return {
            "A": self._wrap_static_field(
                lambda x: scimba.xp.exp(log_k) * scimba.xp.eye(1),
                {"x": 1, "mu": 0},
                lambda pytree, x, u_val=None: scimba.xp.exp(log_k) * scimba.xp.eye(1),
            )
        }


def test_grad_through_the_explicit_dg_time_loop():
    """The explicit RK4 steps are an einsum in a scan: reverse mode goes through."""
    variables = VariablesDG(basis=_basis(6, 1, local_taylor_basis), nb_variables=1)
    scheme = ExplicitTimeDiscreteDGscheme(
        spatial_weak_form_factory=_ConstantDiffusion(np.log(0.8)),
        variables=variables,
        flux=SIPGFlux(sigma=6.0, h=None),
        butcher_tableau=build_rk4_tableau(),
        # stable: RK4 on SIPG at h = 1/6, p = 1 needs dt below about 4e-3 here
        dt=1e-3,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )

    def objective(scheme) -> NDARRAY_TYPE:
        _, history = scheme.solve(scheme.initialize(u0), t0=0.0, nt=8, no_tqdm=True)
        return scimba.xp.sum(_readings(variables, history) ** 2)

    assert _check(objective, scheme) == 1


def test_grad_through_the_implicit_dg_time_loop():
    """Implicit stages through the shared Galerkin solve: the stage adjoints."""
    variables = VariablesDG(basis=_basis(6, 1, local_taylor_basis), nb_variables=1)
    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=_ConstantDiffusion(np.log(0.8)),
        variables=variables,
        flux=SIPGFlux(sigma=6.0, h=None),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=0.01,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )

    def objective(scheme) -> NDARRAY_TYPE:
        _, history = scheme.solve(scheme.initialize(u0), t0=0.0, nt=8, no_tqdm=True)
        return scimba.xp.sum(_readings(variables, history) ** 2)

    assert _check(objective, scheme) == 1


def test_grad_with_a_multigrid_preconditioner_not_differentiated():
    """Krylov + MG in every stage solve: the MG is built on a stop-gradient copy.

    The V-cycle preconditions ``M + dt K`` at ``k = 1``, frozen: it is not the
    operator the stages solve (``k`` is learned), and it does not need to be.
    The gradient still matches the finite difference: nothing differentiates
    through the hierarchy, its smoother or its coarse solve.
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (  # noqa: E501
        EllipticFEschemeMonoSpace,
    )
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
    from scimba_jax.linear_approximation.solvers.smoothers import (
        DampedJacobiSmoother,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
        EllipticWeakForm,
    )

    dt = 0.01

    def stage_operator(n_cells):
        pde = AbstractPhysicalWeakModel.from_weak_form(
            EllipticWeakForm(
                dim=1,
                A=lambda x: dt * scimba.xp.eye(1),
                c=lambda x: scimba.xp.ones(()),
            ),
            dirichlet=lambda x: scimba.xp.zeros(1),
        )
        space = VariablesFE(
            basis=_basis(n_cells[0], 1, local_lagrange_basis), nb_variables=1
        )
        return EllipticFEschemeMonoSpace(pde, space)

    mg = MG(
        build_hierarchy_structured(stage_operator, (8,), 2),
        DampedJacobiSmoother(omega=2.0 / 3.0),
    )
    variables = VariablesFE(basis=_basis(8, 1, local_lagrange_basis), nb_variables=1)
    network = MLP(in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    k = ApproximationSpace(
        {"x": 1},
        [(network, "scalar", None)],
        post_processing=lambda *a: scimba.nn.softplus(a[0]),
    )
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=_LearnedDiffusion(k),
        variables=variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
        solver=NewtonKrylov(tol=1e-12, cg_solver="lax", preconditioner=mg),
    )
    start = scheme.initialize(u0)

    def objective(scheme) -> NDARRAY_TYPE:
        _, history = scheme.solve(start, t0=0.0, nt=8, no_tqdm=True)
        return scimba.xp.sum(_readings(scheme.variables, history) ** 2)

    n = _check(objective, scheme)
    assert n == sum(
        int(scimba.xp.size(leaf)) for leaf in scimba.tree_util.tree_leaves(network)
    )


class _Scale(ScimbaPytree):
    """``x -> a x``, ``a`` learned: the smallest learned geometry."""

    a: NDARRAY_TYPE = trainable(True)

    def __init__(self, a):
        self.a = scimba.xp.asarray([a])

    def __call__(self, x):
        return x * self.a

    def backward(self, y):
        return y / self.a


def _learned_mesh_basis(n_cells, order, local):
    from scimba_jax.linear_approximation.meshes.mesh import Mesh
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

    mesh = Mesh(
        dim=1,
        n_cells=(n_cells,),
        ref_quad=UnitSquareTensorized(dim=1, order=order + 2),
        mapping=Mapping([InvertibleFunction(lambda y: y, lambda z: z), _Scale(1.1)]),
    )
    return AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=order, out_dim=1),
        basis_type="scalar",
    )
