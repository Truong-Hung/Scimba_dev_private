r"""Stationary Boussinesq NS in a differentially heated square cavity.

Geometry: unit square [-1, 1]².

Equations (Boussinesq approximation):

.. math::

    (u \cdot \nabla)u - \nu \Delta u + \nabla p &= \alpha (T - T_\text{ref}) g \\
    \nabla \cdot u &= 0 \\
    (u \cdot \nabla) T - \kappa \Delta T &= 0

Boundary conditions — same structure as the Torch reference:

* west wall:    u = 0,  T = +1  (hot)   — **hard constraint** via post-processing
* east wall:    u = 0,  T = -1  (cold)  — **hard constraint** via post-processing
* north/south:  u = 0               — **hard constraint** via post-processing
*               ∂T/∂n = 0           — **weak** (boundary residual)

Hard constraint implementation (post-processing on network output):

* u, v  → multiplied by φ = (x+1)(1-x)(y+1)(1-y), which vanishes on all walls
* T     → T_net · (1-x²) - x  which gives T(-1)=+1, T(+1)=-1
* p     → unconstrained (pressure is determined up to a constant)

A single ``MODE`` flag selects the approximation-space layout:

* ``"vec"``          — one network, output ``[u_x, u_y, p, T]``
* ``"field_scalar"`` — three networks: one field network for ``u``,
                       one scalar network for ``p``, one scalar network for ``T``
* ``"scalar"``       — four scalar networks: one per variable ``u_x, u_y, p, T``

Uses :class:`NavierStokesThermalND` from
``scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary``.

Reference solution: Taylor-Hood Q2/Q1 for ``(u, p)`` and Q2 for ``T`` on a
24 x 24 mesh, the same equations written as a weak form, solved by Newton with
a dense LU bordered by the gauge ``mean(p) = 0`` (``GaugedNewtonSolver``). It
converges from rest in 13 iterations. Measured against 16 x 16: 2 % at most on
a few probe points. The plot shows the PINN, the FEM solution and their
difference; the FEM pressure is shifted to the PINN's mean, since the pressure
is only defined up to a constant.
"""

import timeit

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import GaugedNewtonSolver
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_residuals import BoundaryResidual
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.elliptic_pde.navier_stokes_stationary import (
    NavierStokesThermalND,
    _extract_u_p_t,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.plots.plots_nd import plot_abstract_approx_space

# ── configuration ─────────────────────────────────────────────────────────────

# "vec"          → one network, output [u_x, u_y, p, T]
# "field_scalar" → three networks: field net for u, scalar nets for p and T
# "scalar"       → four scalar networks: u_x, u_y, p, T
MODE = "vec"

# ENG gradient: False → autodiff of the loss (default path),
# True → analytic J^T r reusing the Gram-matrix Jacobians (MSE losses only).
# Flip this flag and re-run to compare the timings printed at the end.
GRAD_FROM_JACTHETA = True

# ── hyper-parameters ──────────────────────────────────────────────────────────

N_COLLOC = 5000
N_BC_COLLOC = 3000
N_EPOCHS = 150

# physical parameters
nu = 0.01
kappa = 0.01
alpha = 0.1
T_ref = 0.0
gravity = (0.0, -9.81)
body_force = (0.0, 9.81)  # momentum source, absorbed by the pressure

# FEM reference mesh (N_CELLS_FEM x N_CELLS_FEM cells)
N_CELLS_FEM = 24

# Loss weights — interior: [NS_x, NS_y, div, energy]; bc ns: [u_x, u_y, ∂T/∂n]
WEIGHTS = {
    "interior": [1.0, 1.0, 2.0, 1.0],
    "bc ns": [20.0, 20.0, 20.0],
}

# ── hard-constraint post-processing ──────────────────────────────────────────
# Box bounds: x ∈ [a, b],  y ∈ [a, b]
_a, _b = -1.0, 1.0

# phi_sq = (x-a)(b-x)(y-a)(b-y) vanishes on all four walls → u = v = 0 exactly
# T = T_net*(x-a)(b-x) + (-x) satisfies T(-1)=+1, T(+1)=-1


def post_processing_uv(output, x):
    x_, y_ = x[0], x[1]
    phi = (x_ - _a) * (_b - x_) * (y_ - _a) * (_b - y_)
    return scimba.xp.array([output[0] * phi, output[1] * phi])


def post_processing_p(output, x):
    return output  # pressure: unconstrained


def post_processing_t(output, x):
    x_ = x[0]
    return scimba.xp.array([output[0] * (x_ - _a) * (_b - x_) + (-x_)])


def post_processing_vec(output, x):
    x_, y_ = x[0], x[1]
    phi_sq = (x_ - _a) * (_b - x_) * (y_ - _a) * (_b - y_)
    u = output[0] * phi_sq
    v = output[1] * phi_sq
    p = output[2]
    T = output[3] * (x_ - _a) * (_b - x_) + (-x_)
    return scimba.xp.array([u, v, p, T])


def _post_proc_u_scalar(output, x):
    x_, y_ = x[0], x[1]
    phi = (x_ - _a) * (_b - x_) * (y_ - _a) * (_b - y_)
    return scimba.xp.array([output[0] * phi])


# ── boundary-condition residual (weak: ∂T/∂n = 0 on north/south) ─────────────


class NeumannThermalWallBC(BoundaryResidual):
    """No-slip velocity + insulated temperature (∂T/∂n = 0).

    Residual: (u₁, …, u_dim, ∂T/∂n)  with f_rhs = 0.
    u components are already zero by hard constraint; they appear here only
    for structural consistency (size = dim + 1).
    """

    _ns_dim: int = 2
    _ns_mode: str = "vec"

    def __init__(self, domain, dim: int = 2, mode: str = "vec"):
        super().__init__(domain=domain, size=dim + 1, model_type="x", f_rhs=None)
        self._ns_dim = dim
        self._ns_mode = mode

    def construct_residual(self, *vars):
        u, _, T = _extract_u_p_t(vars, self._ns_mode, self._ns_dim)
        grad_T = T.gradient("x")
        n_model = ParamFieldFunction(
            T.dims,
            lambda *args: args[T.argnums["n"]],
            T.f_type,
        )
        dTdn = grad_T.dot(n_model)
        return ParamVecFunction.cat(
            [u.component(i) for i in range(self._ns_dim)] + [dTdn]
        )


# ── domain ────────────────────────────────────────────────────────────────────

key = scimba.random.key(0)


box = [(_a, _b), (_a, _b)]

dx = Square2D(box, is_main_domain=True)
dx.set_boundaries_dict({"bc ns": ["bc north", "bc south"]})

# ── physics model ─────────────────────────────────────────────────────────────

boundaries = dx.get_all_boundaries()

bc_residuals = {
    "bc ns": NeumannThermalWallBC(boundaries["bc ns"], dim=2, mode=MODE),
}


def _f_rhs_gravity(_x):
    return scimba.xp.array([*body_force, 0.0, 0.0])


model = NavierStokesThermalND(
    dx,
    dim=2,
    nu=nu,
    kappa=kappa,
    alpha=alpha,
    T_ref=T_ref,
    gravity=gravity,
    mode=MODE,
    bc_residuals=bc_residuals,
    f_rhs=_f_rhs_gravity,
)

# ── approximation space (depends on MODE) ─────────────────────────────────────

if MODE == "vec":
    nn = MLP(in_size=2, out_size=4, hidden_sizes=[20, 20, 20], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "vec", 4)],
        model_type="x",
        post_processing=post_processing_vec,
    )

elif MODE == "field_scalar":
    nn_uv = MLP(in_size=2, out_size=2, hidden_sizes=[18, 18, 18, 18], key=key)
    nn_p = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16, 16], key=key)
    nn_T = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16, 16], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn_uv, "field", 2), (nn_p, "scalar", 1), (nn_T, "scalar", 1)],
        model_type="x",
        post_processing=[post_processing_uv, post_processing_p, post_processing_t],
    )

else:  # "scalar"
    nn_ux = MLP(in_size=2, out_size=1, hidden_sizes=[15, 15, 15], key=key)
    nn_uy = MLP(in_size=2, out_size=1, hidden_sizes=[15, 15, 15], key=key)
    nn_p = MLP(in_size=2, out_size=1, hidden_sizes=[15, 15, 15], key=key)
    nn_T = MLP(in_size=2, out_size=1, hidden_sizes=[15, 15, 15], key=key)
    space = ApproximationSpace(
        {"x": 2},
        [
            (nn_ux, "scalar", 1),
            (nn_uy, "scalar", 1),
            (nn_p, "scalar", 1),
            (nn_T, "scalar", 1),
        ],
        model_type="x",
        post_processing=[
            _post_proc_u_scalar,
            _post_proc_u_scalar,
            post_processing_p,
            post_processing_t,
        ],
    )

# ── sampler ───────────────────────────────────────────────────────────────────

sampler = TensorizedSampler(
    [DomainSampler(dx)],
    bc=True,
)

# ── training (instrumented: build / compile / steady-state timings) ──────────

t0 = timeit.default_timer()
pinn = Projector(
    model,
    space,
    sampler,
    weights=WEIGHTS,
    grad_from_jactheta=GRAD_FROM_JACTHETA,
)
t_build = timeit.default_timer() - t0

key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)
loss0 = pinn.evaluate_loss(space, sample_dict)
print("initial loss:", loss0)

start = timeit.default_timer()
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC, N_BC_COLLOC)
end = timeit.default_timer()

print(f"\n=== timings (MODE={MODE}, grad_from_jactheta={GRAD_FROM_JACTHETA}) ===")
print(f"build Projector          : {t_build:8.2f} s")
print(
    f"project ({N_EPOCHS} epochs)     : {end - start:8.2f} s"
    f"  ({(end - start) / N_EPOCHS * 1e3:.1f} ms/epoch, compile inclus)"
)
print(f"best loss: {pinn.best_loss}")

# ── FEM reference: Taylor-Hood Q2/Q1 for (u, p), Q2 for T ────────────────────


class BoussinesqWeakForm(AbstractWeakForm):
    """The residual of ``NavierStokesThermalND``, in weak form, on three spaces.

    Momentum ``((u.grad) u, v) + nu (grad u, grad v) - (p, div v)
    + alpha (T - T_ref) (g, v) = (f, v)``, continuity ``-(div u, q) = 0``,
    energy ``((u.grad) T, w) + kappa (grad T, grad w) = 0``. The insulated
    walls (``dT/dn = 0``) are the natural condition of the energy equation.
    """

    def __init__(self, nu, kappa, alpha):
        super().__init__(dim=2)
        self.nu = nu
        self.kappa = kappa
        self.alpha = alpha

    def bilinear_form(self, u, v):
        velocity, pressure, temperature = u
        velocity_test, pressure_test, temperature_test = v
        buoyancy = self.alpha * (temperature - T_ref)
        momentum = [
            velocity.component(i).advection("x", velocity) * velocity_test.component(i)
            + self.nu
            * velocity.component(i)
            .gradient("x")
            .dot(velocity_test.component(i).gradient("x"))
            - pressure * velocity_test.component(i).gradient("x").component(i)
            + gravity[i] * buoyancy * velocity_test.component(i)
            for i in range(2)
        ]
        continuity = -1.0 * (velocity.divergence("x") * pressure_test)
        energy = temperature.advection(
            "x", velocity
        ) * temperature_test + self.kappa * temperature.gradient("x").dot(
            temperature_test.gradient("x")
        )
        return ParamVecFunction.cat([*momentum, continuity, energy])

    def linear_form(self, v):
        velocity_test, pressure_test, temperature_test = v
        return ParamVecFunction.cat(
            [body_force[i] * velocity_test.component(i) for i in range(2)]
            + [0.0 * pressure_test, 0.0 * temperature_test]
        )


fem_mesh = Mesh(
    dim=2,
    n_cells=(N_CELLS_FEM, N_CELLS_FEM),
    ref_quad=UnitSquareTensorized(dim=2, order=4),
    mapping=Mapping(
        mappings=[
            InvertibleFunction(
                lambda x: _a + (_b - _a) * x, lambda y: (y - _a) / (_b - _a)
            )
        ]
    ),
    is_identity_mapping=False,
)


def fem_space(order, out_dim, basis_type):
    return lagrange_space(
        fem_mesh, order, out_dim, basis_type, by_logical=False, dof_map=LagrangeDofMap
    )


fem_velocity = fem_space(2, 2, "field")
fem_pressure = fem_space(1, 1, "scalar")
fem_temperature = fem_space(2, 1, "scalar")

fem_model = AbstractPhysicalWeakModel(dim=2)
fem_model.add_weak_form("main", BoussinesqWeakForm(nu, kappa, alpha))
fem_model.add_boundary_condition("0/boundary", Dirichlet(lambda x: scimba.xp.zeros(2)))
fem_model.add_boundary_condition("2/west", Dirichlet(lambda x: scimba.xp.ones(1)))
fem_model.add_boundary_condition("2/east", Dirichlet(lambda x: -scimba.xp.ones(1)))
fem_scheme = EllipticSaddleScheme(
    fem_model, [fem_velocity, fem_pressure, fem_temperature]
)

# Enclosed flow: the pressure constant is free, fixed by the gauge mean(p) = 0.
n_u, n_p, _ = fem_scheme._dof_sizes
start = timeit.default_timer()
fem_dofs, report = EllipticSaddleScheme.solve_pure(
    fem_scheme, solver=GaugedNewtonSolver(gauge=(n_u, n_u + n_p), tol=1e-9)
)
fem_velocity.dofsl, fem_pressure.dofsl, fem_temperature.dofsl = fem_scheme._split_dofs(
    fem_dofs
)
print(
    f"\nFEM Q2/Q1/Q2 {N_CELLS_FEM}x{N_CELLS_FEM}: {scimba.xp.size(fem_dofs)} DOFs, "
    f"Newton {int(report.n_iter)}, ||F|| {float(report.residual):.1e}, "
    f"{timeit.default_timer() - start:.1f} s"
)

# Errors on a grid; the FEM pressure is shifted to the PINN's mean.
N_GRID = 100
x_lin = np.linspace(_a, _b, N_GRID)
X, Y = np.meshgrid(x_lin, x_lin)
grid = scimba.xp.asarray(np.stack([X.ravel(), Y.ravel()], axis=1))
pinn_on_grid = np.asarray(
    ParamVecFunction.cat(pinn.space.create_variables()).vmap_on_physical_variables()(
        pinn.space, grid
    )
)


def _fem_fields(x):
    return scimba.xp.concatenate(
        [
            fem_velocity.evaluate(x),
            fem_pressure.evaluate(x),
            fem_temperature.evaluate(x),
        ],
        axis=-1,
    )


fem_on_grid = np.array(_fem_fields(grid))  # a writable copy: shifted in place below
pressure_shift = pinn_on_grid[:, 2].mean() - fem_on_grid[:, 2].mean()
fem_on_grid[:, 2] += pressure_shift


def fem_solution(x):
    """``(u_x, u_y, p, T)`` of the FEM reference at ``x``, shape ``(n, 4)``."""
    return scimba.at(_fem_fields(x))[:, 2].add(pressure_shift)


print("relative L2 error of the PINN against the FEM:")
for k, name in enumerate(["u_x", "u_y", "p", "T"]):
    gap = np.linalg.norm(pinn_on_grid[:, k] - fem_on_grid[:, k])
    print(f"  {name}: {gap / np.linalg.norm(fem_on_grid[:, k]):.2e}")

# ── visualisation ─────────────────────────────────────────────────────────────


def velocity_norm(*vars):
    u, _, _ = _extract_u_p_t(vars, MODE, 2)
    return scimba.xp.sqrt << u.dot(u)


def fem_velocity_norm(*vars):
    """``|u|`` of the FEM reference, as a function of ``x`` like ``velocity_norm``."""
    u, _, _ = _extract_u_p_t(vars, MODE, 2)
    return ParamScalarFunction(
        u.dims,
        lambda *args: scimba.xp.linalg.norm(
            fem_velocity.evaluate(args[u.argnums["x"]][None, :]), axis=-1
        ),
        u.f_type,
    )


plot_abstract_approx_space(
    pinn.space,
    dx,
    components=[0, 1, 2, 3],
    loss=pinn.losses,
    solution=fem_solution,
    error=fem_solution,
    additional_scalar_functions={"$\\|u\\|_2$": velocity_norm},
    additional_scalar_solutions={"$\\|u\\|_2$": fem_velocity_norm},
    draw_contours=True,
    n_drawn_contours=20,
    loss_groups=["bc", "interior"],
)
plt.show()
