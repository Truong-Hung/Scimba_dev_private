"""Linear elasticity on vector B-splines: the Timoshenko-Goodier cantilever.

    -div sigma(u) = 0    in (0, L) x (-D/2, D/2)
    sigma(u) = 2 mu eps(u) + lambda tr(eps(u)) I

The spline counterpart of ``solve_2d_linear_elasticity_cantilever.py``: the
same beam, load, weak form (``LinearElasticityWeakForm``) and side-keyed
boundary conditions (exact displacement on the clamped west end, exact
traction on the east end, free long faces). Only the space changes: a vector
H1 spline field, ``spline_derham_space(mesh, "h1", p, out_dim=2)`` (the same
scalar B-splines per component, a ``"field"`` basis).

The exact solution is a cubic: quadratic C^1 splines converge at order 3 in
L2 (measured 3.1e-5, 3.1e-6, 3.5e-7), cubic C^2 splines contain it (error at
round-off, 1e-11). The solve is CG
preconditioned by a geometric V-cycle on the vector spline hierarchy (knot
insertion, Galerkin coarse levels, Chebyshev smoother); its iterations are
printed per mesh, flat in h.
"""

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
    lame_parameters,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.plots.plots_galerkin import sample_solution

xp = scimba.xp
DIM = 2
LENGTH, DEPTH = 8.0, 1.0
YOUNG, POISSON = 1.0e3, 0.3
LOAD = 1.0
INERTIA = DEPTH**3 / 12.0
MU, LAM = lame_parameters(YOUNG, POISSON, plane_stress=True)


def u_exact(x):
    X, Y = x[0], x[1]
    scale = LOAD / (6.0 * YOUNG * INERTIA)
    u_x = (
        -scale
        * Y
        * ((6.0 * LENGTH - 3.0 * X) * X + (2.0 + POISSON) * (Y * Y - DEPTH**2 / 4.0))
    )
    u_y = scale * (
        3.0 * POISSON * Y * Y * (LENGTH - X)
        + (4.0 + 5.0 * POISSON) * DEPTH**2 * X / 4.0
        + (3.0 * LENGTH - X) * X * X
    )
    return xp.array([u_x, u_y])


def sigma_exact(x):
    jac = scimba.jacfwd(u_exact)(x)
    eps = 0.5 * (jac + jac.T)
    return 2.0 * MU * eps + LAM * xp.trace(eps) * xp.eye(DIM)


def traction(normal):
    n = xp.asarray(normal)
    return lambda x: sigma_exact(x) @ n


class Cantilever(AbstractPhysicalWeakModel):
    """Clamped west (exact displacement), loaded east, free north/south."""

    def __init__(self):
        super().__init__(dim=DIM)
        self.weak_forms = {
            "interior": LinearElasticityWeakForm(dim=DIM, mu=MU, lam=LAM),
        }
        self.boundary_conditions = {
            "west": Dirichlet(u_exact),
            "east": Neumann(traction((1.0, 0.0))),
            "south": Neumann(lambda x: xp.zeros(DIM)),
            "north": Neumann(lambda x: xp.zeros(DIM)),
        }


TO_BEAM = InvertibleFunction(
    lambda x: xp.array([LENGTH * x[0], DEPTH * (x[1] - 0.5)]),
    lambda y: xp.array([y[0] / LENGTH, y[1] / DEPTH + 0.5]),
)


def make_scheme(order, n_cells):
    mesh = Mesh(
        dim=DIM,
        n_cells=tuple(int(n) for n in n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * order + 1),
        mapping=Mapping(mappings=[TO_BEAM]),
        is_identity_mapping=False,
    )
    return EllipticFEscheme(
        Cantilever(), spline_derham_space(mesh, "h1", order, out_dim=DIM)
    )


for order in (2, 3):
    previous = None
    for n_y in (2, 4, 8):
        n_x = int(round(n_y * LENGTH / DEPTH))
        levels = int(np.log2(n_y)) + 1  # coarsest: 8 x 1 cells
        hierarchy = build_hierarchy_structured(
            lambda m, p=order: make_scheme(p, m),
            (n_x, n_y),
            levels,
            coarse_blocks="galerkin",
        )
        scheme = hierarchy.finest.scheme
        solver = LinearKrylov(
            tol=1e-12, preconditioner=MG(hierarchy, ChebyshevSmoother())
        )
        dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
        scheme.variables.dofsl = dofs
        error = l2_error(scheme, u_exact, relative=True)
        rate = "" if previous is None else f" [order {np.log2(previous / error):.2f}]"
        previous = error
        print(
            f"p={order}, {n_x:2d} x {n_y:<2d} cells, {dofs.size:5d} DOFs: relative L2 "
            f"error {error:.2e}{rate}, {int(report.n_linear)} CG iterations"
        )

points, triangles, _ = sample_solution(scheme, n_side=4)
values = np.asarray(scheme.variables.evaluate(xp.asarray(points)))
figure, ax = plt.subplots(figsize=(10, 3))
drawing = ax.tricontourf(points[:, 0], points[:, 1], triangles, values[:, 1], levels=64)
figure.colorbar(drawing, ax=ax, fraction=0.046)
ax.set_title("u_y on the beam, cubic C^2 vector B-splines")
ax.set_aspect("equal")
figure.tight_layout()
plt.show()
