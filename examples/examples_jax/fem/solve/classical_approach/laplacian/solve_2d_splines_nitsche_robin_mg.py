"""Face terms on a spline space with a multigrid-preconditioned solve.

    -Delta u = f  on the unit square
    u = sin(pi(x + 1/4)) sin(pi(y + 1/4))

Nitsche (the Dirichlet datum imposed weakly) on the west and south sides,
Robin ``grad u . n + beta u = g`` on the east and north sides: no DOF is held,
the boundary terms alone close the problem. The weak form and the boundary
condition objects are those of a Lagrange space
(``solve_2d_bspline_dirichlet_neumann_robin_nitsche.py`` runs the same
conditions with a direct solve); the space is
``spline_derham_space(mesh, "h1", p)`` and the linear solve is CG
preconditioned by a geometric V-cycle on the spline hierarchy (knot
insertion, Galerkin coarse levels). Printed: the relative L2 error with its
observed order (p + 1 expected) and the CG iterations, flat in h.
"""

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.mesh import side_to_axis
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Nitsche, Robin
from scimba_jax.plots.plots_galerkin import sample_solution

xp = scimba.xp
BETA = 2.0
MESHES = (8, 16, 32, 64)


def u_exact(x):
    return xp.reshape(
        xp.sin(np.pi * (x[..., 0] + 0.25)) * xp.sin(np.pi * (x[..., 1] + 0.25)), (1,)
    )


def source(x):
    return 2.0 * np.pi**2 * u_exact(x)[0]


def robin_data(side):
    axis, is_max = side_to_axis(side)
    sign = 1.0 if is_max else -1.0

    def g(x):
        flux = sign * scimba.grad(lambda y: u_exact(y)[0])(x)[axis]
        return xp.reshape(flux, (1,)) + BETA * u_exact(x)

    return g


def scheme_on(n_cells, order):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
    for side in ("west", "south"):
        model.add_boundary_condition(
            side, Nitsche(u_exact, sigma=10.0 * order * (order + 1))
        )
    for side in ("east", "north"):
        model.add_boundary_condition(side, Robin(BETA, robin_data(side)))
    mesh = cartesian_mesh(tuple(int(n) for n in n_cells), quad_order=order + 2)
    return EllipticFEscheme(model, spline_derham_space(mesh, "h1", order))


for order in (2, 3):
    previous = None
    for n in MESHES:
        levels = int(np.log2(n)) - 1  # coarsest: 4 x 4 cells
        hierarchy = build_hierarchy_structured(
            lambda m, p=order: scheme_on(m, p), (n, n), levels, coarse_blocks="galerkin"
        )
        scheme = hierarchy.finest.scheme
        solver = LinearKrylov(
            tol=1e-10, preconditioner=MG(hierarchy, ChebyshevSmoother())
        )
        dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
        scheme.variables.dofsl = dofs
        error = l2_error(scheme, u_exact, relative=True)
        rate = "" if previous is None else f" [order {np.log2(previous / error):.2f}]"
        previous = error
        print(
            f"p={order}, {n:2d} x {n:<2d}: relative L2 error {error:.2e}{rate}, "
            f"{int(report.n_linear)} CG iterations"
        )

points, triangles, values = sample_solution(scheme, n_side=4)
figure, ax = plt.subplots(figsize=(6, 5))
drawing = ax.tricontourf(
    points[:, 0], points[:, 1], triangles, values, levels=64, cmap="turbo"
)
figure.colorbar(drawing, ax=ax, fraction=0.046)
ax.set_title("Nitsche (W, S) and Robin (E, N), cubic B-splines")
ax.set_aspect("equal")
figure.tight_layout()
plt.show()
