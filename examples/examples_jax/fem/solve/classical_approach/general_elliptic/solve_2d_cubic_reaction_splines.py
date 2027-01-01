"""A nonlinear Poisson problem on cubic B-splines: Newton-Krylov with a V-cycle.

    -Delta u + u^3 = f   on (0, 1)^2,     u = g != 0 on the boundary
    u(x, y) = 1 + sin(pi x) sin(2 pi y) + x y / 2

The weak form (``NLEllipticWeakForm``), the Dirichlet condition and the
Newton-Krylov solver are the ones a Lagrange space uses; only the space is
``spline_derham_space(mesh, "h1", 3)`` (C^2 cubic B-splines). The Dirichlet
datum is imposed on the boundary DOFs by trace collocation (spline boundary
DOFs are not point values), the solve works on the lifted unknown.

Each Newton step solves ``J du = -F`` by CG preconditioned by a geometric
V-cycle on the spline hierarchy (B-spline knot insertion, Galerkin coarse
levels), set up once at the first iterate. The Krylov iterations per Newton
step stay flat when the mesh is refined (measured: 4 Newton steps and 51, 47
CG iterations in all at 16 x 16 and 32 x 32 cells; L2 error 9.5e-6, 5.7e-7,
order 4).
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
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.plots.plots_galerkin import sample_solution

xp = scimba.xp
P = 3


def exact(x):
    bump = xp.sin(np.pi * x[..., 0]) * xp.sin(2.0 * np.pi * x[..., 1])
    return xp.reshape(1.0 + bump + 0.5 * x[..., 0] * x[..., 1], (1,))


def f(x):
    bump = xp.sin(np.pi * x[0]) * xp.sin(2.0 * np.pi * x[1])
    return 5.0 * np.pi**2 * bump + exact(x)[0] ** 3


def scheme_on(n_cells):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        NLEllipticWeakForm(
            dim=2, A=lambda x, u: xp.eye(2), c=lambda x, u: u[0] ** 2, f=f
        ),
    )
    model.add_boundary_condition("boundary", Dirichlet(exact))
    mesh = cartesian_mesh(tuple(int(n) for n in n_cells), quad_order=P + 2)
    return EllipticFEscheme(model, spline_derham_space(mesh, "h1", P))


for n in (16, 32):
    levels = int(np.log2(n)) - 1  # coarsest: 4 x 4 cells
    hierarchy = build_hierarchy_structured(
        scheme_on, (n, n), levels, coarse_blocks="galerkin"
    )
    scheme = hierarchy.finest.scheme
    solver = NewtonKrylov(
        tol=1e-10,
        max_iter=20,
        cg_solver="lax",
        preconditioner=MG(hierarchy, DampedJacobiSmoother(omega=0.6)),
    )
    dofs, report = EllipticFEscheme.solve_pure(scheme, solver=solver)
    scheme.variables.dofsl = dofs
    print(
        f"{n:3d} x {n:<3d} cubic C^2 splines, {dofs.size:5d} DOFs: "
        f"{int(report.n_iter)} Newton steps, "
        f"{int(report.n_linear)} preconditioned CG iterations in all, "
        f"relative L2 error {l2_error(scheme, exact, relative=True):.2e}"
    )

points, triangles, values = sample_solution(scheme, n_side=4)
figure, ax = plt.subplots(figsize=(6, 5))
drawing = ax.tricontourf(
    points[:, 0], points[:, 1], triangles, values, levels=64, cmap="turbo"
)
figure.colorbar(drawing, ax=ax, fraction=0.046)
ax.set_title("-Lap u + u^3 = f, cubic B-splines, Newton-Krylov + V-cycle")
ax.set_aspect("equal")
figure.tight_layout()
plt.show()
