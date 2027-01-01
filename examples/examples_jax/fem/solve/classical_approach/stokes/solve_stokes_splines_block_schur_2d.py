"""Stokes on the spline Taylor-Hood pair: block preconditioners, iterations flat in h.

    -nu Delta u + grad p = f,   -div u = 0,   u = 0 on the boundary

The spline counterpart of ``solve_stokes_block_preconditioners_2d.py``, the
same manufactured problem and the same ``BlockSchurPreconditioner``; only the
spaces change: velocity ``(S^{3,1})^2`` (C^1 cubic B-splines,
``spline_derham_space(mesh, "h1", 3, regularity=1, out_dim=2)``), pressure
``S^{2,1}`` (C^1 quadratic B-splines), the isogeometric Taylor-Hood pair of
Bressan and Sangalli (velocity one degree up at the SAME regularity).

``A^-1`` is one V-cycle on the vector spline hierarchy (knot insertion,
Galerkin coarse levels), ``M_p^-1`` the exact fast diagonalisation of the
pressure mass (``FastDiagonalisationInverse``; eight Jacobi-Chebyshev steps on
Wathen's element bound give 88, 138, 151 MINRES iterations at 8, 16, 32 cells,
the bound being loose for quadratic splines, against 46, 52, 55 here); the two
forms below are the block-diagonal one with MINRES and the block-triangular
one with FGMRES.

The pair matters. Measured (``test_spline_interface_check``, dense
``lambda(M_p^-1 B A^-1 B^T)``): ``(S^{3,1})^2 x S^{2,1}`` has the constants as
only kernel and ``beta^2`` = 0.214, 0.208 at 8 x 8, 16 x 16 cells, as Q2/Q1
(0.214, 0.207). The maximal-smoothness pair ``(S^{2,1})^2 x S^{1,0}`` (velocity
smoother than the pressure) has a second kernel mode peaked at the corners and
``beta^2`` = 0.143, 0.071, 0.028 at 4, 8, 16 cells: not uniformly stable, and
the block-preconditioned Krylov counts grow with it (38, 54, 82 MINRES
iterations at 8, 16, 32 cells). The pressure is fixed up to a constant here;
its error is measured mean free.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    FastDiagonalisationInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.smoothers import ChebyshevSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
DIM, NU, TOL = 2, 1.0, 1e-8
N_CELLS = (8, 16, 32)
N_COARSE = 4
U, P = 0, 1


def u_exact(x):
    sx, cx = xp.sin(xp.pi * x[0]), xp.cos(xp.pi * x[0])
    sy, cy = xp.sin(xp.pi * x[1]), xp.cos(xp.pi * x[1])
    return xp.pi * xp.array([sx * sx * sy * cy, -sy * sy * sx * cx])


def p_exact(x):
    return xp.array([xp.cos(xp.pi * x[0]) * xp.sin(xp.pi * x[1])])


def source(x):
    laplacian = xp.trace(scimba.jacfwd(scimba.jacfwd(u_exact))(x), axis1=1, axis2=2)
    return -NU * laplacian + scimba.jacfwd(lambda y: p_exact(y)[0])(x)


def make_mesh(n):
    return cartesian_mesh((n, n), quad_order=5)


def stokes_scheme(mesh):
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", StokesWeakForm(dim=DIM, f=source, viscosity=NU))
    model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(DIM)))
    velocity = spline_derham_space(mesh, "h1", 3, regularity=1, out_dim=DIM)
    pressure = spline_derham_space(mesh, "h1", 2)
    return EllipticSaddleScheme(model, [velocity, pressure])


def velocity_scheme(n_cells):
    model = AbstractPhysicalWeakModel.from_weak_form(
        VectorLaplacianWeakForm(dim=DIM, viscosity=NU),
        dirichlet=lambda x: xp.zeros(DIM),
    )
    space = spline_derham_space(
        make_mesh(int(n_cells[0])), "h1", 3, regularity=1, out_dim=DIM
    )
    return EllipticFEscheme(model, space)


def inverses(scheme, n, sign):
    levels = int(np.log2(n // N_COARSE)) + 1
    hierarchy = build_hierarchy_structured(
        velocity_scheme, (n, n), levels, coarse_blocks="galerkin"
    )
    mg = MG(hierarchy, ChebyshevSmoother(), nu_pre=2, nu_post=2)
    velocity = MultigridInverse.frozen_component(mg, scheme, scheme._initial_dofs(), U)
    mass = FastDiagonalisationInverse(
        EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=DIM)),
            spline_derham_space(scheme.variables_list[P].mesh, "h1", 2),
        )
    )
    return {U: velocity, P: ScaledInverse(mass, sign * NU)}


GRID = (np.arange(60) + 0.5) / 60
POINTS = xp.asarray(
    np.stack(np.meshgrid(GRID, GRID, indexing="ij"), axis=-1).reshape(-1, 2)
)


def fields(dofsl, scheme):
    velocity, pressure = scheme.variables_list
    velocity.dofsl, pressure.dofsl = scheme._split_dofs(dofsl)
    return velocity.evaluate(POINTS), pressure.evaluate(POINTS)[:, 0]


def errors(u_h, p_h):
    u_ref, p_ref = scimba.vmap(u_exact)(POINTS), scimba.vmap(p_exact)(POINTS)[:, 0]
    error_u = float(xp.sqrt(xp.mean(xp.sum((u_h - u_ref) ** 2, axis=-1))))
    error_p = float(
        xp.sqrt(xp.mean(((p_h - p_h.mean()) - (p_ref - p_ref.mean())) ** 2))
    )
    return error_u, error_p


VARIANTS = {
    "block-diagonal + MINRES": ("minres", [U, P], "jacobi", +1.0),
    "block-triangular + FGMRES": ("fgmres", [P, U], "gauss_seidel", -1.0),
}

print(f"Stokes (S^(3,1))^2 x S^(2,1), nu = {NU}, Krylov to {TOL:.0e}")
last = None
for name, (krylov, sweep, mode, sign) in VARIANTS.items():
    for n in N_CELLS:
        scheme = stokes_scheme(make_mesh(n))
        started = time.perf_counter()
        solver = LinearKrylov(
            tol=TOL,
            cg_solver=krylov,
            preconditioner=BlockSchurPreconditioner(
                sweep=sweep, inverses=inverses(scheme, n, sign), mode=mode
            ),
            max_iter_linear=2000,
        )
        dofsl, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
        scimba.block_until_ready(dofsl)
        elapsed = time.perf_counter() - started
        u_h, p_h = fields(dofsl, scheme)
        error_u, error_p = errors(u_h, p_h)
        print(
            f"{name:26s} {n:3d} x {n:<3d} {dofsl.size:6d} DOFs: "
            f"{int(report.n_linear):3d} its, set-up + solve {elapsed:5.1f} s, "
            f"L2 errors u {error_u:.2e}, p {error_p:.2e}"
        )
        last = (u_h, p_h)

u_h, p_h = (np.asarray(a) for a in last)
figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
shape = (GRID.size, GRID.size)
for ax, data, title in zip(
    axes,
    (np.linalg.norm(u_h, axis=1), p_h - p_h.mean()),
    ("|u_h|", "p_h (mean free)"),
):
    image = ax.pcolormesh(GRID, GRID, data.reshape(shape).T, shading="auto")
    figure.colorbar(image, ax=ax, fraction=0.046)
    ax.set_title(f"{title}, {N_CELLS[-1]} x {N_CELLS[-1]} cells")
    ax.set_aspect("equal")
figure.tight_layout()
plt.show()
