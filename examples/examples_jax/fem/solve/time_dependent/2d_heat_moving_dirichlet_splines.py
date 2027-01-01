"""The heat equation on quadratic B-splines with a moving Dirichlet datum.

    du/dt - Delta u = f   on (0, 1)^2,     u = g(t) on the boundary
    u(x, y, t) = sin(pi x) sin(pi y) exp(-2 pi^2 t) + t (x + y),   f = x + y

The spline counterpart of ``2d_heat_equation_unstructured_disk.py``: the same
``TimeDiscreteFEscheme``, weak form and boundary machinery, only the space
changes (``spline_derham_space(mesh, "h1", 2)``, C^1 quadratic B-splines).

* The initial condition is the constrained L2 projection (``initialize``).
* ``dirichlet_factory`` gives ``g(t)``; it is re-imposed (projected on the
  boundary DOFs, which are not point values for splines) at every stage time.
* Every stage solve is preconditioned by the exact fast diagonalisation of its
  Kronecker operator (``FastDiagonalisationPreconditioner``): the mass ``M``
  for the explicit RK4 stages, ``M + a_ii dt K`` for the SDIRK stages of
  Alexander's scheme. One Krylov iteration per stage.

Printed: the L2 error at the final time for both schemes (measured 5e-5 for
both, the spatial error) and the iterations of a probe stage solve (<= 1).
"""

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import spline_derham_space
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
    stage_scheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import (
    FastDiagonalisationPreconditioner,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.plots.plots_galerkin import sample_solution
from scimba_jax.time_discrete.butcher_tableau import (
    build_alexander_tableau,
    build_rk4_tableau,
)

xp = scimba.xp
N, P = 16, 2
T_END = 0.05


def exact(t):
    def u(x):
        decay = xp.exp(-2.0 * np.pi**2 * t)
        bump = xp.sin(np.pi * x[..., 0]) * xp.sin(np.pi * x[..., 1])
        return xp.reshape(bump * decay + t * (x[..., 0] + x[..., 1]), (1,))

    return u


def f(x):
    return xp.reshape(x[0] + x[1], ())


mesh = cartesian_mesh((N, N), quad_order=P + 2)
space = spline_derham_space(mesh, "h1", P)
form = LaplacianWeakForm(dim=2, f=f)
print(f"{N} x {N} cells, quadratic C^1 B-splines, {space.dofsl.shape[0]} DOFs")

results = {}
for name, tableau, dt, a_ii in (
    ("RK4 (explicit)", build_rk4_tableau(), 2.5e-4, 0.0),
    ("Alexander SDIRK3", build_alexander_tableau(), 2.5e-3, None),
):
    tab = tableau
    if a_ii is None:
        a_ii = float(tab.A_imp[0, 0])
    # the stage operator at fixed dt: its fast diagonalisation, set up once
    reference = stage_scheme(form, space, a_ii, dt, dirichlet=exact(0.0))
    solver = LinearKrylov(
        tol=1e-12, preconditioner=FastDiagonalisationPreconditioner(reference)
    )
    _, report = EllipticFEscheme.solve_pure(reference, solver=solver)
    scheme = TimeDiscreteFEscheme(
        form, space, tab, dt, dirichlet_factory=exact, solver=solver
    )
    nt = int(round(T_END / dt))
    dofs, _ = scheme.solve(scheme.initialize(exact(0.0)), t0=0.0, nt=nt)
    scheme.variables.dofsl = dofs
    final = EllipticFEscheme(scheme._stage_model(form, None), scheme.variables)
    error = l2_error(final, exact(T_END), relative=True)
    results[name] = final
    print(
        f"{name:18s} dt={dt:.1e}, {nt:4d} steps: relative L2 error {error:.2e}, "
        f"stage probe solved in {int(report.n_linear)} Krylov iteration(s)"
    )

figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (name, final) in zip(axes, results.items()):
    points, triangles, values = sample_solution(final, n_side=4)
    drawing = ax.tricontourf(
        points[:, 0], points[:, 1], triangles, values, levels=64, cmap="turbo"
    )
    figure.colorbar(drawing, ax=ax, fraction=0.046)
    ax.set_title(f"{name}, t = {T_END}")
    ax.set_aspect("equal")
figure.tight_layout()
plt.show()
