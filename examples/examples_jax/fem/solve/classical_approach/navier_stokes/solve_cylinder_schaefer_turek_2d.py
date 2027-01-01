"""Flow past a cylinder, Schäfer-Turek benchmark 2D-1 (Re = 20, stationary).

Channel [0, 2.2] x [0, 0.41], cylinder of radius 0.05 centred at (0.2, 0.2),
parabolic inflow of maximum 0.3, no-slip on the walls and the cylinder,
do-nothing outflow (the natural condition of the weak form), nu = 1e-3, so
Re = U_mean D / nu = 20. Reference values (Schäfer & Turek 1996, and the
high-accuracy values of the FEATFLOW benchmark page): C_D = 5.57953523384,
C_L = 0.010618948146, Delta p = p(0.15, 0.2) - p(0.25, 0.2) = 0.11752016697.

Taylor-Hood Q2/Q1 on a curved gmsh mesh (cylinder as an exact circle), nested
1-to-4 refinements for the multigrid. Forces are computed by the RESIDUAL,
not by integrating the stress over the cylinder: the momentum residual of the
solution, assembled with the cylinder left free, summed over the cylinder's
nodes, IS the force the fluid exerts on it (the test function 1 on the
cylinder, 0 elsewhere) -- and it converges at the rate of the energy norm
squared, where a boundary integral of gradients loses an order.

Solver: Newton, FGMRES, block-triangular preconditioner, velocity by one
Schwarz V-cycle, Schur complement by LSC (LSCInverse). Measured, on
20 282 / 79 948 DOFs: 5 / 5 Newton steps, 107 / 115 FGMRES iterations in
total, 17.5 / 72 s; C_D 5.57929 / 5.57925 (4e-5), C_L 0.00941 / 0.01053
(11 % -> 0.8 %), Delta p 0.11837 / 0.11775 (0.7 % -> 0.2 %).

Why these choices (5 418 DOFs, Newton steps / FGMRES iterations):

* PCD, which serves the lid-driven cavity, is SINGULAR here: with an outflow
  the pressure has no free constant, while its pure-Neumann F_p still
  kills the constants -- an eigenvalue at -4e-10 in S_hat^-1 S, and no
  convergence (20 / 11 401). LSC reads its boundary behaviour off B:
  spectrum in [0.098, 2.21];
* the velocity multigrid holds (with the exact Schur complement: 6 / 19);
* the linear steps are solved (forcing="none"), not Eisenstat-Walker's
  0.9 ||F|| at the first step: that one-iteration first step leaves an
  iterate where the LSC-preconditioned system stalls (116, then 600
  iterations per step, no convergence); solved, 5 / 186;
* the multigrid must know which sides are CONSTRAINED: before
  Level.constrained read the Dirichlet sides instead of the whole
  boundary, the 15 outflow nodes were zeroed in the cycle, and one Stokes
  solve took 1 005 FGMRES iterations instead of 64.

Usage: python solve_cylinder_schaefer_turek_2d.py [mesh_size] [n_levels] [--no-plot]
(default 0.06, 2). Needs the optional mesh extra (gmsh). The mesh, the spaces,
the multigrid and the forces are in ``schaefer_turek.py``, shared with the unsteady
example.
"""

import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from schaefer_turek import (
    CX,
    CY,
    NO_SLIP,
    Channel,
    H,
    Inflow,
    L,
    P,
    R,
    U,
    coefficients,
    force_on_cylinder,
    zero_velocity,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.solvers import NewtonKrylov
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    LSCInverse,
    MultigridInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.plots.plots_galerkin import plot_flow_2d

U_MAX, NU = 0.3, 1e-3
ARGS = [a for a in sys.argv[1:] if not a.startswith("-")]
MESH_SIZE = float(ARGS[0]) if len(ARGS) > 0 else 0.06
N_LEVELS = int(ARGS[1]) if len(ARGS) > 1 else 2
REF = dict(drag=5.57953523384, lift=0.010618948146, dp=0.11752016697)

channel = Channel(MESH_SIZE, N_LEVELS)
velocity, pressure = channel.velocity, channel.pressure


def ns_scheme(with_cylinder=True):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", NavierStokesWeakForm(dim=2, viscosity=NU))
    model.add_boundary_condition("0/inlet", Dirichlet(Inflow(U_MAX)))
    for side in NO_SLIP if with_cylinder else ("walls",):
        model.add_boundary_condition(f"0/{side}", Dirichlet(zero_velocity))
    return EllipticSaddleScheme(model, [velocity, pressure])


scheme = ns_scheme()
print(f"mesh: {channel.describe()}")
t0 = time.perf_counter()
velocity_inverse = MultigridInverse(channel.velocity_multigrid(Schwarz()), component=U)
pressure_inverse = LSCInverse(channel.velocity_mass_diagonal(), rtol=1e-4, max_iter=500)
pc = BlockSchurPreconditioner(
    sweep=[P, U], inverses={U: velocity_inverse, P: pressure_inverse}
)
print(f"preconditioner setup: {time.perf_counter() - t0:.1f} s")
solver = NewtonKrylov(
    max_iter=20,
    tol=1e-9,
    cg_solver="fgmres:60",
    preconditioner=pc,
    max_iter_linear=600,
    rebuild_preconditioner=True,
    forcing="none",
)
t0 = time.perf_counter()
dofsl, report = EllipticSaddleScheme.solve_pure(scheme, solver=solver)
scimba.block_until_ready(dofsl)
print(
    f"Newton {int(report.n_iter)}, FGMRES {int(report.n_linear)}, "
    f"||F|| {float(report.residual):.1e}, {time.perf_counter() - t0:.1f} s (compilation included)"
)

# Forces by the residual: the momentum residual on the cylinder's nodes, cylinder left free.
free = ns_scheme(with_cylinder=False)
residual = type(free)._assembly_scheme_pure(free, dofsl)
res_u = free._split_dofs(residual)[U]  # (n_nodes, 2)
force = force_on_cylinder(np.asarray(res_u), channel.cylinder_nodes())
drag, lift = coefficients(force, u_mean=2.0 * U_MAX / 3.0)
velocity.dofsl, pressure.dofsl = free._split_dofs(dofsl)
p_front, p_back = np.asarray(
    pressure.evaluate(scimba.xp.array([[CX - R, CY], [CX + R, CY]]))
)[:, 0]
got = dict(drag=drag, lift=lift, dp=p_front - p_back)
for k in ("drag", "lift", "dp"):
    gap = abs(got[k] - REF[k]) / abs(REF[k])
    print(f"  {k:5s} {got[k]: .6f}   reference {REF[k]: .6f}   relative gap {gap:.2e}")

if "--no-plot" not in sys.argv:
    fig, axes = plot_flow_2d(
        velocity,
        pressure,
        bounds=(0.0, L, 0.0, H),
        n_plot=440,
        inside=lambda x, y: (x - CX) ** 2 + (y - CY) ** 2 > R**2,
        title=(
            f"Schäfer-Turek 2D-1, Re = 20: C_D {got['drag']:.4f}, "
            f"C_L {got['lift']:.4f}, Δp {got['dp']:.4f}"
        ),
        vertical=True,
        show=False,
    )
    for ax in axes:
        ax.add_patch(plt.Circle((CX, CY), R, color="0.6"))
    plt.show()
