"""Block preconditioners for stationary Navier-Stokes, on two flows.

* ``cavity``: lid-driven cavity, continuation Re = 100 -> 400, Q2/Q1 on
  ``n_cells`` x ``n_cells``, against Ghia et al.;
* ``cylinder``: Schaefer-Turek 2D-1, Re = 20, Q2/Q1 on a curved gmsh mesh,
  drag and lift against the reference (needs the ``mesh`` extra).

Same Newton for every row (``NewtonKrylov``, preconditioner rebuilt at every
iterate, linear steps solved, FGMRES capped at 600 per step, 20 steps), the
block-triangular sweep ``[p, u]`` of ``BlockSchurPreconditioner`` unless
``sweep="lu"`` (``[u, p, u]``); what changes is how the two diagonal blocks
are inverted:

=========  ===========================================
``schur``  Schur ``S^-1``
=========  ===========================================
mass       ``-nu M_p^-1`` (the Stokes approximation)
pcd        ``-M_p^-1 F_p A_p^-1``
lsc        ``-(B D^-1 B^T)^-1 B D^-1 A D^-1 B^T (B D^-1 B^T)^-1``
=========  ===========================================

and the velocity ``A^-1`` is one V-cycle with ``smoother`` (``schwarz``,
multiplicative on patches, or ``jacobi``, damped point Jacobi).

Measured in the former example (CPU; Newton steps / FGMRES iterations /
time):

=======================  ============================  =================================
row                      cavity, Re 100 -> 400, 32x32  cylinder 2D-1, Re 20, 20 282 DOFs
=======================  ============================  =================================
mass                     9 / 2 744 /  50.0 s           5 / 2 062 /  90.8 s
pcd                      9 / 1 079 /  26.7 s           NO CONVERGENCE (20 / 11 461)
lsc                      9 /   393 /  16.1 s           5 /    88 /  15.1 s
lsc, jacobi              NO CONVERGENCE (24 / 12 099)  5 /    99 /  12.7 s
lsc, lu                  11 / 3 729 / 122.1 s          5 /    80 /  17.6 s
=======================  ============================  =================================

The gap to Ghia is 4.0e-3 and C_D within 4.4e-5 of the reference in every
converged row: the preconditioner changes the cost, never the solution. Each
case breaks a different row:

* PCD is SINGULAR on the channel: with an outflow the pressure has no free
  constant, and its pure-Neumann ``F_p`` kills the constants (an eigenvalue
  at -4e-10 in ``S_hat^-1 S``). LSC reads its boundary behaviour off ``B``
  and serves both cases -- the only row that does;
* damped Jacobi is no smoother for convection: fine at Re = 20, no
  convergence at Re = 400, where Schwarz holds;
* the block LU is NOT better than the triangular sweep at Re = 400: it
  applies the velocity cycle twice, and that cycle, taken alone, amplifies
  at this Reynolds number (a good preconditioner, not a good solver);
* the Stokes Schur approximation (mass) converges but costs 7 to 23 times
  LSC's iterations.

Former example:
``fem/solve/classical_approach/compare_navier_stokes_preconditioners_2d.py``.
"""

from __future__ import annotations

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov, natural_continuation
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    LSCInverse,
    MultigridInverse,
    PCDInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    build_hierarchy_structured,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
    PressureConvectionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

U, P = 0, 1

# Schaefer-Turek 2D-1: channel, cylinder, mean inflow velocity.
LENGTH, HEIGHT, CX, CY, RADIUS, U_MEAN = 2.2, 0.41, 0.2, 0.2, 0.05, 0.2
DRAG_LIFT_REFERENCE = (5.57953523384, 0.010618948146)

# Ghia, Ghia & Shin (1982), u(0.5, y) at Re = 400, walls excluded.
GHIA_Y = np.array([0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5,
                   0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547])  # fmt: skip
GHIA_U_400 = np.array([0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256,
                       0.02135, -0.11477, -0.17119, -0.32726, -0.24299, -0.14612,
                       -0.10338, -0.09266, -0.08186])  # fmt: skip


# ── Module-level functions, never lambdas ────────────────────────────────────
# A basis, a mapping and a boundary condition keep their function in the
# pytree's aux_data, compared by IDENTITY: a lambda built per call makes every
# level and every Reynolds number a new treedef, and everything recompiles.


def identity(x):
    """The identity mapping of the unit square."""
    return x


def zero_velocity(x):
    """A no-slip wall."""
    return scimba.xp.zeros(2)


def lid(x):
    """The lid velocity (1, 0), corners excluded; zero on the other walls."""
    on_lid = (x[1] > 1.0 - 1e-12) & (x[0] > 1e-12) & (x[0] < 1.0 - 1e-12)
    return scimba.xp.array([scimba.xp.where(on_lid, 1.0, 0.0), 0.0])


def inflow(x):
    """The parabolic Schaefer-Turek inflow, mean velocity ``U_MEAN``."""
    return scimba.xp.array([6.0 * U_MEAN * x[1] * (HEIGHT - x[1]) / HEIGHT**2, 0.0])


def velocity_space(mesh, unstructured):
    """The Q2 velocity space on ``mesh``."""
    dof_map = UnstructuredNodalDofMap if unstructured else LagrangeDofMap
    return lagrange_space(mesh, 2, 2, "field", dof_map=dof_map)


def pressure_space(mesh, unstructured):
    """The Q1 pressure space on ``mesh``."""
    dof_map = UnstructuredNodalDofMap if unstructured else LagrangeDofMap
    return lagrange_space(mesh, 1, dof_map=dof_map)


# ── The two flows ────────────────────────────────────────────────────────────


def _square(n):
    return Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )


def cavity(n_cells, re):
    """The lid-driven cavity: velocity Dirichlet on every side, enclosed."""
    mesh = _square(n_cells)
    n_levels = int(np.log2(n_cells // 4)) + 1

    def hierarchy(factory):
        return build_hierarchy_structured(
            lambda cells: factory(_square(cells[0])), (n_cells, n_cells), n_levels
        )

    return dict(
        velocity=velocity_space(mesh, False),
        pressure=pressure_space(mesh, False),
        dirichlet={"0/boundary": lid},
        velocity_sides=("boundary",),
        hierarchy=hierarchy,
        unstructured=False,
        enclosed=True,
        reynolds=(100.0, re) if re > 100.0 else (re,),
        nu_re=1.0,  # nu = nu_re / Re
    )


def cylinder(re):
    """Schaefer-Turek 2D-1: inflow, walls, cylinder Dirichlet; free outflow."""
    from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
    from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy

    def size(x, y):
        return 0.06 * (0.35 + 0.65 * min(1.0, np.hypot(x - CX, y - CY) / 0.5))

    macro = macro_mesh_from_loops(
        np.array([[0, 0], [LENGTH, 0], [LENGTH, HEIGHT], [0, HEIGHT]], float),
        holes=[ExactCircle(CX, CY, RADIUS)],
        order=2,
        mesh_size=size,
        smooth=False,
    )
    levels = mesh_hierarchy(macro, n_levels=2)
    cache = {}

    def mesh_of(level):
        if id(level) not in cache:
            mesh = UnstructuredMesh.from_macro_mesh(
                level, UnitSquareTensorized(dim=2, order=4)
            )
            mesh.label_boundary("inlet", lambda p: p[:, 0] < 1e-6)
            mesh.label_boundary("outlet", lambda p: p[:, 0] > LENGTH - 1e-6)
            mesh.label_boundary(
                "walls", lambda p: (p[:, 1] < 1e-6) | (p[:, 1] > HEIGHT - 1e-6)
            )
            mesh.label_boundary(
                "cylinder",
                lambda p: np.hypot(p[:, 0] - CX, p[:, 1] - CY) < 1.5 * RADIUS,
            )
            cache[id(level)] = mesh
        return cache[id(level)]

    mesh = mesh_of(levels.finest)

    def hierarchy(factory):
        return build_hierarchy_nested(lambda level: factory(mesh_of(level)), levels)

    return dict(
        velocity=velocity_space(mesh, True),
        pressure=pressure_space(mesh, True),
        dirichlet={
            "0/inlet": inflow,
            "0/walls": zero_velocity,
            "0/cylinder": zero_velocity,
        },
        velocity_sides=("inlet", "walls", "cylinder"),
        hierarchy=hierarchy,
        unstructured=True,
        enclosed=False,
        reynolds=(re,),
        nu_re=U_MEAN * 2.0 * RADIUS,  # Re = U_mean D / nu, D = 2 RADIUS
    )


# ── The preconditioner of one row ────────────────────────────────────────────


def _mass_scheme(space):
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2)), space
    )


def preconditioner(case, nu, schur, smoother, sweep):
    """``BlockSchurPreconditioner`` for one row of the table."""
    velocity, pressure = case["velocity"], case["pressure"]
    unstructured = case["unstructured"]

    def velocity_scheme(mesh):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", VectorLaplacianWeakForm(dim=2))
        for side in case["velocity_sides"]:
            model.add_boundary_condition(side, Dirichlet(zero_velocity))
        return EllipticFEscheme(model, velocity_space(mesh, unstructured))

    def pressure_laplacian(mesh):
        form = PressureConvectionDiffusionWeakForm(velocity, None, 1.0, delta=1e-6)
        return EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(form),
            pressure_space(mesh, unstructured),
        )

    velocity_smoother = (
        DampedJacobiSmoother(omega=2.0 / 3.0) if smoother == "jacobi" else Schwarz()
    )
    velocity_inverse = MultigridInverse(
        MG(case["hierarchy"](velocity_scheme), velocity_smoother), component=U
    )
    laplacian = MultigridInverse(
        MG(
            case["hierarchy"](pressure_laplacian), DampedJacobiSmoother(omega=2.0 / 3.0)
        ),
        constant=True,
    )
    if schur == "mass":
        schur_inverse = ScaledInverse(ChebyshevInverse(_mass_scheme(pressure)), -nu)
    elif schur == "pcd":
        convection = EllipticFEscheme(
            AbstractPhysicalWeakModel.from_weak_form(
                PressureConvectionDiffusionWeakForm(
                    velocity, scimba.xp.zeros_like(velocity.dofsl), viscosity=nu
                )
            ),
            pressure,
        )
        schur_inverse = PCDInverse(
            ChebyshevInverse(_mass_scheme(pressure)),
            laplacian,
            convection,
            project_mean=case["enclosed"],
        )
    else:
        diagonal = (
            1.0
            / ChebyshevInverse(
                _mass_scheme(velocity), degree=1, bounds=(1.0, 2.0)
            ).inverse_diagonal
        )
        schur_inverse = LSCInverse(
            diagonal,
            # A pure-Neumann A_p is only a sound CG preconditioner for an
            # enclosed flow; with an outflow the inner CG goes unpreconditioned.
            laplace_inverse=laplacian if case["enclosed"] else None,
            rtol=1e-4,
            max_iter=500,
            project_mean=case["enclosed"],
        )
    return BlockSchurPreconditioner(
        sweep=[U, P, U] if sweep == "lu" else [P, U],
        inverses={U: velocity_inverse, P: schur_inverse},
    )


def navier_stokes(case, nu, with_obstacle=True):
    """The Taylor-Hood scheme; without the obstacle rows for the forces."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", NavierStokesWeakForm(dim=2, viscosity=nu))
    for key, value in case["dirichlet"].items():
        if with_obstacle or "cylinder" not in key:
            model.add_boundary_condition(key, Dirichlet(value))
    return EllipticSaddleScheme(model, [case["velocity"], case["pressure"]])


# ── Against the references ───────────────────────────────────────────────────


def ghia_gap(case, scheme, dofsl):
    """Largest gap to Ghia's u(0.5, y) at Re = 400."""
    velocity = case["velocity"]
    velocity.dofsl = scheme._split_dofs(dofsl)[U]
    points = scimba.xp.stack(
        [0.5 * scimba.xp.ones(GHIA_Y.size), scimba.xp.asarray(GHIA_Y)], -1
    )
    return float(np.abs(np.asarray(velocity.evaluate(points))[:, 0] - GHIA_U_400).max())


def drag_lift_errors(case, dofsl, nu):
    """Relative errors of C_D and C_L, from the residual on the cylinder rows."""
    free = navier_stokes(case, nu, with_obstacle=False)
    residual = type(free)._assembly_scheme_pure(free, dofsl)
    nodes = np.asarray(case["velocity"].boundary_dofs("cylinder"))
    force = -np.asarray(free._split_dofs(residual)[U])[nodes].sum(axis=0)
    drag, lift = 2.0 / (U_MEAN**2 * 2.0 * RADIUS) * force
    ref_drag, ref_lift = DRAG_LIFT_REFERENCE
    return abs(drag - ref_drag) / ref_drag, abs(lift - ref_lift) / ref_lift


# ── One row ──────────────────────────────────────────────────────────────────


def run_row(case_name, n_cells, re, schur, smoother, sweep):
    """Solve one flow with one preconditioner; what the objective reads.

    Returns:
        ``residual`` (final ``||F||``), Newton and FGMRES counts summed over
        the continuation, DOFs, convergence, and the gap to the reference
        (``nan`` where it does not apply or the solve did not converge).
    """
    case = cavity(n_cells, re) if case_name == "cavity" else cylinder(re)
    last = {}  # the last solve, refused or not: what the row reports

    def solve_at(step_re, dofsl):
        nu = case["nu_re"] / step_re
        scheme = navier_stokes(case, nu)
        solver = NewtonKrylov(
            max_iter=20,
            tol=1e-8,
            cg_solver="fgmres:60",
            preconditioner=preconditioner(case, nu, schur, smoother, sweep),
            max_iter_linear=600,
            rebuild_preconditioner=True,
            forcing="none",
        )
        dofsl, report = EllipticSaddleScheme.solve_pure(
            scheme, dofsl_init=dofsl, solver=solver
        )
        dofsl = scimba.block_until_ready(dofsl)
        last.update(scheme=scheme, nu=nu, dofsl=dofsl, report=report)
        return dofsl, report

    reynolds = case["reynolds"]
    # the case's Re exactly: each a stop, and a refused step is not split (a
    # preconditioner that fails is measured, not rescued)
    step = max(np.diff(reynolds), default=1.0)
    try:
        path = natural_continuation(
            solve_at,
            reynolds[0],
            reynolds[-1],
            step=step,
            min_step=step,
            stops=tuple(reynolds[1:-1]),
        )
        n_newton, n_krylov = path.total("n_iter"), path.total("n_linear")
        converged = path.stopped == "end"
    except RuntimeError:  # not even the first Re converged
        n_newton, n_krylov = int(last["report"].n_iter), int(last["report"].n_linear)
        converged = False
    scheme, nu, dofsl, report = (last[k] for k in ("scheme", "nu", "dofsl", "report"))
    gap = drag = lift = float("nan")
    if converged and case_name == "cavity" and re == 400.0:
        gap = ghia_gap(case, scheme, dofsl)
    if converged and case_name == "cylinder":
        drag, lift = drag_lift_errors(case, dofsl, nu)
    return dict(
        residual=float(report.residual),
        n_newton=n_newton,
        n_krylov=n_krylov,
        n_dofs=int(scimba.xp.size(dofsl)),
        converged=converged,
        ghia_gap=gap,
        drag_error=drag,
        lift_error=lift,
    )
