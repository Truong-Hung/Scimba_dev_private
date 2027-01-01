"""Anisotropic diffusion along circular field lines: stage solves and pollution.

Two datasets, one solver (an SDIRK tableau whose every implicit stage is ONE
linear solve of ``M + a_ii dt K`` -- the problems are linear -- by
``LinearKrylov``/CG with a preconditioner).

**disk_2d.** Case 5.3 of https://inria.hal.science/hal-01020955v1/document,
the example ``fem/solve/time_dependent/advanced_examples/
2d_anisotropic_diffusion_disk.py``:

    dT/dt = div(b b^T grad T)   on the unit disk,   T = 0.1 on the circle,
    b = (-y, x) / max(r, 1e-3),   T_0 = 0.1 + 10 exp(-((x - 0.6)^2 + y^2) / 0.02),

to ``T = 1.5``. Isoparametric Q2 (6 Gauss points per direction) on the finest
level of a 2-level nested hierarchy: ``unstructured`` refines once a Gmsh disk
at ``2h``, ``ogrid`` refines ``n/2`` onto ``n`` cells per block edge.
``resolution="fine"`` is the former sweep's (``h = 0.02``, ``n = 30``: 4 500
O-grid cells), ``"coarse"`` the example's (``h = 0.15``, ``n = 6``: 180).
A row is a tableau (Pareschi-Russo or DIRK(4,5), both SDIRK) at ``dt = 1e-3``
and a preconditioner of the stage CG (tol ``1e-10``, cap 300):

==============  ================================================
``none``        plain CG
``jacobi``      the exact diagonal (``coloured_jacobi``)
``mg_jacobi``   2-level V(2,2) multigrid, damped Jacobi (2/3)
``mg_schwarz``  2-level V(2,2) multigrid, multiplicative Schwarz
==============  ================================================

SDIRK at a fixed ``dt``: every stage of every step solves the same operator,
so the preconditioner is built once and is exact for the run. ``error`` is
``||T_h - T_RK4||_L2`` at ``T``, the reference being RK4 on the SAME mesh with
the consistent mass, at ``dt = 0.8 * 2.7853 / lambda_max(M^-1 K)`` (30 power
iterations, inner CG tol ``1e-8``, cap 500), cached on disk (``rk4_cache``)
and computed outside the timed run. ``solve_time`` is the time-stepping solve,
JIT included (what the former sweep timed); benchopt's time adds the
hierarchy and preconditioner set-up. ``scimba.clear_caches()`` opens every row,
so no row inherits another's compilations.

**circular_field_3d.** The 3D counterpart, with ``D_perp > 0``:

    du/dt - div(A grad u) = 0   on [-1, 1]^3,   u = 0 on the boundary,
    A = D_perp I + (D_par - D_perp) b b^T,   b = (-y, x, 0) / sqrt(x^2 + y^2 + eps^2),

``u_0`` a Gaussian of width ``0.16`` at ``(0.6, 0, 0)``, ``D_par = 1``,
``D_perp = 1e-3`` (ratio 1000) or ``2e-2`` (ratio 50), ``eps = 1e-2``,
``T = 1.2`` in 24 Pareschi-Russo steps, Jacobi-preconditioned CG (tol
``1e-11``, cap 600), Lagrange ``Q_order`` with ``order + 2`` Gauss points per
direction (3 at Q1). One row per dataset (Pareschi-Russo, ``jacobi``): this
case measures the discretisation, not the solver. Moments of ``u_h`` read as
a density:

* ``var_z_ratio``: gain of ``Var_z`` over ``2 D_perp t``. ``b_z = 0``
  decouples ``z``, so it must be 1 at any resolution -- a verification;
* ``var_r_ratio``: the same for ``Var_r``. The radial direction is
  perpendicular too, but the mesh is not aligned with the field and parallel
  diffusion leaks into it; ``error = var_r_ratio - 1`` is that pollution;
* ``coherence``: ``|<exp(i theta)>|`` at ``T`` (1 for a blob at one angle, 0
  for a full ring): it must collapse, or the parallel transport never
  happened;
* ``mass_loss``, ``u_min``: absorbed fraction and undershoot.

Measured in the former examples:

* 3D, ``Var_r`` gain over ``2 D_perp t`` (``var_r_ratio``; ``error`` is its
  excess over 1), Q1, strong anisotropy; the excess shrinks like ``O(h^2)``:

  =================  =====  =====  =====  =====
  mesh               12^3   18^3   24^3   32^3
  =================  =====  =====  =====  =====
  ``var_r_ratio``    9.49   5.92   3.88   2.44
  =================  =====  =====  =====  =====

  (``run_test`` re-measured 9.54 at ``12^3``, ratio 1000, on 2026-09-25),
  about 8 s per run at ``24^3`` (15 625 DOFs). ⚠ The variance laws assume
  free space: at ``24^3``, 0.8 % of the mass is absorbed at ratio 1000, but
  16 % at ratio 50 (``sqrt(2 D_perp t) = 0.22`` reaches ``r = 1``), where the
  ratio drops to 0.458 -- it measures the boundary, not the scheme;
* 3D, why Pareschi-Russo and not Crank-Nicolson: on a ``6^3`` mesh, the
  temporal order of Crank-Nicolson falls 2.00, 1.94, 1.61, 1.25 as
  ``lambda_max dt`` grows through 0.01, 0.05, 0.54, 5.40 (A- but not
  L-stable, stage order 1), where Pareschi-Russo holds 2.00; at a coarse
  ``dt`` it undershoots to -2.3e-1 where Pareschi-Russo stays at -2.2e-4;
* 3D, ``eps`` is a resolution constraint: on a manufactured solution the Q1
  spatial rate is 1.69 at ``eps = 1e-2`` (``h = 0.5, 0.25, 0.125``) and 2.01
  at ``eps = 0.2``; 5 Gauss points instead of 3 give 1.72, so it is the
  tensor that is unresolved, not the quadrature. It does not bite here: the
  blob sits where ``|b| = 0.9999`` and never visits the axis;
* 2D, the explicit ``dt`` must come from the operator actually solved: a
  hand-picked ``5e-4`` was unstable, ``T`` reaching about ``1e58`` with the
  consistent mass while every stage solve converged. On a Gmsh disk at
  ``h = 0.1`` (424 cells) the estimate gave ``dt ~ 1.2e-4``, a bisection
  stable at ``1.35e-4`` and divergent at ``1.4e-4``;
* 2D, against an RK4 reference with the LUMPED mass the gap stopped shrinking
  under refinement on both meshes: that plateau is the lumped/consistent
  mass difference, not the implicit schemes -- hence the consistent-mass
  reference. The sweep itself recorded no table: its 16 rows are this
  benchmark's ``run``.

Former examples: ``fem/solve/time_dependent/advanced_examples/
2d_anisotropic_diffusion_disk_preconditioners.py``,
``3d_anisotropic_diffusion_circular_field.py`` (and ``rk4_cache.py``, now
``benchmark_utils/rk4_cache.py``).
"""

from __future__ import annotations

import functools
import time

import numpy as np

import scimba
from benchmark_utils.rk4_cache import cached_arrays
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
    stage_scheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.mapping.macro_mesh import macro_mesh_disk
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy, mesh_hierarchy_ogrid_disk
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_dirk_4_5_tableau,
    build_pareschi_russo_tableau,
    build_rk4_tableau,
)

TABLEAUX = {
    "pareschi_russo": build_pareschi_russo_tableau,
    "dirk45": build_dirk_4_5_tableau,
}
PRECONDITIONERS = ("none", "jacobi", "mg_jacobi", "mg_schwarz")
NAN = float("nan")

# ── disk_2d: the constants of the former examples ────────────────────────────

ORDER = 2
R_MIN = 1e-3
T_BND = 0.1
T_FINAL = 1.5
DT_IMP = 1e-3
# resolution -> (Gmsh mesh size of the finest level, O-grid n of the finest).
RESOLUTIONS = {"coarse": (0.15, 6), "fine": (0.02, 30)}
MG_N_LEVELS = 2
NU_PRE = NU_POST = 2
LINEAR_SOLVE_TOL = 1e-10
LINEAR_SOLVE_MAX_ITER = 300
# The explicit reference: RK4's real-axis stability bound, the root of
# |1+z+z^2/2+z^3/6+z^4/24| = 1, and the power iteration estimating lambda_max.
RK4_STABILITY_BOUND = 2.7853
DT_SAFETY_FACTOR = 0.8
POWER_ITERATIONS = 30
MASS_SOLVE_TOL = 1e-8
MASS_SOLVE_MAX_ITER = 500

# ── circular_field_3d: the constants of the former example ───────────────────

DIM_3D = 3
BOUNDS_3D = [(-1.0, 1.0)] * DIM_3D
AXIS_EPS = 1e-2  # regularisation of b on the z-axis
D_PAR = 1.0
D_PERP = {1000: 1e-3, 50: 2e-2}  # anisotropy D_par / D_perp -> D_perp
R0, SIGMA = 0.6, 0.16  # blob field-line radius and width
T_FINAL_3D, NT_3D = 1.2, 24
LINEAR_SOLVE_TOL_3D = 1e-11
LINEAR_SOLVE_MAX_ITER_3D = 600


# ── Module-level callables, never lambdas ────────────────────────────────────
# A basis, a coefficient and a boundary datum keep their function in the
# pytree's aux_data, compared by IDENTITY: one built per call is a new treedef
# at every row, and everything recompiles.


def disk_tensor(x):
    """``b b^T``, ``b`` the unit azimuthal field, ``r`` floored at ``R_MIN``."""
    r = scimba.xp.maximum(scimba.xp.sqrt(x[0] ** 2 + x[1] ** 2), R_MIN)
    b = scimba.xp.array([-x[1], x[0]]) / r
    return scimba.xp.outer(b, b)


def zero_vector_2d(x):
    """No advection, 2D."""
    return scimba.xp.zeros(2)


def zero_vector_3d(x):
    """No advection, 3D."""
    return scimba.xp.zeros(3)


def zero_scalar(x):
    """No reaction, no source."""
    return scimba.xp.zeros(())


def disk_boundary_value(x):
    """``T = 0.1`` on the circle."""
    return scimba.xp.full((1,), T_BND)


def zero_datum(x):
    """Homogeneous Dirichlet datum."""
    return scimba.xp.zeros(1)


def disk_u0(x):
    """``0.1 + 10 exp(-((x - 0.6)^2 + y^2) / 0.02)``."""
    return T_BND + 10.0 * scimba.xp.exp(-((x[0] - 0.6) ** 2 + x[1] ** 2) / 0.02)


def blob(x):
    """A Gaussian of width ``SIGMA`` at ``(r, theta, z) = (R0, 0, 0)``."""
    return scimba.xp.exp(-((x[0] - R0) ** 2 + x[1] ** 2 + x[2] ** 2) / (2 * SIGMA**2))


def field_direction(x):
    """Azimuthal unit vector about the z-axis, regularised by ``AXIS_EPS``."""
    return scimba.xp.array([-x[1], x[0], 0.0]) / scimba.xp.sqrt(
        x[0] ** 2 + x[1] ** 2 + AXIS_EPS**2
    )


@functools.lru_cache(maxsize=None)
def aligned_tensor(d_perp):
    """``A = D_perp I + (D_par - D_perp) b b^T``, one callable per ``d_perp``."""

    def tensor(x):
        b = field_direction(x)
        return d_perp * scimba.xp.eye(DIM_3D) + (D_PAR - d_perp) * scimba.xp.outer(b, b)

    return tensor


# ── Shared pieces ────────────────────────────────────────────────────────────


def _row(error, solve_time, variables, nt, **moments):
    row = dict(
        error=error,
        solve_time=solve_time,
        n_dofs=int(scimba.xp.size(variables.dofsl)),
        n_mesh_cells=int(variables.mesh.n_cells_total),
        nt=nt,
        var_z_ratio=NAN,
        var_r_ratio=NAN,
        coherence=NAN,
        mass_loss=NAN,
        u_min=NAN,
    )
    row.update(moments)
    return row


def _timed_solve(scheme, dofsl_init, nt):
    """The time-stepping solve, JIT included: ``(dofs at T, seconds)``."""
    start = time.perf_counter()
    dofsl, _ = scheme.solve(dofsl_init, t0=0.0, nt=nt, keep_history=False)
    scimba.block_until_ready(dofsl)
    return dofsl, time.perf_counter() - start


def skip_reason(case, tableau, preconditioner):
    """Why a row is not run, or ``None``.

    Args:
        case: ``"disk_2d"`` or ``"circular_field_3d"``.
        tableau: A key of :data:`TABLEAUX`.
        preconditioner: One of :data:`PRECONDITIONERS`.

    Returns:
        The reason, or ``None`` when the row runs.
    """
    if case == "circular_field_3d" and (
        tableau != "pareschi_russo" or preconditioner != "jacobi"
    ):
        return "the 3D case measures the discretisation: Pareschi-Russo, Jacobi only"
    return None


# ── disk_2d ──────────────────────────────────────────────────────────────────


def disk_weak_form():
    """``a(T, v) = (b b^T grad T, grad v)``, nothing else."""
    return EllipticWeakForm(
        dim=2, A=disk_tensor, b=zero_vector_2d, c=zero_scalar, f=zero_scalar
    )


def disk_variables(macro):
    """Isoparametric Q2 on ``macro``, 6 Gauss points per direction."""
    mesh = UnstructuredMesh(
        nodes=macro.nodes,
        cells=macro.cells,
        ref_quad=UnitSquareTensorized(dim=2, order=2 * ORDER + 2),
        order=ORDER,
    )
    return lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap)


@functools.lru_cache(maxsize=None)
def macro_hierarchy(mesh, resolution):
    """The nested 2-level macro-mesh hierarchy, built once per process.

    Args:
        mesh: ``"unstructured"`` or ``"ogrid"``.
        resolution: A key of :data:`RESOLUTIONS`.

    Returns:
        A ``MeshHierarchy`` whose finest level is the mesh of every row.
    """
    mesh_size, n = RESOLUTIONS[resolution]
    if mesh == "unstructured":
        # No nested ladder exists for a Gmsh disk: a coarser one is refined.
        coarse = macro_mesh_disk(radius=1.0, order=ORDER, mesh_size=2 * mesh_size)
        return mesh_hierarchy(coarse, n_levels=MG_N_LEVELS)
    return mesh_hierarchy_ogrid_disk(
        n_levels=MG_N_LEVELS, radius=1.0, inner=0.5, n=n // 2, order=ORDER
    )


def disk_stage_scheme(macro, a_ii, dt):
    """The stage operator ``M + a_ii dt K`` on ``macro`` (``a_ii = 0``: ``M``)."""
    return stage_scheme(
        disk_weak_form(),
        disk_variables(macro),
        a_ii,
        dt,
        dirichlet=disk_boundary_value,
    )


@scimba.jit
def _power_iterate(k_scheme, m_scheme, dofsl_zero, v0):
    # The schemes are ARGUMENTS: closed over, they would become HLO constants.
    jvp = EllipticFEscheme._make_jvp_base_fn()

    def step(v, _):
        w, _, _ = cg_lax(
            lambda z: jvp(m_scheme, dofsl_zero, z),
            jvp(k_scheme, dofsl_zero, v),
            tol=MASS_SOLVE_TOL,
            max_iter=MASS_SOLVE_MAX_ITER,
        )
        return w / scimba.xp.linalg.norm(w), None

    return scimba.lax.scan(step, v0, None, length=POWER_ITERATIONS)[0]


def stable_rk4_dt(macro):
    """``0.8 * 2.7853 / lambda_max(M^-1 K)``, ``M`` the consistent mass.

    Args:
        macro: The macro-mesh the reference runs on.

    Returns:
        The step, not yet snapped onto ``T_FINAL``.
    """
    m_scheme = disk_stage_scheme(macro, 0.0, 1.0)
    variables = m_scheme.variables
    k_scheme = EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            disk_weak_form(), dirichlet=disk_boundary_value
        ),
        variables,
    )
    dofsl_zero = scimba.xp.zeros_like(variables.dofsl)
    v0 = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=scimba.xp.size(dofsl_zero))
    )
    v = _power_iterate(k_scheme, m_scheme, dofsl_zero, v0 / scimba.xp.linalg.norm(v0))
    jvp = EllipticFEscheme._make_jvp_base_fn()
    lambda_max = float(
        scimba.xp.dot(v, jvp(k_scheme, dofsl_zero, v))
        / scimba.xp.dot(v, jvp(m_scheme, dofsl_zero, v))
    )
    return DT_SAFETY_FACTOR * RK4_STABILITY_BOUND / lambda_max


def _krylov(preconditioner):
    return LinearKrylov(
        preconditioner=preconditioner,
        max_iter_linear=LINEAR_SOLVE_MAX_ITER,
        tol=LINEAR_SOLVE_TOL,
    )


@functools.lru_cache(maxsize=None)
def rk4_reference(mesh, resolution):
    """RK4 on the finest mesh with the consistent mass: the DOFs at ``T_FINAL``.

    Cached in the process and on disk (``rk4_cache``).

    Args:
        mesh: ``"unstructured"`` or ``"ogrid"``.
        resolution: A key of :data:`RESOLUTIONS`.

    Returns:
        The reference DOFs, ``numpy``.
    """
    finest = macro_hierarchy(mesh, resolution).finest
    nt = round(T_FINAL / stable_rk4_dt(finest))
    dt = T_FINAL / nt  # land exactly on T_FINAL
    mesh_size, n = RESOLUTIONS[resolution]
    key = dict(
        version=1,
        case="disk_2d",
        mesh=mesh,
        disk_mesh_size=mesh_size,
        o_grid_n=n,
        order=ORDER,
        mass="consistent",
        dt=dt,
        nt=nt,
        t_final=T_FINAL,
        r_min=R_MIN,
        t_bnd=T_BND,
    )

    def compute():
        probe = disk_stage_scheme(finest, 0.0, dt)
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=disk_weak_form(),
            variables=probe.variables,
            butcher_tableau=build_rk4_tableau(),
            dt=dt,
            dirichlet=disk_boundary_value,
            solver=_krylov(coloured_jacobi(probe)),
        )
        return (_timed_solve(scheme, scheme.initialize(disk_u0), nt)[0],)

    return cached_arrays(key, compute)[0]


def disk_row(mesh, resolution, tableau, preconditioner):
    """One tableau and one stage preconditioner on the disk.

    Args:
        mesh: ``"unstructured"`` or ``"ogrid"``.
        resolution: A key of :data:`RESOLUTIONS`.
        tableau: A key of :data:`TABLEAUX`.
        preconditioner: One of :data:`PRECONDITIONERS`.

    Returns:
        What the objective reads; ``error`` is the L2 gap to RK4 at ``T``.
    """
    scimba.clear_caches()
    butcher = TABLEAUX[tableau]()
    a_ii = float(butcher.A_imp[-1, -1])  # SDIRK: the same at every stage
    nt = round(T_FINAL / DT_IMP)
    dt = T_FINAL / nt
    macro = macro_hierarchy(mesh, resolution)
    if preconditioner.startswith("mg_"):
        hierarchy = build_hierarchy_nested(
            functools.partial(disk_stage_scheme, a_ii=a_ii, dt=dt),
            macro,
            n_levels=MG_N_LEVELS,
        )
        probe = hierarchy.finest.scheme
        smoother = (
            DampedJacobiSmoother(2.0 / 3.0)
            if preconditioner == "mg_jacobi"
            else Schwarz()
        )
        precond = MG(hierarchy, smoother, nu_pre=NU_PRE, nu_post=NU_POST, cycle="V")
    else:
        probe = disk_stage_scheme(macro.finest, a_ii, dt)
        precond = coloured_jacobi(probe) if preconditioner == "jacobi" else None
    variables = probe.variables
    # solver= and not preconditioner=: a pytree preconditioner (MG) loose in
    # the scheme's kwargs would turn max_iter_linear into a tracer.
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=disk_weak_form(),
        variables=variables,
        butcher_tableau=butcher,
        dt=dt,
        dirichlet=disk_boundary_value,
        solver=_krylov(precond),
    )
    dofsl, elapsed = _timed_solve(scheme, scheme.initialize(disk_u0), nt)
    reference = scimba.xp.asarray(rk4_reference(mesh, resolution))
    variables.dofsl = dofsl - reference.reshape(dofsl.shape)
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    values = variables.evaluate_quad(points)
    error = float(scimba.xp.sqrt(scimba.xp.sum(weights[:, :, None] * values**2)))
    return _row(error, elapsed, variables, nt)


# ── circular_field_3d ────────────────────────────────────────────────────────


def moments(variables, dofsl):
    """The transport diagnostics of ``u_h`` read as a density.

    Args:
        variables: The FE space.
        dofsl: The DOFs.

    Returns:
        ``mass``, ``var_z``, ``var_r``, ``coherence`` and ``u_min``.
    """
    variables.dofsl = dofsl
    w, x = variables.mesh.evaluate_mesh_weights_points()
    u = variables.evaluate_quad(x)[:, :, 0]
    z = x[:, :, 2]
    r = scimba.xp.sqrt(x[:, :, 0] ** 2 + x[:, :, 1] ** 2)
    theta = scimba.xp.arctan2(x[:, :, 1], x[:, :, 0])
    mass = scimba.xp.sum(w * u)
    mean_z = scimba.xp.sum(w * u * z) / mass
    mean_r = scimba.xp.sum(w * u * r) / mass
    return dict(
        mass=float(mass),
        var_z=float(scimba.xp.sum(w * u * (z - mean_z) ** 2) / mass),
        var_r=float(scimba.xp.sum(w * u * (r - mean_r) ** 2) / mass),
        coherence=float(
            scimba.xp.abs(scimba.xp.sum(w * u * scimba.xp.exp(1j * theta)) / mass)
        ),
        u_min=float(scimba.xp.min(u)),
    )


def circular_field_row(n_cells, anisotropy, order):
    """Release the blob on its field line and integrate to ``T_FINAL_3D``.

    Args:
        n_cells: Cells per direction.
        anisotropy: ``D_par / D_perp``, a key of :data:`D_PERP`.
        order: Lagrange degree.

    Returns:
        What the objective reads; ``error`` is ``var_r_ratio - 1``.
    """
    scimba.clear_caches()
    d_perp = D_PERP[anisotropy]
    mesh = cartesian_mesh(
        n_cells=(n_cells,) * DIM_3D, quad_order=order + 2, bounds=BOUNDS_3D
    )
    variables = lagrange_space(mesh, order, by_logical=False)
    weak_form = EllipticWeakForm(
        dim=DIM_3D,
        A=aligned_tensor(d_perp),
        b=zero_vector_3d,
        c=zero_scalar,
        f=zero_scalar,
    )
    butcher = build_pareschi_russo_tableau()
    dt = T_FINAL_3D / NT_3D
    probe = stage_scheme(
        weak_form, variables, float(butcher.A_imp[-1, -1]), dt, dirichlet=zero_datum
    )
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=weak_form,
        variables=variables,
        butcher_tableau=butcher,
        dt=dt,
        dirichlet=zero_datum,
        solver=LinearKrylov(
            preconditioner=coloured_jacobi(probe),
            max_iter_linear=LINEAR_SOLVE_MAX_ITER_3D,
            tol=LINEAR_SOLVE_TOL_3D,
        ),
    )
    dofsl_init = scheme.initialize(blob)
    initial = moments(variables, dofsl_init)
    dofsl, elapsed = _timed_solve(scheme, dofsl_init, NT_3D)
    final = moments(variables, dofsl)
    analytic = 2 * d_perp * T_FINAL_3D
    var_r_ratio = (final["var_r"] - initial["var_r"]) / analytic
    return _row(
        var_r_ratio - 1.0,
        elapsed,
        variables,
        NT_3D,
        var_z_ratio=(final["var_z"] - initial["var_z"]) / analytic,
        var_r_ratio=var_r_ratio,
        coherence=final["coherence"],
        mass_loss=1.0 - final["mass"] / initial["mass"],
        u_min=final["u_min"],
    )
