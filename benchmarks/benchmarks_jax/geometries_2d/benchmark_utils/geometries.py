"""What a geometry costs, and what a preconditioner buys back -- the machinery.

Every builder, hierarchy and preconditioner of the former example
``examples_jax/fem/solve/classical_approach/benchmark_geometries_2d.py`` lives
here unchanged; the benchopt ``Dataset`` picks a geometry and a size, the
``Solver`` a method, a basis family (Lagrange or B-spline, see ``FAMILY``), a
degree and a preconditioner, and ``measure`` does what one row of the old
table did. The former ``benchmark_splines_2d.py`` was this same bench with
``FAMILY = "bspline"``; it is now the ``family`` parameter of the solver.

Six ways to hand the same kind of problem to the same scheme, at three sizes, so
that the cost of the GEOMETRY can be read apart from the cost of the method::

    1. square, structured Cartesian mesh            -- the fast path, the floor
    2. disk, ONE structured mesh through a mapping  -- what a map costs
    3. disk, unstructured mesh (nested)             -- what stored cells cost
    4. disk, 5 patches, same basis and refinement   -- what patches cost
    5. disk, 5 patches, a different basis in one    -- what a second signature costs
    6. disk, 5 patches, one refined twice as fast   -- what non-conforming costs
    7. disk, 5 patches, C^0: the DOFs are SHARED    -- what Nitsche costs (FEM only)

and, on each of them, the solvers that are supposed to make the size stop
mattering::

    none              CG, unpreconditioned                     -- the baseline
    jacobi            the exact diagonal, read off the blocks    -- 1 matvec
    cheb              Chebyshev-Richardson on D^-1 A            -- 1+d matvecs
    block             one dense block per cell (DG only)        -- 1 matvec
    mg-*              CG preconditioned by ONE multigrid V(2,2) cycle

A symmetric coloured Gauss-Seidel (`gs`) was measured and then removed
(`ColouredGaussSeidel`, 2026-11-18), which is a result rather than an omission.
Matrix-free, a colour cannot be
updated without a matvec, so one application costs `2C-1` of them with C the
colour count of the DOF graph -- 18 to 36 on these six geometries, i.e. 35 to 71
matvecs per Krylov iteration. Measured at 36 864 DOFs: 33 s of solve against 3
to 5 for every other row, hitting the iteration cap on every disk. Gauss-Seidel
is cheap when a matrix row can be read; here there is no matrix, and that is the
whole finding.

Everything else is held equal: DG-SIPG or CG-FEM/Nitsche, Lagrange Q2, the same
penalty, the same matrix-free CG at the same tolerance, and the same protocol.

⚠ Row 7 is the one row that is NOT the same discrete problem as the row above
it, and that is what it is for. Rows 4-6 glue continuous patches WEAKLY, by
Nitsche; row 7 shares the interface DOFs instead, so there is no penalty
constant, no interface term in the residual, and fewer unknowns for the same
cells. Read against row 4 it prices the coupling itself: same geometry, same
patches, same basis, same solvers -- only the gluing differs. It exists for FEM
alone, a broken space having nothing to share.

What rows 4 and 7 say, and it is about CONDITIONING (2026-08-24, CPU M3, Q2,
the same ``n`` -- 10 then 20 -- hence exactly the same cells)::

                row 4, Nitsche              row 7, C^0 (shared)
                2205 dofs   8405 dofs       2041 dofs   8081 dofs
    none         507 iter   1071 iter        253 iter    534 iter
    jacobi       292 iter    498 iter        209 iter    414 iter
    mg-jacobi     27 iter     27 iter         17 iter     18 iter
    solve (mg)   0.13 s      0.56 s          0.08 s      0.35 s

⚠ The unpreconditioned count HALVES, and 4 to 8 % fewer unknowns cannot buy
that: what it buys is at most a few percent. The penalty term is what the
iterations were paying for -- ``sigma/h [u][v]`` with ``sigma = 10 k(k+1)``
grows like ``1/h`` against a stiffness that already does, so Nitsche adds to the
condition number of the very operator it is gluing. Sharing the DOFs removes the
term instead of tuning it. Multigrid absorbs most of the difference, as it
should (27 against 17, both flat in ``h``, which is the claim), so the gap is
one of conditioning and not of optimality -- but it is still a factor 1.6 on the
solve, and it is free.

Reading the columns
-------------------
The question every row answers is **how its numbers grow when the problem is
multiplied by four**::

    iter    Krylov iterations. Flat in h is the multigrid claim; doubling is
            what an unpreconditioned CG does (its condition number is O(1/h^2),
            so its iteration count is O(1/h)).
    setup   Seconds paid ONCE before the first solve: the mesh, and whatever the
            preconditioner factorises, probes or colours. This is where a
            multigrid puts its money -- the coarse level is assembled and LU'd
            here, and a Schwarz smoother extracts its blocks here. ⚠ It
            INCLUDES the compilation of whatever the setup runs (the blocks of
            every level, the geometry): every row starts from an empty jit
            cache (see `measure`), so a hierarchy is compiled once per row, not
            once per table.
    comp    Seconds of XLA compilation (first solve - second solve). A row
            whose preconditioner holds the blocks AND the residual at the
            solve's point (`jacobi`, `mg-*` on a `blocks` scheme -- containers
            included) hands them to the solve, which then traces no assembly
            at all: what is left is the Krylov loop and the cycle. `none` is
            the one row that traces the assembly here, once.
    solve   Seconds of the second solve, everything compiled. For a method of
            optimal complexity this grows like the DOF count -- four times, from
            one column to the next -- and no faster.

⚠ Every solve goes through the same jitted runner, and that is not a detail.
``Galerkin.solve`` reaches ``solve_with_implicit_diff``, a ``custom_vjp`` around
the strategy's forward, and nothing on that path calls ``scimba.jit`` -- so a
second call retraces. Timing "the second solve" without a jitted runner measures
compilation twice and reports it as arithmetic.

⚠ ``scimba.block_until_ready`` on every timed call. JAX dispatches asynchronously,
so a timer stopped at dispatch measures the queue and the work lands in whatever
is measured next -- which makes the FIRST solve look like the cheapest of
several identical ones.

⚠ The rate is not the cost. A sweep of a Schwarz smoother costs one matvec per
colour, a symmetric Gauss-Seidel costs one per colour twice; both buy
ITERATIONS, and only the `solve` column says whether that was worth it. Reading
`iter` alone would rank the most expensive method first.

⚠ CG wants a SYMMETRIC preconditioner, and two rows are only nearly so. The
standalone Gauss-Seidel is symmetrised on purpose (forward sweep, then
backward), which is why it costs ``2C-1`` matvecs and not ``C``. A V-cycle with
a MULTIPLICATIVE smoother -- `mg-schwarz`, `mg-schwarz-cell`, `mg-blockgs` --
is not symmetric either, since pre- and post-smoothing visit the colours in the
same order; the textbook fix is to reverse the order after the coarse
correction. It converges here and the counts below are real, but a row that
stalls or wanders should be read with that in mind before anything else.

The manufactured solutions
--------------------------
Square: ``x(x-1)y(1-y)exp(x+y/2)``, zero on the four sides.

Disk of radius 2: ``(1 - r^2/4)exp(x+y/2)``, zero on the circle. ⚠ Written
``1 - r/2`` it would vanish on the same circle and be C^0 but not C^1 at the
origin, and ``f = -Laplacian(u)`` would then blow up like ``1/r`` there -- a
singular source the quadrature would sample. ``1 - r^2/4`` is the smooth reading
of the same intent.
"""

import dataclasses
import functools
import gc
import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
    local_taylor_basis,
    local_taylor_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.base import solve_with_implicit_diff
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    _cell_dofs,
    _face_neighbours,
)
from scimba_jax.linear_approximation.solvers.preconditioners import (
    coloured_jacobi as jacobi_for,
)
from scimba_jax.linear_approximation.solvers.preconditioners import (
    greedy_colours as _greedy_colours,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    BlockGaussSeidelSmoother,
    BlockJacobiSmoother,
    ChebyshevSmoother,
    DampedJacobiSmoother,
    cell_patches,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.scimba_pytree import ScimbaPytree

DIM = 2
ORDER = 2  # Q2 everywhere, so a cell is 9 DOFs in every row
#: How every scheme of every row applies its Jacobian in the Krylov loop --
#: ``"jvp"`` (the quadrature redone at each product, nothing stored) or
#: ``"blocks"`` (the element matrices assembled once per linearisation, each
#: product a gather + ``einsum`` + scatter). ONE value for the whole file, like
#: ``FAMILY`` and for the same reason: the rows compare geometries, not
#: linearisations. The containers follow their patches and the multigrid its
#: levels, so this is the only place it is written.
LINEARIZATION = "blocks"
RADIUS = 2.0
GEOMETRY_ORDER = 4
CG_TOL = 1e-8
# ⚠ A cap, and it has to be the SAME in every row for the counts to compare.
# Without one, `cg_lax` stops at the problem size, and the Taylor row -- which
# does not converge at these penalties -- would run 49 005 iterations at the
# large size and dominate the whole benchmark. A row that reaches the cap is
# marked `*` and its residual is printed: its `ns/dof/it` is still the cost of a
# matvec, but its `solve` is not the cost of an answer.
MAX_CG = 3000
# ⚠ And a second cap, for the rows whose ITERATION is not one matvec. A
# symmetric Gauss-Seidel costs `2C-1` matvecs (C = 18 to 36 colours here) and a
# V(2,2) cycle costs several sweeps per level: at 3000 iterations those rows
# would run for hours to report a number they reach in twenty. They are capped
# on work rather than on iterations, and a row that hits it is marked `*` all
# the same.
MAX_CG_HEAVY = 300
# Chebyshev: 3 to 6 steps is the useful window -- beyond that the preconditioner
# turns into an approximate direct solver and costs more than it saves.
CHEB_DEGREE = 4
# lam_min = lam_max / CHEB_RATIO. Under-estimating is the safe direction; see
# ChebyshevJacobi.
CHEB_RATIO = 30.0
# V(NU, NU). Two is the usual choice and the one every measurement in
# notes/multigrid_plan.md was taken at.
NU = 2

# How the coarse levels of an `mg-*` row get their blocks. `rediscretised`
# (D12): every level assembles its own element matrices -- and pays their
# trace and compilation, 2.4 s per level on the 5-patch disk at 11 520 DOFs,
# a cost independent of the level's size. `galerkin` (the default, as in the
# library): only the finest level assembles; the others take `P^T A_h P` block
# by block from the level above (`transfer.hierarchy.galerkin_coarse_blocks`),
# which is a few einsums, and are built without stored geometry since nothing
# reads it. On a Cartesian grid the two operators differ in ONE thing, the
# SIPG/Nitsche penalty, doubled on the coarse faces (the fine faces carry
# sigma/h_f where the coarse scheme writes sigma/(2 h_f)). Measured at 10 000
# DOFs, three levels, `mg-jacobi`: setup 16.0 -> 8.5 s on the 5-patch disk,
# 6.0 -> 2.8 s on the mapped disk, 3.2 -> 1.8 s on the square, for iteration
# counts within two of the rediscretised ones (20 -> 16 on the square).
COARSE_BLOCKS = "galerkin"
# DG faces: evaluate the basis ONCE per side and read the trial and test
# expansions off it (True), or let each ask for its own (False). A real
# compile-against-flops trade rather than a free win, measured on the square at
# 36 864 DOFs, 4 levels, total = setup + compile + solve::
#
#     row          shared            separate
#     jacobi       0.8 comp, 3.71 solve, 5.7   1.1, 3.08, 5.4
#     mg-jacobi    4.3 comp, 0.47 solve, 8.8   5.9, 0.45, 10.6
#
# Sharing cuts the interior-face jaxpr by 43 % and the whole DG residual by
# 20 %, and costs about a fifth of the run time of a plain CG: the separate path
# contracts BEFORE differentiating (forward mode on a scalar), the shared one
# differentiates the whole basis and contracts after. Which wins depends on
# whether the row is compilation-bound (every `mg-*`) or iteration-bound
# (`none`, `jacobi`). ⚠ Whole-table setting, never per row: two rows built
# differently are two discretisations and stop being comparable.
# ON by default, on the arithmetic of the whole table rather than of one column.
# Sharing cuts the DG residual's jaxpr by 20 %, which lands on the compilation
# AND on the probing inside `setup`; it costs flops in the solve. Measured at
# 36 864 DOFs, 4 levels, total = setup + comp + solve::
#
#     row               shared        separate
#     mg-jacobi     3.6 + 2.9 + 0.53 = 7.0    5.1 + 4.3 + 0.45 = 9.8
#     mg-cheb                          8.7                       12.0
#     mg-schwarz                       9.8                       12.5
#     none                             5.8                        5.0
#
# What it costs falls on the reference rows -- a thousand iterations of plain or
# diagonally preconditioned CG, which nobody solves anything with -- and what it
# buys falls on every row that is compilation-bound.
#
# ⚠ It was briefly turned off after a `none` row looked 20 % slower; that turned
# out to be the machine being busy (the same code compared against a worktree of
# the previous day's ran SLOWER on the loaded machine). Comparing two runs
# separated by hours measures the machine, not the code.
SHARED_BASIS = True
# Below this, the coarsest level is dense-assembled and LU'd once at setup, and
# each cycle then pays one back-substitution -- 2 500 000 flops at 1 600 DOFs,
# i.e. nothing. The plan's Q5 puts the acceptable range at 2 000-5 000 DOFs, and
# there is no reason to be more careful than that:
#
#   * the LU is O(n^3/3) but paid ONCE (1.3 Gflop at 1 600, under a second);
#   * the dense matrix is 20 MB at 1 600 DOFs, 200 MB at 5 000;
#   * and every level ADDED to avoid it costs a full copy of the residual in the
#     graph, so it is paid in compilation on every row of the table.
#
# Set to 800 first, which put the 100 000-DOF column at five levels for a coarse
# solve of 390 unknowns -- a level of compilation bought to save a factorisation
# that was already free. At 2 000 that column is four levels and 1 562 unknowns.
# What the meshes PRE-COMPUTE from their geometry: `False` nothing,
# `"faces"` the face quadrature (what the DG fluxes read), `"volumes"` the
# first-order model of `F` at the volume points (what
# `local_inverse_expansion` re-derives at each basis evaluation), `"all"` both.
# A module constant rather than an argument: the six rows must be built the
# same way, otherwise the column no longer compares anything.
#
# ⚠ What this choice affects and what it does not, measured on an isolated DG
# assembly (`benchmarks/benchmark_geometry_2d.py`): the GRAPH and the
# COMPILATION drop clearly (-24 % and -31 % on a curved patch), the time per
# iteration much less (-7 to -16 %), and the `setup` goes up. So it is here, on
# a complete solve where setup and compilation appear in separate columns, that
# the balance is really drawn.
STORAGE = None

COARSE_TARGET = 2000


# ── The two manufactured solutions ────────────────────────────────────────────


def _envelope(x):
    return scimba.xp.exp(x[0] + 0.5 * x[1])


def u_square(x):
    return scimba.xp.array([x[0] * (x[0] - 1.0) * x[1] * (1.0 - x[1]) * _envelope(x)])


def u_disk(x):
    """``(1 - r^2/4) exp(...)``: zero on the circle of radius 2, and smooth."""
    return scimba.xp.array([(1.0 - (x[0] ** 2 + x[1] ** 2) / RADIUS**2) * _envelope(x)])


def _source(u_exact):
    def f(x):
        return -scimba.xp.trace(
            scimba.jacfwd(scimba.jacfwd(u_exact))(x), axis1=1, axis2=2
        )

    return f


def g_zero(x):
    return scimba.xp.zeros(1)


# ── The square -> disk map, for row 2 ─────────────────────────────────────────


def _square_to_disk(y):
    """``[0,1]^2 -> disk``, through the elliptical grid map on ``[-1,1]^2``.

    ``x = u sqrt(1 - v^2/2)``, ``y = v sqrt(1 - u^2/2)``: smooth, bijective, and
    it sends the four sides of the square onto the circle -- which is what a
    single structured mesh needs to cover a disk without a hole or a singular
    centre. The polar map would put the whole bottom side on one point, and its
    Jacobian would vanish there.
    """
    u, v = 2.0 * y[..., 0] - 1.0, 2.0 * y[..., 1] - 1.0
    return RADIUS * scimba.xp.stack(
        [u * scimba.xp.sqrt(1.0 - v**2 / 2.0), v * scimba.xp.sqrt(1.0 - u**2 / 2.0)],
        axis=-1,
    )


def _disk_to_square(p):
    """The closed-form inverse of :func:`_square_to_disk`.

    Analytic, so the assembly never runs a Newton to invert the geometry -- the
    thing a block-structured patch cannot avoid and pays for at build time.
    """
    x, y = p[..., 0] / RADIUS, p[..., 1] / RADIUS
    root = scimba.xp.sqrt(2.0)

    def half(a, b, s):
        return 0.5 * scimba.xp.sqrt(
            scimba.xp.maximum(a + s, 0.0)
        ) - 0.5 * scimba.xp.sqrt(scimba.xp.maximum(b - s, 0.0))

    u = half(2.0 + x**2 - y**2, 2.0 + x**2 - y**2, 2.0 * root * x)
    v = half(2.0 - x**2 + y**2, 2.0 - x**2 + y**2, 2.0 * root * y)
    return scimba.xp.stack([0.5 * (u + 1.0), 0.5 * (v + 1.0)], axis=-1)


# ── Spaces, shared between rows so the grouping key can do its job ────────────


#: The basis family of ALL the rows. A module constant rather than an argument:
#: the six rows must be built the same way, otherwise the column no longer
#: compares anything. The mixed-basis rows
#: override it per patch, which is their purpose.
FAMILY = "lagrange"

#: Regularity of a spline basis, ``order - 1`` = maximal continuity. It is what
#: makes the B-spline worthwhile: at equal degree, a C^{p-1} space carries far
#: fewer DOFs than a nodal space (measured Q2 on 16x16: 324 against 1089).
SPLINE_REGULARITY = None  # None => order - 1


def _regularity(order):
    """The effective regularity of a spline basis of degree ``order``."""
    return order - 1 if SPLINE_REGULARITY is None else SPLINE_REGULARITY


@functools.lru_cache(maxsize=None)
def _callables(family, order, regularity=None):
    kwargs = dict(order=order, out_dim=1)
    if family == "bspline":
        return (
            lambda y, i, m: local_bspline_basis(
                y, i, m, regularity=regularity, **kwargs
            ),
            lambda y, i, m: local_bspline_basis_by_logical(
                y, i, m, regularity=regularity, **kwargs
            ),
        )
    if family == "lagrange":
        return (
            lambda y, i, m: local_lagrange_basis(y, i, m, **kwargs),
            lambda y, i, m: local_lagrange_basis_by_logical(y, i, m, **kwargs),
        )
    return (
        lambda y, i, m: local_taylor_basis(y, i, m, **kwargs),
        lambda y, i, m: local_taylor_basis_by_logical(y, i, m, **kwargs),
    )


def _basis(mesh, order, family=None):
    family = family or FAMILY
    regularity = _regularity(order) if family == "bspline" else None
    physical, logical = _callables(family, order, regularity)
    return AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=physical,
        local_basis_by_logical=logical,
        # ⚠ Declared, and not only used: it is what `BSplineDofMap` reads to
        # count the DOFs and what `transfer_between` reads to choose a transfer
        # by knot insertion instead of a nodal injection, which would make no
        # sense on coefficients.
        spline_regularity=regularity,
    )


@functools.lru_cache(maxsize=None)
def _flux(order):
    return SIPGFlux(sigma=10.0 * order * (order + 1))


@functools.lru_cache(maxsize=None)
def _model(u_exact, sides):
    """The Laplacian with Dirichlet on ``sides``; cached so patches share it.

    ⚠ Shared between the LEVELS of a multigrid hierarchy as well, and that is
    required rather than incidental: a hierarchy discretises one problem. What
    must not happen -- and does not, because each level is a separate scheme
    flattened on its own -- is the same model being flattened once per level
    inside a single traced pytree.
    """
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", LaplacianWeakForm(dim=DIM, f=_source(u_exact)))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(g_zero))
    return model


def _scheme(mesh, u_exact, sides, method, order, family=None, scale=None):
    """One patch or one whole domain, as DG or as CG-FEM.

    The two differ in three places and nowhere else: the variables (a block per
    cell against a nodal space), the flux (DG carries one, CG-FEM's coupling is
    Nitsche and lives in the container), and the DOF map an unstructured nodal
    space needs to share its nodes between cells.
    """
    family = family or FAMILY
    model = _model(u_exact, tuple(sides))
    if method == "dg":
        return EllipticDGscheme(
            model,
            VariablesDG(basis=_basis(mesh, order, family), nb_variables=1),
            _flux(order),
            # ⚠ ``True``, which is ``EllipticDGscheme``'s own default and its
            # documented recommendation above ~500 cells -- every row here is
            # well past that. Measured on the 5-patch disk: the JVP compiles in
            # 6.2 s against 8.3 s with ``vmap``, and 11.1 s against 13.6 s on
            # the mixed-refinement row, execution unchanged within noise. The
            # file used to say ``False``, which is the right choice for the
            # hundred-cell meshes it was written on and the wrong one here.
            shared_test_basis=SHARED_BASIS,
            boundary_scale=scale,
            linearization=LINEARIZATION,
        )
    dof_map = UnstructuredNodalDofMap if isinstance(mesh, UnstructuredMesh) else None
    if family == "bspline":
        dof_map = BSplineDofMap
    variables = (
        VariablesFE(basis=_basis(mesh, order, family), nb_variables=1, dof_map=dof_map)
        if dof_map is not None
        else VariablesFE(basis=_basis(mesh, order, family), nb_variables=1)
    )
    return EllipticFEscheme(
        model, variables, boundary_scale=scale, linearization=LINEARIZATION
    )


# ── The six geometries ────────────────────────────────────────────────────────


def _quad(order):
    return UnitSquareTensorized(dim=DIM, order=2 * order + 2)


def _identity(x):
    return x


def case_square(n, method, order):
    """1. The Cartesian fast path: no map, no stored cells, no patches.

    ⚠ The identity map is a module-level function, not a ``lambda`` written
    here: a fresh lambda per build is a different object every time, and the
    mesh's value equality then fails on it -- two identical squares had
    different treedefs, and every level of a hierarchy recompiled its geometry
    and its blocks on every rebuild (12 compilations, 2.4 s at 9 216 DOFs)
    while the mapped disk, whose map is a module function, compiled once.
    """
    mesh = Mesh(
        dim=DIM,
        n_cells=(n, n),
        ref_quad=_quad(order),
        mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
        storage=STORAGE,
    )
    return _scheme(mesh, u_square, ("boundary",), method, order), u_square


def case_mapped_disk(n, method, order):
    """2. One structured mesh, pushed onto the disk by an analytic map."""
    mesh = Mesh(
        dim=DIM,
        n_cells=(n, n),
        ref_quad=_quad(order),
        mapping=Mapping(
            mappings=[InvertibleFunction(_square_to_disk, _disk_to_square)]
        ),
        is_identity_mapping=False,
        storage=STORAGE,
    )
    return _scheme(mesh, u_disk, ("boundary",), method, order), u_disk


def _odd_part(n):
    """``n`` stripped of its factors of 2 -- how coarse this row can be made."""
    n = int(n)
    while n % 2 == 0 and n > 1:
        n //= 2
    return n


@functools.lru_cache(maxsize=3)
def _ogrid_ladder(n):
    """The nested O-grid disk whose finest level has ``n`` cells per block edge.

    ⚠ **Built by REFINEMENT, not by remeshing**, and the difference is the whole
    reason a multigrid can exist on this row. Two meshes generated independently
    at ``h`` and ``h/2`` are not nested: a coarse cell is not the union of fine
    ones, there is no child table, and a prolongation between the two spaces has
    no exact meaning. ``mesh_hierarchy`` splits every cell 1-to-4 in reference
    space instead, which is exact for a degree-``p`` Lagrange quad (the parent
    map restricted to a sub-square is still of bidegree ``p``).

    So the mesh of this row at size ``n`` is: GMSH at the ODD PART of ``n``, then
    refined until it reaches ``n``. That rule depends on ``n`` alone -- not on
    how many multigrid levels someone asked for -- which is what keeps every
    preconditioner in the table solving the SAME discrete problem.

    ⚠ The price, stated in ``mesh_hierarchy``'s own docstring: refinement never
    re-queries the geometry, so the boundary error is frozen at the coarsest
    level. Here that level is an O-grid whose circle is a degree-6 arc, so what
    is frozen is already tiny; on a general GMSH domain it would not be.

    Args:
        n: Cells per block edge at the finest level.

    Returns:
        A :class:`~scimba_jax.mapping.mesh_hierarchy.MeshHierarchy`, coarse
        first, whose finest level has ``n`` cells per block edge.
    """
    base = _odd_part(n)
    refinements = int(round(np.log2(n / base)))
    return mesh_hierarchy(
        macro_mesh_ogrid_disk(radius=RADIUS, n=base, order=GEOMETRY_ORDER),
        n_levels=refinements + 1,
    )


def _unstructured_scheme(macro, method, order):
    """One level of row 3: a scheme on an unstructured (stored-cell) mesh."""
    mesh = UnstructuredMesh.from_macro_mesh(macro, _quad(order), storage=STORAGE)
    return _scheme(mesh, u_disk, ("boundary",), method, order)


def case_unstructured_disk(n, method, order):
    """3. The same disk, with every cell's nodes stored."""
    return _unstructured_scheme(_ogrid_ladder(n)[-1], method, order), u_disk


def _patched_disk(n_cells, method, order, families=None, orders=None, conforming=False):
    """Rows 4-7: the 5-patch O-grid disk, glued at its interfaces.

    ``tol=-1`` describes the straight centre cell with the same Lagrange map as
    the curved petals; together with one shared model and a ``boundary_scale``
    saying which sides each patch really owns, that puts the five patches in ONE
    traced signature. Either alone leaves two.
    """
    macro = macro_mesh_ogrid_disk(
        radius=RADIUS, inner=RADIUS / 2, n=1, order=GEOMETRY_ORDER, tol=-1.0
    )
    block = BlockStructuredMesh(macro, n_cells, _quad(order), storage=STORAGE)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    families = families or [FAMILY] * macro.n_cells
    orders = orders or [order] * macro.n_cells
    schemes = [
        _scheme(
            mesh,
            u_disk,
            every,
            method,
            orders[p],
            families[p],
            scale=[1.0 if s in sides[p] else 0.0 for s in every],
        )
        for p, mesh in enumerate(block.meshes)
    ]
    if method == "dg":
        return (
            BlockStructuredDGscheme(
                block, schemes, interface_geometry=INTERFACE_GEOMETRY
            ),
            u_disk,
        )
    if conforming:
        # ⚠ No flux, on purpose: the patches SHARE their interface DOFs, so the
        # continuity is in the numbering and there is nothing to penalise. It
        # is the only line that changes between the two gluings (same mesh,
        # same patches, same solvers).
        return ConformingBlockStructuredFEscheme(block, schemes, order=orders), u_disk
    # ⚠ CG-FEM patches carry no flux of their own: Nitsche IS the interior
    # penalty flux, written at the interface, so the container is given one.
    return (
        BlockStructuredFEscheme(
            # ⚠ Sized on the HIGHEST order present: a penalty set by the lowest
            # is not coercive on the finest space, and Nitsche loses coercivity
            # silently -- the solve still returns something.
            block,
            schemes,
            flux=SIPGFlux(sigma=10.0 * max(orders) * (max(orders) + 1), h=None),
            interface_geometry=INTERFACE_GEOMETRY,
        ),
        u_disk,
    )


def case_patches_uniform(n, method, order):
    """4. Five patches, one basis, one refinement -- one traced signature."""
    return _patched_disk(n, method, order)


def case_patches_mixed_basis(n, method, order):
    """5. Q1 in the centre, Q2 in the petals: two bases, two signatures.

    ⚠ Mixed ORDERS rather than Taylor-against-Lagrange, so that the row means
    the same thing in both methods: a Taylor basis is modal and has no nodes to
    glue, so a CG-FEM patch cannot carry one. DG could, and the multi-patch
    validation exercises it there.
    """
    return _patched_disk(n, method, order, orders=[1] + [order] * 4)


def case_patches_mixed_refinement(n, method, order):
    """6. The centre refined twice as fast: every interface non-conforming."""
    return _patched_disk([2 * n] + [n] * 4, method, order)


def case_patches_conforming(n, method, order):
    """7. The same five patches, glued C^0 -- the DOFs are shared, not penalised.

    ⚠ To be read against row 4 and nothing else: same geometry, same patches,
    same basis, same refinement, and the only difference is the gluing. The DOF
    count is lower (the interface nodes are counted once instead of twice, and
    four of them are shared by THREE patches), so the columns are not comparable
    at equal ``n`` -- which is why the banner prints the count it actually got.

    ⚠ FEM only. A broken space owns its DOFs per cell, so there is nothing to
    share and the container refuses; ``main`` skips the row rather than printing
    a failure.
    """
    return _patched_disk(n, method, order, conforming=True)


CASES = [
    ("1 square, structured", case_square),
    ("2 disk, structured + mapping", case_mapped_disk),
    ("3 disk, unstructured", case_unstructured_disk),
    ("4 disk, 5 patches", case_patches_uniform),
    ("5 disk, 5 patches, mixed basis", case_patches_mixed_basis),
    ("6 disk, 5 patches, mixed refinement", case_patches_mixed_refinement),
    ("7 disk, 5 patches, C0 (shared DOFs)", case_patches_conforming),
]


# ── The multigrid hierarchy of each geometry ──────────────────────────────────


def hierarchy_for(build, n, method, order, n_levels):
    """Coarsen a geometry ``n_levels`` times, and connect the levels.

    ⚠ **Not memoised between rows, deliberately -- and neither is its
    compilation.** Four ``mg-*`` rows on one geometry do ask for the same
    hierarchy and only differ by their smoother, so caching it makes the table
    finish sooner -- and lies. Nobody solves a problem with four smoothers: a
    real run builds ONE multigrid, and the hierarchy is part of what it costs.
    Cached, the whole build landed on whichever row came first (``mg-jacobi``,
    reading 12.3 s of setup against 9.0 for a Chebyshev that does strictly more
    work) and the others read as free. Measured on the unstructured disk at
    46 080 DOFs, that build is **21.7 s** -- more than every other part of the
    row put together, and precisely the number a `total` column exists to show.

    ⚠⚠ Removing the Python cache was not enough: the JIT cache did the same
    thing one layer down. The blocks of every level are assembled by a jitted
    function memoised per class, so the second row found every executable
    compiled and rebuilt the hierarchy in 0.05 s where the first had paid
    13.5 s and 65 compilations (5-patch disk, 11 520 DOFs). The table then read
    ``mg-jacobi`` at four to five times the setup of ``mg-cheb`` for a smoother
    whose own setup is 0.3 s. `measure` now empties the JIT cache before every
    row, so each one compiles what it uses.

    Two builders, and which one applies is a property of the MESH rather than of
    this benchmark: a Cartesian grid (rows 1, 2) and a patch container (rows
    4-6) are coarsened by dividing their cell counts, and an unstructured mesh
    (row 3) by walking back down its refinement ladder. Everything below --
    which transfer connects two levels, whether the space is broken or nodal,
    whether the DOF vector is a concatenation -- is settled by
    ``transfer_between`` and is not decided here.

    Args:
        build: One of the six geometry builders.
        n: Cells per direction at the FINEST level.
        method: ``"dg"`` or ``"fem"``.
        order: Polynomial degree.
        n_levels: Levels, including the finest.

    Returns:
        A :class:`~scimba_jax.linear_approximation.transfer.hierarchy.Hierarchy`.
    """
    # ⚠ Galerkin coarse levels are built WITHOUT stored geometry: nothing
    # reads it (see `build_hierarchy_structured`'s `coarse_factory`), and a
    # cold 5-patch container costs 2.4 s with it against 0.9 s without.
    # Rediscretised levels assemble, so they keep the run's storage mode.
    galerkin = COARSE_BLOCKS == "galerkin"
    if build is case_unstructured_disk:

        def factory(macro):
            return _unstructured_scheme(macro, method, order)

        return build_hierarchy_nested(
            factory,
            _ogrid_ladder(n),
            n_levels,
            coarse_blocks=COARSE_BLOCKS,
            coarse_factory=_without_storage(factory) if galerkin else None,
        )

    def factory(counts):
        return build(int(counts[0]), method, order)[0]

    return build_hierarchy_structured(
        factory,
        n,
        n_levels,
        coarse_blocks=COARSE_BLOCKS,
        coarse_factory=_without_storage(factory) if galerkin else None,
    )


# The interface GEOMETRY of a container (the face quadrature the coupling reads):
# a Galerkin coarse level never assembles a face, so its coarse factory skips it
# -- measured 0.75 s per level on the 5-patch disk at 100 000 dofs. Like
# `STORAGE`, a module constant the builder reads, flipped by `_without_storage`.
INTERFACE_GEOMETRY = True


def _without_storage(factory):
    """``factory`` run with the module's ``STORAGE`` set to ``False``.

    And ``INTERFACE_GEOMETRY`` too: a Galerkin coarse level reads neither.

    The storage mode is a module constant the six builders read, not an
    argument they take (see `main`); this flips it for one construction and
    puts it back, whatever happens.

    Args:
        factory: A scheme builder.

    Returns:
        The same builder, with storage off while it runs.
    """

    def build(*args):
        global STORAGE, INTERFACE_GEOMETRY
        saved, STORAGE = STORAGE, False
        saved_geometry, INTERFACE_GEOMETRY = INTERFACE_GEOMETRY, False
        try:
            return factory(*args)
        finally:
            STORAGE = saved
            INTERFACE_GEOMETRY = saved_geometry

    return build


# ⚠ `linear_pde=True` everywhere: these problems ARE linear, and it is what
# spares the block smoothers a re-evaluation of their blocks at every setup.
SMOOTHERS = {
    "mg-jacobi": ("damped Jacobi, omega=2/3", lambda: DampedJacobiSmoother(2.0 / 3.0)),
    "mg-cheb": ("Chebyshev", ChebyshevSmoother),
    "mg-schwarz": ("Schwarz, face patches", Schwarz),
    "mg-schwarz-cell": (
        "Schwarz, cell patches",
        lambda: Schwarz(patches=cell_patches),
    ),
    "mg-block": ("block Jacobi (cell)", lambda: BlockJacobiSmoother(linear_pde=True)),
    "mg-blockgs": (
        "block Gauss-Seidel (cell)",
        lambda: BlockGaussSeidelSmoother(linear_pde=True),
    ),
}

# The same cycles in SINGLE precision, under a flexible CG: the multigrid
# rounds its blocks, transfers and coarse factors to float32 once
# (`MG(precision=...)`) while the Krylov, the operator and the solution stay in
# float64. A float32 cycle is not a fixed symmetric operator, so plain CG loses
# its guarantee; FCG (Notay) orthogonalises against the previous direction and
# does not need one. Not in the default table: they answer "what does single
# precision buy", which the float64 row next to them measures.
SINGLE_PRECISION = {"mg-jacobi-f32": "mg-jacobi", "mg-schwarz-f32": "mg-schwarz"}
SMOOTHERS.update({key: SMOOTHERS[base] for key, base in SINGLE_PRECISION.items()})

# The two whose block is a CELL, which only a broken space has: in CG-FEM the
# cells share their nodes, so cell blocks OVERLAP and inverting them is additive
# Schwarz (that is `mg-schwarz-cell`), not a Jacobi. Refused rather than
# silently replaced.
DG_ONLY = ("block", "mg-block", "mg-blockgs")

PRECONDITIONERS = (
    "none",
    "jacobi",
    "cheb",
    "block",
    *SMOOTHERS,
)

DEFAULT_PRECONDITIONERS = (
    "none",
    "jacobi",
    "mg-jacobi",
    "mg-cheb",
    "mg-schwarz",
    "mg-schwarz-cell",
)


# ── Jacobi, for all six geometries and both methods ───────────────────────────
#
# Promoted into `solvers/preconditioners.py` (the multigrid smoothers need the
# same diagonal, and it must exist in CG-FEM as well as in DG). Imported above
# under the names this file already used, so nothing below changed.


class BlockJacobi:
    """A dense block per CELL, inverted once at setup.

    The point of it, against the point-Jacobi above: it still costs exactly ONE
    matvec per Krylov iteration -- the block product is not a matvec -- while
    capturing the whole coupling inside a cell instead of only its diagonal.
    Everything that multiplies the per-iteration cost (Chebyshev, an inner
    Krylov solve) starts with a handicap that CPU measurements have not
    forgiven; a factorisation at setup does not, and in a time-dependent run
    setup is amortised over every step.

    ⚠ DG only, and the reason is structural rather than a missing feature: a DG
    cell owns its DOFs, so the cell blocks are DISJOINT and inverting each one
    is a block-diagonal preconditioner. CG-FEM shares its nodes between cells,
    so cell blocks OVERLAP -- inverting them is additive Schwarz with overlap,
    a different (and stronger, and dearer) object, not a Jacobi.

    Args:
        groups: ``(indices, inverses)`` per block size -- ``indices`` is
            ``(n_blocks, size)`` of global DOFs, ``inverses`` the matching
            ``(n_blocks, size, size)``.
    """

    needs_jacobian = False

    def __init__(self, groups):
        self.groups = groups

    def build(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None):
        groups = self.groups

        def precond(v):
            out = scimba.xp.zeros_like(v)
            for indices, inverses in groups:
                out = scimba.at(out)[indices].set(
                    scimba.xp.einsum("bij,bj->bi", inverses, v[indices])
                )
            return out

        return precond


def _cell_blocks(scheme):
    """Global DOFs of every cell, and which cells are coupled.

    Args:
        scheme: A mono-domain scheme or a container.

    Returns:
        ``(blocks, rows, cols)`` -- one index array per cell, and the coupled
        cell pairs.
    """
    patches = getattr(scheme, "schemes", [scheme])
    blocks, first_of_patch, offset = [], [], 0
    for patch in patches:
        first_of_patch.append(len(blocks))
        dofs = _cell_dofs(patch, offset)
        blocks.extend(dofs)
        offset += int(scimba.xp.size(patch._initial_dofs()))

    rows, cols = [], []
    for patch, first in zip(patches, first_of_patch):
        left, right = _face_neighbours(patch.variables.mesh)
        if scimba.xp.size(left):
            rows.append(first + left)
            cols.append(first + right)

    traces = getattr(scheme, "traces", None)
    if traces is not None and len(traces.patch_left):
        rows.append(
            np.array(
                [
                    first_of_patch[traces.patch_left[f]] + traces.cell_left[f]
                    for f in range(len(traces.patch_left))
                ]
            )
        )
        cols.append(
            np.array(
                [
                    first_of_patch[traces.patch_right[f]] + traces.cell_right[f]
                    for f in range(len(traces.patch_left))
                ]
            )
        )
    empty = np.zeros(0, dtype=int)
    return (
        blocks,
        np.concatenate(rows) if rows else empty,
        np.concatenate(cols) if cols else empty,
    )


def block_jacobi_for(scheme):
    """The cell-block Jacobi of a DG scheme or a DG container.

    The blocks are recovered by the same coloured probing as the diagonal, one
    level up: colour the CELL graph so that two coupled cells never share a
    colour, then probe with "local index ``j`` of every cell of colour ``c``".
    The response at local index ``i`` of such a cell is exactly
    ``A[(cell, i), (cell, j)]`` -- no other cell of that colour reaches it. So
    the whole block-diagonal costs ``n_colours x block_size`` matvecs, about
    forty here, and none of it recurs.

    Args:
        scheme: A DG scheme or a :class:`BlockStructuredDGscheme`.

    Returns:
        A :class:`BlockJacobi`.

    Raises:
        ValueError: If the cell blocks overlap, i.e. the space is continuous.
    """
    zeros = scheme._initial_dofs()
    n_dofs = int(scimba.xp.size(zeros))
    blocks, rows, cols = _cell_blocks(scheme)

    seen = np.concatenate(blocks)
    if len(np.unique(seen)) != len(seen):
        raise ValueError(
            "the cell blocks overlap, so inverting them is additive Schwarz "
            "and not a block Jacobi. A continuous space shares its nodes "
            "between cells; use jacobi_for() there."
        )

    colours = _greedy_colours(len(blocks), rows, cols)
    widths = np.array([len(b) for b in blocks])
    shape = zeros.shape
    jvp_fn = type(scheme)._make_jvp_base_fn()

    # One probe per (colour, local index): a single vmapped call, so the
    # residual is traced once and not once per probe.
    probes, tags = [], []
    for colour in np.unique(colours):
        members = np.where(colours == colour)[0]
        for local in range(int(widths[members].max())):
            probe = np.zeros(n_dofs)
            probe[[blocks[b][local] for b in members if widths[b] > local]] = 1.0
            probes.append(probe)
            tags.append((colour, local))
    probed = np.asarray(
        scimba.block_until_ready(
            scimba.jit(
                scimba.vmap(
                    lambda p: jvp_fn(scheme, zeros, p.reshape(shape)).reshape(-1)
                )
            )(scimba.xp.asarray(np.stack(probes)))
        )
    )

    column_of = {tag: k for k, tag in enumerate(tags)}
    groups = []
    for width in np.unique(widths):
        members = np.where(widths == width)[0]
        indices = np.stack([blocks[b] for b in members])
        dense = np.empty((len(members), width, width))
        for column in range(width):
            rowsof = np.array([column_of[(colours[b], column)] for b in members])
            dense[:, :, column] = probed[rowsof[:, None], indices]
        groups.append(
            (scimba.xp.asarray(indices), scimba.xp.asarray(np.linalg.inv(dense)))
        )
    return BlockJacobi(groups)


class ChebyshevJacobi:
    """Chebyshev-Richardson on the Jacobi-scaled operator, as a preconditioner.

    ``M^-1 v`` is ``degree`` Richardson steps on ``B = D^-1 A`` with the
    Chebyshev step sizes -- the roots of the degree-``d`` Chebyshev polynomial
    mapped onto ``[lam_min, lam_max]``. Running it on ``B`` rather than on ``A``
    is what makes it usable: the spectrum of the Jacobi-scaled operator is far
    tighter, and the polynomial only has to be good on that.

    The first step uses the first Chebyshev root rather than ``1/alpha``: for
    ``degree = 1`` the two coincide, beyond that the exact root set is the
    better polynomial.

    ⚠ It costs ``degree`` matvecs per application, so a CG iteration costs
    ``1 + degree``. Polynomial preconditioning classically buys back about a
    factor ``degree`` on the ITERATION count, which makes it roughly a wash in
    total matvecs -- what it really saves is inner products and
    synchronisations. That is a GPU or distributed argument, not a single-CPU
    one. The `iter` column is therefore not comparable with the other rows
    without multiplying by ``1 + degree``.

    ⚠ ``lam_min`` is a guess and the direction of the error is not symmetric.
    The polynomial multiplies each eigenmode by ``prod(1 - alpha_j lam)``, which
    is at most one on ``[lam_min, lam_max]`` and GREATER than one below
    ``lam_min``. So a ``lam_min`` above the true smallest eigenvalue amplifies
    the modes it left outside, ``p(lam)`` turns negative there, ``M^-1`` stops
    being positive definite, and the outer CG has no reason to converge.
    Under-estimating merely spends some of the degree on an empty interval.

    That is the opposite of the rule for a multigrid SMOOTHER, where one
    deliberately targets ``[lam_max/k, lam_max]`` and leaves the low modes to
    the coarse grid -- there, over-estimating ``lam_min`` is exactly right. Same
    polynomial, opposite advice, because the job is not the same.

    Args:
        inverse_diag: ``1 / diag(A)``, from :func:`jacobi_for`.
        lam_max: Largest eigenvalue of ``D^-1 A``, from a power iteration.
        degree: Number of Richardson steps.
        ratio: ``lam_min = lam_max / ratio``.
    """

    needs_jacobian = False

    def __init__(self, inverse_diag, lam_max, degree=4, ratio=30.0):
        self.inverse_diag = inverse_diag
        self.lam_max = float(lam_max)
        self.degree = degree
        self.ratio = ratio

    def build(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None):
        if jvp_fn is None:
            raise ValueError("ChebyshevJacobi needs a JVP.")
        shape = dofsl.shape
        scale = self.inverse_diag
        lam_min = self.lam_max / self.ratio
        centre = (self.lam_max + lam_min) / 2.0
        half = (self.lam_max - lam_min) / 2.0
        k = scimba.xp.arange(self.degree)
        alphas = 1.0 / (
            centre
            + half * scimba.xp.cos(scimba.xp.pi * (2 * k + 1) / (2 * self.degree))
        )

        def scaled(v):
            return scale * jvp_fn(dofsl, v.reshape(shape)).reshape(-1)

        def precond(v):
            def step(carry, alpha):
                x, r = carry
                x = x + alpha * r
                return (x, r - alpha * scaled(r)), None

            right = scale * v
            (x, _), _ = scimba.lax.scan(
                step, (scimba.xp.zeros_like(right), right), alphas
            )
            return x

        return precond


def chebyshev_for(scheme, degree=4, ratio=30.0):
    """Chebyshev-Jacobi, with ``lam_max`` measured rather than guessed.

    A power iteration on ``D^-1 A`` -- twenty matvecs, once, at setup. Guessing
    it is not an option: too small and the polynomial diverges on the modes it
    was supposed to damp.

    Args:
        scheme: A mono-domain scheme or a container.
        degree: Richardson steps per application.
        ratio: ``lam_min = lam_max / ratio``.

    Returns:
        A :class:`ChebyshevJacobi`.
    """
    diagonal = jacobi_for(scheme).inverse
    zeros = scheme._initial_dofs()
    shape = zeros.shape
    jvp_fn = type(scheme)._make_jvp_base_fn()

    @scimba.jit
    def largest(v):
        def step(x, _):
            y = diagonal * jvp_fn(scheme, zeros, x.reshape(shape)).reshape(-1)
            return y / scimba.xp.linalg.norm(y), None

        x, _ = scimba.lax.scan(step, v / scimba.xp.linalg.norm(v), None, length=20)
        y = diagonal * jvp_fn(scheme, zeros, x.reshape(shape)).reshape(-1)
        return scimba.xp.dot(x, y)

    seed = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=scimba.xp.size(zeros))
    )
    lam_max = float(scimba.block_until_ready(largest(seed)))
    return ChebyshevJacobi(diagonal, 1.05 * lam_max, degree, ratio)


# ── One solve protocol for all of them ────────────────────────────────────────


@functools.lru_cache(maxsize=8)
def _runner(cls, solver):
    """A jitted ``(scheme, dofs) -> (dofs, report)``, memoised per class.

    The same wrapper for a mono-domain scheme and for a container, so that "the
    second solve" means the same thing in every row. Without it the second call
    retraces (nothing on the ``solve_with_implicit_diff`` path jits), and the
    compile column would read as zero everywhere.

    ⚠ A SMALL cache, and it is cleared between rows (:func:`measure`). Each
    entry pins a compiled program and every constant it closed over -- a
    multigrid's coarse LU factors, a Schwarz smoother's dense inverses, one
    scheme per level. Keeping the two hundred programs of a full run alive is
    tens of gigabytes; the memoisation is only ever needed for two consecutive
    calls.
    """
    assembly_fn = cls._make_assembly_fn()
    jvp_fn = cls._make_jvp_base_fn() if solver.needs_jvp else None
    jacobian_fn = cls._make_jacobian_fn() if solver.needs_jacobian else None
    linearize_fn = cls._make_linearize_fn() if solver.needs_linearize else None

    # ⚠ The preconditioner is an ARGUMENT, as in `jitted_solve`: captured, a
    # multigrid's every array is a constant of the executable, and the compile
    # column then grows with the mesh for a graph that does not (0.57 s at
    # 36 864 DOFs against 0.97 s at 97 344 on the same 4-level cycle).
    preconditioner = getattr(solver, "preconditioner", None)
    if isinstance(preconditioner, ScimbaPytree):
        solver = dataclasses.replace(solver, preconditioner=None)
    else:
        preconditioner = None

    @scimba.jit
    def run(scheme_pytree, dofsl_init, precond):
        strategy = (
            solver
            if precond is None
            else dataclasses.replace(solver, preconditioner=precond)
        )
        return solve_with_implicit_diff(
            strategy,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            scheme_pytree,
            dofsl_init,
        )

    return lambda scheme_pytree, dofsl_init: run(
        scheme_pytree, dofsl_init, preconditioner
    )


def _preconditioner(which, build, n, method, order, n_levels):
    """Build the scheme and whatever preconditions it, together.

    They come as a pair because a multigrid brings its own finest level: solving
    a *different* object with the same discretisation would be a second scheme,
    a second trace and a second copy of everything, for no gain. So the
    hierarchy is built first and the row is solved on ``hierarchy.finest``.

    Args:
        which: A key of :data:`PRECONDITIONERS`.
        build: One of the six geometry builders.
        n: Cells per direction.
        method: ``"dg"`` or ``"fem"``.
        order: Polynomial degree.
        n_levels: Levels, for the ``mg-*`` rows.

    Returns:
        ``(scheme, preconditioner_or_None)``.
    """
    if which in SMOOTHERS:
        hierarchy = hierarchy_for(build, n, method, order, n_levels)
        _, smoother = SMOOTHERS[which]
        return hierarchy.finest.scheme, MG(
            hierarchy,
            smoother(),
            nu_pre=NU,
            nu_post=NU,
            cycle="V",
            precision="float32" if which in SINGLE_PRECISION else None,
        )

    scheme, _ = build(n, method, order)
    built = {
        "none": lambda _: None,
        "jacobi": jacobi_for,
        "cheb": lambda sch: chebyshev_for(sch, degree=CHEB_DEGREE, ratio=CHEB_RATIO),
        "block": block_jacobi_for,
    }[which](scheme)
    return scheme, built


def measure(build, n, method, order, which="none", n_levels=3, keep_scheme=False):
    """Build, solve twice, and report what the two solves separate.

    Args:
        build: One of the six geometry builders.
        n: Cells per direction.
        method: ``"dg"`` or ``"fem"``.
        order: Polynomial degree.
        which: A key of :data:`PRECONDITIONERS`.
        n_levels: Levels of the hierarchy, for the ``mg-*`` rows.
        keep_scheme: Also return the solved scheme (its DOFs stored), for an
            error norm; the caller then owns what the row pinned.

    Returns:
        A dict with the DOF count, the setup and compile seconds, the two
        timings, the Krylov count and the final residual -- and the scheme
        when ``keep_scheme`` is set.
    """
    # ⚠ Every row starts COLD. The blocks of a level, the geometry of a mesh,
    # the probing of a diagonal are all jitted functions memoised per class,
    # so without this the first row of a table compiled them for all the
    # others -- and `setup` read 12.4 s on `mg-jacobi` against 0.6 s on
    # `mg-cheb` for the same hierarchy (see `hierarchy_for`).
    scimba.clear_caches()
    start = time.perf_counter()
    scheme, built = _preconditioner(which, build, n, method, order, n_levels)
    setup_seconds = time.perf_counter() - start
    # What one application of it costs, when it is not one matvec. Reported
    # because a row whose iteration is fifty matvecs is otherwise read as a
    # mystery: the `iter` column says 135 against 351, and the `solve` column
    # says twelve times slower, and nothing on the line explains why.
    matvecs = getattr(built, "matvecs_per_application", None)

    cap = MAX_CG_HEAVY if which in SMOOTHERS else MAX_CG
    initial = scheme._initial_dofs()
    # A multigrid built on block levels already holds the finest operator AND
    # residual at `initial` (its levels linearise at zero), and so does a
    # coloured Jacobi read off blocks: the solve takes them and traces no
    # assembly. `linearisation_point_ok` is the eager guard
    # `Galerkin.solve` applies; the runner bypasses `solve`, so it is applied
    # here.
    krylov = "fcg" if which in SINGLE_PRECISION else "lax"
    solver = LinearKrylov(
        tol=CG_TOL, max_iter_linear=cap, preconditioner=built, cg_solver=krylov
    )
    linearisation = getattr(built, "finest_linearisation", lambda: None)
    if linearisation() is not None:
        solver = LinearKrylov(
            tol=CG_TOL,
            max_iter_linear=cap,
            preconditioner=built,
            cg_solver=krylov,
            operator_source="preconditioner",
        )
        assert solver.linearisation_point_ok(initial)
    run = _runner(type(scheme), solver)
    n_dofs = int(scimba.xp.size(initial))

    start = time.perf_counter()
    dofsl, report = scimba.block_until_ready(run(scheme, initial))
    first = time.perf_counter() - start

    start = time.perf_counter()
    scimba.block_until_ready(run(scheme, initial))
    second = time.perf_counter() - start

    scheme._store_dofs(dofsl)
    result = {
        "n_dofs": n_dofs,
        "setup": setup_seconds,
        "first": first,
        "second": second,
        "n_iter": int(report.n_linear),
        "residual": float(report.residual),
        "capped": int(report.n_linear) >= cap,
        "matvecs": matvecs,
    }
    # ⚠ Everything this row pinned, dropped before the next one: a compiled
    # program keeps its constants alive, and those constants are a whole
    # hierarchy. Without this the run grows monotonically and dies at the third
    # size on any machine.
    _runner.cache_clear()
    del run, built, dofsl
    if keep_scheme:
        return result, scheme
    del scheme
    gc.collect()
    return result


# ── Sizing: which n lands on which DOF count ──────────────────────────────────


def _dofs_at(build, n, method, order):
    """DOF count of one geometry at one size, by building it and asking."""
    scheme, _ = build(int(n), method, order)
    return int(scimba.xp.size(scheme._initial_dofs()))


@functools.lru_cache(maxsize=None)
def size_for(build, method, order, target, granularity=1):
    """The ``n``, a multiple of ``granularity``, whose DOF count is closest.

    Fitted rather than tabulated or scanned. Every one of these counts is an
    exact QUADRATIC in ``n`` -- a DG cell owns ``(k+1)^2`` DOFs whatever its
    neighbours do, a CG-FEM patch of ``n x n`` cells carries ``(kn+1)^2``, and a
    container is a sum of such terms -- so three small builds determine it and
    the fourth checks that they did. Scanning would build the geometry at every
    candidate size, which on row 3 means running GMSH and a refinement ladder
    ten times to answer a question about arithmetic.

    ⚠ ``granularity`` is not cosmetic: a hierarchy of ``L`` levels needs ``n``
    divisible by ``2^(L-1)``, or the levels are not nested. It is what makes the
    DOF counts land within a few percent of the target rather than exactly on
    it, and the table prints the count it actually got.

    Args:
        build: One of the six geometry builders.
        method: ``"dg"`` or ``"fem"``.
        order: Polynomial degree.
        target: Wanted DOF count.
        granularity: ``n`` must be a multiple of this.

    Returns:
        The chosen ``n``.
    """
    probes = np.array([2, 3, 4], dtype=float)
    counts = np.array([_dofs_at(build, n, method, order) for n in probes])
    a, b, c = np.polyfit(probes, counts, 2)
    if abs(a * 25 + b * 5 + c - _dofs_at(build, 5, method, order)) > 0.5:
        raise RuntimeError(
            f"{build.__name__} at Q{order}/{method} does not have a quadratic DOF "
            "count in n; size_for's fit does not apply, and a scan would be "
            "needed here."
        )
    root = (-b + np.sqrt(max(b * b - 4 * a * (c - target), 0.0))) / (2 * a)
    return max(granularity, int(round(root / granularity)) * granularity)


def levels_for(target, coarse=COARSE_TARGET):
    """How many levels put the coarsest under ``coarse`` DOFs.

    Each level divides the count by four, and the coarsest is assembled densely
    and factorised once (plan, Q5). Two levels at 1 000 DOFs, three at 10 000,
    four at 40 000 **and** at 100 000.

    ⚠ Fewer levels is not a compromise here, it is the cheaper side of a real
    trade-off. A level saves a factorisation whose cost is cubic but paid once,
    and costs a copy of the residual in the graph, paid at every compilation of
    every row. Below a few thousand DOFs the factorisation is the smaller of the
    two -- which is why ``coarse`` is a knob (``--coarse``) rather than a
    constant: it is exactly what one wants to move to see the trade.

    Args:
        target: Wanted DOF count of the finest level.
        coarse: Largest coarse level accepted.

    Returns:
        The level count, at least 2 and at most 6.
    """
    levels = 2
    while levels < 6 and target / 4.0 ** (levels - 1) > coarse:
        levels += 1
    return levels


# ── The table ─────────────────────────────────────────────────────────────────

# One column spec for the three lines that must line up: the size banner, the
# column names and the data. Written once because they drifted apart -- the
# banner was 47 wide against 50 of data, and `us/dof` ran into `ns/dof/it`.


class Factorisation:
    """An LU of the assembled Jacobian, kept so that a re-solve is a back-solve.

    The mechanism the time-dependent target actually wants: the operator does
    not change from one step to the next, so the Jacobian and its factorisation
    are setup -- paid once -- and each step costs one triangular solve.

    ⚠ It cannot be a field of the solver strategy. ``solve_with_implicit_diff``
    is a ``custom_vjp`` whose strategy sits in ``nondiff_argnums``, so the
    strategy must be HASHABLE, and an LU is a pair of arrays. It cannot be built
    inside the jitted solve either: it would be cached as a tracer belonging to
    that trace. Hence a separate object, built eagerly -- the same shape the
    coloured Jacobi ended up with, for the same two reasons.

    Args:
        lu: The packed LU factors.
        pivots: Its pivot array.
        seconds: ``(compilation, assembly, factorisation)`` -- three, because
            compilation is paid once ever, the assembly once per operator, and
            the factorisation once per assembly.
    """

    def __init__(self, lu, pivots, seconds):
        self.lu = lu
        self.pivots = pivots
        self.seconds = seconds

    def solve(self, rhs):
        """One back-substitution."""
        return scimba.scipy.linalg.lu_solve((self.lu, self.pivots), rhs)


def factorise(scheme):
    """Assemble the dense Jacobian and factorise it, timing the two apart.

    ⚠ Dense on purpose, because that is all scimba has: ``_jacobian_scheme``
    builds an ``(n_dof, n_dof)`` array, so this path is only usable at the sizes
    a coarse multigrid level would have. At 50 000 DOFs it would be 20 GB --
    which is exactly why a sparse assembly is the missing piece.

    Args:
        scheme: A mono-domain scheme or a container.

    Returns:
        A :class:`Factorisation`.
    """
    zeros = scheme._initial_dofs()
    n_dofs = int(scimba.xp.size(zeros))
    jacobian_fn = type(scheme)._make_jacobian_fn()

    # ⚠ Twice, and the second is the one reported. `jacobian_fn` is jitted, so
    # the first call is compilation PLUS assembly -- reporting it as "assembly"
    # is the same confusion that made a first solve look cheaper than a second
    # one earlier in this file.
    start = time.perf_counter()
    scimba.block_until_ready(jacobian_fn(scheme, zeros))
    compiled = time.perf_counter() - start

    start = time.perf_counter()
    matrix = scimba.block_until_ready(
        jacobian_fn(scheme, zeros).reshape(n_dofs, n_dofs)
    )
    assembled = time.perf_counter() - start

    start = time.perf_counter()
    lu, pivots = scimba.block_until_ready(scimba.scipy.linalg.lu_factor(matrix))
    factored = time.perf_counter() - start
    return Factorisation(
        lu, pivots, (max(compiled - assembled, 0.0), assembled, factored)
    )


def measure_direct(build, n, method, order):
    """Assemble + factorise + back-solve, then a back-solve alone.

    The second number is what a time step costs once the operator is factorised;
    the first is what the first step costs.

    Returns:
        A dict with the DOF count, the three setup halves and the two totals.
    """
    # Cold, for the same reason as `measure`: the compile column must be paid
    # by every row, not by the first one.
    scimba.clear_caches()
    scheme, _ = build(n, method, order)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    assembly_fn = type(scheme)._make_assembly_fn()
    residual = scimba.jit(lambda sp, d: assembly_fn(sp, d).reshape(-1))

    factorised = factorise(scheme)
    rhs = -scimba.block_until_ready(residual(scheme, scheme._initial_dofs()))

    start = time.perf_counter()
    solution = scimba.block_until_ready(factorised.solve(rhs))
    first_solve = time.perf_counter() - start

    start = time.perf_counter()
    scimba.block_until_ready(factorised.solve(rhs))
    again = time.perf_counter() - start

    compiled, assembled, factored = factorised.seconds
    return {
        "n_dofs": n_dofs,
        "compile": compiled,
        "assembly": assembled,
        "factor": factored,
        "solve": again,
        "total": assembled + factored + first_solve,
        "residual": float(
            scimba.xp.linalg.norm(
                residual(
                    scheme,
                    (scheme._initial_dofs().reshape(-1) + solution).reshape(
                        scheme._initial_dofs().shape
                    ),
                )
            )
        ),
    }


DIRECT_SIZES = (1000, 3000)
