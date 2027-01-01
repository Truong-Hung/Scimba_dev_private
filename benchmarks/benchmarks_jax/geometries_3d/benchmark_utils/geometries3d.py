"""What a 3D geometry costs, and what a preconditioner buys back: the machinery.

The 3D sibling of ``geometries_2d`` (read its ``benchmark_utils/geometries.py``
first: the protocol is the same and is explained there at length). The
benchopt ``Dataset`` picks a geometry and a DOF target, the ``Solver`` a space
and a preconditioner, and :func:`measure` does one row.

Six ways to hand a problem on the unit cube to the same scheme, so that the
cost of the GEOMETRY can be read apart from the cost of the method::

    1. box, structured Cartesian mesh                    the fast path, the floor
    2. box, ONE structured mesh through a curved map     what a map costs
    3. box, unstructured: cells turned by cube
       symmetries, nodes relabelled                      what stored cells cost
    4. box, tensorised: turned warped unstructured
       section x 1D mesh                                 a product mesh
    5. box, 8 rotated warped patches, Nitsche (CG) or
       interface flux (DG)                               what weak gluing costs
    6. box, the same 8 patches, C0: DOFs SHARED          what strong gluing costs

All six are the unit cube (the maps of rows 2, 4, 5 and 6 move interior points
only), so one manufactured solution per space serves every row:

    lagrange-Q1/Q2, bspline-p2, dg-Q1/Q2   -Lap u = f, u = x(1-x)y(1-y)z(1-z)e^(x+y/2)
    rt-0/1        u - grad div u = f,  u = (sin sin sin, 0, 0)   (u.n = 0)
    nedelec-0/1   curl curl u + u = f, u = (0, 0, sin sin cos)   (n x u = 0)
    stokes-Q2Q1   Taylor-Hood, the velocity of test_multi_space_3d (row 1 only)

The RT, Nedelec and Stokes problems are those of the 3D tests, imported from
them (``test_vector_elements_3d``, ``test_multi_space_3d``), and so are the
meshes of rows 3 to 6 (``test_unstructured_3d``, ``test_block_structured_3d``).

Preconditioners: ``none``, ``jacobi`` (the exact diagonal, coloured probing or
read off the blocks), and ONE multigrid per space family, V(2,2), Galerkin
coarse levels, as a CG preconditioner::

    mg-jacobi     Lagrange / B-spline (CG-FEM), damped Jacobi (2/3 at Q1, 1/2 above)
    mg-schwarz    DG-SIPG, face-patch Schwarz: point Jacobi does not smooth SIPG
                  in 3D (meshes/NOTES.md: 300 iterations, cap, on DG Q1)
    mg-hiptmair   RT / Nedelec, Hiptmair (potential N_k under RT, Q_{k+1} under
                  Nedelec, omega 0.25, omega_aux 1)

Stokes: ``none`` is unpreconditioned MINRES; ``mg-jacobi`` is FGMRES with the
block-triangular Schur preconditioner of ``test_multigrid_3d`` (one V-cycle on
the velocity block, Chebyshev on the pressure mass); ``jacobi`` is skipped
(zero pressure diagonal).

Protocol, identical to 2D: every row starts with ``scimba.clear_caches()`` (a mg
row once looked 4-5x faster in 2D only because an earlier row had compiled its
levels); ``setup`` is mesh + scheme + whatever the preconditioner builds
(hierarchy, coarse LU, smoother setup, compilations included); ``compile`` is
first solve minus second solve; ``solve`` is the second solve, everything
compiled; ``scimba.block_until_ready`` on every timed call; one jitted runner
(``galerkin.jitted_solve``), CG to ``CG_TOL``, cap ``MAX_CG`` (``MAX_CG_HEAVY``
for a multigrid), ``capped`` marks a row that hit it.

Two differences with 2D, both forced by the third dimension:

* The DOF count is cubic in the cells per direction, and a hierarchy of ``L``
  levels needs that count divisible by ``2^(L-1)``. That granularity is applied
  to EVERY row of a (geometry, space, target), not to the multigrid rows only,
  so that the ``none``, ``jacobi`` and ``mg-*`` rows of a table solve the same
  discrete problem. The cost is that the counts land further from the target
  (each step of 2 cells is a factor ~1.5 to 2 in DOFs); the table prints the
  count it got.
* Each level divides the count by 8, so ``levels_for`` with
  ``COARSE_TARGET = 1500`` gives 2 levels up to ~12 000 DOFs: the coarse level
  is dense-LU'd at setup (1 000-1 500 unknowns, under 0.2 s). MG iteration
  counts are therefore two-grid counts at these sizes; read them against
  ``n_levels``.

Measurements
------------
``make run_test``, 2026-10-12, M3 CPU, target 1 000 DOFs (2 levels). ⚠ Another
agent ran the 3D pytest suite at 100 % CPU at the same time: the seconds are
indicative, the iterations and errors are not affected::

    row space        precond      L2      dofs  it   setup  comp   solve
    1   lagrange-Q1  jacobi       1.59e-2 1331  16   0.74   0.06   0.0006
    1   lagrange-Q1  mg-jacobi    1.59e-2 1331   4   0.77   0.15   0.0013
    1   dg-Q1        jacobi       4.02e-2 1728  79   2.57   0.07   0.0016
    1   dg-Q1        mg-schwarz   4.02e-2 1728   8   3.61   0.34   0.0060
    1   rt-0         jacobi       2.12e-1  756  16   0.85   0.07   0.0003
    1   rt-0         mg-hiptmair  2.12e-1  756   9   1.61   0.16   0.0014
    1   nedelec-0    jacobi       1.52e-1  882   2   0.88   0.07   0.0003
    1   nedelec-0    mg-hiptmair  1.52e-1  882  11   1.64   0.21   0.0017
    3   lagrange-Q1  jacobi       1.59e-2 1331  16   0.75   0.06   0.0005
    3   lagrange-Q1  mg-jacobi    1.59e-2 1331   4   0.86   0.23   0.0015
    3   dg-Q1        jacobi       4.02e-2 1728  79   1.48   0.07   0.0016
    3   dg-Q1        mg-schwarz   4.02e-2 1728   7   2.08   0.36   0.0061
    3   rt-0         jacobi       2.12e-1  756  17   1.28   0.06   0.0003
    3   rt-0         mg-hiptmair  2.12e-1  756   9   2.20   0.16   0.0015
    3   nedelec-0    jacobi       1.52e-1  882   2   1.10   0.06   0.0003
    3   nedelec-0    mg-hiptmair  1.52e-1  882  11   1.76   0.22   0.0018
    5   lagrange-Q1  jacobi       2.27e-2 1000  66   2.33   0.38   0.0037
    5   lagrange-Q1  mg-jacobi    2.27e-2 1000  17   4.24   0.70   0.0098
    5   dg-Q1        jacobi       8.13e-2  512  71   6.51   0.20   0.0017
    5   dg-Q1        mg-schwarz   8.13e-2  512   7  10.5    1.24   0.0065
    6   lagrange-Q1  jacobi       2.27e-2  729  16   1.53   0.53   0.0020
    6   lagrange-Q1  mg-jacobi    2.27e-2  729   4   2.97   1.50   0.0053
    6   rt-0         jacobi       1.61e-1 1728 174   1.91   0.56   0.0124
    6   rt-0         mg-hiptmair  1.61e-1 1728  11   5.69   1.69   0.0093
    6   nedelec-0    jacobi       1.17e-1 1944 126   1.88   0.55   0.0119
    6   nedelec-0    mg-hiptmair  1.17e-1 1944  38   5.37   1.63   0.0249

What it says, with the caveats of a 1 000-DOF table:

* Row 3 reproduces row 1 to the digit (same cells, turned and relabelled):
  stored cells cost a little setup and nothing in the solve.
* Weak gluing doubles the cost of conditioning: Nitsche Q1 needs 66 Jacobi
  iterations against 16 for the same space glued C0 (row 6), and 17 against 4
  under multigrid. The 2D finding, one dimension up.
* At these sizes the solve is milliseconds and every row is setup-bound:
  the multigrid's setup (hierarchy, coarse LU, smoother probing) is 1.5 to 2x
  the Jacobi one, and wins only in iterations. The 10 000-DOF column is
  where that trade is meant to be read.
* ⚠ ``nedelec-0`` + ``jacobi`` converges in 2 iterations on rows 1 and 3, to
  the same error as the multigrid: the manufactured right-hand side happens to
  live in a tiny Krylov space of ``D^-1 A`` on a uniform N_0 grid. Not a
  measure of Jacobi; read the row-6 count (126) instead.
* ``nedelec-0`` + ``mg-hiptmair`` on the C0 container takes 38 iterations
  against 11 on the single box: the two-level N_0 outlier the solvers NOTES
  already record (20 there, 10-11 on three levels), not chased here.

⚠ Wall clock of that ``make run_test``: 68 min, for 26 rows that sum to about
3 min (setup + 2 solves) and DOF probes that sum to 1-2 min. The remainder was
not explained before the run had to be handed over (the concurrent pytest is
the first suspect, benchopt's per-row overhead the second). Time it on an idle
machine before trusting "a few minutes".
"""

import functools
import gc
import sys
import time
from pathlib import Path

import numpy as np

import scimba

# The meshes and problems of the 3D tests are reused as they are: the tests
# directory goes on the path (the 3D tests import each other the same way).
_TESTS = Path(__file__).resolve().parents[4] / "tests"
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from test_jax.linear_approximation.test_block_structured_3d import (  # noqa: E402
    ROTATED_BOX,
    _warp,
)
from test_jax.linear_approximation.test_multi_space_3d import (  # noqa: E402
    _stokes_source,
    _stokes_velocity,
)
from test_jax.linear_approximation.test_unstructured_3d import (  # noqa: E402
    _box,
    _turned,
)
from test_jax.linear_approximation.test_unstructured_3d import (  # noqa: E402
    _mesh as _unstructured_mesh,
)
from test_jax.linear_approximation.test_vector_elements_3d import (  # noqa: E402
    _hcurl_problem,
    _hdiv_problem,
)

from scimba_jax.linear_approximation.basis.analytic_bases import (  # noqa: E402
    LocalBasis,
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    local_rt_basis,
    local_rt_basis_by_logical,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (  # noqa: E402
    BSplineDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import (  # noqa: E402
    AnalyticBasis,
)
from scimba_jax.linear_approximation.error_analysis import l2_error  # noqa: E402
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (  # noqa: E402
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (  # noqa: E402
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux  # noqa: E402
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (  # noqa: E402
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (  # noqa: E402
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (  # noqa: E402
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.galerkin.galerkin import (  # noqa: E402
    _jitted_solve,
    jitted_solve,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (  # noqa: E402
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (  # noqa: E402
    cartesian_mesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh  # noqa: E402
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh  # noqa: E402
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (  # noqa: E402
    UnstructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import (  # noqa: E402
    UnitSquareTensorized,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG  # noqa: E402
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov  # noqa: E402
from scimba_jax.linear_approximation.solvers.preconditioners import (  # noqa: E402
    coloured_jacobi,
)
from scimba_jax.linear_approximation.solvers.schur import (  # noqa: E402
    BlockSchurPreconditioner,
    ChebyshevInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
    HiptmairSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (  # noqa: E402
    build_hierarchy_nested,
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import (  # noqa: E402
    VariablesDG,
)
from scimba_jax.linear_approximation.variables.variables_fe import (  # noqa: E402
    VariablesFE,
)
from scimba_jax.linear_approximation.variables.variables_vector_element import (  # noqa: E402
    VariablesVectorElement,
)
from scimba_jax.mapping.hex_macro_mesh import (  # noqa: E402
    macro_mesh_ogrid_ball,
    macro_mesh_ogrid_cylinder,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping  # noqa: E402
from scimba_jax.mapping.mesh_hierarchy import (  # noqa: E402
    unstructured_mesh_hierarchy,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (  # noqa: E402
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (  # noqa: E402
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (  # noqa: E402
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (  # noqa: E402
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (  # noqa: E402
    Dirichlet,
)

DIM = 3
CG_TOL = 1e-8
#: The same caps as 2D: one per kind of iteration, identical in every row.
MAX_CG = 3000
MAX_CG_HEAVY = 300
NU = 2
#: Largest coarse level accepted (dense LU at setup); 2 levels up to ~12 000.
COARSE_TARGET = 1500
#: Amplitude of the triangular map of row 2 (cells curved, cube kept).
WARP = 0.8

#: Row label -> (family, degree). The degree stays in the label on purpose.
SPACES = {
    "lagrange-Q1": ("lagrange", 1),
    "lagrange-Q2": ("lagrange", 2),
    "lagrange-Q3": ("lagrange", 3),
    "bspline-p2": ("bspline", 2),
    "dg-Q1": ("dg", 1),
    "dg-Q2": ("dg", 2),
    "rt-0": ("rt", 0),
    "rt-1": ("rt", 1),
    "nedelec-0": ("nedelec", 0),
    "nedelec-1": ("nedelec", 1),
    "stokes-Q2Q1": ("stokes", 2),
}

#: One multigrid per space family (see the module docstring).
MULTIGRID = {
    "lagrange": "mg-jacobi",
    "bspline": "mg-jacobi",
    "stokes": "mg-jacobi",
    "dg": "mg-schwarz",
    "rt": "mg-hiptmair",
    "nedelec": "mg-hiptmair",
}
PRECONDITIONERS = ("none", "jacobi", "mg-jacobi", "mg-schwarz", "mg-hiptmair")


# -- Manufactured solutions ----------------------------------------------------


def u_scalar(x):
    """Zero on the six faces of the unit cube, smooth, not symmetric."""
    bubble = x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1]) * x[2] * (1.0 - x[2])
    return scimba.xp.array([bubble * scimba.xp.exp(x[0] + 0.5 * x[1])])


def _laplacian_source(x):
    return -scimba.xp.trace(scimba.jacfwd(scimba.jacfwd(u_scalar))(x), axis1=1, axis2=2)


def _zero1(x):
    return scimba.xp.zeros(1)


def _zero3(x):
    return scimba.xp.zeros(DIM)


# Built once: every model, patch and level shares the same weak form object.
U_HDIV, HDIV_FORM = _hdiv_problem()
U_HCURL, HCURL_FORM = _hcurl_problem()


def exact_solution(space):
    """The exact solution a row's relative L2 error is measured against."""
    family = SPACES[space][0]
    return {"rt": U_HDIV, "nedelec": U_HCURL, "stokes": _stokes_velocity}.get(
        family, u_scalar
    )


# -- Models, bases, schemes ------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _model(family, sides):
    """One model per (problem, Dirichlet sides), shared by patches and levels."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    if family == "stokes":
        model.add_weak_form("main", StokesWeakForm(dim=DIM, f=_stokes_source))
        model.add_boundary_condition("0/boundary", Dirichlet(_zero3))
        return model
    if family in ("rt", "nedelec"):
        form, zero = (HDIV_FORM if family == "rt" else HCURL_FORM), _zero3
    else:
        form, zero = _laplacian_form(), _zero1
    model.add_weak_form("main", form)
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(zero))
    return model


@functools.lru_cache(maxsize=None)
def _laplacian_form():
    return LaplacianWeakForm(dim=DIM, f=_laplacian_source)


@functools.lru_cache(maxsize=None)
def _velocity_model():
    return AbstractPhysicalWeakModel.from_weak_form(
        VectorLaplacianWeakForm(dim=DIM), dirichlet=_zero3
    )


@functools.lru_cache(maxsize=None)
def _mass_model():
    return AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=DIM))


@functools.lru_cache(maxsize=None)
def _local(family, order, out_dim=1):
    """``(physical, logical, layout)``: value-equal callables, one per family."""
    if family == "rt":
        functions, layout = (local_rt_basis, local_rt_basis_by_logical), rt_dof_layout
        kwargs = dict(order=order, out_dim=DIM)
        layout = layout(order, DIM)
    elif family == "nedelec":
        functions = (local_nedelec_basis, local_nedelec_basis_by_logical)
        kwargs = dict(order=order, out_dim=DIM)
        layout = nedelec_dof_layout(order, DIM)
    elif family == "bspline":
        functions = (local_bspline_basis, local_bspline_basis_by_logical)
        kwargs = dict(order=order, out_dim=out_dim, regularity=order - 1)
        layout = None
    else:
        functions = (local_lagrange_basis, local_lagrange_basis_by_logical)
        kwargs = dict(order=order, out_dim=out_dim)
        layout = None
    return (
        LocalBasis(functions[0], **kwargs),
        LocalBasis(functions[1], **kwargs),
        layout,
    )


def _space(mesh, family, order, out_dim=1):
    """The variables of one family on one mesh (or one patch)."""
    physical, logical, layout = _local(family, order, out_dim)
    if family in ("rt", "nedelec"):
        basis = AnalyticBasis(
            nb_basis=layout.nb_local_dofs(DIM),
            out_dim=DIM,
            mesh=mesh,
            basis_type="field",
            local_basis=physical,
            local_basis_by_logical=logical,
            dof_layout=layout,
        )
        return VariablesVectorElement(basis=basis, nb_variables=DIM)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=out_dim,
        mesh=mesh,
        basis_type="scalar" if out_dim == 1 else "field",
        local_basis=physical,
        local_basis_by_logical=logical,
        spline_regularity=order - 1 if family == "bspline" else None,
    )
    if family == "dg":
        return VariablesDG(basis=basis, nb_variables=1)
    dof_map = None
    if family == "bspline":
        dof_map = BSplineDofMap
    elif isinstance(mesh, UnstructuredMesh):
        dof_map = UnstructuredNodalDofMap
    extra = {} if dof_map is None else {"dof_map": dof_map}
    return VariablesFE(basis=basis, nb_variables=out_dim, **extra)


@functools.lru_cache(maxsize=None)
def _flux(order):
    """SIPG with the local ``h`` of each face (CLAUDE.md: never a global one)."""
    return SIPGFlux(sigma=10.0 * order * (order + 1), h=None)


def _scheme(mesh, space, sides=("boundary",), scale=None):
    """One mesh (or one patch) of one row."""
    family, order = SPACES[space]
    if family == "stokes":
        return EllipticSaddleScheme(
            _model("stokes", ()),
            [_space(mesh, "lagrange", 2, DIM), _space(mesh, "lagrange", 1)],
        )
    model = _model(family, tuple(sides))
    variables = _space(mesh, family, order)
    if family == "dg":
        return EllipticDGscheme(model, variables, _flux(order), boundary_scale=scale)
    return EllipticFEscheme(model, variables, boundary_scale=scale)


# -- The six geometries ----------------------------------------------------------


def _quad(order):
    return UnitSquareTensorized(dim=DIM, order=order + 2)


def _identity(x):
    return x


def _warp_forward(y):
    """Triangular map of the unit cube onto itself, non-affine cells.

    ``x = y0 + a y0(1-y0) y1(1-y1)``, ``y = y1 + a y1(1-y1) y2(1-y2)``,
    ``z = y2``: every face of the cube is mapped into its own plane, so the
    domain stays the cube and the solutions above keep their traces.
    """
    y0, y1, y2 = y[..., 0], y[..., 1], y[..., 2]
    x1 = y1 + WARP * y1 * (1.0 - y1) * y2 * (1.0 - y2)
    x0 = y0 + WARP * y0 * (1.0 - y0) * y1 * (1.0 - y1)
    return scimba.xp.stack([x0, x1, y2], axis=-1)


def _solve_quadratic(target, c):
    """The root in [0, 1] of ``t + c t (1 - t) = target``, stable at ``c = 0``."""
    return (
        2.0 * target / ((1.0 + c) + scimba.xp.sqrt((1.0 + c) ** 2 - 4.0 * c * target))
    )


def _warp_backward(x):
    """Closed-form inverse of :func:`_warp_forward` (two quadratics)."""
    z = x[..., 2]
    y1 = _solve_quadratic(x[..., 1], WARP * z * (1.0 - z))
    y0 = _solve_quadratic(x[..., 0], WARP * y1 * (1.0 - y1))
    return scimba.xp.stack([y0, y1, z], axis=-1)


def _structured(n, order, warped):
    mapping = (
        InvertibleFunction(_warp_forward, _warp_backward)
        if warped
        else InvertibleFunction(_identity, _identity)
    )
    return Mesh(
        dim=DIM,
        n_cells=(n,) * DIM,
        ref_quad=_quad(order),
        mapping=Mapping(mappings=[mapping]),
        is_identity_mapping=not warped,
    )


def _ladder_split(n):
    """``n = base * 2^r``: the coarsest mesh and how often it is refined.

    Depends on ``n`` alone, so every preconditioner of a row solves the same
    discrete problem (the 2D ``_ogrid_ladder`` rule). Halved while the half
    stays at least 2 cells (8 turned cells give every face symmetry a chance);
    ``n = 2`` is one turned cell refined once.
    """
    base, r = int(n), 0
    while base % 2 == 0 and (base // 2 >= 2 or r == 0):
        base, r = base // 2, r + 1
    return base, r


@functools.lru_cache(maxsize=4)
def _unstructured_ladder(kind, n, order):
    """Rows 3 and 4: the coarsest unstructured mesh, refined into 8 per cell.

    Row 3 is the turned box of ``test_unstructured_3d`` (straight cells,
    every cell turned by a random cube symmetry, nodes relabelled); row 4 its
    tensorised mesh: a turned, warped (degree 2) square section times a 1D
    Cartesian mesh. Built by refinement, which is what makes the levels nested.
    """
    base, refinements = _ladder_split(n)
    points = order + 2
    if kind == "turned":
        nodes, cells = _turned(*_box(base, 1), 1, seed=3)
        coarse = _unstructured_mesh(nodes, cells, 1, points)
    else:
        nodes, cells = _turned(*_box(base, 2, dim=2, warp=0.15), 2, dim=2, seed=4)
        section = _unstructured_mesh(nodes, cells, 2, points)
        coarse = tensor_mesh(section, cartesian_mesh((base,), quad_order=points))
    return unstructured_mesh_hierarchy(coarse, refinements + 1)


#: Rows 5-8: how the patches are glued (``c0`` shared DOFs, ``nitsche`` weakly).
_GLUE = {"patches": "nitsche", "c0": "c0", "ball": "c0", "cylinder": "nitsche"}


@functools.lru_cache(maxsize=None)
def _macro(kind="patches"):
    """The macro mesh of a patch row: the 2x2x2 box of ``test_block_structured_3d``
    (rotated frames, warped), the 7-patch curved ball or the 5-patch cylinder.
    """
    if kind == "ball":
        return macro_mesh_ogrid_ball(n=1)
    if kind == "cylinder":
        return macro_mesh_ogrid_cylinder(n=1)
    return ROTATED_BOX(warp=_warp)


def _container(m, space, glue):
    """Rows 5 and 6: ``m^3`` cells per patch, one model, ``boundary_scale``."""
    family, order = SPACES[space]
    macro = _macro(glue)
    block = BlockStructuredMesh(macro, int(m), _quad(order))
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    schemes = [
        _scheme(mesh, space, every, [1.0 if s in sides[p] else 0.0 for s in every])
        for p, mesh in enumerate(block.meshes)
    ]
    if family == "dg":
        return BlockStructuredDGscheme(block, schemes)
    if _GLUE[glue] == "c0":
        return ConformingBlockStructuredFEscheme(block, schemes)
    return BlockStructuredFEscheme(block, schemes, flux=_flux(order))


def build(kind, n, space):
    """The finest scheme of a row; ``n`` is cells per direction (per patch)."""
    order = SPACES[space][1]
    if kind in ("box", "warped"):
        return _scheme(_structured(n, order, kind == "warped"), space)
    if kind in ("turned", "tensor"):
        return _scheme(_unstructured_ladder(kind, n, order).finest, space)
    return _container(n, space, kind)


CASES = [
    ("1 box, structured", "box"),
    ("2 box, structured + curved map", "warped"),
    ("3 box, unstructured (turned cells)", "turned"),
    ("4 box, tensorised (unstructured section x 1D)", "tensor"),
    ("5 box, 8 rotated patches, Nitsche / DG", "patches"),
    ("6 box, 8 rotated patches, C0 (shared DOFs)", "c0"),
    ("7 ball, 7 curved patches (Q2 geometry), C0", "ball"),
    ("8 cylinder, 5 curved patches (Q2 geometry), Nitsche / DG", "cylinder"),
]


# -- Skips ----------------------------------------------------------------------


def invalid(kind, space, precond):
    """Why a (geometry, space, preconditioner) row is not run, or None."""
    family = SPACES[space][0]
    if precond not in PRECONDITIONERS:
        return f"unknown preconditioner {precond!r}"
    if family == "stokes" and kind != "box":
        return "the multi-space row is run on the structured box only"
    if family == "stokes" and precond == "jacobi":
        return "point Jacobi on a saddle point: the pressure diagonal is zero"
    if precond.startswith("mg-") and precond != MULTIGRID[family]:
        return f"one multigrid per space family: {family} uses {MULTIGRID[family]}"
    if family == "bspline" and kind in ("turned", "tensor"):
        return "a tensor B-spline basis needs a grid topology"
    if kind in ("ball", "cylinder") and family not in ("lagrange", "dg"):
        return "the curved patch rows are run for the nodal spaces"
    if kind == "ball" and family == "dg" or kind == "cylinder" and family != "dg":
        return "the ball is glued C0 (Lagrange), the cylinder weakly (DG)"
    if family == "bspline" and kind == "c0":
        return "the C0 container shares nodal DOFs; splines are glued by Nitsche"
    if family == "dg" and _GLUE.get(kind) == "c0":
        return "a broken space has no DOFs to share between patches"
    if family in ("rt", "nedelec") and _GLUE.get(kind) == "nitsche":
        return "RT / Nedelec are glued by shared moments (row 6), not by Nitsche"
    return None


# -- Hierarchies and preconditioners --------------------------------------------


def _potential(family, order, mesh):
    """Hiptmair's potential space: ``N_k`` under RT, ``Q_{k+1}`` under Nedelec."""
    if family == "rt":
        return _space(mesh, "nedelec", order)
    return _space(mesh, "lagrange", order + 1)


def _smoother(space):
    family, order = SPACES[space]
    if family == "dg":
        return Schwarz()
    if family in ("rt", "nedelec"):
        return HiptmairSmoother(
            functools.partial(_potential, family, order), omega=0.25, omega_aux=1.0
        )
    return DampedJacobiSmoother(2.0 / 3.0 if order == 1 else 0.5)


def hierarchy_for(kind, n, space, n_levels):
    """Coarsen a geometry ``n_levels`` times (Galerkin coarse levels).

    Not memoised between rows, as in 2D: the hierarchy is part of what a
    multigrid costs.
    """
    if kind in ("turned", "tensor"):
        order = SPACES[space][1]
        return build_hierarchy_nested(
            functools.partial(_scheme, space=space),
            _unstructured_ladder(kind, n, order),
            n_levels,
            coarse_blocks="galerkin",
        )

    def factory(counts):
        return build(kind, int(counts[0]), space)

    return build_hierarchy_structured(factory, n, n_levels, coarse_blocks="galerkin")


def _velocity_hierarchy(n, n_levels):
    def factory(counts):
        mesh = _structured(int(counts[0]), 2, False)
        return EllipticFEscheme(_velocity_model(), _space(mesh, "lagrange", 2, DIM))

    return build_hierarchy_structured(factory, n, n_levels, coarse_blocks="galerkin")


def _preconditioner(which, kind, n, space, n_levels, coarse="lu"):
    """``(scheme, preconditioner, krylov)`` of one row (``coarse``: see ``MG``)."""
    family = SPACES[space][0]
    if family == "stokes":
        scheme = build(kind, n, space)
        if which == "none":
            return scheme, None, "minres"
        mg = MG(_velocity_hierarchy(n, n_levels), _smoother("lagrange-Q2"), NU, NU)
        velocity = MultigridInverse.frozen_component(
            mg, scheme, scheme._initial_dofs(), 0
        )
        pressure_mesh = scheme.variables_list[1].mesh
        mass = ChebyshevInverse(
            EllipticFEscheme(_mass_model(), _space(pressure_mesh, "lagrange", 1))
        )
        return (
            scheme,
            BlockSchurPreconditioner(
                sweep=[1, 0],
                inverses={0: velocity, 1: ScaledInverse(mass, -1.0)},
                mode="gauss_seidel",
            ),
            "fgmres",
        )
    if which.startswith("mg-"):
        hierarchy = hierarchy_for(kind, n, space, n_levels)
        mg = MG(
            hierarchy, _smoother(space), nu_pre=NU, nu_post=NU, cycle="V", coarse=coarse
        )
        return hierarchy.finest.scheme, mg, "lax"
    scheme = build(kind, n, space)
    return scheme, (coloured_jacobi(scheme) if which == "jacobi" else None), "lax"


def measure(kind, n, space, which, n_levels, coarse="lu"):
    """Build, solve twice, and report what the two solves separate.

    Args:
        kind: Geometry key (second column of :data:`CASES`).
        n: Cells per direction (per patch on rows 5 and 6).
        space: A key of :data:`SPACES`.
        which: A key of :data:`PRECONDITIONERS`.
        n_levels: Levels of the hierarchy, for the ``mg-*`` rows.
        coarse: How the multigrid solves its coarsest level (``MG``'s option).

    Returns:
        ``(result, scheme)``: the timings and counts, and the solved scheme.
    """
    # Cold caches, every row (the 2D lesson): the mesh ladder too, so that a
    # row pays its own refinement.
    scimba.clear_caches()
    _unstructured_ladder.cache_clear()
    start = time.perf_counter()
    scheme, built, krylov = _preconditioner(which, kind, n, space, n_levels, coarse)
    setup = time.perf_counter() - start

    cap = MAX_CG_HEAVY if which.startswith("mg-") else MAX_CG
    initial = scheme._initial_dofs()
    options = dict(tol=CG_TOL, max_iter_linear=cap, preconditioner=built)
    solver = LinearKrylov(cg_solver=krylov, **options)
    linearisation = getattr(built, "finest_linearisation", lambda: None)
    if linearisation() is not None:
        solver = LinearKrylov(
            cg_solver=krylov, operator_source="preconditioner", **options
        )
        assert solver.linearisation_point_ok(initial)
    cls = type(scheme)
    run = jitted_solve(
        solver,
        cls._make_assembly_fn(),
        cls._make_jacobian_fn() if solver.needs_jacobian else None,
        cls._make_jvp_base_fn() if solver.needs_jvp else None,
        cls._make_linearize_fn() if solver.needs_linearize else None,
    )

    start = time.perf_counter()
    dofsl, report = scimba.block_until_ready(run(scheme, initial))
    first = time.perf_counter() - start
    start = time.perf_counter()
    scimba.block_until_ready(run(scheme, initial))
    second = time.perf_counter() - start

    scheme._store_dofs(dofsl)
    result = {
        "n_dofs": int(scimba.xp.size(initial)),
        "setup": setup,
        "first": first,
        "second": second,
        "n_iter": int(report.n_linear),
        "residual": float(report.residual),
        "capped": int(report.n_linear) >= cap,
    }
    # The memoised runner pins its template (and a captured preconditioner).
    _jitted_solve.cache_clear()
    del run, built, dofsl
    gc.collect()
    return result, scheme


# -- Errors -----------------------------------------------------------------------


@functools.partial(scimba.jit, static_argnums=1)
def _squares(variables, exact):
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    u_h = variables.evaluate_quad(points)
    u = scimba.vmap(scimba.vmap(exact))(points).reshape(u_h.shape)
    return (
        scimba.xp.sum(weights[:, :, None] * (u_h - u) ** 2),
        scimba.xp.sum(weights[:, :, None] * u**2),
    )


def relative_l2(scheme, space):
    """``||u_h - u|| / ||u||`` over the whole box (velocity for Stokes)."""
    exact = exact_solution(space)
    if SPACES[space][0] == "stokes":
        error, norm = _squares(scheme.variables_list[0], exact)
        return float(scimba.xp.sqrt(error / norm))
    error_sq = norm_sq = 0.0
    for patch in getattr(scheme, "schemes", [scheme]):
        absolute = float(l2_error(patch, exact, relative=False))
        relative = float(l2_error(patch, exact, relative=True))
        error_sq += absolute**2
        norm_sq += (absolute / relative) ** 2
    return (error_sq / norm_sq) ** 0.5


# -- Sizing -------------------------------------------------------------------------


def _dofs_at(kind, n, space):
    return int(scimba.xp.size(build(kind, int(n), space)._initial_dofs()))


@functools.lru_cache(maxsize=None)
def dof_polynomial(kind, space):
    """The DOF count as a cubic in ``n``, fitted on 4 builds, checked on a 5th.

    Every count here is an exact cubic (a cell owns a fixed number of interior
    DOFs, faces and edges are counted per direction). Raises
    ``NotImplementedError`` when the library cannot build the row, which the
    solver's ``skip`` turns into a skipped row.
    """
    probes = np.array([1, 2, 3, 4], dtype=float)
    counts = [_dofs_at(kind, n, space) for n in probes]
    coefficients = np.polyfit(probes, counts, 3)
    if abs(np.polyval(coefficients, 5.0) - _dofs_at(kind, 5, space)) > 0.5:
        raise RuntimeError(f"{kind}/{space}: the DOF count is not cubic in n")
    return tuple(coefficients)


def size_for(kind, space, target, granularity):
    """The ``n``, a multiple of ``granularity``, whose count is closest in ratio."""
    coefficients = dof_polynomial(kind, space)
    candidates = np.arange(granularity, 64 + granularity, granularity)
    counts = np.polyval(coefficients, candidates)
    return int(candidates[np.argmin(np.abs(np.log(counts / target)))])


def levels_for(target, coarse=COARSE_TARGET):
    """Levels that put the coarsest under ``coarse`` DOFs (a factor 8 each)."""
    levels = 2
    while levels < 5 and target / 8.0 ** (levels - 1) > coarse:
        levels += 1
    return levels
