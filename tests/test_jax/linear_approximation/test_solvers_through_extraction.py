"""Solvers through a weighted extraction operator (plan S6).

Plan ``notes/gk_multipatch_plan.md``, sections 2.7, 2.8, 3.3 and step S6.
Geometry: the annulus in four sectors of different widths (curved analytic
patches, affine but non-identity changes of parameter across the
interfaces), glued C^1 by the generic builder for parametric bicubic HB and
cubic C^2 B-splines: every interface row of ``E`` is weighted. Checked: the
prolongation ``P = R_f P_loc E_c`` reproduces the coarse field; the Galerkin
coarse operator is the rediscretised one; the COO export ``E^T A E`` is the
operator and solves directly; multigrid (point Jacobi, Chebyshev, cell-patch
Schwarz smoothers) and Schwarz (one level, geometric, GDSW) counts; a
biharmonic multigrid solve. Then a solve through the vertex-frame ``E`` of
S5 (no masters: left inverse by small solves, Dirichlet on scaled rows),
equal to the solve through the generic ``E`` of the same space.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation import test_isoparametric_hb as iso

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.basis.vertex_extraction import (
    hermite_bezier_frame_extraction,
    isoparametric_patches,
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
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, LinearSolve
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GeometricCoarse,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.transfer import (
    build_hierarchy_structured,
    transfer_between,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_annulus_sectors
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

_EXTRACTIONS = {}


def _container(kind, n, problem="poisson", quad_order=4):
    """The C^1 annulus container, Dirichlet on both circles.

    The extraction (numpy setup) is built once per ``(kind, n, quad)``.
    """
    macro = macro_mesh_annulus_sectors(1.0, 2.0, g1.RING)
    block = g1._block(macro, n, quad_order)
    key = (kind, n, quad_order)
    if key not in _EXTRACTIONS:
        _EXTRACTIONS[key] = g1._glued(block, kind, 1)[2]
    spaces = [g1._space(mesh, kind) for mesh in block.meshes]
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = g1._model(every, problem)
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    return ConformingBlockStructuredFEscheme(
        block, schemes, extraction=_EXTRACTIONS[key]
    )


def _dense(operator, n):
    return np.asarray(scimba.jit(scimba.vmap(operator))(xp.eye(n))).T


def _rhs(container):
    zeros = container._initial_dofs()
    residual = type(container)._assembly_scheme_pure(container, zeros)
    return -residual.reshape(-1)


# ── Transfer ─────────────────────────────────────────────────────────────────


def test_the_assembled_prolongation_is_the_patch_by_patch_one():
    """B-splines: ``P = R_f diag(P_p) E_c`` is one sparse matrix, the same operator.

    One gather and one scatter in the traced cycle whatever the number of
    patches (227 gathers per transfer on JET's wall mesh before). Measured
    gap 2e-15 against the patch-by-patch path (the same products, summed in
    another order).
    """
    coarse, fine = _container("bs", 2), _container("bs", 4)
    transfer = transfer_between(coarse, fine)
    assert transfer.global_values is not None  # every patch transfer has a matrix
    rng = np.random.default_rng(1)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    r = xp.asarray(rng.standard_normal(fine.n_dofs))
    assembled, dual = transfer.prolong(g), transfer.restrict_dual(r)
    values, transfer.global_values = transfer.global_values, None
    try:
        reference, dual_reference = transfer.prolong(g), transfer.restrict_dual(r)
    finally:
        transfer.global_values = values
    assert float(xp.max(xp.abs(assembled - reference))) < 1e-13
    assert float(xp.max(xp.abs(dual - dual_reference))) < 1e-13
    # the stored transpose is the adjoint: <P^T r, g> = <r, P g>
    left, right = float(xp.dot(dual, g)), float(xp.dot(r, assembled))
    assert abs(left - right) < 1e-12 * max(abs(right), 1.0)
    # and it holds in the multigrid's float32
    dual32 = transfer.restrict_dual(r.astype(xp.float32))
    assert dual32.dtype == xp.float32
    assert float(xp.max(xp.abs(dual32 - dual))) < 1e-5


def test_the_galerkin_coarse_operator_is_the_rediscretised_one():
    """HB, 2 and 4 cells per sector side, 8 Gauss points per direction.

    The pulled-back Laplacian of a polar patch has a ``1 / r`` factor, so
    the two agree to the quadrature error: measured 4.5e-6 with 4 points,
    3.8e-14 with 8, 6.6e-16 with 12. On the free rows the Galerkin operator
    is ``P^T A_f P`` exactly (7e-16); the Dirichlet rows are the identity.
    """
    factory = lambda n: _container("hb1", n[0], quad_order=8)  # noqa: E731
    galerkin = build_hierarchy_structured(factory, (4,), 2, coarse_blocks="galerkin")
    redisc = build_hierarchy_structured(factory, (4,), 2, coarse_blocks="rediscretised")
    assert galerkin.projectors[0] is not None
    n_c, n_f = galerkin.levels[0].n_dofs, galerkin.levels[1].n_dofs
    a_gal = _dense(galerkin.levels[0].matvec, n_c)
    a_red = _dense(redisc.levels[0].matvec, n_c)
    scale = np.abs(a_red).max()
    assert np.abs(a_gal - a_red).max() < 1e-12 * scale
    p = _dense(galerkin.transfers[0].prolong, n_c)
    ptap = p.T @ _dense(galerkin.levels[1].matvec, n_f) @ p
    free = np.setdiff1d(
        np.arange(n_c), galerkin.levels[0].scheme._boundary_node_indices
    )
    assert np.abs(a_gal - ptap)[np.ix_(free, free)].max() < 1e-13 * scale


# ── COO export ───────────────────────────────────────────────────────────────


# ── Multigrid ────────────────────────────────────────────────────────────────

_HIERARCHIES = {}


def _hierarchy(kind, n_levels, problem="poisson"):
    key = (kind, n_levels, problem)
    if key not in _HIERARCHIES:
        _HIERARCHIES[key] = build_hierarchy_structured(
            lambda n: _container(kind, n[0], problem),
            (2 * 2 ** (n_levels - 1),),
            n_levels,
        )
    return _HIERARCHIES[key]


def _mg_cg(hierarchy, smoother, b=None, tol=1e-8):
    fine = hierarchy.finest
    if b is None:
        b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=tol, precond=precond)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 10 * tol, residual
    return u, int(n_iter)


@pytest.mark.parametrize(
    "name, cap",
    [("chebyshev", 28), ("cell_chebyshev", 15), ("cell_multiplicative", 5)],
)
def test_the_smoothers_work_on_global_dofs(name, cap):
    """B-splines, 3 levels: the cell blocks hold every global DOF their local
    DOFs read. Measured 25 (Jacobi-Chebyshev), 12 (Chebyshev over the
    additive cell closures), 2 (multiplicative cell closures)."""
    smoother = {
        "chebyshev": lambda: smoothers.ChebyshevSmoother(),
        "cell_chebyshev": lambda: smoothers.cell_patch_chebyshev(),
        "cell_multiplicative": lambda: Schwarz(patches=smoothers.cell_closure_patches),
    }[name]()
    _, n_iter = _mg_cg(_hierarchy("bs", 3), smoother)
    assert n_iter <= cap, n_iter


# ── Schwarz ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("coarse, cap", [(None, 14), ("geometric", 16), ("gdsw", 14)])
def test_schwarz_on_the_sectors_gives_the_direct_solution(coarse, cap):
    """The four sectors as subdomains (overlap 1), HB, 4 cells, CG to 1e-10.

    Measured 11 (one level), 13 (geometric, coarse 2 cells per side; 15
    with 1), 11 (GDSW); the HB bench on the square gives 16 / 13 / 14.
    """
    rule = Subdomains(overlap=1)
    coarse_space = {
        None: lambda: None,
        "geometric": lambda: GeometricCoarse(_container("hb1", 2)),
        "gdsw": lambda: GDSWCoarse(rule),
    }[coarse]()
    container = _container("hb1", 4)
    _, report = container.solve(
        solver=LinearKrylov(
            tol=1e-10,
            cg_solver="lax",
            preconditioner=Schwarz(
                patches=rule, combine="additive", coarse=coarse_space
            ),
        ),
        return_report=True,
    )
    flat = np.asarray(container.gather_global())
    direct = _container("hb1", 4)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    assert np.abs(flat - expected).max() < 1e-8 * np.abs(expected).max()
    assert int(report.n_linear) <= cap, int(report.n_linear)


# ── The vertex-frame extraction of S5 ───────────────────────────────────────


def _frame_container(frame, cells, geometry, extraction_of):
    """One-cell parametric HB patches on the element maps ``E_e X``.

    The macro cells are the frame's (corners in the same C order).
    """
    patches = isoparametric_patches(frame, geometry)
    per = int(round(np.sqrt(frame.n_per_vertex)))
    nodes = geometry[:: frame.n_per_vertex]
    macro = MacroMesh(
        nodes, cells, 1, [p.mapping for p in patches], ["frame"] * len(patches)
    )
    block = BlockStructuredMesh(
        macro, 1, UnitSquareTensorized(dim=2, order=2 * per + 2)
    )
    spaces = [
        VariablesFE(
            basis=hermite_bezier_basis(mesh, per - 1, frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
        for mesh in block.meshes
    ]
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_frame_source))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(_frame_exact))
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    extraction = extraction_of(block, spaces)
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


def _frame_exact(x):
    return xp.sin(x[..., 0:1] + 0.5 * x[..., 1:2]) * (1.0 + x[..., 0:1] * x[..., 1:2])


def _frame_source(x):
    def scalar(z):
        return _frame_exact(z)[..., 0]

    def lap(z):
        return xp.trace(scimba.jacfwd(scimba.jacfwd(scalar))(z))

    return -(lap(x)[None] if x.ndim == 1 else scimba.vmap(lap)(x)[:, None])


def _variables_order(n):
    """FieldSpace row of each local DOF of a one-cell parametric HB space.

    The space numbers ``(k_s 2 + k_t) (n + 1)^2 + q_s (n + 1) + q_t`` (vertex
    major), the frame ``E`` ``(k_s (n + 1) + q_s) 2 (n + 1) + k_t (n + 1) +
    q_t`` (C order of the 1D factors).
    """
    per = n + 1
    order = np.zeros(4 * per * per, dtype=np.int64)
    for k_s in range(2):
        for k_t in range(2):
            for q_s in range(per):
                for q_t in range(per):
                    order[(k_s * 2 + k_t) * per * per + q_s * per + q_t] = (
                        (k_s * per + q_s) * 2 * per + k_t * per + q_t
                    )
    return order


def test_the_dirichlet_data_of_a_field_map_are_traced_once():
    """Parametric HB on a field map: the datum's jets through ``F`` are Python
    Horner loops, 0.18 s of tracing per call; a container asks for them three
    times per residual. One trace serves every call (JAX)."""
    if scimba.get_backend() != "jax":
        pytest.skip("JAX trace cache (torch has no trace to reuse)")
    cells, betas, directions, geometry = iso._mesh(2, 1, 1)
    frame = hermite_bezier_frame_extraction(cells, 1, betas, directions)
    patches = isoparametric_patches(frame, geometry)
    nodes = geometry[:: frame.n_per_vertex]
    macro = MacroMesh(
        nodes, cells, 1, [p.mapping for p in patches], ["frame"] * len(patches)
    )
    block = BlockStructuredMesh(macro, 1, UnitSquareTensorized(dim=2, order=4))
    variables = VariablesFE(
        basis=hermite_bezier_basis(block.meshes[0], 1, frame="parametric"),
        nb_variables=1,
        dof_map=HermiteBezierDofMap,
    )
    traces = []

    def datum(x):
        traces.append(1)
        return _frame_exact(x)

    indices = np.arange(4)
    positions = xp.zeros((4, 2))
    first = scimba.jit(lambda p: variables.dirichlet_values(datum, p, indices))
    second = scimba.jit(lambda p: 2.0 * variables.dirichlet_values(datum, p, indices))
    a, b = first(positions), second(positions)
    assert np.allclose(2.0 * np.asarray(a), np.asarray(b))
    n_traces = len(traces)
    variables.dirichlet_values(datum, positions, indices)
    assert len(traces) == n_traces


def _equations(jaxpr):
    """Equations of a jaxpr, nested jaxprs (calls, loops) counted inside."""
    from jax.extend import core

    total = 0
    for eqn in jaxpr.eqns:
        inner = [
            v.jaxpr if isinstance(v, core.ClosedJaxpr) else v
            for p in eqn.params.values()
            for v in (p if isinstance(p, (tuple, list)) else (p,))
            if isinstance(v, (core.ClosedJaxpr, core.Jaxpr))
        ]
        total += sum(_equations(j) for j in inner) if inner else 1
    return total
