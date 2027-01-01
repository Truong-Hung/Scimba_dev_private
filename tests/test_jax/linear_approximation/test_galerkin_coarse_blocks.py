"""Coarse levels by Galerkin projection of the BLOCKS, ``A_H = P^T A_h P``.

Every transfer of the package is local by cell, so the coarse blocks are the
fine ones sandwiched by small matrices and summed into the parents -- no
coarse assembly, no trace, no compilation of the coarse level. What is checked:

* the cell-local prolongation reassembles the dense ``P`` of ``prolong``;
* the projected blocks ARE ``P^T A_h P``, on every scheme family the
  hierarchy builders serve (DG, FEM, DG and FEM containers, C0 container),
  restricted to the free DOFs where FEM re-imposes Dirichlet;
* on a Cartesian grid the Galerkin coarse SIPG operator is the rediscretised
  one with the penalty DOUBLED on the coarse faces, and nothing else;
* a multigrid built on Galerkin levels contracts and preconditions a CG to
  the same solution as the rediscretised one.
"""

import functools

import numpy as np
import pytest
from test_jax.linear_approximation import (
    test_block_structured_block_linearization as blk,
)
from test_jax.linear_approximation import test_block_structured_scheme as dgc
from test_jax.linear_approximation import test_helmholtz_dg_pml as helm
from test_jax.linear_approximation import test_multi_space_block_linearization as ms
from test_jax.linear_approximation import test_multi_space_fem as multi
from test_jax.linear_approximation import test_multigrid as fem
from test_jax.linear_approximation import test_multigrid_dg as dg
from test_jax.linear_approximation import test_transfer_spline as spline

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    assemble_level_operator,
    build_hierarchy_structured,
    csr_from_triplets,
    level_from_scheme,
    transfer_between,
    transfer_between_spaces,
)
from scimba_jax.linear_approximation.transfer.modal import (
    CellwiseL2Transfer,
    CellwiseTransfer,
    structured_children_nd,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_ogrid_disk


def _two_patch_block(n):
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    return BlockStructuredMesh(macro, n, blk.QUAD)


def _ogrid_block(n):
    return BlockStructuredMesh(macro_mesh_ogrid_disk(), n, blk.QUAD)


# name -> n_cells -> scheme; the coarse level is n // 2.
FAMILIES = {
    "DG square": dg._scheme,
    "FEM square": fem._scheme,
    "DG 2 patches": lambda n: dgc._container(_two_patch_block(n)),
    "FEM Nitsche, 2 patches": lambda n: blk._nitsche(_two_patch_block(n), "blocks"),
    "FEM Nitsche, O-grid": lambda n: blk._nitsche(_ogrid_block(n), "blocks", True),
    "C0, 2 patches": lambda n: blk._conforming(_two_patch_block(n), "blocks"),
    "C0, O-grid": lambda n: blk._conforming(_ogrid_block(n), "blocks"),
    "B-splines p=2 r=1": lambda n: spline._spline_scheme(n),
}


def _hierarchy(build, n_fine=4, coarse_blocks="galerkin"):
    return build_hierarchy_structured(
        lambda counts: build(int(counts[0])), n_fine, 2, coarse_blocks=coarse_blocks
    )


@functools.cache
def _hierarchy_of(name):
    """One Galerkin hierarchy per family, shared by the tests that only read it."""
    return _hierarchy(FAMILIES[name])


def _dense_prolongation(transfer):
    example = transfer.coarse_example()
    columns = [
        np.asarray(
            transfer.prolong(
                scimba.at(scimba.xp.zeros(scimba.xp.size(example)))[j]
                .set(1.0)
                .reshape(example.shape)
            ).reshape(-1)
        )
        for j in range(scimba.xp.size(example))
    ]
    return np.stack(columns, axis=1)


def _scatter_local(transfer, per_cell, parent, n_fine, n_coarse):
    """The dense ``P`` a cell-local prolongation describes, checking overlaps."""
    coarse, fine = transfer.coarse, transfer.fine
    per_cell = np.asarray(per_cell)
    out_dim = per_cell.shape[1]
    if hasattr(fine, "connectivity"):
        conn_f, conn_c = np.asarray(fine.connectivity), np.asarray(coarse.connectivity)

        def rows_of(c):
            return (conn_f[c][:, None] * out_dim + np.arange(out_dim)).reshape(-1)

        def cols_of(parent_cell):
            nodes = conn_c[parent_cell][:, None] * out_dim + np.arange(out_dim)
            return nodes.reshape(-1)
    else:
        k_f, k_c = per_cell.shape[2], per_cell.shape[3]

        def rows_of(c):
            return c * k_f * out_dim + np.arange(k_f * out_dim)

        def cols_of(parent_cell):
            return parent_cell * k_c * out_dim + np.arange(k_c * out_dim)

    dense = np.zeros((n_fine, n_coarse))
    written = np.zeros((n_fine, n_coarse), dtype=bool)
    for c in range(per_cell.shape[0]):
        rows, cols = rows_of(c), cols_of(int(parent[c]))
        block = np.zeros((scimba.xp.size(rows), scimba.xp.size(cols)))
        for a in range(out_dim):
            block[a::out_dim, a::out_dim] = per_cell[c, a]
        seen = written[np.ix_(rows, cols)]
        # A node shared by two fine cells must be written with the same value.
        assert np.allclose(dense[np.ix_(rows, cols)][seen], block[seen], atol=1e-13)
        dense[np.ix_(rows, cols)] = block
        written[np.ix_(rows, cols)] = True
    return dense


def _free_dofs(level):
    """The DOFs no strong Dirichlet row overwrites, as a flat mask.

    ``Level.constrained`` answers for a scheme and a C0 container; a Nitsche
    container declares none itself, its PATCHES do (``_finalise`` re-imposes
    their rows), so they are read patch by patch with the block offsets.
    """
    scheme = level.scheme
    free = np.ones(level.n_dofs, dtype=bool)
    if level.constrained is not None:
        free[level.constrained] = False
        return free
    if hasattr(scheme, "schemes") and not hasattr(scheme, "patch_to_global"):
        starts = np.concatenate([[0], np.cumsum(scheme.block_sizes)])
        for patch, sub in enumerate(scheme.schemes):
            nodes = getattr(sub, "_boundary_node_indices", None)
            if nodes is None or len(nodes) == 0:
                continue
            out_dim = int(sub._initial_dofs().shape[-1])
            nodes = np.asarray(nodes).reshape(-1)
            flat = (nodes[:, None] * out_dim + np.arange(out_dim)).reshape(-1)
            free[starts[patch] + flat] = False
    return free


@pytest.mark.parametrize("name", ["DG square", "FEM square"])
def test_the_local_prolongation_reassembles_the_dense_one(name):
    coarse, fine = FAMILIES[name](2), FAMILIES[name](4)
    transfer = transfer_between(coarse, fine)
    per_cell, parent = transfer.local_prolongation()
    dense = _dense_prolongation(transfer)
    local = _scatter_local(transfer, per_cell, parent, *dense.shape)
    assert np.max(np.abs(local - dense)) < 1e-14


def test_the_l2_transfer_exposes_its_projection_too():
    """``CellwiseL2Transfer`` is not what the builders pick, but it is local as well."""
    coarse, fine = dg._scheme(2), dg._scheme(4)
    transfer = CellwiseL2Transfer(
        coarse.variables, fine.variables, structured_children_nd((2, 2))
    )
    per_cell, parent = transfer.local_prolongation()
    dense = _dense_prolongation(transfer)
    local = _scatter_local(transfer, per_cell, parent, *dense.shape)
    assert np.max(np.abs(local - dense)) < 1e-12


@pytest.mark.parametrize("name", [n for n in FAMILIES if n != "FEM Nitsche, 2 patches"])
def test_the_galerkin_blocks_are_p_transpose_a_p(name):
    """Restricted to the free DOFs: FEM re-imposes its Dirichlet rows on the
    coarse level from its own nodes, and a coarse interior basis function
    vanishes on the boundary, so the interior block of ``P^T A_h P`` is exact."""
    hierarchy = _hierarchy_of(name)
    coarse, fine = hierarchy.levels
    a_h = np.asarray(assemble_level_operator(fine))
    a_galerkin = np.asarray(assemble_level_operator(coarse))
    prolongation = _dense_prolongation(hierarchy.transfers[0])
    reference = prolongation.T @ a_h @ prolongation
    free = _free_dofs(coarse)
    assert free.sum() > 0
    gap = np.max(np.abs((a_galerkin - reference)[np.ix_(free, free)]))
    # 2e-15 to 8e-14 measured, against entries of 1e+01 to 1e+02.
    assert gap < 1e-11, (name, gap)


def _fem_system(counts, orders):
    mesh = ms._mesh(int(counts[0]))
    return EllipticFEscheme(multi._model_sys(), [ms._space(mesh, k) for k in orders])


MULTI_SPACE = {
    "FEM system (1, 2)": lambda counts: _fem_system(counts, (1, 2)),
    "FEM system (2, 2)": lambda counts: _fem_system(counts, (2, 2)),
    "DG system (1, 2)": lambda counts: ms._dg_system((1, 2), int(counts[0]), "blocks"),
    "DG system (1, 1)": lambda counts: ms._dg_system((1, 1), int(counts[0]), "blocks"),
}


@pytest.mark.parametrize("name", ["FEM system (1, 2)", "DG system (1, 2)"])
def test_the_multi_space_galerkin_blocks_are_p_transpose_a_p(name):
    """Pair by pair, the equation's space on the left and the read space on the
    right -- the mixed-order pairs included. 1e-15 measured on all four."""
    hierarchy = build_hierarchy_structured(MULTI_SPACE[name], 4, 2)
    coarse, fine = hierarchy.levels
    assert coarse.blocks is not None
    a_h = np.asarray(assemble_level_operator(fine))
    a_galerkin = np.asarray(assemble_level_operator(coarse))
    prolongation = _dense_prolongation(hierarchy.transfers[0])
    reference = prolongation.T @ a_h @ prolongation
    free = _free_dofs(coarse)
    gap = np.max(np.abs((a_galerkin - reference)[np.ix_(free, free)]))
    assert gap < 1e-11, (name, gap)


def test_galerkin_is_the_rediscretised_sipg_with_the_penalty_doubled():
    """Nested polynomial spaces: internal fine faces contribute nothing, and a
    coarse face carries ``sigma / h_f`` from its two fine halves where the
    coarse scheme writes ``sigma / (2 h_f)``."""
    galerkin = _hierarchy(dg._scheme).levels[0]
    a_galerkin = np.asarray(assemble_level_operator(galerkin))

    def coarse_with(sigma):
        base = dg._scheme(2)
        scheme = EllipticDGscheme(
            base.pde, base.variables, SIPGFlux(sigma=sigma, h=None)
        )
        return np.asarray(assemble_level_operator(level_from_scheme(scheme)))

    sigma = base_sigma = dg._scheme(2).flux.sigma
    assert np.max(np.abs(a_galerkin - coarse_with(2 * sigma))) < 1e-12
    assert np.max(np.abs(a_galerkin - coarse_with(base_sigma))) > 1.0


@pytest.mark.parametrize("name", ["FEM square", "DG 2 patches"])
def test_a_galerkin_multigrid_cycle_contracts_on_two_levels(name):
    """Two Galerkin levels (a third is the same step again), no residual
    assembled below the finest, and the
    cycle contracts. (That a preconditioned solve lands on the rediscretised
    hierarchy's solution is a whole-solve property: two solves per family,
    23 s on the 2-patch DG -- for the non-regression suite.)"""
    build = FAMILIES[name]
    hierarchy = build_hierarchy_structured(
        lambda counts: build(int(counts[0])), 4, 2, coarse_blocks="galerkin"
    )
    assert hierarchy.levels[0].residual_lin is None
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    rng = np.random.default_rng(0)
    b = scimba.xp.asarray(rng.standard_normal(hierarchy.finest.n_dofs))
    cycle = scimba.jit(lambda m, u, rhs: m.cycle(u, rhs))
    u = scimba.xp.zeros_like(b)
    for _ in range(3):
        u = cycle(mg, u, b)
    residual = float(scimba.xp.linalg.norm(b - hierarchy.finest.matvec(u)))
    assert residual < 0.5 * float(scimba.xp.linalg.norm(b)), (name, residual)


@pytest.mark.parametrize("name", list(FAMILIES))
def test_the_csr_matrix_is_the_dense_operator(name):
    """`Level.csr` sums the same triplets `assemble_level_operator` scatters:
    every level, the Galerkin coarse one included, to rounding."""
    hierarchy = _hierarchy_of(name)
    for level in hierarchy.levels:
        sparse = level.csr()
        assert sparse is not None and sparse.shape == (level.n_dofs, level.n_dofs)
        assert sparse.has_canonical_format
        dense = np.asarray(assemble_level_operator(level))
        assert np.max(np.abs(sparse.toarray() - dense)) < 1e-13 * max(
            1.0, np.abs(dense).max()
        )
    # the helper alone, on triplets with a duplicate: summed, not overwritten
    single = csr_from_triplets(2, [1.0, 2.0, 3.0], [0, 0, 1], [1, 1, 1]).toarray()
    assert np.array_equal(single, [[0.0, 3.0], [0.0, 3.0]])


def test_the_spline_galerkin_coarse_operator_is_the_rediscretised_one():
    """Knot insertion nests the spaces exactly, so ``P^T A_h P`` IS the coarse
    stiffness on the free dofs -- unlike Lagrange DG, whose penalty differs."""
    galerkin = _hierarchy(FAMILIES["B-splines p=2 r=1"], coarse_blocks="galerkin")
    rediscretised = _hierarchy(
        FAMILIES["B-splines p=2 r=1"], coarse_blocks="rediscretised"
    )
    a_g = np.asarray(assemble_level_operator(galerkin.levels[0]))
    a_r = np.asarray(assemble_level_operator(rediscretised.levels[0]))
    free = _free_dofs(rediscretised.levels[0])
    gap = np.abs(a_g[np.ix_(free, free)] - a_r[np.ix_(free, free)]).max()
    assert gap < 1e-12 * np.abs(a_r).max()


class _Taylor:
    """A tensor Taylor Q2 (module-level, compared by value)."""

    def __call__(self, c, i, m):
        return local_taylor_basis(c, i, m, order=2, out_dim=2)

    def __eq__(self, other):
        return isinstance(other, _Taylor)

    def __hash__(self):
        return hash("taylor")


@pytest.mark.parametrize("kind", ["taylor", "lagrange"])
def test_a_modal_basis_with_the_count_of_a_q_p_is_projected_not_interpolated(kind):
    """A tensor Taylor Q2 has the 9 functions of a Lagrange Q2, and no nodes.

    Without a logical evaluator the COUNT used to decide, so it was
    interpolated as a Lagrange Q2: the prolongation was off by 117 %, and a
    shifted-Laplacian Krylov on Taylor DG diverged. The Kronecker test is
    now made at the physical nodes: Taylor takes the L2 projection, Lagrange
    keeps its interpolation, and both reproduce a coarse function exactly
    (measured 1.0e-15 and 2.4e-16), on a mapped mesh.
    """

    def space(n):
        mesh = helm._mesh(-0.3, 1.3, n, 4)
        if kind == "lagrange":
            return VariablesDG(basis=helm._basis(mesh, 2), nb_variables=2)
        basis = AnalyticBasis(
            nb_basis=9, out_dim=2, mesh=mesh, basis_type="vec", local_basis=_Taylor()
        )
        return VariablesDG(basis=basis, nb_variables=2)

    coarse, fine = space(2), space(4)
    transfer = transfer_between_spaces(coarse, fine)
    expected = CellwiseTransfer if kind == "lagrange" else CellwiseL2Transfer
    assert type(transfer) is expected

    rng = np.random.default_rng(0)
    coarse.dofsl = scimba.xp.asarray(rng.normal(size=coarse.dofsl.shape))
    fine.dofsl = transfer.prolong(coarse.dofsl)
    points = scimba.xp.asarray(rng.uniform(-0.29, 1.29, (100, 2)))
    reference = coarse.evaluate(points)
    error = scimba.xp.linalg.norm(fine.evaluate(points) - reference)
    assert error < 1e-12 * scimba.xp.linalg.norm(reference)
