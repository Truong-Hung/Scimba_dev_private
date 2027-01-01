"""The generic constraint-based builder of ``E`` against today's DOF tables (S3).

Continuity is imposed as equality of the physical jets of the two sides at
sample points of each interface, and ``E`` comes out of an echelon form on
masters chosen in patch order. Where a table exists, the builder must give it
back exactly (same masters, same numbering, entries exactly 0 / 1): C^0
nodal on the curved O-grid disk, C^n Hermite-Bezier on rotated patches, the
B-spline window of ``BSplineDofMap`` (cells as patches), and the signed
RT / Nedelec tables from the normal / tangential traces. A spline patch cut
in two and glued C^r is the single-patch spline space again, and the
dimension is ``sum n_p - rank C``, checked against independent counts.
"""

import functools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_space,
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    local_rt_basis,
    local_rt_basis_by_logical,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.continuity import (
    PatchSpace,
    VariablesPatchSpace,
    VectorVariablesPatchSpace,
    block_interfaces,
    cell_patch_spaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BlockStructuredNodalDofMap,
    BlockStructuredVectorDofMap,
    BSplineDofMap,
)
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    BlockStructuredHermiteDofMap,
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_ogrid_disk

QUAD = UnitSquareTensorized(dim=2, order=4)

# Unit square, four patches on the 3 x 3 vertex grid with three orientations
# (as in test_hermite_bezier_blocks).
_FOUR = MacroMesh.from_lagrange(
    np.array([[i / 2, j / 2] for i in range(3) for j in range(3)], float),
    np.array([[0, 1, 3, 4], [4, 7, 3, 6], [5, 4, 2, 1], [4, 5, 7, 8]]),
    1,
)
# Unit square cut at x = 1/2, same orientation.
_TWO = MacroMesh.from_lagrange(
    np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float),
    np.array([[0, 3, 1, 4], [1, 4, 2, 5]]),
    1,
)


@functools.lru_cache(maxsize=8)
def _bspline(order, regularity):
    return (
        lambda y, i, m: local_bspline_basis(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        lambda y, i, m: local_bspline_basis_by_logical(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
    )


def _bspline_space(mesh, order, regularity):
    phys, logical = _bspline(order, regularity)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=phys,
        local_basis_by_logical=logical,
        spline_regularity=regularity,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


def _glue(block, spaces, order):
    patches = [VariablesPatchSpace(v) for v in spaces]
    return continuity_extraction(patches, block_interfaces(block, order))


def test_c0_nodal_on_the_curved_disk_is_the_block_table():
    """Q2 on the O-grid disk (a vertex in three patches): the very table."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    block = BlockStructuredMesh(macro, 2, UnitSquareTensorized(dim=2, order=6))
    spaces = [lagrange_space(mesh, 2) for mesh in block.meshes]
    extraction, report = _glue(block, spaces, 0)
    table = BlockStructuredNodalDofMap(block, 2).build()
    assert extraction.is_permutation
    assert extraction == ExtractionOperator.from_block_table(table)
    assert extraction.block_table() == table
    assert report.n_global == table.n_nodes_total == 89
    # Measured 2e-12 (the matching of the curved sides by Newton).
    assert report.residual < 1e-10


@pytest.mark.parametrize("order", [1, 2])
def test_cn_hermite_bezier_on_rotated_patches_is_the_block_table(order):
    """C^n imposed by physical jets reproduces the shared vertex derivatives."""
    block = BlockStructuredMesh(
        _FOUR, 2, UnitSquareTensorized(dim=2, order=2 * order + 2)
    )
    spaces = [
        VariablesFE(
            basis=hermite_bezier_basis(mesh, order),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
        for mesh in block.meshes
    ]
    extraction, report = _glue(block, spaces, order)
    table = BlockStructuredHermiteDofMap(block, order).build()
    assert extraction.is_permutation
    assert extraction.block_table() == table
    assert report.residual < 1e-10


def test_the_bspline_window_is_cells_glued_cr():
    """Cells as patches, glued C^r: the window of ``BSplineDofMap``, renumbered.

    The builder numbers the global DOFs by master (cell order), the window by
    the C order of the global functions: the same permutation table up to
    that relabelling, with exact weights 1.
    """
    mesh = cartesian_mesh((3, 2), quad_order=4)
    space = _bspline_space(mesh, 2, 1)
    cells, interfaces = cell_patch_spaces(space, order=1)
    extraction, report = continuity_extraction(cells, interfaces)
    connectivity = np.asarray(space._connectivity_static.array)
    assert extraction.is_permutation and extraction.signs is None
    assert report.n_global == space.n_nodes_total
    relabel = -np.ones(report.n_global, dtype=np.int64)
    for cell, table in enumerate(extraction.index):
        mine, theirs = table.array, connectivity[cell]
        assert np.all((relabel[mine] == -1) | (relabel[mine] == theirs))
        relabel[mine] = theirs
    assert np.array_equal(np.sort(relabel), np.arange(report.n_global))


def _glued_values(block, spaces, extraction, points):
    """The glued space's basis at physical points of the unit square (patch by x)."""
    out = np.zeros((points.shape[0], extraction.n_global))
    for patch, (mesh, space) in enumerate(zip(block.meshes, spaces)):
        lo = np.asarray(mesh.mapping.local_mapping(scimba.xp.zeros((1, 2))))[0]
        hi = np.asarray(mesh.mapping.local_mapping(scimba.xp.ones((1, 2))))[0]
        inside = np.all((points >= lo - 1e-14) & (points < hi), axis=1)
        y = (points[inside] - lo) / (hi - lo)
        cols, values = VariablesPatchSpace(space).basis_jets(y, 0)
        local = np.zeros((y.shape[0], space.n_nodes_total))
        np.add.at(local, (np.arange(y.shape[0])[:, None], cols), values[:, 0])
        out[inside] = local @ extraction.patch_matrix(patch).toarray()
    return out


@pytest.mark.parametrize("glue", [2, 1])
def test_a_cut_spline_patch_glued_cr_is_the_single_patch_space(glue):
    """Cubic C^2 B-splines cut at x = 1/2: glued C^2, the single-patch space.

    Glued C^1 only, the space is the single-patch one with a double knot at the
    cut: one more function per row of the cut. Both checked by rank against
    the reference space (the dimension formula ``sum n_p - rank C``).
    """
    p, r = 3, 2
    block = BlockStructuredMesh(_TWO, 2, QUAD)
    spaces = [_bspline_space(mesh, p, r) for mesh in block.meshes]
    extraction, report = _glue(block, spaces, glue)
    assert report.n_global == report.n_local - report.rank
    n_x, n_y = 4 * (p - r) + r + 1, 2 * (p - r) + r + 1  # single 4 x 2 patch
    expected = n_x * n_y + (r - glue) * n_y
    assert report.n_global == expected
    points = np.random.default_rng(0).random((200, 2))
    glued = _glued_values(block, spaces, extraction, points)
    single = _bspline_space(cartesian_mesh((4, 2), quad_order=4), p, r)
    reference = np.zeros((200, single.n_nodes_total))
    cols, values = VariablesPatchSpace(single).basis_jets(points, 0)
    np.add.at(reference, (np.arange(200)[:, None], cols), values[:, 0])
    joint = np.linalg.matrix_rank(np.hstack([glued, reference]), tol=1e-9)
    assert np.linalg.matrix_rank(glued, tol=1e-9) == expected
    assert joint == expected  # the single-patch space is inside the glued one
    if glue == r:
        assert joint == single.n_nodes_total


def test_the_dimension_on_four_patches():
    """Four bicubic C^2 spline patches glued C^2: the 2 x 2-patch single space."""
    p, r = 3, 2
    four = MacroMesh.from_lagrange(
        np.array([[i / 2, j / 2] for i in range(3) for j in range(3)], float),
        np.array([[0, 3, 1, 4], [3, 6, 4, 7], [1, 4, 2, 5], [4, 7, 5, 8]]),
        1,
    )
    block = BlockStructuredMesh(four, 1, QUAD)
    spaces = [_bspline_space(mesh, p, r) for mesh in block.meshes]
    _, report = _glue(block, spaces, r)
    n = 2 * (p - r) + r + 1
    assert report.n_local == 4 * (p + 1) ** 2
    assert report.n_global == report.n_local - report.rank == n * n


# Six patches of the unit square, each turned by its own quarter turn (the
# corner order of a square in tensor order: c00, c01, c10, c11).
_QUARTER_TURNS = ((0, 1, 2, 3), (1, 3, 0, 2), (3, 2, 1, 0), (2, 0, 3, 1))


def _turned_box(nx=3, ny=2, seed=0):
    rng = np.random.default_rng(seed)
    nodes = np.array(
        [
            [x, y]
            for x in np.linspace(0.0, 1.0, nx + 1)
            for y in np.linspace(0.0, 1.0, ny + 1)
        ]
    )
    cells = []
    for i in range(nx):
        for j in range(ny):
            c = [
                i * (ny + 1) + j,
                i * (ny + 1) + j + 1,
                (i + 1) * (ny + 1) + j,
                (i + 1) * (ny + 1) + j + 1,
            ]
            cells.append([c[k] for k in _QUARTER_TURNS[int(rng.integers(0, 4))]])
    return MacroMesh.from_lagrange(nodes, np.array(cells), order=1)


@functools.lru_cache(maxsize=8)
def _vector_family(kind, order):
    physical, logical, layout = {
        "rt": (local_rt_basis, local_rt_basis_by_logical, rt_dof_layout),
        "nedelec": (
            local_nedelec_basis,
            local_nedelec_basis_by_logical,
            nedelec_dof_layout,
        ),
    }[kind]
    return (
        LocalBasis(physical, order=order, out_dim=2),
        LocalBasis(logical, order=order, out_dim=2),
        layout(order, 2),
    )


@pytest.mark.parametrize("macro", ["turned", "disk"])
@pytest.mark.parametrize("kind, trace", [("rt", "normal"), ("nedelec", "tangential")])
def test_rt_and_nedelec_traces_give_the_signed_tables(macro, kind, trace):
    """Order 1 (two moments per face, reversed between turned patches)."""
    macro = (
        _turned_box()
        if macro == "turned"
        else macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    )
    block = BlockStructuredMesh(macro, 2, QUAD)
    physical, logical, layout = _vector_family(kind, 1)
    spaces = []
    for mesh in block.meshes:
        basis = AnalyticBasis(
            nb_basis=layout.nb_local_dofs(2),
            out_dim=2,
            mesh=mesh,
            basis_type="field",
            local_basis=physical,
            local_basis_by_logical=logical,
            dof_layout=layout,
        )
        spaces.append(VariablesVectorElement(basis=basis, nb_variables=2))
    patches = [VectorVariablesPatchSpace(v) for v in spaces]
    extraction, report = continuity_extraction(
        patches, block_interfaces(block, 0, trace)
    )
    table = BlockStructuredVectorDofMap(block, spaces).build()
    assert extraction.is_permutation and extraction.signs is not None
    assert extraction.block_table() == table
    # Measured 1.5e-12 on the disk (curved sides matched by Newton).
    assert report.residual < 1e-10


class _FoldedPiece(PatchSpace):
    """Two elements of one patch whose common edge is a hairpin (a fold).

    ``F(u, t) = (u, (t - 1/2)^2)``: the edge ``u = 1`` of piece ``a`` and the
    edge ``u = 0`` of piece ``b`` (``F(u + 1, t)``) are the same folded curve;
    the Jacobian is singular at the fold, where Gauss-Newton from the nearest
    seed stalls (``F`` is only first order accurate there).
    """

    dim = 2
    degree = 2
    breaks = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    n_dofs = 1
    regularity = None

    def __init__(self, shift):
        self.shift = shift

    def map_parts(self):
        return _folded_map, np.array([self.shift])


def _folded_map(arg, y):
    return scimba.xp.stack([y[0] + arg[0], (y[1] - 0.5) ** 2])


def test_matching_two_elements_of_one_patch_along_a_hairpin_edge():
    from scimba_jax.linear_approximation.basis.continuity import (
        InterfaceSpec,
        _side_b_points,
    )

    spaces = [_FoldedPiece(0.0), _FoldedPiece(1.0)]
    spec = InterfaceSpec(0, (0, True), 1, (0, False), 1)
    t = np.linspace(0.0, 1.0, 11)
    y_a = np.stack([np.ones_like(t), t], axis=1)
    x_a = np.stack([np.ones_like(t), (t - 0.5) ** 2], axis=1)
    y_b, (x_b, _, _) = _side_b_points(spaces, spec, y_a, x_a)
    assert np.abs(x_b - x_a).max() < 1e-12
    # the identity change of parameter is the answer, not the other branch
    assert np.abs(y_b[:, 1] - t).max() < 1e-12


def test_the_extraction_in_a_host_worker_is_the_same_bit_for_bit():
    """``background=True``: the dissection in a worker process, the same E."""
    p, r = 3, 2
    four = MacroMesh.from_lagrange(
        np.array([[i / 2, j / 2] for i in range(3) for j in range(3)], float),
        np.array([[0, 3, 1, 4], [3, 6, 4, 7], [1, 4, 2, 5], [4, 7, 5, 8]]),
        1,
    )
    block = BlockStructuredMesh(four, 1, QUAD)
    patches = [VariablesPatchSpace(_bspline_space(m, p, r)) for m in block.meshes]
    interfaces = block_interfaces(block, r)
    here, report = continuity_extraction(patches, interfaces)
    job = continuity_extraction(patches, interfaces, background=True)
    there, report_there = job.result()
    assert (here.matrix() != there.matrix()).nnz == 0
    assert report_there.residual == report.residual
    assert report_there.n_global == report.n_global
