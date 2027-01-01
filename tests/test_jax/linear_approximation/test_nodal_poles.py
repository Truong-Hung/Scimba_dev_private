"""C^0 nodal numbering with poles: collapsed patch sides merged into one DOF.

Geometry: ``macro_mesh_polar_disk``, a disk cut into polar sectors whose inner
side collapses to the centre. Without the option the ``q + 1`` nodes of each
collapsed side stay distinct (a collapsed side is not an interface) and the
field is multivalued at the pole. Checked: the DOF count, one DOF at the
centre whose every patch-local copy sits at the centre, a single-valued
field there, the explicit and detected forms agree, a mesh without pole is
untouched, and Poisson on the disk converges with the merged numbering.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import BlockStructuredNodalDofMap
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.singular_points import (
    block_continuity,
    block_singular_points,
)
from scimba_jax.linear_approximation.error_analysis import (
    h1_seminorm_error,
    l2_error,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    macro_face_name,
    macro_face_side,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.macro_mesh import (
    macro_mesh_ogrid_disk,
    macro_mesh_polar_disk,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
SECTORS = 3
_DISKS = {}


def _disk_macro(sectors=SECTORS):
    if sectors not in _DISKS:
        angles = np.linspace(0.0, 2.0 * np.pi, sectors + 1)
        _DISKS[sectors] = macro_mesh_polar_disk(1.0, angles=angles)
    return _DISKS[sectors]


def _block(n, q, sectors=SECTORS):
    return BlockStructuredMesh(
        _disk_macro(sectors),
        n,
        UnitSquareTensorized(dim=2, order=2 * q + 2),
        inverse_expansion_order=2,
    )


def _positions(block, table, q):
    """Reference nodes of every patch pushed to the plane, per global DOF."""
    coords = [np.full(2, np.nan)] * table.n_nodes_total
    spread = np.zeros(table.n_nodes_total)
    for mesh, to_global in zip(block.meshes, table.patch_to_global):
        n_cells = tuple(int(c) for c in np.atleast_1d(mesh.n_cells))
        n_nodes = tuple(n * q + 1 for n in n_cells)
        midx = np.unravel_index(np.arange(int(np.prod(n_nodes))), n_nodes)
        ref = np.stack([midx[d] / (n_cells[d] * q) for d in range(2)], axis=1)
        pos = np.asarray(mesh.mapping.local_mapping(xp.asarray(ref)))
        for local, glob in enumerate(to_global):
            if np.isnan(coords[glob][0]):
                coords[glob] = pos[local]
            else:
                spread[glob] = max(
                    spread[glob], float(np.linalg.norm(coords[glob] - pos[local]))
                )
    return np.array(coords), spread


@pytest.mark.parametrize("q, sectors", [(1, 3), (3, 5), (2, 3)])
def test_the_dof_count_has_one_dof_at_the_centre(q, sectors):
    """``1 + m N^2`` DOFs, ``N = n q`` nodes per side (``m`` sectors, ``n`` cells).

    The rings ``r = 1..N`` carry ``m N`` nodes each and the centre one; the
    numbering without the option has ``m N (N + 1)``, ``m N - 1`` more
    (the ``q + 1`` nodes of each collapsed side, but the corner shared by the
    interfaces).
    """
    n = 2
    block = _block(n, q, sectors)
    big_n = n * q
    merged = BlockStructuredNodalDofMap(block, q).build()
    plain = BlockStructuredNodalDofMap(block, q, poles=None).build()
    assert merged.n_nodes_total == 1 + sectors * big_n**2
    assert plain.n_nodes_total == sectors * big_n * (big_n + 1)
    coords, spread = _positions(block, merged, q)
    # what was identified coincides, and only the centre sits at the origin
    assert spread.max() < 1e-13
    at_centre = np.flatnonzero(np.linalg.norm(coords, axis=1) < 1e-13)
    assert len(at_centre) == 1
    # every node of every collapsed side is that one DOF
    pole = int(at_centre[0])
    for patch, to_global in enumerate(merged.patch_to_global):
        side = np.asarray(to_global).reshape(big_n + 1, big_n + 1)[0]
        assert np.all(side == pole), patch
    assert merged.owner[pole] == 0
    # the pole is seen by every node of every collapsed side
    multiplicity = np.bincount(
        np.concatenate(merged.patch_to_global), minlength=merged.n_nodes_total
    )
    assert multiplicity[pole] == sectors * (big_n + 1)


def test_the_options_agree_and_none_is_the_old_numbering():
    """``"auto"``, the detected list, a ``PoleSpec`` list and the plain sides
    give one table; ``None`` and ``False`` give the numbering without poles."""
    block = _block(2, 2)
    found = block_singular_points(block)
    assert len(found.poles) == 1
    auto = BlockStructuredNodalDofMap(block, 2).build()
    sides = found.poles[0][1]
    for poles in (
        found,
        found.poles,
        [sides],
        [list(sides)],
        block_continuity(block, 1)[1],
    ):
        assert BlockStructuredNodalDofMap(block, 2, poles=poles).build() == auto
    plain = BlockStructuredNodalDofMap(block, 2, poles=None).build()
    assert BlockStructuredNodalDofMap(block, 2, poles=False).build() == plain
    assert BlockStructuredNodalDofMap(block, 2, poles=[]).build() == plain
    assert auto.n_nodes_total < plain.n_nodes_total


def test_a_partial_pole_and_bad_arguments():
    """One explicit side merges only its own nodes; a side that is not
    collapsed, an empty pole and a wrong string are refused."""
    block = _block(2, 2)
    one = BlockStructuredNodalDofMap(block, 2, poles=[[(0, (0, False))]]).build()
    plain = BlockStructuredNodalDofMap(block, 2, poles=None).build()
    # the side's 5 nodes: its two ends (classes of the neighbours' ends) and 3 free
    assert one.n_nodes_total == plain.n_nodes_total - 4
    with pytest.raises(ValueError, match="not collapsed"):
        BlockStructuredNodalDofMap(block, 2, poles=[[(0, (0, True))]]).build()
    with pytest.raises(ValueError, match="at least one"):
        BlockStructuredNodalDofMap(block, 2, poles=[[]]).build()
    with pytest.raises(ValueError, match="poles must be"):
        BlockStructuredNodalDofMap(block, 2, poles="all").build()


def test_a_mesh_without_a_collapsed_side_is_untouched():
    """The O-grid disk has no pole: the default is the old numbering, and the
    cheap filter never reaches the mappings."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    block = BlockStructuredMesh(macro, 2, UnitSquareTensorized(dim=2, order=6))
    auto = BlockStructuredNodalDofMap(block, 2).build()
    assert auto == BlockStructuredNodalDofMap(block, 2, poles=None).build()
    assert (auto.n_nodes_total, auto.n_shared) == (89, 32)


# -- Poisson on the disk --------------------------------------------------------


def _exact(x):
    r2 = x[..., 0:1] ** 2 + x[..., 1:2] ** 2
    return (1.0 - r2) * xp.sin(x[..., 0:1] + 0.5 * x[..., 1:2]) + 0.3 * x[..., 0:1]


def _laplacian_of(u):
    def scalar(z):
        return u(z)[..., 0]

    def lap(z):
        return xp.trace(scimba.jacfwd(scimba.jacfwd(scalar))(z))

    return lap


def _minus_laplacian(x):
    lap = _laplacian_of(_exact)
    return -(lap(x)[None] if x.ndim == 1 else scimba.vmap(lap)(x)[:, None])


_MODELS = {}


def _model(sides):
    if sides not in _MODELS:
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_minus_laplacian))
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(_exact))
        _MODELS[sides] = model
    return _MODELS[sides]


def _container(n, q, poles="auto"):
    """Dirichlet on the circle only: the collapsed sides carry no boundary term."""
    block = _block(n, q)
    macro = block.macro
    collapsed = {
        (patch, macro_face_name(2, face))
        for _, sides in block_singular_points(block).poles
        for patch, side in sides
        for face in range(4)
        if macro_face_side(2, face) == tuple(side)
    }
    sides = [
        [s for s in physical_boundary_sides(macro, p) if (p, s) not in collapsed]
        for p in range(macro.n_cells)
    ]
    every = tuple(sorted({s for patch in sides for s in patch}))
    schemes = [
        EllipticFEscheme(
            _model(every),
            lagrange_space(mesh, q),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
        )
        for p, mesh in enumerate(block.meshes)
    ]
    extraction = None
    if poles is None:
        table = BlockStructuredNodalDofMap(block, q, poles=None).build()
        extraction = ExtractionOperator.from_block_table(table)
    return block, ConformingBlockStructuredFEscheme(
        block, schemes, extraction=extraction
    )


def _errors(n, q, poles="auto"):
    _, container = _container(n, q, poles)
    container.solve(solver=LinearSolve())
    l2 = np.sqrt(sum(float(l2_error(s, _exact)) ** 2 for s in container.schemes))
    h1 = np.sqrt(
        sum(float(h1_seminorm_error(s, _exact)) ** 2 for s in container.schemes)
    )
    return l2, h1


def _values_near_the_pole(block, container, r=1e-6):
    """The solved field a distance ``r`` from the centre, in each sector."""
    mid = np.pi / SECTORS
    out = []
    for k in range(SECTORS):
        t = 2.0 * mid * k + mid
        x = xp.asarray(np.array([[r * np.cos(t), r * np.sin(t)]]))
        out.append(float(container.schemes[k].variables.evaluate(x)[0, 0]))
    return np.array(out)


def _node_reference(scheme, nodes, q):
    mesh = scheme.variables.mesh
    n_cells = tuple(int(c) for c in np.atleast_1d(mesh.n_cells))
    n_nodes = tuple(n * q + 1 for n in n_cells)
    midx = np.unravel_index(np.asarray(nodes), n_nodes)
    return np.stack([midx[d] / (n_cells[d] * q) for d in range(2)], axis=1)


def test_a_vertex_spec_in_a_continuity_list_is_skipped():
    """A ``block_continuity`` point list can be passed as is."""
    from scimba_jax.linear_approximation.basis.singular_points import VertexSpec

    block = _block(2, 2)
    points = [VertexSpec(corners=((0, (0, 0)),))] + block_continuity(block, 1)[1]
    table = BlockStructuredNodalDofMap(block, 2, poles=points).build()
    assert table == BlockStructuredNodalDofMap(block, 2).build()
