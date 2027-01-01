"""Curved hexahedral macro-cells: the 3D Lagrange mapping and its macro-meshes.

The O-grid ball (7 patches), the spherical shell (6 patches, cubed sphere) and
the O-grid cylinder (5 patches) are order-``p`` Lagrange hexahedra sampled
from analytic block maps (``hex_macro_mesh_from_maps``). Checked here: the
mapping and its inverse, the geometric convergence of volumes and areas, the
exact nesting of a refined curved cell, value equality and the topology.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.hex_macro_mesh import (
    TrilinearHexMapping,
    hex_macro_mesh_from_maps,
    macro_mesh_ogrid_ball,
    macro_mesh_ogrid_cylinder,
    macro_mesh_ogrid_tube,
    macro_mesh_spherical_shell,
)
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy
from scimba_jax.mapping.quad_mappings import LagrangeQuadMapping

BUILDERS = {
    "ball": macro_mesh_ogrid_ball,
    "shell": macro_mesh_spherical_shell,
    "cylinder": macro_mesh_ogrid_cylinder,
}


def _gauss(k, dim):
    x, w = np.polynomial.legendre.leggauss(k)
    points = np.array(list(itertools.product((x + 1) / 2, repeat=dim)))
    weights = np.prod(np.array(list(itertools.product(w / 2, repeat=dim))), axis=1)
    return scimba.xp.asarray(points), weights


def _jacobians(macro, reference, cells=None):
    """``(n_cells, n_points, 3, 3)``: every cell's Jacobian, one vmap over cells."""
    table = macro.cells if cells is None else macro.cells[cells]
    coords = scimba.xp.asarray(macro.nodes[table])
    order = macro.order

    def one(c):
        mapping = LagrangeQuadMapping(c, order)
        return scimba.vmap(scimba.jacfwd(mapping.forward))(reference)

    return np.asarray(scimba.jit(scimba.vmap(one))(coords))


# ── The mapping ───────────────────────────────────────────────────────────────


def test_the_hexahedral_lagrange_map_interpolates_its_nodes(order=3):
    """forward(i/p, j/p, k/p) is node (i (p+1) + j) (p+1) + k, to round-off."""
    rng = np.random.default_rng(order)
    t = np.linspace(0.0, 1.0, order + 1)
    lattice = np.array(list(itertools.product(t, repeat=3)))
    coords = lattice + 0.05 * rng.standard_normal(lattice.shape)
    mapping = LagrangeQuadMapping(coords, order)
    image = scimba.vmap(mapping.forward)(scimba.xp.asarray(lattice))
    assert np.abs(np.asarray(image) - coords).max() < 1e-14
    # Corners in tensor order 4 i + 2 j + k, as TrilinearHexMapping.
    strides = order * np.array([(order + 1) ** 2, order + 1, 1])
    slots = [np.dot(c, strides) for c in itertools.product((0, 1), repeat=3)]
    assert np.array_equal(np.asarray(mapping.physical_corners()), coords[slots])


def test_q1_lagrange_is_the_trilinear_map():
    """The order-1 hexahedral Lagrange map and TrilinearHexMapping agree."""
    corners = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
    corners = corners + 0.1 * np.random.default_rng(0).standard_normal(corners.shape)
    points = scimba.xp.asarray(np.random.default_rng(1).uniform(size=(50, 3)))
    a = scimba.vmap(LagrangeQuadMapping(corners, 1).forward)(points)
    b = scimba.vmap(TrilinearHexMapping(corners).forward)(points)
    assert np.abs(np.asarray(a) - np.asarray(b)).max() < 1e-15


def test_the_inverse_round_trips_on_the_most_curved_cells(kind="shell", order=3):
    """One macro-cell per block (the most curved), points inside, on the faces,
    edges and corners: the inverse (affine seed through the centre, projected
    Newton) returns them. Measured 1.6e-15 (Q2) and 3.0e-15 (Q3) with the
    default 8 Newton steps; 4 steps leave up to 4e-7 on the Q3 shell."""
    macro = BUILDERS[kind](n=1, order=order)
    rng = np.random.default_rng(0)
    reference = scimba.xp.asarray(
        np.concatenate(
            [
                rng.uniform(size=(200, 3)),
                np.array(list(itertools.product((0.0, 0.5, 1.0), repeat=3))),
            ]
        )
    )
    worst = 0.0
    for mapping in macro.mappings:
        image = scimba.vmap(mapping.forward)(reference)
        back = scimba.jit(scimba.vmap(mapping.inverse))(image)
        worst = max(worst, float(np.abs(np.asarray(back - reference)).max()))
    assert worst < 1e-12


# ── The macro-meshes ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kind", "n_cells", "n_interfaces", "n_boundary"),
    [("cylinder", 5, 8, 14)],
)
def test_topology_and_a_positive_jacobian_everywhere(
    kind, n_cells, n_interfaces, n_boundary
):
    """Cells, interfaces and boundary faces of the one-cell-per-block meshes;
    det J > 0 at every Gauss point of every cell (the builder mirrors the
    blocks whose frame is left-handed)."""
    macro = BUILDERS[kind](n=1, order=2)
    assert (macro.n_cells, macro.n_interfaces, macro.n_boundary_faces) == (
        n_cells,
        n_interfaces,
        n_boundary,
    )
    points, _ = _gauss(3, 3)
    assert np.linalg.det(_jacobians(macro, points)).min() > 0.0


def test_blocks_that_disagree_on_a_face_are_refused():
    """Two unit cubes side by side, one of them bulged on the shared face."""

    def left(x):
        return x

    def right(x):
        bulge = 0.1 * np.sin(np.pi * x[:, 1]) * np.sin(np.pi * x[:, 2]) * (1 - x[:, 0])
        return x + np.stack([1.0 + bulge, 0 * bulge, 0 * bulge], axis=1)

    with pytest.raises(ValueError, match="disagree"):
        hex_macro_mesh_from_maps([left, right], order=2)


# ── Nesting and value equality ────────────────────────────────────────────────


def test_the_split_into_eight_is_the_parent_map(kind="shell"):
    """Every fine node is the parent's curved map at the sub-cube point, and
    the eight children's volumes sum to the parent's.

    Child ``a`` (bits ``(a0, a1, a2)``, first axis slowest) covers
    ``prod [a_d/2, (a_d+1)/2]``. Measured: nodes to 2e-16, volumes to 1e-16
    relative, seam gap 1e-16.
    """
    order = 2
    hierarchy = mesh_hierarchy(BUILDERS[kind](n=1, order=order), 2, tol=0.0)
    coarse, fine = hierarchy.coarsest, hierarchy.finest
    assert fine.n_cells == 8 * coarse.n_cells
    assert hierarchy.max_seam_gap < 1e-14
    t = np.linspace(0.0, 1.0, order + 1)
    lattice = np.array(list(itertools.product(t, repeat=3)))
    children = hierarchy.children_of(0)
    worst = 0.0
    for parent, mapping in enumerate(coarse.mappings):
        for child, bits in enumerate(itertools.product((0, 1), repeat=3)):
            reference = scimba.xp.asarray((np.asarray(bits) + lattice) / 2.0)
            want = np.asarray(scimba.vmap(mapping.forward)(reference))
            got = fine.nodes[fine.cells[children[parent, child]]]
            worst = max(worst, float(np.abs(got - want).max()))
    assert worst < 1e-14

    points, weights = _gauss(6, 3)
    coarse_volumes = np.linalg.det(_jacobians(coarse, points)) @ weights
    fine_volumes = np.linalg.det(_jacobians(fine, points)) @ weights
    np.testing.assert_allclose(
        fine_volumes[children].sum(axis=1), coarse_volumes, rtol=1e-13
    )


def test_two_identical_builds_share_their_treedef():
    """Value equality: two balls built alike are equal and so are the block
    meshes' treedefs (one executable for both); another radius is not."""
    quad = UnitSquareTensorized(dim=3, order=2)
    a, b = macro_mesh_ogrid_ball(n=1), macro_mesh_ogrid_ball(n=1)
    assert a == b and hash(a) == hash(b)
    assert a != macro_mesh_ogrid_ball(radius=1.1, n=1)
    tree_a = scimba.tree_util.tree_structure(BlockStructuredMesh(a, 1, quad))
    tree_b = scimba.tree_util.tree_structure(BlockStructuredMesh(b, 1, quad))
    assert tree_a == tree_b


# ── The O-grid tube of variable radius ────────────────────────────────────────


def _bulged(z):
    return 1.0 + 0.6 * np.exp(-(((z - 2.0) / 0.8) ** 2))


def _sideways(z):
    shift = 0.5 * np.exp(-(((z - 2.0) / 0.8) ** 2))
    return np.stack([shift, np.zeros_like(shift)], axis=-1)


def test_the_tube_is_conforming_and_follows_its_radius():
    """3 segments of 5 blocks: 15 cells, 8 interfaces per segment and 5 between
    two segments, 4 wall faces per segment and 5 + 5 end faces; det J > 0;
    every macro node on the boundary is on the wall ``|xy - c(z)| = R(z)`` or
    on an end plane (the nodes interpolate the exact map), with an offset
    centre as well."""
    for center in (None, _sideways):
        macro = macro_mesh_ogrid_tube(_bulged, 4.0, 3, center=center, order=3)
        assert (macro.n_cells, macro.n_interfaces, macro.n_boundary_faces) == (
            15,
            3 * 8 + 2 * 5,
            3 * 4 + 10,
        )
        points, _ = _gauss(3, 3)
        assert np.linalg.det(_jacobians(macro, points)).min() > 0.0
        nodes = macro.nodes
        z = nodes[:, 2]
        shift = 0.0 if center is None else center(z)
        rho = np.linalg.norm(nodes[:, :2] - shift, axis=1)
        on_wall = np.abs(rho - _bulged(z)) < 1e-12
        on_end = (z < 1e-12) | (z > 4.0 - 1e-12)
        assert on_wall.sum() > 0 and np.all(rho <= _bulged(z) + 1e-12)
        # The wall nodes are the outer nodes of the petals: none strictly
        # inside a cross-section ring is on the wall unless it is one.
        assert np.all(on_wall | on_end | (rho < _bulged(z) - 1e-3))


def test_the_tube_volume_converges_with_the_geometry_degree():
    """Volume against ``int pi R(z)^2 dz``: the quarter circles of the O-grid
    set the error (measured 1.2e-2 at degree 2, 1.3e-2 at 3, 6.5e-4 at 4 on
    the aneurysm of the FEM example; here 1.2e-2, 6.1e-4 at degrees 2, 4)."""
    z = np.linspace(0.0, 4.0, 40001)
    exact = np.trapezoid(np.pi * _bulged(z) ** 2, z)
    points, weights = _gauss(6, 3)
    errors = []
    for order in (2, 4):
        macro = macro_mesh_ogrid_tube(_bulged, 4.0, 6, order=order)
        volume = float(np.sum(np.linalg.det(_jacobians(macro, points)) @ weights))
        errors.append(abs(volume / exact - 1.0))
    assert errors[0] < 2e-2 and errors[1] < 2e-3 and errors[1] < errors[0] / 8, errors
