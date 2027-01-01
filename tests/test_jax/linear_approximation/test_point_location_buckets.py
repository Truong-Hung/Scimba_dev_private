"""Point location by bucket candidates, and the inverse of a pole's cells (plan P7).

A distorted disc of ``Q_2`` cells whose inner ring is collapsed at the centre
(a pole, as the cap of a flux-aligned mesh at the magnetic axis): every node
and random interior points are located by ``locator="buckets"`` with their
preimages mapping back; the pole's cells invert without ``nan``; points off
the mesh are reported, their preimage clamped to the cell; the branch-free
pointwise search agrees with the batch one; the buckets are the default.

Every quadrature point of a mesh is located in its own cell (its cell inverts
exactly): a coarse pole (the inverse map rejected its own points), layers
thinner than their edges bulge, uniform and graded (the corner planes rank the
right cell last), two sheets of thick curved cells (an unconverged preimage of
a wrong cell, inside it, ranked first; the bucket's padding took the second place).
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import scimba  # noqa: E402
from scimba_jax.linear_approximation.meshes.cell_maps import (  # noqa: E402
    PatchCells,
    unstructured_from_cells,
)
from scimba_jax.linear_approximation.quad.gauss_quad import (  # noqa: E402
    UnitSquareTensorized,
)

xp = scimba.xp


class PolarMap:
    """``y -> r (cos, 0.6 sin)(2 pi y_1)``, ``r = y_0 (1 + 0.15 sin 3 theta)``."""

    def forward(self, y):
        """The map at a batch of reference points ``(n, 2)``."""
        y = xp.atleast_2d(y)
        theta = 2.0 * np.pi * y[:, 1]
        r = y[:, 0] * (1.0 + 0.15 * xp.sin(3.0 * theta))
        return xp.stack([r * xp.cos(theta), 0.6 * r * xp.sin(theta)], -1)


def polar_mesh(n_r=3, n_t=12, order=2, locator="buckets"):
    """The distorted disc, its first ring collapsed at the pole."""
    cells = PatchCells([PolarMap()], [(n_r, n_t)])
    quad = UnitSquareTensorized(dim=2, order=order + 2)
    return unstructured_from_cells(
        [cells], order, quad, collapsed=True, locator=locator
    )


@pytest.fixture(scope="module")
def mesh():
    return polar_mesh()


def _maps_back(mesh, cells, y, points):
    images = scimba.vmap(lambda c, z: mesh._cell_forward(c)(z))(cells, y)
    return np.abs(np.asarray(images) - np.asarray(points)).max()


def test_buckets_locate_every_node_and_interior_point(mesh):
    rng = np.random.default_rng(0)
    inside = PolarMap().forward(xp.asarray(rng.uniform(0.02, 0.98, (64, 2))))
    points = xp.concatenate([xp.asarray(np.asarray(mesh.nodes)), inside])
    cells, x_hat, ok = mesh.locate(points)
    assert bool(np.all(np.asarray(ok)))
    assert np.all(np.isfinite(np.asarray(x_hat)))
    assert _maps_back(mesh, cells, x_hat, points) < 1e-10


def test_the_pole_cells_invert_without_nan(mesh):
    pole = int(np.argmin(np.linalg.norm(np.asarray(mesh.nodes), axis=1)))
    at_pole = np.nonzero(np.any(np.asarray(mesh.cells) == pole, axis=1))[0]
    point = xp.asarray(np.asarray(mesh.nodes)[pole])[None]
    for c in at_pole:
        x_hat = np.asarray(mesh._cell_to_unit_hypercube(int(c), point))
        assert np.all(np.isfinite(x_hat))


def test_points_off_the_mesh_are_reported_and_clamped(mesh):
    outside = xp.asarray([[1.5, 0.0], [0.0, 1.2], [-2.0, -2.0]])
    _, x_hat, ok = mesh.locate(outside)
    assert not bool(np.any(np.asarray(ok)))
    x_hat = np.asarray(x_hat)
    assert np.all((x_hat >= 0.0) & (x_hat <= 1.0))


def test_the_pointwise_search_is_the_batch_one(mesh):
    rng = np.random.default_rng(1)
    points = PolarMap().forward(xp.asarray(rng.uniform(0.05, 0.95, (64, 2))))
    cells, x_hat, _ = mesh.locate(points)
    one = scimba.jit(scimba.vmap(mesh.locate_pointwise))(points)
    assert np.array_equal(np.asarray(one[0]), np.asarray(cells))
    assert np.allclose(np.asarray(one[1]), np.asarray(x_hat), atol=1e-12)


def test_buckets_are_the_default_and_the_walk_an_option():
    """``"buckets"`` is every unstructured mesh's default since plan P7 (the
    greedy walk misplaced 6 % of the JET cell list's nodes, silently); the
    walks stay available for simple meshes."""
    from scimba_jax.linear_approximation.meshes.point_location import CellLocator

    default = unstructured_from_cells(
        [PatchCells([PolarMap()], [(2, 6)])],
        2,
        UnitSquareTensorized(dim=2, order=4),
        collapsed=True,
    )
    assert default.locator_strategy == "buckets"
    assert CellLocator(default).strategy == "buckets"
    greedy = polar_mesh(n_r=2, n_t=6, locator="greedy")
    assert greedy.locator_strategy == "greedy"
    with pytest.raises(ValueError, match="locator"):
        polar_mesh(locator="walk")


class LayerMap:
    """Layers of an ellipse's ring: thickness ``thick * n_r`` in all, graded."""

    def __init__(self, thickness, grade=1.0):
        self.thickness, self.grade = thickness, grade

    def forward(self, y):
        """The map at a batch of reference points ``(n, 2)``."""
        y = xp.atleast_2d(y)
        theta = 2.0 * np.pi * y[:, 1]
        r = 1.0 + self.thickness * y[:, 0] ** self.grade
        return xp.stack([3.0 + r * xp.cos(theta), 1.5 * r * xp.sin(theta)], -1)


def _layers(n_r, n_t, order, thickness, grade=1.0):
    cells = PatchCells([LayerMap(thickness, grade)], [(n_r, n_t)])
    return unstructured_from_cells(
        [cells], order, UnitSquareTensorized(dim=2, order=order + 2)
    )


def _check_every_quadrature_point(mesh):
    """And random points of every cell."""
    n = mesh.n_cells_total
    hats = np.concatenate(
        [
            np.asarray(mesh.ref_quad.volumic_points),
            np.random.default_rng(3).uniform(0.0, 1.0, (24, 2)),
        ]
    )
    q = len(hats)
    images = scimba.jit(
        scimba.vmap(lambda c: scimba.vmap(mesh._cell_forward(c))(xp.asarray(hats)))
    )(xp.arange(n))
    flat = images.reshape(-1, 2)
    own = np.repeat(np.arange(n), q)
    cells, x_hat, ok = mesh.locate(flat)
    assert bool(np.all(np.asarray(ok)))
    assert np.array_equal(np.asarray(cells), own)
    hats = np.tile(hats, (n, 1))
    assert np.abs(np.asarray(x_hat) - hats).max() < 1e-8
    some = flat[:: max(1, len(flat) // 256)]
    one = scimba.jit(scimba.vmap(mesh.locate_pointwise))(some)[0]
    assert np.array_equal(np.asarray(one), own[:: max(1, len(flat) // 256)])


@pytest.mark.parametrize("order", [2, 3])
def test_every_quadrature_point_of_a_coarse_pole(order):
    _check_every_quadrature_point(polar_mesh(n_r=2, n_t=6, order=order))


@pytest.mark.parametrize(
    "n_r, n_t, order, thickness, grade",
    [(16, 8, 2, 0.16, 1.0), (16, 8, 3, 0.16, 1.0), (16, 24, 2, 0.16, 2.0)],
)
def test_every_quadrature_point_of_thin_layers(n_r, n_t, order, thickness, grade):
    mesh = _layers(n_r, n_t, order, thickness, grade)
    _check_every_quadrature_point(mesh)


def test_a_straight_mesh_has_no_fitted_merit():
    """The corner planes are the cells: no table, the same search as before."""

    class Sheared:
        def forward(self, y):
            y = xp.atleast_2d(y)
            return xp.stack([y[:, 0] + 0.3 * y[:, 1], y[:, 1]], -1)

    quad = UnitSquareTensorized(dim=2, order=4)
    mesh = unstructured_from_cells([PatchCells([Sheared()], [(3, 4)])], 2, quad)
    assert "fit_used" not in mesh._locator_arrays
    _check_every_quadrature_point(mesh)


#: Three Q2 cells of the JET section inside psi_N = 0.95 (two flux sheets).
JET_CELLS = [
    [
        [3.654368, -0.056282],
        [3.659977, -0.038487],
        [3.66527, -0.020701],
        [3.686161, -0.073104],
        [3.691977, -0.054426],
        [3.697466, -0.035763],
        [3.705185, -0.083172],
        [3.711113, -0.063959],
        [3.716707, -0.044766],
    ],
    [
        [3.705185, -0.083172],
        [3.711113, -0.063959],
        [3.716707, -0.044766],
        [3.720121, -0.091076],
        [3.726136, -0.071443],
        [3.731812, -0.051834],
        [3.732006, -0.097364],
        [3.738091, -0.077397],
        [3.743833, -0.057457],
    ],
    [
        [3.692305, -0.121659],
        [3.698918, -0.102406],
        [3.705185, -0.083172],
        [3.707049, -0.130414],
        [3.713761, -0.110733],
        [3.720121, -0.091076],
        [3.718778, -0.137376],
        [3.725569, -0.117356],
        [3.732006, -0.097364],
    ],
]


def test_an_unconverged_preimage_of_a_wrong_cell_does_not_win():
    """A point of the second cell: the four Newton steps in the first end inside
    it (0.55, 0.38), 3e-2 away from the point; ranked by how far outside its cell
    a preimage is, signed, it came before the right one (0.3807, 0.3807), and the
    bucket's padding, copies of the first cell, took the second place."""
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        UnstructuredMesh,
    )

    # a stack of thin cells apart: buckets of six cells, the others padded to it
    side = np.linspace(0.0, 1.0, 3)
    square = np.stack(np.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)
    stack = [
        np.array([3.9, -0.06]) + (square + [0.0, k]) * [0.05, 0.002] for k in range(6)
    ]
    cells = np.concatenate([np.array(JET_CELLS), np.array(stack).round(9)])
    nodes, index = np.unique(cells.reshape(-1, 2), axis=0, return_inverse=True)
    mesh = UnstructuredMesh(
        nodes, index.reshape(-1, 9), UnitSquareTensorized(dim=2, order=6), order=2
    )
    _check_every_quadrature_point(mesh)
