"""Cell localisation must agree between the fast paths and the general one.

``Mesh`` installs ``_1d_find_cell_index`` / ``_2d_find_cell_index`` in place of
the general implementation, so a fast path that drifts from it is invisible
until something downstream breaks. The 1-D one used to return only the *first*
point's cell for a whole batch, which silently evaluated every point in one
cell (post-processed evaluation, plotting).
"""

import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

_QUAD_ORDER = 3


def _mesh(dim, n_cells):
    mapping_id = InvertibleFunction(lambda x: x, lambda y: y)
    return Mesh(
        dim=dim,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=dim, order=_QUAD_ORDER),
        mapping=Mapping(mappings=[mapping_id] * dim),
    )


def test_1d_batch_gives_one_index_per_point():
    """A batch must return one cell per point, not the first point's cell."""
    mesh = _mesh(1, (8,))
    pts = scimba.xp.array([[0.01], [0.2], [0.45], [0.7], [0.99]])
    _, flat = mesh.find_cell_index(pts)

    assert flat.shape == (5,)
    assert scimba.xp.array_equal(flat, scimba.xp.array([0, 1, 3, 5, 7]))


def test_1d_single_point_still_returns_a_scalar():
    """The single-point contract the local evaluators rely on is unchanged."""
    mesh = _mesh(1, (8,))
    _, flat = mesh.find_cell_index(scimba.xp.array([[0.7]]))

    assert flat.shape == ()
    assert int(flat) == 5


@pytest.mark.parametrize("dim, n_cells", [(1, (8,)), (2, (4, 4))])
def test_fast_path_agrees_with_the_general_implementation(dim, n_cells):
    """Whatever the fast path does, it must be what the general code does."""
    mesh = _mesh(dim, n_cells)
    coords = scimba.xp.linspace(0.02, 0.98, 6)
    pts = (
        coords[:, None]
        if dim == 1
        else scimba.xp.stack([coords, coords[::-1]], axis=-1)
    )

    _, fast = mesh.find_cell_index(pts)
    _, general = Mesh.find_cell_index(mesh, pts)

    assert scimba.xp.array_equal(fast, general)
