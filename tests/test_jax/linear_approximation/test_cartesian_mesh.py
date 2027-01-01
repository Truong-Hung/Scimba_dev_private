"""``cartesian_mesh`` should build exactly the mesh its manual equivalent
would (identity on ``[0, 1]^dim``, or an affine box), and -- the reason it
memoizes its mapping instead of building a fresh closure per call -- two
calls with the same arguments must reuse the same pytree treedef, so JIT
does not recompile just because the mesh was rebuilt.
"""

import scimba
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh


def test_identity_mesh_matches_dim_and_bounds():
    mesh = cartesian_mesh(n_cells=[4, 3], quad_order=3)
    assert mesh.dim == 2
    assert mesh.is_identity_mapping
    assert tuple(int(n) for n in mesh.n_cells) == (4, 3)

    pts = mesh.evaluate_mesh_points()
    assert scimba.xp.all(pts >= 0.0) and scimba.xp.all(pts <= 1.0)


def test_affine_box_mesh_maps_into_bounds():
    bounds = [(-3.0, 3.0), (-3.0, 3.0)]
    mesh = cartesian_mesh(n_cells=[6, 6], quad_order=3, bounds=bounds)
    assert not mesh.is_identity_mapping

    pts = mesh.evaluate_mesh_points()
    assert scimba.xp.all(pts >= -3.0) and scimba.xp.all(pts <= 3.0)
    # a mesh confined to [0, 1]^dim would never reach this far out
    assert scimba.xp.max(scimba.xp.abs(pts)) > 1.0


def test_affine_box_mesh_total_volume_matches_box():
    bounds = [(-2.0, 1.0), (0.0, 4.0)]
    mesh = cartesian_mesh(n_cells=[5, 5], quad_order=4, bounds=bounds)
    w, _ = mesh.evaluate_mesh_weights_points()
    expected_volume = (bounds[0][1] - bounds[0][0]) * (bounds[1][1] - bounds[1][0])
    assert scimba.xp.isclose(scimba.xp.sum(w), expected_volume)


def test_1d_segment_mesh():
    bounds = [(2.0, 5.0)]
    mesh = cartesian_mesh(n_cells=[10], quad_order=2, bounds=bounds)
    assert mesh.dim == 1
    w, x = mesh.evaluate_mesh_weights_points()
    assert scimba.xp.isclose(scimba.xp.sum(w), 3.0)
    assert scimba.xp.all(x >= 2.0) and scimba.xp.all(x <= 5.0)


def test_identity_mapping_is_a_shared_singleton():
    mesh_a = cartesian_mesh(n_cells=[4])
    mesh_b = cartesian_mesh(n_cells=[9])
    assert mesh_a.mapping[0] is mesh_b.mapping[0]


def test_affine_mapping_is_cached_per_bounds():
    bounds = [(-1.0, 1.0)]
    mesh_a = cartesian_mesh(n_cells=[4], bounds=bounds)
    mesh_b = cartesian_mesh(n_cells=[9], bounds=bounds)
    assert mesh_a.mapping[0] is mesh_b.mapping[0]

    other_bounds = [(-2.0, 2.0)]
    mesh_c = cartesian_mesh(n_cells=[4], bounds=other_bounds)
    assert mesh_c.mapping[0] is not mesh_a.mapping[0]


def test_rebuilding_the_same_mesh_keeps_the_same_treedef():
    """Same shape as the ``no_prior``/``with_prior_*`` categories rebuilding
    a fresh mesh at every call in the enriched-approach examples: unless the
    mapping instance is stable, each rebuild gets its own treedef and JIT
    recompiles for no geometric reason."""
    bounds = [(-3.0, 3.0), (-3.0, 3.0)]
    mesh_1 = cartesian_mesh(n_cells=[6, 6], quad_order=3, bounds=bounds)
    mesh_2 = cartesian_mesh(n_cells=[6, 6], quad_order=3, bounds=bounds)
    assert scimba.tree_util.tree_structure(mesh_1) == scimba.tree_util.tree_structure(
        mesh_2
    )


def test_is_identity_mapping_override():
    """A consumer that mandates a flag regardless of geometry (e.g.
    ``PeriodicEllipticDGscheme``) must be able to force it."""
    bounds = [(-1.0, 1.0), (-1.0, 1.0)]
    mesh = cartesian_mesh(n_cells=[4, 4], bounds=bounds, is_identity_mapping=True)
    assert mesh.is_identity_mapping

    mesh = cartesian_mesh(n_cells=[4, 4], is_identity_mapping=False)
    assert not mesh.is_identity_mapping


def test_cartesian_mesh_is_jit_compatible():
    bounds = [(-1.0, 1.0), (0.0, 2.0)]
    mesh = cartesian_mesh(n_cells=[4, 4], quad_order=3, bounds=bounds)

    @scimba.jit
    def total_weight(mesh: Mesh) -> scimba.xp.ndarray:
        w, _ = mesh.evaluate_mesh_weights_points()
        return scimba.xp.sum(w)

    assert scimba.xp.isclose(total_weight(mesh), 4.0)


def test_fast_face_neighbours_match_the_general_path_with_sentinels():
    """The 1D and 2D fast paths give the nd path's neighbours, sentinels
    included (the 1D path once returned cell ``n`` for the last face)."""
    for n_cells in ([3], [3, 2]):
        mesh = cartesian_mesh(n_cells=n_cells, quad_order=2)
        faces = scimba.xp.arange(mesh.n_faces)
        fast = mesh._face_fidx_to_neighbors_fidx(faces)
        general = mesh._nd_face_fidx_to_neighbors_fidx(faces)
        for got, want in zip(fast, general, strict=True):
            assert scimba.xp.all(got == want)
        left, right = fast
        assert int(scimba.xp.max(right)) < mesh.n_cells_total
        for i in range(mesh.n_faces):
            assert mesh.get_face_index_from_two_neighbors(left[i], right[i]) == i
