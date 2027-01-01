"""Block-structured patches: do the two sides of an interface agree?

Everything a face coupling will need rests on one property -- the two patches
describe the SAME physical points, with their own cell indices and their own
unit-cell coordinates. Pinned here on the 5-patch O-grid disk, which the plan
chose over two adjacent squares for a reason the tests below make concrete:
two of its eight interfaces need a flipped face pairing and six do not, so a
rule that is constant cannot pass.
"""

import numpy as np
import pytest

import scimba
import scimba_jax.linear_approximation.meshes.block_structured_mesh as block_mesh
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized

try:
    gmsh = pytest.importorskip("gmsh", reason="the O-grid disk is generated with gmsh")
except OSError:
    pytest.skip("gmsh not available", allow_module_level=True)

from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk  # noqa: E402

INNER = 0.5
N_CELLS = 1


@pytest.fixture(scope="module")
def disk():
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=INNER, n=1, order=2)
    return BlockStructuredMesh(macro, N_CELLS, UnitSquareTensorized(dim=2, order=3))


def _worst_point_mismatch(block):
    """How far the two sides' unit-cell points land from the face's own points.

    ⚠ Reads `interface_traces()` (the batched call) ONCE rather than looping
    over `interface_trace(pair)` -- the per-face method is jitted freshly on
    every call and its own docstring measures it at ~1.1 s/face on GPU (17 s
    for an 8-face build), while the batched form costs "a few [traced calls]
    per RUN" (`mesh_groups`'s docstring). This helper is used by three tests
    below plus the three negative-control parametrisations, so the per-face
    loop used to be paid up to 6 times over.
    """
    traces = block.interface_traces()
    worst = 0.0
    for face in range(block.n_interface_faces):
        for mesh, cell, x_hat in (
            (
                block.meshes[traces.patch_left[face]],
                traces.cell_left[face],
                traces.x_hat_left[face],
            ),
            (
                block.meshes[traces.patch_right[face]],
                traces.cell_right[face],
                traces.x_hat_right[face],
            ),
        ):
            rebuilt = np.asarray(
                mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, x_hat))
            )
            worst = max(worst, np.abs(rebuilt - np.asarray(traces.points[face])).max())
    return worst


def test_both_patches_describe_the_same_physical_points(disk):
    """The property the whole coupling rests on.

    Each side is asked for the unit-cell coordinates of the face's quadrature
    points IN ITS OWN CELL, then those are pushed back through that patch's
    mapping. Both must land on the face's points. Different numbers, same place.
    """
    assert _worst_point_mismatch(disk) < 1e-10


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        ("never flip", lambda macro, p_l, f_l, p_r, f_r: 0),
        ("always flip", lambda macro, p_l, f_l, p_r, f_r: 1),
        # The naive implementation, and the one worth pinning: on this disk
        # `neighbor_reversed` is True on all eight interfaces while only two
        # need flipping, so it gets six wrong.
        (
            "use neighbor_reversed",
            lambda macro, p_l, f_l, p_r, f_r: int(macro.neighbor_reversed[p_l, f_l]),
        ),
    ],
)
def test_a_constant_or_naive_flip_rule_breaks_the_pairing(
    disk, name, rule, monkeypatch
):
    """The negative control: without the derived rule the test must FAIL.

    Two interfaces of the disk need a flip and six do not, so no constant rule
    can pass -- and neither can ``neighbor_reversed``, which is constant HERE
    for a structural reason: every macro-cell is oriented counter-clockwise, so
    a shared edge is always traversed in opposite directions and the flag is
    always True. The rule in use (``side_orientation``, matched on the shared
    corner nodes, the same in 2D and 3D) is replaced by each of them.

    Without this control the test above proves nothing: it would pass on any
    pair of aligned patches whatever the rule.
    """
    monkeypatch.setattr(block_mesh, "side_orientation", rule)
    broken = BlockStructuredMesh(
        macro_mesh_ogrid_disk(radius=1.0, inner=INNER, n=1, order=2),
        N_CELLS,
        UnitSquareTensorized(dim=2, order=3),
    )
    assert _worst_point_mismatch(broken) > 1e-2


def test_the_normal_points_out_of_the_left_patch(disk):
    """Sign, not just direction -- a flux reads it and a wrong sign still runs.

    Checked against the two cell centroids rather than against a formula, so
    the test does not repeat the code it is checking.

    ⚠ `interface_traces()` (batched) rather than `interface_trace(pair)` in a
    loop -- see `_worst_point_mismatch`'s docstring: the per-face call is the
    measured 1.1 s/face cost, and this test only reads its `normals`/`patch_*`
    /`cell_*` fields, which the batched call gives in one traced pass.
    """
    traces = disk.interface_traces()
    for face in range(disk.n_interface_faces):
        left = np.asarray(
            disk.meshes[traces.patch_left[face]].cell_centroid(traces.cell_left[face])
        )
        right = np.asarray(
            disk.meshes[traces.patch_right[face]].cell_centroid(traces.cell_right[face])
        )
        assert np.mean(np.asarray(traces.normals[face]) @ (right - left)) > 0


def test_the_interface_weights_integrate_the_real_arc_length(disk):
    """Weights carry ``|J|``, which the Cartesian fast path would drop.

    The O-grid interfaces are the four sides of the inner square plus the four
    radial cuts from its corners to the circle, so their total length is
    ``4 (2a) + 4 (1 - a sqrt 2)`` with ``a`` the square's half-side -- a closed
    form owing nothing to the mesh.

    ⚠ This is what caught the trap: a patch built without
    ``is_identity_mapping=False`` takes the Cartesian path, whose weights have
    no ``|J|`` and whose normals are the logical axes. Its quadrature POINTS are
    still correct, so a point-coincidence check passes and the geometry looks
    healthy while every integral is wrong.

    ⚠⚠ `interface_traces()` once rather than `interface_trace(pair)` per face
    -- same 1.1 s/face cost as `_worst_point_mismatch`, and summing weights
    does not need the per-face path at all.
    """
    total = float(np.sum(np.asarray(disk.interface_traces().weights)))
    expected = 4 * (2 * INNER) + 4 * (1.0 - INNER * np.sqrt(2.0))
    assert abs(total - expected) < 1e-6 * expected


def test_the_patches_declare_a_non_identity_mapping(disk):
    """Guard on the trap above, stated rather than left to the length test."""
    assert all(not mesh.is_identity_mapping for mesh in disk.meshes)


def test_the_face_pairing_covers_every_interface_face_once(disk):
    """No face matched twice, none left out."""
    pairs = disk.interface_pairs
    left = {(int(p), int(f)) for p, f in pairs[:, [0, 1]]}
    right = {(int(p), int(f)) for p, f in pairs[:, [2, 3]]}
    assert len(left) == len(right) == pairs.shape[0]
    assert not (left & right), "a face appears on both sides of the pairing"
    # Eight macro interfaces, each cut into N_CELLS faces.
    assert pairs.shape[0] == disk.macro.n_interfaces * N_CELLS


def _two_patch_square(n_cells, quad):
    """The unit square as two patches, and the same cells as one mesh.

    Tensor node order, in which ``i`` varies slowest -- ``[(0,0), (0,1), (1,0),
    (1,1)]``, not the counter-clockwise corner order. Writing the corners CCW
    here produces two patches that share no edge and an empty interface list,
    silently.
    """
    from scimba_jax.linear_approximation.meshes.mesh import Mesh
    from scimba_jax.mapping.macro_mesh import MacroMesh
    from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    cells = np.array([[0, 3, 1, 4], [1, 4, 2, 5]])
    macro = MacroMesh.from_lagrange(points, cells, order=1)
    block = BlockStructuredMesh(macro, n_cells, quad)
    single = Mesh(
        dim=2,
        n_cells=(2 * n_cells, n_cells),
        ref_quad=quad,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return block, single


def test_the_interface_reproduces_a_single_mesh_s_interior_faces():
    """An INDEPENDENT reference, which the disk tests do not have.

    Two patches tiling the unit square give exactly the cells of one ``2n x n``
    mesh, so the faces at ``x = 1/2`` -- interior faces there, interface faces
    here -- must be the same objects: same quadrature points, same weights, same
    normals up to which side is called left.

    The disk tests check the two sides against EACH OTHER, so a systematic error
    shared by both would survive them. This one compares against a mesh built by
    a different code path, and it agrees bit for bit.
    """
    quad = UnitSquareTensorized(dim=2, order=3)
    block, single = _two_patch_square(N_CELLS, quad)
    traces = block.interface_traces()

    reference = []
    for face in np.asarray(single.internal_faces_idx):
        weights, points = single._local_weights_points_interface(int(face))
        points = np.asarray(points)
        if np.allclose(points[:, 0], 0.5):
            normals = np.asarray(single._local_unit_normals_interface(int(face)))
            reference.append((np.asarray(weights), points, normals))

    assert len(reference) == block.n_interface_faces == N_CELLS

    midpoints = traces.points.mean(1)
    reference_midpoints = np.array([r[1].mean(0) for r in reference])
    distance = np.linalg.norm(midpoints[:, None] - reference_midpoints[None], axis=-1)
    match = distance.argmin(1)
    assert distance.min(1).max() < 1e-12
    assert len(set(match)) == len(reference), "the matching is not a bijection"

    for face, other in enumerate(match):
        weights, points, normals = reference[other]
        # The two codes may enumerate a face's quadrature points either way.
        if (
            np.abs(traces.points[face] - points[::-1]).max()
            < np.abs(traces.points[face] - points).max()
        ):
            weights, points, normals = weights[::-1], points[::-1], normals[::-1]
        assert np.abs(traces.points[face] - points).max() < 1e-12
        assert np.abs(traces.weights[face] - weights).max() < 1e-12
        aligned = np.abs(traces.normals[face] - normals).max()
        opposed = np.abs(traces.normals[face] + normals).max()
        assert min(aligned, opposed) < 1e-12


def test_the_batched_traces_are_the_per_face_ones(disk):
    """``interface_traces`` is the same content, stacked -- nothing recomputed.

    ⚠ To round-off and no longer to the bit, and the reason is worth keeping:
    the batched path is ``scimba.jit``-compiled (it runs once per block mesh and
    eager it cost seconds of dispatch), while ``interface_trace`` stays eager.
    XLA fuses and reassociates, so the two agree to an ulp rather than exactly.
    Measured on this disk: every field bit-identical except the quadrature
    weights, which differ by 6.9e-18. The tolerance below is therefore about
    floating-point associativity, NOT about the geometry -- anything the
    pairing, the orientation or the localisation got wrong would show up far
    above it.
    """
    batched = disk.interface_traces()
    assert len(batched.patch_left) == disk.n_interface_faces
    for face in range(disk.n_interface_faces):
        one = disk.interface_trace(face)
        assert batched.patch_left[face] == one.patch_left
        assert batched.patch_right[face] == one.patch_right
        assert batched.cell_left[face] == one.cell_left
        assert batched.cell_right[face] == one.cell_right
        for stacked, single in (
            (batched.points, one.points),
            (batched.weights, one.weights),
            (batched.normals, one.normals),
            (batched.x_hat_left, one.x_hat_left),
            (batched.x_hat_right, one.x_hat_right),
        ):
            assert np.allclose(stacked[face], np.asarray(single), rtol=0, atol=1e-15)


@pytest.fixture(scope="module")
def refined_disk():
    """The same disk with its centre refined twice: every interface non-conforming."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=INNER, n=1, order=2)
    counts = [2 * N_CELLS] + [N_CELLS] * 4
    return BlockStructuredMesh(macro, counts, UnitSquareTensorized(dim=2, order=3))


def test_the_numpy_face_geometry_is_the_jax_one(disk):
    """``face_logical_points`` against ``_unit_hyperplane_to_face``, face by face.

    The NumPy twin exists because asking this arithmetic in JAX costs a
    compilation per mesh shape, which a multigrid hierarchy then pays once per
    level. It earns that only by being the SAME arithmetic, so this compares it
    at zero tolerance rather than approximately.
    """

    for mesh in disk.meshes:
        faces = np.arange(mesh.n_faces)
        batched = mesh.face_logical_points(faces)
        for k, face in enumerate(faces):
            _, face_type = mesh._face_fidx_to_face_midx_and_face_type(
                scimba.xp.array([face])
            )
            reference = scimba.xp.take(
                mesh.ref_quad.surfacic_points, 2 * face_type[0], axis=0
            )
            one = mesh._unit_hyperplane_to_face(int(face), reference)
            assert np.array_equal(batched[k], np.asarray(one))


def test_the_non_conforming_pairing_localises_where_find_cell_index_does(refined_disk):
    """Every coarse cell recorded by the pairing is the one JAX would have found.

    ``_non_conforming_rows`` spells out the localisation in NumPy -- the pullback
    asked once for the whole interface, then a ``floor`` -- instead of calling
    ``find_cell_index`` per face. This is the check that the shortcut is the same
    computation: the recorded coarse cell must be what ``find_cell_index``
    returns for EVERY quadrature point of the fine face, which is also the
    hypothesis the path rests on (a fine face lies inside one coarse cell).
    """

    rows = np.asarray(refined_disk.interface_pairs)
    non_conforming = rows[rows[:, 3] == -1]
    assert len(non_conforming) > 0, "this fixture is meant to have refined interfaces"

    for patch_fine, face_fine, patch_coarse, _, _, cell_coarse in non_conforming:
        mesh_fine = refined_disk.meshes[int(patch_fine)]
        mesh_coarse = refined_disk.meshes[int(patch_coarse)]
        _, points = mesh_fine._local_weights_points_interface(int(face_fine))
        _, found = mesh_coarse.find_cell_index(scimba.xp.asarray(points))
        assert np.all(np.asarray(found) == int(cell_coarse))


def test_the_quadrature_of_all_patches_integrates_the_disk():
    """``evaluate_mesh_weights_points`` on the block mesh (not a pytree): the
    patches' rules concatenated, their weights summing to the disk's area.
    Two macro-cells per block edge at degree 4: the boundary within 2.4e-6 of
    the circle (one at degree 2 dips by 1.1e-2 near the diagonals, the area
    1.2 % low)."""
    mesh = BlockStructuredMesh(
        macro_mesh_ogrid_disk(radius=1.0, inner=INNER, n=2, order=4),
        3,
        UnitSquareTensorized(dim=2, order=4),
    )
    w, x = mesh.evaluate_mesh_weights_points()
    n_cells = sum(int(np.prod(m.n_cells)) for m in mesh.meshes)
    assert w.shape[0] == x.shape[0] == n_cells and x.shape[-1] == 2
    assert abs(float(np.sum(np.asarray(w))) - np.pi) < 1e-5
    assert float(np.max(np.linalg.norm(np.asarray(x), axis=-1))) < 1.0


def test_locating_from_the_seeds_finds_what_the_full_location_finds():
    """Points moved a little from located seeds: ``locate_from`` (their seed's
    patch and logical point, a few Newton steps) gives the patches, cells,
    unit points and flags of the full ``locate``, the points that crossed
    into another patch included (re-located from scratch, in rounds). Five
    patches of 2 x 2 cells, points moved by 0.08."""
    block = BlockStructuredMesh(
        macro_mesh_ogrid_disk(radius=1.0, inner=0.3, n=1, order=2),
        2,
        UnitSquareTensorized(dim=2, order=2),
    )
    _, seeds = block.evaluate_mesh_weights_points()
    seeds = scimba.xp.reshape(seeds, (-1, 2))
    locator = block.locator()
    p0, c0, x0, _ = locator.locate(seeds)
    starts = locator.logical_points(p0, c0, x0)
    rng = np.random.default_rng(4)
    moved = seeds + scimba.xp.asarray(0.08 * rng.standard_normal(seeds.shape))
    moved = moved * scimba.xp.minimum(
        1.0, 0.999 / scimba.xp.linalg.norm(moved, axis=1, keepdims=True)
    )
    full = locator.locate(moved)
    crossed = np.asarray(full[0]) != np.asarray(p0)
    assert crossed.any()  # the fallback is exercised
    # the default sizes; one point a round (many rounds). (A second size and
    # all at once: the benchmark of the same name.)
    for spill in (None, 1):
        started = locator.locate_from(moved, p0, starts, spill=spill)
        for a, b in zip(started[:2] + started[3:], full[:2] + full[3:]):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_allclose(
            np.asarray(started[2]), np.asarray(full[2]), rtol=0, atol=1e-11
        )
