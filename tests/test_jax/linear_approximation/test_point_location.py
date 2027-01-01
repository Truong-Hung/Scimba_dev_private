"""Point location: the right cell, or an admission that it is not.

⚠ The ground truth here is EXACT, not a second opinion. Points are made by
pushing reference points of KNOWN cells through those cells' own maps, so the
answer exists before the search runs. Comparing against brute force would only
say the two agree -- and they can agree while both being wrong about a curved
cell.

What has to hold, and each test says which:

* the cell is right;
* the preimage comes back with it, exactly, because the caller needs it next
  and a second Newton would give back what the search saved;
* ``vmap`` changes nothing -- and that is not free: the search is a
  ``while_loop``, so a batch runs every point for the WORST one's number of
  iterations, and the masking has to be right for the answers to match;
* a point the search cannot place is REPORTED, never returned as some cell.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized

try:
    gmsh = pytest.importorskip("gmsh", reason="the O-grid disk is generated with gmsh")
except OSError:
    pytest.skip("gmsh not available", allow_module_level=True)

from scimba_jax.mapping.macro_mesh import (  # noqa: E402
    MacroMesh,
    macro_mesh_ogrid_disk,
)
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping  # noqa: E402

QUAD_ORDER = 4


def _disk(cells=2, order=2):
    return UnstructuredMesh.from_macro_mesh(
        macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=cells, order=order),
        UnitSquareTensorized(dim=2, order=QUAD_ORDER),
    )


def _points_with_known_cells(mesh, per_cell=3, seed=0):
    """Points whose cell is known by construction -- see the module docstring."""
    generator = np.random.default_rng(seed)
    reference = generator.uniform(
        0.1, 0.9, size=(mesh.n_cells_total, per_cell, mesh.dim)
    )
    points = scimba.vmap(mesh._unit_hypercube_to_cell)(
        scimba.xp.arange(mesh.n_cells_total), scimba.xp.asarray(reference)
    ).reshape(-1, mesh.dim)
    cells = np.repeat(np.arange(mesh.n_cells_total), per_cell)
    return points, cells, reference.reshape(-1, mesh.dim)


@pytest.mark.parametrize("strategy", ["greedy", "rings"])
def test_every_point_lands_in_the_cell_it_came_from(strategy):
    """Both strategies, on a curved graded mesh, with nothing approximate."""
    mesh = _disk()
    points, truth, reference = _points_with_known_cells(mesh)
    cells, preimages, ok = mesh.locate(points, strategy=strategy)

    assert np.array_equal(np.asarray(cells), truth)
    assert bool(scimba.xp.all(ok))
    assert (
        float(scimba.xp.max(scimba.xp.abs(preimages - scimba.xp.asarray(reference))))
        < 1e-10
    )


def test_the_preimage_comes_back_with_the_cell():
    """The reason ``locate`` returns three things and not one.

    A caller that has located a point evaluates a basis there next, which needs
    exactly this ``x_hat``. Recomputing it would run the Newton a second time --
    the whole cost the search exists to avoid.
    """
    mesh = _disk()
    points, truth, _ = _points_with_known_cells(mesh, per_cell=2)
    cells, preimages, _ = mesh.locate(points)

    rebuilt = scimba.vmap(mesh._unit_hypercube_to_cell)(cells, preimages[:, None, :])[
        :, 0
    ]
    assert float(scimba.xp.max(scimba.xp.abs(rebuilt - points))) < 1e-10


def test_a_point_outside_the_mesh_is_reported_not_invented():
    """The property that makes the fast search usable at all.

    The search ranks cells by their straight-sided approximation, which can be
    wrong; the exact inverse map is what decides, so a point it rejects comes
    back with ``ok=False``. Never a cell that merely looked plausible.
    """
    mesh = _disk(cells=2)
    outside = scimba.xp.array([[5.0, 5.0], [0.0, -3.0]])
    _, _, ok = mesh.locate(outside)

    assert not bool(scimba.xp.any(ok))


def test_a_container_places_the_patch_and_the_cell():
    """The multi-patch answer is two indices, and both have to be right.

    ⚠ A container had no point location at all before this: its solution lives
    in the patches, so anyone evaluating it had to find the patch by hand.
    """
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=2, tol=-1.0)
    block = BlockStructuredMesh(macro, 3, UnitSquareTensorized(dim=2, order=QUAD_ORDER))

    generator = np.random.default_rng(0)
    points, want_patch, want_cell = [], [], []
    for patch, mesh in enumerate(block.meshes):
        reference = generator.uniform(0.15, 0.85, size=(mesh.n_cells_total, 2))
        logical = scimba.vmap(mesh._unit_hypercube_to_cell)(
            scimba.xp.arange(mesh.n_cells_total),
            scimba.xp.asarray(reference)[:, None, :],
        )[:, 0]
        points.append(np.asarray(mesh.mapping.local_mapping(logical)))
        want_patch.append(np.full(mesh.n_cells_total, patch))
        want_cell.append(np.arange(mesh.n_cells_total))

    patches, cells, _, ok = block.locate(scimba.xp.asarray(np.concatenate(points)))

    assert bool(scimba.xp.all(ok))
    assert np.array_equal(np.asarray(patches), np.concatenate(want_patch))
    assert np.array_equal(np.asarray(cells), np.concatenate(want_cell))


def test_it_agrees_with_the_brute_force_it_replaces():
    """The old answer and the new one, on the same points.

    Kept because the two are independent: brute force inverts every cell and
    keeps whichever preimage lands inside, this one ranks and confirms. They
    share no code path beyond the cell map itself.
    """
    mesh = _disk(cells=3)
    points, _, _ = _points_with_known_cells(mesh, per_cell=2)

    def inside(cell, point):
        x_ref = mesh._cell_to_unit_hypercube(cell, point[None, :])[0]
        return scimba.xp.all((x_ref >= -1e-9) & (x_ref <= 1.0 + 1e-9))

    cells = scimba.xp.arange(mesh.n_cells_total)
    flags = scimba.vmap(lambda p: scimba.vmap(lambda c: inside(c, p))(cells))(points)
    brute = scimba.xp.argmax(flags, axis=1)
    # find_cell_index is the locator on a mesh with faces
    assert np.array_equal(
        np.asarray(mesh.find_cell_index(points)[1]), np.asarray(brute)
    )
    assert np.array_equal(np.asarray(mesh.locate(points)[0]), np.asarray(brute))


def _swirl(p, q):
    """A sector whose radial sides are spirals: ``theta`` shifted by ``sin(pi r)``."""
    r = q[0] + (q[1] - q[0]) * p[0]
    t = q[2] + (q[3] - q[2]) * p[1] + q[4] * scimba.xp.sin(np.pi * p[0])
    return scimba.xp.stack([r * scimba.xp.cos(t), r * scimba.xp.sin(t)])


def _swirl_ring(n=4, shift=0.5, r_in=0.3, r_out=2.0):
    """A ring of ``n`` banana-shaped patches (neighbours share the spiral sides).

    The corners are those of plain sectors; the sides bulge by up to ``shift``
    radians, so a patch's corner polytope covers the next patch's points.
    """
    a = np.linspace(0.0, 2.0 * np.pi, n + 1)
    cut = a[:-1]
    nodes = np.concatenate(
        [
            np.stack([r_in * np.cos(cut), r_in * np.sin(cut)], 1),
            np.stack([r_out * np.cos(cut), r_out * np.sin(cut)], 1),
        ]
    )
    cells = np.array([[k, (k + 1) % n, n + k, n + (k + 1) % n] for k in range(n)])
    maps = [
        FunctionQuadMapping(_swirl, np.array([r_in, r_out, a[k], a[k + 1], shift]))
        for k in range(n)
    ]
    return MacroMesh(nodes, cells, 1, maps, ["swirl"] * n)


def _swirl_block_and_points(n=4, shift=0.5, per_patch=60):
    block = BlockStructuredMesh(
        _swirl_ring(n, shift), 2, UnitSquareTensorized(dim=2, order=3)
    )
    generator = np.random.default_rng(0)
    points, patch = [], []
    for k, mesh in enumerate(block.meshes):
        reference = generator.uniform(0.02, 0.98, size=(per_patch, 2))
        points.append(
            np.asarray(mesh.mapping.local_mapping(scimba.xp.asarray(reference)))
        )
        patch += [k] * per_patch
    return block, np.concatenate(points), np.array(patch)


def test_a_hint_is_tried_first_and_a_wrong_one_costs_nothing_but_time():
    block, points, want = _swirl_block_and_points(per_patch=20)
    locator = block.locator()

    right = locator.locate(scimba.xp.asarray(points), hint=scimba.xp.asarray(want))
    wrong = locator.locate(
        scimba.xp.asarray(points), hint=scimba.xp.asarray((want + 1) % len(want))
    )

    for out in (right, wrong):
        assert bool(scimba.xp.all(out[3]))
        assert np.array_equal(np.asarray(out[0]), want)


def test_points_outside_the_container_are_flagged_not_invented():
    """The hole of the ring and the far field are outside: ``ok`` is False."""
    block, points, _ = _swirl_block_and_points(per_patch=10)
    angle = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
    outside = np.concatenate(
        [
            0.1 * np.stack([np.cos(angle), np.sin(angle)], 1),
            5.0 * np.stack([np.cos(angle), np.sin(angle)], 1),
        ]
    )
    mixed = np.concatenate([outside, points])

    _, _, _, ok = block.locate(scimba.xp.asarray(mixed))

    assert not bool(np.asarray(ok)[: len(outside)].any())
    assert bool(np.asarray(ok)[len(outside) :].all())
