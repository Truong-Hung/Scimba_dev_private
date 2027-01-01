"""Fixed-shape level-set classification, traceable over a batch of geometries.

Answers with per-cell masks (``tags`` +1/0/-1, smooth ``weights`` in
``(0, 1)``) where ``LevelSetClassifier`` answers with index lists.
"""

from typing import Callable

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# ── Cell tags (shared with ``LevelSetClassifier``) ────────────────────────────
EXTERIOR = -1  # all vertices phi > 0
CUT = 0  # mixed sign vertices
INTERIOR = 1  # all vertices phi < 0

#: Reference corners of the unit cell, in the order the classifier uses.
_CORNERS_2D = scimba.xp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def cell_vertices(mesh: Mesh) -> NDARRAY_TYPE:
    """The physical corners of every cell, ``(n_cells, 2^dim, dim)``.

    Independent of the level set: computed once per mesh.

    Args:
        mesh: a Cartesian mesh.

    Returns:
        the corners.
    """

    def one(index):
        local = mesh._unit_hypercube_to_cell(index, _CORNERS_2D)
        return mesh.mapping.local_mapping(local)

    return scimba.vmap(one)(scimba.xp.arange(mesh.n_cells_total))


def cell_tags(phi: Callable, vertices: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Classify every cell: ``+1`` interior, ``0`` cut, ``-1`` exterior.

    Same convention and answer as ``LevelSetClassifier``, of fixed shape.

    Args:
        phi: the level set, ``phi < 0`` inside,
        vertices: what :func:`cell_vertices` returned.

    Returns:
        ``(n_cells,)`` of tags.
    """
    values = scimba.vmap(scimba.vmap(phi))(vertices)
    inside = scimba.xp.all(values < 0.0, axis=1)
    outside = scimba.xp.all(values > 0.0, axis=1)
    return scimba.xp.where(inside, INTERIOR, scimba.xp.where(outside, EXTERIOR, CUT))


def active_mask(tags: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """The cells phiFEM assembles on: interior and cut, as a 0/1 mask.

    Args:
        tags: what :func:`cell_tags` returned.

    Returns:
        ``(n_cells,)`` of 0.0 / 1.0.
    """
    return (tags >= CUT).astype(float)


def smooth_active_weight(
    phi: Callable, vertices: NDARRAY_TYPE, epsilon: float = 0.05
) -> NDARRAY_TYPE:
    """The active-cell selection, differentiable in the level set.

    ``sigmoid(-mean(phi) / epsilon)`` over the cell corners; ``epsilon`` is in
    the units of ``phi``.

    Args:
        phi: the level set,
        vertices: what :func:`cell_vertices` returned,
        epsilon: the width of the transition.

    Returns:
        ``(n_cells,)`` of weights in ``(0, 1)``.
    """
    mean_phi = scimba.vmap(scimba.vmap(phi))(vertices).mean(axis=1)
    return scimba.nn.sigmoid(-mean_phi / epsilon)


def face_tags_from_cells(mesh: Mesh, tags: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Classify faces from their neighbours' tags, of fixed shape.

    Read from the neighbouring cells, so it agrees with the cell tags.

    Args:
        mesh: the mesh,
        tags: what :func:`cell_tags` returned.

    Returns:
        ``(n_faces, 2)`` neighbour tags; a boundary face repeats its one side.
    """
    left, right = mesh._face_fidx_to_neighbors_fidx(scimba.xp.arange(mesh.n_faces))
    # A boundary face has neighbour -1: clamp to the valid side (fixed shape).
    left_ok, right_ok = left >= 0, right >= 0
    left_safe = scimba.xp.where(left_ok, left, scimba.xp.where(right_ok, right, 0))
    right_safe = scimba.xp.where(right_ok, right, left_safe)
    return scimba.xp.stack([tags[left_safe], tags[right_safe]], axis=-1)


def ghost_face_mask(neighbour_tags: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Faces carrying the ghost penalty: cut, or interior next to a cut cell.

    Args:
        neighbour_tags: what :func:`face_tags_from_cells` returned.

    Returns:
        ``(n_faces,)`` of 0.0 / 1.0.
    """
    left, right = neighbour_tags[:, 0], neighbour_tags[:, 1]
    touches_cut = (left == CUT) | (right == CUT)
    both_active = (left >= CUT) & (right >= CUT)
    return (touches_cut & both_active).astype(float)


def boundary_face_mask(neighbour_tags: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Faces between a cut cell and the outside, where the domain ends.

    Args:
        neighbour_tags: what :func:`face_tags_from_cells` returned.

    Returns:
        ``(n_faces,)`` of 0.0 / 1.0.
    """
    left, right = neighbour_tags[:, 0], neighbour_tags[:, 1]
    return (
        ((left == EXTERIOR) & (right == CUT)) | ((left == CUT) & (right == EXTERIOR))
    ).astype(float)


def active_dof_mask(
    connectivity: NDARRAY_TYPE, cells: NDARRAY_TYPE, n_nodes: int
) -> NDARRAY_TYPE:
    """The DOFs touched by the active cells, as a mask.

    One ``segment_max`` over the flat connectivity, fixed shape.

    Args:
        connectivity: ``(n_cells, n_local_dofs)``,
        cells: ``(n_cells,)`` weights or 0/1 mask,
        n_nodes: how many DOFs the space has.

    Returns:
        ``(n_nodes,)``, the largest cell weight touching each DOF.
    """
    n_local = connectivity.shape[1]
    flat_dofs = scimba.xp.asarray(connectivity).reshape(-1)
    flat_weights = scimba.xp.repeat(cells, n_local)
    return scimba.ops.segment_max(
        flat_weights, flat_dofs, num_segments=n_nodes, indices_are_sorted=False
    )


__all__ = [
    "cell_vertices",
    "cell_tags",
    "active_mask",
    "smooth_active_weight",
    "face_tags_from_cells",
    "ghost_face_mask",
    "boundary_face_mask",
    "active_dof_mask",
]
