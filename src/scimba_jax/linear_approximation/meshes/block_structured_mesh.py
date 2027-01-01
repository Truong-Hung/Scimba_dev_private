"""Block-structured meshes: one structured patch per macro-cell, glued at faces.

Each patch is a ``Mesh`` mapped by its macro-cell (no node coordinates
stored), in 2D (quadrilateral patches) or 3D (hexahedral patches).
:meth:`BlockStructuredMesh.interface_trace` pairs the faces of two patches
across an interface. The orientation of that pairing is read off the corner
nodes the two macro-cells share (:func:`side_orientation`).
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.mesh import (
    Mesh,
    StorageModes,
    normalise_storage,
    side_name,
    side_to_axis,
)
from scimba_jax.linear_approximation.quad.abstractquad import UnitSquareQuad
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import mapped_points
from scimba_jax.mapping.reparametrised import reparametrise
from scimba_jax.physical_models.weak_boundary_conditions import boundary_faces
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree, stack_pytrees

# Side of the unit square of each macro edge (corners (0,0), (1,0), (1,1), (0,1)).
EDGE_SIDE = {0: "south", 1: "east", 2: "north", 3: "west"}


def macro_face_side(dim: int, face: int) -> tuple[int, bool]:
    """``(axis, is_max)`` of a macro-cell's local face.

    Args:
        dim: Dimension of the macro-mesh.
        face: Local face index: an edge 0..3 counter-clockwise from the south
            in 2D (:data:`EDGE_SIDE`), ``2 axis + is_max`` in 3D.

    Returns:
        The side of the unit cube that face is.
    """
    if dim == 2:
        return side_to_axis(EDGE_SIDE[int(face)])
    return int(face) // 2, bool(int(face) % 2)


def macro_face_name(dim: int, face: int) -> str:
    """Side name (``"west"``, ..., ``"top"``) of a macro-cell's local face.

    Args:
        dim: Dimension of the macro-mesh.
        face: Local face index (see :func:`macro_face_side`).

    Returns:
        The name the patch ``Mesh`` gives that side.
    """
    return side_name(*macro_face_side(dim, face))


@functools.lru_cache(maxsize=None)
def orientations(dim: int) -> tuple:
    """Every ``(perm, flips)`` a face can be seen with from its neighbour.

    Code ``k`` is the ``k``-th entry: a permutation of the ``dim - 1``
    tangential axes, then a reversal of some of them (see :func:`align`).
    Code 0 is the identity, and in 2D code 1 is the reversal.

    Args:
        dim: Dimension of the mesh.

    Returns:
        A tuple of ``(perm, flips)`` pairs.
    """
    out = []
    for perm in itertools.permutations(range(dim - 1)):
        for flips in itertools.product((False, True), repeat=dim - 1):
            out.append((perm, tuple(reversed(flips))))
    return tuple(out)


def align(grid: np.ndarray, code: int, dim: int) -> np.ndarray:
    """Re-index a grid laid on the right side of a face in the left side's order.

    ``align(R, code)[t] = R[r]`` with ``r[perm[k]] = t[k]``, reversed along
    ``k`` where ``flips[k]``. The leading ``dim - 1`` axes are the tangential
    ones; trailing axes are carried along.

    Args:
        grid: An array whose leading axes follow the right side's tangential axes.
        code: Orientation code (see :func:`orientations`).
        dim: Dimension of the mesh.

    Returns:
        The same entries, indexed by the left side's tangential axes.
    """
    perm, flips = orientations(dim)[int(code)]
    n_tan = dim - 1
    out = np.transpose(grid, tuple(perm) + tuple(range(n_tan, np.ndim(grid))))
    for axis, flip in enumerate(flips):
        if flip:
            out = np.flip(out, axis=axis)
    return out


def side_corner_nodes(macro: MacroMesh, patch: int, face: int) -> np.ndarray:
    """The macro nodes at the corners of one side of a patch, as a grid.

    Args:
        macro: The macro-mesh (tensor-ordered cells of degree ``macro.order``).
        patch: Patch index.
        face: Local face index (see :func:`macro_face_side`).

    Returns:
        ``(2,) * (dim - 1)`` node indices, indexed by the side's tangential
        unit coordinates in increasing axis order.
    """
    dim, p = int(macro.dim), int(macro.order)
    axis, is_max = macro_face_side(dim, face)
    corners = np.array(list(itertools.product((0, 1), repeat=dim)))
    on_side = corners[corners[:, axis] == int(is_max)]
    strides = p * (p + 1) ** np.arange(dim - 1, -1, -1)
    return np.asarray(macro.cells)[patch][on_side @ strides].reshape((2,) * (dim - 1))


def side_orientation(
    macro: MacroMesh, patch_l: int, face_l: int, patch_r: int, face_r: int
) -> int:
    """The code under which the right side of an interface reads as the left.

    Matched on the shared corner nodes: the one orientation with
    ``align(corners_right) == corners_left``.

    Args:
        macro: The macro-mesh.
        patch_l: Left patch.
        face_l: Its local face.
        patch_r: Right patch.
        face_r: Its local face.

    Returns:
        The orientation code.

    Raises:
        ValueError: If the two sides do not share their corners.
    """
    dim = int(macro.dim)
    left = side_corner_nodes(macro, patch_l, face_l)
    right = side_corner_nodes(macro, patch_r, face_r)
    for code in range(len(orientations(dim))):
        if np.array_equal(align(right, code, dim), left):
            return code
    raise ValueError(
        f"patches {patch_l} (face {face_l}) and {patch_r} (face {face_r}) are "
        f"paired as neighbours but do not share their corners: {left.ravel()} "
        f"against {right.ravel()}."
    )


def _tangential_axes(dim: int, axis: int) -> list[int]:
    """The axes along a face normal to ``axis``, increasing."""
    return [a for a in range(dim) if a != axis]


def quadrature_permutation(
    ref_quad: UnitSquareQuad, dim: int, axis_l: int, axis_r: int, code: int
) -> np.ndarray:
    """Index of each left face quadrature point among the right face's points.

    The two faces' own reference points, matched under the orientation. The
    match is checked.

    Args:
        ref_quad: The patches' reference quadrature.
        dim: Dimension of the mesh.
        axis_l: Normal axis of the left face.
        axis_r: Normal axis of the right face.
        code: Orientation code.

    Returns:
        ``(n_surface_quad,)`` indices into the right face's points.

    Raises:
        ValueError: If a point has no counterpart.
    """
    surface = np.asarray(ref_quad.surfacic_points)
    left = surface[2 * axis_l][:, _tangential_axes(dim, axis_l)]
    right = surface[2 * axis_r][:, _tangential_axes(dim, axis_r)]
    perm, flips = orientations(dim)[int(code)]
    wanted = np.empty_like(left)
    for k in range(dim - 1):
        wanted[:, perm[k]] = 1.0 - left[:, k] if flips[k] else left[:, k]
    distance = np.abs(wanted[:, None, :] - right[None, :, :]).max(axis=-1)
    index = np.argmin(distance, axis=1)
    if distance[np.arange(len(index)), index].max() > 1e-10:
        raise ValueError(
            "the face quadrature is not symmetric under this face orientation; "
            "the right side's points cannot be read off its own rule."
        )
    return index


def _pick(stacked: Any, slot: int) -> Any:
    """The ``slot``-th member of a stacked pytree; ``slot`` may be traced."""
    return scimba.tree.map(lambda x: x[slot], stacked)


def _left_side_of_face(mesh: Mesh, face: int) -> tuple:
    """Geometry of one interface face, from the patch that owns its left side."""
    weights, points = mesh._local_weights_points_interface(face)
    normals = mesh._local_unit_normals_interface(face)
    # The mesh's face convention need not point out of the patch.
    normals = mesh.outward_sign_of_face(face) * normals
    x_hat = mesh.face_unit_cell_points(face, "interior")
    return weights, points, normals, x_hat, mesh.interior_cell_of_face(face)


def _right_side_of_face(mesh: Mesh, face: int, quad_perm: Any) -> tuple:
    """What the other patch calls the same points, on a conforming interface."""
    x_hat = mesh.face_unit_cell_points(face, "interior")
    return x_hat[quad_perm], mesh.interior_cell_of_face(face)


# The three kernels below are jitted: geometry computed once per block mesh.


def _interior_cells(mesh: Mesh, faces: np.ndarray) -> np.ndarray:
    """The cell behind each of a patch's boundary faces, ``(n_faces,)``, in numpy."""
    faces = np.asarray(faces, dtype=np.intp)
    stride = np.asarray(mesh.faces_stride)
    n_cells = np.asarray(mesh.n_cells, dtype=np.intp)
    dim = len(n_cells)
    cells = np.empty_like(faces)
    for i in range(dim):
        mask = (faces >= stride[i]) & (faces < stride[i + 1])
        if not mask.any():
            continue
        shape = n_cells + (np.arange(dim) == i)
        ahead = np.stack(np.unravel_index(faces[mask] - stride[i], shape), axis=-1)
        behind = ahead.copy()
        behind[:, i] -= 1
        chosen = np.where((behind[:, i] >= 0)[:, None], behind, ahead)
        cells[mask] = np.ravel_multi_index(tuple(chosen.T), tuple(n_cells))
    return cells


@scimba.jit
def _left_sides(
    stacked: Any, slots: scimba.xp.ndarray, faces: scimba.xp.ndarray
) -> tuple:
    """Left-hand geometry of a batch of interface faces, one compiled call."""
    return scimba.vmap(
        lambda slot, face: _left_side_of_face(_pick(stacked, slot), face)
    )(slots, faces)


@scimba.jit
def _right_sides(
    stacked: Any,
    slots: scimba.xp.ndarray,
    faces: scimba.xp.ndarray,
    quad_perms: scimba.xp.ndarray,
) -> tuple:
    """Right-hand unit-cell coordinates of a batch of conforming faces."""
    return scimba.vmap(
        lambda slot, face, perm: _right_side_of_face(_pick(stacked, slot), face, perm)
    )(slots, faces, quad_perms)


@scimba.jit
def _localised_sides(
    stacked: Any,
    slots: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    points: scimba.xp.ndarray,
) -> tuple:
    """Right-hand unit-cell coordinates of a batch of non-conforming faces."""
    return scimba.vmap(
        lambda slot, cell, point: BlockStructuredMesh._localise_unit_cell_points(
            _pick(stacked, slot), cell, point
        )
    )(slots, cells, points)


def _blank_expansion(x_hats: scimba.xp.ndarray) -> list[np.ndarray]:
    """Two zero arrays shaped like the expansion of ``x_hats``, to be filled."""
    shape = np.shape(x_hats)
    dim = shape[-1]
    return [np.zeros(shape), np.zeros((*shape, dim))]


@scimba.jit
def _expansions(
    stacked: Any,
    slots: scimba.xp.ndarray,
    cells: scimba.xp.ndarray,
    x_hats: scimba.xp.ndarray,
) -> tuple:
    """``(centre, jac)`` of ``F`` for a batch of (patch slot, cell, points)."""

    def one(slot, cell, x_hat):
        forward = _pick(stacked, slot)._cell_forward(cell)
        return scimba.vmap(forward)(x_hat), scimba.vmap(scimba.jacfwd(forward))(x_hat)

    return scimba.vmap(one)(slots, cells, x_hats)


def physical_boundary_sides(macro: MacroMesh, patch: int) -> list[str]:
    """Side names of the patch edges that lie on the domain boundary.

    Where a patch model puts its boundary conditions (interfaces excluded).

    Args:
        macro: The macro-mesh.
        patch: Patch index.

    Returns:
        The side names (``"west"``, ``"east"``, ``"south"``, ``"north"``, and
        ``"bottom"``/``"top"`` in 3D) of the faces with no neighbour (possibly
        empty), in local face order.

    Raises:
        NotImplementedError: If a side is partly on the boundary and partly an
            interface.
    """
    dim = int(macro.dim)
    if getattr(macro, "segments", None) is not None:
        pieces = macro.boundary_segments(patch)
        units = [len(b) - 1 for b in macro.macro_breaks[patch]]
        sides = []
        for side, (lo, hi) in pieces:
            from scimba_jax.mapping.macro_mesh import EDGE_TANGENT_AXIS

            if (lo, hi) != (0, units[EDGE_TANGENT_AXIS[side]]):
                raise NotImplementedError(
                    f"side {side} of patch {patch} is partly on the boundary and "
                    "partly an interface: a boundary condition per side name "
                    "cannot hold it. Read `MacroMesh.boundary_segments` (macro "
                    "units) or `BlockStructuredMesh.boundary_face_ranges`."
                )
            sides.append(macro_face_name(dim, side))
        return sides
    neighbours = np.asarray(macro.neighbor_patch)[patch]
    return [
        macro_face_name(dim, face) for face in range(2 * dim) if neighbours[face] < 0
    ]


class InterfaceTrace(ScimbaPytree):
    """One interface face, seen from both patches.

    Geometry is ``scimba.xp`` (``children``); patch and cell indices are Python lists
    (``aux_data``). Both sides describe the same physical points.

    Args:
        patch_left: Index of the patch owning the left side.
        patch_right: Index of the other patch.
        cell_left: Cell of ``patch_left`` touching the face.
        cell_right: Cell of ``patch_right`` touching it.
        points: Physical quadrature points, ``(n_quad, dim)``.
        weights: Quadrature weights, ``(n_quad,)``.
        normals: Unit normals pointing out of the left patch, ``(n_quad, dim)``.
        x_hat_left: Unit-cell coordinates of ``points`` in ``cell_left``.
        x_hat_right: The same points in ``cell_right``.
        geom_left: ``(centre, jac)`` of the expansion at ``points`` in
            ``cell_left``, or None (the flux recomputes it).
        geom_right: The same on the right.
    """

    def __init__(
        self,
        patch_left: int | list[int],
        patch_right: int | list[int],
        cell_left: int | list[int],
        cell_right: int | list[int],
        points: scimba.xp.ndarray,
        weights: scimba.xp.ndarray,
        normals: scimba.xp.ndarray,
        x_hat_left: scimba.xp.ndarray,
        x_hat_right: scimba.xp.ndarray,
        geom_left: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
        geom_right: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ):
        self.patch_left = patch_left
        self.patch_right = patch_right
        self.cell_left = cell_left
        self.cell_right = cell_right
        self.points = points
        self.weights = weights
        self.normals = normals
        self.x_hat_left = x_hat_left
        self.x_hat_right = x_hat_right
        # `(centre, jac)` per side; `None` makes the flux recompute it.
        self.geom_left = geom_left
        self.geom_right = geom_right


def _macro_index(macro: MacroMesh, breaks: Any, patch: int, axis: int) -> np.ndarray:
    """Index of each macro break of a patch axis among the patch's breaks."""
    macro_b = macro.macro_breaks[patch][axis]
    fine = breaks[patch][axis]
    index = np.searchsorted(fine, macro_b)
    index = np.clip(index, 0, len(fine) - 1)
    near = np.minimum(index, len(fine) - 1)
    lower = np.clip(index - 1, 0, len(fine) - 1)
    pick = np.where(
        np.abs(fine[lower] - macro_b) < np.abs(fine[near] - macro_b), lower, near
    )
    if np.abs(fine[pick] - macro_b).max() > 1e-12:
        raise ValueError(
            f"patch {patch}, axis {axis}: the breaks do not contain the macro "
            f"breaks {macro_b} (where segments end)."
        )
    return pick


def _nested(coarse: np.ndarray, fine: np.ndarray, tol: float = 1e-10) -> Any:
    """Index in ``fine`` of each break of ``coarse`` (both on ``[0, 1]``), or None."""
    at = np.searchsorted(fine, coarse - tol)
    at = np.clip(at, 0, len(fine) - 1)
    return at if np.abs(fine[at] - coarse).max() <= tol else None


def _shared_breaks(breaks, pa, ax_a, ca0, ca1, pb, ax_b, cb0, cb1, rev) -> list:
    """``(ka, kb, equal)``: the interior breaks a segment's two sides share."""
    if ca1 - ca0 == cb1 - cb0:
        return [
            ((ca0 + k), (cb1 - k) if rev else (cb0 + k), True)
            for k in range(1, ca1 - ca0)
        ]
    ua = breaks[pa][ax_a][ca0 : ca1 + 1]
    ub = breaks[pb][ax_b][cb0 : cb1 + 1]
    sa_ = (ua - ua[0]) / (ua[-1] - ua[0])
    sb_ = (ub - ub[0]) / (ub[-1] - ub[0])
    if rev:
        sb_ = 1.0 - sb_[::-1]
    if ca1 - ca0 < cb1 - cb0:
        at = _nested(sa_, sb_)
        pairs = [(k, int(at[k])) for k in range(1, ca1 - ca0)]
    else:
        at = _nested(sb_, sa_)
        pairs = [(int(at[k]), k) for k in range(1, cb1 - cb0)]
    # j indexes the (possibly reversed) breaks of side b
    return [(ca0 + i, (cb1 - j) if rev else (cb0 + j), False) for i, j in pairs]


def _segment_faces_and_caps(macro: MacroMesh, breaks: list) -> tuple:
    """Per segment its cells on both sides, and the C^0 caps the segments need.

    The two sides of a segment carry the same breaks, or nested ones (the
    breaks of one side, under the affine change of parameter, among the
    other's): their cell lists then differ in length.
    """
    from scimba_jax.mapping.macro_mesh import EDGE_TANGENT_AXIS
    from scimba_jax.mapping.reparametrised import NO_CAP

    n_patches = macro.n_cells
    capped = [
        [np.zeros(len(b) - 2, dtype=bool) for b in breaks[p]] for p in range(n_patches)
    ]
    faces, spans = [], []
    for row in macro.segments:
        pa, sa, a0, a1, pb, sb, b0, b1, rev = (int(v) for v in row)
        ax_a, ax_b = EDGE_TANGENT_AXIS[sa], EDGE_TANGENT_AXIS[sb]
        ia = _macro_index(macro, breaks, pa, ax_a)
        ib = _macro_index(macro, breaks, pb, ax_b)
        ca0, ca1, cb0, cb1 = ia[a0], ia[a1], ib[b0], ib[b1]
        ua = breaks[pa][ax_a][ca0 : ca1 + 1]
        ub = breaks[pb][ax_b][cb0 : cb1 + 1]
        sa_ = (ua - ua[0]) / (ua[-1] - ua[0])
        sb_ = (ub - ub[0]) / (ub[-1] - ub[0])
        if rev:
            sb_ = 1.0 - sb_[::-1]
        if ca1 - ca0 != cb1 - cb0:
            # nested: the coarse side's breaks among the fine side's
            a_coarse = ca1 - ca0 < cb1 - cb0
            coarse, fine = (sa_, sb_) if a_coarse else (sb_, sa_)
            if _nested(coarse, fine) is None:
                raise ValueError(
                    f"segment between patch {pa} (side {sa}) and patch {pb} (side "
                    f"{sb}): {ca1 - ca0} cells on one side and {cb1 - cb0} on the "
                    "other, and the breaks of the coarse side are not among those "
                    "of the fine side: nested breaks are required."
                )
        elif np.abs(sa_ - sb_).max() > 1e-10:
            raise ValueError(
                f"segment between patch {pa} (side {sa}) and patch {pb} (side "
                f"{sb}): the breaks do not match under the affine change of "
                f"parameter (gap {np.abs(sa_ - sb_).max():.3g}); matching knots "
                "are required (plan D5)."
            )
        cells_a = np.arange(ca0, ca1)
        cells_b = np.arange(cb0, cb1)
        if rev:
            cells_b = cells_b[::-1]
        faces.append((cells_a, cells_b))
        spans.append((pa, ax_a, ca0, ca1, pb, ax_b, cb0, cb1, rev))
        for p, ax, lo, hi in ((pa, ax_a, ca0, ca1), (pb, ax_b, cb0, cb1)):
            n = len(breaks[p][ax]) - 1
            for k in (lo, hi):
                if 0 < k < n:
                    capped[p][ax][k - 1] = True
    changed = True
    while changed:
        changed = False
        for pa, ax_a, ca0, ca1, pb, ax_b, cb0, cb1, rev in spans:
            shared = _shared_breaks(breaks, pa, ax_a, ca0, ca1, pb, ax_b, cb0, cb1, rev)
            for ka, kb, both in shared:
                a, b = capped[pa][ax_a][ka - 1], capped[pb][ax_b][kb - 1]
                # equal sides: one pattern; nested: a coarse cap is a fine one
                # (the fine trace must contain the coarse one), not conversely
                if a != b and (both or (a if ca1 - ca0 < cb1 - cb0 else b)):
                    capped[pa][ax_a][ka - 1] = capped[pb][ax_b][kb - 1] = True
                    changed = True
    caps = [
        tuple(np.where(c, 0, NO_CAP).astype(np.int64) if c.any() else None for c in per)
        for per in capped
    ]
    if all(c is None for per in caps for c in per):
        caps = None
    return faces, caps


class BlockStructuredMesh(KeyEquality, StorageModes):
    """A structured mesh per macro-cell, plus the face pairing between them.

    Args:
        macro: The macro-mesh: patch mappings and their adjacency (a
            ``MacroMesh`` in 2D, a ``HexMacroMesh`` in 3D).
        n_cells: Cells per direction inside every patch, or one entry per patch
            when the patches are refined differently.
        ref_quad: Reference quadrature, shared by all patches.
        storage: Pre-compute each patch's face quadrature (forwarded to every
            ``Mesh``). Defaults to True.
        inverse_expansion_order: Set on every patch mesh
            (``Mesh.inverse_expansion_order``): 2 for a form reading second
            derivatives (a biharmonic), whose Hessians on the patches' unit-cell
            points need the map's curvature term.
        breaks: ``None`` (uniform cells), or per patch one increasing break
            vector per axis, from 0 to 1 (spline knots): each patch map is
            composed with the piecewise-affine ``phi`` of its breaks
            (``mapping/reparametrised.py``) and ``n_cells`` is read off the
            breaks. On a segment macro-mesh (``MacroMesh.from_segments``) the
            breaks must contain the macro breaks, the two sides of a segment
            must carry the same breaks (up to the affine change of parameter),
            and the end of a segment inside a side becomes a C^0 line of the
            patch (a continuity cap, carried across interfaces).

    Attributes:
        macro: The macro-mesh.
        storage: Whether the patches pre-compute their face geometry.
        meshes: One ``Mesh`` per patch.
        interface_pairs: ``(n_faces, 6)`` rows ``[patch_left, face_left,
            patch_right, face_right, orientation, cell_right]``. Conforming:
            ``cell_right = -1`` and ``orientation`` the code of
            :func:`orientations` (in 2D, 1 when the two sides run in opposite
            directions). Non-conforming: the left side is the finer patch,
            ``face_right = -1``, ``orientation = 0``, ``cell_right`` the
            coarse cell.
        breaks: Per patch, per axis, the breaks (``None`` if uniform).
        caps: Per patch, per axis, the continuity caps of the interior breaks
            (``None`` if none).
        segment_faces: On a segment macro-mesh, per segment
            ``(faces_a, faces_b)``: the cells along each side, paired in order.

    Raises:
        ValueError: If the macro-mesh is not a :class:`MacroMesh`.
    """

    def __init__(
        self,
        macro: MacroMesh,
        n_cells: int | Sequence[int] | None,
        ref_quad: UnitSquareQuad,
        storage: bool | str | None = None,
        inverse_expansion_order: int = 1,
        breaks: Any = None,
    ):
        self.macro = macro
        self.storage = normalise_storage(storage)
        self.inverse_expansion_order = int(inverse_expansion_order)
        dim = int(macro.dim)
        if breaks is not None:
            breaks = [tuple(np.asarray(b, dtype=float) for b in per) for per in breaks]
            if len(breaks) != macro.n_cells:
                raise ValueError(
                    f"breaks has {len(breaks)} entries for {macro.n_cells} patches."
                )
            n_cells = [tuple(len(b) - 1 for b in per) for per in breaks]
        counts = self._per_patch_counts(n_cells, macro.n_cells, dim)
        if breaks is None and getattr(macro, "segments", None) is not None:
            breaks = [tuple(np.linspace(0.0, 1.0, n + 1) for n in c) for c in counts]
        self.breaks = breaks
        self.caps = None
        self.segment_faces = None
        if getattr(macro, "segments", None) is not None:
            self.segment_faces, self.caps = _segment_faces_and_caps(macro, breaks)
        mappings = [
            macro.cell_mapping(patch).as_mapping()
            if breaks is None
            else reparametrise(
                macro.cell_mapping(patch).as_mapping(),
                breaks[patch],
                None if self.caps is None else self.caps[patch],
            )
            for patch in range(macro.n_cells)
        ]
        self.meshes = [
            Mesh(
                dim=dim,
                n_cells=counts[patch],
                ref_quad=ref_quad,
                mapping=mappings[patch],
                # The container has no faces of its own.
                storage=self.storage,
                # Must be declared: the Cartesian fast path drops |J| and normals.
                is_identity_mapping=False,
            )
            for patch in range(macro.n_cells)
        ]
        for mesh in self.meshes:
            # Interface and boundary faces lie on the reference boundary: use
            # unit-cell points.
            mesh.wants_unit_cell_points = True
            mesh.inverse_expansion_order = self.inverse_expansion_order
            # After the flag: the face expansion is filled for the logical path.
            mesh.fill_face_expansion()
        self.interface_pairs = self._build_interface_pairs()

    def _eq_key(self):
        """Value key: what determines the traced graph of this container."""
        key = getattr(self, "_identity_key", None)
        if key is None or key[-1] != self.storage:
            key = (
                self.macro,
                tuple(tuple(int(x) for x in m.n_cells) for m in self.meshes),
                self.meshes[0].ref_quad,
                self.inverse_expansion_order,
                None
                if self.breaks is None
                else tuple(b.tobytes() for per in self.breaks for b in per),
                None
                if self.caps is None
                else tuple(
                    None if c is None else c.tobytes() for per in self.caps for c in per
                ),
                # A moved container (`moved_mesh`): its patches' geometry.
                getattr(self, "_geometry_key", None),
                self.storage,
            )
            self._identity_key = key
        return key

    def cell_measures(self) -> scimba.xp.ndarray:
        """Physical volume of every cell, patch after patch.

        Returns:
            Array of shape ``(total number of cells,)``.
        """
        return scimba.xp.concatenate([mesh.cell_measures() for mesh in self.meshes])

    def _refill_storage(self) -> None:
        """The container has no faces of its own: it forwards to its patches."""
        for mesh in self.meshes:
            mesh.storage = self.storage
            mesh._refill_storage()

    @staticmethod
    def _per_patch_counts(
        n_cells: int | Sequence[int], n_patches: int, dim: int = 2
    ) -> list[tuple[int, ...]]:
        """``n_cells`` as one ``(n_0, ..., n_{dim-1})`` per patch."""
        if isinstance(n_cells, int):
            return [(n_cells,) * dim] * n_patches
        entries = list(n_cells)
        if len(entries) == dim and all(isinstance(e, int) for e in entries):
            return [tuple(entries)] * n_patches
        if len(entries) != n_patches:
            raise ValueError(
                f"n_cells has {len(entries)} entries for {n_patches} patches: "
                f"pass one int, one tuple of {dim}, or one per patch."
            )
        return [tuple(e) if not isinstance(e, int) else (e,) * dim for e in entries]

    def evaluate_mesh_weights_points(self) -> tuple:
        """All quadrature weights and physical points, patch after patch.

        The block mesh is not a pytree: the mixin's compiled path does not
        apply, each patch's ``Mesh`` answers and the cells are concatenated
        in patch order.

        Returns:
            ``(w_all, x_all)``, shapes ``(n_cells, n_gauss)`` and
            ``(n_cells, n_gauss, d)``, ``n_cells`` summed over the patches.
        """
        parts = [mesh.evaluate_mesh_weights_points() for mesh in self.meshes]
        return (
            scimba.xp.concatenate([w for w, _ in parts]),
            scimba.xp.concatenate([x for _, x in parts]),
        )

    def locate(self, points: scimba.xp.ndarray, **kwargs) -> tuple:
        """Which patch and which cell hold each point, and where in it.

        Patches are ranked by their straight-sided approximation; the cell
        within a patch is index arithmetic behind its inverse map.

        Args:
            points: Physical points, ``(dim,)`` or ``(n, dim)``.
            **kwargs: Passed to the locator (``tol``).

        Returns:
            ``(patches, cells, x_hat, ok)``.
        """
        return self.locator(**kwargs).locate(points)

    def locator(self, **kwargs: Any) -> Any:
        """The point locator of this mesh, built once (on concrete values) and cached.

        Args:
            **kwargs: Passed to the locator on its first build (``tol``).

        Returns:
            The ``BlockCellLocator``.
        """
        from scimba_jax.linear_approximation.meshes.point_location import (
            BlockCellLocator,
        )

        locator = getattr(self, "_locator", None)
        if locator is None:
            # on concrete values even when first asked inside a trace (a
            # traced evaluation), so it is not built for every level up front
            locator = scimba.run_outside_traces(
                lambda: BlockCellLocator(self, **kwargs)
            )
            self._locator = locator
        return locator

    def patch_edge_faces(self, patch: int, edge: int) -> np.ndarray:
        """Faces of one patch lying on one of its macro sides, in coordinate order.

        Row-major over the side's tangential axes (increasing axis order),
        which is the order :func:`align` reads.

        Args:
            patch: Patch index.
            edge: Local macro face (an edge 0..3 in 2D, ``2 axis + is_max`` in 3D).

        Returns:
            Face indices into that patch's ``Mesh``, sorted.
        """
        name = macro_face_name(int(self.macro.dim), edge)
        return np.sort(np.asarray(boundary_faces(self.meshes[patch], name)))

    def _side_grid(self, patch: int, face: int) -> np.ndarray:
        """A patch's faces on one macro side, shaped by its tangential cell counts."""
        dim = int(self.macro.dim)
        axis, _ = macro_face_side(dim, face)
        n_cells = np.asarray(self.meshes[patch].n_cells)
        shape = tuple(int(n_cells[a]) for a in _tangential_axes(dim, axis))
        return self.patch_edge_faces(patch, face).reshape(shape)

    def _build_interface_pairs(self) -> np.ndarray:
        if self.segment_faces is not None:
            return self._segment_interface_pairs()
        rows = []
        dim = int(self.macro.dim)
        for patch_l, edge_l, patch_r, edge_r in np.asarray(self.macro.interface_faces):
            patch_l, edge_l = int(patch_l), int(edge_l)
            patch_r, edge_r = int(patch_r), int(edge_r)
            grid_l = self._side_grid(patch_l, edge_l)
            grid_r = self._side_grid(patch_r, edge_r)
            code = side_orientation(self.macro, patch_l, edge_l, patch_r, edge_r)
            aligned = align(grid_r, code, dim)
            if aligned.shape == grid_l.shape:
                n = grid_l.size
                block = np.empty((n, 6), dtype=int)
                block[:, 0], block[:, 1] = patch_l, grid_l.reshape(-1)
                block[:, 2], block[:, 3] = patch_r, aligned.reshape(-1)
                block[:, 4], block[:, 5] = code, -1
                rows.append(block)
            else:
                rows.append(
                    np.asarray(
                        self._non_conforming_rows(
                            patch_l,
                            grid_l.reshape(-1),
                            patch_r,
                            grid_r.reshape(-1),
                        ),
                        dtype=int,
                    ).reshape(-1, 6)
                )
        if not rows:
            return np.zeros((0, 6), dtype=int)
        return np.concatenate(rows, axis=0)

    def _segment_interface_pairs(self) -> np.ndarray:
        """Face pairs of a segment mesh: face ``i0 + k`` with ``j0 + k`` or reversed."""
        rows = []
        for row, (faces_a, faces_b) in zip(self.macro.segments, self.segment_faces):
            pa, sa, pb, sb, rev = (int(row[i]) for i in (0, 1, 4, 5, 8))
            edge_a = self.patch_edge_faces(pa, sa)[faces_a]
            edge_b = self.patch_edge_faces(pb, sb)[faces_b]
            if len(edge_a) != len(edge_b):
                # nested breaks: each fine face against the coarse cell holding it
                rows.append(
                    np.asarray(
                        self._non_conforming_rows(pa, edge_a, pb, edge_b), dtype=int
                    ).reshape(-1, 6)
                )
                continue
            block = np.empty((len(edge_a), 6), dtype=int)
            block[:, 0], block[:, 1] = pa, edge_a
            block[:, 2], block[:, 3] = pb, edge_b
            block[:, 4], block[:, 5] = rev, -1
            rows.append(block)
        if not rows:
            return np.zeros((0, 6), dtype=int)
        return np.concatenate(rows, axis=0)

    def boundary_face_ranges(self, patch: int) -> list[tuple[int, tuple[int, int]]]:
        """The cells of a patch's sides on the physical boundary.

        Args:
            patch: Patch index.

        Returns:
            ``(side, (c0, c1))`` per boundary piece: cells ``c0 .. c1 - 1`` along
            the side's tangential axis.

        Raises:
            ValueError: If the macro-mesh has no segment table.
        """
        if self.segment_faces is None:
            raise ValueError("boundary_face_ranges reads a segment macro-mesh.")
        from scimba_jax.mapping.macro_mesh import EDGE_TANGENT_AXIS

        out = []
        for side, (lo, hi) in self.macro.boundary_segments(patch):
            axis = EDGE_TANGENT_AXIS[side]
            index = _macro_index(self.macro, self.breaks, patch, axis)
            out.append((side, (int(index[lo]), int(index[hi]))))
        return out

    def quadrature_permutations(self) -> np.ndarray:
        """Per interface face, the right side's index of each left quadrature point.

        Identity on a non-conforming row (its right side is localised).

        Returns:
            ``(n_faces, n_surface_quad)`` integers.
        """
        dim = int(self.macro.dim)
        pairs = self.interface_pairs
        ref_quad = self.meshes[0].ref_quad
        n_quad = int(np.shape(ref_quad.surfacic_points)[1])
        out = np.tile(np.arange(n_quad), (pairs.shape[0], 1))
        conforming = pairs[:, 5] < 0
        if not conforming.any():
            return out
        axes_l = self._face_axes(pairs[:, 0], pairs[:, 1])
        axes_r = self._face_axes(pairs[:, 2], pairs[:, 3])
        keys = np.stack([axes_l, axes_r, pairs[:, 4]], axis=1)
        # One match per (left axis, right axis, orientation): a handful in all.
        for key in np.unique(keys[conforming], axis=0):
            rows = conforming & np.all(keys == key, axis=1)
            out[rows] = quadrature_permutation(ref_quad, dim, *(int(k) for k in key))
        return out

    def _face_axes(self, patches: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """The normal axis of each (patch, face), from the patch's face strides."""
        axes = np.zeros(len(faces), dtype=int)
        for patch in np.unique(patches):
            rows = patches == patch
            stride = np.asarray(self.meshes[int(patch)].faces_stride)
            axes[rows] = np.searchsorted(stride, faces[rows], side="right") - 1
        return axes

    def _non_conforming_rows(
        self,
        patch_l: int,
        faces_l: np.ndarray,
        patch_r: int,
        faces_r: np.ndarray,
    ) -> list[list[int]]:
        """Rows for an interface whose two sides are refined differently."""
        if len(faces_l) < len(faces_r):
            patch_l, faces_l, patch_r, faces_r = patch_r, faces_r, patch_l, faces_l
        mesh_l, mesh_r = self.meshes[patch_l], self.meshes[patch_r]

        # NumPy except the two mapping calls, each made once for all points.
        # The pairing is frozen at the mappings' current value (topology).
        logical_l = mesh_l.face_logical_points(faces_l)
        n_fine, n_quad, dim = logical_l.shape
        physical = np.asarray(
            mapped_points(mesh_l.mapping, scimba.xp.asarray(logical_l.reshape(-1, dim)))
        )
        logical_r = np.asarray(
            mapped_points(mesh_r.mapping, scimba.xp.asarray(physical), inverse=True)
        )
        n_cells_r = np.asarray(mesh_r.n_cells)
        cells_r = np.clip(np.floor(logical_r * n_cells_r).astype(int), 0, n_cells_r - 1)
        # Row-major flat index, the order `Mesh` numbers its cells in.
        cells_per_face = np.ravel_multi_index(
            tuple(cells_r.T), tuple(int(n) for n in n_cells_r)
        ).reshape(n_fine, n_quad)

        straddling = np.any(cells_per_face != cells_per_face[:, :1], axis=1)
        if straddling.any():
            distinct = np.unique(cells_per_face[np.argmax(straddling)])
            raise ValueError(
                f"patches {patch_l} and {patch_r} meet with {len(faces_l)} "
                f"and {len(faces_r)} faces, and one fine face spans coarse "
                f"cells {distinct.tolist()}. This path needs the fine side to "
                "be a refinement of the coarse one (its face count a "
                "multiple); otherwise the two sides need a common "
                "refinement, which is a mortar and not written here."
            )
        rows = np.zeros((n_fine, 6), dtype=int)
        rows[:, 0], rows[:, 1] = patch_l, np.asarray(faces_l)
        rows[:, 2], rows[:, 3] = patch_r, -1
        rows[:, 5] = cells_per_face[:, 0]
        return rows.tolist()

    @staticmethod
    def _localise_unit_cell_points(
        mesh: Mesh, cell: int, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Unit-cell coordinates in ``cell`` of points known to lie in it."""

        def one(x):
            logical = mesh.mapping.local_inverse_mapping(x[scimba.xp.newaxis, :])[0]
            seed = scimba.lax.stop_gradient(mesh._cell_to_unit_hypercube(cell, logical))
            return mesh.local_inverse_expansion(cell, seed, x)

        return scimba.vmap(one)(scimba.xp.asarray(points))

    @property
    def n_interface_faces(self) -> int:
        """How many face pairs the interfaces carry in total."""
        return int(self.interface_pairs.shape[0])

    def interface_trace(self, pair_index: int) -> InterfaceTrace:
        """Both sides of one interface face. See :class:`InterfaceTrace`.

        The points come from the left patch; the right patch gives its own
        unit-cell coordinates of them.

        Args:
            pair_index: Row of :attr:`interface_pairs`.

        Returns:
            The trace of that face.
        """
        patch_l, face_l, patch_r, face_r, _, cell_r = (
            int(v) for v in self.interface_pairs[pair_index]
        )
        mesh_l, mesh_r = self.meshes[patch_l], self.meshes[patch_r]

        # The same kernels as :meth:`interface_traces`.
        weights, points, normals, x_hat_left, cell_left = _left_side_of_face(
            mesh_l, face_l
        )
        if cell_r < 0:
            quad_perm = self.quadrature_permutations()[pair_index]
            x_hat_right, cell_right = _right_side_of_face(mesh_r, face_r, quad_perm)
        else:
            cell_right = cell_r
            x_hat_right = self._localise_unit_cell_points(mesh_r, cell_right, points)

        return InterfaceTrace(
            patch_left=patch_l,
            patch_right=patch_r,
            cell_left=int(cell_left),
            cell_right=int(cell_right),
            points=points,
            weights=weights,
            normals=normals,
            x_hat_left=x_hat_left,
            x_hat_right=x_hat_right,
        )

    def mesh_groups(self):
        """Patches bucketed by mesh ``treedef``, each bucket stacked into one.

        Same key as the assembly uses on schemes, on the meshes alone, so a
        face's patch is an index into a stacked mesh.

        Returns:
            ``(groups, group_of_patch)`` where each group is
            ``(members, stacked_mesh)``.
        """
        buckets: dict = {}
        for patch, mesh in enumerate(self.meshes):
            leaves, treedef = scimba.tree_util.tree_flatten(mesh)
            key = (treedef, tuple(scimba.xp.shape(leaf) for leaf in leaves))
            buckets.setdefault(key, []).append(patch)

        groups, group_of_patch = [], [0] * len(self.meshes)
        for members in buckets.values():
            for patch in members:
                group_of_patch[patch] = len(groups)
            # One jit per group and level (see `stack_pytrees`).
            groups.append((members, stack_pytrees(*[self.meshes[p] for p in members])))
        return groups, group_of_patch

    def interface_topology(self) -> tuple[list[int], list[int], list[int], list[int]]:
        """Which patch and which cell on each side of every interface face.

        The integer half of :meth:`interface_traces`, with no geometry.

        Returns:
            ``(patch_left, patch_right, cell_left, cell_right)``, lists of
            length ``n_faces``.
        """
        pairs = self.interface_pairs
        patch_l = [int(v) for v in pairs[:, 0]]
        patch_r = [int(v) for v in pairs[:, 2]]
        n_faces = len(patch_l)
        cell_left = np.zeros(n_faces, dtype=int)
        cell_right = np.zeros(n_faces, dtype=int)
        for patch, mesh in enumerate(self.meshes):
            rows = [k for k in range(n_faces) if patch_l[k] == patch]
            if rows:
                faces = np.asarray([int(pairs[k, 1]) for k in rows])
                cell_left[rows] = _interior_cells(mesh, faces)
            rows = [
                k
                for k in range(n_faces)
                if patch_r[k] == patch and int(pairs[k, 5]) < 0
            ]
            if rows:
                faces = np.asarray([int(pairs[k, 3]) for k in rows])
                cell_right[rows] = _interior_cells(mesh, faces)
        localised = [k for k in range(n_faces) if int(pairs[k, 5]) >= 0]
        cell_right[localised] = [int(pairs[k, 5]) for k in localised]
        return (
            patch_l,
            patch_r,
            [int(c) for c in cell_left],
            [int(c) for c in cell_right],
        )

    def interface_traces(self, geometry: bool = True) -> InterfaceTrace:
        """Every interface face at once, as stacked arrays.

        Leading face axis on the array fields, lists on the patch/cell ones.
        At most three traced calls per mesh group.

        Args:
            geometry: With ``False``, topology only and empty geometry arrays
                (for a projected coarse level, which assembles no face).

        Returns:
            One :class:`InterfaceTrace` whose ``points``, ``weights``,
            ``normals`` and ``x_hat_*`` carry a leading ``(n_faces, ...)`` axis,
            and whose patch and cell fields are lists of length ``n_faces``.
        """
        pairs = self.interface_pairs
        n_faces = self.n_interface_faces
        if not geometry and n_faces > 0:
            patch_l, patch_r, cell_left, cell_right = self.interface_topology()
            empty = scimba.xp.zeros((0,))
            return InterfaceTrace(
                patch_left=patch_l,
                patch_right=patch_r,
                cell_left=cell_left,
                cell_right=cell_right,
                points=empty,
                weights=empty,
                normals=empty,
                x_hat_left=empty,
                x_hat_right=empty,
            )
        if n_faces == 0:
            empty = scimba.xp.zeros((0,))
            return InterfaceTrace(
                patch_left=[],
                patch_right=[],
                cell_left=[],
                cell_right=[],
                points=empty,
                weights=empty,
                normals=empty,
                x_hat_left=empty,
                x_hat_right=empty,
            )
        groups, _ = self.mesh_groups()

        patch_l = [int(v) for v in pairs[:, 0]]
        patch_r = [int(v) for v in pairs[:, 2]]
        fields = {}
        cell_left = np.zeros(n_faces, dtype=int)
        cell_right = np.zeros(n_faces, dtype=int)

        for members, stacked in groups:
            rows = [k for k in range(n_faces) if patch_l[k] in members]
            if not rows:
                continue
            slots = scimba.xp.asarray([members.index(patch_l[k]) for k in rows])
            faces = scimba.xp.asarray([int(pairs[k, 1]) for k in rows])
            weights, points, normals, x_hat, cells = _left_sides(stacked, slots, faces)
            for name, value in (
                ("weights", weights),
                ("points", points),
                ("normals", normals),
                ("x_hat_left", x_hat),
            ):
                array = fields.setdefault(
                    name, np.zeros((n_faces, *np.shape(value)[1:]))
                )
                array[rows] = np.asarray(value)
            cell_left[rows] = np.asarray(cells)

        x_hat_right = np.zeros_like(fields["x_hat_left"])
        quad_perms = self.quadrature_permutations()
        for members, stacked in groups:
            conforming = [
                k
                for k in range(n_faces)
                if patch_r[k] in members and int(pairs[k, 5]) < 0
            ]
            if conforming:
                slots = scimba.xp.asarray(
                    [members.index(patch_r[k]) for k in conforming]
                )
                faces = scimba.xp.asarray([int(pairs[k, 3]) for k in conforming])
                perms = scimba.xp.asarray(quad_perms[conforming])
                x_hat, cells = _right_sides(stacked, slots, faces, perms)
                x_hat_right[conforming] = np.asarray(x_hat)
                cell_right[conforming] = np.asarray(cells)

            localised = [
                k
                for k in range(n_faces)
                if patch_r[k] in members and int(pairs[k, 5]) >= 0
            ]
            if localised:
                slots = scimba.xp.asarray(
                    [members.index(patch_r[k]) for k in localised]
                )
                cells = scimba.xp.asarray([int(pairs[k, 5]) for k in localised])
                x_hat = _localised_sides(
                    stacked,
                    slots,
                    cells,
                    scimba.xp.asarray(fields["points"][localised]),
                )
                x_hat_right[localised] = np.asarray(x_hat)
                cell_right[localised] = np.asarray(cells)

        # One pass per group for the expansions, conforming or localised.
        geom_left = _blank_expansion(fields["x_hat_left"])
        geom_right = _blank_expansion(fields["x_hat_left"])
        for members, stacked in groups:
            for which, patches, cells, hats, out in (
                ("left", patch_l, cell_left, fields["x_hat_left"], geom_left),
                ("right", patch_r, cell_right, x_hat_right, geom_right),
            ):
                rows = [k for k in range(n_faces) if patches[k] in members]
                if not rows:
                    continue
                slots = scimba.xp.asarray([members.index(patches[k]) for k in rows])
                centres, jacs = _expansions(
                    stacked,
                    slots,
                    scimba.xp.asarray([int(cells[k]) for k in rows]),
                    scimba.xp.asarray(hats[rows]),
                )
                out[0][rows] = np.asarray(centres)
                out[1][rows] = np.asarray(jacs)

        # `scimba.xp` at the exit puts the geometry in `children`.
        return InterfaceTrace(
            patch_left=patch_l,
            patch_right=patch_r,
            cell_left=[int(c) for c in cell_left],
            cell_right=[int(c) for c in cell_right],
            points=scimba.xp.asarray(fields["points"]),
            weights=scimba.xp.asarray(fields["weights"]),
            normals=scimba.xp.asarray(fields["normals"]),
            x_hat_left=scimba.xp.asarray(fields["x_hat_left"]),
            x_hat_right=scimba.xp.asarray(x_hat_right),
            geom_left=tuple(scimba.xp.asarray(a) for a in geom_left),
            geom_right=tuple(scimba.xp.asarray(a) for a in geom_right),
        )
