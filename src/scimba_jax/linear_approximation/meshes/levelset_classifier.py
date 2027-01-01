"""Level-set based cell and face classification for a Cartesian mesh."""

import warnings
from typing import Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.levelset_masks import (
    CUT,
    EXTERIOR,
    INTERIOR,
    cell_tags,
    cell_vertices,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.mapping.mapping import mapped_points

# ── Face tags ─────────────────────────────────────────────────────────────────
F_INTERIOR_ADJ_CUT = 1  # interior face adjacent to at least one cut cell
F_EXTERIOR_ADJ_CUT = 2  # exterior face adjacent to at least one cut cell
F_INTERIOR = 3  # interior face (both neighbours interior, or boundary of exterior cell)
F_EXTERIOR = 4  # exterior face (both neighbours exterior, or boundary of interior cell)
F_CUT = 5  # face crossed by the level-set


class LevelSetClassifier:
    """Classify the cells and faces of a 2D Cartesian mesh against a level set.

    ``phi < 0`` inside. Cells: -1 exterior, 0 cut, 1 interior. Faces: 1/2
    interior/exterior next to a cut cell, 3 interior, 4 exterior, 5 cut.

    Args:
        mesh: A Cartesian Mesh.
        phi: Level-set function ``R^d -> R`` on a single point ``(d,)``.
    """

    EXTERIOR = EXTERIOR
    CUT = CUT
    INTERIOR = INTERIOR

    F_INTERIOR_ADJ_CUT = F_INTERIOR_ADJ_CUT
    F_EXTERIOR_ADJ_CUT = F_EXTERIOR_ADJ_CUT
    F_INTERIOR = F_INTERIOR
    F_EXTERIOR = F_EXTERIOR
    F_CUT = F_CUT

    def __init__(self, mesh: Mesh, phi: Callable):
        assert mesh.dim == 2, "LevelSetClassifier only supports 2-D meshes for now."
        self.mesh = mesh
        self.phi = phi

        self.cell_tags = self._classify_cells()
        assert (
            len(self.interior_cells) + len(self.cut_cells) + len(self.exterior_cells)
            == self.mesh.n_cells_total
        ), "Cell classification error: counts do not sum to total number of cells."

        self.face_tags = self._classify_faces()
        assert (
            len(self.interior_adj_cut_faces)
            + len(self.exterior_adj_cut_faces)
            + len(self.interior_faces)
            + len(self.exterior_faces)
            + len(self.cut_faces)
            == self.mesh.n_faces
        ), "Face classification error: counts do not sum to total number of faces."

    # Cell classification

    def _classify_cells(self) -> scimba.xp.ndarray:
        tags = cell_tags(self.phi, cell_vertices(self.mesh))
        return scimba.xp.asarray(tags, dtype=scimba.xp.int32)

    # Face classification

    def _phi_at_face_vertices(self, face_indices: np.ndarray) -> np.ndarray:
        """Evaluate phi at both endpoints of each face."""
        ends = self._face_endpoints(np.asarray(face_indices))
        values = scimba.vmap(self.phi)(
            scimba.xp.asarray(ends.reshape(-1, self.mesh.dim))
        )
        return np.asarray(values).reshape(len(face_indices), 2)

    def _tag_from_phi(self, phi_vals: np.ndarray, is_adj_cut: bool) -> np.ndarray:
        """Map phi values at face vertices to face tags."""
        interior_tag = F_INTERIOR_ADJ_CUT if is_adj_cut else F_INTERIOR
        exterior_tag = F_EXTERIOR_ADJ_CUT if is_adj_cut else F_EXTERIOR

        tags = np.full(len(phi_vals), F_CUT, dtype=np.int32)
        tags[np.all(phi_vals < 0, axis=1)] = interior_tag
        tags[np.all(phi_vals > 0, axis=1)] = exterior_tag
        return tags

    def _classify_internal_faces(
        self, face_indices: np.ndarray, c1: np.ndarray, c2: np.ndarray
    ) -> np.ndarray:
        # numpy tables (the cell tags come as scimba arrays)
        face_indices, c1, c2 = np.asarray(face_indices), np.asarray(c1), np.asarray(c2)
        tags = np.full(len(face_indices), F_CUT, dtype=np.int32)

        tags[(c1 == INTERIOR) & (c2 == INTERIOR)] = F_INTERIOR
        tags[(c1 == EXTERIOR) & (c2 == EXTERIOR)] = F_EXTERIOR
        tags[((c1 == INTERIOR) & (c2 == CUT)) | ((c1 == CUT) & (c2 == INTERIOR))] = (
            F_INTERIOR_ADJ_CUT
        )
        tags[((c1 == EXTERIOR) & (c2 == CUT)) | ((c1 == CUT) & (c2 == EXTERIOR))] = (
            F_EXTERIOR_ADJ_CUT
        )

        # (0, 0): evaluate phi at face vertices
        double_cut = (c1 == CUT) & (c2 == CUT)
        if np.any(double_cut):
            phi_vals = self._phi_at_face_vertices(face_indices[double_cut])
            tags[double_cut] = self._tag_from_phi(phi_vals, is_adj_cut=True)

        bad = ((c1 == INTERIOR) & (c2 == EXTERIOR)) | (
            (c1 == EXTERIOR) & (c2 == INTERIOR)
        )
        if np.any(bad):
            warnings.warn(
                f"{bad.sum()} internal face(s) have interior-exterior neighbour pair "
                "(level-set may skip a full cell width). Tagging as F_CUT.",
                stacklevel=3,
            )
            tags[bad] = F_CUT

        return tags

    def _classify_boundary_faces(
        self, face_indices: np.ndarray, c: np.ndarray
    ) -> np.ndarray:
        face_indices, c = np.asarray(face_indices), np.asarray(c)
        tags = np.full(len(face_indices), F_CUT, dtype=np.int32)

        tags[c == INTERIOR] = F_EXTERIOR  # mesh boundary adjacent to interior cell
        tags[c == EXTERIOR] = F_INTERIOR  # mesh boundary adjacent to exterior cell

        # cut boundary cell: determine type from phi at face vertices
        cut_mask = c == CUT
        if np.any(cut_mask):
            phi_vals = self._phi_at_face_vertices(face_indices[cut_mask])
            tags[cut_mask] = self._tag_from_phi(phi_vals, is_adj_cut=False)

        return tags

    def _classify_faces(self) -> np.ndarray:
        face_tags = np.full(self.mesh.n_faces, 0, dtype=np.int32)

        # Internal faces
        int_faces = np.array(self.mesh.internal_faces_idx)
        if len(int_faces) > 0:
            left, right = self.mesh.face_neighbors_numpy(int_faces)
            c1 = self.cell_tags[left]
            c2 = self.cell_tags[right]
            face_tags[int_faces] = self._classify_internal_faces(int_faces, c1, c2)

        # Boundary faces
        ext_faces = np.array(self.mesh.external_faces_idx)
        if len(ext_faces) > 0:
            left, right = self.mesh.face_neighbors_numpy(ext_faces)
            valid_cell = np.where(left >= 0, left, right)
            c = self.cell_tags[valid_cell]
            face_tags[ext_faces] = self._classify_boundary_faces(ext_faces, c)

        return face_tags

    # Geometry helper (for plotting / integration)

    def face_endpoints(self, face_indices: np.ndarray | None = None) -> np.ndarray:
        """Physical coordinates of both endpoints for a set of faces.

        Args:
            face_indices: indices to query (default: all faces)

        Returns:
            shape (n_faces, 2, dim)
        """
        if face_indices is None:
            face_indices = np.arange(self.mesh.n_faces)
        return self._face_endpoints(np.asarray(face_indices))

    def _face_endpoints(self, face_indices: np.ndarray) -> np.ndarray:
        nx = int(self.mesh.n_cells[0])
        ny = int(self.mesh.n_cells[1])
        stride = int(self.mesh.faces_stride[1])

        is_type1 = face_indices >= stride
        local_f = np.where(is_type1, face_indices - stride, face_indices)
        rows = np.where(is_type1, local_f // (ny + 1), local_f // ny)
        cols = np.where(is_type1, local_f % (ny + 1), local_f % ny)

        v0 = np.stack([rows / nx, cols / ny], axis=-1)
        v1x = np.where(is_type1, (rows + 1) / nx, rows / nx)
        v1y = np.where(is_type1, cols / ny, (cols + 1) / ny)
        v1 = np.stack([v1x, v1y], axis=-1)

        vertices = np.stack([v0, v1], axis=1)  # (n, 2, dim)
        flat = scimba.xp.array(vertices.reshape(-1, self.mesh.dim))
        flat_phys = np.array(mapped_points(self.mesh.mapping, flat))
        return flat_phys.reshape(len(face_indices), 2, self.mesh.dim)

    # Convenience accessors

    @property
    def interior_cells(self) -> np.ndarray:
        """Indices of the fully interior cells."""
        return np.where(self.cell_tags == INTERIOR)[0]

    @property
    def exterior_cells(self) -> np.ndarray:
        """Indices of the fully exterior cells."""
        return np.where(self.cell_tags == EXTERIOR)[0]

    @property
    def cut_cells(self) -> np.ndarray:
        """Indices of the cells cut by the level set."""
        return np.where(self.cell_tags == CUT)[0]

    @property
    def interior_adj_cut_faces(self) -> np.ndarray:
        """Indices of the interior faces adjacent to a cut cell."""
        return np.where(self.face_tags == F_INTERIOR_ADJ_CUT)[0]

    @property
    def exterior_adj_cut_faces(self) -> np.ndarray:
        """Indices of the exterior faces adjacent to a cut cell."""
        return np.where(self.face_tags == F_EXTERIOR_ADJ_CUT)[0]

    @property
    def interior_faces(self) -> np.ndarray:
        """Indices of the fully interior faces."""
        return np.where(self.face_tags == F_INTERIOR)[0]

    @property
    def exterior_faces(self) -> np.ndarray:
        """Indices of the fully exterior faces."""
        return np.where(self.face_tags == F_EXTERIOR)[0]

    @property
    def cut_faces(self) -> np.ndarray:
        """Indices of the faces cut by the level set."""
        return np.where(self.face_tags == F_CUT)[0]
