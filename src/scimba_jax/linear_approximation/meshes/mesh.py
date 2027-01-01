"""Cartesian mesh of a d-dimensional hypercube, with face/geometry storage."""

import functools
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.cell_family import lattice_jets
from scimba_jax.linear_approximation.quad.abstractquad import UnitSquareQuad
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.utils.padded_batch import concrete_jit, is_concrete
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

SIDE_NAMES = [
    ("west", "east"),
    ("south", "north"),
    ("bottom", "top"),
]


def side_name(axis: int, is_max: bool) -> str:
    """Name of one side of a Cartesian domain.

    Args:
        axis: The axis the side is normal to.
        is_max: Whether it is the upper side along that axis.

    Returns:
        ``"west"``/``"east"`` on axis 0, ``"south"``/``"north"`` on axis 1,
        ``"bottom"``/``"top"`` on axis 2, ``"axis{i}-"``/``"axis{i}+"`` beyond.
    """
    if axis < len(SIDE_NAMES):
        return SIDE_NAMES[axis][int(is_max)]
    return f"axis{axis}{'+' if is_max else '-'}"


def side_to_axis(name: str) -> tuple[int, bool]:
    """Inverse of :func:`side_name`.

    Args:
        name: A side name, with the PINN spelling ``"boundary west"`` accepted.

    Returns:
        ``(axis, is_max)`` for that side.

    Raises:
        KeyError: If the name is not a side name.
    """
    side = name.removeprefix("boundary ").strip()
    for axis, pair in enumerate(SIDE_NAMES):
        if side in pair:
            return axis, side == pair[1]
    if side.startswith("axis") and side[-1] in "+-":
        return int(side[4:-1]), side[-1] == "+"
    raise KeyError(f"{name!r} is not a side name")


def _mesh_index_arrays(dim: int, n_cells_t: tuple[int, ...]):
    """Face/cell index arrays for a Cartesian mesh (pure numpy, no tracer)."""
    n_cells = np.array(n_cells_t)
    n_cells_total = int(np.prod(n_cells))
    cells_idx = np.arange(n_cells_total, dtype=np.intp)

    n_i_faces = np.array(
        [int(np.prod(n_cells + (np.arange(dim) == i))) for i in range(dim)],
        dtype=np.intp,
    )
    n_faces = int(np.sum(n_i_faces))
    faces_stride = np.array(np.concatenate([[0], np.cumsum(n_i_faces)]), dtype=np.intp)

    internal_indices = []
    external_indices = []
    boundary_groups: dict[str, np.ndarray] = {}
    for i in range(dim):
        # natural_shape: shape (n_cells[0], ..., n_cells[i]+1, ..., n_cells[d-1])
        # must match unravel_shape used in _face_fidx_to_face_midx_and_face_type
        natural_shape = [int(n_cells[j]) + (1 if j == i else 0) for j in range(dim)]
        local_idx = np.arange(int(n_i_faces[i])).reshape(natural_shape)

        # Slice along axis i: first and last are boundary faces
        ext_0 = np.take(local_idx, 0, axis=i)
        ext_n = np.take(local_idx, natural_shape[i] - 1, axis=i)

        if n_cells[i] > 1:
            inner_slice = tuple(
                slice(1, -1) if j == i else slice(None) for j in range(dim)
            )
            internal_indices.append(
                local_idx[inner_slice].ravel() + int(faces_stride[i])
            )

        low = ext_0.ravel() + int(faces_stride[i])
        high = ext_n.ravel() + int(faces_stride[i])
        external_indices.append(low)
        external_indices.append(high)

        boundary_groups[side_name(i, False)] = low.astype(np.intp)
        boundary_groups[side_name(i, True)] = high.astype(np.intp)

    if len(internal_indices) > 0:
        internal_faces_idx = np.sort(np.concatenate(internal_indices)).astype(np.intp)
    else:
        internal_faces_idx = np.array([], dtype=np.intp)
    external_faces_idx = np.sort(np.concatenate(external_indices)).astype(np.intp)

    return (
        cells_idx,
        n_i_faces,
        n_faces,
        faces_stride,
        internal_faces_idx,
        external_faces_idx,
        boundary_groups,
    )


#: Storage modes: ``"faces"``, ``"volumes"``, ``"all"`` (``True``); ``False`` none.
STORAGE_MODES = ("faces", "volumes", "all")


def normalise_storage(value: bool | str) -> bool | str:
    """Turn a user's ``storage`` argument into one of the canonical modes.

    Test the result with :attr:`StorageModes.stores_faces` /
    :attr:`StorageModes.stores_volumes`, never by truthiness.

    Args:
        value: ``True``/``False`` or one of :data:`STORAGE_MODES`.

    Returns:
        ``False``, ``"faces"``, ``"volumes"`` or ``"all"``.

    Raises:
        ValueError: On any other value, naming what is accepted.
    """
    if value is True:
        return "all"
    if value is None:
        # Not set: schemes may request storage (an explicit False refuses).
        return None
    if value is False:
        return False
    if value in STORAGE_MODES:
        return value
    raise ValueError(
        f"storage must be a bool or one of {STORAGE_MODES}, got {value!r}."
    )


def _mapping_is_trainable(mapping: Any) -> bool:
    """Whether the mapping declares a leaf an optimiser may move."""
    if mapping is None:
        return False
    # Imported here to avoid a circular import.
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        _leaf_status,
    )

    return any(active for _, active in _leaf_status(mapping))


def _mapping_fingerprint(mapping: Any) -> list | None:
    """A concrete copy of a mapping's leaves, or ``None`` if it has traced ones."""
    leaves = scimba.tree_util.tree_leaves(mapping)
    if any(scimba.is_tracing(leaf) for leaf in leaves):
        return None
    return [np.asarray(leaf) for leaf in leaves]


def _fingerprints_differ(old: list | None, new: list | None) -> bool:
    """Whether two fingerprints describe different geometry."""
    if old is None or new is None or len(old) != len(new):
        return True
    return any(not np.array_equal(a, b) for a, b in zip(old, new))


@scimba.jit
def _volume_geometry_batched(mesh: "Mesh", cells: scimba.xp.ndarray):
    """First-order model of ``F`` at every volume quadrature point of every cell."""
    x_hat_quad = scimba.xp.asarray(mesh.ref_quad.volumic_points)

    def one_cell(cell_idx):
        forward = mesh._cell_forward(cell_idx)
        centres = scimba.vmap(forward)(x_hat_quad)
        jacobians = scimba.vmap(scimba.jacfwd(forward))(x_hat_quad)
        return centres, jacobians

    return scimba.vmap(one_cell)(cells)


@scimba.jit
def _stored_volume_weights_and_centroids(
    mesh: Any, jacobians: scimba.xp.ndarray, cells: scimba.xp.ndarray
):
    """Physical volume weights from stored Jacobians, and every cell centroid."""
    weights = scimba.xp.abs(scimba.xp.linalg.det(jacobians)) * scimba.xp.asarray(
        mesh.ref_quad.volumic_weights
    )
    return weights, scimba.vmap(mesh.cell_centroid)(cells)


def _host_volume_geometry(mesh: "Mesh") -> tuple | None:
    """The stored volume geometry through the patch map's own ``jets`` (host)."""
    from scimba_jax.utils.padded_batch import is_concrete

    maps = getattr(mesh.mapping, "mappings", None)
    if maps is None or len(maps) != 1 or not callable(getattr(maps[0], "jets", None)):
        return None
    if not is_concrete(maps[0]) or not is_concrete(mesh.ref_quad.volumic_points):
        return None
    y = np.asarray(mesh.ref_quad.volumic_points, dtype=float)
    weights = np.asarray(mesh.ref_quad.volumic_weights, dtype=float)
    centres, jac, x_centre = lattice_jets(maps[0], mesh.n_cells_static, y, centres=True)
    if centres.shape[-1] != jac.shape[-1]:  # a surface: the weights need det J
        return None
    # the same (x, J) as the cell family's geometry at these points
    # (meshes/cell_family.py:cell_points): kept for it, not evaluated twice
    coefficients = getattr(maps[0], "coefficients", None)
    mesh.__dict__["_scimba_cell_points"] = (maps[0], coefficients, y, centres, jac)
    xp = scimba.xp
    return (
        xp.asarray(centres),
        xp.asarray(jac),
        xp.asarray(np.abs(np.linalg.det(jac)) * weights),
        xp.asarray(x_centre),
    )


@functools.partial(scimba.jit, static_argnums=2)
def _face_expansion_batched(mesh: "Mesh", faces: scimba.xp.ndarray, n_interior: int):
    """First-order model of ``F`` at the face quadrature points, on both sides."""
    left, right = mesh._face_fidx_to_neighbors_fidx(faces)
    # The interior cell of a boundary face, as both of its sides.
    inside = scimba.xp.where(left < 0, right, left)
    is_boundary = scimba.xp.arange(faces.shape[0]) >= n_interior
    left = scimba.xp.where(is_boundary, inside, left)
    right = scimba.xp.where(is_boundary, inside, right)

    def one_side(face_idx, cell_idx, side):
        x_hat = mesh.face_unit_cell_points(face_idx, side)
        forward = mesh._cell_forward(cell_idx)
        return scimba.vmap(forward)(x_hat), scimba.vmap(scimba.jacfwd(forward))(x_hat)

    # "interior" is "left" on an internal face and the existing side on a
    # boundary one (a structured west/south face has no left cell).
    cl, jl = scimba.vmap(lambda f, c: one_side(f, c, "interior"))(faces, left)
    cr, jr = scimba.vmap(lambda f, c: one_side(f, c, "right"))(faces, right)
    centres = scimba.xp.stack([cl, cr], axis=1)
    jacobians = scimba.xp.stack([jl, jr], axis=1)
    return (
        centres[:n_interior],
        jacobians[:n_interior],
        cl[n_interior:],
        jl[n_interior:],
    )


def solve_small(matrix: scimba.xp.ndarray, rhs: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``matrix^-1 @ rhs`` for one small square system, in closed form.

    Cramer's rule for ``dim`` 2 and 3, ``scimba.xp.linalg.solve`` otherwise.

    Args:
        matrix: ``(dim, dim)``.
        rhs: ``(dim,)``.

    Returns:
        ``(dim,)``, ``matrix^-1 @ rhs``.
    """
    dim = matrix.shape[-1]
    if dim == 2:
        a, b = matrix[0, 0], matrix[0, 1]
        c, d = matrix[1, 0], matrix[1, 1]
        det = a * d - b * c
        return (
            scimba.xp.stack([d * rhs[0] - b * rhs[1], -c * rhs[0] + a * rhs[1]]) / det
        )
    if dim == 3:
        # Cofactor rows: matrix^-1 @ rhs = cofactors.T @ rhs / det.
        cofactors = scimba.xp.stack(
            [
                scimba.xp.cross(matrix[1], matrix[2]),
                scimba.xp.cross(matrix[2], matrix[0]),
                scimba.xp.cross(matrix[0], matrix[1]),
            ]
        )
        det = scimba.xp.dot(matrix[0], cofactors[0])
        return cofactors.T @ rhs / det
    return scimba.xp.linalg.solve(matrix, rhs)


def taylor_inverse(
    mesh: Any,
    cell_idx: Any,
    x_hat: scimba.xp.ndarray,
    points: scimba.xp.ndarray,
    geom: tuple | None = None,
    second_order: bool = False,
) -> scimba.xp.ndarray:
    """``F^-1`` of a cell near a known preimage ``x_hat``, as its truncated series.

    ``x_hat + J^+ d`` with ``d = y - F(x_hat)`` (``J^+ = J^-1`` by
    :func:`solve_small` when square, ``(J^T J)^-1 J^T`` on a manifold); with
    ``second_order``, minus ``J^+ D^2 F[step, step] / 2``. ``geom = (F(x_hat),
    J)`` read from the storage; the cell map is built only when needed.
    """
    forward = None
    if geom is not None:
        origin, jac = geom
    else:
        forward = mesh._cell_forward(cell_idx)
        origin, jac = forward(x_hat), scimba.jacfwd(forward)(x_hat)
    if jac.shape[0] == jac.shape[1]:

        def solve(r):
            return solve_small(jac, r)

    else:  # a manifold: the tangent projection
        gram = jac.T @ jac

        def solve(r):
            return scimba.xp.linalg.solve(gram, jac.T @ r)

    if second_order:
        forward = forward or mesh._cell_forward(cell_idx)
        hess = scimba.jacfwd(scimba.jacfwd(forward))(x_hat)

    def one(target):
        step = solve(target - origin)
        if not second_order:
            return x_hat + step
        curvature = scimba.xp.einsum("cab,a,b->c", hess, step, step)
        return x_hat + step - 0.5 * solve(curvature)

    return one(points) if points.ndim == 1 else scimba.vmap(one)(points)


class StorageModes:
    """The two questions every mesh answers about its ``storage`` mode.

    A mixin shared by ``Mesh``, ``UnstructuredMesh`` and
    ``BlockStructuredMesh``.
    """

    def request_storage(self, mode: bool | str) -> bool:
        """Ask this mesh to pre-compute what a scheme reads.

        Monotone: takes the union with what is stored, never removes. A mesh
        set to ``False`` or with a trainable mapping refuses.

        Args:
            mode: ``False``, ``"faces"``, ``"volumes"`` or ``"all"``.

        Returns:
            Whether anything was added.
        """
        if self.storage is False:
            return False  # cut explicitly: do not re-light it
        # A learned mapping: stored tables would freeze the initial geometry.
        if _mapping_is_trainable(getattr(self, "mapping", None)):
            return False
        wanted = normalise_storage(mode)
        if not wanted:
            return False
        union = "all" if (wanted != self.storage and self.storage) else wanted
        if union == self.storage:
            return False
        self.storage = union
        if any(scimba.is_tracing(leaf) for leaf in scimba.tree_util.tree_leaves(self)):
            self._refill_storage()  # a traced geometry: its tables are traced
        else:
            # A concrete mesh: computed outside any trace, so no tracer is stored.
            scimba.run_outside_traces(self._refill_storage)
        return True

    def _refill_storage(self) -> None:
        """Recompute what the mode now asks for. One line per mesh class."""
        raise NotImplementedError

    #: The stored geometry, in the order the fields are first set.
    _STORAGE_FIELDS = (
        "_store_int_face_wts",
        "_store_int_face_pts",
        "_store_int_face_nrm",
        "_store_ext_face_wts",
        "_store_ext_face_pts",
        "_store_ext_face_nrm",
        "_store_vol_centre",
        "_store_vol_jac",
        "_store_vol_wts",
        "_store_centroid",
        "_store_face_exp_centre",
        "_store_face_exp_jac",
        "_store_bnd_exp_centre",
        "_store_bnd_exp_jac",
    )

    def _clear_storage(self) -> None:
        """Every stored field to ``None``, set first (the fill flattens ``self``)."""
        for name in self._STORAGE_FIELDS:
            setattr(self, name, None)

    def _fill_face_storage(self) -> None:
        """Each face's quadrature, one jitted call for interior and boundary faces."""
        if not self.stores_faces:
            return
        interior = np.asarray(self.internal_faces_idx)
        boundary = np.asarray(self.external_faces_idx)
        (
            (
                self._store_int_face_wts,
                self._store_int_face_pts,
                self._store_int_face_nrm,
            ),
            (
                self._store_ext_face_wts,
                self._store_ext_face_pts,
                self._store_ext_face_nrm,
            ),
        ) = _face_geometry_split(
            self,
            scimba.xp.asarray(np.concatenate([interior, boundary])),
            int(scimba.xp.size(interior)),
        )

    def _wants_face_expansion(self) -> bool:
        """Whether the face expansion of ``F^-1`` is asked for (faces stored)."""
        return self.stores_faces

    def fill_face_expansion(self) -> bool:
        """Store the expansion of ``F^-1`` at the face quadrature points.

        Both sides, which differ on an unstructured mesh (see
        ``face_unit_cell_points``). Called again by whoever sets
        ``wants_unit_cell_points`` after construction.

        Returns:
            Whether anything was stored.
        """
        if not self._wants_face_expansion():
            self._store_face_exp_centre = None
            self._store_face_exp_jac = None
            self._store_bnd_exp_centre = None
            self._store_bnd_exp_jac = None
            return False
        interior = np.asarray(self.internal_faces_idx)
        boundary = np.asarray(self.external_faces_idx)
        (
            self._store_face_exp_centre,
            self._store_face_exp_jac,
            self._store_bnd_exp_centre,
            self._store_bnd_exp_jac,
        ) = _face_expansion_batched(
            self,
            scimba.xp.asarray(np.concatenate([interior, boundary])),
            int(scimba.xp.size(interior)),
        )
        return True

    def _fill_volume_storage(self, host: tuple | None = None) -> None:
        """The stored volume geometry: ``host`` when given, else one jitted call.

        ``host`` is ``(centre, jac, weights, centroids)`` from a lattice map's
        own jets (:func:`_host_volume_geometry`). Expects a cleared storage.
        """
        if not self.stores_volumes:
            return
        if host is None:
            # from the host: an eager arange is one program per mesh size
            cells = scimba.xp.asarray(np.arange(self.n_cells_total))
            centre, jac = _volume_geometry_batched(self, cells)
            host = (
                centre,
                jac,
                *_stored_volume_weights_and_centroids(self, jac, cells),
            )
        (
            self._store_vol_centre,
            self._store_vol_jac,
            self._store_vol_wts,
            self._store_centroid,
        ) = host

    def evaluate_mesh_weights_points(self) -> tuple:
        """All quadrature weights and physical points, cell by cell.

        Returns:
            ``(w_all, x_all)``, shapes ``(n_cells, n_gauss)`` and
            ``(n_cells, n_gauss, d)``.
        """
        if is_concrete(self):
            return _weights_points_compiled(self)
        cells = np.arange(self.n_cells_total, dtype=np.intp)
        return scimba.vmap(self._local_weights_points)(cells)

    @property
    def stores_faces(self) -> bool:
        """Whether the face quadrature is pre-computed."""
        return self.storage in ("faces", "all")

    @property
    def stores_volumes(self) -> bool:
        """Whether the per-cell volume geometry is pre-computed."""
        return self.storage in ("volumes", "all")

    def cell_measures(self) -> scimba.xp.ndarray:
        """Physical volume of every cell, evaluated with the mesh quadrature.

        Sums the mesh quadrature weights, so it follows mapped meshes.

        Returns:
            Array of shape ``(n_cells_total,)``.
        """
        stored = getattr(self, "_store_vol_wts", None)
        if stored is not None and self.stores_volumes:
            return scimba.xp.sum(stored, axis=1)
        return scimba.vmap(
            lambda cell: scimba.xp.sum(self._local_weights_points(cell)[0])
        )(scimba.xp.arange(self.n_cells_total))


@scimba.jit
def _face_geometry_batched(mesh: "Mesh", faces: scimba.xp.ndarray):
    """Weights, physical points and normals of a whole batch of faces."""
    wts, pts = scimba.vmap(mesh._local_weights_points_interface)(faces)
    nrm = scimba.vmap(mesh._local_unit_normals_interface)(faces)
    return wts, pts, nrm


@functools.partial(scimba.jit, static_argnums=2)
def _face_geometry_split(mesh: "Mesh", faces: scimba.xp.ndarray, n_interior: int):
    """``_face_geometry_batched`` on interior AND boundary faces at once."""
    wts, pts, nrm = _face_geometry_batched(mesh, faces)
    return (
        (wts[:n_interior], pts[:n_interior], nrm[:n_interior]),
        (wts[n_interior:], pts[n_interior:], nrm[n_interior:]),
    )


class CellGroups:
    """Named sets of cells (materials, coils): the volume twin of boundary groups.

    Groups are cell indices kept in the ``aux_data``, compared by value. They
    must not overlap: a weak form reads one region per cell.
    """

    cell_groups: dict[str, np.ndarray] = {}

    def label_cells(self, name: str, cells: Callable | Any) -> np.ndarray:
        """Name a set of cells, by a predicate on their centres or by index.

        E.g. ``mesh.label_cells("iron", lambda x: x[:, 0] > 0.3)`` or
        ``mesh.label_cells("PF1", np.flatnonzero(region == 7))``. Host-side.

        Args:
            name: The region name, as weak forms will refer to it.
            cells: ``(n, dim) -> (n,) bool`` on cell centres, or cell indices.

        Returns:
            The cell indices of the group (also stored in ``cell_groups``).

        Raises:
            ValueError: If no cell is selected, or if the group overlaps
                another one.
        """
        if callable(cells):
            weights, points = self.evaluate_mesh_weights_points()
            weights, points = np.asarray(weights), np.asarray(points)
            centres = np.einsum("cq,cqd->cd", weights, points) / weights.sum(1)[:, None]
            selected = np.flatnonzero(np.asarray(cells(centres), dtype=bool))
        else:
            selected = np.unique(np.asarray(cells, dtype=np.intp))
        if scimba.xp.size(selected) == 0:
            raise ValueError(f"label_cells({name!r}): no cell selected")
        for other, indices in self.cell_groups.items():
            if other != name and scimba.xp.size(np.intersect1d(indices, selected)):
                raise ValueError(
                    f"label_cells({name!r}) overlaps the group {other!r}: a cell "
                    "can only lie in one region"
                )
        # A new dict, never an update: the class default is shared.
        self.cell_groups = {**self.cell_groups, name: selected.astype(np.intp)}
        # Drop this class's own regions cache (outside the pytree).
        self.__dict__.pop("_scimba_cell_regions", None)
        return self.cell_groups[name]

    def cell_regions(self) -> tuple[tuple[str, ...], np.ndarray]:
        """The region of every cell, as an index into the sorted group names.

        Returns:
            ``(names, label)``: the group names, sorted, and ``(n_cells,)``
            integers, ``k + 1`` for a cell of ``names[k]`` and ``0`` for a cell
            in no group.
        """
        cached = self.__dict__.get("_scimba_cell_regions")
        if cached is None:
            names = tuple(sorted(self.cell_groups))
            label = np.zeros(self.n_cells_total, dtype=np.int32)
            for k, name in enumerate(names):
                label[self.cell_groups[name]] = k + 1
            cached = (names, label)
            self.__dict__["_scimba_cell_regions"] = cached
        return cached


class Mesh(StorageModes, CellGroups, ScimbaPytree):
    """Regular mesh of a d-dimensional hypercube, mapped to a physical domain.

    A uniform mesh of ``[0,1]^d`` with ``n_cells`` per direction, deformed by
    ``mapping``. Index tables are derived from ``(dim, n_cells)``.

    Args:
        dim: Dimension of the reference hypercube.
        n_cells: Number of cells in each reference direction.
        ref_quad: Quadrature rule on the unit hypercube.
        mapping: Map from the reference domain to physical coordinates.
        is_identity_mapping: True (default) for a Cartesian mesh: face
            integrals skip the Nanson formula. False for a deformed mesh.
        storage: Pre-compute the face quadrature once (children of the
            pytree). ``None`` (default) lets schemes request it, ``False``
            refuses, else a mode of :data:`STORAGE_MODES`.
    """

    # Volume assembly evaluates bases at physical points (affine cell map).
    wants_unit_cell_points = False
    #: Order of exactness of `local_inverse_expansion` (1: value and first
    #: derivatives; 2: second derivatives too, the map's curvature term, for
    #: forms reading a Hessian on unit-cell points; it costs the map's
    #: Hessian at every evaluation).
    inverse_expansion_order = 1

    dim: int
    n_cells: np.ndarray
    ref_quad: UnitSquareQuad

    #: A child whatever it holds (a mapping with no array included).
    mapping: Mapping = dynamic()

    #: Stored geometry (see `_run_storage`): floats, so children, declared.
    _store_int_face_wts = dynamic()
    _store_int_face_pts = dynamic()
    _store_int_face_nrm = dynamic()
    _store_ext_face_wts = dynamic()
    _store_ext_face_pts = dynamic()
    _store_ext_face_nrm = dynamic()
    _store_vol_centre = dynamic()
    _store_vol_jac = dynamic()
    _store_vol_wts = dynamic()
    _store_centroid = dynamic()

    #: Index tables and neighbour tables of the face storage, derived from
    #: (dim, n_cells).
    _scimba_static_caches = ("_scimba_index_arrays", "_scimba_storage_neighbours")
    _store_face_exp_centre = dynamic()
    _store_face_exp_jac = dynamic()
    _store_bnd_exp_centre = dynamic()
    _store_bnd_exp_jac = dynamic()

    def __init__(
        self,
        dim: int,
        n_cells: tuple[int, ...],
        ref_quad: UnitSquareQuad,
        mapping: Mapping,
        is_identity_mapping: bool = True,
        storage: bool | str | None = None,
    ):
        self.dim = dim
        self.is_identity_mapping = is_identity_mapping
        self.storage = normalise_storage(storage)
        self.n_cells = np.array(n_cells)
        self.mapping = mapping
        # Quadrature points and weights in the unit hypercube of dimension dim.
        self.ref_quad = ref_quad
        # Index tables are derived from (dim, n_cells): see the properties below.
        self._run_storage()

    # -- Derived, not stored --

    def _index_arrays(self) -> tuple:
        """The index tables of :func:`_mesh_index_arrays`, cached on the instance."""
        cached = self.__dict__.get("_scimba_index_arrays")
        if cached is None:
            cached = _mesh_index_arrays(self.dim, tuple(int(x) for x in self.n_cells))
            self.__dict__["_scimba_index_arrays"] = cached
        return cached

    cells_idx = property(lambda self: self._index_arrays()[0], doc="Cell indices.")
    n_i_faces = property(
        lambda self: self._index_arrays()[1], doc="Faces normal to each axis."
    )
    n_faces = property(lambda self: self._index_arrays()[2], doc="Number of faces.")
    faces_stride = property(
        lambda self: self._index_arrays()[3],
        doc="Cumulative sum of ``n_i_faces``, the first face of each axis.",
    )
    internal_faces_idx = property(
        lambda self: self._index_arrays()[4], doc="Faces shared by two cells."
    )
    external_faces_idx = property(
        lambda self: self._index_arrays()[5], doc="Faces on the boundary."
    )
    boundary_groups = property(
        lambda self: self._index_arrays()[6],
        doc="Side name -> its face indices (see :func:`_mesh_index_arrays`).",
    )

    @property
    @scimba.static_value
    def n_cells_static(self) -> tuple[int, ...]:
        """``n_cells`` as Python ints, for shapes and sizes in traced code.

        Returns:
            The number of cells per direction.
        """
        return tuple(int(n) for n in self.n_cells)

    @property
    @scimba.static_value
    def faces_stride_static(self) -> tuple[int, ...]:
        """``faces_stride`` as Python ints, for comparisons and sizes in traced code.

        Returns:
            The first face of each axis, then the number of faces.
        """
        return tuple(int(n) for n in self.faces_stride)

    @property
    @scimba.static_value
    def n_cells_total(self) -> int:
        """Total number of cells.

        Returns:
            The product of ``n_cells``.
        """
        return int(np.prod(self.n_cells))

    @property
    def unit_normals(self) -> np.ndarray:
        """The reference unit normals, one row per axis.

        Returns:
            ``eye(dim)``, in numpy (a constant even inside a trace).
        """
        return np.eye(self.dim)

    @property
    def _store_int_nb(self) -> tuple | None:
        """``(left, right)`` cells of each interior face, when faces are stored."""
        return self._storage_neighbours()[0]

    @property
    def _store_ext_nb(self) -> tuple | None:
        """``(left, right)`` cells of each boundary face, when faces are stored."""
        return self._storage_neighbours()[1]

    def _storage_neighbours(self) -> tuple:
        """The integer neighbour tables of the face storage, derived."""
        if not self.stores_faces:
            return None, None
        cached = self.__dict__.get("_scimba_storage_neighbours")
        if cached is None:
            cached = (
                self.face_neighbors_numpy(self.internal_faces_idx),
                self.face_neighbors_numpy(self.external_faces_idx),
            )
            self.__dict__["_scimba_storage_neighbours"] = cached
        return cached

    # -- Per-dimension fast paths (1D, 2D Cartesian, Cartesian), chosen at the call --

    def _cell_forward(self, cell_idx: int):
        """``F``: unit cell -> physical, one point ``(dim,) -> (dim,)``."""

        def forward(y):
            return self.mapping.local_mapping(
                self._unit_hypercube_to_cell(cell_idx, y[scimba.xp.newaxis, :])
            )[0]

        return forward

    def _unit_hypercube_to_cell(self, cell_idx: Any, points: scimba.xp.ndarray) -> Any:
        """See :meth:`_nd_unit_hypercube_to_cell`."""
        if self.dim == 1:
            return self._1d_unit_hypercube_to_cell(cell_idx, points)
        # Logical only: valid under any mapping.
        if self.dim == 2:
            return self._2d_unit_hypercube_to_cell(cell_idx, points)
        return self._nd_unit_hypercube_to_cell(cell_idx, points)

    def _unit_hyperplane_to_face(self, face_idx: Any, points: scimba.xp.ndarray) -> Any:
        """See :meth:`_nd_unit_hyperplane_to_face`."""
        if self.dim == 1:
            return self._1d_unit_hyperplane_to_face(face_idx, points)
        # Logical only: valid under any mapping.
        if self.dim == 2:
            return self._2d_unit_hyperplane_to_face(face_idx, points)
        return self._nd_unit_hyperplane_to_face(face_idx, points)

    def _local_weights_points_interface(self, face_idx: Any) -> tuple:
        """See :meth:`_nd_local_weights_points_interface`."""
        if self.dim == 1:
            return self._1d_local_weights_points_interface(face_idx)
        if self.dim == 2 and self.is_identity_mapping:
            return self._2d_cartesian_local_weights_points_interface(face_idx)
        if self.is_identity_mapping:
            return self._cartesian_local_weights_points_interface(face_idx)
        return self._nd_local_weights_points_interface(face_idx)

    def _local_unit_normals_interface(self, face_idx: Any) -> Any:
        """See :meth:`_nd_local_unit_normals_interface`."""
        if self.dim == 1:
            return self._1d_local_unit_normals_interface(face_idx)
        if self.dim == 2 and self.is_identity_mapping:
            return self._2d_cartesian_local_unit_normals_interface(face_idx)
        if self.is_identity_mapping:
            return self._cartesian_local_unit_normals_interface(face_idx)
        return self._nd_local_unit_normals_interface(face_idx)

    def _face_fidx_to_neighbors_fidx(self, faces_idx: Any) -> tuple:
        """See :meth:`_nd_face_fidx_to_neighbors_fidx`."""
        if self.dim == 1:
            return self._1d_face_fidx_to_neighbors_fidx(faces_idx)
        # Logical only: valid under any mapping.
        if self.dim == 2:
            return self._2d_face_fidx_to_neighbors_fidx(faces_idx)
        return self._nd_face_fidx_to_neighbors_fidx(faces_idx)

    def find_cell_index(self, x: scimba.xp.ndarray) -> tuple:
        """Locate the cells that contain given physical points.

        See :meth:`_nd_find_cell_index`; 1-D and 2-D Cartesian meshes take a
        fast path.

        Args:
            x: Points in the physical domain, shape (d,) or (N, d).

        Returns:
            ``(cell_indices, cell_flat_index)``.
        """
        if self.dim == 1:
            return self._1d_find_cell_index(x)
        # Logical only: valid under any mapping.
        if self.dim == 2:
            return self._2d_find_cell_index(x)
        return self._nd_find_cell_index(x)

    def _run_storage(self) -> None:
        """Pre-compute and cache geometric quantities when storage=True."""
        self._clear_storage()
        # A cache outside the pytree (`_scimba_`): it fingerprints mapping values.
        self._scimba_storage_fingerprint = _mapping_fingerprint(self.mapping)
        if self.stores_volumes:
            self._fill_volume_storage(_host_volume_geometry(self))
        self._fill_face_storage()

        self.fill_face_expansion()
        # Derived now, on the real object: a cache handed to rebuilt objects
        # (`_scimba_static_caches`), never filled inside a compiled function
        self._storage_neighbours()

    def _wants_face_expansion(self) -> bool:
        """Faces stored, unit-cell points wanted, and ``wants_face_expansion``."""
        wants_expansion = getattr(self, "wants_face_expansion", True)
        return self.stores_faces and self.wants_unit_cell_points and wants_expansion

    def _refill_storage(self) -> None:
        """See :meth:`StorageModes._refill_storage`."""
        # `_run_storage` ends with `fill_face_expansion`.
        self._run_storage()

    def refresh_storage(
        self, mapping: Mapping | None = None, force: bool = False
    ) -> bool:
        """Recompute the stored geometry if the mapping it came from has moved.

        Stored tables do not follow a moved mapping. Not needed when the mesh
        is rebuilt inside the differentiated function.

        Args:
            mapping: A new mapping to install first; ``None`` keeps the current
                one.
            force: Recompute without comparing (the comparison reads only the
                mapping's pytree leaves).

        Returns:
            Whether anything was recomputed.
        """
        if mapping is not None:
            self.mapping = mapping
        if not self.storage:
            return False
        now = _mapping_fingerprint(self.mapping)
        # No fingerprint (after a pytree round trip): recompute.
        stored = self.__dict__.get("_scimba_storage_fingerprint")
        if not (force or stored is None or _fingerprints_differ(stored, now)):
            return False
        self._run_storage()
        return True

    # ── 1D fast paths ────────────────────────────────────────────────────────

    def _1d_unit_hypercube_to_cell(self, cell_idx, points):
        scale = 1.0 / self.n_cells_static[0]
        return points * scale + cell_idx * scale

    def _1d_unit_hyperplane_to_face(self, face_idx, points):
        scale = 1.0 / self.n_cells_static[0]
        return points * scale + face_idx * scale

    def _1d_local_weights_points_interface(self, face_idx):
        scale = 1.0 / self.n_cells_static[0]
        surf_pts = self.ref_quad.surfacic_points[0]
        x_local = surf_pts * scale + face_idx * scale
        x_phys = self.mapping.local_mapping(x_local)
        return self.ref_quad.surfacic_weights[0], x_phys

    def _1d_local_unit_normals_interface(self, face_idx):
        n_surf = self.ref_quad.surfacic_weights[0].shape[0]
        if self.is_identity_mapping:
            return scimba.xp.ones((n_surf, 1))
        # Left to right: the sign of dx/dxi (a decreasing map reverses it).
        scale = 1.0 / self.n_cells_static[0]
        x_local = self.ref_quad.surfacic_points[0] * scale + face_idx * scale
        J, _ = self.mapping.local_jac(x_local)
        return scimba.xp.sign(J[:, 0, :])

    def _1d_face_fidx_to_neighbors_fidx(self, faces_idx):
        # Outside sentinels as in the 2D and nd paths: -1 left of face 0, -2
        # right of face n (cell n does not exist; jnp clamped reads of it).
        faces_idx = scimba.xp.asarray(faces_idx)
        nx = self.n_cells_static[0]
        right = scimba.xp.where(faces_idx >= nx, -2, faces_idx)
        return faces_idx - 1, right

    def _1d_find_cell_index(self, x: scimba.xp.ndarray):
        """1-D fast path; same contract as `Mesh.find_cell_index`."""
        x = scimba.xp.atleast_2d(x)
        x_logical = self.mapping.local_inverse_mapping(x)
        idx = scimba.xp.clip(
            scimba.xp.floor(x_logical * self.n_cells_static[0]).astype(int),
            0,
            self.n_cells_static[0] - 1,
        ).reshape(-1)
        if idx.shape[0] == 1:
            return (idx[0],), idx[0]
        return (idx,), idx

    # ── 2D Cartesian fast paths ──────────────────────────────────────────────

    def _2d_unit_hypercube_to_cell(self, cell_idx, points):
        ny = self.n_cells_static[1]
        row = cell_idx // ny
        col = cell_idx % ny
        scale = 1.0 / self.n_cells
        idx_coords = scimba.xp.array([row, col])
        return points * scale + idx_coords * scale

    def _2d_unit_hyperplane_to_face(self, face_idx, points):
        ny = self.n_cells_static[1]
        stride = self.faces_stride_static[1]
        f = scimba.xp.asarray(face_idx)
        is_type1 = f >= stride
        local_f = scimba.xp.where(is_type1, f - stride, f)
        # type 0: unravel into [nx+1, ny];  type 1: unravel into [nx, ny+1]
        row = scimba.xp.where(is_type1, local_f // (ny + 1), local_f // ny)
        col = scimba.xp.where(is_type1, local_f % (ny + 1), local_f % ny)
        face_midx = scimba.xp.array([row, col])
        scale = 1.0 / self.n_cells
        return points * scale + face_midx * scale

    def _2d_cartesian_local_weights_points_interface(self, face_idx):
        ny = self.n_cells_static[1]
        stride = self.faces_stride_static[1]
        f = scimba.xp.asarray(face_idx)
        is_type1 = f >= stride
        face_type = is_type1.astype(int)
        local_f = scimba.xp.where(is_type1, f - stride, f)
        row = scimba.xp.where(is_type1, local_f // (ny + 1), local_f // ny)
        col = scimba.xp.where(is_type1, local_f % (ny + 1), local_f % ny)
        face_midx = scimba.xp.array([row, col])
        scale = 1.0 / self.n_cells
        surf_pts = scimba.xp.take(self.ref_quad.surfacic_points, 2 * face_type, axis=0)
        x_local = surf_pts * scale + face_midx * scale
        x_phys = self.mapping.local_mapping(x_local)
        surf_wts = scimba.xp.take(self.ref_quad.surfacic_weights, 2 * face_type, axis=0)
        scale_face = scimba.xp.take(self.n_cells, face_type) / self.n_cells_total
        return surf_wts * scale_face, x_phys

    def _2d_cartesian_local_unit_normals_interface(self, face_idx):
        stride = self.faces_stride_static[1]
        f = scimba.xp.asarray(face_idx)
        is_type1 = f >= stride
        face_type = is_type1.astype(int)
        n_ref = scimba.xp.take(self.unit_normals, face_type, axis=0)
        surf_wts = scimba.xp.take(self.ref_quad.surfacic_weights, 2 * face_type, axis=0)
        return scimba.xp.tile(n_ref[None, :], (surf_wts.shape[0], 1))

    def face_neighbors_numpy(self, faces_idx: np.ndarray):
        """Neighbour cells of each face, in **numpy**, usable inside a trace.

        Same answer as :meth:`_face_fidx_to_neighbors_fidx`, concrete even
        inside a ``jit`` (for host-side callers such as preconditioners).

        Args:
            faces_idx: Flat face indices.

        Returns:
            ``(left, right)`` cell indices as numpy arrays, with the same
            sentinels for outside neighbours as the ``scimba.xp`` version.
        """
        faces_idx = np.asarray(faces_idx)
        if self.dim == 1:
            return faces_idx - 1, faces_idx
        if self.dim == 2:
            return self._2d_face_fidx_to_neighbors_fidx(faces_idx, np)
        # Beyond 2D: the general path, evaluated at trace time (inputs are numpy).
        with scimba.ensure_compile_time_eval():
            left, right = self._face_fidx_to_neighbors_fidx(
                scimba.xp.asarray(faces_idx)
            )
            return np.asarray(left), np.asarray(right)

    def _2d_face_fidx_to_neighbors_fidx(self, faces_idx, xp=None):
        """Neighbour cells of 2D faces, with ``xp`` (``scimba.xp`` or numpy)."""
        xp = scimba.xp if xp is None else xp
        nx, ny = self.n_cells_static[0], self.n_cells_static[1]
        stride = self.faces_stride_static[1]
        faces_idx = xp.asarray(faces_idx)
        is_type1 = faces_idx >= stride
        local_f = xp.where(is_type1, faces_idx - stride, faces_idx)
        # type 0: unravel into [nx+1, ny];  type 1: unravel into [nx, ny+1]
        row = xp.where(is_type1, local_f // (ny + 1), local_f // ny)
        col = xp.where(is_type1, local_f % (ny + 1), local_f % ny)
        # right = the face's own cell, left = one step back along the normal;
        # sentinels -1/-2 below/above in x, -3/-4 below/above in y
        right = xp.where(
            is_type1,
            xp.where(col >= ny, -4, row * ny + col),
            xp.where(row >= nx, -2, row * ny + col),
        )
        left = xp.where(
            is_type1,
            xp.where(col <= 0, -3, row * ny + (col - 1)),
            xp.where(row <= 0, -1, (row - 1) * ny + col),
        )
        return left, right

    def _2d_find_cell_index(self, x):
        x = scimba.xp.atleast_2d(x)
        x_logical = self.mapping.local_inverse_mapping(x)
        ny = self.n_cells_static[1]
        cells = scimba.xp.clip(
            scimba.xp.floor(x_logical * self.n_cells).astype(int), 0, self.n_cells - 1
        )
        rows = cells[:, 0]
        cols = cells[:, 1]
        flat = rows * ny + cols
        if flat.shape[0] == 1:
            return cells[0], flat[0]
        return cells, flat

    # ── Cartesian (identity mapping, dim > 1) fast paths ─────────────────────

    def _cartesian_local_weights_points_interface(self, face_idx):
        _, face_type = self._face_fidx_to_face_midx_and_face_type(
            scimba.xp.array([face_idx])
        )
        face_type = face_type[0]
        surf_pts = scimba.xp.take(self.ref_quad.surfacic_points, 2 * face_type, axis=0)
        x_local = self._unit_hyperplane_to_face(face_idx, surf_pts)
        x_phys = self.mapping.local_mapping(x_local)
        surf_wts = scimba.xp.take(self.ref_quad.surfacic_weights, 2 * face_type, axis=0)
        scale_face = scimba.xp.take(self.n_cells, face_type) / self.n_cells_total
        return surf_wts * scale_face, x_phys

    def _cartesian_local_unit_normals_interface(self, face_idx):
        _, face_type = self._face_fidx_to_face_midx_and_face_type(
            scimba.xp.array([face_idx])
        )
        face_type = face_type[0]
        n_ref = scimba.xp.take(self.unit_normals, face_type, axis=0)
        surf_wts = scimba.xp.take(self.ref_quad.surfacic_weights, 2 * face_type, axis=0)
        return scimba.xp.tile(n_ref[None, :], (surf_wts.shape[0], 1))

    # -- Index conversion --
    def _fidx_to_midx(
        self, cells_idx: int | scimba.xp.ndarray
    ) -> tuple[scimba.xp.ndarray, ...]:
        """Convert a flat index to multi-dimensional indices."""
        return tuple(
            scimba.xp.array(scimba.xp.unravel_index(cells_idx, self.n_cells_static))
        )

    def _midx_to_fidx(
        self, cells_idx: tuple[int | scimba.xp.ndarray, ...]
    ) -> int | scimba.xp.ndarray:
        """Convert a multi-dimensional indices to flat index."""
        return scimba.xp.ravel_multi_index(cells_idx, self.n_cells_static)

    def _midx_to_fidx_s(self, cells_idx: scimba.xp.array) -> scimba.xp.array:
        """Convert batched multi-dimensional indices to flat indices."""
        cells_idx = scimba.xp.atleast_2d(cells_idx)
        cells_idx_ = tuple(cells_idx[:, i] for i in range(self.dim))
        n_cells_tuple = self.n_cells_static
        res = scimba.xp.ravel_multi_index(cells_idx_, n_cells_tuple, mode="clip")

        def body_fun(i, res):
            col = scimba.xp.take(cells_idx, i, axis=1)
            n_i = scimba.xp.take(self.n_cells, i)
            res = scimba.xp.where(col < 0, -(2 * i + 1), res)
            res = scimba.xp.where(col >= n_i, -(2 * i + 2), res)
            return res

        return scimba.lax.fori_loop(0, self.dim, body_fun, res)

    def _face_fidx_to_face_midx_and_face_type(
        self, faces_idx: scimba.xp.array
    ) -> tuple[scimba.xp.array, scimba.xp.array]:
        """Map flat face indices to face multi-indices and face types."""
        return _face_midx_and_type(
            faces_idx,
            faces_stride=tuple(int(v) for v in self.faces_stride_static),
            n_cells=tuple(int(v) for v in self.n_cells_static),
        )

    def _nd_face_fidx_to_neighbors_fidx(
        self, faces_idx: scimba.xp.array
    ) -> tuple[scimba.xp.array, scimba.xp.array]:
        """Return the face indices of the two cells separated by each face."""
        faces_midx, types_of_faces = self._face_fidx_to_face_midx_and_face_type(
            faces_idx
        )
        neigh_idx = scimba.xp.array(faces_midx)
        types_of_faces = scimba.xp.stack(
            [scimba.xp.arange(faces_idx.shape[0]), types_of_faces], axis=-1
        )
        neigh_idx = scimba.at(neigh_idx)[
            types_of_faces[:, 0], types_of_faces[:, 1]
        ].add(-1)
        return self._midx_to_fidx_s(neigh_idx), self._midx_to_fidx_s(faces_midx)

    # -- Maps between spaces --
    def _nd_unit_hypercube_to_cell(
        self, cell_idx: int, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Transform points from the reference hypercube [0,1]^d to a cell."""
        idx_coords = scimba.xp.unravel_index(cell_idx, self.n_cells_static)
        idx_coords = scimba.xp.array(idx_coords)
        scale = 1.0 / self.n_cells
        return points * scale + idx_coords * scale

    def _nd_unit_hyperplane_to_face(
        self, face_idx: int, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Transform points from the reference hyperplane to a mesh face."""
        faces_midx, _ = self._face_fidx_to_face_midx_and_face_type(
            scimba.xp.array([face_idx])
        )
        face_midx = faces_midx[0]  # shape (d,)
        scale = 1.0 / self.n_cells
        return points * scale + face_midx * scale

    def face_logical_points(self, faces_idx: np.ndarray) -> np.ndarray:
        """Unit-square quadrature points of a batch of faces, in NumPy.

        For setup-time combinatorics; the mapping is not applied.

        Args:
            faces_idx: Flat face indices, shape ``(K,)``.

        Returns:
            ``(K, n_gauss_surf, dim)`` points in ``[0, 1]^dim``.
        """
        faces_idx = np.atleast_1d(np.asarray(faces_idx, dtype=np.int64))
        stride = np.asarray(self.faces_stride)
        n_cells = np.asarray(self.n_cells)
        scale = 1.0 / n_cells
        reference = np.asarray(self.ref_quad.surfacic_points)

        # The face axis of a flat index is where it falls between the strides.
        types = np.searchsorted(stride, faces_idx, side="right") - 1

        points = np.empty((scimba.xp.size(faces_idx), reference.shape[1], self.dim))
        # One vectorised pass per face type (``dim`` of them), not per face.
        for face_type in np.unique(types):
            rows = types == face_type
            grid = n_cells.copy()
            grid[face_type] += 1  # one more face than cells along its own axis
            midx = np.stack(
                np.unravel_index(faces_idx[rows] - stride[face_type], grid), axis=-1
            )
            points[rows] = (
                reference[2 * face_type][None] * scale + midx[:, None, :] * scale
            )
        return points

    def _cell_to_unit_hypercube(
        self, cell_idx: int, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Transform points from a cell to the reference hypercube [0,1]^d."""
        idx_coords = scimba.xp.unravel_index(cell_idx, self.n_cells_static)
        idx_coords = scimba.xp.array(idx_coords)
        scale = 1.0 / self.n_cells
        return points / scale - idx_coords

    def local_inverse_expansion(
        self,
        cell_idx: int,
        x_hat: scimba.xp.ndarray,
        x: scimba.xp.ndarray,
        geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ) -> scimba.xp.ndarray:
        """``F^-1`` near a known preimage, exact in value and first derivative.

        One ``solve_small`` against the Jacobian of the cell map composed with
        the mapping.
        With ``inverse_expansion_order = 2`` the second-order term
        ``-1/2 J^-1 D^2 F[dy, dy]`` is added, so that second derivatives with
        respect to ``x`` are exact as well (``D^2 y = -J^-1 D^2 F[J^-1, J^-1]``).

        Args:
            cell_idx: Cell whose unit square the expansion is written in.
            x_hat: Unit-cell point the expansion is centred on, ``(dim,)``.
            x: Physical point to invert, ``(dim,)``.
            geom: ``(centre, jacobian)`` read from the volume storage, or
                ``None`` to recompute (required away from a stored point).

        Returns:
            Unit-cell coordinates of ``x``, ``(dim,)``.
        """
        return taylor_inverse(
            self, cell_idx, x_hat, x, geom, self.inverse_expansion_order >= 2
        )

    def face_unit_cell_points(
        self, face_idx: int, side: str = "left"
    ) -> scimba.xp.ndarray:
        """Unit-cell coordinates of a face's quadrature points, in one neighbour.

        Closed form from the tensor layout (no Newton), any dimension >= 2.

        Args:
            face_idx: Face index.
            side: ``"left"``, ``"right"``, or ``"interior"`` (whichever exists,
                for a boundary face; branch-free).

        Returns:
            Unit-cell points, ``(n_surface_quad, dim)``.

        Raises:
            ValueError: On an unknown ``side``.
        """
        if side not in ("left", "right", "interior"):
            raise ValueError(
                f"side must be 'left', 'right' or 'interior', got {side!r}."
            )

        # `face_idx` may be traced: the face type is the number of strides it
        # has passed (one comparison in 2D), selected with `take`.
        face = scimba.xp.asarray(face_idx)
        face_type = (face >= self.faces_stride_static[1]).astype(int)
        for axis in range(2, self.dim):
            face_type = face_type + (face >= self.faces_stride_static[axis]).astype(int)
        surf_pts = scimba.xp.take(self.ref_quad.surfacic_points, 2 * face_type, axis=0)
        x_local = self._unit_hyperplane_to_face(face_idx, surf_pts)

        left, right = self._face_fidx_to_neighbors_fidx(scimba.xp.array([face_idx]))
        if side == "interior":
            cell = scimba.xp.where(left[0] < 0, right[0], left[0])
        else:
            cell = (left if side == "left" else right)[0]
        return self._cell_to_unit_hypercube(cell, x_local)

    def interior_cell_of_face(self, face_idx: int) -> scimba.xp.ndarray:
        """The one cell behind a boundary face, branch-free.

        Args:
            face_idx: Face index; may be traced.

        Returns:
            The interior cell index (meaningless on an internal face).
        """
        left, right = self._face_fidx_to_neighbors_fidx(scimba.xp.array([face_idx]))
        return scimba.xp.where(left[0] < 0, right[0], left[0])

    def outward_sign_of_face(self, face_idx: int) -> scimba.xp.ndarray:
        """``+1`` if the mesh's normal at a boundary face points out of it.

        The mesh's left/right convention need not be outward on a boundary.

        Args:
            face_idx: Face index; may be traced.

        Returns:
            ``+1.0`` or ``-1.0``.
        """
        left, _ = self._face_fidx_to_neighbors_fidx(scimba.xp.array([face_idx]))
        return scimba.xp.where(left[0] < 0, -1.0, 1.0)

    # -- Quadrature points and weights --
    def _local_points(self, cell_idx: int, q: int | None = None) -> scimba.xp.ndarray:
        """Generate the physical quadrature points for a cell."""
        if q is None:
            volumic_points = self.ref_quad.volumic_points
        else:
            volumic_points = self.ref_quad.volumic_points[q]

        x_local = self._unit_hypercube_to_cell(cell_idx, volumic_points)
        x_phys = self.mapping.local_mapping(x_local)
        return x_phys

    def _local_weights_points(
        self, cell_idx: int, ref_rule: Any = None
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        """Generate the quadrature weights and physical points for a cell."""
        if self.stores_volumes and ref_rule is None:
            # `det(J_stored)` already includes the cell scale factor.
            return self._store_vol_wts[cell_idx], self._store_vol_centre[cell_idx]

        points, weights = (
            (self.ref_quad.volumic_points, self.ref_quad.volumic_weights)
            if ref_rule is None
            else ref_rule
        )
        scale = 1.0 / self.n_cells_total
        x_local = self._unit_hypercube_to_cell(cell_idx, points)
        det_J, x_phys = self.mapping.local_det_jac(x_local)
        # |det J|: a positive measure under an orientation-reversing map, as
        # the stored weights (`_stored_volume_weights_and_centroids`).
        w_phys = scimba.xp.abs(det_J) * weights * scale
        return w_phys, x_phys

    def _nd_local_weights_points_interface(
        self, face_idx: int
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        """Generate the quadrature weights and physical points for a face."""
        _, face_type = self._face_fidx_to_face_midx_and_face_type(
            scimba.xp.array([face_idx])
        )
        face_type = face_type[0]
        surf_pts = scimba.xp.take(self.ref_quad.surfacic_points, 2 * face_type, axis=0)
        x_local = self._unit_hyperplane_to_face(face_idx, surf_pts)
        J, x_phys = self.mapping.local_jac(x_local)
        det_J = scimba.xp.abs(scimba.xp.linalg.det(J))
        scale_face = scimba.xp.take(self.n_cells, face_type) / self.n_cells_total
        surf_wts = scimba.xp.take(self.ref_quad.surfacic_weights, 2 * face_type, axis=0)
        n_ref = scimba.xp.take(self.unit_normals, face_type, axis=0)
        nanson = scimba.xp.linalg.solve(J.swapaxes(-1, -2), n_ref)
        nanson_norm = scimba.xp.linalg.norm(nanson, axis=-1)
        w_phys = det_J * nanson_norm * surf_wts * scale_face
        return w_phys, x_phys

    def _nd_local_unit_normals_interface(self, face_idx: int) -> scimba.xp.ndarray:
        """Physical unit normals at the face quadrature points, left to right."""
        _, face_type = self._face_fidx_to_face_midx_and_face_type(
            scimba.xp.array([face_idx])
        )
        face_type = face_type[0]
        n_ref = scimba.xp.take(self.unit_normals, face_type, axis=0)
        surf_pts = scimba.xp.take(self.ref_quad.surfacic_points, 2 * face_type, axis=0)
        x_local = self._unit_hyperplane_to_face(face_idx, surf_pts)
        J, _ = self.mapping.local_jac(x_local)
        n_phys = scimba.xp.linalg.solve(J.swapaxes(-1, -2), n_ref)
        return n_phys / scimba.xp.linalg.norm(n_phys, axis=-1, keepdims=True)

    def evaluate_mesh_points(self):
        """Generate all quadrature points over the complete mesh.

        Returns:
            All physical points, shape (n_cells, n_gauss, ...)
        """
        return scimba.vmap(self._local_points)(self.cells_idx)

    # -- Utilities (used to check the index conversions) --
    def get_face_index_from_two_neighbors(self, a: int, b: int) -> int:
        """Find the face index shared by two neighboring cells.

        Args:
            a: Flat index of the first cell (or a negative outside sentinel).
            b: Flat index of the second cell (or a negative outside sentinel).

        Returns:
            The flat face index of the face shared by the two cells.
        """
        assert not (a == b), "the two input cells are not neighbors"
        assert (a >= 0) or (b >= 0), (
            "can not determine the common face of\
        two outside of the domain cells"
        )

        if (b < 0) or (a > b):
            b, a = a, b
        if a < 0:  # then a < 0 <= b
            b_midx = self._fidx_to_midx(b)
            face_type = -(a + 1) // 2
            boundary_side = -(a + 1) % 2
            assert b_midx[face_type] == boundary_side * (self.n_cells[face_type] - 1), (
                "the two input cells are not neighbors"
            )
            n_b_midx = tuple(
                el + boundary_side if i == face_type else el
                for i, el in enumerate(b_midx)
            )
            return self.cell_midx_and_face_type_to_face_fidx(n_b_midx, face_type)

        else:  # then 0 <= a < b
            a_midx = self._fidx_to_midx(a)
            b_midx = self._fidx_to_midx(b)
            face_type = scimba.xp.nonzero(
                scimba.xp.abs(
                    scimba.xp.array(b_midx, dtype=int)
                    - scimba.xp.array(a_midx, dtype=int)
                )
            )[0]
            assert len(face_type) == 1, "the two input cells are not neighbors"
            return self.cell_midx_and_face_type_to_face_fidx(b_midx, face_type[0])

    def cell_midx_and_face_type_to_face_fidx(
        self, cell_multi_index: tuple[int, ...], face_type: int
    ) -> int:
        """Flat face index for a cell multi-index and a face type.

        Args:
            cell_multi_index: Multi-index of the cell, one integer per dimension.
            face_type: Which face direction (axis) the face lies on.

        Returns:
            The flat face index of that face.
        """
        unravel_shape = self.n_cells + scimba.at(scimba.xp.zeros(self.dim, dtype=int))[
            face_type
        ].set(1)
        cell_flat_index = scimba.xp.ravel_multi_index(cell_multi_index, unravel_shape)
        cell_flat_index += self.faces_stride[face_type]
        return cell_flat_index

    def locate(self, points: scimba.xp.ndarray, **kwargs: Any) -> Any:
        """Which cell holds each point, and where in it (free on a grid).

        Same interface as ``UnstructuredMesh.locate``; ``ok`` is always true.

        Args:
            points: Physical points, ``(dim,)`` or ``(n, dim)``.
            **kwargs: Ignored (signature compatibility).

        Returns:
            ``(cells, x_hat, ok)``.
        """
        single = scimba.xp.asarray(points).ndim == 1
        batch = scimba.xp.atleast_2d(points)
        # One inverse of the mapping, shared by the cell and the unit point.
        logical = self.mapping.local_inverse_mapping(batch)
        _, cells = self._cells_from_logical(logical)
        x_hat = scimba.vmap(self._cell_to_unit_hypercube)(cells, logical)
        ok = scimba.xp.ones(batch.shape[0], dtype=bool)
        if single:
            return cells[0], x_hat[0], ok[0]
        return cells, x_hat, ok

    def locate_pointwise(self, point: scimba.xp.ndarray, **kwargs: Any) -> Any:
        """One point; the same as `Mesh.locate`.

        Args:
            point: A single physical point, shape ``(dim,)``.
            **kwargs: Ignored (signature compatibility).

        Returns:
            ``(cells, x_hat, ok)`` for the single point.
        """
        return self.locate(point)

    def _cells_from_logical(self, logical: scimba.xp.ndarray):
        """Cell multi-indices and flat indices of logical points ``(n, dim)``."""
        cells_idx = scimba.xp.clip(
            scimba.xp.floor(logical * self.n_cells).astype(int),
            0,
            scimba.xp.array(self.n_cells) - 1,
        )
        cells_idx_for_ravel = tuple(cells_idx[:, i] for i in range(self.dim))
        cell_flat_index = scimba.xp.ravel_multi_index(
            cells_idx_for_ravel, self.n_cells, mode="clip"
        )
        return cells_idx, cell_flat_index

    def _nd_find_cell_index(self, x: scimba.xp.ndarray):
        """Locate the cells that contain given physical points."""
        x = scimba.xp.atleast_2d(x)
        cells_idx, cell_flat_index = self._cells_from_logical(
            self.mapping.local_inverse_mapping(x)
        )
        if cell_flat_index.shape[0] == 1:
            return cells_idx[0], cell_flat_index[0]
        return cells_idx, cell_flat_index

    @property
    def h(self) -> float:
        """Characteristic mesh size: diameter of a reference cell (Euclidean diagonal).

        Only valid for identity (Cartesian) mappings.
        """
        return float(scimba.xp.sqrt(scimba.xp.sum((1.0 / self.n_cells) ** 2)))

    def cell_extent(self, cell_idx: int) -> scimba.xp.ndarray:
        """Physical size of one cell along each direction.

        ``1 / n_cells`` on a Cartesian mesh; under a mapping, scaled by the
        Jacobian at the cell centre. Used by bases to normalise themselves.

        Args:
            cell_idx: Cell index in ``[0, n_cells_total)``.

        Returns:
            The per-direction size, shape ``(dim,)``.
        """
        logical = scimba.xp.asarray(1.0 / np.atleast_1d(self.n_cells), dtype=float)
        if self.is_identity_mapping:
            return logical
        midpoint = scimba.xp.full((1, self.dim), 0.5)
        x_local = self._unit_hypercube_to_cell(cell_idx, midpoint)
        jac, _ = self.mapping.local_jac(x_local)
        # Row norms: how far a unit step along each logical direction travels.
        return scimba.xp.linalg.norm(scimba.xp.atleast_3d(jac)[0], axis=-1) * logical

    def cell_centroid(self, cell_idx: int) -> scimba.xp.ndarray:
        """Compute the centroid of a cell in the physical domain.

        Args:
            cell_idx: Cell index in [0, n_cells-1]

        Returns:
            Physical centre of the cell, shape (..., d)
        """
        stored = getattr(self, "_store_centroid", None)
        if stored is not None:
            return stored[cell_idx]
        midpoint = scimba.xp.full((1, self.dim), 0.5)
        x_local = self._unit_hypercube_to_cell(cell_idx, midpoint)
        return self.mapping.local_mapping(x_local)[0]


@functools.partial(scimba.jit, static_argnames=("faces_stride", "n_cells"))
def _face_midx_and_type(
    faces_idx: scimba.xp.ndarray, faces_stride: tuple, n_cells: tuple
) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
    """:meth:`Mesh._face_fidx_to_face_midx_and_face_type` for a mesh of this shape."""
    dim = len(n_cells)
    # From Python ints: torch.compile turns a numpy table read under a
    # torch.func transform into a tensor whose guard fails (dispatch keys).
    faces_stride = scimba.xp.asarray(faces_stride)
    n_cells = scimba.xp.asarray(n_cells)

    def body_fun(i, state):
        nfaces_idx, types_of_faces, faces_midx = state
        mask_i = (faces_idx >= faces_stride[i]) & (faces_idx < faces_stride[i + 1])
        types_of_faces += scimba.xp.where(mask_i, i, 0)
        nfaces_idx -= scimba.xp.where(mask_i, faces_stride[i], 0)
        unravel_shape = n_cells + scimba.at(scimba.xp.zeros(dim, dtype=int))[i].set(1)
        masked_nfaces = scimba.xp.where(mask_i, nfaces_idx, 0)
        unravelled = scimba.xp.stack(
            scimba.xp.unravel_index(masked_nfaces, unravel_shape), axis=-1
        )
        faces_midx = scimba.xp.where(mask_i[:, None], unravelled, faces_midx)

        return nfaces_idx, types_of_faces, faces_midx

    types_of_faces = scimba.xp.zeros_like(faces_idx, dtype=int)
    nfaces_idx = scimba.xp.array(faces_idx, dtype=int)
    faces_midx = scimba.xp.zeros((faces_idx.shape[0], dim), dtype=int)

    state = (nfaces_idx, types_of_faces, faces_midx)
    state = scimba.lax.fori_loop(0, dim, body_fun, state)
    (
        nfaces_idx,
        types_of_faces,
        faces_midx,
    ) = state

    return faces_midx, types_of_faces


def _weights_points_of(mesh: Any) -> tuple:
    """``mesh.evaluate_mesh_weights_points()``, one function for ``jit``."""
    return mesh.evaluate_mesh_weights_points()


#: Eager quadrature points and weights as one compiled program.
_weights_points_compiled = concrete_jit(_weights_points_of)
