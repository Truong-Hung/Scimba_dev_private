"""Unstructured quadrilateral or hexahedral mesh: a :class:`Mesh` from a cell list.

Each cell is mapped by the FEM's own tensor Lagrange shape functions over its
nodes; the node coordinates are one array, gathered by a traced cell index.
"""

import functools
import itertools
from collections.abc import Iterator
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.basis.analytic_bases import local_lagrange_basis
from scimba_jax.linear_approximation.meshes.mesh import (
    CellGroups,
    StorageModes,
    normalise_storage,
    taylor_inverse,
)
from scimba_jax.linear_approximation.quad.abstractquad import UnitSquareQuad
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.mapping.quad_mappings import _bilinear_inverse
from scimba_jax.utils.host_graph import pair_sides
from scimba_jax.utils.padded_batch import concrete_jit, is_concrete
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

# Newton steps for the inverse map (static; the bilinear seed starts close:
# 4 reach 1e-14 on a disk and on JET, a polar pole needs 6, NOTES).
_INVERSE_NEWTON_STEPS = 6
# Residual, relative to the cell diameter, above which the inverse is rejected.
_INVERSE_RESIDUAL = 1e-6
# Unit-cell coordinates returned for a rejected point (outside the slack).
_INVERSE_REJECTED = 2.0
# Step fractions tried at each Newton iteration, best residual wins.
_INVERSE_BACKTRACK = scimba.xp.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125])
# How far outside the reference cell an iterate may sit (neighbours' points are).
_INVERSE_SLACK = 0.25


def _safe_newton_step(jac: Any, residual: Any) -> Any:
    """``J^-1 r``, or the regularised least-squares step where ``J`` is singular."""
    from scimba_jax.linear_approximation.meshes.mesh import solve_small

    newton = solve_small(jac, residual)  # closed form in 2D, 3D
    gram = jac.T @ jac
    eye = scimba.xp.eye(gram.shape[0], dtype=gram.dtype)
    lam = 1e-12 * scimba.xp.trace(gram) + scimba.xp.finfo(gram.dtype).tiny
    damped = solve_small(gram + lam * eye, jac.T @ residual)
    finite = scimba.xp.all(scimba.xp.isfinite(newton))
    return scimba.xp.where(finite, newton, damped)


# One identity for every mesh built without a mapping (treedef equality).
_IDENTITY = InvertibleFunction(lambda x: x, lambda y: y)


def stored_volume_geometry(mesh: Any, cell_idx: Any):
    """The stored ``(centre, jacobian)`` of ``F`` at a cell's Gauss points, or None.

    The volume storage's first-order model of the cell map; None when nothing
    is stored or the mesh never takes the unit-cell path.

    Args:
        mesh: The mesh being assembled on.
        cell_idx: The cell, traced or not.

    Returns:
        ``((n_quad, dim), (n_quad, dim, dim))`` in the order of
        `unit_cell_quad_points`, or None.
    """
    if unit_cell_quad_points(mesh) is None or not mesh.stores_volumes:
        return None
    return mesh._store_vol_centre[cell_idx], mesh._store_vol_jac[cell_idx]


def unit_cell_quad_points(mesh: Any):
    """The unit Gauss points, when the assembly is the one that must supply them.

    ``None`` for a mesh that inverts its cell map in closed form. Read from the
    explicit ``wants_unit_cell_points`` flag.

    Args:
        mesh: The mesh being assembled on.

    Returns:
        ``(n_quad, dim)`` in the same order as ``_local_weights_points``, or
        None.
    """
    if not getattr(mesh, "wants_unit_cell_points", False):
        return None
    return mesh.ref_quad.volumic_points


@functools.partial(scimba.jit, static_argnums=(1, 2))
def _mean_shape_functions(reference: scimba.xp.ndarray, order: int, dim: int):
    """Shape functions averaged over each row's points, ``(rows, n_nodes)``."""
    values = scimba.vmap(scimba.vmap(lambda y: _reference_lagrange(y, order, dim)))(
        reference
    )
    return scimba.xp.mean(values, axis=1)


class UnstructuredMesh(StorageModes, CellGroups, ScimbaPytree):
    """Quadrilateral (2D) or hexahedral (3D) cells given by their nodes, no grid.

    Args:
        nodes: Node coordinates, ``(n_nodes, dim)``.
        cells: Connectivity ``(n_cells, (order+1)**dim)`` in tensor order
            (node ``(i, j)`` at ``i*(order+1)+j``).
        ref_quad: Reference-cell quadrature.
        order: Geometric degree ``p``; 1 is a straight-edged quad.
        exact_hessian: Keep the quadratic term of the local inverse expansion,
            for second derivatives of a basis on a curved cell (strong-form
            residuals). Off by default (costly).
        storage: Geometry to pre-compute (see :class:`Mesh`).
        build_faces: Build the face table at construction; ``False`` gives a
            volume-only mesh.
        intrinsic_dim: Intrinsic dimension of the reference cell; defaults to
            the ambient dimension of ``nodes``.
        parametrisation: A map with ``forward(q) -> x`` from a parameter
            space to the physical one (a
            :class:`~scimba_jax.mapping.bsplines.BSplineSurface`, flux
            coordinates, a learned map), or ``None``. Given, a cell is the
            image of the Lagrange cell through its ``cell_parameters``:
            ``x = parametrisation(sum_j N_j(x_ref) Q_j)``, so every polynomial
            of degree ``order`` in the parameters is in the Q_k space.
        cell_parameters: ``(n_cells, (order+1)**dim, dim)``, the parameters of
            each cell's nodes, per cell so that a periodic parameter can be
            unwrapped cell by cell. Their images must be ``nodes[cells]``.
        locator: The point-location strategy of :meth:`locate` and
            :meth:`locate_pointwise` (``CellLocator``): ``"buckets"`` (the
            default: candidate cells per bucket, no walk, exact on thin
            curved cells and at poles) or one of the walks ``"greedy"`` /
            ``"rings"`` (cheaper, exact on simple meshes only).

    Raises:
        ValueError: If the per-cell node count does not match the declared
            ``order`` and dimension, or if ``cell_parameters`` is missing or
            does not map onto the nodes.

    Attributes:
        cell_nodes: ``(n_cells, (order+1)**dim, dim)`` coordinates per cell.
    """

    # No closed-form inverse: the assembly supplies the unit Gauss points.
    wants_unit_cell_points = True
    #: The cells carry the geometry: no closed-form inverse, ever.
    is_identity_mapping = False

    dim: int = 2

    #: Children whatever they hold (float `nodes` in numpy, maybe-learned `mapping`).
    nodes = dynamic()
    mapping = dynamic()
    #: Stored geometry: floats, declared so that the arity is fixed.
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

    #: Face tables, derived from the connectivity (aux_data).
    _scimba_static_caches = ("_scimba_faces",)
    _store_face_exp_centre = dynamic()
    _store_face_exp_jac = dynamic()
    _store_bnd_exp_centre = dynamic()
    _store_bnd_exp_jac = dynamic()
    #: Point-location tables except `counts`; `None` without faces.
    _locator_arrays = dynamic()

    def __init__(
        self,
        nodes: np.ndarray,
        cells: np.ndarray,
        ref_quad: UnitSquareQuad,
        order: int = 1,
        exact_hessian: bool = False,
        storage: bool | str | None = None,
        build_faces: bool = True,
        intrinsic_dim: int | None = None,
        parametrisation: Any = None,
        cell_parameters: Any = None,
        locator: str = "buckets",
    ):
        if locator not in ("greedy", "rings", "buckets"):
            raise ValueError(
                f"locator must be 'greedy', 'rings' or 'buckets', got {locator!r}"
            )
        self.locator_strategy = str(locator)
        nodes = np.asarray(nodes, dtype=float)
        cells = np.asarray(cells, dtype=int)
        # `dim` is the reference cell's dimension (smaller for a surface).
        ambient = int(nodes.shape[1])
        intrinsic = ambient if intrinsic_dim is None else int(intrinsic_dim)
        expected = (order + 1) ** intrinsic
        if cells.shape[1] != expected:
            raise ValueError(
                f"a degree-{order} cell of dimension {intrinsic} has {expected} "
                f"nodes, but the connectivity gives {cells.shape[1]} per cell."
            )

        self.dim = intrinsic
        self.ambient_dim = ambient
        self.order = int(order)
        self.exact_hessian = bool(exact_hessian)
        self.ref_quad = ref_quad
        # Topology: integers, in the aux_data (wrapped by the generic flatten).
        self.cells = cells
        self.nodes = nodes
        self.cell_nodes = scimba.xp.asarray(nodes[cells])  # (n_cells, n_nodes, dim)
        self.parametrisation = parametrisation
        self.cell_parameters = None
        if parametrisation is not None:
            self.cell_parameters = self._checked_parameters(cell_parameters)
        # The geometry is the cells' own map: the global mapping is the identity.
        self.mapping = Mapping(mappings=[_IDENTITY])
        # Without faces: volume terms only (faces read as empty arrays).
        self.faces_are_built = bool(build_faces)
        # Named boundary parts, empty until `label_boundary` names one.
        self.boundary_groups: dict[str, np.ndarray] = {}
        mode = normalise_storage(storage)
        if mode and not self.faces_are_built:
            # No faces: only the "volumes" mode remains meaningful.
            mode = "volumes" if mode in ("volumes", "all") else False
        self.storage = mode
        # Set every stored field first: the jitted pre-computation flattens self.
        self._clear_storage()
        self._locator_arrays = None
        self._locator_counts = None
        self._bucket_counts = None
        self._fill_face_storage()
        self._fill_volume_storage()
        self.fill_face_expansion()

        # After the faces (`cell_neighbours` reads them); no faces, no locator.
        if self.faces_are_built:
            tables = self._build_locator_tables()
            self._locator_counts = tables["counts"]
            self._bucket_counts = tables.get("bucket_counts")
            self._locator_arrays = {
                k: v for k, v in tables.items() if k not in ("counts", "bucket_counts")
            }

    # -- Derived, not stored --

    @property
    def n_cells_total(self) -> int:
        """Number of cells.

        Returns:
            The rows of ``cells``.
        """
        return int(self.cells.shape[0])

    @property
    def n_cells(self) -> np.ndarray:
        """The total number of cells, as a one-entry array.

        Returns:
            ``[n_cells_total]``.
        """
        return np.array([self.n_cells_total])

    @property
    def _locator_tables(self) -> dict | None:
        """The point-location tables, reassembled from their two halves."""
        if self._locator_arrays is None:
            return None
        tables = {**self._locator_arrays, "counts": self._locator_counts}
        bucket_counts = getattr(self, "_bucket_counts", None)  # older pickles
        if bucket_counts is not None:
            tables["bucket_counts"] = bucket_counts
        return tables

    @classmethod
    def from_macro_mesh(
        cls,
        macro_mesh: Any,
        ref_quad: UnitSquareQuad,
        exact_hessian: bool = False,
        storage: bool | str = True,
    ):
        """Build from a :class:`MacroMesh`, i.e. from a GMSH file.

        Args:
            macro_mesh: A MacroMesh, from ``macro_mesh_ogrid_disk``,
                ``macro_mesh_from_points`` or any other of its constructors.
            ref_quad: Reference-cell quadrature.
            exact_hessian: Passed to the constructor.
            storage: Passed to the constructor: what geometry is pre-computed.

        Returns:
            The same geometry, as an UnstructuredMesh.
        """
        return cls(
            nodes=macro_mesh.nodes,
            cells=macro_mesh.cells,
            ref_quad=ref_quad,
            order=macro_mesh.order,
            exact_hessian=exact_hessian,
            storage=storage,
        )

    @classmethod
    def from_gmsh(
        cls,
        path: Any,
        ref_quad: UnitSquareQuad,
        exact_hessian: bool = False,
        storage: bool | str | None = None,
    ):
        """Read a Gmsh ``.msh`` file (4.1 or 2.2, ASCII) of quads or hexahedra.

        Physical groups name the boundary sides (``boundary_groups``) and the
        regions (``cell_groups``); see :mod:`gmsh_io` for the details.

        Args:
            path: The ``.msh`` file.
            ref_quad: Reference-cell quadrature.
            exact_hessian: Passed to the constructor.
            storage: Passed to the constructor.

        Returns:
            The mesh.
        """
        from scimba_jax.linear_approximation.meshes.gmsh_io import read_gmsh

        return read_gmsh(path).unstructured_mesh(
            ref_quad, storage=storage, exact_hessian=exact_hessian
        )

    # ── Reference cell <-> physical cell ──────────────────────────────────

    def _shape_functions(self, x_ref: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Geometric shape functions at one reference point, shape (n_nodes,)."""
        return _reference_lagrange(x_ref, self.order, self.dim)

    def _cell_forward(self, cell_idx: int):
        """Reference cell -> physical, through the parametrisation if any."""
        if self.parametrisation is not None:
            index = scimba.xp.reshape(scimba.xp.asarray(cell_idx), ())
            parameters = self.cell_parameters[index]
            surface = self.parametrisation

            def forward(x_ref):
                q = _reference_lagrange(x_ref, self.order, self.dim) @ parameters
                return surface.forward(q)

            return forward
        nodes = self._nodes_of(cell_idx)

        def forward(x_ref):
            return _reference_lagrange(x_ref, self.order, self.dim) @ nodes

        return forward

    def _checked_parameters(self, cell_parameters: Any) -> scimba.xp.ndarray:
        """The cell parameters, once their images are checked to be the nodes."""
        if cell_parameters is None:
            raise ValueError("a parametrised mesh needs its cell_parameters.")
        parameters = np.asarray(cell_parameters, dtype=float)
        if parameters.shape[:2] != self.cells.shape:
            raise ValueError(
                f"cell_parameters has shape {parameters.shape}, the cells "
                f"{self.cells.shape}: one parameter point per cell node."
            )
        images = np.asarray(
            scimba.vmap(self.parametrisation.forward)(
                scimba.xp.asarray(parameters.reshape(-1, parameters.shape[-1]))
            )
        ).reshape(*self.cells.shape, -1)
        gap = np.max(np.abs(images - self.nodes[self.cells]))
        size = np.max(np.ptp(self.nodes, axis=0))
        if gap > 1e-8 * size:
            raise ValueError(
                f"the cell parameters map {gap:.1e} away from the nodes: "
                "parametrisation(cell_parameters) must be nodes[cells]."
            )
        return scimba.xp.asarray(parameters)

    def _nodes_of(self, cell_idx: int):
        """The nodes of one cell, whatever shape the index arrives in."""
        return self.cell_nodes[scimba.xp.reshape(scimba.xp.asarray(cell_idx), ())]

    def _unit_hypercube_to_cell(
        self, cell_idx: int, points: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Reference square to physical cell: ``sum_j N_j(x_ref) X_j``."""
        one = self._cell_forward(cell_idx)

        # Rank-preserving: one point in, one point out.
        if points.ndim == 1:
            return one(points)
        return scimba.vmap(one)(points)

    def local_inverse_expansion(
        self,
        cell_idx: int,
        x_hat: scimba.xp.ndarray,
        points: scimba.xp.ndarray,
        geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ) -> scimba.xp.ndarray:
        """The inverse map near a known preimage, as its truncated series.

        ``F^-1(y) = x_hat + J^-1 d - J^-1 B(J^-1 d, J^-1 d) / 2`` with
        ``d = y - F(x_hat)``; the quadratic term only with ``exact_hessian``.

        Args:
            cell_idx: Cell index; may be traced.
            x_hat: Known unit-cell point the expansion is centred on, ``(dim,)``.
            points: Physical points to invert, ``(..., dim)``, expected near
                ``F(x_hat)``.
            geom: ``(origin, jac)`` read from the volume storage; ignored with
                ``exact_hessian``.

        Returns:
            Unit-cell coordinates, same shape as ``points``.
        """
        geom = None if self.exact_hessian else geom
        return taylor_inverse(self, cell_idx, x_hat, points, geom, self.exact_hessian)

    def _cell_to_unit_hypercube(
        self, cell_idx: int, points: scimba.xp.ndarray, guess: Any = None
    ) -> scimba.xp.ndarray:
        """Physical cell back to the reference square, by Newton.

        From the nearest node (moved inside) or the straight cell's inverse
        (``guess``, a unit-cell point, if given), the closer to the point.
        """
        forward = self._cell_forward(cell_idx)
        nodes = self._nodes_of(cell_idx)

        side = self.order + 1
        if self.dim == 2:
            # Corners in `_bilinear_inverse` order: (0,0), (1,0), (1,1), (0,1).
            corners = scimba.xp.stack(
                [
                    nodes[0],
                    nodes[(side - 1) * side],
                    nodes[side * side - 1],
                    nodes[side - 1],
                ]
            )
            seed_of = lambda target: _bilinear_inverse(corners, target)  # noqa: E731
        else:
            # No closed form for a trilinear hex: affine map through the corners.
            matrix, offset = _affine_through_corners(nodes, side, self.dim)
            seed_of = lambda target: scimba.xp.linalg.solve(  # noqa: E731
                matrix, target - offset
            )

        diameter = scimba.lax.stop_gradient(
            scimba.xp.max(scimba.xp.linalg.norm(nodes - nodes[0], axis=-1))
        )
        # the nodes' unit-cell coordinates, the boundary ones half a step inside
        half = 0.5 / max(self.order, 1)
        axis = np.clip(np.linspace(0.0, 1.0, side), half, 1.0 - half)
        inner_nodes = scimba.xp.asarray(
            np.stack(np.meshgrid(*[axis] * self.dim, indexing="ij"), -1).reshape(
                -1, self.dim
            ),
            dtype=nodes.dtype,
        )

        def one(target):
            def step(x_ref, _):
                residual = forward(x_ref) - target
                jac = scimba.jacfwd(forward)(x_ref)
                delta = _safe_newton_step(jac, residual)
                # Backtracking line search over fixed candidates, then clamp.
                trials = scimba.xp.clip(
                    x_ref - _INVERSE_BACKTRACK[:, None] * delta,
                    -_INVERSE_SLACK,
                    1.0 + _INVERSE_SLACK,
                )
                errors = scimba.xp.linalg.norm(
                    scimba.vmap(forward)(trials) - target, axis=-1
                )
                errors = scimba.xp.where(
                    scimba.xp.isfinite(errors), errors, scimba.xp.inf
                )
                return trials[scimba.xp.argmin(errors)], None

            # Iterate without gradient, then one step that carries it (implicit
            # function theorem). Seeds clamped and NaN-guarded, best residual:
            # the straight cell's inverse is far off in a cell of a pole.
            fixed = scimba.lax.stop_gradient(target)
            first = scimba.lax.stop_gradient(seed_of(fixed)) if guess is None else guess
            first = scimba.xp.clip(first, 0.0, 1.0)
            first = scimba.xp.where(scimba.xp.isfinite(first), first, 0.5)
            nearest = scimba.xp.argmin(
                scimba.xp.sum((scimba.lax.stop_gradient(nodes) - fixed) ** 2, axis=-1)
            )
            seeds = [first, inner_nodes[nearest]]
            seeds = scimba.lax.stop_gradient(scimba.xp.stack(seeds))
            gaps = scimba.xp.linalg.norm(scimba.vmap(forward)(seeds) - fixed, axis=-1)
            seed = scimba.lax.stop_gradient(seeds[scimba.xp.argmin(gaps)])
            converged, _ = scimba.lax.scan(
                step, seed, None, length=_INVERSE_NEWTON_STEPS
            )
            converged = scimba.lax.stop_gradient(converged)
            jac = scimba.jacfwd(forward)(converged)
            last = converged - scimba.xp.linalg.solve(jac, forward(converged) - target)
            # On a collapsed edge (a pole) J is singular: keep the iterate.
            last = scimba.xp.where(scimba.xp.isfinite(last), last, converged)
            # Unconverged (a point far outside the cell): reject it, else the
            # iterate can land in [0, 1] and the point is wrongly accepted.
            residual = scimba.lax.stop_gradient(
                scimba.xp.linalg.norm(forward(converged) - target)
            )
            return scimba.xp.where(
                residual <= _INVERSE_RESIDUAL * diameter, last, _INVERSE_REJECTED
            )

        if points.ndim == 1:
            return one(points)
        return scimba.vmap(one)(points)

    # ── Quadrature ────────────────────────────────────────────────────────

    def _local_weights_points(self, cell_idx: int, ref_rule: Any | None = None):
        """Physical quadrature points of a cell, and their weights."""
        forward = self._cell_forward(cell_idx)

        reference_points, reference_weights = (
            (self.ref_quad.volumic_points, self.ref_quad.volumic_weights)
            if ref_rule is None
            else ref_rule
        )
        if self.stores_volumes and ref_rule is None:
            return self._store_vol_wts[cell_idx], self._store_vol_centre[cell_idx]
        else:
            points = scimba.vmap(forward)(reference_points)
            jacobians = scimba.vmap(scimba.jacfwd(forward))(reference_points)
        weights = scimba.xp.abs(scimba.xp.linalg.det(jacobians)) * reference_weights
        return weights, points

    # ── Faces ─────────────────────────────────────────────────────────────

    def _faces(self) -> dict:
        """The face tables, derived from the connectivity and cached."""
        cached = self.__dict__.get("_scimba_faces")
        if cached is None:
            cached = self._build_faces() if self.faces_are_built else self._no_faces()
            self.__dict__["_scimba_faces"] = cached
        return cached

    def _no_faces(self) -> dict:
        """Empty face tables: the ``build_faces=False`` mesh."""
        tangential = max(self.dim - 1, 0)
        return {
            "faces_left": np.zeros(0, dtype=int),
            "faces_right": np.zeros(0, dtype=int),
            "faces_left_edge": np.zeros(0, dtype=int),
            "faces_right_edge": np.zeros(0, dtype=int),
            "faces_right_perm": np.zeros((0, tangential), dtype=int),
            "faces_right_flip": np.zeros((0, tangential), dtype=bool),
            "n_faces": 0,
            "internal_faces_idx": np.zeros(0, dtype=np.intp),
            "external_faces_idx": np.zeros(0, dtype=np.intp),
        }

    def _build_faces(self) -> dict:
        """List the faces once, from the connectivity alone, in any dimension."""
        cells = self.cells
        side, dim, n_cells = self.order + 1, self.dim, self.cells.shape[0]
        grid = cells.reshape((n_cells,) + (side,) * dim)
        n_face_nodes = side ** (dim - 1)
        corners = _corner_positions(side, dim - 1)

        keys, owners, face_ids, node_slices = [], [], [], []
        for axis in range(dim):
            for far, position in enumerate((0, -1)):
                # A slice keeps the other axes ascending (the tangential order).
                on_face = np.take(grid, position, axis=1 + axis)
                on_face = on_face.reshape(n_cells, n_face_nodes)
                keys.append(np.sort(on_face[:, corners], axis=1))
                node_slices.append(on_face)
                owners.append(np.arange(n_cells))
                face_ids.append(np.full(n_cells, 2 * axis + far))
        keys = np.concatenate(keys)
        owners = np.concatenate(owners)
        face_ids = np.concatenate(face_ids)
        node_slices = np.concatenate(node_slices)
        # A collapsed face (a polar cap's side at its pole, corners merged)
        # has no measure: neither interior nor boundary, it is left out.
        proper = np.all(np.diff(keys, axis=1) != 0, axis=1)
        if not np.all(proper):
            keys, owners = keys[proper], owners[proper]
            face_ids, node_slices = face_ids[proper], node_slices[proper]

        single, first, second = pair_sides(
            keys, "a face is shared by {} cells: the mesh is not conforming."
        )
        # left = first occurrence, right = the next one; faces in key order
        lefts = np.concatenate([single, first])
        rights = np.concatenate([np.full(single.shape, -1), second])
        order = np.lexsort(keys[lefts].T[::-1])
        lefts, rights = lefts[order], rights[order]
        n_faces = lefts.shape[0]
        inner = rights >= 0
        left, left_face = owners[lefts], face_ids[lefts]
        right = np.where(inner, owners[rights], -1)
        right_face = np.where(inner, face_ids[rights], 0)
        left_nodes = node_slices[lefts]
        right_nodes = np.where(inner[:, None], node_slices[rights], 0)

        external = np.where(right < 0)[0]
        perm, flip = self._match_face_orientations(left_nodes, right_nodes, external)
        return {
            "faces_left": left,
            "faces_right": right,
            "faces_left_edge": left_face,
            "faces_right_edge": right_face,
            "faces_right_perm": perm,
            "faces_right_flip": flip,
            "n_faces": n_faces,
            "internal_faces_idx": np.where(right >= 0)[0],
            "external_faces_idx": external,
        }

    def _match_face_orientations(
        self, left_nodes: np.ndarray, right_nodes: np.ndarray, external: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """How the right cell parametrises the shared face, relative to the left."""
        matched = np.zeros(left_nodes.shape[0], dtype=bool)
        matched[external] = True
        perm, flip, matched = match_symmetries(
            left_nodes, right_nodes, self.order + 1, self.dim - 1, matched
        )
        if not matched.all():
            raise ValueError(
                f"{int((~matched).sum())} interior faces have no orientation "
                "matching their two cells' node lists: the mesh is not "
                "conforming, or its cells are not in tensor node order."
            )

        return perm, flip

    faces_left = property(
        lambda self: self._faces()["faces_left"],
        doc="Left cell of each face.",
    )
    faces_right = property(
        lambda self: self._faces()["faces_right"],
        doc="Right cell of each face, ``-1`` on the boundary.",
    )
    faces_left_edge = property(
        lambda self: self._faces()["faces_left_edge"],
        doc="Which local face of its left cell each face is.",
    )
    faces_right_edge = property(
        lambda self: self._faces()["faces_right_edge"],
        doc="Which local face of its right cell each face is.",
    )
    faces_right_perm = property(
        lambda self: self._faces()["faces_right_perm"],
        doc="Tangential axis permutation of the right cell (see "
        "``_match_face_orientations``).",
    )
    faces_right_flip = property(
        lambda self: self._faces()["faces_right_flip"],
        doc="Tangential axis flips of the right cell.",
    )
    n_faces = property(lambda self: self._faces()["n_faces"], doc="Number of faces.")
    internal_faces_idx = property(
        lambda self: self._faces()["internal_faces_idx"],
        doc="Faces shared by two cells.",
    )
    external_faces_idx = property(
        lambda self: self._faces()["external_faces_idx"],
        doc="Faces on the boundary.",
    )

    @property
    def faces_right_reversed(self):
        """The 2D bit: does the right cell walk the shared edge backwards.

        Equal to ``faces_right_flip[:, 0]``; refused in other dimensions.

        Raises:
            AttributeError: If the mesh is not two-dimensional, where a single
                bit cannot describe the shared face.
        """
        if self.dim != 2:
            raise AttributeError(
                "faces_right_reversed is the two-dimensional special case of "
                "faces_right_perm/faces_right_flip; in dimension "
                f"{self.dim} a shared face has {self.dim - 1} tangential axes "
                "and a single bit cannot describe how they correspond."
            )
        return self.faces_right_flip[:, 0]

    def face_neighbors_numpy(
        self, faces_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Neighbour cells of each face, host-side.

        Args:
            faces_idx: Flat face indices.

        Returns:
            ``(left, right)``; ``right`` is ``-1`` on a boundary face.
        """
        faces_idx = np.asarray(faces_idx)
        return self.faces_left[faces_idx], self.faces_right[faces_idx]

    def _face_fidx_to_neighbors_fidx(self, faces_idx: Any):
        """Traceable counterpart of ``face_neighbors_numpy``."""
        faces_idx = scimba.xp.asarray(faces_idx)
        return (
            scimba.xp.asarray(self.faces_left)[faces_idx],
            scimba.xp.asarray(self.faces_right)[faces_idx],
        )

    @property
    def _store_int_nb(self) -> tuple | None:
        """``(left, right)`` cells of each interior face, when faces are stored."""
        if not self.stores_faces:
            return None
        return self.face_neighbors_numpy(self.internal_faces_idx)

    @property
    def _store_ext_nb(self) -> tuple | None:
        """``(left, right)`` cells of each boundary face, when faces are stored."""
        if not self.stores_faces:
            return None
        return self.face_neighbors_numpy(self.external_faces_idx)

    def _wants_face_expansion(self) -> bool:
        """Faces stored and built, and ``wants_face_expansion``."""
        wants_expansion = getattr(self, "wants_face_expansion", True)
        return self.stores_faces and self.faces_are_built and wants_expansion

    def _refill_storage(self) -> None:
        """See :meth:`StorageModes._refill_storage`."""
        self._clear_storage()
        self._fill_face_storage()
        self._fill_volume_storage()
        self.fill_face_expansion()

    def face_unit_cell_points(self, face_idx: int, side: str) -> scimba.xp.ndarray:
        """Unit-cell coordinates of a face's quadrature points, for one side.

        The left side is the plain parametrisation; the right one is permuted
        and flipped (from ``_build_faces``). ``"interior"`` is ``"left"``: a
        boundary face's owner is always its left cell here.

        Args:
            face_idx: Flat face index.
            side: ``"left"``, ``"right"`` or ``"interior"``.

        Raises:
            ValueError: On an unknown ``side``.

        Returns:
            ``(n_gauss, dim)``, aligned with ``_local_weights_points_interface``.
        """
        left_face = scimba.xp.asarray(self.faces_left_edge)[face_idx]
        tangential = self._face_tangential_points(left_face)
        if side in ("left", "interior"):
            return self._face_reference_points(left_face, tangential)
        if side != "right":
            raise ValueError(
                f"side must be 'left', 'right' or 'interior', got {side!r}"
            )
        face = scimba.xp.asarray(self.faces_right_edge)[face_idx]
        permutation = scimba.xp.asarray(self.faces_right_perm)[face_idx]
        flips = scimba.xp.asarray(self.faces_right_flip)[face_idx]
        # Permute the tangential axes, then reflect the opposite ones.
        reordered = scimba.xp.take(tangential, permutation, axis=-1)
        return self._face_reference_points(
            face, scimba.xp.where(flips, 1.0 - reordered, reordered)
        )

    def _face_tangential_points(self, face_id: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Quadrature parameters on a face of type ``face_id``, ``(n_gauss, dim-1)``."""
        points = np.asarray(self.ref_quad.surfacic_points)
        tangential = np.stack(
            [np.delete(points[f], f // 2, axis=1) for f in range(points.shape[0])]
        )
        return scimba.xp.asarray(tangential)[face_id]

    def _face_weights(self, face_id: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Reference weights of a face of type ``face_id``, ``(n_gauss,)``."""
        return scimba.xp.asarray(self.ref_quad.surfacic_weights)[face_id]

    def _face_reference_points(
        self, face_id: scimba.xp.ndarray, tangential: scimba.xp.ndarray
    ):
        """Face parameters to unit-cube points, ``(..., dim-1) -> (..., dim)``."""
        dim = self.dim
        fixed = (
            scimba.xp.zeros(tangential.shape[:-1]),
            scimba.xp.ones(tangential.shape[:-1]),
        )

        def embedding(axis, far):
            def build():
                columns, tangential_axis = [], 0
                for direction in range(dim):
                    if direction == axis:
                        columns.append(fixed[far])
                    else:
                        columns.append(tangential[..., tangential_axis])
                        tangential_axis += 1
                return scimba.xp.stack(columns, -1)

            return build

        branches = [embedding(axis, far) for axis in range(dim) for far in (0, 1)]
        return scimba.lax.switch(face_id, branches)

    def label_boundary(self, name: str, predicate: Callable | Any) -> np.ndarray:
        """Name the boundary faces whose midpoint satisfies ``predicate``.

        E.g. ``mesh.label_boundary("airfoil", lambda x: norm(x, axis=-1) < 2)``,
        or ``mesh.label_boundary("inlet", face_indices)`` (as ``label_cells``).
        Host-side; the group is static topology in the ``aux_data``.

        Args:
            name: The group name, as boundary conditions will refer to it.
            predicate: ``(n, dim) -> (n,) bool`` on face midpoints, or the
                indices of boundary faces.

        Returns:
            The face indices of the group (also stored in ``boundary_groups``).

        Raises:
            ValueError: If no boundary face is selected, or if given indices
                are not boundary faces.
        """
        faces = self.external_faces_idx
        if not callable(predicate):
            selected = np.unique(np.asarray(predicate, dtype=np.intp))
            if selected.shape[0] == 0:
                raise ValueError(f"label_boundary({name!r}): no boundary face selected")
            if not np.isin(selected, faces).all():
                raise ValueError(
                    f"label_boundary({name!r}): some indices are not boundary faces"
                )
            self.boundary_groups = {**self.boundary_groups, name: selected}
            return self.boundary_groups[name]
        # A face midpoint is linear in its cell's nodes: one weight row per
        # face type (2 dim of them), then numpy.
        tangential = np.asarray(self.ref_quad.surfacic_points)[0][:, 1:]
        reference = np.stack(
            [
                np.insert(tangential, axis, float(far), axis=1)
                for axis in range(self.dim)
                for far in (0, 1)
            ]
        )
        weights = np.asarray(
            _mean_shape_functions(scimba.xp.asarray(reference), self.order, self.dim)
        )
        left = np.asarray(self.faces_left)[faces]
        edge = np.asarray(self.faces_left_edge)[faces]
        midpoints = np.einsum("fn,fnd->fd", weights[edge], self.nodes[self.cells[left]])
        selected = faces[np.asarray(predicate(midpoints), dtype=bool)]
        if selected.shape[0] == 0:
            raise ValueError(f"label_boundary({name!r}): no boundary face selected")
        # A new dict, never an update: the assignment drops the value key.
        self.boundary_groups = {**self.boundary_groups, name: selected.astype(np.intp)}
        return self.boundary_groups[name]

    def _local_weights_points_interface(self, face_idx: int):
        """Quadrature of one face, seen from its left cell."""
        left = scimba.xp.asarray(self.faces_left)[face_idx]
        edge = scimba.xp.asarray(self.faces_left_edge)[face_idx]
        forward = self._cell_forward(left)

        weights_1d = self._face_weights(edge)
        reference = self._face_reference_points(
            edge, self._face_tangential_points(edge)
        )

        points = scimba.vmap(forward)(reference)
        jacobians = scimba.vmap(scimba.jacfwd(forward))(reference)
        normal_ref = _reference_normal(edge, self.dim)
        det = scimba.xp.abs(scimba.xp.linalg.det(jacobians))
        # Point by point: a stacked solve against one vector is ambiguous.
        nanson = scimba.vmap(lambda jac: scimba.xp.linalg.solve(jac.T, normal_ref))(
            jacobians
        )
        return det * scimba.xp.linalg.norm(nanson, axis=-1) * weights_1d, points

    def _local_unit_normals_interface(self, face_idx: int):
        """Outward unit normals of the left cell, at the face quadrature points."""
        left = scimba.xp.asarray(self.faces_left)[face_idx]
        edge = scimba.xp.asarray(self.faces_left_edge)[face_idx]
        forward = self._cell_forward(left)

        reference = self._face_reference_points(
            edge, self._face_tangential_points(edge)
        )
        jacobians = scimba.vmap(scimba.jacfwd(forward))(reference)
        normal_ref = scimba.xp.asarray(_reference_normal(edge, self.dim))
        nanson = scimba.vmap(lambda jac: scimba.xp.linalg.solve(jac.T, normal_ref))(
            jacobians
        )
        return nanson / scimba.xp.linalg.norm(nanson, axis=-1, keepdims=True)

    # ── Geometry the bases ask for ────────────────────────────────────────

    def cell_centroid(self, cell_idx: int) -> scimba.xp.ndarray:
        """Image of the reference centre (not the average of the nodes).

        The origin of the bases' cell-local coordinates.

        Args:
            cell_idx: Cell index; may be traced.

        Returns:
            The physical centre of the cell, ``(dim,)``.
        """
        stored = getattr(self, "_store_centroid", None)
        if stored is not None:
            return stored[cell_idx]
        return self._unit_hypercube_to_cell(
            cell_idx, scimba.xp.full((1, self.dim), 0.5)
        )[0]

    def cell_extent(self, cell_idx: int) -> scimba.xp.ndarray:
        """Physical size along each direction, from the Jacobian at the centre.

        Row norms of the Jacobian, as on the Cartesian mesh.

        Args:
            cell_idx: Cell index; may be traced.

        Returns:
            The physical extent of the cell along each direction, ``(dim,)``.
        """
        forward = self._cell_forward(cell_idx)

        jac = scimba.jacfwd(forward)(scimba.xp.full((self.dim,), 0.5))
        return scimba.xp.linalg.norm(jac, axis=-1)

    def locate(
        self, points: scimba.xp.ndarray, strategy: str | None = None, **kwargs: Any
    ):
        """Which cell holds each point, and its preimage, by guided search.

        Ranks cells by their straight-sided approximation and inverts the map
        once, on the winner (see ``point_location``).

        Args:
            points: Physical points, ``(dim,)`` or ``(n, dim)``.
            strategy: ``"greedy"``, ``"rings"`` or ``"buckets"``; the mesh's
                ``locator`` if None.
            **kwargs: Passed to the locator (``max_steps``, ``tol``).

        Returns:
            ``(cells, x_hat, ok)``; a rejected point is repaired or reported.
        """
        from scimba_jax.linear_approximation.meshes.point_location import CellLocator

        if strategy is None and not kwargs and is_concrete(self, points):
            # One compiled program per mesh structure and batch shape (NOTES).
            return _locate_compiled(self, scimba.xp.asarray(points))
        strategy = self._locator_strategy() if strategy is None else strategy

        # Cached outside the pytree; the tables come from `_locator_tables`.
        locator = self.__dict__.get("_scimba_locator")
        if locator is None or locator.strategy != strategy:
            locator = CellLocator(
                self, strategy=strategy, tables=self._locator_tables, **kwargs
            )
            self._scimba_locator = locator
        return locator.locate(points)

    def locate_pointwise(self, point: scimba.xp.ndarray, **kwargs: Any):
        """One point, branch-free (see ``CellLocator.locate_pointwise``).

        Args:
            point: Physical point, ``(dim,)``.
            **kwargs: Passed to the locator (``max_steps``, ``tol``).

        Returns:
            The cell index and unit-cell coordinates of the point.
        """
        from scimba_jax.linear_approximation.meshes.point_location import CellLocator

        locator = self.__dict__.get("_scimba_locator")
        if locator is None or locator.strategy != self._locator_strategy():
            locator = CellLocator(
                self, strategy=self._locator_strategy(), tables=self._locator_tables
            )
            self._scimba_locator = locator
        return locator.locate_pointwise(point, **kwargs)

    def find_cell_index(self, points: scimba.xp.ndarray):
        """Which cell contains each point, through :meth:`locate`.

        Args:
            points: Physical points, ``(n, dim)``.

        Returns:
            ``(points, indices)``, mirroring :meth:`Mesh.find_cell_index`.

        Raises:
            ValueError: On a mesh built without faces (no locator).
        """
        if self._locator_tables is None:
            raise ValueError(
                "point location needs the cell adjacency of the faces: build "
                "the mesh with build_faces=True"
            )
        points = scimba.xp.asarray(points)
        # A one-point batch is squeezed, as in `Mesh.find_cell_index`.
        if points.ndim == 2 and points.shape[0] == 1:
            points = points[0]
        return points, self.locate(points)[0]

    def _locator_strategy(self) -> str:
        """The mesh's point-location strategy (``"buckets"`` for older pickles)."""
        return getattr(self, "locator_strategy", "buckets")

    def _build_locator_tables(self):
        """Compute the point-location tables once, at construction."""
        from scimba_jax.linear_approximation.meshes.point_location import (
            locator_tables,
        )

        return locator_tables(self, buckets=self._locator_strategy() == "buckets")


def _reference_lagrange(
    x_ref: scimba.xp.ndarray, order: int, dim: int
) -> scimba.xp.ndarray:
    """Tensor Lagrange shape functions on the reference square, ``(n_nodes,)``."""
    return local_lagrange_basis(
        x_ref, 0, _UNIT_REFERENCE_MESH[dim], order=order, out_dim=1
    )[:, 0]


class _ReferenceCell:
    """The unit square as a one-cell mesh, so the basis can be evaluated on it.

    Both maps are the identity.

    Args:
        dim: Reference-cell dimension.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.mapping = self

    def local_inverse_mapping(self, y):
        return y

    def local_mapping(self, x):
        return x

    def _cell_to_unit_hypercube(self, cell_idx, points):
        return points


class _ReferenceCells(dict):
    """The unit cell of any dimension, built on demand once each and kept."""

    def __missing__(self, dim):
        cell = _ReferenceCell(dim)
        self[dim] = cell
        return cell


_UNIT_REFERENCE_MESH = _ReferenceCells()


def _reference_normal(face_id: Any, dim: int = 2) -> scimba.xp.ndarray:
    """Outward unit normal of local face ``2*axis + far``, on the unit cube."""
    normals = []
    for axis in range(dim):
        for sign in (-1.0, 1.0):
            normal = np.zeros(dim)
            normal[axis] = sign
            normals.append(scimba.xp.asarray(normal))
    return scimba.lax.switch(face_id, [lambda n=n: n for n in normals])


def _affine_through_corners(nodes: scimba.xp.ndarray, side: int, dim: int):
    """Least-squares affine fit of a cell map, from its ``2**dim`` corners."""
    positions = _corner_positions(side, dim)
    reference = np.stack(
        np.meshgrid(*([np.array([0.0, 1.0])] * dim), indexing="ij"), -1
    ).reshape(-1, dim)
    design = np.concatenate([reference, np.ones((reference.shape[0], 1))], axis=1)
    coefficients = (
        scimba.xp.asarray(np.linalg.pinv(design)) @ nodes[scimba.xp.asarray(positions)]
    )
    return coefficients[:dim].T, coefficients[dim]


def _corner_positions(side: int, tangential_dim: int) -> np.ndarray:
    """Flat positions of the corners of a tensor grid ``(side,) * tangential_dim``."""
    if tangential_dim == 0:
        return np.zeros(1, dtype=int)
    grids = np.meshgrid(*([np.array([0, side - 1])] * tangential_dim), indexing="ij")
    multi_index = tuple(g.reshape(-1) for g in grids)
    return np.ravel_multi_index(multi_index, (side,) * tangential_dim)


def _face_symmetries(tangential_dim: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The symmetries of a ``tangential_dim``-cube, as (permutation, flips)."""
    axes = tuple(range(tangential_dim))
    for permutation in itertools.permutations(axes):
        for flips in itertools.product((False, True), repeat=tangential_dim):
            yield np.array(permutation, dtype=int), np.array(flips, dtype=bool)


def _symmetry_gather(
    side: int, tangential_dim: int, permutation: np.ndarray, flips: np.ndarray
) -> np.ndarray:
    """Flat gather ``g`` with ``right[g[p]] == left[p]`` under this symmetry."""
    if tangential_dim == 0:
        return np.zeros(1, dtype=int)
    shape = (side,) * tangential_dim
    gather = np.empty(side**tangential_dim, dtype=int)
    for flat, index in enumerate(np.ndindex(*shape)):
        image = tuple(
            side - 1 - index[permutation[k]] if flips[k] else index[permutation[k]]
            for k in range(tangential_dim)
        )
        gather[flat] = int(np.ravel_multi_index(image, shape))
    return gather


def match_symmetries(
    left_nodes: np.ndarray,
    right_nodes: np.ndarray,
    side: int,
    tangential_dim: int,
    matched: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How each right entity parametrises the left one, read on their node lists.

    The convention of ``faces_right_perm`` / ``faces_right_flip``: right axis
    ``k`` is the left axis ``perm[k]``, reversed if ``flip[k]``.

    Args:
        left_nodes: ``(n, side^tangential_dim)`` node ids, tangential C order.
        right_nodes: Same, as the other side lists them.
        side: Nodes per tangential direction (2 for corners only).
        tangential_dim: Dimension of the entity (1 for an edge, 2 for a face).
        matched: Rows to skip (already decided), or ``None``.

    Returns:
        ``(perm, flip, matched)``; rows skipped or matching no symmetry keep
        zeros (the former face-table layout) and ``matched`` says which.
    """
    n = left_nodes.shape[0]
    perm = np.zeros((n, tangential_dim), dtype=int)
    flip = np.zeros((n, tangential_dim), dtype=bool)
    matched = np.zeros(n, dtype=bool) if matched is None else matched.copy()
    for candidate_perm, candidate_flip in _face_symmetries(tangential_dim):
        gather = _symmetry_gather(side, tangential_dim, candidate_perm, candidate_flip)
        agrees = np.all(right_nodes[:, gather] == left_nodes, axis=1) & ~matched
        perm[agrees] = candidate_perm
        flip[agrees] = candidate_flip
        matched |= agrees
    return perm, flip, matched


# ── Lattice topology, in any dimension ────────────────────────────────────


@functools.lru_cache(maxsize=None)
def lattice_entities(dim: int, k: int) -> tuple:
    """The ``(k+1)^dim`` lattice nodes of a cell, grouped by the entity they lie on.

    An entity is a face of the reference cube (vertex, edge, face, ..., the cell
    itself). A node sits on the entity spanned by its free axes (those strictly
    inside ``0 .. k``), its other axes fixing which one.

    Args:
        dim: Cell dimension.
        k: Lattice degree (``k + 1`` nodes per axis).

    Returns:
        One ``(entity_dim, local, corner_slots, weights)`` per entity: the flat
        local indices of its nodes (tensor order), the cell corners spanning it
        (flat corner index, first axis slowest), and the integer multilinear
        weight of each corner at each node, ``(n_nodes, 2**entity_dim)``.
    """
    multi = lagrange.multi_indices(k, dim)
    # Per axis: 0 at the low end, 1 at the high end, 2 strictly inside.
    pattern = np.where(multi == 0, 0, np.where(multi == k, 1, 2))
    groups = []
    for key in sorted({tuple(p) for p in pattern}):
        local = np.flatnonzero(np.all(pattern == np.array(key), axis=1))
        free = [a for a in range(dim) if key[a] == 2]
        slots, weights = [], []
        for bits in itertools.product((0, 1), repeat=len(free)):
            corner = [key[a] if key[a] < 2 else 0 for a in range(dim)]
            for axis, bit in zip(free, bits):
                corner[axis] = bit
            slots.append(int(np.ravel_multi_index(corner, (2,) * dim)))
            weight = np.ones(local.shape[0], dtype=np.int64)
            for axis, bit in zip(free, bits):
                weight *= multi[local, axis] if bit else k - multi[local, axis]
            weights.append(weight)
        groups.append(
            (len(free), local, np.array(slots, dtype=int), np.stack(weights, axis=1))
        )
    return tuple(groups)


def number_lattice_nodes(
    corners: np.ndarray, dim: int, k: int
) -> tuple[np.ndarray, int, np.ndarray]:
    """Global numbers for every cell's ``(k+1)^dim`` lattice nodes, shared on contact.

    Two cells sharing a vertex, an edge or a face share the nodes on it. A node
    is identified by its entity's corners (global ids) and its multilinear
    weights on them, sorted by corner id.

    Numbering: used vertices (by vertex id), then the nodes of edges, faces, ...
    (by key), then each cell's interior nodes (cell after cell, local order).

    Args:
        corners: ``(n_cells, 2**dim)`` global vertex ids, flat corner index with
            the first axis slowest.
        dim: Cell dimension.
        k: Lattice degree.

    Returns:
        ``(table, n_total, owner)``: ``(n_cells, (k+1)^dim)`` global numbers in
        local tensor order, their count, and one ``(cell, local)`` per global
        number, ``(n_total, 2)``.
    """
    corners = np.asarray(corners, dtype=np.int64)
    n_cells = corners.shape[0]
    n_local = (k + 1) ** dim
    table = np.empty((n_cells, n_local), dtype=np.int64)
    used, vertex = np.unique(corners, return_inverse=True)
    vertex = vertex.reshape(corners.shape)
    offset = int(used.shape[0])
    cell_ids = np.arange(n_cells)

    groups = lattice_entities(dim, k)
    for entity_dim in range(dim + 1):
        members = [g for g in groups if g[0] == entity_dim]
        if not members:
            continue
        if entity_dim == 0:
            for _, local, slots, _ in members:
                table[:, local] = vertex[:, slots]
            continue
        if entity_dim == dim:
            # The cell itself: nobody shares these, numbered cell by cell.
            (_, local, _, _) = members[0]
            table[:, local] = (
                offset + cell_ids[:, None] * local.shape[0] + np.arange(local.shape[0])
            )
            offset += n_cells * local.shape[0]
            continue
        # Each member is one entity of the cell: number the entities by their
        # sorted corners, then a node by (entity, its weights on those corners).
        entity_rows, codes = [], []
        radix = k**entity_dim + 1
        for _, local, slots, weights in members:
            ids = vertex[:, slots]  # (n_cells, 2**e)
            order = np.argsort(ids, axis=1)
            entity_rows.append(np.take_along_axis(ids, order, axis=1))
            # The weights follow their corner: (n_cells, n_nodes, 2**e).
            sorted_weights = weights[
                np.arange(local.shape[0])[None, :, None], order[:, None, :]
            ]
            codes.append(sorted_weights @ radix ** np.arange(order.shape[1]))
        entity = dedupe_rows(np.concatenate(entity_rows)).reshape(len(members), -1)
        n_codes = radix ** (2**entity_dim)
        node_keys = np.concatenate(
            [
                (entity[m][:, None] * n_codes + codes[m]).ravel()
                for m in range(len(members))
            ]
        )
        _, inverse = np.unique(node_keys, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        start = 0
        for (_, local, _, _), code in zip(members, codes):
            count = code.shape[1]
            block = inverse[start : start + n_cells * count].reshape(n_cells, count)
            table[:, local] = offset + block
            start += n_cells * count
        offset += int(inverse.max()) + 1 if inverse.size else 0

    owner = np.empty((offset, 2), dtype=np.int64)
    owner[table.ravel(), 0] = np.repeat(cell_ids, n_local)
    owner[table.ravel(), 1] = np.tile(np.arange(n_local), n_cells)
    return table, offset, owner


def dedupe_rows(rows: np.ndarray) -> np.ndarray:
    """Number the distinct rows of an integer table, equal rows sharing a number.

    Column by column, each step a 1-D ``np.unique`` of ``previous * span + next``
    (exact, no overflow: ``previous`` is a rank).

    Args:
        rows: ``(n, c)`` non-negative integers.

    Returns:
        ``(n,)`` numbers in ``0 .. n_distinct - 1``.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if rows.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    _, ids = np.unique(rows[:, 0], return_inverse=True)
    for column in range(1, rows.shape[1]):
        span = int(rows[:, column].max()) + 1
        _, ids = np.unique(ids.ravel() * span + rows[:, column], return_inverse=True)
    return np.asarray(ids).ravel()


def cell_corners(cells: np.ndarray, order: int, dim: int) -> np.ndarray:
    """The ``2**dim`` corner nodes of each cell, flat corner index, first axis slowest.

    Args:
        cells: ``(n_cells, (order+1)^dim)`` connectivity, tensor order.
        order: Geometric degree.
        dim: Cell dimension.

    Returns:
        ``(n_cells, 2**dim)`` node ids.
    """
    return np.asarray(cells)[:, _corner_positions(order + 1, dim)]


@functools.lru_cache(maxsize=None)
def face_lattice(dim: int, k: int) -> np.ndarray:
    """Local lattice nodes on each local face ``2 * axis + far``.

    Args:
        dim: Cell dimension.
        k: Lattice degree.

    Returns:
        ``(2 * dim, (k+1)^(dim-1))`` flat local indices, tangential axes
        ascending (the order of a node slice in ``_build_faces``).
    """
    grid = np.arange((k + 1) ** dim).reshape((k + 1,) * dim)
    return np.stack(
        [
            np.take(grid, position, axis=axis).reshape(-1)
            for axis in range(dim)
            for position in (0, -1)
        ]
    )


def face_corner_lattice(dim: int, order: int) -> np.ndarray:
    """Local corner nodes of each local face ``2 * axis + far``.

    Args:
        dim: Cell dimension.
        order: Lattice degree.

    Returns:
        ``(2 * dim, 2**(dim-1))`` flat local indices, tangential axes ascending.
    """
    return face_lattice(dim, order)[:, _corner_positions(order + 1, dim - 1)]


def boundary_cell_faces(
    cells: np.ndarray, order: int, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """The boundary faces of a connectivity: ``(cell, local face)`` seen once.

    From the cells alone, so it also serves a mesh built without its face table.

    Args:
        cells: ``(n_cells, (order+1)^dim)`` connectivity, tensor order.
        order: Geometric degree.
        dim: Cell dimension.

    Returns:
        ``(cells, local_faces)`` of the faces owned by a single cell.
    """
    cells = np.asarray(cells)
    n_cells = cells.shape[0]
    keys = np.sort(cells[:, face_corner_lattice(dim, order)], axis=2)
    keys = keys.reshape(n_cells * 2 * dim, -1)
    _, index, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    # a collapsed face (one node: a pole) is no boundary face
    proper = keys[index, 0] != keys[index, -1]
    single = np.sort(index[(counts == 1) & proper])
    return single // (2 * dim), single % (2 * dim)


def _locate_of(mesh: UnstructuredMesh, points: Any) -> tuple:
    """``mesh.locate(points)`` with the mesh's strategy, one function for ``jit``."""
    return mesh.locate(points)


#: Eager point location as one compiled program (see the meshes NOTES).
_locate_compiled = concrete_jit(_locate_of)
