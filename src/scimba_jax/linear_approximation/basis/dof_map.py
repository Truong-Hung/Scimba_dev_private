"""Gluing local basis DOFs into global DOFs on a mesh.

A DofMap decides how one cell's DOFs are shared between cells (glued for
``VariablesFE``, per cell for ``VariablesDG``). A global DOF is a linear form
on the field, so the map also supplies strong boundary data. Built once.
"""

import functools
import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.linear_approximation.basis.general_bases import GeneralBasis
from scimba_jax.linear_approximation.meshes.mesh import side_to_axis
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    _face_symmetries,
    boundary_cell_faces,
    cell_corners,
    dedupe_rows,
    face_corner_lattice,
    face_lattice,
    match_symmetries,
    number_lattice_nodes,
)
from scimba_jax.mapping.mapping import mapped_points
from scimba_jax.utils.padded_batch import concrete_eval
from scimba_jax.utils.scimba_pytree import _HashableArray
from scimba_jax.utils.tensor_product import row_kron_all


@dataclass(frozen=True)
class DofLayout:
    """How many DOFs an element attaches to each entity of one cell.

    Needed when a count cannot identify the element (RT_k: ``k+1`` per face
    plus ``2k(k+1)`` interior). Counts are resolved for the mesh dimension.

    Attributes:
        per_vertex: DOFs attached to each vertex of the cell.
        per_face: DOFs attached to each face (an edge, in 2D).
        per_cell: DOFs interior to the cell, shared with nobody.
        per_edge: DOFs attached to each edge of a 3D cell (Nédélec). In 2D the
            edges are the faces: use ``per_face``; ``per_edge`` must stay 0.
    """

    per_vertex: int = 0
    per_face: int = 0
    per_cell: int = 0
    per_edge: int = 0

    def nb_local_dofs(self, dim: int) -> int:
        """Total DOFs on one hypercube cell of dimension ``dim``.

        Args:
            dim: Spatial dimension; a hypercube then has ``2**dim`` vertices,
                ``2*dim`` faces and, in 3D, ``12`` edges that are not faces.

        Returns:
            The count the basis must declare as ``nb_basis``.

        Raises:
            ValueError: If ``per_edge`` is set below 3D.
        """
        if self.per_edge and dim < 3:
            raise ValueError(
                f"per_edge={self.per_edge} in {dim}D: there the edges are the "
                "faces, declare their DOFs with per_face."
            )
        n_edges = dim * 2 ** (dim - 1) if dim >= 3 else 0
        return (
            2**dim * self.per_vertex
            + n_edges * self.per_edge
            + 2 * dim * self.per_face
            + self.per_cell
        )


class StaticTable(_HashableArray):
    """An integer table that lives in the ``aux_data`` AND is read under a trace.

    Topology, kept in the ``aux_data``; :attr:`device` is its ``scimba.xp`` view for
    the traced gathers, made once per wrapper.

    Args:
        array: The table, any integer array.
    """

    __slots__ = ("_device",)

    def __init__(self, array: Any):
        super().__init__(array)
        # On torch the tensor is made at construction (outside any trace):
        # dynamo crashes on a numpy table turned into a tensor while tracing.
        self._device = self.tensor

    @property
    def device(self) -> scimba.xp.ndarray:
        """The ``scimba.xp`` view, for the traced gathers.

        Returns:
            The same table as a JAX array, made on first read.
        """
        if self._device is None:
            # Concrete even when first read inside a trace.
            with scimba.ensure_compile_time_eval():
                self._device = scimba.xp.asarray(self.array)
        return self._device


@dataclass(frozen=True)
class DofTable:
    """Where each cell's local DOFs live in the global DOF vector.

    Attributes:
        connectivity: ``(n_cells_total, nb_local_dofs)`` global DOF of each
            local DOF; numpy, concrete (see :class:`StaticTable`).
        signs: ``(n_cells_total, nb_local_dofs)`` of ±1 for oriented vector
            DOFs (RT, Nédélec), or ``None`` when every sign is +1.
        n_dofs_total: Number of global DOFs (leading dimension of ``dofsl``).
        n_coeff_per_dof: Coefficients per global DOF: one per unknown for a
            nodal element (``iv,qiv->qv``), one scalar for a vector element
            (``i,qiv->qv``).
    """

    connectivity: np.ndarray
    signs: Optional[scimba.xp.ndarray]
    n_dofs_total: int
    n_coeff_per_dof: int


def _sides(name: str, dim: int) -> list:
    """``(axis, is_max)`` of all sides (``"boundary"``, ``"all"``) or of one side."""
    if name in ("boundary", "all"):
        return [(a, m) for a in range(dim) for m in (False, True)]
    axis, is_max = side_to_axis(name)
    if axis >= dim:
        raise KeyError(f"boundary {name!r} needs dim > {axis}, mesh has {dim}")
    return [(axis, is_max)]


class DofMap(ABC):
    """Builds the global DOF table of one basis on one mesh.

    Args:
        basis: The basis whose DOFs are to be glued.
    """

    def __init__(self, basis: GeneralBasis):
        self.basis = basis
        self.mesh = basis.mesh

    @abstractmethod
    def build(self) -> DofTable:
        """Return the table. Called once, at Variables construction.

        Returns:
            The global DOF table.
        """


class LagrangeDofMap(DofMap):
    """Continuous nodal gluing of a tensor-product Q_k Lagrange basis.

    Adjacent cells share the nodes of their common face; node order as in
    ``local_lagrange_basis``.
    """

    #: The axes along which the numbering wraps (``PeriodicLagrangeDofMap``).
    periodic_axes: tuple[int, ...] = ()

    def _layout(self) -> tuple:
        dim = int(self.mesh.dim)
        n_cells = tuple(int(x) for x in np.atleast_1d(self.mesh.n_cells))
        # The degree is recovered from the DOF count, (k+1)^dim.
        order = round(self.basis.nb_basis ** (1.0 / dim)) - 1
        n_nodes = tuple(
            n * order if d in self.periodic_axes else n * order + 1
            for d, n in enumerate(n_cells)
        )
        return dim, n_cells, order, n_nodes

    def build(self) -> DofTable:
        """Build the DOF table, node indices wrapped along the periodic axes.

        Returns:
            The global DOF table.
        """
        dim, _, order, n_nodes = self._layout()
        _, cells = _structured_cells(self.mesh)
        node = cells[:, None, :] * order + lagrange.multi_indices(order, dim)[None]
        node = node % np.asarray(n_nodes)  # identity on the open axes
        return DofTable(
            connectivity=np.ravel_multi_index(
                tuple(node[:, :, d] for d in range(dim)), n_nodes
            ),
            signs=None,  # nodal DOFs carry no orientation
            n_dofs_total=int(np.prod(n_nodes)),
            n_coeff_per_dof=self.basis.out_dim,
        )


class PeriodicLagrangeDofMap(LagrangeDofMap):
    """``LagrangeDofMap`` closed on itself along some axes of a structured mesh.

    Along a periodic axis of ``n`` cells of degree ``k`` there are ``n k``
    nodes (the last one is the first): the index wraps modulo ``n k``. The
    usual second factor of a ``GluedTensorDofMap`` for a periodic direction
    (Lagrange in a toroidal angle). The cells do not need to know: the map
    is the affine map of the mesh, so the two ends are one point of the
    period only through this numbering. Use ``periodic_lagrange_dof_map``.

    A periodic axis has no boundary: :meth:`boundary_dofs` lists only the
    nodes on the other axes' ends.
    """

    #: The periodic axes.
    periodic_axes: tuple[int, ...] = (0,)

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Nodes on the ends of the open axes (none along a periodic one).

        Args:
            name: ``"boundary"`` / ``"all"``, or a side name.

        Returns:
            Global node indices.
        """
        dim, _, _, n_nodes = self._layout()
        midx = np.unravel_index(np.arange(int(np.prod(n_nodes))), n_nodes)
        on = np.zeros(int(np.prod(n_nodes)), dtype=bool)
        for d, is_max in _sides(name, dim):
            if d in self.periodic_axes:
                continue
            on |= midx[d] == (n_nodes[d] - 1 if is_max else 0)
        return np.where(on)[0]

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """The nodes' physical positions.

        Args:
            bnd_indices: Global node indices.

        Returns:
            ``(n, dim)``.
        """
        dim, n_cells, order, n_nodes = self._layout()
        midx = np.unravel_index(np.asarray(bnd_indices, dtype=np.int64), n_nodes)
        ref = np.stack([midx[d] / (n_cells[d] * order) for d in range(dim)], 1)
        with concrete_eval():
            return np.array(mapped_points(self.mesh.mapping, scimba.xp.array(ref)))


@functools.lru_cache(maxsize=None)
def periodic_lagrange_dof_map(axes: tuple[int, ...] = (0,)) -> type[DofMap]:
    """``PeriodicLagrangeDofMap`` periodic along ``axes`` (one class per tuple).

    Args:
        axes: The periodic axes of the structured mesh.

    Returns:
        A ``DofMap`` class, to pass as ``VariablesFE(dof_map=...)`` or as the
        factor map of ``glued_tensor_dof_map``.
    """
    axes = tuple(sorted(int(a) for a in axes))
    return type(
        f"PeriodicLagrangeDofMap{axes}",
        (PeriodicLagrangeDofMap,),
        {"periodic_axes": axes},
    )


class UnstructuredLagrangeDofMap(DofMap):
    """Continuous nodal gluing read from the mesh instead of computed.

    The mesh connectivity is the DOF table (renumbered onto the used nodes).
    Isoparametric only: the element degree must equal the mesh degree.
    """

    #: Whether the DOFs sit on the cell corners only (``UnstructuredVertexDofMap``).
    _CORNERS = False

    def build(self) -> DofTable:
        """Build the DOF table on the mesh nodes (the corners) that a cell uses.

        Returns:
            The global DOF table.

        Raises:
            ValueError: If the element degree does not match the mesh degree
                (isoparametricity violated), or a vertex map's basis does not
                have ``2**dim`` DOFs per cell.
        """
        mesh = self.mesh
        cells = np.asarray(mesh.cells)
        dim, order, nb_basis = int(mesh.dim), int(mesh.order), self.basis.nb_basis
        if self._CORNERS:
            if nb_basis != 2**dim:
                raise ValueError(
                    f"a vertex map is for Q1 elements: the basis has {nb_basis} "
                    f"DOFs per cell, not {2**dim}."
                )
            # The lattice index of each corner, in the order of the Q1 basis.
            side = order + 1
            cells = cells[
                :,
                [
                    sum(c * side ** (dim - 1 - k) for k, c in enumerate(corner))
                    for corner in itertools.product((0, order), repeat=dim)
                ],
            ]
        elif nb_basis != cells.shape[1]:
            raise ValueError(
                f"isoparametric only: the basis has {nb_basis} DOFs "
                f"per cell but the mesh has {cells.shape[1]} nodes per cell "
                f"(element degree {round(nb_basis ** (1 / dim)) - 1} "
                f"vs mesh degree {mesh.order}). A different unknown degree needs "
                "its own node set."
            )
        # Renumber onto the nodes used by a cell (orphan nodes would be null modes).
        used, compact = np.unique(cells, return_inverse=True)
        self._used_nodes = used
        return DofTable(
            connectivity=np.asarray(compact.reshape(cells.shape)),
            signs=None,
            n_dofs_total=int(scimba.xp.size(used)),
            n_coeff_per_dof=self.basis.out_dim,
        )

    def _used(self) -> np.ndarray:
        """The mesh nodes carrying a DOF, in DOF order."""
        if getattr(self, "_used_nodes", None) is None:
            self.build()
        return self._used_nodes

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Nodes on the boundary, found from the topology alone.

        The boundary is the set of faces owned by a single cell; a named side
        is a group from ``mesh.label_boundary``.

        Args:
            name: ``"boundary"`` / ``"all"``, or a side named with
                ``mesh.label_boundary``.

        Returns:
            Global node indices on the boundary (a side the mesh does not have
            raises ``KeyError``; empty on a closed surface).
        """
        mesh = self.mesh
        lattice = face_corner_lattice if self._CORNERS else face_lattice
        owners, local_faces = _boundary_faces_of(mesh, name)
        on_face = lattice(int(mesh.dim), int(mesh.order))[local_faces]
        nodes = np.asarray(mesh.cells)[owners[:, None], on_face]
        # Back into the compact numbering the table uses.
        return np.searchsorted(self._used(), np.unique(nodes))

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """The nodes themselves: a nodal DOF holds the value where it sits.

        Args:
            bnd_indices: Global boundary DOF indices from ``boundary_dofs``.

        Returns:
            Physical node positions, ``(n_bnd, dim)``.
        """
        used = self._used()[np.asarray(bnd_indices, dtype=int)]
        return _node_positions(self.mesh.nodes, used)


def _node_positions(nodes: Any, idx: np.ndarray) -> Any:
    """``nodes[idx]``: numpy on a concrete mesh, the array namespace when traced."""
    if scimba.is_tracing(nodes):
        return nodes[scimba.xp.asarray(idx)]
    return np.asarray(nodes)[idx]


class UnstructuredVertexDofMap(UnstructuredLagrangeDofMap):
    """Continuous Q1 gluing on the corners of a mesh of higher geometric degree.

    The element is Q1 (``2**dim`` DOFs, in the node order of
    ``local_lagrange_basis``) on a mesh whose geometry has degree ``p``
    (``(p + 1)**dim`` nodes per cell): the DOFs sit on the cell corners, the
    other geometry nodes carry none. This is the second space of a
    ``Q_p / Q_1`` pair on a curved mesh, which the isoparametric
    :class:`UnstructuredLagrangeDofMap` cannot express.
    """

    _CORNERS = True


def _window_connectivity(mesh: Any, first: list, orders: tuple, per_dir: list):
    """Cell ``(i_d)`` uses functions ``first[d][i_d] + a_d``, local order C-order."""
    _, cell_midx = _structured_cells(mesh)
    local = np.array(list(itertools.product(*(range(o + 1) for o in orders))))
    global_midx = [
        first[d][cell_midx[:, None, d]] + local[None, :, d] for d in range(len(orders))
    ]
    return np.ravel_multi_index(tuple(global_midx), tuple(per_dir))


def _side_dofs(per_dir: list, axis: int, is_max: bool) -> np.ndarray:
    """Flat indices of the first (last) functions along ``axis`` of a tensor grid."""
    midx = np.array(np.unravel_index(np.arange(int(np.prod(per_dir))), per_dir)).T
    return np.where(midx[:, axis] == (per_dir[axis] - 1 if is_max else 0))[0]


def _greville_points(greville: list, per_dir: list, local: np.ndarray) -> np.ndarray:
    """Logical Greville points of the flat indices ``local`` of a tensor grid."""
    midx = np.array(np.unravel_index(local, per_dir)).T
    return np.stack([greville[d][midx[:, d]] for d in range(len(per_dir))], axis=1)


class BSplineDofMap(DofMap):
    """Sliding-window gluing of a tensor-product B-spline space (IGA).

    The ``p + 1`` functions of a span start at ``(p - r)`` times its index;
    ``r = 0`` is Lagrange Q_p. ``r = -1`` (the spline L2 member of the de Rham
    sequence, degree ``p - 1``) is accepted. Structured meshes only.

    Per-direction degrees: an H1 basis that declares ``spline_order`` (one int
    per direction) and ``spline_regularity`` (one int or one per direction)
    is glued direction by direction, ``prod(p_d + 1)`` functions per cell. A
    direction of degree 0 needs regularity ``-1``: one constant per cell along
    it, glued nowhere (a phase space ``(x, v)`` conforming in ``x`` and
    piecewise constant in ``v``). Such a direction has no trace DOF: its sides
    are not in ``"boundary"`` and naming one is refused. Without a declared
    ``spline_order`` the degree is read from ``nb_basis`` as before.

    Args:
        basis: The basis; ``order`` is its declared ``spline_order`` or read
            back from ``nb_basis``, ``regularity`` its ``spline_regularity``.

    Raises:
        ValueError: If ``nb_basis`` is not ``prod(p_d + 1)``, if the basis does
            not declare ``spline_regularity``, or if a direction of degree 0
            does not have regularity ``-1``.
    """

    def __init__(self, basis: GeneralBasis):
        from scimba_jax.linear_approximation.basis.analytic_bases import (
            bspline_per_direction,
        )

        super().__init__(basis)
        dim = self.mesh.dim
        # the L2 member of the de Rham sequence: every axis is a reduced one
        # (its continuity caps one lower, basis/spline_patch.py)
        self.reduced = getattr(basis, "spline_kind", None) == "l2"
        declared = getattr(basis, "spline_order", None)
        if declared is None or self.reduced:
            self.order = round(self.basis.nb_basis ** (1.0 / dim)) - 1
            if (self.order + 1) ** dim != self.basis.nb_basis:
                raise ValueError(
                    f"nb_basis={self.basis.nb_basis} is not (p+1)^{dim} for any "
                    "p: this map glues tensor-product B-splines only."
                )
        else:
            self.order = declared
        self.orders = bspline_per_direction(self.order, dim, "order")
        count = int(np.prod([o + 1 for o in self.orders]))
        if count != self.basis.nb_basis:
            raise ValueError(
                f"spline_order={declared} has {count} functions per cell, but "
                f"the basis declares nb_basis={self.basis.nb_basis}."
            )
        self.regularity = getattr(basis, "spline_regularity", None)
        if self.regularity is None:
            raise ValueError(
                "BSplineDofMap needs the basis to declare `spline_regularity`; "
                "the DOF count depends on it and cannot be inferred from "
                "nb_basis, which is (p+1)^dim whatever the continuity."
            )
        self.regularities = bspline_per_direction(self.regularity, dim, "regularity")
        # H1 directions of degree 0 (the L2 member's degree-0 factors are
        # reduced ones and keep their own rules)
        self.flat_axes = (
            ()
            if self.reduced
            else tuple(d for d, p in enumerate(self.orders) if p == 0)
        )
        for d, (p, r) in enumerate(zip(self.orders, self.regularities)):
            if self.reduced:
                break
            if p == 0 and r != -1:
                raise ValueError(
                    f"direction {d} has degree 0 and regularity {r}: a degree-0 "
                    "factor is one constant per cell, regularity -1."
                )

    def build(self) -> DofTable:
        """Build the DOF table for a B-spline element.

        Returns:
            The global DOF table.
        """
        per_dir, first = self._counts_first()
        return DofTable(
            connectivity=np.asarray(
                _window_connectivity(self.mesh, first, self.orders, per_dir)
            ),
            signs=None,  # a scalar coefficient per function: nothing to orient
            n_dofs_total=int(np.prod(per_dir)),
            n_coeff_per_dof=self.basis.out_dim,
        )

    def _counts_first(self) -> tuple[list, list]:
        """Functions per axis and the first one of each cell (knots, caps applied)."""
        from scimba_jax.linear_approximation.basis.spline_patch import (
            axis_count_first,
        )

        pairs = [
            axis_count_first(
                self.mesh, d, self.orders[d], self.regularities[d], self.reduced
            )
            for d in range(self.mesh.dim)
        ]
        return [int(c) for c, _ in pairs], [f for _, f in pairs]

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Functions that do not vanish on a boundary side.

        The first and last function of a direction (open knot vector). A
        direction of degree 0 has no trace DOF (every function is a constant
        across the cell): ``"boundary"`` leaves its sides out.

        Args:
            name: ``"boundary"``/``"all"``, or a side name (``"left"``, ...).

        Returns:
            Global DOF indices on that boundary.

        Raises:
            ValueError: If ``name`` is a side normal to a direction of degree 0.
        """
        per_dir, _ = self._counts_first()
        sides = _sides(name, self.mesh.dim)
        if self.flat_axes:
            if name not in ("boundary", "all"):
                if any(axis in self.flat_axes for axis, _ in sides):
                    raise ValueError(
                        f"side {name!r} is normal to a direction of degree 0: "
                        "no function of that factor has a trace to constrain."
                    )
            sides = [s for s in sides if s[0] not in self.flat_axes]
            if not sides:
                return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate([_side_dofs(per_dir, *s) for s in sides]))

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Greville abscissae of those functions, mapped to the physical domain.

        A spline coefficient is not a nodal value: the Greville abscissa is a
        convention, and a Dirichlet datum is interpolated there.

        Args:
            bnd_indices: Global boundary DOF indices from ``boundary_dofs``.

        Returns:
            Physical points, shape ``(n_bnd, dim)``.
        """
        from scimba_jax.linear_approximation.basis.spline_patch import greville_logical

        mesh = self.mesh
        per_dir, _ = self._counts_first()
        greville = [
            greville_logical(
                mesh, d, self.orders[d], self.regularities[d], self.reduced
            )
            for d in range(mesh.dim)
        ]
        logical = _greville_points(greville, per_dir, np.asarray(bnd_indices))
        # Under an outer trace (a scheme built inside vmap/jit), the jitted
        # mapping would return a tracer; the mesh is constant.
        with concrete_eval():
            return np.asarray(mapped_points(mesh.mapping, scimba.xp.asarray(logical)))

    def dirichlet_collocation(self, bnd_indices: np.ndarray) -> Any:
        """Every function of the space at the Greville abscissae of ``bnd_indices``.

        Row ``i`` holds the values ``N_l(xi_i)`` of all the patch's functions at
        the logical Greville abscissa of the DOF ``bnd_indices[i]`` (the point
        :meth:`boundary_dof_positions` maps). Setting the coefficient of a
        boundary function to the datum there (what :meth:`dirichlet_values`
        does) is the Schoenberg quasi-interpolant, second order; solving
        ``sum_l N_l(xi_i) c_l = g(x_i)`` interpolates the datum at those
        points, order ``p + 1``. A container solves that system in its glued
        space (fem NOTES, "Dirichlet data collocated in the glued space").
        Logical only: the geometry enters through the datum's points.

        Args:
            bnd_indices: Boundary DOF indices from ``boundary_dofs``.

        Returns:
            ``(n_bnd, n_dofs)`` scipy CSR matrix (C-order local numbering).
        """
        import scipy.sparse as sp

        from scimba_jax.linear_approximation.basis.spline_patch import axis_knots
        from scimba_jax.splines.evaluation import design_rows
        from scimba_jax.splines.knots import greville

        dim = self.mesh.dim
        per_dir, _ = self._counts_first()
        midx = np.array(np.unravel_index(np.asarray(bnd_indices), per_dir)).T
        # scipy's B-splines on the same open knot vector: the basis of
        # local_bspline_basis (checked by test_dirichlet_collocation)
        rows = []
        for d in range(dim):
            p, r = self.orders[d], self.regularities[d]
            knots = axis_knots(self.mesh, d, p, r, self.reduced)
            rows.append(design_rows(knots, p, greville(knots, p)[midx[:, d]]))
        return sp.csr_matrix(row_kron_all(rows))

    def dirichlet_trace_solver(self, bnd_indices: np.ndarray) -> np.ndarray | None:
        """Dense map from the datum at the Greville points to the coefficients.

        The mono-patch counterpart of the container's collocation
        (:meth:`dirichlet_collocation`): the constrained functions are the
        only ones that do not vanish on their side, so the trace there is
        ``sum_j N_j(xi_i) c_j`` over ``bnd_indices`` alone, a square system
        (a 1D Greville collocation per side, a ring for the whole boundary,
        corner rows identities). Its inverse sends ``g(x_i)`` to the
        coefficients of the spline interpolant of the datum, order ``p + 1``
        in L2 instead of 2 for the Greville values (Schoenberg).

        Args:
            bnd_indices: Constrained DOF indices from ``boundary_dofs``.

        Returns:
            The ``(n, n)`` inverse (numpy, cached), or ``None`` when ``n`` is
            too large for a dense inverse (the caller keeps the point values).

        Raises:
            ValueError: If the collocation matrix is singular.
        """
        idx = np.asarray(bnd_indices, dtype=np.int64)
        if idx.size > 4000:
            return None
        from scimba_jax.mapping.reparametrised import mesh_break_leaves
        from scimba_jax.utils.padded_batch import is_concrete

        leaves = mesh_break_leaves(self.mesh)
        if leaves is not None and not is_concrete(leaves):
            # traced breaks (one program for patches of one knot pattern): the
            # collocation is traced too, never cached (it holds tracers)
            return self._traced_trace_solver(idx)
        cache = self.__dict__.setdefault("_trace_solvers", {})
        key = idx.tobytes()
        if key not in cache:
            matrix = self.dirichlet_collocation(idx).tocsc()[:, idx].toarray()
            if np.linalg.cond(matrix) > 1e10:
                raise ValueError("the Greville collocation of the trace is singular.")
            cache[key] = np.linalg.inv(matrix)
        return cache[key]

    def _traced_trace_solver(self, idx: np.ndarray) -> Any:
        """:meth:`dirichlet_trace_solver` on traced breaks (``spline_patch``)."""
        import scimba
        from scimba_jax.linear_approximation.basis.spline_patch import (
            traced_collocation,
        )

        per_dir, _ = self._counts_first()
        midx = np.array(np.unravel_index(idx, per_dir)).T
        out = row_kron_all(
            [
                traced_collocation(
                    self.mesh,
                    d,
                    self.orders[d],
                    self.regularities[d],
                    self.reduced,
                    midx[:, d],
                )
                for d in range(self.mesh.dim)
            ]
        )
        return scimba.xp.linalg.inv(out[:, scimba.xp.asarray(idx)])


class BSplineDerhamDofMap(DofMap):
    """Gluing of a spline H(div) or H(curl) space: one sliding window per component.

    :class:`BSplineDofMap` per component on anisotropic degrees, components
    end to end; no face DOFs, no signs. Structured meshes only.

    Args:
        basis: The basis, which must declare ``spline_order``,
            ``spline_regularity`` and ``spline_kind``.

    Raises:
        ValueError: If the basis does not declare all three spline attributes.
    """

    def __init__(self, basis: GeneralBasis):
        super().__init__(basis)
        missing = [
            name
            for name in ("spline_order", "spline_regularity", "spline_kind")
            if getattr(basis, name, None) is None
        ]
        if missing:
            raise ValueError(
                f"BSplineDerhamDofMap needs the basis to declare {missing}. "
                "Unlike the scalar map it cannot infer the degree from "
                "nb_basis: a vector space's count is a SUM of anisotropic "
                "tensor products (2p(p+1) in 2D), which several (p, kind) "
                "pairs can produce."
            )
        self.order = basis.spline_order
        self.regularity = basis.spline_regularity
        self.kind = basis.spline_kind

    def _component_spaces(self):
        from scimba_jax.linear_approximation.basis.analytic_bases import (
            bspline_derham_spaces,
        )

        return bspline_derham_spaces(
            self.order, self.regularity, self.mesh.dim, self.kind
        )

    def _axis(self, axis: int, order: int, regularity: int) -> tuple[int, Any]:
        """``(count, first)`` of a component's factor (a reduced one is ``p - 1``)."""
        from scimba_jax.linear_approximation.basis.analytic_bases import (
            bspline_per_direction,
        )
        from scimba_jax.linear_approximation.basis.spline_patch import (
            axis_count_first,
        )

        full = bspline_per_direction(self.order, self.mesh.dim, "order")[axis]
        count, first = axis_count_first(
            self.mesh, axis, order, regularity, order < full
        )
        return int(count), first

    def _per_direction_counts(self) -> tuple[list, list, int]:
        """1D DOF counts and offset of each component."""
        counts, offsets, offset = [], [], 0
        for orders, regularities in self._component_spaces():
            per_dir = [
                self._axis(d, orders[d], regularities[d])[0]
                for d in range(self.mesh.dim)
            ]
            counts.append(per_dir)
            offsets.append(offset)
            offset += int(np.prod(per_dir))
        return counts, offsets, offset

    def build(self) -> DofTable:
        """Build the DOF table for a de Rham B-spline element.

        Returns:
            The global DOF table.

        Raises:
            ValueError: If the basis's declared DOF count does not match the
                de Rham space's count.
        """
        from scimba_jax.linear_approximation.basis.analytic_bases import (
            bspline_derham_nb_basis,
        )

        mesh = self.mesh
        dim = mesh.dim
        expected = bspline_derham_nb_basis(self.order, self.regularity, dim, self.kind)
        if self.basis.nb_basis != expected:
            raise ValueError(
                f"a spline {self.kind} space of degree {self.order} and "
                f"regularity {self.regularity} has {expected} shape functions "
                f"per cell, but the basis declares nb_basis="
                f"{self.basis.nb_basis}."
            )

        counts, offsets, total = self._per_direction_counts()
        # One window per component, in the basis's block order.
        blocks = []
        for component, (orders, regularities) in enumerate(self._component_spaces()):
            first = [self._axis(d, orders[d], regularities[d])[1] for d in range(dim)]
            flat = _window_connectivity(mesh, first, orders, counts[component])
            blocks.append(flat + offsets[component])

        return DofTable(
            connectivity=np.asarray(np.concatenate(blocks, axis=1)),
            signs=None,  # see the class docstring: there is nothing to orient
            n_dofs_total=total,
            n_coeff_per_dof=1,  # one SCALAR coefficient per vector shape function
        )

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Functions whose constrained trace does not vanish on that side.

        H(div) constrains ``u.n`` (component ``a`` on a side normal to axis
        ``a``); H(curl) constrains ``u x n`` (every component ``c != a``).

        Args:
            name: ``"boundary"``/``"all"``, or a side name (``"left"``, ...).

        Returns:
            Global DOF indices.
        """
        dim = self.mesh.dim
        counts, offsets, _ = self._per_direction_counts()

        def component_dofs(component, axis, is_max):
            return _side_dofs(counts[component], axis, is_max) + offsets[component]

        def constrained(axis):
            if self.kind == "hdiv":
                return [axis]
            return [c for c in range(dim) if c != axis]

        picked = [
            component_dofs(component, axis, is_max)
            for axis, is_max in _sides(name, dim)
            for component in constrained(axis)
        ]
        return np.unique(np.concatenate(picked))

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Greville abscissae of those functions, mapped to the physical domain.

        Points at which to read boundary data (not DOF locations).

        Args:
            bnd_indices: Global DOF indices from :meth:`boundary_dofs`.

        Returns:
            Physical points, shape ``(n_bnd, dim)``.
        """
        from scimba_jax.linear_approximation.basis.analytic_bases import (
            bspline_per_direction,
        )
        from scimba_jax.linear_approximation.basis.spline_patch import greville_logical

        mesh = self.mesh
        dim = mesh.dim
        counts, offsets, _ = self._per_direction_counts()
        spaces = self._component_spaces()

        indices = np.asarray(bnd_indices)
        # Which component each index falls in: the blocks are contiguous.
        component_of = np.searchsorted(np.asarray(offsets), indices, side="right") - 1

        logical = np.zeros((len(indices), dim))
        for component in range(dim):
            picked = np.where(component_of == component)[0]
            if scimba.xp.size(picked) == 0:
                continue
            orders, regularities = spaces[component]
            per_dir = counts[component]
            full = bspline_per_direction(self.order, dim, "order")
            greville = [
                greville_logical(
                    mesh, d, orders[d], regularities[d], orders[d] < full[d]
                )
                for d in range(dim)
            ]
            local = indices[picked] - offsets[component]
            logical[picked] = _greville_points(greville, per_dir, local)
        # Under an outer trace (a scheme built inside vmap/jit), the jitted
        # mapping would return a tracer; the mesh is constant.
        with concrete_eval():
            return np.asarray(mapped_points(mesh.mapping, scimba.xp.asarray(logical)))


class UnstructuredNodalDofMap(DofMap):
    """Continuous Q_k gluing built on an unstructured mesh, any degree, any dimension.

    The element degree ``k`` is free of the mesh degree. The ``(k+1)^dim``
    nodes of a cell are shared through the vertex, edge or face they lie on
    (``number_lattice_nodes``); the interior ones belong to the cell.

    Args:
        basis: The basis, whose ``nb_basis`` fixes the element degree ``k``.

    Raises:
        ValueError: If ``nb_basis`` is not ``(k+1)^dim`` for any ``k``.
    """

    def __init__(self, basis: GeneralBasis):
        super().__init__(basis)
        self.order = round(self.basis.nb_basis ** (1.0 / self.mesh.dim)) - 1
        if (self.order + 1) ** self.mesh.dim != self.basis.nb_basis:
            raise ValueError(
                f"nb_basis={self.basis.nb_basis} is not (k+1)^{self.mesh.dim} "
                "for any k: this map glues tensor-product Q_k only."
            )
        self._table = None

    def build(self) -> DofTable:
        """Build the DOF table for unstructured nodal DOFs.

        Returns:
            The global DOF table.
        """
        if self._table is not None:
            return self._table
        mesh = self.mesh
        corners = cell_corners(mesh.cells, int(mesh.order), int(mesh.dim))
        connectivity, n_total, owner = number_lattice_nodes(
            corners, int(mesh.dim), self.order
        )
        self._owner = owner
        self._table = DofTable(
            connectivity=connectivity,
            signs=None,  # nodal DOFs carry no orientation
            n_dofs_total=n_total,
            n_coeff_per_dof=self.basis.out_dim,
        )
        return self._table

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Every DOF sitting on a face that belongs to a single cell.

        The face's own nodes and those of its edges and vertices.

        Args:
            name: ``"boundary"`` / ``"all"``, or a side named by
                ``UnstructuredMesh.label_boundary``.

        Returns:
            Global DOF indices, sorted and unique.
        """
        self.build()
        owners, local_faces = _boundary_faces_of(self.mesh, name)
        on_face = face_lattice(int(self.mesh.dim), self.order)[local_faces]
        connectivity = np.asarray(self._table.connectivity)
        return np.unique(connectivity[owners[:, None], on_face])

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Where each DOF sits, physically: the image of its reference node.

        Args:
            bnd_indices: Global boundary DOF indices from ``boundary_dofs``.

        Returns:
            Physical positions, shape ``(n_bnd, dim)``.
        """
        self.build()
        k, dim = self.order, int(self.mesh.dim)
        owner = self._owner[np.asarray(bnd_indices, dtype=int)]
        # One vmapped call for all DOFs.
        multi = np.stack(np.unravel_index(owner[:, 1], (k + 1,) * dim), axis=1)
        x_ref = multi / max(k, 1)
        return np.asarray(
            _cell_points(
                self.mesh, scimba.xp.asarray(owner[:, 0]), scimba.xp.asarray(x_ref)
            )
        )


class PeriodicUnstructuredNodalDofMap(UnstructuredNodalDofMap):
    """``UnstructuredNodalDofMap`` closed on itself along some axes of a box.

    Two DOFs whose positions differ by a whole period along a periodic axis
    (and agree on the other axes) become one global DOF. The mesh itself is
    not changed: it holds the cell on each side of the box with its own nodes
    on the two opposite faces (a periodic Gmsh mesh, see
    ``gmsh_shapes.gmsh_hex_octet_truss``), and only the numbering is glued.
    The rigid translations of a periodic elasticity problem stay in the
    kernel of the operator (a Krylov solve of a consistent right-hand side is
    fine; or pin a DOF).

    Class attribute ``periodic_box``: ``((axis, origin, length), ...)``, set by
    :func:`periodic_unstructured_nodal_dof_map`.
    """

    periodic_box: tuple = ()

    #: Two DOFs closer than this (times the extent of the mesh), once a period
    #: is removed, are one. A CAD-made periodic mesh has twin nodes ~3e-7 apart
    #: (the geometry tolerance); real nodes are never this close.
    merge_tolerance: float = 1e-5

    def build(self) -> DofTable:
        """Build the glued DOF table.

        Returns:
            The global DOF table, periodic along ``periodic_box``.
        """
        if self._table is not None:
            return self._table
        from scipy.spatial import cKDTree

        base = super().build()
        n_old = base.n_dofs_total
        owner_old = self._owner
        positions = np.asarray(
            UnstructuredNodalDofMap.boundary_dof_positions(self, np.arange(n_old))
        )
        extent = float(np.ptp(positions, axis=0).max())
        wrapped = positions.copy()
        for axis, origin, length in self.periodic_box:
            t = (wrapped[:, axis] - origin) / length
            wrapped[:, axis] = origin + length * (t - np.floor(t + 1e-6))
        pairs = np.array(
            sorted(cKDTree(wrapped).query_pairs(self.merge_tolerance * extent)),
            dtype=np.int64,
        ).reshape(-1, 2)
        label, first = _merged_classes(n_old, pairs[:, 0], pairs[:, 1])
        n_new = first.size
        # One representative (the first) per class gives the owner cell.
        self._owner = owner_old[first]
        self._table = DofTable(
            connectivity=np.asarray(label[np.asarray(base.connectivity)]),
            signs=None,
            n_dofs_total=int(n_new),
            n_coeff_per_dof=self.basis.out_dim,
        )
        return self._table


def periodic_unstructured_nodal_dof_map(
    box: dict[int, tuple[float, float]],
) -> type[DofMap]:
    """``PeriodicUnstructuredNodalDofMap`` periodic along the axes of ``box``.

    Args:
        box: ``{axis: (origin, length)}``, e.g. ``{0: (0.0, 1.0), 1: (0.0, 1.0)}``.

    Returns:
        A DOF map class (one class per box) to pass as ``dof_map``.
    """
    spec = tuple(
        (int(a), float(o), float(length)) for a, (o, length) in sorted(box.items())
    )
    return type(
        f"PeriodicUnstructuredNodalDofMap{spec}",
        (PeriodicUnstructuredNodalDofMap,),
        {"periodic_box": spec},
    )


def mesh_node_dofs(variables: Any, mesh: Any, order: int = 1) -> np.ndarray:
    """The global DOF of each corner node of the mesh, ``(n_mesh_nodes,)``.

    Periodic twins share one DOF; a node that is not a cell corner gets -1.
    Read from the DOF map's own table (tensor order), so that
    ``dofs.reshape(-1, dim)[mesh_node_dofs(...)]`` is a field at the mesh nodes.

    Args:
        variables: The FE variables (Lagrange of degree ``order``).
        mesh: Their mesh.
        order: The Lagrange degree.

    Returns:
        The DOF index per mesh node.
    """
    dim = int(mesh.dim)
    table = variables._scimba_dof_map.build()
    corner_local = np.arange((order + 1) ** dim).reshape((order + 1,) * dim)[
        (slice(None, None, order),) * dim
    ]
    mesh_order = int(mesh.order)
    mesh_corner = (
        np.arange((mesh_order + 1) ** dim)
        .reshape((mesh_order + 1,) * dim)[(slice(None, None, mesh_order),) * dim]
        .ravel()
    )
    node_dof = np.full(len(mesh.nodes), -1, dtype=np.int64)
    node_dof[np.asarray(mesh.cells)[:, mesh_corner]] = np.asarray(table.connectivity)[
        :, corner_local.ravel()
    ]
    return node_dof


def _boundary_faces_of(mesh: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """``(cell, local face)`` of the whole boundary, or of a side named on the mesh."""
    if name in ("boundary", "all"):
        if getattr(mesh, "faces_are_built", False):
            # The mesh's own face table, built once with the mesh.
            faces = np.asarray(mesh.external_faces_idx)
            return (
                np.asarray(mesh.faces_left)[faces],
                np.asarray(mesh.faces_left_edge)[faces],
            )
        return boundary_cell_faces(
            np.asarray(mesh.cells), int(mesh.order), int(mesh.dim)
        )
    side_name = name.removeprefix("boundary ").strip()
    groups = getattr(mesh, "boundary_groups", {}) or {}
    if side_name not in groups:
        raise KeyError(
            f"boundary {name!r}: an unstructured mesh has no intrinsic "
            "sides; name them with `mesh.label_boundary(name, predicate)` "
            f"(named so far: {sorted(groups)})."
        )
    faces = np.asarray(groups[side_name])
    return (
        np.asarray(mesh.faces_left)[faces],
        np.asarray(mesh.faces_left_edge)[faces],
    )


@scimba.jit
def _cell_points(
    mesh: Any, cells: scimba.xp.ndarray, x_ref: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """The physical image of one reference point per cell, all cells at once."""
    return scimba.vmap(lambda c, x: mesh._unit_hypercube_to_cell(c, x[None, :])[0])(
        cells, x_ref
    )


def _cell_faces_and_symmetry(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each cell's faces, read from the mesh face list, any dimension."""
    n_cells, n_local = mesh.n_cells_total, 2 * int(mesh.dim)
    faces = np.arange(int(mesh.n_faces))
    left = np.asarray(mesh.faces_left)
    right = np.asarray(mesh.faces_right)
    left_edge = np.asarray(mesh.faces_left_edge)
    right_edge = np.asarray(mesh.faces_right_edge)
    inner = right >= 0
    pattern = np.tile([-1.0, 1.0], int(mesh.dim))[left_edge]

    # Every (cell, local face) appears once in the list: plain scatters.
    cell_faces = np.full((n_cells, n_local), -1, dtype=int)
    cell_faces[left, left_edge] = faces
    cell_faces[right[inner], right_edge[inner]] = faces[inner]
    if (cell_faces < 0).any():
        raise ValueError(
            "some cell has a face belonging to no face of the list; the face "
            "list and the connectivity disagree."
        )
    owner_pattern = np.zeros((n_cells, n_local))
    owner_pattern[left, left_edge] = pattern
    owner_pattern[right[inner], right_edge[inner]] = -pattern[inner]

    symmetry = np.zeros((n_cells, n_local), dtype=int)
    face_symmetry = _symmetry_index(
        np.asarray(mesh.faces_right_perm), np.asarray(mesh.faces_right_flip)
    )
    symmetry[right[inner], right_edge[inner]] = face_symmetry[inner]
    return cell_faces, symmetry, owner_pattern


def _symmetry_index(perm: np.ndarray, flip: np.ndarray) -> np.ndarray:
    """Index of each row's ``(perm, flip)`` in ``_face_symmetries`` (0 = identity)."""
    index = np.zeros(perm.shape[0], dtype=int)
    for s, (p, f) in enumerate(_face_symmetries(perm.shape[1])):
        index[np.all(perm == p, axis=1) & np.all(flip == f, axis=1)] = s
    return index


@functools.lru_cache(maxsize=None)
def _moment_symmetries(
    tangential_dim: int, blocks: tuple[tuple[int, tuple[int, ...]], ...]
) -> tuple[np.ndarray, np.ndarray]:
    """How a signed permutation of an entity's frame acts on its moments."""
    sizes = [int(np.prod(shape)) for _, shape in blocks]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    by_component = {component: b for b, (component, _) in enumerate(blocks)}
    gathers, signs = [], []
    for perm, flip in _face_symmetries(tangential_dim):
        gather, sign = [], []
        for component, shape in blocks:
            target = by_component[perm[component]] if component >= 0 else None
            target = by_component[component] if target is None else target
            target_shape = blocks[target][1]
            for r in np.ndindex(*shape):
                left = [0] * tangential_dim
                for k in range(tangential_dim):
                    left[perm[k]] = r[k]
                gather.append(
                    offsets[target] + int(np.ravel_multi_index(left, target_shape))
                )
                parity = (-1.0) ** sum(r[k] for k in range(tangential_dim) if flip[k])
                reversed_component = component >= 0 and flip[component]
                sign.append(-parity if reversed_component else parity)
        gathers.append(gather)
        signs.append(sign)
    return np.array(gathers, dtype=int), np.array(signs)


def _oriented_block(
    entities: np.ndarray,
    symmetry: np.ndarray,
    tables: tuple[np.ndarray, np.ndarray],
    offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Connectivity and signs of the moments of every cell's entities."""
    gathers, parities = tables
    n_cells, per = entities.shape[0], gathers.shape[1]
    connectivity = offset + entities[:, :, None] * per + gathers[symmetry]
    return (
        connectivity.reshape(n_cells, -1),
        parities[symmetry].reshape(n_cells, -1),
    )


def _face_moment_blocks(dim: int, layout: DofLayout, kind: str) -> tuple:
    """Blocks of one face's moments: RT (and 2D Nédélec), or 3D Nédélec."""
    if kind == "normal":
        k = round(layout.per_face ** (1.0 / (dim - 1))) - 1
        return ((-1, (k + 1,) * (dim - 1)),)
    # 3D Nedelec: 2k(k+1) per face, v_t1 on (k+1, k) then v_t2 on (k, k+1).
    k = round((np.sqrt(1 + 2 * layout.per_face) - 1) / 2)
    return ((0, (k + 1, k)), (1, (k, k + 1)))


def _unstructured_face_ids(mesh: Any, name: str) -> np.ndarray:
    """Global face indices of the whole boundary, or of a side named on the mesh."""
    groups = getattr(mesh, "boundary_groups", {}) or {}
    if name in ("boundary", "all"):
        return np.asarray(mesh.external_faces_idx)
    name = name.removeprefix("boundary ").strip()
    if name not in groups:
        raise KeyError(
            f"boundary {name!r}: an unstructured mesh has no intrinsic "
            "sides; name them with `mesh.label_boundary(name, predicate)` "
            f"(named so far: {sorted(groups)})."
        )
    return np.asarray(groups[name])


def _unstructured_face_midpoints(mesh: Any, face_ids: np.ndarray) -> np.ndarray:
    """Physical midpoint of each face, read on its left cell."""
    if face_ids.size == 0:
        return np.zeros((0, int(getattr(mesh, "ambient_dim", mesh.dim))))
    # One point of shape (1, dim-1): the last axes are the tangential ones.
    mid = scimba.xp.asarray(
        np.asarray(mesh.ref_quad.surfacic_points)[0][:, 1:].mean(axis=0)[None, :]
    )
    # All faces at once: one face at a time was an eager `lax.switch` and a
    # cell map per face, 11 s for the 736 boundary faces of a 50 000-DOF
    # Nedelec space.
    edges = np.asarray(mesh.faces_left_edge)[face_ids]
    cells = np.asarray(mesh.faces_left)[face_ids]

    def midpoints():
        x_ref = scimba.vmap(lambda edge: mesh._face_reference_points(edge, mid)[0])(
            scimba.xp.asarray(edges)
        )
        return np.asarray(_cell_points(mesh, scimba.xp.asarray(cells), x_ref))

    # Concrete tables of a concrete mesh: a scheme built inside a trace (the
    # `build` of a batch) would otherwise stage them and fail at np.asarray.
    return scimba.run_outside_traces(midpoints)


def _checked_layout(dof_map: Any, edges: bool) -> DofLayout:
    """The layout of a face (or edge) map, its dimension, entities and count checked."""
    name, dim, layout = type(dof_map).__name__, int(dof_map.mesh.dim), dof_map.layout
    if dim not in ((3,) if edges else (2, 3)):
        raise NotImplementedError(
            f"{name} is implemented in {'3D' if edges else '2D and 3D'}, got "
            f"dim={dim} (in 2D the edges are the faces: "
            f"{name.replace('Edge', 'Face')} glues the Nedelec element)."
        )
    if layout.per_vertex or (layout.per_edge and not edges):
        raise NotImplementedError(
            f"{name} does not glue {'vertex' if edges else 'vertex or edge'} DOFs "
            f"({name.replace('Face', 'Edge')} glues the 3D Nedelec element)."
        )
    expected = layout.nb_local_dofs(dim)
    if dof_map.basis.nb_basis != expected:
        raise ValueError(
            f"the layout describes {expected} DOFs per cell ({layout.per_edge} "
            f"per edge, {layout.per_face} per face, {layout.per_cell} "
            f"interior), but the basis declares nb_basis={dof_map.basis.nb_basis}."
        )
    return layout


class _MomentDofMap(DofMap):
    """Edge moments, then face moments, then interior ones, by entity hooks."""

    #: Whether the map glues edge moments (3D Nédélec) besides the face ones.
    _EDGES = False
    n_edges = 0

    @property
    def layout(self) -> DofLayout:
        """The element's declaration, or the lowest-order default.

        Without a declaration: one DOF per face (RT_0), or one per edge for an
        edge map.

        Raises:
            ValueError: If an edge map's basis declares a layout without edge DOFs.
        """
        declared = getattr(self.basis, "dof_layout", None)
        if declared is None:
            return DofLayout(per_edge=1) if self._EDGES else DofLayout(per_face=1)
        if self._EDGES and not declared.per_edge:
            name = type(self).__name__
            raise ValueError(
                f"{name} glues edge moments; the declared layout has none "
                f"({declared}). A face element goes to {name.replace('Edge', 'Face')}."
            )
        return declared

    def build(self) -> DofTable:
        """Build the DOF table of edge, face and interior moments.

        Returns:
            The global DOF table.
        """
        layout = _checked_layout(self, edges=self._EDGES)
        n_cells = self.mesh.n_cells_total
        blocks = self._entity_blocks(layout)
        cell_offset = (
            self.n_edges * layout.per_edge + int(self.mesh.n_faces) * layout.per_face
        )
        if layout.per_cell:  # interior DOFs are shared with nobody
            interior = _entity_dofs(np.arange(n_cells), layout.per_cell, cell_offset)
            blocks.append((interior.reshape(n_cells, -1), None))
        signs = None
        if any(s is not None for _, s in blocks):
            signs = scimba.xp.asarray(
                np.concatenate(
                    [np.ones(c.shape) if s is None else s for c, s in blocks], axis=1
                )
            )
        return DofTable(
            connectivity=np.asarray(np.concatenate([c for c, _ in blocks], axis=1)),
            signs=signs,
            n_dofs_total=cell_offset + n_cells * layout.per_cell,
            n_coeff_per_dof=1,  # one scalar per vector-valued shape function
        )

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """DOFs fixing the trace on a boundary: its edge moments, then its face moments.

        Each is a flux or a circulation (constraining it prescribes a moment
        of ``g.n`` or ``n x g``).

        Args:
            name: ``"boundary"`` / ``"all"``, a side name, or on an unstructured
                mesh a side named by ``UnstructuredMesh.label_boundary``.

        Returns:
            Global DOF indices, shape ``(n_bnd,)``.
        """
        layout = self.layout
        edges, faces = self._boundary_entities(name)
        dofs = [_entity_dofs(edges, layout.per_edge)] if self._EDGES else []
        if layout.per_face or not self._EDGES:
            offset = self.n_edges * layout.per_edge
            dofs.append(_entity_dofs(faces, layout.per_face, offset=offset))
        return np.concatenate(dofs)

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Midpoint of the edge (or face) each DOF lives on.

        A convention, as Greville abscissae for splines (a flux has no location).

        Args:
            bnd_indices: Global boundary DOF indices from ``boundary_dofs``.

        Returns:
            Physical positions, shape ``(n_bnd, dim)``.
        """
        layout = self.layout
        indices = np.asarray(bnd_indices, dtype=int).reshape(-1)
        if not self._EDGES:
            return self.face_midpoints(indices // layout.per_face)
        face_offset = self.n_edges * layout.per_edge
        is_edge = indices < face_offset
        out = np.zeros((indices.size, 3))
        if is_edge.any():
            out[is_edge] = self._edge_midpoints(indices[is_edge] // layout.per_edge)
        if (~is_edge).any():
            faces = (indices[~is_edge] - face_offset) // layout.per_face
            out[~is_edge] = self.face_midpoints(faces)
        return out


class _UnstructuredMoments(_MomentDofMap):
    """Entities of a moment map read from an ``UnstructuredMesh``."""

    def face_midpoints(self, faces: np.ndarray) -> np.ndarray:
        """Physical midpoint of each given face, read on its left cell.

        Args:
            faces: Global face indices.

        Returns:
            Physical midpoints, shape ``(len(faces), dim)``.
        """
        faces = np.asarray(faces, dtype=int).reshape(-1)
        return _unstructured_face_midpoints(self.mesh, faces)

    def _boundary_entities(self, name: str) -> tuple:
        """``(edges, faces)`` of the boundary or of a named side."""
        faces = _unstructured_face_ids(self.mesh, name)
        if not self._EDGES:
            return None, faces
        cells = np.asarray(self.mesh.faces_left)[faces]
        local_faces = np.asarray(self.mesh.faces_left_edge)[faces]
        cell_edges = self._edges()[0]
        return np.unique(
            cell_edges[cells[:, None], _HEX_FACE_EDGES[local_faces]]
        ), faces


class UnstructuredFaceDofMap(_UnstructuredMoments):
    """H(div) (and 2D H(curl)) gluing read from the mesh's face list, 2D and 3D.

    Face DOFs (contiguous per face), then interior ones. Signs: the owner keeps
    ``(-1, +1, -1, +1[, -1, +1])``, the neighbour its negation; the neighbour
    reads the owner's moments through the symmetry relating their face frames
    (``faces_right_perm`` / ``faces_right_flip``): a reversed axis multiplies
    moment ``r`` by ``(-1)^r`` along it, a swap of the two tangential axes (3D)
    transposes the moment grid (``_moment_symmetries``).
    """

    def _entity_blocks(self, layout: DofLayout) -> list:
        """Connectivity and signs of every cell's face moments."""
        dim = int(self.mesh.dim)
        cell_faces, symmetry, owner_pattern = _cell_faces_and_symmetry(self.mesh)
        tables = _moment_symmetries(dim - 1, _face_moment_blocks(dim, layout, "normal"))
        connectivity, sign = _oriented_block(cell_faces, symmetry, tables, 0)
        # The neighbour reads the owner's sign negated (opposite orientations).
        return [
            (connectivity, np.repeat(owner_pattern, layout.per_face, axis=1) * sign)
        ]


def _hex_edge_corner_bits() -> np.ndarray:
    """Corners of local edge ``4 a + 2 s_b + s_c``, from ``x_a = 0`` to ``x_a = 1``."""
    ends = []
    for a in range(3):
        b, c = (d for d in range(3) if d != a)
        for s_b, s_c in itertools.product((0, 1), repeat=2):
            bits = np.zeros((2, 3), dtype=int)
            bits[:, a] = (0, 1)
            bits[:, b], bits[:, c] = s_b, s_c
            ends.append(bits)
    return np.array(ends)


_HEX_EDGE_BITS = _hex_edge_corner_bits()
#: Flat corner index (first axis slowest) of both ends of each local edge.
_HEX_EDGE_CORNERS = _HEX_EDGE_BITS @ np.array([4, 2, 1])  # (12, 2)
#: Reference midpoint of each local edge.
_HEX_EDGE_MIDPOINTS = _HEX_EDGE_BITS.mean(axis=1)  # (12, 3)
#: The four local edges lying in local face ``2 a + s`` (both ends at x_a = s).
_HEX_FACE_EDGES = np.array(
    [
        np.flatnonzero(np.all(_HEX_EDGE_BITS[:, :, a] == s, axis=1))
        for a in range(3)
        for s in (0, 1)
    ]
)  # (6, 4)


def _unstructured_cell_edges(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global edges of a hexahedral mesh, from the connectivity alone."""
    corners = cell_corners(np.asarray(mesh.cells), int(mesh.order), 3)
    ends = corners[:, _HEX_EDGE_CORNERS]  # (n_cells, 12, 2)
    keys = np.sort(ends, axis=2).reshape(-1, 2)
    cell_edges = dedupe_rows(keys).reshape(ends.shape[:2])
    reversed_ = ends[:, :, 0] > ends[:, :, 1]
    n_edges = int(cell_edges.max()) + 1 if cell_edges.size else 0
    owner = np.empty((n_edges, 2), dtype=int)
    n_cells = cell_edges.shape[0]
    # Last write wins: any one cell seeing the edge will do.
    owner[cell_edges.ravel(), 0] = np.repeat(np.arange(n_cells), 12)
    owner[cell_edges.ravel(), 1] = np.tile(np.arange(12), n_cells)
    return cell_edges, reversed_, owner


class UnstructuredEdgeDofMap(_UnstructuredMoments):
    """Edge, face and interior DOFs of the 3D Nédélec element, unstructured mesh.

    The numbering of :class:`EdgeDofMap` (edges, faces, interiors), read from
    the cells instead of computed: edges from the connectivity
    (``_unstructured_cell_edges``, oriented by global node id), faces from the
    mesh's face list (frame of the owner). A cell walking an edge backwards
    reads moment ``j`` times ``(-1)^(j+1)``; a cell seeing a face through a
    signed permutation of the owner's frame exchanges and transposes the two
    tangential blocks on a swap, and negates the component along a reversed
    axis times that axis's Legendre parity (``_moment_symmetries``). No normal
    enters a Nédélec DOF, so there is no owner/neighbour sign.
    """

    _EDGES = True

    def _edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self.__dict__.get("_edge_tables")
        if cached is None:
            cached = _unstructured_cell_edges(self.mesh)
            self.__dict__["_edge_tables"] = cached
        return cached

    @property
    def n_edges(self) -> int:
        """Number of edges of the mesh.

        Returns:
            The distinct corner pairs of the cells' edges.
        """
        return int(self._edges()[2].shape[0])

    def _entity_blocks(self, layout: DofLayout) -> list:
        """Connectivity and signs of every cell's edge and face moments."""
        cell_edges, reversed_, _ = self._edges()
        # An edge is a one-dimensional entity whose only symmetry is reversal
        # (index 1 of `_face_symmetries(1)`); its moments are of the tangential
        # component, so reversal gives (-1)^(j+1).
        edge_tables = _moment_symmetries(1, ((0, (layout.per_edge,)),))
        blocks = [_oriented_block(cell_edges, reversed_.astype(int), edge_tables, 0)]
        if layout.per_face:
            cell_faces, symmetry, _ = _cell_faces_and_symmetry(self.mesh)
            face_tables = _moment_symmetries(
                2, _face_moment_blocks(3, layout, "tangential")
            )
            offset = self.n_edges * layout.per_edge
            blocks.append(_oriented_block(cell_faces, symmetry, face_tables, offset))
        return blocks

    def _edge_midpoints(self, edges: np.ndarray) -> np.ndarray:
        """Physical midpoint of each edge, read on a cell seeing it."""
        owner = self._edges()[2][edges]
        x_ref = scimba.xp.asarray(_HEX_EDGE_MIDPOINTS[owner[:, 1]])
        return np.asarray(
            _cell_points(self.mesh, scimba.xp.asarray(owner[:, 0]), x_ref)
        )


class DiscontinuousDofMap(DofMap):
    """No gluing at all: every cell owns its own copy of every DOF.

    Same table machinery as a continuous space (the discontinuous pressure of
    a mixed RT formulation), flat DOF numbering.
    """

    def build(self) -> DofTable:
        """Build the DOF table for fully discontinuous DOFs.

        Returns:
            The global DOF table.
        """
        n_cells = self.mesh.n_cells_total
        nb_basis = self.basis.nb_basis
        connectivity = np.arange(n_cells * nb_basis).reshape(n_cells, nb_basis)
        return DofTable(
            connectivity=np.asarray(connectivity),
            signs=None,  # nothing is shared, so nothing needs orienting
            n_dofs_total=n_cells * nb_basis,
            n_coeff_per_dof=self.basis.out_dim,
        )

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """None: a discontinuous space has no DOF on a shared boundary.

        Its boundary conditions are imposed weakly, through fluxes.

        Args:
            name: Accepted and ignored, for interface parity.

        Returns:
            An empty index array.
        """
        return np.zeros(0, dtype=int)

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Positions of nothing, with the right shape.

        Args:
            bnd_indices: Global boundary DOF indices from ``boundary_dofs``.

        Returns:
            An array of zeros, shape ``(n_bnd, dim)``.
        """
        return np.zeros((len(bnd_indices), self.mesh.dim))


def _structured_cells(mesh: Any) -> tuple[tuple[int, ...], np.ndarray]:
    """``(n_cells per axis, cell multi-indices (n_cells_total, dim))``, C order."""
    n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    midx = np.array(np.unravel_index(np.arange(mesh.n_cells_total), n_cells)).T
    return n_cells, midx.reshape(-1, len(n_cells))


def _structured_entity_shapes(n_cells: tuple[int, ...], kind: str) -> list[tuple]:
    """Index grid of the faces (or edges) normal to (or along) each axis."""
    dim = len(n_cells)
    on_nodes = (lambda a, d: d == a) if kind == "face" else (lambda a, d: d != a)
    return [
        tuple(n_cells[d] + (1 if on_nodes(a, d) else 0) for d in range(dim))
        for a in range(dim)
    ]


def _structured_entity_index(
    shapes: list[tuple], axis: int, midx: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """Flat index of the entities of type ``axis`` at multi-indices ``midx``."""
    return offsets[axis] + np.ravel_multi_index(
        tuple(midx[..., d] for d in range(midx.shape[-1])), shapes[axis]
    )


def _structured_entity_decompose(
    shapes: list[tuple], offsets: np.ndarray, flat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`_structured_entity_index`: ``(axis, midx)`` per entity."""
    flat = np.asarray(flat, dtype=int).reshape(-1)
    axis = np.searchsorted(offsets, flat, side="right") - 1
    midx = np.zeros((flat.size, len(shapes)), dtype=int)
    for a, shape in enumerate(shapes):
        picked = axis == a
        if picked.any():
            midx[picked] = np.array(
                np.unravel_index(flat[picked] - offsets[a], shape)
            ).T
    return axis, midx


def _structured_offsets(shapes: list[tuple]) -> np.ndarray:
    """Start of each entity type in the flat numbering."""
    return np.concatenate([[0], np.cumsum([int(np.prod(s)) for s in shapes])])


def _structured_face_decompose(
    mesh: Any, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flat face indices of ``Mesh`` -> ``(normal axis, multi-index on its grid)``."""
    n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    return _structured_entity_decompose(
        _structured_entity_shapes(n_cells, "face"),
        np.asarray(mesh.faces_stride),
        faces,
    )


def _structured_cell_faces(mesh: Any) -> np.ndarray:
    """Global face of the ``2 dim`` faces of every cell, ordered ``2 a + s``."""
    n_cells, midx = _structured_cells(mesh)
    shapes = _structured_entity_shapes(n_cells, "face")
    offsets = np.asarray(mesh.faces_stride)
    columns = []
    for a in range(len(n_cells)):
        for s in (0, 1):
            shifted = midx.copy()
            shifted[:, a] += s
            columns.append(_structured_entity_index(shapes, a, shifted, offsets))
    return np.stack(columns, axis=1)


def _structured_cell_edges(mesh: Any) -> np.ndarray:
    """Global edge of the 12 edges of each hexahedron, ordered ``4 a + 2 s_b + s_c``."""
    n_cells, midx = _structured_cells(mesh)
    shapes = _structured_entity_shapes(n_cells, "edge")
    offsets = _structured_offsets(shapes)
    columns = []
    for a in range(3):
        b, c = (d for d in range(3) if d != a)
        for s_b, s_c in itertools.product((0, 1), repeat=2):
            shifted = midx.copy()
            shifted[:, b] += s_b
            shifted[:, c] += s_c
            columns.append(_structured_entity_index(shapes, a, shifted, offsets))
    return np.stack(columns, axis=1)


def _entity_midpoints(
    mesh: Any, kind: str, axis: np.ndarray, midx: np.ndarray
) -> np.ndarray:
    """Physical midpoints of structured faces (normal to ``axis``) or edges."""
    n_cells = np.asarray(tuple(int(n) for n in np.atleast_1d(mesh.n_cells)))
    dim = n_cells.size
    along = axis[:, None] == np.arange(dim)[None, :]
    # A face sits on a node in its normal direction, an edge in the other ones.
    on_node = along if kind == "face" else ~along
    logical = (midx + np.where(on_node, 0.0, 0.5)) / n_cells[None, :]
    # Under an outer trace (a scheme built inside vmap/jit), the jitted mapping
    # would return a tracer; the mesh is constant.
    with concrete_eval():
        return np.array(mapped_points(mesh.mapping, scimba.xp.asarray(logical)))


def _entity_dofs(entities: np.ndarray, per_entity: int, offset: int = 0) -> np.ndarray:
    """The ``per_entity`` consecutive DOFs of each entity, entity by entity."""
    entities = np.asarray(entities, dtype=int)
    return (offset + entities[..., None] * per_entity + np.arange(per_entity)).reshape(
        -1
    )


class _StructuredMoments(_MomentDofMap):
    """Entities of a moment map computed on a structured ``Mesh``."""

    def face_midpoints(self, faces: np.ndarray) -> np.ndarray:
        """Physical midpoint of each given face.

        A place to read boundary data (a flux has no location).

        Args:
            faces: Flat face indices.

        Returns:
            Physical midpoints, shape ``(len(faces), dim)``.
        """
        axis, midx = _structured_face_decompose(self.mesh, np.asarray(faces))
        return _entity_midpoints(self.mesh, "face", axis, midx)

    def _shapes_offsets(self) -> tuple[list, np.ndarray]:
        n_cells = tuple(int(n) for n in np.atleast_1d(self.mesh.n_cells))
        shapes = _structured_entity_shapes(n_cells, "edge")
        return shapes, _structured_offsets(shapes)

    def _edge_midpoints(self, edges: np.ndarray) -> np.ndarray:
        """Physical midpoint of each edge."""
        axis, midx = _structured_entity_decompose(*self._shapes_offsets(), edges)
        return _entity_midpoints(self.mesh, "edge", axis, midx)

    def _boundary_entities(self, name: str) -> tuple:
        """``(edges, faces)`` on the boundary or on a side."""
        mesh, dim = self.mesh, int(self.mesh.dim)
        n_cells = np.asarray(tuple(int(n) for n in np.atleast_1d(mesh.n_cells)))
        f_axis, f_midx = _structured_face_decompose(mesh, np.arange(int(mesh.n_faces)))
        e_axis, e_midx = _structured_entity_decompose(
            *self._shapes_offsets(), np.arange(self.n_edges)
        )
        on_face = np.zeros(f_axis.size, dtype=bool)
        on_edge = np.zeros(e_axis.size, dtype=bool)
        for side_axis, is_max in _sides(name, dim):
            level = n_cells[side_axis] if is_max else 0
            # A face bounds the domain along the axis it is normal to; an edge
            # lies on the side if it runs along it, at the side's level.
            on_face |= (f_axis == side_axis) & (f_midx[:, side_axis] == level)
            on_edge |= (e_axis != side_axis) & (e_midx[:, side_axis] == level)
        return np.where(on_edge)[0], np.where(on_face)[0]


class FaceDofMap(_StructuredMoments):
    """Face DOFs of Raviart-Thomas (2D, 3D) and Nédélec (2D) on a structured mesh.

    One shared block per face (DG face numbering) plus interior DOFs. Faces
    have one global orientation (``+e_a`` for a face normal to axis ``a``), hence
    signs ``(-1, +1, -1, +1[, -1, +1])``.
    """

    def _entity_blocks(self, layout: DofLayout) -> list:
        """Connectivity and signs of every cell's face moments."""
        mesh, n_cells = self.mesh, self.mesh.n_cells_total
        faces = _entity_dofs(_structured_cell_faces(mesh), layout.per_face)
        # One sign per face: on a structured mesh both neighbours parametrise
        # the face alike (tangential axes increasing), only the normal disagrees.
        face_signs = np.repeat(np.tile([-1.0, 1.0], int(mesh.dim)), layout.per_face)
        return [(faces.reshape(n_cells, -1), np.tile(face_signs, (n_cells, 1)))]


class EdgeDofMap(_StructuredMoments):
    """Edge, face and interior DOFs of the 3D Nédélec element on a structured mesh.

    Global numbering: every edge's ``per_edge`` moments (edges along x, then y,
    then z, C order on their grids), then every face's ``per_face`` tangential
    moments (the DG face numbering), then the interior ones. Every DOF is a
    tangential moment along increasing axes, and on a tensor grid every cell
    walks an edge, and parametrises a face, as its global orientation does
    (``+e_a``, tangential axes increasing): no signs. Local numbering in
    ``nedelec_moments`` (basis NOTES.md, "Nedelec on the hexahedron").
    """

    _EDGES = True

    @property
    def n_edges(self) -> int:
        """Number of edges of the mesh.

        Returns:
            ``sum_a n_a prod_{d != a} (n_d + 1)``.
        """
        return int(self._shapes_offsets()[1][-1])

    def _entity_blocks(self, layout: DofLayout) -> list:
        """Connectivity of every cell's edge and face moments (no signs)."""
        mesh, n_cells = self.mesh, self.mesh.n_cells_total
        edges = _entity_dofs(_structured_cell_edges(mesh), layout.per_edge)
        blocks = [(edges.reshape(n_cells, -1), None)]
        if layout.per_face:
            offset = self.n_edges * layout.per_edge
            faces = _entity_dofs(_structured_cell_faces(mesh), layout.per_face, offset)
            blocks.append((faces.reshape(n_cells, -1), None))
        return blocks


# -- C^0 gluing between blocks --


def _merged_classes(n: int, left: np.ndarray, right: np.ndarray) -> tuple:
    """Each node's class (numbered by first member) and each class's first member."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix(
        (np.ones(len(left), dtype=np.int8), (left, right)), shape=(n, n)
    ).tocsr()
    n_classes, labels = connected_components(graph, directed=False)
    first = np.full(n_classes, n, dtype=np.int64)
    np.minimum.at(first, labels, np.arange(n, dtype=np.int64))
    return labels, first


def _glued_table(patch_keys: list, patch_signs: Optional[list] = None):
    """The block table where DOFs of equal key are one, numbered by first appearance."""
    _, first, inverse = np.unique(
        np.concatenate(patch_keys), return_index=True, return_inverse=True
    )
    owner, globals_ = np.unique(first[inverse.ravel()], return_inverse=True)
    globals_ = np.asarray(globals_, dtype=np.int64).reshape(-1)
    cuts = np.cumsum([0] + [len(k) for k in patch_keys])
    n_total = int(owner.size)
    return BlockDofTable(
        patch_to_global=tuple(globals_[a:b] for a, b in zip(cuts[:-1], cuts[1:])),
        n_nodes_total=n_total,
        owner=owner.astype(np.int64),
        n_shared=int(np.sum(np.bincount(globals_, minlength=n_total) > 1)),
        patch_signs=None if patch_signs is None else tuple(patch_signs),
    )


def _tensor_side_nodes(n_nodes_per_dir: tuple[int, ...], axis: int, is_max: bool):
    """Nodes on one side of a structured patch, in coordinate order."""
    total = int(np.prod(n_nodes_per_dir))
    midx = np.unravel_index(np.arange(total), n_nodes_per_dir)
    fixed = n_nodes_per_dir[axis] - 1 if is_max else 0
    return np.where(midx[axis] == fixed)[0]


@dataclass(frozen=True, eq=False)
class BlockDofTable:
    """Where each patch's local DOFs fall in the global vector.

    Patch to DOF (each patch keeps its ``LagrangeDofMap`` connectivity); two
    patches that touch name the same DOF.

    Attributes:
        patch_to_global: One ``(n_nodes_p,)`` array per patch, the global
            index of each of its nodes.
        n_nodes_total: Number of global nodes, interfaces merged.
        owner: ``(n_nodes_total,)``, for each global node its index in the
            concatenation of the patches' nodes (the first one if shared).
        n_shared: Number of DOFs touched by more than one patch.
        patch_signs: ``None`` (nodal: every patch reads the global value), or one
            ``(n_nodes_p,)`` int8 array of ±1 per patch: the patch's DOF is
            ``sign * global`` (oriented RT / Nédélec moments).
    """

    patch_to_global: tuple
    n_nodes_total: int
    owner: np.ndarray
    n_shared: int
    patch_signs: Optional[tuple] = None

    # Value equality by hand: this table sits in a container's aux_data.
    def __eq__(self, other: object) -> bool:
        """Value equality on the tables, not identity."""
        if not isinstance(other, BlockDofTable):
            return NotImplemented
        signs_equal = (self.patch_signs is None) == (other.patch_signs is None) and (
            self.patch_signs is None
            or all(
                np.array_equal(a, b)
                for a, b in zip(self.patch_signs, other.patch_signs)
            )
        )
        return (
            self.n_nodes_total == other.n_nodes_total
            and self.n_shared == other.n_shared
            and len(self.patch_to_global) == len(other.patch_to_global)
            and all(
                np.array_equal(a, b)
                for a, b in zip(self.patch_to_global, other.patch_to_global)
            )
            and np.array_equal(self.owner, other.owner)
            and signs_equal
        )

    def __hash__(self) -> int:
        """Hash matching :meth:`__eq__`, over the tables' bytes."""
        return hash(
            (
                self.n_nodes_total,
                self.n_shared,
                tuple(np.asarray(g).tobytes() for g in self.patch_to_global),
                np.asarray(self.owner).tobytes(),
                None
                if self.patch_signs is None
                else tuple(np.asarray(s).tobytes() for s in self.patch_signs),
            )
        )


def concatenated_dof_table(spaces: list) -> BlockDofTable:
    """The numbering of a weakly glued container: the patches' DOFs end to end.

    Nothing is shared (each patch keeps its interface DOFs), so a patch's DOF
    ``i`` is global DOF ``start_p + i``, unsigned.

    Args:
        spaces: One space per patch, in patch order.

    Returns:
        The :class:`BlockDofTable`.
    """
    sizes = [int(space.dofsl.shape[0]) for space in spaces]
    flat = np.arange(sum(sizes), dtype=np.int64)
    return _glued_table(np.split(flat, np.cumsum(sizes)[:-1]))


#: Relative tolerance of "one point" for a collapsed side (``block_singular_points``).
_POLE_TOL = 1e-10


class BlockStructuredNodalDofMap:
    """C^0 nodal numbering on a block-structured mesh.

    Neighbouring patches share their interface DOFs (no Nitsche penalty),
    paired by indices under the face orientation the two macro-cells' shared
    corners give (``block_structured_mesh.side_orientation``), in 2D and 3D.
    Nodes on a patch edge or corner shared by more than two patches are
    merged transitively through the face pairs.

    A pole is a set of patch sides collapsed to one point (the centre of a
    polar disk, the magnetic axis of a closed core). Such a side is not an
    interface, so the interface pairs leave its nodes distinct (but for the two
    ends) and a field would be multivalued there. With ``poles``, all
    the nodes on the collapsed sides of a pole, over every patch around it,
    are one DOF: the value at the pole.

    Args:
        block_mesh: The block-structured mesh (patches and macro adjacency).
        order: The Q_k degree, one for all patches or one per patch.
        poles: Which collapsed sides to merge. ``"auto"`` (default) detects
            them with
            :func:`~scimba_jax.linear_approximation.basis.singular_points.block_singular_points`
            (sides whose corners and midpoint are one point); a mesh without
            a collapsed side is numbered as without this option. ``None`` or
            ``False`` merges nothing. A list gives them explicitly, each
            entry being one pole as a ``PoleSpec`` (any object with a
            ``sides`` attribute), a ``(point, sides)`` pair as in
            ``SingularPoints.poles``, or the sides themselves, a sequence of
            ``(patch, (axis, is_max))``. Entries without sides (the
            ``VertexSpec`` of a ``block_continuity`` list) are ignored.

    Raises:
        ValueError: If an interface is non-conforming (different node counts
            on the two sides), or an explicit pole names a side that is not
            collapsed.
    """

    def __init__(self, block_mesh: Any, order: int | list, poles: Any = "auto"):
        self.block_mesh = block_mesh
        self.poles = poles
        n_patches = len(block_mesh.meshes)
        self.orders = (
            [int(order)] * n_patches
            if isinstance(order, int)
            else [int(o) for o in order]
        )
        if len(self.orders) != n_patches:
            raise ValueError(
                f"order has {len(self.orders)} entries for {n_patches} patches"
            )

    def _nodes_per_dir(self, patch: int) -> tuple[int, ...]:
        """Number of nodes per direction in a patch."""
        mesh = self.block_mesh.meshes[patch]
        n_cells = tuple(int(x) for x in np.atleast_1d(mesh.n_cells))
        return tuple(n * self.orders[patch] + 1 for n in n_cells)

    def _pole_sides(self) -> list:
        """The collapsed sides of each pole to merge."""
        poles = self.poles
        if poles is None or poles is False:
            return []
        macro = self.block_mesh.macro
        if isinstance(poles, str):
            if poles != "auto":
                raise ValueError(
                    f"poles must be 'auto', None or a list, got {poles!r}."
                )
            return self._detect_poles(macro)
        if hasattr(poles, "poles"):  # a SingularPoints
            poles = poles.poles
        out = []
        for entry in poles:
            if hasattr(entry, "corners"):
                continue  # a VertexSpec
            if hasattr(entry, "sides"):
                sides = entry.sides
            elif (
                len(entry) == 2
                and len(entry[1]) > 0
                and not isinstance(entry[1][0], (int, np.integer))
            ):
                sides = entry[1]  # (point, sides)
            else:
                sides = entry
            sides = [(int(p), (int(a), bool(m))) for p, (a, m) in sides]
            if not sides:
                raise ValueError("a pole needs at least one collapsed side.")
            for patch, side in sides:
                self._check_collapsed(macro, patch, side)
            out.append(sides)
        return out

    @staticmethod
    def _side_nodes_macro(macro: Any, patch: int, side: tuple) -> np.ndarray:
        """The macro nodes of one side of a patch."""
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            macro_face_side,
            side_corner_nodes,
        )

        dim = int(macro.dim)
        faces = [f for f in range(2 * dim) if macro_face_side(dim, f) == tuple(side)]
        if not faces:
            raise ValueError(f"{side} is not a side (axis, is_max) of a {dim}D patch.")
        return np.asarray(side_corner_nodes(macro, patch, faces[0])).reshape(-1)

    def _check_collapsed(self, macro: Any, patch: int, side: tuple) -> None:
        """Raise unless the side's macro nodes are one point."""
        if not 0 <= patch < int(macro.n_cells):
            raise ValueError(f"pole side on patch {patch}, which does not exist.")
        nodes = np.asarray(macro.nodes)
        corners = self._side_nodes_macro(macro, patch, side)
        size = float(np.ptp(nodes, axis=0).max()) or 1.0
        if np.ptp(nodes[corners], axis=0).max() > _POLE_TOL * size:
            raise ValueError(
                f"side {side} of patch {patch} is not collapsed to a point: its "
                "corners are distinct, so its nodes cannot be one DOF."
            )

    def _detect_poles(self, macro: Any) -> list:
        """Poles from ``block_singular_points``, after a cheap numpy filter."""
        from scimba_jax.linear_approximation.basis.singular_points import (
            block_singular_points,
        )
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            side_corner_nodes,
        )

        nodes = np.asarray(macro.nodes)
        size = float(np.ptp(nodes, axis=0).max()) or 1.0
        # A collapsed side has coincident corners: only then is the mapping
        # evaluated (block_singular_points also checks the side's midpoint).
        for patch, face in np.asarray(macro.boundary_faces):
            corners = np.asarray(side_corner_nodes(macro, int(patch), int(face)))
            if np.ptp(nodes[corners.reshape(-1)], axis=0).max() <= _POLE_TOL * size:
                found = block_singular_points(self.block_mesh, tol=_POLE_TOL)
                return [
                    [(int(p), tuple(s)) for p, s in sides] for _, sides in found.poles
                ]
        return []

    def build(self) -> BlockDofTable:
        """Build the table, once, at container construction.

        Returns:
            The :class:`BlockDofTable`.

        Raises:
            ValueError: If an interface is non-conforming.
        """
        from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
            align,
            macro_face_side,
            side_orientation,
        )

        block_mesh = self.block_mesh
        macro = block_mesh.macro
        dim = int(macro.dim)
        n_patches = len(block_mesh.meshes)
        per_dir = [self._nodes_per_dir(p) for p in range(n_patches)]
        counts = [int(np.prod(n)) for n in per_dir]
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

        def side_grid(patch: int, face: int) -> np.ndarray:
            axis, is_max = macro_face_side(dim, face)
            shape = tuple(n for a, n in enumerate(per_dir[patch]) if a != axis)
            nodes = _tensor_side_nodes(per_dir[patch], axis, is_max)
            return nodes.reshape(shape) + offsets[patch]

        if hasattr(macro, "require_whole_edges"):
            macro.require_whole_edges("BlockStructuredNodalDofMap")
        left, right = [], []
        for patch_l, edge_l, patch_r, edge_r in np.asarray(macro.interface_faces):
            patch_l, edge_l = int(patch_l), int(edge_l)
            patch_r, edge_r = int(patch_r), int(edge_r)
            nodes_l = side_grid(patch_l, edge_l)
            code = side_orientation(macro, patch_l, edge_l, patch_r, edge_r)
            nodes_r = align(side_grid(patch_r, edge_r), code, dim)
            if nodes_l.shape != nodes_r.shape:
                raise ValueError(
                    f"patches {patch_l} and {patch_r} meet non-conformingly: "
                    f"{nodes_l.shape} nodes against {nodes_r.shape} on their "
                    "shared side. A C0 numbering shares DOFs, so the two sides "
                    "must carry the same ones -- give the two patches the same "
                    "order and the same refinement along that side, or glue "
                    "them weakly with BlockStructuredFEscheme, which handles a "
                    "non-conforming interface."
                )
            left.append(nodes_l.reshape(-1))
            right.append(nodes_r.reshape(-1))

        for sides in self._pole_sides():
            merged = np.concatenate(
                [
                    _tensor_side_nodes(per_dir[patch], axis, is_max) + offsets[patch]
                    for patch, (axis, is_max) in sides
                ]
            )
            left.append(np.full(merged.shape, merged.min(), dtype=np.int64))
            right.append(merged)

        empty = np.zeros(0, dtype=np.int64)
        classes, _ = _merged_classes(
            int(offsets[-1]),
            np.concatenate(left) if left else empty,
            np.concatenate(right) if right else empty,
        )
        # Patch 0 keeps its numbering; the owner of a class is its first node.
        return _glued_table(np.split(classes, offsets[1:-1]))


def _glue_entities(
    corners: np.ndarray, tangential_dim: int, far: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Identify the occurrences of edges or faces seen by several patches."""
    entity = dedupe_rows(np.sort(corners, axis=1))
    n_entities = int(entity.max()) + 1 if entity.size else 0
    _, first = np.unique(entity, return_index=True)
    owner = first[entity]
    perm, flip, matched = match_symmetries(corners[owner], corners, 2, tangential_dim)
    if not matched.all():
        raise ValueError(
            f"{int((~matched).sum())} patch entities share their corners with "
            "another patch's but match it by no symmetry: the block mesh is not "
            "conforming."
        )
    symmetry = _symmetry_index(perm, flip)
    normal = np.ones(entity.size)
    if far is not None:
        if np.bincount(entity).max(initial=0) > 2:
            raise ValueError("a face is seen by more than two patches.")
        # The patch's face DOF is the flux out of its cell's far face: across an
        # interface the two cells face each other, so the outward normals are
        # opposite and the far faces disagree when their `s` agree.
        out = 2.0 * far - 1.0
        normal = np.where(owner == np.arange(entity.size), 1.0, -out * out[owner])
    return entity, symmetry, normal, n_entities


class BlockStructuredVectorDofMap:
    """Raviart-Thomas and Nédélec numbering on a block-structured mesh, 2D and 3D.

    Each patch keeps its structured map (:class:`FaceDofMap`, :class:`EdgeDofMap`);
    this table adds what gluing changes. An interface moment is shared, read by
    each patch with a sign and through a permutation of its moment grid,
    because the patches' frames differ by a symmetry of the shared entity. The
    entities are identified by their corners' global vertex ids (the Q1
    numbering of :class:`BlockStructuredNodalDofMap`), so the patches around an
    edge shared by four of them agree without any table of their own, and the
    symmetry between two frames comes from the same corner matching as the
    unstructured face table (``match_symmetries``, ``_moment_symmetries``).

    Args:
        block_mesh: The block-structured mesh.
        spaces: One ``VariablesVectorElement`` per patch, same element and order,
            on its patch's structured mesh.

    Raises:
        ValueError: If the patches carry different elements, or a space is not
            glued by a structured face or edge map.
    """

    def __init__(self, block_mesh: Any, spaces: list):
        self.block_mesh = block_mesh
        self.spaces = list(spaces)
        maps = {type(space._scimba_dof_map) for space in self.spaces}
        if not maps <= {FaceDofMap, EdgeDofMap} or len(maps) != 1:
            raise ValueError(
                "every patch must carry the same structured vector element "
                f"(FaceDofMap or EdgeDofMap), got {sorted(m.__name__ for m in maps)}."
            )
        layouts = {space._scimba_dof_map.layout for space in self.spaces}
        if len(layouts) != 1:
            raise ValueError(
                f"the patches carry different elements {layouts}: a shared moment "
                "means the same moments on both sides of an interface."
            )
        self.layout = layouts.pop()
        self.edges = maps.pop() is EdgeDofMap

    def build(self) -> BlockDofTable:
        """Build the signed table, once, at container construction.

        Returns:
            The :class:`BlockDofTable`, with ``patch_signs``.

        Raises:
            ValueError: If a patch's DOF count is not the one its map built.
        """
        block_mesh, layout = self.block_mesh, self.layout
        dim = int(block_mesh.macro.dim)
        # Global vertex ids; also refuses a non-conforming interface.
        vertices = (
            BlockStructuredNodalDofMap(block_mesh, 1, poles=None)
            .build()
            .patch_to_global
        )
        bits = np.array(list(itertools.product((0, 1), repeat=dim)))
        face_corner = face_corner_lattice(dim, 1)

        face_corners, face_far, edge_corners = [], [], []
        for patch, mesh in enumerate(block_mesh.meshes):
            n_cells, midx = _structured_cells(mesh)
            nodes = midx[:, None, :] + bits[None, :, :]
            flat = np.ravel_multi_index(
                tuple(nodes[..., d] for d in range(dim)), tuple(n + 1 for n in n_cells)
            )
            corner_ids = np.asarray(vertices[patch])[flat]  # (n_cells, 2^dim)
            cell_faces = _structured_cell_faces(mesh)
            corners = np.zeros((int(mesh.n_faces), face_corner.shape[1]), dtype=int)
            far = np.zeros(int(mesh.n_faces))
            # Interior faces are written twice with the same corners (one frame
            # per patch); the `far` of a face on the patch's side is the only one
            # read, and it is written once.
            corners[cell_faces.ravel()] = corner_ids[:, face_corner].reshape(
                -1, face_corner.shape[1]
            )
            far[cell_faces.ravel()] = np.tile(
                np.arange(2 * dim) % 2, cell_faces.shape[0]
            )
            face_corners.append(corners)
            face_far.append(far)
            if self.edges:
                cell_edges = _structured_cell_edges(mesh)
                n_edges = self.spaces[patch]._scimba_dof_map.n_edges
                ends = np.zeros((n_edges, 2), dtype=int)
                ends[cell_edges.ravel()] = corner_ids[:, _HEX_EDGE_CORNERS].reshape(
                    -1, 2
                )
                edge_corners.append(ends)

        def keyed(per_patch, tables, per, offset, tangential_dim, far=None):
            """Key and sign of every moment of every patch's entities."""
            counts = [len(c) for c in per_patch]
            entity, symmetry, normal, n_entities = _glue_entities(
                np.concatenate(per_patch),
                tangential_dim,
                None if far is None else np.concatenate(far),
            )
            gathers, parities = tables
            keys = offset + entity[:, None] * per + gathers[symmetry]
            signs = parities[symmetry] * normal[:, None]
            cuts = np.cumsum([0] + counts)
            return (
                [keys[a:b].reshape(-1) for a, b in zip(cuts[:-1], cuts[1:])],
                [signs[a:b].reshape(-1) for a, b in zip(cuts[:-1], cuts[1:])],
                offset + n_entities * per,
            )

        blocks_keys, blocks_signs, offset = [], [], 0
        if self.edges:
            keys, signs, offset = keyed(
                edge_corners,
                _moment_symmetries(1, ((0, (layout.per_edge,)),)),
                layout.per_edge,
                offset,
                1,
            )
            blocks_keys.append(keys)
            blocks_signs.append(signs)
        if layout.per_face:
            kind = "tangential" if self.edges else "normal"
            keys, signs, offset = keyed(
                face_corners,
                _moment_symmetries(dim - 1, _face_moment_blocks(dim, layout, kind)),
                layout.per_face,
                offset,
                dim - 1,
                None if self.edges else face_far,
            )
            blocks_keys.append(keys)
            blocks_signs.append(signs)

        patch_keys, patch_signs = [], []
        for patch, mesh in enumerate(block_mesh.meshes):
            keys = [block[patch] for block in blocks_keys]
            signs = [block[patch] for block in blocks_signs]
            n_interior = mesh.n_cells_total * layout.per_cell
            # Interior moments are shared with nobody.
            keys.append(offset + np.arange(n_interior))
            signs.append(np.ones(n_interior))
            offset += n_interior
            patch_keys.append(np.concatenate(keys))
            patch_signs.append(np.concatenate(signs).astype(np.int8))
            expected = int(self.spaces[patch].n_nodes_total)
            if patch_keys[-1].size != expected:
                raise ValueError(
                    f"patch {patch}: its space has {expected} DOFs, the block "
                    f"numbering built {patch_keys[-1].size}."
                )

        return _glued_table(patch_keys, patch_signs)
