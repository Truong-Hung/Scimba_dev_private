"""C^k continuity across patch interfaces as constraints, and the extraction they give.

Plan ``notes/gk_multipatch_plan.md``, sections 2.2 and 2.4. Each patch is a
local space on ``[0, 1]^d`` (its functions with their parametric
derivatives) and a map ``F`` (its jets). Across an interface, the PHYSICAL
jets of the two sides must agree up to order ``k`` at sample points of the
shared side: one row per point and physical derivative, linear in the two
patches' local coefficients. Their null space is the glued space; an echelon
form on a determining set of masters gives ``E`` (``c = E g``,
:class:`~...basis.extraction.ExtractionOperator`).

Setup code, in numpy (the jets are evaluated under ``scimba.jit``). The
constraints are decomposed into clusters (connected components of the
local DOFs they couple, then vertex-then-edge nested dissection of the
large ones), each solved densely; the gluing data of each interface are
classified first (plan 2.5) and an interface that would lock is refused.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.mapping.field_mapping import padded_fields
from scimba_jax.utils.padded_batch import bucket, concrete_eval, is_concrete, pad_axis
from scimba_jax.utils.tensor_product import row_kron_all

__all__ = [
    "GLUING_CLASSES",
    "ContinuityReport",
    "FieldPatchSpace",
    "InterfaceGluing",
    "InterfaceSpec",
    "PatchSpace",
    "VariablesPatchSpace",
    "VectorVariablesPatchSpace",
    "block_interfaces",
    "cell_patch_spaces",
    "continuity_constraints",
    "continuity_extraction",
    "extraction_from_constraints",
    "interface_gluing",
    "interface_gluings",
    "interface_jumps",
    "multi_indices",
    "periodic_extraction",
]


@functools.lru_cache(maxsize=32)
def multi_indices(dim: int, order: int) -> tuple:
    """Every multi-index with ``|alpha| <= order``, by total order then C order.

    Args:
        dim: The number of variables.
        order: The highest total order.

    Returns:
        A tuple of ``dim``-tuples.
    """
    out = []
    for total in range(order + 1):
        out.extend(
            a
            for a in itertools.product(range(total, -1, -1), repeat=dim)
            if sum(a) == total
        )
    return tuple(out)


# ── Patches as the builder sees them ───────────────────────────────────────


class PatchSpace:
    """A patch for the builder: local functions on ``[0, 1]^d`` and a map.

    Subclasses give :meth:`basis_jets` (the local functions and their
    parametric derivatives, sparse by point) and :meth:`map_parts` (the map
    ``F`` as a static function of a pytree); the map's jets come from nested
    forward mode, in one compiled call.

    Attributes:
        n_dofs: Number of local coefficients (scalar functions).
        dim: Reference dimension ``d``.
        degree: Polynomial degree per direction (sets the sampling).
        breaks: Per direction, the cell breaks in ``[0, 1]`` (sampling cells).
        regularity: The continuity of the local functions across the cell
            breaks (``C^r``), ``None`` when unknown (read as ``degree - 1``);
            it decides which gluing data give an optimal ``C^k`` space
            (:func:`interface_gluing`).
    """

    n_dofs: int
    dim: int
    degree: int
    breaks: tuple
    regularity: int | None = None

    def basis_jets(self, y: np.ndarray, order: int) -> tuple:
        """The local functions non-zero at each point, with their derivatives.

        Args:
            y: ``(m, d)`` reference points.
            order: Highest total derivative order.

        Returns:
            ``(cols (m, w), values (m, n_alpha, w))``, ``alpha`` in
            :func:`multi_indices` order.

        Raises:
            NotImplementedError: Always; subclasses implement it.
        """
        raise NotImplementedError

    def map_parts(self) -> tuple:
        """``(f, arg)`` with ``F(y) = f(arg, y)``: ``f`` static, ``arg`` a pytree.

        Returns:
            The map split so that one compiled program serves every patch
            whose ``arg`` has the same structure.

        Raises:
            NotImplementedError: Always; subclasses implement it.
        """
        raise NotImplementedError

    def _padded_map_arg(self, arg: Any) -> Any:
        """``padded_fields(arg)``, kept: an interface calls :meth:`map_jets` often."""
        cached = self.__dict__.get("_padded_map")
        if cached is None or cached[0] is not arg:
            cached = (arg, padded_fields(arg))
            self.__dict__["_padded_map"] = cached
        return cached[1]

    def _stacked_map(self) -> tuple | None:
        """``(f, treedef, numpy leaves)`` of the padded map, kept; None if traced."""
        f, arg = self.map_parts()
        cached = self.__dict__.get("_stacked_map_parts")
        if cached is not None and cached[0] is arg:
            return cached[1]
        leaves, treedef = scimba.tree_util.tree_flatten(self._padded_map_arg(arg))
        if not is_concrete(leaves):
            return None
        out = (f, treedef, [np.asarray(leaf) for leaf in leaves])
        self.__dict__["_stacked_map_parts"] = (arg, out)
        return out

    def map_jets(self, y: np.ndarray) -> tuple:
        """``F``, ``DF`` and ``D^2 F`` at reference points (numpy).

        Args:
            y: ``(m, d)``.

        Returns:
            ``(x (m, D), J (m, D, d), H (m, D, d, d))``.
        """
        f, arg = self.map_parts()
        y = np.asarray(y, dtype=float)
        m = y.shape[0]
        if m and self._stacked_map() is not None:
            # the batched program of every other call (one shape, basis NOTES)
            return _many_map_jets([self], [(0, y)])[0]
        if m:
            # a few padded lengths and patch sizes, a few programs
            # (utils/padded_batch.py)
            y = pad_axis(y, bucket(m))
            arg = self._padded_map_arg(arg)
        with concrete_eval():
            x, j, h = _map_jets(f, arg, scimba.xp.asarray(y))
        return np.asarray(x)[:m], np.asarray(j)[:m], np.asarray(h)[:m]


@functools.partial(scimba.jit, static_argnums=(0,))
def _map_jets(f: Callable, arg: Any, y: Any) -> tuple:
    """``F``, ``DF``, ``D^2 F`` in one compiled call (eager JAX compiles op by op)."""
    return _map_jets_body(f, arg, y)


@functools.partial(scimba.jit, static_argnums=(0,))
def _rows_map_jets(f: Callable, args: Any, y: Any) -> tuple:
    """:func:`_map_jets` of stacked maps, one row of points per map."""
    return scimba.vmap(lambda a, z: _map_jets_body(f, a, z))(args, y)


def _map_jets_body(f: Callable, arg: Any, y: Any) -> tuple:
    """The work of :func:`_map_jets`."""

    def forward(z):
        return f(arg, z)

    return (
        scimba.vmap(forward)(y),
        scimba.vmap(scimba.jacfwd(forward))(y),
        scimba.vmap(scimba.jacfwd(scimba.jacfwd(forward)))(y),
    )


def _identity_map(arg: Any, y: Any) -> Any:
    """The identity of ``[0, 1]^d``."""
    return y


def _forward_map(arg: Any, y: Any) -> Any:
    """``arg.forward(y)``: a mapping pytree (field or quad mapping)."""
    return arg.forward(y)


def _logical_map(arg: Any, y: Any) -> Any:
    """A ``Mapping``'s image of one logical point."""
    return arg.local_mapping(y[scimba.xp.newaxis, :])[0]


def _cell_map(arg: Any, y: Any) -> Any:
    """One cell's unit square through its mesh: ``arg = (mesh, cell)``."""
    mesh, cell = arg
    return mesh.mapping.local_mapping(
        mesh._unit_hypercube_to_cell(cell, y[scimba.xp.newaxis, :])
    )[0]


class _StaticCallable:
    """A plain point map, hashable by identity, for ``static_argnums``."""

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, arg: Any, y: Any) -> Any:
        return self.fn(y)


def _field_regularity(space: Any) -> int:
    """The lowest continuity of a field space's functions across its breaks."""
    if space.kind == "hermite_bezier":
        return min(space.degrees)
    if space.kind != "bspline":
        return 0
    out = []
    for axis, p in enumerate(space.degrees):
        knots = np.asarray(space.knots[axis])
        inner = knots[(knots > 1e-12) & (knots < 1.0 - 1e-12)]
        if inner.size:
            _, counts = np.unique(np.round(inner, 12), return_counts=True)
            out.append(p - int(counts.max()))
        else:
            out.append(p - 1)
    return min(out)


class FieldPatchSpace(PatchSpace):
    """A :class:`~scimba_jax.mapping.field_mapping.FieldSpace` with a map.

    Args:
        space: The local space (its coefficients are the local DOFs, C order).
        mapping: ``None`` (the identity of ``[0, 1]^d``), a point map
            ``(d,) -> (D,)``, or an object with ``forward`` (a
            ``FieldPatchMapping``, any quad mapping).
    """

    def __init__(self, space: Any, mapping: Any = None):
        self.space = space
        self.mapping = mapping
        self.n_dofs = int(space.n_coefficients)
        self.dim = int(space.dim)
        self.degree = max(space.polynomial_degree(a) for a in range(space.dim))
        self.breaks = tuple(space.breaks(a) for a in range(space.dim))
        self.regularity = _field_regularity(space)

    def map_parts(self) -> tuple:
        """The identity, a mapping pytree's ``forward``, or a plain point map.

        Returns:
            ``(f, arg)``.
        """
        if self.mapping is None:
            return _identity_map, None
        if hasattr(self.mapping, "forward"):
            return _forward_map, self.mapping
        cached = self.__dict__.get("_static_map")
        if cached is None:
            cached = _StaticCallable(self.mapping)
            self.__dict__["_static_map"] = cached
        return cached, None

    def basis_jets(self, y: np.ndarray, order: int) -> tuple:
        """Tensor products of the 1D factors' derivatives.

        Args:
            y: ``(m, d)`` reference points.
            order: Highest total derivative order.

        Returns:
            ``(cols (m, w), values (m, n_alpha, w))``.
        """
        y = np.atleast_2d(np.asarray(y, dtype=float))
        m, d = y.shape
        idx, ders = [], []
        with concrete_eval():
            for axis in range(d):
                i, v = self.space.factor(axis, scimba.xp.asarray(y[:, axis]), order)
                idx.append(np.asarray(i))
                ders.append(np.asarray(v))  # (order + 1, m, w_a)
        strides = np.cumprod((1,) + self.space.n_per_dir[::-1])[::-1][1:]
        cols = np.zeros((m, 1), dtype=np.int64)
        for axis in range(d):
            cols = (cols[:, :, None] + strides[axis] * idx[axis][:, None, :]).reshape(
                m, -1
            )
        alphas = multi_indices(d, order)
        values = np.zeros((m, len(alphas), cols.shape[1]))
        for slot, alpha in enumerate(alphas):
            v = [np.ones((m, 1))] + [ders[a][alpha[a]] for a in range(d)]
            values[:, slot] = row_kron_all(v)
        return cols, values


class VariablesPatchSpace(PatchSpace):
    """A structured ``VariablesFE`` patch: its global DOFs are the local coefficients.

    The local functions are the space's basis on the patch's logical square
    (``Y`` in ``[0, 1]^d``, uniform logical cells), the map is the mesh's.

    Args:
        variables: A ``VariablesFE`` on a structured ``Mesh`` (scalar
            coefficients per node; components share ``E``).
        degree: Polynomial degree per direction for the sampling; inferred
            from the basis when ``None``.
    """

    def __init__(self, variables: Any, degree: int | None = None):
        mesh = variables.mesh
        basis = variables.trial_basis
        self.variables = variables
        self.mesh = mesh
        self.dim = int(mesh.dim)
        self.n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells_static))
        self.n_dofs = int(variables.n_nodes_total)
        self.connectivity = np.asarray(variables._connectivity_static.array)
        hermite = getattr(basis, "hermite_order", None)
        if degree is None:
            nb_1d = round(basis.nb_basis ** (1.0 / self.dim))
            degree = 2 * hermite + 1 if hermite is not None else nb_1d - 1
        self.degree = int(degree)
        self.breaks = tuple(np.linspace(0.0, 1.0, n + 1) for n in self.n_cells)
        self._local = basis.local_basis_by_logical
        if hermite is not None:
            self.regularity = int(hermite)
        elif getattr(basis, "spline_regularity", None) is not None:
            self.regularity = int(basis.spline_regularity)
        else:
            self.regularity = 0  # a nodal space: C^0 across its cells

    def map_parts(self) -> tuple:
        """The mesh's map of the logical square.

        Returns:
            ``(f, mapping)``.
        """
        return _logical_map, self.mesh.mapping

    def _cells_of(self, y: np.ndarray) -> tuple:
        """Cell index and unit-cell coordinates of logical points (numpy)."""
        counts = np.array(self.n_cells)
        midx = np.clip(np.floor(y * counts).astype(np.int64), 0, counts - 1)
        cells = np.ravel_multi_index(tuple(midx.T), self.n_cells)
        return cells, midx

    def basis_jets(self, y: np.ndarray, order: int) -> tuple:
        """The patch's basis functions alive at each point and their ``Y``-derivatives.

        Args:
            y: ``(m, d)`` logical points.
            order: Highest total derivative order (at most 2).

        Returns:
            ``(cols (m, nb), values (m, n_alpha, nb))``.
        """
        y = np.atleast_2d(np.asarray(y, dtype=float))
        if self._cell_key() is not None:
            # one program for every patch of the family (meshes/cell_family.py)
            return _many_basis_jets([self], [(0, y)], order)[0]
        cells, midx = self._cells_of(y)
        counts = np.array(self.n_cells, dtype=float)
        m = y.shape[0]
        size = bucket(m) if m else 0  # a few programs (utils/padded_batch.py)
        with concrete_eval():
            jets = _patch_basis_jets(
                self.mesh,
                self._local,
                order,
                scimba.xp.asarray(pad_axis(y, size)),
                scimba.xp.asarray(pad_axis(midx.astype(float), size)),
                scimba.xp.asarray(pad_axis(cells, size)),
                scimba.xp.asarray(counts),
            )
        jets = [np.asarray(j)[:m] for j in jets]
        return self.connectivity[cells], _values_of_jets(jets, self.dim, order)

    def _cell_key(self) -> tuple | None:
        """The basis's cell-family key (its per-cell data kept), or None."""
        from scimba_jax.linear_approximation.meshes import cell_family

        if cell_family.CELL_BATCHING == "group" or not hasattr(
            self._local, "cell_family_key"
        ):
            return None
        key = self._local.cell_family_key(self.mesh)
        if key is not None and getattr(self, "_cell_params", None) is None:
            self._cell_params = np.asarray(self._local.cell_parameters(self.mesh))
        return key


@functools.partial(scimba.jit, static_argnums=(0, 1))
def _cell_basis_jets(key, order, y, midx, params, counts):
    """The jets of ``_patch_basis_jets`` from each point's cell data (any patch)."""
    from scimba_jax.linear_approximation.meshes.cell_family import cell_basis

    def one(big_y, offset, cell_params, counts):
        return _jets(
            lambda z: cell_basis(key, cell_params, z * counts - offset)[:, 0],
            big_y,
            order,
        )

    return scimba.vmap(one)(y, midx, params, counts)


@functools.partial(scimba.jit, static_argnums=(1, 2))
def _patch_basis_jets(mesh, local, order, y, midx, cells, counts):
    """Values, ``Y``-gradients and ``Y``-Hessians of a patch's cell functions."""

    def one(big_y, offset, cell):
        return _jets(
            lambda z: local(z * counts - offset, cell, mesh)[:, 0], big_y, order
        )

    return scimba.vmap(one)(y, midx, cells)


def _jets(f, y, order: int) -> tuple:
    """``f(y)`` and its derivatives up to ``order``, by nested ``jacfwd``."""
    out, g = [f(y)], f
    for _ in range(order):
        g = scimba.jacfwd(g)
        out.append(g(y))
    return tuple(out)


def _values_of_jets(jets: list, dim: int, order: int) -> np.ndarray:
    """``(m, n_alpha, w)`` in :func:`multi_indices` order, from jets by total order."""
    alphas = multi_indices(dim, order)
    values = np.zeros((jets[0].shape[0], len(alphas), jets[0].shape[1]))
    for slot, alpha in enumerate(alphas):
        axes = [a for a in range(dim) for _ in range(alpha[a])]
        values[:, slot] = jets[sum(alpha)][(slice(None), slice(None), *axes)]
    return values


#: Points per call of the batched set-up jets (:func:`_many_basis_jets`), and
#: rows x points of :func:`_many_map_jets`: one shape whatever the mesh, so
#: the programs do not depend on the refinement (basis NOTES).
JET_CHUNK = 4096
MAP_ROWS, MAP_ROW = 64, 64


def _many_basis_jets(spaces: Sequence[Any], requests: list, order: int) -> list:
    """``basis_jets`` of ``(patch, points)`` requests, a cell family in few calls."""
    out = [None] * len(requests)
    families: dict = {}
    for i, (p, y) in enumerate(requests):
        space = spaces[p]
        key = (
            space._cell_key()
            if type(space).basis_jets is VariablesPatchSpace.basis_jets
            else None
        )
        if key is None:
            out[i] = space.basis_jets(y, order)
        else:
            families.setdefault((key, space.dim), []).append(i)
    for (key, dim), members in families.items():
        parts, cell_lists = [], []
        for i in members:
            p, y = requests[i]
            space = spaces[p]
            y = np.atleast_2d(np.asarray(y, dtype=float))
            cells, midx = space._cells_of(y)
            counts = np.broadcast_to(np.array(space.n_cells, float), (y.shape[0], dim))
            parts.append((y, midx.astype(float), space._cell_params[cells], counts))
            cell_lists.append(cells)
        joined = [np.concatenate(a) for a in zip(*parts)]
        n = joined[0].shape[0]
        size = JET_CHUNK if n else 0  # (an empty request: one empty call)
        chunks = []
        with concrete_eval():
            for start in range(0, max(n, 1), JET_CHUNK):
                args = [
                    scimba.xp.asarray(pad_axis(a[start : start + JET_CHUNK], size))
                    for a in joined
                ]
                jets = _cell_basis_jets(key, order, *args)
                chunks.append(
                    [np.asarray(j)[: max(min(size, n - start), 0)] for j in jets]
                )
        jets = [np.concatenate(j) for j in zip(*chunks)]
        start = 0
        for i, (y, *_), cells in zip(members, parts, cell_lists):
            p, m = requests[i][0], y.shape[0]
            piece = [j[start : start + m] for j in jets]
            start += m
            out[i] = (spaces[p].connectivity[cells], _values_of_jets(piece, dim, order))
    return out


def _many_map_jets(spaces: Sequence[PatchSpace], requests: list) -> list:
    """``map_jets`` of ``(patch, points)`` requests, stacked maps in few calls."""
    out = [None] * len(requests)
    groups: dict = {}
    for i, (p, y) in enumerate(requests):
        space = spaces[p]
        y = np.asarray(y, dtype=float)
        stacked = None
        if y.shape[0] and type(space).map_jets is PatchSpace.map_jets:
            stacked = space._stacked_map()
        if stacked is None:
            out[i] = space.map_jets(y)
            continue
        f, treedef, leaves = stacked
        key = (f, treedef, tuple((a.shape, a.dtype.str) for a in leaves))
        groups.setdefault(key, {}).setdefault(p, (leaves, []))[1].append((i, y))
    for (f, treedef, _), patches in groups.items():
        # every request of a patch end to end, then rows of MAP_ROW points
        # (a row per request left most of the program's points as padding)
        joined = {
            p: np.concatenate([y for _, y in reqs]) for p, (_, reqs) in patches.items()
        }
        rows = [
            (p, s, joined[p][s : s + MAP_ROW], leaves)
            for p, (leaves, _) in patches.items()
            for s in range(0, joined[p].shape[0], MAP_ROW)
        ]
        pieces: dict = {}
        for c in range(0, len(rows), MAP_ROWS):
            chunk = rows[c : c + MAP_ROWS]
            full = chunk + [chunk[-1]] * (MAP_ROWS - len(chunk))
            y = np.empty((MAP_ROWS, MAP_ROW, full[0][2].shape[1]))
            for k, r in enumerate(full):  # each row padded by its last point
                y[k, : r[2].shape[0]] = r[2]
                y[k, r[2].shape[0] :] = r[2][-1]
            args = scimba.tree_util.tree_unflatten(
                treedef,
                [
                    scimba.xp.asarray(np.stack([r[3][k] for r in full]))
                    for k in range(len(full[0][3]))
                ],
            )
            with concrete_eval():
                jets = [np.asarray(a) for a in _rows_map_jets(f, args, y)]
            for r, (p, _, ys, _) in enumerate(chunk):
                pieces.setdefault(p, []).append(
                    tuple(a[r, : ys.shape[0]] for a in jets)
                )
        for p, (_, reqs) in patches.items():
            whole = [np.concatenate(a) for a in zip(*pieces[p])]
            start = 0
            for i, y in reqs:
                out[i] = tuple(a[start : start + y.shape[0]] for a in whole)
                start += y.shape[0]
    return out


class VectorVariablesPatchSpace(VariablesPatchSpace):
    """A structured ``VariablesVectorElement`` patch (RT, Nedelec): traces only.

    Its functions are the space's global (signed, Piola-mapped) vector
    functions; the builder reads their normal (H(div)) or tangential
    (H(curl)) trace at the interface points, by ``trace_values``.

    Args:
        variables: A ``VariablesVectorElement`` on a structured ``Mesh``.
    """

    def __init__(self, variables: Any):
        mesh = variables.mesh
        self.variables = variables
        self.mesh = mesh
        self.dim = int(mesh.dim)
        self.n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells_static))
        self.n_dofs = int(variables.n_nodes_total)
        self.connectivity = np.asarray(variables._connectivity_static.array)
        declared = getattr(variables.trial_basis, "spline_order", None)
        if declared is not None:  # a spline de Rham space: 2p(p+1) functions
            self.degree = int(np.max(declared))
        else:
            self.degree = int(round(variables.trial_basis.nb_basis ** (1.0 / self.dim)))
        self.breaks = tuple(np.linspace(0.0, 1.0, n + 1) for n in self.n_cells)

    def basis_jets(self, y: np.ndarray, order: int) -> tuple:
        """Refused: a vector element is glued by its traces.

        Args:
            y: Unused.
            order: Unused.

        Returns:
            Nothing: it raises.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "a vector element is glued by its normal or tangential trace: use "
            "InterfaceSpec(kind='normal' or 'tangential')."
        )

    def trace_values(self, y: np.ndarray) -> tuple:
        """The vector functions alive at each point, physical components.

        Args:
            y: ``(m, d)`` logical points.

        Returns:
            ``(cols (m, nb), values (m, D, nb))``.
        """
        y = np.atleast_2d(np.asarray(y, dtype=float))
        cells, midx = self._cells_of(y)
        counts = np.array(self.n_cells, dtype=float)
        with concrete_eval():
            values = _vector_values(
                self.variables,
                scimba.xp.asarray(y),
                scimba.xp.asarray(midx.astype(float)),
                scimba.xp.asarray(cells),
                scimba.xp.asarray(counts),
            )
        return self.connectivity[cells], np.swapaxes(np.asarray(values), 1, 2)


@scimba.jit
def _vector_values(variables, y, midx, cells, counts):
    """Signed physical shape functions of a vector space at logical points."""
    basis = variables.trial_basis
    mapping = variables.mesh.mapping

    def one(big_y, offset, cell):
        x = mapping.local_mapping(big_y[scimba.xp.newaxis, :])[0]
        values = basis.at_unit_cell_point(cell, big_y * counts - offset)(x)
        return values * variables.signs[cell][:, None]

    return scimba.vmap(one)(y, midx, cells)


class _CellPatchSpace(PatchSpace):
    """One cell of a structured space as a patch (its ``nb_basis`` local functions)."""

    def __init__(self, variables: Any, cell: int, degree: int):
        self.variables = variables
        self.mesh = variables.mesh
        self.cell = int(cell)
        self.dim = int(self.mesh.dim)
        self.n_dofs = int(variables.trial_basis.nb_basis)
        self.degree = int(degree)
        self.breaks = tuple(np.array([0.0, 1.0]) for _ in range(self.dim))
        self._local = variables.trial_basis.local_basis_by_logical

    def map_parts(self) -> tuple:
        """The cell's map of the unit square.

        Returns:
            ``(f, (mesh, cell))``.
        """
        return _cell_map, (self.mesh, scimba.xp.asarray(self.cell))

    def basis_jets(self, y: np.ndarray, order: int) -> tuple:
        """The cell's local functions and their unit-cell derivatives.

        Args:
            y: ``(m, d)`` unit-cell points.
            order: Highest total derivative order (at most 2).

        Returns:
            ``(cols (m, nb), values (m, n_alpha, nb))``.
        """
        y = np.atleast_2d(np.asarray(y, dtype=float))
        m = y.shape[0]
        ones = np.ones(self.dim)
        with concrete_eval():
            jets = _patch_basis_jets(
                self.mesh,
                self._local,
                order,
                scimba.xp.asarray(y),
                scimba.xp.asarray(np.zeros_like(y)),
                scimba.xp.asarray(np.full(m, self.cell)),
                scimba.xp.asarray(ones),
            )
        jets = [np.asarray(j) for j in jets]
        alphas = multi_indices(self.dim, order)
        values = np.zeros((m, len(alphas), self.n_dofs))
        for slot, alpha in enumerate(alphas):
            axes = [a for a in range(self.dim) for _ in range(alpha[a])]
            values[:, slot] = jets[sum(alpha)][(slice(None), slice(None), *axes)]
        cols = np.broadcast_to(np.arange(self.n_dofs), (m, self.n_dofs))
        return cols, values


# ── Interfaces ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class InterfaceSpec:
    """A side of one patch glued to a side of another, whole or a segment.

    Attributes:
        patch_a: First patch.
        side_a: Its side, ``(axis, is_max)`` of ``[0, 1]^d``.
        patch_b: Second patch.
        side_b: Its side.
        order: The continuity ``k`` imposed (``C^k``: physical jets up to ``k``).
        kind: ``"jets"`` (scalar spaces, physical jets), ``"normal"`` (the
            normal trace, H(div)) or ``"tangential"`` (H(curl)).
        range_a: 2D: the segment ``(w0, w1)`` of side ``a``'s tangential
            parameter; ``None``: the whole side, sampled on side ``a``'s cells
            (the rows of before the segments, bit for bit).
        alpha: With ``range_a``: side ``b``'s tangential parameter is
            ``alpha * w + beta`` on the segment (``w`` side ``a``'s). The rows
            are sampled on the cells of the union of both sides' breaks there
            (equal or nested), side ``b``'s points start from this affine
            map (checked by their images).
        beta: See ``alpha``.
    """

    patch_a: int
    side_a: tuple
    patch_b: int
    side_b: tuple
    order: int = 0
    kind: str = "jets"
    range_a: tuple | None = None
    alpha: float | None = None
    beta: float | None = None


def block_interfaces(block_mesh: Any, order: int = 0, kind: str = "jets") -> list:
    """The interfaces of a block-structured mesh's macro-mesh, as specs.

    Args:
        block_mesh: A ``BlockStructuredMesh``.
        order: The continuity imposed on each.
        kind: The kind of rows (see :class:`InterfaceSpec`).

    Returns:
        One :class:`InterfaceSpec` per interface face.
    """
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        macro_face_side,
    )

    dim = int(block_mesh.macro.dim)
    if hasattr(block_mesh.macro, "require_whole_edges"):
        block_mesh.macro.require_whole_edges("block_interfaces")
    out = []
    for p, e_p, q, e_q in np.asarray(block_mesh.macro.interface_faces):
        out.append(
            InterfaceSpec(
                int(p),
                macro_face_side(dim, int(e_p)),
                int(q),
                macro_face_side(dim, int(e_q)),
                int(order),
                kind,
            )
        )
    return out


def segment_interfaces(block_mesh: Any, order: int = 0, kind: str = "jets") -> list:
    """The segments of a segment block mesh, as specs with their affine maps.

    One :class:`InterfaceSpec` per row of ``macro.segments`` (whole or partial
    sides), with ``range_a`` and ``(alpha, beta)`` in the parameters of the
    MACRO maps (the spline parameter ``u`` of each patch, before the
    piecewise-affine ``phi`` of its breaks): the spaces they are read with are
    patches on that parameter (:class:`FieldPatchSpace` of the spline knots).

    Args:
        block_mesh: A ``BlockStructuredMesh`` of a ``MacroMesh.from_segments``.
        order: The continuity imposed on each.
        kind: The kind of rows (see :class:`InterfaceSpec`).

    Returns:
        One spec per segment, in the segment table's order.

    Raises:
        ValueError: If the macro-mesh has no segment table, or is not 2D.
    """
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        macro_face_side,
    )
    from scimba_jax.mapping.macro_mesh import EDGE_TANGENT_AXIS

    macro = block_mesh.macro
    if getattr(macro, "segments", None) is None or int(macro.dim) != 2:
        raise ValueError("segment_interfaces reads a 2D segment macro-mesh.")
    out = []
    for pa, sa, a0, a1, pb, sb, b0, b1, rev in np.asarray(macro.segments):
        wa = macro.macro_breaks[int(pa)][EDGE_TANGENT_AXIS[int(sa)]]
        wb = macro.macro_breaks[int(pb)][EDGE_TANGENT_AXIS[int(sb)]]
        lo_a, hi_a, lo_b, hi_b = wa[a0], wa[a1], wb[b0], wb[b1]
        alpha = (hi_b - lo_b) / (hi_a - lo_a) * (-1.0 if rev else 1.0)
        beta = (hi_b if rev else lo_b) - alpha * lo_a
        out.append(
            InterfaceSpec(
                int(pa),
                macro_face_side(2, int(sa)),
                int(pb),
                macro_face_side(2, int(sb)),
                int(order),
                kind,
                (float(lo_a), float(hi_a)),
                float(alpha),
                float(beta),
            )
        )
    return out


def cell_patch_spaces(variables: Any, order: int = 0) -> tuple:
    """The cells of a structured space as patches, and their interior faces.

    The limit of one-cell patches (a JOREK-like mesh): each cell's
    ``nb_basis`` local functions are glued to its neighbours'.

    Args:
        variables: A ``VariablesFE`` on a structured ``Mesh``.
        order: The continuity imposed across each interior face.

    Returns:
        ``(spaces, interfaces)``.
    """
    mesh = variables.mesh
    dim = int(mesh.dim)
    n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells_static))
    basis = variables.trial_basis
    hermite = getattr(basis, "hermite_order", None)
    nb_1d = round(basis.nb_basis ** (1.0 / dim))
    degree = 2 * hermite + 1 if hermite is not None else nb_1d - 1
    spaces = [
        _CellPatchSpace(variables, c, degree) for c in range(int(np.prod(n_cells)))
    ]
    interfaces = []
    for c in range(int(np.prod(n_cells))):
        midx = np.unravel_index(c, n_cells)
        for axis in range(dim):
            if midx[axis] + 1 < n_cells[axis]:
                nxt = list(midx)
                nxt[axis] += 1
                other = int(np.ravel_multi_index(tuple(nxt), n_cells))
                interfaces.append(
                    InterfaceSpec(c, (axis, True), other, (axis, False), order)
                )
    return spaces, interfaces


# ── Physical jets by the chain rule ────────────────────────────────────────


def _physical_jets(
    values: Any, jac: Any, hess: Any, dim: int, order: int, lib: Any = np
) -> Any:
    """Physical derivatives of the local functions from their parametric ones."""
    if order > 2:
        raise NotImplementedError("physical jets above order 2 (C^3) are not written.")
    alphas = multi_indices(dim, order)
    slot = {a: i for i, a in enumerate(alphas)}
    rows = [values[:, slot[(0,) * dim]]]
    if order == 0:
        return lib.stack(rows, axis=1)
    unit = [tuple(int(b == a) for b in range(dim)) for a in range(dim)]
    grad_y = lib.stack([values[:, slot[u]] for u in unit], axis=1)  # (m, d, w)
    inv = lib.linalg.inv(jac)  # (m, d, d): inv[a, c] = dy_a / dx_c
    grad_x = lib.einsum("mac,maw->mcw", inv, grad_y)
    rows.extend(grad_x[:, c] for c in range(dim))
    if order == 2:
        hess_y = lib.stack(
            [
                lib.stack(
                    [
                        values[
                            :, slot[tuple(unit[a][i] + unit[b][i] for i in range(dim))]
                        ]
                        for b in range(dim)
                    ],
                    axis=1,
                )
                for a in range(dim)
            ],
            axis=1,
        )  # (m, d, d, w)
        corrected = hess_y - lib.einsum("mcw,mcab->mabw", grad_x, hess)
        hess_x = lib.einsum("mac,mabw,mbe->mcew", inv, corrected, inv)
        rows.extend(hess_x[:, a, b] for a in range(dim) for b in range(a, dim))
    return lib.stack(rows, axis=1)


def _gauss_on_cells(breaks: np.ndarray, n: int) -> np.ndarray:
    """``n`` Gauss-Legendre points per cell of ``breaks``."""
    g, _ = np.polynomial.legendre.leggauss(n)
    g = 0.5 * (g + 1.0)
    lo, hi = breaks[:-1, None], breaks[1:, None]
    return (lo + (hi - lo) * g[None, :]).reshape(-1)


def _side_points(space: PatchSpace, side: tuple, per_cell: int, rng=None, n_random=0):
    """Points of one side: Gauss points per side cell, or random ones."""
    axis, is_max = side
    tangential = [a for a in range(space.dim) if a != axis]
    if rng is not None:
        t = rng.random((n_random, len(tangential)))
    else:
        grids = [
            _gauss_on_cells(np.asarray(space.breaks[a]), per_cell) for a in tangential
        ]
        mesh = np.meshgrid(*grids, indexing="ij") if grids else []
        t = (
            np.stack([g.reshape(-1) for g in mesh], axis=1)
            if grids
            else np.zeros((1, 0))
        )
    y = np.zeros((t.shape[0], space.dim))
    y[:, tangential] = t
    y[:, axis] = 1.0 if is_max else 0.0
    return y


def _segment_breaks(spaces, spec: InterfaceSpec) -> np.ndarray:
    """2D: the union of both sides' breaks on a segment, in side ``a``'s parameter."""
    a, b = spaces[spec.patch_a], spaces[spec.patch_b]
    lo, hi = sorted(float(w) for w in spec.range_a)
    w = [np.asarray(a.breaks[1 - spec.side_a[0]], dtype=float)]
    if spec.alpha is not None:
        w_b = np.asarray(b.breaks[1 - spec.side_b[0]], dtype=float)
        w.append((w_b - spec.beta) / spec.alpha)
    w = np.sort(np.concatenate(w))
    tol = 1e-10 * (hi - lo)
    w = w[(w > lo + tol) & (w < hi - tol)]
    if w.size:  # a break of one side repeated by the other (round-off)
        w = w[np.r_[True, np.diff(w) > tol]]
    return np.r_[lo, w, hi]


def _interface_points(spaces, spec: InterfaceSpec, per_cell: int, rng=None, n_random=0):
    """Side ``a``'s sample points of an interface: whole side, or a segment.

    A whole side (``range_a`` None) is :func:`_side_points` of side ``a``; a
    segment is sampled on the union of both sides' breaks on it (Gauss), or
    at random points of the segment.
    """
    a = spaces[spec.patch_a]
    if spec.range_a is None:
        return _side_points(a, spec.side_a, per_cell, rng, n_random)
    if a.dim != 2:
        raise NotImplementedError("interface segments (range_a) are 2D.")
    axis, is_max = spec.side_a
    lo, hi = sorted(float(w) for w in spec.range_a)
    if rng is not None:
        t = lo + (hi - lo) * rng.random(n_random)
    else:
        t = _gauss_on_cells(_segment_breaks(spaces, spec), per_cell)
    y = np.zeros((t.shape[0], 2))
    y[:, 1 - axis] = t
    y[:, axis] = 1.0 if is_max else 0.0
    return y


#: Two sides are the same curve when their images agree to this, relative to the
#: size of the images: the tolerance of the gluing fits (``interface_gluing``'s
#: ``tol``). Two splines fitted on their own to one curve differ by the fit's
#: noise, 1e-10 to 1e-9 of the domain; a fixed 1e-10 refused MAST-U refine 3,
#: where finer sample points found a spot 2.8e-10 off (basis NOTES).
SAME_CURVE_TOL = 1e-8


def _newton_on_side(space, tangential, x, y, n_newton, tol, scale):
    """Gauss-Newton on the tangential coordinates from ``y``: ``(y, jets)`` or None."""
    for _ in range(n_newton):
        jets = space.map_jets(y)
        r = jets[0] - x
        if np.abs(r).max() <= tol * scale:
            return y, jets
        jt = jets[1][:, :, tangential]  # (m, D, d - 1)
        delta = -np.einsum("mtc,mc->mt", np.linalg.pinv(jt), r)
        y[:, tangential] = np.clip(y[:, tangential] + delta, 0.0, 1.0)
    jets = space.map_jets(y)
    if np.abs(jets[0] - x).max() > SAME_CURVE_TOL * scale:
        return None
    return y, jets


def _affine_start(space: PatchSpace, side: tuple, fit: Any, s: np.ndarray) -> Any:
    """Side ``side``'s points at tangential parameters ``[1, s] @ fit`` (or None)."""
    if fit is None:
        return None
    axis, is_max = side
    tangential = [a for a in range(space.dim) if a != axis]
    y = np.zeros((s.shape[0], space.dim))
    y[:, tangential] = np.clip(np.hstack([np.ones((s.shape[0], 1)), s]) @ fit, 0.0, 1.0)
    y[:, axis] = 1.0 if is_max else 0.0
    return y


def _matched(
    space: PatchSpace,
    side: tuple,
    x: np.ndarray,
    start: Any = None,
    n_newton: int = 30,
    tol: float = 1e-13,
    guess: Any = None,
) -> tuple:
    """:func:`_match_points` and ``space.map_jets`` there."""
    axis, _ = side
    tangential = [a for a in range(space.dim) if a != axis]
    scale = max(1.0, float(np.abs(x).max()))
    if guess is not None:
        jets = space.map_jets(guess)
        if np.abs(jets[0] - x).max() <= tol * scale:
            return np.array(guess, dtype=float), jets
    if start is not None:
        found = _newton_on_side(
            space, tangential, x, np.array(start, dtype=float), n_newton, tol, scale
        )
        if found is not None:
            return found
    seeds = _side_points(space, side, 4)
    xs, _, _ = space.map_jets(seeds)
    d2 = ((x[:, None, :] - xs[None, :, :]) ** 2).sum(-1)
    y = seeds[np.argmin(d2, axis=1)].copy()
    found = _newton_on_side(space, tangential, x, y, n_newton, tol, scale)
    if found is None:
        fx, _, _ = space.map_jets(y)
        err = np.abs(fx - x).max()
        raise ValueError(
            f"a point of one side of the interface has no preimage on the other "
            f"side (distance {err:.2e}): the two sides are not the same curve."
        )
    return found


def _match_points(
    space: PatchSpace,
    side: tuple,
    x: np.ndarray,
    n_newton: int = 30,
    tol: float = 1e-13,
    start: Any = None,
) -> np.ndarray:
    """Points of ``side`` of ``space`` whose images are ``x`` (Gauss-Newton)."""
    return _matched(space, side, x, start, n_newton, tol)[0]


def _fit_of(gluing: Any, index: int) -> Any:
    """The affine change of parameter of interface ``index``, if known."""
    if gluing is None:
        return None
    return getattr(gluing[index], "fit", None)


def _spec_fit(spec: InterfaceSpec, gluing: Any, index: int) -> Any:
    """The segment's affine map (``alpha``, ``beta``), else the gluing's fit."""
    if spec.alpha is not None:
        return np.array([[spec.beta], [spec.alpha]], dtype=float)
    return _fit_of(gluing, index)


def _side_b_points(spaces, spec: InterfaceSpec, y_a, x_a, fit=None) -> tuple:
    """Side ``b``'s points of the images ``x_a`` of ``y_a``, and its jets there."""
    b = spaces[spec.patch_b]
    tang_a = [k for k in range(spaces[spec.patch_a].dim) if k != spec.side_a[0]]
    start = _affine_start(b, spec.side_b, fit, y_a[:, tang_a])
    # the same parameter along the interface (two elements of one patch, a
    # hairpin edge where Gauss-Newton falls in a local minimum)
    guess = None
    if spaces[spec.patch_a].dim == b.dim:
        guess = _affine_start(
            b,
            spec.side_b,
            np.vstack([np.zeros((1, b.dim - 1)), np.eye(b.dim - 1)]),
            y_a[:, tang_a],
        )
    return _matched(b, spec.side_b, x_a, start, guess=guess)


def interface_jumps(
    spaces: Sequence[PatchSpace],
    interfaces: Sequence[InterfaceSpec],
    local: Sequence[Any],
    n_points: int = 20,
    seed: int = 0,
    gluing: Sequence[Any] | None = None,
) -> np.ndarray:
    """The jumps of a glued scalar field and of its gradient across interfaces.

    At random points of each interface (side ``a``, matched on side ``b``),
    the physical value and gradient of both sides, by the chain rule.

    Args:
        spaces: The patches (scalar :class:`PatchSpace`).
        interfaces: The interfaces.
        local: Per patch, its local coefficients (``E g``, ``(n_p,)``).
        n_points: Random points per interface.
        seed: Seed of the points.
        gluing: Per interface, its :class:`InterfaceGluing` (the report's
            ``gluing``), or None: the points of side ``b`` start from its
            affine change of parameter when it has one.

    Returns:
        ``(n_interfaces, 2)``: per interface, the largest jump of the value
        and of the gradient, each relative to its largest size on side ``a``.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((len(interfaces), 2))
    for k, spec in enumerate(interfaces):
        a, b = spaces[spec.patch_a], spaces[spec.patch_b]
        y_a = _interface_points(spaces, spec, 0, rng, n_points)
        jets_a = a.map_jets(y_a)
        y_b, jets_b = _side_b_points(
            spaces, spec, y_a, jets_a[0], _spec_fit(spec, gluing, k)
        )
        sides = []
        for space, coefficients, y, (_, jac, hess) in (
            (a, local[spec.patch_a], y_a, jets_a),
            (b, local[spec.patch_b], y_b, jets_b),
        ):
            cols, values = space.basis_jets(y, 1)
            phys = _physical_jets(values, jac, hess, space.dim, 1)
            sides.append(
                np.einsum(
                    "mrw,mw->mr", phys, np.asarray(coefficients).reshape(-1)[cols]
                )
            )
        gap = np.abs(sides[0] - sides[1])
        size = np.maximum(np.abs(sides[0]).max(axis=0), 1e-300)
        out[k] = (gap[:, 0].max() / size[0], gap[:, 1:].max() / size[1:].max())
    return out


def _side_frame(jac: np.ndarray, side: tuple, kind: str) -> np.ndarray:
    """``(m, n_rows, D)``: the unit normal, or the unit tangents, of a side."""
    axis, _ = side
    dim = jac.shape[2]
    tangents = jac[:, :, [a for a in range(dim) if a != axis]]  # (m, D, d - 1)
    if kind == "tangential":
        frame = np.swapaxes(tangents, 1, 2)
    elif dim == 2:
        t = tangents[:, :, 0]
        frame = np.stack([t[:, 1], -t[:, 0]], axis=1)[:, None, :]
    else:
        frame = np.cross(tangents[:, :, 0], tangents[:, :, 1])[:, None, :]
    return frame / np.linalg.norm(frame, axis=2, keepdims=True)


def _interface_rows(spaces, offsets, spec: InterfaceSpec, y_a, fit=None, known=None):
    """The constraint rows of one interface (COO triplets, rows numbered from 0)."""
    a, b = spaces[spec.patch_a], spaces[spec.patch_b]
    k = int(spec.order)
    if known is None:
        jets_a = a.map_jets(y_a)
        y_b, jets_b = _side_b_points(spaces, spec, y_a, jets_a[0], fit)
        basis_a = basis_b = None
    else:
        jets_a, y_b, jets_b, basis_a, basis_b = known
    _, j_a, h_a = jets_a
    _, j_b, h_b = jets_b
    if spec.kind == "jets":
        cols_a, val_a = a.basis_jets(y_a, k) if basis_a is None else basis_a
        cols_b, val_b = b.basis_jets(y_b, k) if basis_b is None else basis_b
        phys_a = _physical_jets(val_a, j_a, h_a, a.dim, k)
        phys_b = _physical_jets(val_b, j_b, h_b, b.dim, k)
        m, n_rows = phys_a.shape[:2]
        # A cell's physical size, so that a derivative row does not dominate.
        size = np.array([len(br) - 1 for br in a.breaks], dtype=float)
        h = np.max(np.linalg.norm(j_a, axis=1) / size[None, :], axis=1)  # (m,)
        order_of_row = np.concatenate(
            [[0]]
            + [[1] * a.dim] * (k >= 1)
            + [[2] * (a.dim * (a.dim + 1) // 2)] * (k >= 2)
        ).astype(int)
        scale = h[:, None] ** order_of_row[None, :]  # (m, n_rows)
    elif spec.kind in ("normal", "tangential"):
        # One frame for both sides: side a's normal or tangents at x.
        frame = _side_frame(j_a, spec.side_a, spec.kind)
        cols_a, vec_a = a.trace_values(y_a)
        cols_b, vec_b = b.trace_values(y_b)
        phys_a = np.einsum("mrc,mcw->mrw", frame, vec_a)
        phys_b = np.einsum("mrc,mcw->mrw", frame, vec_b)
        m, n_rows = phys_a.shape[:2]
        scale = np.ones((m, n_rows))
    else:
        raise ValueError(f"unknown interface kind {spec.kind!r}")
    rows_a = (phys_a * scale[:, :, None]).reshape(m * n_rows, -1)
    rows_b = (phys_b * scale[:, :, None]).reshape(m * n_rows, -1)
    norm = np.maximum(
        np.abs(rows_a).max(axis=1, initial=0.0), np.abs(rows_b).max(axis=1, initial=0.0)
    )
    norm = np.where(norm > 0.0, norm, 1.0)
    rows_a /= norm[:, None]
    rows_b /= norm[:, None]
    # Functions that vanish on the side to rounding (the third layer of a
    # spline) read 1e-17, not 0: dropped, else they couple every cluster.
    rows_a[np.abs(rows_a) < 1e-14] = 0.0
    rows_b[np.abs(rows_b) < 1e-14] = 0.0
    ca = np.repeat(cols_a, n_rows, axis=0) + offsets[spec.patch_a]
    cb = np.repeat(cols_b, n_rows, axis=0) + offsets[spec.patch_b]
    r = np.arange(m * n_rows)
    rr = np.concatenate([np.repeat(r, ca.shape[1]), np.repeat(r, cb.shape[1])])
    cc = np.concatenate([ca.reshape(-1), cb.reshape(-1)])
    vv = np.concatenate([rows_a.reshape(-1), -rows_b.reshape(-1)])
    tangential = [axis for axis in range(a.dim) if axis != spec.side_a[0]]
    positions = np.repeat(y_a[:, tangential], n_rows, axis=0)
    return rr, cc, vv, m * n_rows, positions


def _batched_side_b(
    spaces: Sequence[PatchSpace],
    specs: list,
    ys_a: list,
    xs_a: list,
    fits: list,
    tol: float = 1e-13,
) -> list:
    """:func:`_side_b_points` of many interfaces, the maps evaluated in few calls."""
    guesses, starts = [], []
    for spec, y_a, fit in zip(specs, ys_a, fits):
        b = spaces[spec.patch_b]
        tang_a = [k for k in range(spaces[spec.patch_a].dim) if k != spec.side_a[0]]
        starts.append(_affine_start(b, spec.side_b, fit, y_a[:, tang_a]))
        same = spaces[spec.patch_a].dim == b.dim
        identity = np.vstack([np.zeros((1, b.dim - 1)), np.eye(b.dim - 1)])
        guesses.append(
            _affine_start(b, spec.side_b, identity, y_a[:, tang_a]) if same else None
        )
    out = [None] * len(specs)
    for candidates in (guesses, starts):
        pending = [
            i for i in range(len(specs)) if out[i] is None and candidates[i] is not None
        ]
        jets = _many_map_jets(
            spaces, [(specs[i].patch_b, candidates[i]) for i in pending]
        )
        for i, found in zip(pending, jets):
            scale = max(1.0, float(np.abs(xs_a[i]).max()))
            if np.abs(found[0] - xs_a[i]).max() <= tol * scale:
                out[i] = (np.array(candidates[i], dtype=float), found)
    # Gauss-Newton as _matched runs it (from the affine start, else from the
    # nearest seeds), every pending interface's iteration in one call
    pending = [i for i in range(len(specs)) if out[i] is None]
    seeded = [i for i in pending if starts[i] is None]
    seeds = [_side_points(spaces[specs[i].patch_b], specs[i].side_b, 4) for i in seeded]
    near = dict(zip(seeded, seeds))
    for i, (x_s, _, _) in zip(
        seeded,
        _many_map_jets(spaces, [(specs[i].patch_b, s) for i, s in zip(seeded, seeds)]),
    ):
        d2 = ((xs_a[i][:, None, :] - x_s[None, :, :]) ** 2).sum(-1)
        near[i] = near[i][np.argmin(d2, axis=1)].copy()
    found = _batched_newton(
        spaces,
        [specs[i] for i in pending],
        [xs_a[i] for i in pending],
        [
            np.array(starts[i] if starts[i] is not None else near[i], float)
            for i in pending
        ],
    )
    for i, hit in zip(pending, found):
        out[i] = hit
    for i, spec in enumerate(specs):
        if out[i] is None:  # the full path (and its error)
            out[i] = _side_b_points(spaces, spec, ys_a[i], xs_a[i], fits[i])
    return out


def _batched_newton(
    spaces: Sequence,
    specs: Sequence,
    xs: list,
    ys: list,
    n_newton: int = 30,
    tol: float = 1e-13,
) -> list:
    """:func:`_newton_on_side` of many sides ``b``, their maps' jets in few calls."""
    out = [None] * len(specs)
    scale = [max(1.0, float(np.abs(x).max())) for x in xs]
    active = list(range(len(specs)))
    for step in range(n_newton + 1):
        if not active:
            break
        jets = _many_map_jets(spaces, [(specs[i].patch_b, ys[i]) for i in active])
        still = []
        for i, j in zip(active, jets):
            r = j[0] - xs[i]
            if step == n_newton:  # the final check of _newton_on_side
                if np.abs(r).max() <= SAME_CURVE_TOL * scale[i]:
                    out[i] = (ys[i], j)
                continue
            if np.abs(r).max() <= tol * scale[i]:
                out[i] = (ys[i], j)
                continue
            tangential = [a for a in range(ys[i].shape[1]) if a != specs[i].side_b[0]]
            delta = -np.einsum("mtc,mc->mt", np.linalg.pinv(j[1][:, :, tangential]), r)
            ys[i][:, tangential] = np.clip(ys[i][:, tangential] + delta, 0.0, 1.0)
            still.append(i)
        active = still
    return out


def _batched_jets(
    spaces: Sequence[PatchSpace],
    interfaces: Sequence[InterfaceSpec],
    points_a: list,
    gluing: Sequence[Any] | None,
) -> dict:
    """Per ``"jets"`` interface, the map and basis jets of its two sides."""
    ks = [k for k, spec in enumerate(interfaces) if spec.kind == "jets"]
    if not ks:
        return {}
    specs = [interfaces[k] for k in ks]
    ys_a = [points_a[k] for k in ks]
    jets_a = _many_map_jets(spaces, [(s.patch_a, y) for s, y in zip(specs, ys_a)])
    side_b = _batched_side_b(
        spaces,
        specs,
        ys_a,
        [j[0] for j in jets_a],
        [_spec_fit(interfaces[k], gluing, k) for k in ks],
    )
    basis = {}
    for order in sorted({int(s.order) for s in specs}):
        slots = [i for i, s in enumerate(specs) if int(s.order) == order]
        requests = [(specs[i].patch_a, ys_a[i]) for i in slots]
        requests += [(specs[i].patch_b, side_b[i][0]) for i in slots]
        found = _many_basis_jets(spaces, requests, order)
        for j, i in enumerate(slots):
            basis[i] = (found[j], found[len(slots) + j])
    return {
        k: (jets_a[i], side_b[i][0], side_b[i][1], *basis[i]) for i, k in enumerate(ks)
    }


def continuity_constraints(
    spaces: Sequence[PatchSpace],
    interfaces: Sequence[InterfaceSpec],
    per_cell: Any = None,
    rng: Any = None,
    n_random: int = 0,
    return_layout: bool = False,
    points: Sequence[Any] = (),
    gluing: Sequence[Any] | None = None,
) -> Any:
    """The constraint matrix ``C`` (``C c = 0`` on the glued space), sparse.

    Args:
        spaces: The patches.
        interfaces: The interfaces and their continuity orders.
        per_cell: Sample points per side cell (per tangential direction), one
            for every interface or one per interface; ``degree + 2`` by
            default (the traces are polynomials of the degree when the two
            sides' parametrisations of the side agree affinely).
        rng: A ``numpy`` generator: sample ``n_random`` random points per
            interface instead (the a posteriori check).
        n_random: With ``rng``.
        return_layout: Also return where each row was sampled (for the
            vertex-then-edge clusters of :func:`extraction_from_constraints`).
        points: Point conditions at singular points (plan 2.9), objects with
            a ``rows(spaces, offsets, per_cell, rng, n_random)`` method
            (:class:`~...singular_points.VertexSpec`,
            :class:`~...singular_points.PoleSpec`); their rows follow the
            interfaces', labelled ``len(interfaces) + j``.
        gluing: Per interface, its :class:`InterfaceGluing` (or None): the
            points of side ``b`` start from its affine change of parameter
            (``fit``), checked by their images, Gauss-Newton otherwise.

    Returns:
        A scipy CSR matrix ``(n_rows, sum n_p)``; with ``return_layout``,
        ``(matrix, (interface (n_rows,), position (n_rows, d - 1)))``, the
        position being the tangential reference coordinates on side ``a``
        (zero for a point condition).
    """
    import scipy.sparse as sp

    offsets = np.concatenate([[0], np.cumsum([s.n_dofs for s in spaces])]).astype(
        np.int64
    )
    if per_cell is None or np.isscalar(per_cell):
        per_cell = [per_cell] * len(interfaces)
    rows, cols, vals, labels, places = [], [], [], [], []
    start = 0
    # the points first, in order (the random draws as one interface at a time)
    points_a = [
        _interface_points(
            spaces,
            spec,
            n or (max(spaces[spec.patch_a].degree, spaces[spec.patch_b].degree) + 2),
            rng,
            n_random,
        )
        for spec, n in zip(interfaces, per_cell)
    ]
    known = _batched_jets(spaces, interfaces, points_a, gluing)
    for index, spec in enumerate(interfaces):
        r, c, v, count, where = _interface_rows(
            spaces,
            offsets,
            spec,
            points_a[index],
            _spec_fit(spec, gluing, index),
            known.get(index),
        )
        rows.append(r + start)
        cols.append(c)
        vals.append(v)
        labels.append(np.full(count, index, dtype=np.int64))
        places.append(where)
        start += count
    for j, point in enumerate(points):
        r, c, v, count, where = point.rows(spaces, offsets, None, rng, n_random)
        rows.append(r + start)
        cols.append(c)
        vals.append(v)
        labels.append(np.full(count, len(interfaces) + j, dtype=np.int64))
        places.append(where)
        start += count
    n_local = int(offsets[-1])
    if not rows:
        matrix = sp.csr_matrix((0, n_local))
        dim = spaces[0].dim if len(spaces) else 1
        layout = (np.zeros(0, dtype=np.int64), np.zeros((0, max(dim - 1, 0))))
        return (matrix, layout) if return_layout else matrix
    matrix = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(start, n_local),
    ).tocsr()
    matrix.sum_duplicates()
    if return_layout:
        return matrix, (np.concatenate(labels), np.concatenate(places))
    return matrix


# ── Gluing data (plan 2.5) ─────────────────────────────────────────────────


#: Gluing data classes, from the most to the least favourable.
GLUING_CLASSES = ("trivial", "analysis_suitable", "general")


@dataclass
class InterfaceGluing:
    """The gluing data of one interface (an edge in 2D, a face in 3D), classified.

    Along the interface, ``T = F_a^{-1} o F_b`` is the change of reference
    coordinates across it, ``n_b`` side ``b``'s reference normal direction.
    First order: ``d_{n_b} T = (lambda, mu)`` in side ``a``'s reference
    coordinates (``lambda`` along its normal, ``mu`` along its tangents),
    i.e. ``d_{n_b} F_b = lambda d_{n_a} F_a + mu . d_s F_a``. In 2D,
    ``lambda = alpha_b / alpha_a`` and ``mu = beta / alpha_a`` with
    ``alpha_a = det[n_a, t]``, ``alpha_b = det[n_b, t]``, ``beta = det[n_a,
    n_b]`` the gluing data of Collin, Sangalli and Takacs. Classes:

    - ``"trivial"``: ``lambda`` constant and ``mu = 0`` (what ``glue_g1``
      produces): ``C^1`` after a change of the normal variable alone, in 2D
      and 3D.
    - ``"analysis_suitable"`` (2D only, Collin, Sangalli and Takacs 2016): a
      common factor makes ``alpha_a``, ``alpha_b`` linear and ``beta =
      alpha_a beta_b - alpha_b beta_a`` with ``beta_a``, ``beta_b`` linear.
      For volumes no such class is established (the two-patch results of
      Birner, Juttler and Mantzaflaris cover trilinear patches only): a 3D
      interface that is not trivial is ``"general"``.
    - ``"general"`` otherwise, or when the two sides parametrise the
      interface non-affinely.

    For a ``C^2`` interface the second-order data ``d_{n_b}^2 T = (nu, kappa)``
    are classified too (``second_order``) and ``kind`` is the worse of the
    two orders. ``"trivial"``: first order trivial, ``nu`` constant and
    ``kappa = 0`` (``T`` changes the normal variable alone, the same at
    every point: the ``C^2`` conditions relate coefficients one by one).
    ``"analysis_suitable"`` (2D): ``T`` affine to second order, ``lambda``,
    ``mu`` constant and ``nu = kappa = 0`` (two parallelogram-like patches,
    inside the bilinear-like ``G^2`` class of Kapl and Vitrih). Anything
    else is ``"general"``: the bilinear-like ``G^2`` geometries that are not
    affine are not recognised, and refused by default (safe side).

    Attributes:
        index: The interface's index in the list given.
        kind: One of :data:`GLUING_CLASSES`, or ``"unchecked"`` (an order 0
            or non-scalar interface, or ``d`` not 2 or 3).
        required: The class the two spaces need for an optimal ``C^k``
            space: ``"analysis_suitable"`` when both have regularity
            ``r <= p - 1 - k`` near the interface, ``"trivial"`` otherwise
            (cubic ``C^2`` B-splines, plan 2.5).
        reparametrisation: Largest distance of the two sides' parameters of
            the interface from an affine relation.
        ratio: Variation of ``lambda`` along the interface, relative to the
            size of ``(lambda, mu)``.
        defect: The residual of the analysis-suitable fit (smallest singular
            value over the largest); in 3D, ``max(ratio, |mu| / size)``.
        second_order: The class of the second-order data (``C^2``
            interfaces), ``None`` below order 2.
        curvature: The second-order defect: ``max(ptp(nu), |kappa|)``
            relative to ``lambda^2`` for the trivial test, ``max |(nu,
            kappa)|`` relative for the affine one.
        fit: ``(d, d - 1)``: side ``b``'s tangential parameters are
            ``[1, s_a] @ fit`` along the interface, when the
            reparametrisation is affine (within the tolerance), else None.
            The constraint rows start their point matching from it
            (:func:`continuity_constraints`, ``gluing``).
    """

    index: int
    kind: str
    required: str
    reparametrisation: float = 0.0
    ratio: float = 0.0
    defect: float = 0.0
    second_order: str | None = None
    curvature: float = 0.0
    fit: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def suitable(self) -> bool:
        """Whether the class is at least the one the spaces need."""
        if self.kind == "unchecked":
            return True
        return GLUING_CLASSES.index(self.kind) <= GLUING_CLASSES.index(self.required)


def _required_gluing(spaces, spec: InterfaceSpec) -> str:
    """``analysis_suitable`` if both spaces have ``r <= p - 1 - k``, else trivial."""
    ok = True
    for patch in (spec.patch_a, spec.patch_b):
        space = spaces[patch]
        r = space.regularity if space.regularity is not None else space.degree - 1
        ok &= r <= space.degree - 1 - int(spec.order)
    return "analysis_suitable" if ok else "trivial"


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _analysis_suitable_defect(s, j_a, j_b, axis_a, axis_b, tol) -> float:
    """2D: the residual of the Collin-Sangalli-Takacs fit (0 when suitable)."""
    ta = 1 - axis_a
    t = j_a[:, :, ta]
    n_a, n_b = j_a[:, :, axis_a], j_b[:, :, axis_b]
    alpha_a, alpha_b, beta = _cross(n_a, t), _cross(n_b, t), _cross(n_a, n_b)
    rho, mu = alpha_b / alpha_a, beta / alpha_a
    size = max(float(np.abs(rho).max()), float(np.abs(mu).max()))
    if float(np.ptp(rho)) / size <= tol:
        # alpha_b ~ alpha_a: a common factor makes them any linear l, and beta
        # = l (beta_b - rho beta_a) must be l times a linear function.
        fit = np.polynomial.polynomial.polyfit(s, mu, 1)
        return float(np.abs(np.polynomial.polynomial.polyval(s, fit) - mu).max()) / size
    # Unknowns: l_a, l_b linear, q quadratic, with l_a alpha_b = l_b alpha_a
    # and l_a beta = q alpha_a at every sample (scaled per sample).
    g = np.stack([alpha_a, alpha_b, beta], 1)
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    one, zero = np.ones_like(s), np.zeros_like(s)
    lin = np.stack([one, s], 1)
    quad = np.stack([one, s, s * s], 1)
    first = np.hstack([g[:, 1:2] * lin, -g[:, 0:1] * lin, np.zeros((s.size, 3))])
    second = np.hstack([-g[:, 2:3] * lin, np.stack([zero, zero], 1), g[:, 0:1] * quad])
    sv = np.linalg.svd(np.vstack([first, second]), compute_uv=False)
    return float(sv[-1] / sv[0])


def _second_order(lam, mu, nu, kappa, first: str, dim: int, tol: float) -> tuple:
    """``(class, defect)`` of the second-order data ``d_{n_b}^2 T = (nu, kappa)``."""
    lam2 = float(np.max(lam * lam))
    big = max(lam2, float(np.abs(nu).max()), float(np.abs(kappa).max(initial=0.0)))
    trivial = max(float(np.ptp(nu)), float(np.abs(kappa).max(initial=0.0))) / big
    if first == "trivial" and trivial <= tol:
        return "trivial", trivial
    size = max(float(np.abs(lam).max()), float(np.abs(mu).max(initial=0.0)))
    constant = max(float(np.ptp(lam)), float(np.ptp(mu, axis=0).max(initial=0.0)))
    affine = max(
        constant / size,
        max(float(np.abs(nu).max()), float(np.abs(kappa).max(initial=0.0))) / big,
    )
    if dim == 2 and affine <= tol:
        return "analysis_suitable", affine
    return "general", min(trivial, affine)


def interface_gluing(
    spaces: Sequence[PatchSpace],
    spec: InterfaceSpec,
    index: int = 0,
    per_cell: int = 6,
    tol: float = 1e-8,
    known: tuple | None = None,
) -> InterfaceGluing:
    """Classify the gluing data of one interface (2D edge or 3D face, plan 2.5).

    First-order data for every ``C^k`` request (``k >= 1``), second-order
    data too for ``k >= 2`` (:class:`InterfaceGluing` gives the classes).

    Args:
        spaces: The patches.
        spec: The interface.
        index: Its index (recorded).
        per_cell: Sample points per cell of side ``a`` and tangential
            direction.
        tol: Relative tolerance of the fits.
        known: ``(y_a, jets_a, (y_b, jets_b))`` when evaluated already
            (:func:`interface_gluings`).

    Returns:
        The :class:`InterfaceGluing`.
    """
    a = spaces[spec.patch_a]
    dim = a.dim
    order = int(spec.order)
    if spec.kind != "jets" or order < 1 or dim not in (2, 3):
        return InterfaceGluing(index, "unchecked", "trivial")
    required = _required_gluing(spaces, spec)
    if known is None:
        y_a = _gluing_points(spaces, spec, per_cell)
        x_a, j_a, h_a = a.map_jets(y_a)
        y_b, (_, j_b, h_b) = _side_b_points(spaces, spec, y_a, x_a)
    else:
        y_a, (x_a, j_a, h_a), (y_b, (_, j_b, h_b)) = known
    axis_a, axis_b = spec.side_a[0], spec.side_b[0]
    tang_a = [k for k in range(dim) if k != axis_a]
    tang_b = [k for k in range(dim) if k != axis_b]
    s, s_b = y_a[:, tang_a], y_b[:, tang_b]
    design = np.hstack([np.ones((s.shape[0], 1)), s])
    fit = np.linalg.lstsq(design, s_b, rcond=None)[0]
    reparam = float(np.abs(design @ fit - s_b).max())
    if reparam > tol:
        second = "general" if order >= 2 else None
        return InterfaceGluing(
            index, "general", required, reparam, np.inf, np.inf, second, np.inf
        )
    affine = fit
    # d_{n_b} T in side a's reference coordinates.
    d_t = np.linalg.solve(j_a, j_b[:, :, axis_b, None])[:, :, 0]  # (m, d)
    lam, mu = d_t[:, axis_a], d_t[:, tang_a]
    size = max(float(np.abs(lam).max()), float(np.abs(mu).max()))
    ratio = float(np.ptp(lam)) / size
    shear = float(np.abs(mu).max()) / size
    if ratio <= tol and shear <= tol:
        kind, defect = "trivial", 0.0
    elif dim == 2:
        defect = _analysis_suitable_defect(s[:, 0], j_a, j_b, axis_a, axis_b, tol)
        kind = "analysis_suitable" if defect <= tol else "general"
    else:
        kind, defect = "general", max(ratio, shear)
    second, curvature = None, 0.0
    if order >= 2:
        # J_a d^2 T + D^2 F_a [d T, d T] = d^2_{n_b} F_b.
        rhs = h_b[:, :, axis_b, axis_b] - np.einsum("mcab,ma,mb->mc", h_a, d_t, d_t)
        d2_t = np.linalg.solve(j_a, rhs[:, :, None])[:, :, 0]
        second, curvature = _second_order(
            lam, mu, d2_t[:, axis_a], d2_t[:, tang_a], kind, dim, tol
        )
        if GLUING_CLASSES.index(second) > GLUING_CLASSES.index(kind):
            kind = second
    return InterfaceGluing(
        index, kind, required, reparam, ratio, defect, second, curvature, affine
    )


def _gluing_points(spaces, spec: InterfaceSpec, per_cell: int) -> Any:
    """The points of side ``a`` where :func:`interface_gluing` samples (8 at least)."""
    y_a = _interface_points(spaces, spec, per_cell)
    return y_a if y_a.shape[0] >= 8 else _interface_points(spaces, spec, 8)


def interface_gluings(
    spaces: Sequence[PatchSpace],
    specs: Sequence[InterfaceSpec],
    indices: Sequence[int] | None = None,
    per_cell: int = 6,
    tol: float = 1e-8,
) -> list:
    """:func:`interface_gluing` of many interfaces, their maps evaluated together.

    The jets of every side ``a`` in a few calls (:func:`_many_map_jets`) and
    the points of every side ``b`` that need no iteration at once
    (:func:`_batched_side_b`): one interface at a time it was two compiled
    calls or more per interface (basis NOTES, "Constraint rows in few calls").

    Args:
        spaces: The patches.
        specs: The interfaces.
        indices: Their indices (recorded), ``range(len(specs))`` by default.
        per_cell: As in :func:`interface_gluing`.
        tol: As in :func:`interface_gluing`.

    Returns:
        One :class:`InterfaceGluing` per interface.
    """
    indices = range(len(specs)) if indices is None else indices
    todo = [
        k
        for k, spec in enumerate(specs)
        if spec.kind == "jets"
        and int(spec.order) >= 1
        and spaces[spec.patch_a].dim in (2, 3)
    ]
    ys = [_gluing_points(spaces, specs[k], per_cell) for k in todo]
    jets = _many_map_jets(spaces, [(specs[k].patch_a, y) for k, y in zip(todo, ys)])
    side_b = _batched_side_b(
        spaces,
        [specs[k] for k in todo],
        ys,
        [j[0] for j in jets],
        [_spec_fit(specs[k], None, k) for k in todo],
    )
    known = {k: entry for k, entry in zip(todo, zip(ys, jets, side_b))}
    return [
        interface_gluing(spaces, spec, i, per_cell, tol, known=known.get(k))
        for k, (spec, i) in enumerate(zip(specs, indices))
    ]


# ── Echelon form ───────────────────────────────────────────────────────────


@dataclass
class ContinuityReport:
    """What the builder decided and how exact it is.

    Attributes:
        n_local: Local coefficients over all patches.
        n_global: Dimension of the glued space.
        rank: Rank of the constraints (``n_local - n_global``).
        n_clusters: Clusters solved densely (leaves of the vertex-then-edge
            decomposition, plan 2.4).
        smallest_kept: Smallest singular value kept, over the clusters
            (scaled rows; near zero means a nearly degenerate geometry).
        largest_dropped: Largest singular value dropped.
        snapped: Largest correction applied when snapping entries to 0 or +-1.
        residual: Largest ``|C E|`` at fresh random points (a posteriori),
            ``None`` if not checked.
        per_cluster: ``(size, rank, smallest kept)`` per cluster.
        largest_cluster: The size of the largest dense solve.
        gluing: One :class:`InterfaceGluing` per interface (``None`` if not
            classified).
        flagged: The interfaces whose gluing data are below what the spaces
            need (kept as the exact ``C^k`` subspace, ``gluing="exact"``).
        leaves: Per dense cluster, in the order the masters were chosen
            (separators first), ``(members, masters, params)`` as flat local
            indices: the structure a traced rebuild of the weights reads
            (:mod:`~...basis.traced_continuity`).
    """

    n_local: int
    n_global: int
    rank: int
    n_clusters: int
    smallest_kept: float
    largest_dropped: float
    snapped: float
    residual: float | None = None
    per_cluster: list = field(default_factory=list)
    largest_cluster: int = 0
    gluing: list | None = None
    flagged: list = field(default_factory=list)
    leaves: list = field(default_factory=list)


class _Context:
    """What the cluster solves share: priority, tolerance, statistics, results.

    Args:
        rank_of: ``(n_local,)`` priority rank of each local DOF.
        tol: Relative rank tolerance.
        preferred: ``(n_local,)`` bool, the DOFs of a priority key below the
            largest (Dirichlet DOFs), or None without a priority.

    Attributes:
        rank_of: ``(n_local,)`` priority rank of each local DOF.
        tol: Relative rank tolerance.
        preferred: As given.
        group_of: ``(n_local,)`` group of each separator DOF (the DOFs one
            original row couples, e.g. a vertex cluster), -1 elsewhere: the
            rows a part implies on its separator are split by group.
        leaves: The dense clusters, in the order they were solved.
        smallest: Smallest kept singular value (relative).
        largest_dropped: Largest dropped singular value (relative).
        clusters: ``(size, rank, smallest kept)`` per cluster.
    """

    def __init__(self, rank_of: np.ndarray, tol: float, preferred: Any = None):
        self.rank_of = rank_of
        self.tol = tol
        self.preferred = preferred
        self.group_of = -np.ones(rank_of.size, dtype=np.int64)
        self.n_groups = 0
        self.leaves = []
        self.smallest = np.inf
        self.largest_dropped = 0.0
        self.clusters = []

    def record(self, size: int, sv: np.ndarray, r: int, top: float) -> None:
        """Keep the rank statistics of one dense solve."""
        if r:
            self.smallest = min(self.smallest, float(sv[r - 1] / top))
        if r < sv.size:
            self.largest_dropped = max(self.largest_dropped, float(sv[r] / top))
        self.clusters.append((size, r, float(sv[r - 1] / top) if r else 1.0))

    def mark_groups(self, rows: Any, dofs: np.ndarray) -> None:
        """Number the groups of ``dofs`` that the rows couple."""
        for group in _components(rows, dofs):
            self.group_of[group] = self.n_groups
            self.n_groups += 1


def robust_svd(a: np.ndarray, full_matrices: bool = True) -> tuple:
    """``np.linalg.svd``, falling back to LAPACK's ``gesvd`` when it fails.

    ``np.linalg.svd`` calls ``gesdd`` (divide and conquer), which can stop
    with "SVD did not converge" on a finite, small matrix whose singular
    values form a large cluster at rounding level: measured on a 37 x 32
    block of rows implied on a separator (rank 16, the other 16 values
    from 1e-11 to 3e-16, rows exactly dependent up to rounding), where
    ``gesvd`` (QR iteration) converges. Which blocks hit it depends on the
    rounding of the rows, hence on the order of the patches (the
    flux-aligned meshes of scimba-plasma-dev met it with one order of
    their patches and not another; basis NOTES).

    Args:
        a: The matrix.
        full_matrices: As in ``np.linalg.svd``.

    Returns:
        ``(u, s, vt)``.
    """
    try:
        return np.linalg.svd(a, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        import scipy.linalg

        return scipy.linalg.svd(a, full_matrices=full_matrices, lapack_driver="gesvd")


#: Half-width (a factor) of the band around a rank threshold where the
#: numerical rank is decided by the largest gap (:func:`_numerical_rank`).
RANK_BAND = 100.0


def _numerical_rank(sv: np.ndarray, threshold: float, band: float = RANK_BAND) -> int:
    """The numerical rank of decreasing singular values about ``threshold``."""
    sv = np.asarray(sv, dtype=float)
    hi = int(np.sum(sv > threshold * band))
    lo = int(np.sum(sv > threshold / band))
    if lo == hi:
        return hi
    floor = threshold / band
    padded = np.concatenate([[np.inf], sv, [0.0]])
    ks = np.arange(hi, lo + 1)
    gaps = padded[ks] / np.maximum(padded[ks + 1], floor)
    return int(ks[int(np.argmax(gaps))])


def _row_space(rows: np.ndarray, tol: float) -> np.ndarray:
    """An orthonormal basis of the row space (absolute tolerance, gap rule)."""
    if rows.size == 0:
        return np.zeros((0, rows.shape[1]))
    _, sv, vt = robust_svd(rows, full_matrices=False)
    return vt[: _numerical_rank(sv, tol)]


def _clean_rows(rows: np.ndarray, columns: np.ndarray, ctx: _Context) -> np.ndarray:
    """A basis of the row space of ``rows``, split by group, the identity on pivots."""
    tol = ctx.tol
    basis = _row_space(rows, tol)
    r = basis.shape[0]
    if r == 0:
        return np.zeros((0, columns.size))
    groups = ctx.group_of[columns]
    labels = np.unique(groups)
    blocks = [basis]
    if labels.size > 1:
        pieces = []
        for label in labels:
            inside = groups == label
            # y with y^T basis[:, outside] = 0.
            outside = basis[:, ~inside]
            if outside.shape[1]:
                u_s, sv, _ = robust_svd(outside, full_matrices=True)
                n = _numerical_rank(sv, tol)
                y = u_s[:, n:]
            else:
                y = np.eye(r)
            if y.shape[1]:
                piece = np.zeros((y.shape[1], columns.size))
                piece[:, inside] = y.T @ basis[:, inside]
                pieces.append(piece)
        if sum(piece.shape[0] for piece in pieces) == r:
            blocks = pieces
    import scipy.linalg

    out = []
    for block in blocks:
        k = block.shape[0]
        _, _, pivots = scipy.linalg.qr(block, mode="economic", pivoting=True)
        reduced = np.linalg.solve(block[:, pivots[:k]], block)
        reduced[np.abs(reduced) < 1e-15 * np.abs(reduced).max()] = 0.0
        out.append(reduced / np.abs(reduced).max(axis=1, keepdims=True))
    return np.vstack(out)


def _greedy_rows(z: np.ndarray, count: int, rel: float = 1e-8) -> list:
    """The first ``count`` rows of ``z`` that are independent, in order."""
    chosen, basis = [], np.zeros((count, z.shape[1]))  # filled row by row
    ref = float(np.linalg.norm(z, axis=1).max()) if z.size else 1.0
    for i in range(z.shape[0]):
        k = len(chosen)
        if k == count:
            break
        v = z[i] - basis[:k].T @ (basis[:k] @ z[i]) if k else z[i].copy()
        nv = float(np.linalg.norm(v))
        if nv > rel * ref:
            basis[k] = v / nv
            chosen.append(i)
    return chosen


class _Leaf:
    """One dense cluster: ``c_U = X c_Q + Z t`` for the unknowns ``U``."""

    def __init__(self, unknowns, params, x, z):
        self.unknowns, self.params, self.x, self.z = unknowns, params, x, z


def _dense(rows: Any, unknowns: np.ndarray, ctx: _Context) -> Any:
    """Solve one cluster; return the rows it implies on its parameters."""
    rows = rows.tocsr()
    used = np.unique(rows.indices)
    params = np.setdiff1d(used, unknowns)
    a, b = _dense_columns(rows, unknowns, params)
    u_s, sv, vt = robust_svd(a, full_matrices=True)
    top = float(sv[0]) if sv.size else 0.0
    r = _numerical_rank(sv, ctx.tol * top) if top > 0 else 0
    ctx.record(unknowns.size, sv, r, top if top > 0 else 1.0)
    z = vt[r:].T
    x = -(vt[:r].T / sv[:r]) @ (u_s[:, :r].T @ b)
    ctx.leaves.append(_Leaf(unknowns, params, x, z))
    implied = _clean_rows(u_s[:, r:].T @ b, params, ctx)
    return _as_rows(implied, params, rows.shape[1])


def _row_owner(rows: Any) -> np.ndarray:
    """The row of each stored entry of a CSR matrix."""
    return np.repeat(np.arange(rows.shape[0]), np.diff(rows.indptr))


def _positions(rows: Any, columns: np.ndarray) -> np.ndarray:
    """Per stored entry, the position of its column in ``columns`` (-1 if absent)."""
    where = np.full(rows.shape[1], -1, dtype=np.int64)
    where[columns] = np.arange(columns.size)
    return where[rows.indices]


def _dense_columns(rows: Any, *columns: np.ndarray) -> list:
    """``rows[:, c].toarray()`` for each ``c``, bit for bit, without scipy's slicing."""
    out = []
    owner = _row_owner(rows)
    for cols in columns:
        at = _positions(rows, cols)
        hit = at >= 0
        block = np.zeros((rows.shape[0], cols.size))
        np.add.at(block, (owner[hit], at[hit]), rows.data[hit])
        out.append(block)
    return out


def _as_rows(dense: np.ndarray, columns: np.ndarray, n: int) -> Any:
    """Dense rows over ``columns`` (increasing) as CSR over all ``n`` columns."""
    import scipy.sparse as sp

    if dense.shape[0] == 0:
        return sp.csr_matrix((0, n))
    row, col = np.nonzero(dense)
    indptr = np.zeros(dense.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(row, minlength=dense.shape[0]), out=indptr[1:])
    return sp.csr_matrix(
        (dense[row, col], columns[col], indptr), shape=(dense.shape[0], n)
    )


def _components(rows: Any, unknowns: np.ndarray) -> list:
    """The unknowns grouped by the rows that couple them."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    at = _positions(rows, unknowns)
    hit = (at >= 0) & (rows.data != 0)
    # the bipartite graph unknowns + rows (no product P^T P): the unknowns
    # numbered first, their components come first and in the same order;
    # an edge row -> unknown per entry, in the rows' own order (undirected:
    # one direction suffices)
    n_u, n_r = unknowns.size, rows.shape[0]
    indptr = np.zeros(n_u + n_r + 1, dtype=np.int64)
    np.cumsum(np.bincount(_row_owner(rows)[hit], minlength=n_r), out=indptr[n_u + 1 :])
    graph = sp.csr_matrix(
        (np.ones(int(indptr[-1])), at[hit], indptr), shape=(n_u + n_r, n_u + n_r)
    )
    _, labels = connected_components(graph, directed=False)
    labels = labels[:n_u]
    return [unknowns[labels == k] for k in range(labels.max() + 1)]


def _rows_of_groups(rows: Any, groups: Sequence[np.ndarray]) -> tuple:
    """Per group of DOFs, the rows with an entry in it (one pass over the rows)."""
    label = -np.ones(rows.shape[1], dtype=np.int64)
    for k, group in enumerate(groups):
        label[group] = k
    owner = np.repeat(np.arange(rows.shape[0]), np.diff(rows.indptr))
    of_row = -np.ones(rows.shape[0], dtype=np.int64)
    np.maximum.at(of_row, owner, label[rows.indices])
    order = np.argsort(of_row, kind="stable")
    bounds = np.searchsorted(of_row[order], np.arange(-1, len(groups) + 1))
    split = [order[bounds[k + 1] : bounds[k + 2]] for k in range(len(groups))]
    return split, order[bounds[0] : bounds[1]]


def _flat_solve(
    rows: Any, unknowns: np.ndarray, ctx: _Context, dissect: int | None = None
) -> Any:
    """Unknowns split into coupled groups, each solved densely; implied rows out."""
    import scipy.sparse as sp

    implied = []
    groups = _components(rows, unknowns) if unknowns.size else []
    hits, rest = _rows_of_groups(rows, groups)
    for group, hit in zip(groups, hits):
        group = _sort_rank(group, ctx.rank_of)
        if dissect is not None and group.size > dissect:
            implied.append(_reduce(rows[hit], group, ctx, dissect))
            continue
        implied.append(_dense(rows[hit], group, ctx))
    if rest.size:
        # Densified on the columns the rows use only: over all columns it
        # was (rows x local DOFs), 13 GB on a mesh of 1929 HB elements.
        kept = rows[rest]
        used = np.unique(kept.indices)
        (dense,) = _dense_columns(kept, used)
        implied.append(_as_rows(_clean_rows(dense, used, ctx), used, rows.shape[1]))
    if not implied:
        return sp.csr_matrix((0, rows.shape[1]))
    return sp.vstack(implied).tocsr()


def _split(
    rows: Any,
    unknowns: np.ndarray,
    layout: tuple,
    row_ids: np.ndarray,
    preferred: Any = None,
):
    """A separator and the parts it separates, from where the rows were sampled."""
    labels_of_rows = layout[0][row_ids]
    if np.unique(labels_of_rows).size > 1:
        labels = labels_of_rows
    else:
        place = layout[1][row_ids]
        if place.shape[1] == 0:
            return None
        axis = int(np.argmax(np.ptp(place, axis=0)))
        t = place[:, axis]
        middle = 0.5 * (t.min() + t.max())
        if not (t.min() < middle < t.max()):
            return None
        labels = (t > middle).astype(np.int64)
    return _split_by_labels(rows, unknowns, labels, preferred)


def _split_by_labels(
    rows: Any, unknowns: np.ndarray, labels: np.ndarray, preferred: Any = None
):
    """The separator of row labels (the DOFs in rows of two labels) and the parts."""
    at = _positions(rows, unknowns)
    hit = at >= 0
    row_of = _row_owner(rows)
    # the distinct (unknown, label) pairs in lexicographic order, by a 1D key
    # (np.unique(axis=0) sorts a structured view, ten times slower)
    width = int(labels.max()) + 1 if labels.size else 1
    key = np.unique(at[hit] * width + labels[row_of[hit]])
    pairs = np.stack([key // width, key % width], 1)
    count = np.bincount(pairs[:, 0], minlength=unknowns.size)
    separator = unknowns[count > 1]
    parts = []
    single = pairs[count[pairs[:, 0]] == 1]
    for label in np.unique(single[:, 1]):
        parts.append(unknowns[single[single[:, 1] == label, 0]])
    if preferred is not None and separator.size:
        on_separator = np.zeros(rows.shape[0], dtype=bool)
        on_separator[row_of[_positions(rows, separator) >= 0]] = True
        near = unknowns[np.unique(at[hit & on_separator[row_of]])]
        joining = np.setdiff1d(near[preferred[near]], separator)
        if joining.size:
            separator = np.union1d(separator, joining)
            parts = [p for p in (np.setdiff1d(p, joining) for p in parts) if p.size]
    if len(parts) < 2 and separator.size == 0:
        return None
    if separator.size == unknowns.size:
        return None
    return separator, parts


def _graph_split(rows: Any, unknowns: np.ndarray, preferred: Any = None):
    """A separator by bisection of the coupling graph (reverse Cuthill-McKee order)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    sub = rows[:, unknowns].tocsr()
    sub.eliminate_zeros()
    pattern = sp.csr_matrix(
        (np.ones(sub.nnz), sub.indices, sub.indptr), shape=sub.shape
    )
    order = reverse_cuthill_mckee((pattern.T @ pattern).tocsr(), symmetric_mode=True)
    position = np.empty(unknowns.size, dtype=np.int64)
    position[order] = np.arange(unknowns.size)
    owner = np.repeat(np.arange(sub.shape[0]), np.diff(sub.indptr))
    last = np.full(sub.shape[0], -1, dtype=np.int64)
    np.maximum.at(last, owner, position[sub.indices])
    labels = (last >= unknowns.size // 2).astype(np.int64)
    return _split_by_labels(rows, unknowns, labels, preferred)


#: Largest separator of the nested dissection solved densely: above it the
#: separator is cut again by :func:`_graph_split` (a coarse multigrid level
#: of one-cell pieces: every DOF on two interfaces, one dense SVD of 4 532 x
#: 3 280, 8 s, before; basis NOTES, "Separators cut by graph bisection").
MAX_SEPARATOR = 1000


def _reduce(
    rows: Any,
    unknowns: np.ndarray,
    ctx: _Context,
    size: int,
    row_ids: np.ndarray | None = None,
    layout: tuple | None = None,
    depth: int = 0,
) -> Any:
    """Nested dissection: split by place, or by graph bisection without ``row_ids``."""
    import scipy.sparse as sp

    found = None
    if unknowns.size > size and depth < 64:
        found = (
            _graph_split(rows, unknowns, ctx.preferred)
            if row_ids is None
            else _split(rows, unknowns, layout, row_ids, ctx.preferred)
        )
    if found is None:
        return _flat_solve(rows, unknowns, ctx)
    separator, parts = found
    if separator.size:
        # (a bisection of a placed pole can leave parts sharing no DOF)
        ctx.mark_groups(rows, separator)
    hits, rest = _rows_of_groups(rows, parts)
    implied = [
        _reduce(
            rows[hit],
            part,
            ctx,
            size,
            None if row_ids is None else row_ids[hit],
            layout,
            depth + 1,
        )
        for part, hit in zip(parts, hits)
    ]
    stacked = sp.vstack([rows[rest]] + implied).tocsr()
    if row_ids is None:  # a separator: cut again while larger than ``size``
        return _reduce(stacked, separator, ctx, size, depth=depth + 1)
    return _flat_solve(stacked, separator, ctx, dissect=MAX_SEPARATOR)


def _sort_rank(dofs: np.ndarray, rank_of: np.ndarray) -> np.ndarray:
    """``dofs`` in priority order."""
    return dofs[np.argsort(rank_of[dofs], kind="stable")]


def _snap(full: Any, constraints: Any, snap: float) -> tuple:
    """Entries within ``snap`` of 0 or ``+-1`` set to it, if ``C E`` stays as small."""
    data = full.data
    before = float(abs(constraints @ full).max()) if constraints.nnz else 0.0
    out, largest = data.copy(), 0.0
    for target in (0.0, 1.0, -1.0):
        near = np.abs(data - target) <= snap
        if near.any():
            largest = max(largest, float(np.abs(data[near] - target).max()))
        out[near] = target
    snapped = full.copy()
    snapped.data = out
    snapped.eliminate_zeros()
    after = float(abs(constraints @ snapped).max()) if constraints.nnz else 0.0
    if after > max(10.0 * before, 1e-12):
        return full, 0.0
    return snapped, largest


_NO_INT = np.zeros(0, dtype=np.int64)


def extraction_from_constraints(
    constraints: Any,
    sizes: Sequence[int],
    priority: Any = None,
    tol: float = 1e-10,
    snap: float = 1e-9,
    layout: Any = None,
    max_cluster: int = 48,
) -> tuple:
    """``E`` with ``range(E) = null(C)``, in echelon form on a determining set.

    The local DOFs the rows couple form connected components. A component
    of at most ``max_cluster`` DOFs (or any, without ``layout``) is solved
    densely: a null-space basis ``Z`` (SVD, relative rank tolerance
    ``tol``), masters chosen greedily in priority order (each the next local
    DOF independent of those already chosen), ``E_c = Z (Z[M])^{-1}``, the
    identity on the masters. A larger one is cut by nested dissection on the
    rows' sampling places (plan 2.4): first the local DOFs touched by two
    interfaces or more (the vertex clusters) are set apart, then each
    interface strip is bisected along the interface. Each part ``D`` with its
    rows ``[A_S A_D]`` is solved for ``c_D = X c_S + Z t`` and passes the
    rows it implies on the separator (``N^T A_S``, ``N`` the left null space
    of ``A_D``, in reduced echelon form) up; the separator is solved with
    them first, its masters chosen, then each part's. Every dense solve is
    of bounded size: the cost is linear in the number of interface DOFs.

    A DOF in no row is its own master. Global DOFs are numbered by their
    master's flat index (the patch with the smaller index first, as the
    block DOF tables).

    Args:
        constraints: ``(n_rows, sum n_p)`` sparse or dense.
        sizes: Local coefficients per patch.
        priority: ``(sum n_p,)`` key, lower first (boundary-constrained DOFs
            first, plan 2.8, ``dirichlet_priority`` of the conforming
            container's module); the flat index by default. The DOFs of a
            key below the largest are preferred: the dissection keeps one
            next to a separator in the separator, so that it stays a master.
        tol: Relative rank tolerance (singular values, and the greedy choice).
        snap: Entries within ``snap`` of 0 or ``+-1`` are set to it, unless
            that makes ``|C E|`` grow (a genuine weight close to 1).
        layout: ``(interface (n_rows,), position (n_rows, d - 1))``, where
            each row was sampled (:func:`continuity_constraints` with
            ``return_layout``); ``None``: one dense solve per component.
        max_cluster: Largest component solved densely without dissection.

    Returns:
        ``(ExtractionOperator, ContinuityReport)``.

    Raises:
        RuntimeError: If a cluster reads a DOF decided after it (an
            inconsistent dissection; a bug).
    """
    import scipy.sparse as sp

    c = sp.csr_matrix(constraints, dtype=float)
    c.eliminate_zeros()
    # Rows scaled to a largest entry of 1 (the rank tolerances read them so).
    scale = np.zeros(c.shape[0])
    if c.nnz:
        np.maximum.at(
            scale, np.repeat(np.arange(c.shape[0]), np.diff(c.indptr)), np.abs(c.data)
        )
    keep_rows = np.where(scale > 0.0)[0]
    c = sp.diags(1.0 / scale[keep_rows]) @ c[keep_rows]
    c = c.tocsr()
    n_local = int(sum(sizes))
    order = (
        np.arange(n_local) if priority is None else np.argsort(priority, kind="stable")
    )
    rank_of = np.empty(n_local, dtype=np.int64)
    rank_of[order] = np.arange(n_local)
    if layout is not None:
        layout = (
            np.asarray(layout[0])[keep_rows],
            np.asarray(layout[1]).reshape(len(layout[0]), -1)[keep_rows],
        )

    preferred = None
    if priority is not None:
        key = np.asarray(priority)
        preferred = key < key.max() if key.size else None
    ctx = _Context(rank_of, tol, preferred)
    touched = np.unique(c.indices)
    row_ids = np.arange(c.shape[0])
    if touched.size:
        components = _components(c, touched)
        hits, _ = _rows_of_groups(c, components)
        for component, hit in zip(components, hits):
            if layout is None or component.size <= max_cluster:
                _flat_solve(c[hit], component, ctx)
            else:
                _reduce(c[hit], component, ctx, max_cluster, row_ids[hit], layout)

    # Down pass: a separator before the parts it separates (reverse order).
    is_master = np.ones(n_local, dtype=bool)
    decided = np.zeros(n_local, dtype=bool)
    decided[np.setdiff1d(np.arange(n_local), touched)] = True
    expression = {}  # slave flat index -> (master flat indices, weights)
    total_rank = 0
    structure = []
    for leaf in reversed(ctx.leaves):
        members, params = leaf.unknowns, leaf.params
        if not decided[params].all():
            raise RuntimeError("a cluster read a DOF decided after it (bug).")
        decided[members] = True
        dim = leaf.z.shape[1]
        total_rank += members.size - dim
        chosen = _greedy_rows(leaf.z, dim)
        z_m = leaf.z[chosen]
        inv = np.linalg.inv(z_m) if dim else np.zeros((0, 0))
        on_masters = leaf.z @ inv  # (n_c, dim)
        # Parameters as combinations of masters already chosen: the masters
        # they read, numbered in order of first appearance, and their weights
        # summed in reading order (np.add.at: the loop's sums, vectorised).
        reads = [
            expression.get(int(q), (np.array([q]), np.array([1.0]))) for q in params
        ]
        read_idx = np.concatenate([r[0] for r in reads]) if reads else _NO_INT
        read_w = np.concatenate([r[1] for r in reads]) if reads else np.zeros(0)
        distinct, first = np.unique(read_idx, return_index=True)
        rank = np.empty(distinct.size, dtype=np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(distinct.size)
        through = np.zeros((params.size, distinct.size))
        np.add.at(
            through,
            (
                np.repeat(np.arange(params.size), [r[0].size for r in reads]),
                rank[np.searchsorted(distinct, read_idx)],
            ),
            read_w,
        )
        on_params = (leaf.x - on_masters @ leaf.x[chosen]) @ through
        # Rounding-level entries dropped (snapping proper is done once, below:
        # snapped values composed through later clusters would amplify).
        for block in (on_masters, on_params):
            block[np.abs(block) <= 1e-15] = 0.0
        param_masters = np.empty(distinct.size, dtype=np.int64)
        param_masters[rank] = distinct
        master_flat = members[chosen]
        structure.append((members.copy(), master_flat.copy(), params.copy()))
        slaves = np.setdiff1d(np.arange(members.size), chosen)
        is_master[members[slaves]] = False
        # each slave's non-zeros, masters first then parameters
        weights = np.hstack([on_masters[slaves], on_params[slaves]])
        labels = np.concatenate([master_flat, param_masters])
        row, col = np.nonzero(weights)
        cut = np.searchsorted(row, np.arange(1, slaves.size))
        for slave, c_, w_ in zip(
            members[slaves],
            np.split(labels[col], cut),
            np.split(weights[row, col], cut),
        ):
            expression[int(slave)] = (c_, w_)

    masters = np.where(is_master)[0]  # flat order = global numbering
    global_of = -np.ones(n_local, dtype=np.int64)
    global_of[masters] = np.arange(len(masters))
    n_global = int(len(masters))
    if expression:
        e_rows = np.repeat(
            np.fromiter(expression, dtype=np.int64, count=len(expression)),
            [idx.size for idx, _ in expression.values()],
        )
        e_cols = np.concatenate([idx for idx, _ in expression.values()])
        e_vals = np.concatenate([w for _, w in expression.values()])
    else:
        e_rows, e_cols, e_vals = _NO_INT, _NO_INT, np.zeros(0)
    full = sp.coo_matrix(
        (
            np.concatenate([np.ones(n_global), e_vals]),
            (
                np.concatenate([masters, e_rows]),
                np.concatenate([np.arange(n_global), global_of[e_cols]]),
            ),
        ),
        shape=(n_local, n_global),
    ).tocsr()
    full.sum_duplicates()
    full, snapped = _snap(full, c, snap)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    matrices = [full[offsets[p] : offsets[p + 1]] for p in range(len(sizes))]
    operator = ExtractionOperator.from_matrices(matrices, masters, tol=0.0)
    report = ContinuityReport(
        n_local=n_local,
        n_global=n_global,
        rank=total_rank,
        n_clusters=len(ctx.clusters),
        smallest_kept=float(ctx.smallest if np.isfinite(ctx.smallest) else 1.0),
        largest_dropped=float(ctx.largest_dropped),
        snapped=float(snapped),
        per_cluster=ctx.clusters,
        largest_cluster=max((size for size, _, _ in ctx.clusters), default=0),
        leaves=structure,
    )
    return operator, report


def _classified(spaces, spec: InterfaceSpec) -> bool:
    """Whether :func:`interface_gluing` classifies this interface."""
    dim = spaces[spec.patch_a].dim
    return spec.kind == "jets" and int(spec.order) >= 1 and dim in (2, 3)


def _given_gluing(spaces, interfaces, given) -> list:
    """Gluing data for :func:`continuity_extraction`, checked against the specs."""
    import dataclasses

    if len(given) != len(interfaces):
        raise ValueError(
            f"gluing_data has {len(given)} records for {len(interfaces)} interfaces."
        )
    data = []
    for i, (spec, record) in enumerate(zip(interfaces, given)):
        if not _classified(spaces, spec):
            data.append(InterfaceGluing(i, "unchecked", "trivial", fit=record.fit))
            continue
        if record.kind == "unchecked" or (record.second_order is not None) != (
            int(spec.order) >= 2
        ):
            raise ValueError(
                f"gluing_data[{i}] was not classified for a C^{spec.order} "
                f"interface (kind {record.kind!r}, second order "
                f"{record.second_order!r})."
            )
        data.append(dataclasses.replace(record, index=i))
    return data


def continuity_extraction(
    spaces: Sequence[PatchSpace],
    interfaces: Sequence[InterfaceSpec],
    priority: Any = None,
    per_cell: int | None = None,
    check: str = "raise",
    n_check: int = 7,
    seed: int = 0,
    tol: float = 1e-10,
    gluing: str = "refuse",
    max_cluster: int = 48,
    points: Sequence[Any] = (),
    gluing_data: Sequence[InterfaceGluing] | None = None,
    background: bool = False,
) -> Any:
    """The glued space's ``E`` from the patches and interfaces, checked a posteriori.

    Before anything, the gluing data of every ``C^k`` interface (``k >= 1``,
    2D edges and 3D faces; second order too for ``k >= 2``) are classified
    (:func:`interface_gluing`). Where they are below what the two spaces
    need for an optimal ``C^k`` space (plan 2.5: analysis suitable for
    ``r <= p - 1 - k``, trivial otherwise; in 3D, and for the second order
    beyond the affine case, only the trivial class is recognised), the
    exact ``C^k`` subspace exists but may lock (its approximation order
    drops): by default
    (decision Q2) it is refused, and the geometry is to be refitted to a
    constant ratio (:func:`~scimba_jax.mapping.bspline_gluing.glue_g1`);
    ``gluing="exact"`` keeps that subspace as a diagnostic (sampled more
    densely, as its constraints are rational of a higher degree), and the
    report lists the interfaces (``flagged``).

    Args:
        spaces: The patches (:class:`PatchSpace`, :class:`VariablesPatchSpace`,
            :class:`FieldPatchSpace`).
        interfaces: The interfaces (:func:`block_interfaces`).
        priority: Master priority (see :func:`extraction_from_constraints`).
        per_cell: Sample points per side cell and tangential direction.
        check: ``"raise"``: fail when ``C E`` is not zero at fresh random
            points of the interfaces (exact ``C^k`` not attained by sampling);
            ``"report"``: record it only; ``"none"``.
        n_check: Random points per interface for the check.
        seed: Seed of those points.
        tol: Rank tolerance, and the threshold of the check.
        gluing: ``"refuse"`` (default) or ``"exact"`` for interfaces whose
            gluing data the spaces cannot take without locking.
        max_cluster: Largest cluster solved densely without dissection.
        points: Point conditions at singular points (extraordinary vertices,
            poles; :func:`~...singular_points.block_continuity` gives them
            with the interfaces), checked a posteriori with the interfaces.
        gluing_data: Per interface, its :class:`InterfaceGluing` when known
            (:func:`interface_gluing` on the same maps, e.g. a nested level of
            the same patches): not classified again. An interface glued
            ``C^0`` may carry the record of a ``C^1`` classification (its
            affine change of parameter is the same).
        background: The dissection (:func:`extraction_from_constraints`,
            numpy and LAPACK) in a host worker process
            (:mod:`~scimba_jax.utils.host_workers`) while the caller goes on;
            the rows and the check's points are made here. The same ``E``,
            bit for bit (utils NOTES, "Host workers").

    Returns:
        ``(ExtractionOperator, ContinuityReport)``; with ``background``, a
        ``Future`` of that pair (the check and its error at ``result()``).

    Raises:
        ValueError: If the check fails with ``check="raise"``, if an interface
            is refused by ``gluing="refuse"``, or for an unknown ``gluing``,
            or ``gluing_data`` that do not match the interfaces.
    """
    if gluing not in ("refuse", "exact"):
        raise ValueError(f"gluing must be 'refuse' or 'exact', got {gluing!r}")
    if gluing_data is None:
        data = interface_gluings(spaces, interfaces)
    else:
        data = _given_gluing(spaces, interfaces, gluing_data)
    flagged = [g.index for g in data if not g.suitable]
    if flagged and gluing == "refuse":
        g = data[flagged[0]]
        spec = interfaces[g.index]
        raise ValueError(
            f"{len(flagged)} interface(s) cannot be glued C^{spec.order} without "
            f"locking, e.g. interface {g.index} (patches {spec.patch_a} and "
            f"{spec.patch_b}): its gluing data are {g.kind!r} (ratio variation "
            f"{g.ratio:.1e}, analysis-suitable defect {g.defect:.1e}, "
            f"reparametrisation {g.reparametrisation:.1e}"
            + (
                ""
                if g.second_order is None
                else f", second order {g.second_order!r}, defect {g.curvature:.1e}"
            )
            + f"), the spaces need "
            f"{g.required!r} (plan section 2.5). Refit the geometry to a "
            "constant ratio across the interface (mapping.bspline_gluing."
            "glue_g1), or pass gluing='exact' to keep the exact C^k subspace "
            "as a diagnostic (its accuracy drops)."
        )
    counts = [per_cell] * len(interfaces)
    for i in flagged:
        spec = interfaces[i]
        degree = max(spaces[spec.patch_a].degree, spaces[spec.patch_b].degree)
        counts[i] = max(per_cell or 0, 3 * (degree + 1))
    constraints, layout = continuity_constraints(
        spaces, interfaces, counts, return_layout=True, points=points, gluing=data
    )
    arguments = (constraints, [s.n_dofs for s in spaces], priority)
    options = {"tol": tol, "layout": layout, "max_cluster": max_cluster}
    if background:
        from scimba_jax.utils import host_workers

        job = host_workers.submit(_extraction_job, *arguments, **options)

    def fresh():
        if check == "none":
            return None
        return continuity_constraints(
            spaces,
            interfaces,
            rng=np.random.default_rng(seed),
            n_random=n_check,
            points=points,
            gluing=data,
        )

    if not background:
        pair = extraction_from_constraints(*arguments, **options)
        return _checked(pair, data, flagged, fresh(), check, tol)

    def finish():
        rows = fresh()  # made while the job may still run
        return _checked(job.result(), data, flagged, rows, check, tol)

    return _Then(job, finish)


def _extraction_job(*args: Any, **kwargs: Any) -> tuple:
    """:func:`extraction_from_constraints` as a host worker's job (found by name)."""
    return extraction_from_constraints(*args, **kwargs)


class _Then:
    """A job's result, finished by ``then()`` once, at the first ``result()``."""

    def __init__(self, future: Any, then: Callable):
        self._future, self._then, self._value = future, then, None

    def done(self) -> bool:
        """Whether the job has finished."""
        return self._future.done()

    def result(self) -> Any:
        """``then()`` (which reads the job's result; its exception raised)."""
        if self._then is not None:
            self._value, self._then = self._then(), None
        return self._value


def _checked(
    pair: tuple, data: list, flagged: list, fresh: Any, check: str, tol: float
) -> tuple:
    """The extraction with its report completed and checked a posteriori."""
    operator, report = pair
    report.gluing = data
    report.flagged = flagged
    if fresh is not None:
        residual = abs(fresh @ operator.matrix())
        report.residual = float(residual.max()) if residual.nnz else 0.0
        if check == "raise" and report.residual > 1e3 * tol:
            raise ValueError(
                f"the glued space is C^k at the sample points only: |C E| = "
                f"{report.residual:.2e} at random points of the interfaces. "
                "Exact C^k is not attainable there with these spaces and maps "
                "(non-polynomial gluing data, plan 2.5), or the sampling is too "
                "coarse (per_cell)."
            )
    return operator, report


def periodic_extraction(space: PatchSpace, order: int, tol: float = 1e-10) -> tuple:
    """``E`` of a 1D patch closed on itself: ``C^order`` between its two ends.

    The rows equate the derivatives ``d^j u``, ``j = 0..order``, at ``y = 0``
    and ``y = 1``. The map must be affine (its derivative the same at both
    ends), so parametric and physical derivatives agree up to one factor:
    an interval mapped onto a period. The second factor of a product space
    periodic along it (a section times a periodic spline in an angle),
    combined with the section's ``E`` by
    :meth:`~...basis.extraction.ExtractionOperator.kron`.

    Args:
        space: A 1D patch (:class:`VariablesPatchSpace` of a 1D ``VariablesFE``).
        order: The highest derivative made periodic (``regularity`` for a
            spline of maximal smoothness: ``p - 1``).
        tol: Rank tolerance of the echelon form.

    Returns:
        ``(ExtractionOperator, ContinuityReport)``, one patch.

    Raises:
        ValueError: If the space is not 1D or its map is not affine.
    """
    import scipy.sparse as sp

    if int(space.dim) != 1:
        raise ValueError(f"a periodic factor is 1D, got a {space.dim}D patch.")
    ends = np.array([[0.0], [1.0]])
    _, jac, _ = space.map_jets(ends)
    if np.abs(jac[0] - jac[1]).max() > 1e-12 * np.abs(jac).max():
        raise ValueError(
            "the map's derivative differs at the two ends: matching parametric "
            "derivatives would not be physical C^k (an affine map is needed)."
        )
    cols, values = space.basis_jets(ends, int(order))
    rows, cs, vs = [], [], []
    for j in range(int(order) + 1):
        for end, sign in ((0, 1.0), (1, -1.0)):
            rows.append(np.full(cols.shape[1], j))
            cs.append(cols[end])
            vs.append(sign * values[end, j])
    constraints = sp.coo_matrix(
        (np.concatenate(vs), (np.concatenate(rows), np.concatenate(cs))),
        shape=(int(order) + 1, space.n_dofs),
    ).tocsr()
    # Masters by column-pivoted QR of the seam's null space (a near maxvol
    # choice: weights of size at most 1). The flat order picks the first
    # local DOFs and leaves the last ones as slaves of weight up to 6 (cubic
    # C^2): the 3D product's Jacobi-scaled spectrum then reaches 8.5 and a
    # damped Jacobi multigrid diverges (basis NOTES, S7).
    import scipy.linalg

    dense = constraints.toarray()
    touched = np.flatnonzero(np.abs(dense).max(axis=0) > 0.0)
    null = scipy.linalg.null_space(dense[:, touched])
    _, _, pivots = scipy.linalg.qr(null.T, pivoting=True)
    priority = np.arange(space.n_dofs) + space.n_dofs
    priority[touched[pivots]] = np.arange(touched.size)
    return extraction_from_constraints(
        constraints, [space.n_dofs], priority=priority, tol=tol
    )
