"""The weights of a glued ``E`` recomputed from a traced geometry (plan Q5).

:func:`~...basis.continuity.continuity_extraction` decides, on a reference
geometry and in numpy, everything that is topology: the clusters, the
masters and slaves, the pattern of ``E``. Here that structure is frozen
(integer tables, ``aux_data``) and the weights become values: the
constraint rows are re-evaluated from the traced jets of the patch maps at
the reference's sample points, and each cluster's slave weights are the
small dense solve ``W = -C_S^{-1} C_M`` on rows chosen once on the
reference (no SVD and no QR under the trace). The result is an
:class:`~...basis.extraction.ExtractionOperator` of the reference's
topology (``with_weights``), so two geometries share one compiled program,
a batch of geometries is one ``vmap`` and ``jax.grad`` goes through ``E``.

Singular points (``points=``, plan 2.9): extraordinary vertices glued
``C^0`` or ``C^1`` and poles ``C^0`` or ``C^1``, the pole's radial rows
projected by the traced ``d_n F``; ``C^2`` at a vertex is refused.

A guard comes with every evaluation: the residual of all the constraint
rows (not only the chosen ones), the matching of the two sides of every
interface and the growth of each cluster's condition number against the
reference's. A geometry for which the reference's masters, rows or pattern
are no longer valid fails it, and the weights are then NaN (loud under
``jit`` and ``vmap``, member by member), never a wrong ``E``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    InterfaceSpec,
    PatchSpace,
    _fit_of,
    _physical_jets,
    _side_b_points,
    _side_points,
    continuity_extraction,
    multi_indices,
)
from scimba_jax.linear_approximation.basis.dof_map import StaticTable
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "TracedContinuityExtraction",
    "assert_valid",
    "replace_leaves",
    "traced_continuity_extraction",
]


def replace_leaves(tree: Any, old: Any, new: Any) -> Any:
    """``tree`` with every leaf of ``old`` (by identity) replaced by ``new``'s.

    The patch meshes, the macro-mesh and the builder's patches hold the
    same arrays (a map's parameters, its coefficients): replacing them by
    identity moves every holder to the new geometry at once.

    Args:
        tree: Any pytree (a patch's map, a scheme).
        old: A pytree whose leaves are to be replaced (the reference maps).
        new: A pytree of the same structure (the new maps, possibly traced).

    Returns:
        The pytree with the leaves replaced.

    Raises:
        ValueError: If ``old`` and ``new`` do not have the same number of leaves.
    """
    old_leaves = scimba.tree_leaves(old)
    new_leaves = scimba.tree_leaves(new)
    if len(old_leaves) != len(new_leaves):
        raise ValueError(
            f"{len(old_leaves)} leaves to replace by {len(new_leaves)}: the new "
            "geometry must have the reference's structure."
        )
    substitute = {id(o): n for o, n in zip(old_leaves, new_leaves)}
    return scimba.tree_map(lambda leaf: substitute.get(id(leaf), leaf), tree)


def _table(array: Any) -> StaticTable:
    return StaticTable(np.ascontiguousarray(np.asarray(array, dtype=np.int64)))


def _row_orders(dim: int, order: int) -> np.ndarray:
    """The derivative order of each physical row (value, gradient, Hessian)."""
    out = [0] + [1] * dim * (order >= 1) + [2] * (dim * (dim + 1) // 2) * (order >= 2)
    return np.asarray(out, dtype=np.int64)


def _structural(values: np.ndarray, dim: int, order: int) -> np.ndarray:
    """``(m, n_rows, w)`` bool: the entries a geometry can make nonzero."""
    orders = np.asarray([sum(a) for a in multi_indices(dim, order)])
    reads = {0: (0,), 1: (1,), 2: (1, 2)}
    out = []
    for j in _row_orders(dim, order):
        block = np.abs(values[:, np.isin(orders, reads[int(j)])])  # (m, n_a, w)
        size = block.max(axis=(1, 2), keepdims=True)
        size = np.where(size > 0.0, size, 1.0)
        out.append((block / size).max(axis=1) > 1e-13)
    return np.stack(out, axis=1)


def _map_jets_one(f: Any, arg: Any, y: Any, second: bool) -> tuple:
    """``F``, ``DF`` and (``second``) ``D^2 F`` of one map at one point."""

    def forward(z):
        return f(arg, z)

    x = forward(y)
    jac = scimba.jacfwd(forward)(y)
    hess = scimba.jacfwd(scimba.jacfwd(forward))(y) if second else None
    return x, jac, hess


class _ConstraintRows(ScimbaPytree):
    """The constraint entries of the interfaces as a function of the patch maps.

    Static (``aux_data``): which map function each patch group evaluates,
    where each interface (and each singular point) reads its jets, the
    (row, column) of each entry. Values (children): the reference points
    and the parametric jets of the local functions there, which do not
    depend on the geometry.

    Singular points (plan 2.9), in the order the numpy builder appends
    them: an extraordinary vertex (:class:`~...singular_points.VertexSpec`
    of order 0 or 1: every patch's physical jets at the vertex minus the
    first patch's, the chain rule read from the traced ``DF``) and a pole
    (:class:`~...singular_points.PoleSpec`: the values on the collapsed
    sides, geometry independent, and at order 1 the radial derivatives
    ``D c`` projected on the complement of the span of the traced ``d_n
    F``, ``P D c = 0`` with ``P = I - G (G^T G)^{-1} G^T``; the numpy
    builder writes ``Q^T D`` with ``Q`` from an SVD, the same rows up to
    an invertible combination plus redundant ones, which only the guard's
    residual reads).
    """

    def __init__(
        self,
        spaces: Sequence[PatchSpace],
        interfaces: Sequence[InterfaceSpec],
        per_cell: Any,
        offsets: np.ndarray,
        points: Sequence[Any] = (),
        gluing: Sequence[Any] | None = None,
    ):
        from scimba_jax.linear_approximation.basis.singular_points import (
            PoleSpec,
            VertexSpec,
        )

        dim = int(spaces[0].dim)
        self.dim = dim
        self.second = any(int(s.order) >= 2 for s in interfaces)
        self.orders = tuple(int(s.order) for s in interfaces)
        # one block of points per (interface, side), then per patch
        requests = {p: [] for p in range(len(spaces))}
        plan, starts = [], [0] * len(spaces)
        jets, rows, cols, sources = [], [], [], []
        pole_data = []
        n_rows = 0
        source_offset = 0

        def request(patch, y):
            requests[patch].append(y)
            block = (patch, starts[patch], int(y.shape[0]))
            starts[patch] += int(y.shape[0])
            return block

        for index, spec in enumerate(interfaces):
            if spec.kind != "jets":
                raise NotImplementedError(
                    "a traced extraction is written for scalar jets (C^k); "
                    f"interface {index} is of kind {spec.kind!r}."
                )
            if spec.range_a is not None:
                raise NotImplementedError(
                    "a traced extraction reads whole sides; interface "
                    f"{index} is a segment (range_a)."
                )
            a, b = spaces[spec.patch_a], spaces[spec.patch_b]
            k = int(spec.order)
            n = per_cell or (max(a.degree, b.degree) + 2)
            y_a = _side_points(a, spec.side_a, n)
            x_a, _, _ = a.map_jets(y_a)
            # matched from the reference's affine change of parameter
            y_b, _ = _side_b_points(spaces, spec, y_a, x_a, _fit_of(gluing, index))
            m = y_a.shape[0]
            n_phys = int(_row_orders(dim, k).size)
            side_blocks = []
            for patch, y, space, sign in (
                (spec.patch_a, y_a, a, 1.0),
                (spec.patch_b, y_b, b, -1.0),
            ):
                side_blocks.append(request(patch, y))
                c, v = space.basis_jets(y, k)
                mask = _structural(v, dim, k)  # (m, n_phys, w)
                i, j, w = np.nonzero(mask)
                rows.append(n_rows + i * n_phys + j)
                cols.append(c[i, w] + offsets[patch])
                sources.append(source_offset + (i * n_phys + j) * c.shape[1] + w)
                source_offset += m * n_phys * c.shape[1]
                jets.append((v, sign))
            plan.append(("interface", tuple(side_blocks), k, n_phys))
            n_rows += m * n_phys
        for index, point in enumerate(points):
            if isinstance(point, VertexSpec):
                k = int(point.order)
                if k >= 2:
                    raise NotImplementedError(
                        "traced weights at a vertex of order 2 (C^2 "
                        "super-smoothness) are not written: C^0 and C^1 only."
                    )
                n_phys = int(_row_orders(dim, k).size)
                blocks, firsts = [], None
                for slot, (patch, corner) in enumerate(point.corners):
                    y = np.asarray(corner, dtype=float)[None, :]
                    blocks.append(request(patch, y))
                    c, v = spaces[patch].basis_jets(y, k)
                    mask = _structural(v, dim, k)[0]  # (n_phys, w)
                    j, w = np.nonzero(mask)
                    entry = (
                        c[0, w] + offsets[patch],
                        j,
                        source_offset + j * c.shape[1] + w,
                    )
                    source_offset += n_phys * c.shape[1]
                    jets.append((v, -1.0 if slot == 0 else 1.0))
                    if slot == 0:
                        firsts = entry
                        continue
                    # row (slot - 1): this corner's jets minus the first's
                    for col, jj, src in (entry, firsts):
                        rows.append(n_rows + (slot - 1) * n_phys + jj)
                        cols.append(col)
                        sources.append(src)
                plan.append(("vertex", tuple(blocks), k, n_phys))
                n_rows += n_phys * (len(point.corners) - 1)
            elif isinstance(point, PoleSpec):
                order = int(point.order)
                if order not in (0, 1):
                    raise ValueError(f"a pole takes order 0 or 1, got {order}.")
                value_slot = multi_indices(dim, 1).index((0,) * dim)
                blocks, axes, samples = [], [], []
                for patch, side in point.sides:
                    space = spaces[patch]
                    # the numpy rows sample degree + 2 points per side cell
                    y = _side_points(space, tuple(side), space.degree + 2)
                    blocks.append(request(patch, y))
                    axes.append(int(side[0]))
                    c, v = space.basis_jets(y, 1)
                    axis = int(side[0])
                    unit = tuple(int(a == axis) for a in range(dim))
                    normal_slot = multi_indices(dim, 1).index(unit)
                    samples.append(
                        (c + offsets[patch], v[:, value_slot], v[:, normal_slot])
                    )
                all_c = np.concatenate([c for c, _, _ in samples])  # (M, w)
                all_v = np.concatenate([v for _, v, _ in samples])
                n_value = all_c.shape[0] - 1
                # values: sample i + 1 minus sample 0 (constant entries)
                v_rows, v_cols, v_vals = [], [], []
                for i in range(n_value):
                    for col, val in zip(all_c[i + 1], all_v[i + 1]):
                        v_rows.append(n_rows + i)
                        v_cols.append(col)
                        v_vals.append(val)
                    for col, val in zip(all_c[0], all_v[0]):
                        v_rows.append(n_rows + i)
                        v_cols.append(col)
                        v_vals.append(-val)
                v_vals = np.asarray(v_vals)
                keep = np.abs(v_vals) > 1e-14 * max(np.abs(v_vals).max(), 1e-300)
                rows.append(np.asarray(v_rows, dtype=np.int64)[keep])
                cols.append(np.asarray(v_cols, dtype=np.int64)[keep])
                sources.append(source_offset + np.arange(int(keep.sum())))
                source_offset += int(keep.sum())
                n_rows += n_value
                d_used = None
                if order == 1:
                    n_local = int(offsets[-1])
                    m_all = all_c.shape[0]
                    dense = np.zeros((m_all, n_local))
                    r = 0
                    for c, _, d in samples:
                        np.add.at(dense, (np.arange(c.shape[0])[:, None] + r, c), d)
                        r += c.shape[0]
                    used = np.flatnonzero(np.abs(dense).max(axis=0) > 0.0)
                    d_used = dense[:, used]
                    i, j = np.meshgrid(
                        np.arange(m_all), np.arange(used.size), indexing="ij"
                    )
                    rows.append(n_rows + i.reshape(-1))
                    cols.append(used[j.reshape(-1)])
                    sources.append(source_offset + np.arange(m_all * used.size))
                    source_offset += m_all * used.size
                    n_rows += m_all
                pole_data.append(
                    (
                        scimba.xp.asarray(v_vals[keep]),
                        None if d_used is None else scimba.xp.asarray(d_used),
                    )
                )
                plan.append(("pole", tuple(blocks), order, tuple(axes)))
            else:
                raise NotImplementedError(
                    f"point condition {index} ({type(point).__name__}) has no "
                    "traced rows."
                )
        self.n_rows = int(n_rows)
        self.plan = tuple(plan)
        self.entry_rows = _table(np.concatenate(rows))
        self.entry_cols = _table(np.concatenate(cols))
        self.entry_sources = _table(np.concatenate(sources))
        # Floats: children (constants of the geometry, shared by a batch).
        self.basis_values = tuple(scimba.xp.asarray(v) for v, _ in jets)
        self.signs = tuple(float(s) for _, s in jets)
        self.pole_data = tuple(pole_data)
        # The patches in groups of one map function and one argument
        # structure: one vmap per group over its patches and their points.
        keyed = {}
        for p, space in enumerate(spaces):
            if not requests[p]:
                continue
            f, arg = space.map_parts()
            leaves, treedef = scimba.tree_flatten(arg)
            key = (f, treedef, tuple(tuple(np.shape(x)) for x in leaves))
            keyed.setdefault(key, []).append(p)
        groups, points_, where = [], [], {}
        for g, ((f, _, _), patches) in enumerate(keyed.items()):
            size = max(starts[p] for p in patches)
            block = np.zeros((len(patches), size, dim))
            for slot, p in enumerate(patches):
                ys = np.concatenate(requests[p])
                block[slot, : ys.shape[0]] = ys
                block[slot, ys.shape[0] :] = ys[0]
                where[p] = (g, slot)
            groups.append((f, tuple(patches)))
            points_.append(scimba.xp.asarray(block))
        self.groups = tuple(groups)
        self.where = tuple(where.get(p, (-1, -1)) for p in range(len(spaces)))
        self.points = tuple(points_)

    def jets(self, maps: Sequence[Any]) -> list:
        """Per group, ``(x, J, H)`` at its patches' points (no ``H`` below C^2).

        Args:
            maps: One map argument per patch.

        Returns:
            One ``(x, J, H)`` per group of patches, stacked over its patches.
        """
        out = []
        for (f, patches), y in zip(self.groups, self.points):
            args = [maps[p] for p in patches]
            if scimba.tree_leaves(args[0]):
                stacked = scimba.tree_map(lambda *xs: scimba.xp.stack(xs), *args)
                axis = 0
            else:
                stacked, axis = args[0], None

            def per_patch(arg, ys, f=f):
                return scimba.vmap(lambda z: _map_jets_one(f, arg, z, self.second))(ys)

            out.append(scimba.vmap(per_patch, in_axes=(axis, 0))(stacked, y))
        return out

    def values(self, maps: Sequence[Any]) -> tuple:
        """The constraint entries at a geometry, and the sides' matching gap.

        Args:
            maps: One map argument per patch (the ``arg`` of ``map_parts``).

        Returns:
            ``(entries (n_entries,), gap)``: the entries in the order of
            ``entry_rows`` / ``entry_cols`` (unscaled), and the largest
            distance between two images of one point (the two sides of an
            interface, the patches at a vertex, the samples of a pole's
            collapsed sides), relative to the size of the domain.
        """
        xp = scimba.xp
        per_group = self.jets(maps)
        flat, gap, size = [], 0.0, 1.0
        side, pole = 0, 0

        def read(block):
            patch, start, m = block
            g, slot = self.where[patch]
            x, jac, hess = per_group[g]
            take = slice(start, start + m)
            return (
                x[slot, take],
                jac[slot, take],
                (None if hess is None else hess[slot, take]),
            )

        for kind, blocks, k, extra in self.plan:
            images = []
            if kind in ("interface", "vertex"):
                for block in blocks:
                    x, jac, hess = read(block)
                    phys = _physical_jets(
                        self.basis_values[side], jac, hess, self.dim, k, lib=xp
                    )
                    flat.append(self.signs[side] * xp.reshape(phys, (-1,)))
                    images.append(x)
                    side += 1
            else:  # a pole: values, then the projected radial derivatives
                normals = []
                for block, axis in zip(blocks, extra):
                    x, jac, _ = read(block)
                    images.append(x)
                    normals.append(jac[:, :, axis])
                value_entries, d_used = self.pole_data[pole]
                pole += 1
                flat.append(value_entries)
                if k == 1:
                    g = xp.concatenate(normals, axis=0)  # (M, D)
                    gram = g.T @ g
                    projected = d_used - g @ xp.linalg.solve(gram, g.T @ d_used)
                    flat.append(xp.reshape(projected, (-1,)))
            # interface: side a against side b, point by point; vertex and
            # pole: every image against the first one (one point)
            first = images[1] if kind == "interface" else images[0][:1]
            for image in images:
                gap = xp.maximum(gap, xp.max(xp.abs(image - first)))
                size = xp.maximum(size, xp.max(xp.abs(image)))
        entries = xp.concatenate(flat)[self.entry_sources.device]
        return entries, gap / size


def _norm1(m: Any) -> Any:
    """The 1-norm of each matrix of a stack (largest column sum)."""
    xp = scimba.xp
    return xp.max(xp.sum(xp.abs(m), axis=-2), axis=-1)


class TracedContinuityExtraction(ScimbaPytree):
    """A glued ``E`` whose weights follow a traced geometry of fixed topology.

    Built by :func:`traced_continuity_extraction` on a reference geometry.
    Calling it with the patches' map arguments (traced or not) returns the
    ``E`` of that geometry and a guard; :attr:`extraction` is the reference
    ``E`` in the same topology (what a container is built with, so that
    ``with_geometry`` swaps operators of one treedef).

    Args:
        **fields: The attributes, set by :func:`traced_continuity_extraction`.

    Attributes:
        extraction: The reference ``E`` (its weights evaluated at the
            reference by the traced path itself).
        reference_maps: Per patch, the reference map argument.
        n_clusters: Dense solves (groups of masters with the same slaves).
        largest_cluster: Their largest number of slaves.
        residual_tol: Guard threshold on the relative residual of all rows.
        condition_growth: Guard threshold on a cluster's condition number
            over the reference's.
    """

    def __init__(self, **fields: Any):
        for name, value in fields.items():
            setattr(self, name, value)

    def _blocks(self, maps: Sequence[Any]) -> tuple:
        """Per cluster ``A = C_S``, ``B = C_M`` on its rows; scaled entries; gap."""
        xp = scimba.xp
        maps = [r if m is None else m for m, r in zip(maps, self.reference_maps)]
        entries, gap = self.rows.values(maps)
        scaled = entries * self.row_scale[self.rows.entry_rows.device]
        n_c, s, width = self.block_shape
        blocks = scimba.at(xp.zeros((n_c * s * width,)))[self.block_targets.device].add(
            scaled[self.block_entries.device]
        )
        blocks = xp.reshape(blocks, (n_c, s, width)) + self.block_padding
        return blocks[:, :, :s], blocks[:, :, s:], scaled, gap

    def solve(self, maps: Sequence[Any]) -> tuple:
        """The weight blocks of ``E`` and the guard's numbers, unguarded.

        Args:
            maps: One map argument per patch (``None``: the reference's).

        Returns:
            ``(weights, guard, scaled)``: one ``(m, k)`` block per patch as
            ``extraction.weights``, the guard's dictionary (without the
            residual, which needs ``E``) and the scaled constraint entries.
        """
        xp = scimba.xp
        a, b, scaled, gap = self._blocks(maps)
        n_c, s, width = self.block_shape
        eye = xp.broadcast_to(xp.eye(s), (n_c, s, s))
        solved = xp.linalg.solve(a, xp.concatenate([-b, eye], axis=-1))
        x, inverse = solved[:, :, : width - s], solved[:, :, width - s :]
        condition = scimba.stop_gradient(_norm1(a) * _norm1(inverse))
        values = xp.concatenate([xp.reshape(x, (-1,)), xp.zeros((1,))])
        flat = values[self.weight_sources.device]
        m, k = self.extraction.weights[0].shape
        stacked = xp.reshape(flat, (-1, m, k))
        weights = tuple(stacked[p] for p in range(self.extraction.n_patches))
        guard = {
            "matching": scimba.stop_gradient(gap),
            "condition_growth": xp.max(condition / self.reference_condition),
        }
        return weights, guard, scaled

    def conditions(self, maps: Sequence[Any]) -> Any:
        """Per cluster, the 1-norm condition number of ``C_S`` on its rows.

        Args:
            maps: One map argument per patch (``None``: the reference's).

        Returns:
            ``(n_clusters,)``.
        """
        a, _, _, _ = self._blocks(maps)
        return _norm1(a) * _norm1(scimba.xp.linalg.inv(a))

    def residual(self, extraction: ExtractionOperator, scaled: Any) -> Any:
        """The relative residual ``|C E g|`` of all the rows, for probe vectors ``g``.

        Args:
            extraction: The operator to check.
            scaled: The scaled constraint entries (from :meth:`solve`).

        Returns:
            ``max |C E g| / max sum |C| |E g|`` over the rows and probes.
        """
        xp = scimba.xp
        local = xp.concatenate(extraction.apply(self.probes), axis=0)
        read = local[self.rows.entry_cols.device]  # (n_entries, n_probes)
        rows = self.rows.entry_rows.device
        n = self.rows.n_rows
        product = scimba.at(xp.zeros((n, read.shape[1])))[rows].add(
            scaled[:, None] * read
        )
        size = scimba.at(xp.zeros((n, read.shape[1])))[rows].add(
            xp.abs(scaled[:, None] * read)
        )
        return scimba.stop_gradient(xp.max(xp.abs(product)) / xp.max(size))

    def __call__(self, maps: Sequence[Any] | None = None) -> tuple:
        """``E`` at a geometry of the reference's topology, and its guard.

        Args:
            maps: One map argument per patch, the structure of the
                reference's ``spaces[p].map_parts()[1]`` (:func:`replace_leaves`
                builds them from new macro-mesh maps), ``None`` for a patch
                (or for all) left at the reference.

        Returns:
            ``(E, guard)``. ``guard`` holds ``residual`` (all rows, relative),
            ``matching`` (gap between the two sides' images), and
            ``condition_growth`` (largest cluster condition number over the
            reference's), and ``valid``: when it is false the weights of
            ``E`` are NaN.
        """
        xp = scimba.xp
        if maps is None:
            maps = [None] * len(self.reference_maps)
        weights, guard, scaled = self.solve(maps)
        candidate = self.extraction.with_weights(weights)
        guard["residual"] = self.residual(candidate, scaled)
        valid = (
            (guard["residual"] <= self.residual_tol)
            & (guard["matching"] <= 1e-10)
            & (guard["condition_growth"] <= self.condition_growth)
        )
        valid = valid & xp.isfinite(guard["residual"] + guard["condition_growth"])
        guard["valid"] = valid
        poisoned = tuple(xp.where(valid, w, xp.nan) for w in weights)
        return self.extraction.with_weights(poisoned), guard


def assert_valid(guard: dict) -> None:
    """Raise if a concrete guard of :class:`TracedContinuityExtraction` failed.

    Args:
        guard: The dictionary returned with ``E``.

    Raises:
        ValueError: If the reference's structure is not valid at that geometry.
    """
    if not bool(np.all(np.asarray(guard["valid"]))):
        numbers = {k: np.asarray(v).max() for k, v in guard.items() if k != "valid"}
        raise ValueError(
            "the reference's masters, rows or pattern do not hold at this "
            f"geometry ({numbers}): the gluing changed class or a cluster "
            "became singular; build a new reference there."
        )


def _structural_support(leaves: list) -> dict:
    """Per slave (flat local index), the masters its row of ``E`` may read."""
    support = {}
    for members, masters, params in leaves:
        base = set(int(q) for q in masters)
        for q in params:
            base |= support.get(int(q), {int(q)})
        frozen = frozenset(base)
        chosen = set(int(q) for q in masters)
        for s in members:
            if int(s) not in chosen:
                support[int(s)] = frozen
    return support


def traced_continuity_extraction(
    spaces: Sequence[PatchSpace],
    interfaces: Sequence[InterfaceSpec],
    priority: Any = None,
    per_cell: int | None = None,
    tol: float = 1e-10,
    max_cluster: int = 48,
    residual_tol: float = 1e-8,
    condition_growth: float = 1e4,
    seed: int = 0,
    pattern: str = "reference",
    points: Sequence[Any] = (),
) -> tuple:
    """The structure of a glued ``E`` on a reference geometry, its weights traced.

    Runs :func:`~...basis.continuity.continuity_extraction` on the reference
    (gluing classified, checked a posteriori), keeps its masters and the
    clusters' structure, and prepares the traced weights:

    - the constraint entries of every interface at the reference's sample
      points, as functions of the patch maps (the parametric jets of the
      local functions are constants; the chain rule reads the traced
      ``DF``, ``D^2 F``); an entry exists where a geometry can make it
      nonzero;
    - per slave, the masters its row reads: those of the reference ``E``
      (``pattern="reference"``), or every master the cluster tree lets it
      read (``"structural"``: a cluster's masters and what its parameters
      read, so that an entry zero at the reference by symmetry stays in
      the pattern, at the price of a denser ``E``);
    - the masters grouped by the slaves they reach (a cluster), and per
      cluster ``|S|`` rows among those touching the slaves on which
      ``C_S`` is invertible (column-pivoted QR, at the reference, once);
      the weights are ``W = -C_S^{-1} C_M`` on those rows.

    Args:
        spaces: The patches (scalar spaces, ``kind="jets"`` interfaces).
        interfaces: The interfaces (``order`` up to 2).
        priority: Master priority (:func:`~...continuity.extraction_from_constraints`).
        per_cell: Sample points per side cell (the builder's default).
        tol: Rank tolerance of the reference build.
        max_cluster: Largest cluster of the reference build solved densely.
        residual_tol: The guard's threshold on the residual of all rows.
        condition_growth: The guard's threshold on a cluster's condition
            number relative to the reference's.
        seed: Seed of the guard's probe vectors.
        pattern: ``"reference"`` or ``"structural"`` (see above). With the
            reference's pattern, a geometry that needs an entry the
            reference does not have fails the guard (residual).
        points: Point conditions at singular points
            (:func:`~...singular_points.block_continuity`): extraordinary
            vertices of order 0 or 1 and poles (``C^0`` or ``C^1``); their
            rows are traced like the interfaces', the guard's matching
            reads the vertex images and the collapse of the pole sides.

    Returns:
        ``(TracedContinuityExtraction, ContinuityReport)`` (the report of the
        reference build).

    Raises:
        RuntimeError: If a cluster's rows do not determine its slaves at the
            reference (a bug of the structure).
        ValueError: For an unknown ``pattern``.
    """
    if pattern not in ("reference", "structural"):
        raise ValueError(
            f"pattern must be 'reference' or 'structural', got {pattern!r}"
        )
    import scipy.linalg
    import scipy.sparse as sp

    reference, report = continuity_extraction(
        spaces,
        interfaces,
        priority=priority,
        per_cell=per_cell,
        tol=tol,
        max_cluster=max_cluster,
        points=points,
    )
    sizes = [int(s.n_dofs) for s in spaces]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    n_local = int(offsets[-1])
    rows = _ConstraintRows(
        spaces, interfaces, per_cell, offsets, points, gluing=report.gluing
    )
    reference_maps = [s.map_parts()[1] for s in spaces]
    with scimba.ensure_compile_time_eval():
        entries, _ = _values(rows, reference_maps)
    entries = np.asarray(entries)
    r_of, c_of = rows.entry_rows.array, rows.entry_cols.array
    scale = np.zeros(rows.n_rows)
    np.maximum.at(scale, r_of, np.abs(entries))
    scale = np.where(scale > 0.0, 1.0 / np.where(scale > 0.0, scale, 1.0), 0.0)
    c_ref = sp.csr_matrix(
        (entries * scale[r_of], (r_of, c_of)), shape=(rows.n_rows, n_local)
    )
    c_ref.sum_duplicates()
    occupied = sp.csr_matrix(
        (np.ones(r_of.size), (r_of, c_of)), shape=(rows.n_rows, n_local)
    ).tocsc()

    masters = reference.masters.array
    n_global = int(masters.size)
    global_of = -np.ones(n_local, dtype=np.int64)
    global_of[masters] = np.arange(n_global)
    if pattern == "structural":
        support = _structural_support(report.leaves)
    else:
        matrix = reference.matrix().tocsr()
        support = {}
        for f in np.flatnonzero(global_of < 0):
            cols = matrix.indices[matrix.indptr[f] : matrix.indptr[f + 1]]
            vals = matrix.data[matrix.indptr[f] : matrix.indptr[f + 1]]
            support[int(f)] = frozenset(int(masters[c]) for c in cols[vals != 0.0])
    reach = {}
    for slave, sup in support.items():
        for m in sup:
            reach.setdefault(m, []).append(slave)
    clusters = {}
    for m, slaves in reach.items():
        clusters.setdefault(tuple(sorted(slaves)), []).append(m)
    clusters = sorted(clusters.items(), key=lambda kv: kv[0][0])

    # Per cluster: the determining rows (pivoted QR at the reference).
    plan = []
    for slaves, cluster_masters in clusters:
        slaves = np.asarray(slaves, dtype=np.int64)
        touching = np.unique(
            np.concatenate(
                [
                    occupied.indices[occupied.indptr[s] : occupied.indptr[s + 1]]
                    for s in slaves
                ]
            )
        )
        a = c_ref[touching][:, slaves].toarray()
        # Columns equilibrated: the solve does not depend on their scaling,
        # the rank decision must not either (slaves in cells of very
        # different sizes, measured 4e-11 unscaled next to an X-point).
        norms = np.linalg.norm(a, axis=0)
        a = a / np.where(norms > 0.0, norms, 1.0)
        _, r_fac, piv = scipy.linalg.qr(a.T, mode="economic", pivoting=True)
        diag = np.abs(np.diag(r_fac))
        if diag.size < slaves.size or diag[slaves.size - 1] <= tol * diag[0]:
            ratio = (
                diag[min(slaves.size, diag.size) - 1] / diag[0] if diag.size else 0.0
            )
            raise RuntimeError(
                "a cluster's rows do not determine its slaves at the reference "
                f"({slaves.size} slaves, {touching.size} rows, rank ratio "
                f"{ratio:.1e}, masters {len(cluster_masters)}; a bug of the "
                "structure)."
            )
        plan.append(
            (slaves, np.sort(touching[piv[: slaves.size]]), np.sort(cluster_masters))
        )
    n_c = max(len(plan), 1)
    s_max = max((p[0].size for p in plan), default=1)
    m_max = max((p[2].size for p in plan), default=1)
    width = s_max + m_max

    # Entries of C into the padded blocks [A | B] of each cluster.
    csr_rows = np.argsort(r_of, kind="stable")
    bounds = np.searchsorted(r_of[csr_rows], np.arange(rows.n_rows + 1))
    targets, sources = [], []
    padding = np.zeros((n_c, s_max, width))
    for c, (slaves, chosen, cluster_masters) in enumerate(plan):
        column = {int(q): j for j, q in enumerate(slaves)}
        column.update({int(q): s_max + j for j, q in enumerate(cluster_masters)})
        for i, r in enumerate(chosen):
            for e in csr_rows[bounds[r] : bounds[r + 1]]:
                j = column.get(int(c_of[e]))
                if j is not None:
                    targets.append((c * s_max + i) * width + j)
                    sources.append(e)
        for i in range(slaves.size, s_max):
            padding[c, i, i] = 1.0

    # The weighted rows of E: every slave, its structural support as columns.
    where = {}
    for c, (slaves, _, cluster_masters) in enumerate(plan):
        for j, m in enumerate(cluster_masters):
            for i, s in enumerate(slaves):
                where[(int(s), int(m))] = (c * s_max + i) * (width - s_max) + j
    index, signs, w_rows, w_cols, w_src = [], [], [], [], []
    k_max = max((len(sup) for sup in support.values()), default=1)
    m_rows = max(
        1,
        max(
            sum(1 for f in range(offsets[p], offsets[p + 1]) if support.get(f))
            for p in range(len(spaces))
        ),
    )
    zero = n_c * s_max * (width - s_max)  # the padded zero of the solved vector
    for p in range(len(spaces)):
        idx = np.zeros(sizes[p], dtype=np.int64)
        sgn = np.zeros(sizes[p], dtype=np.int8)
        rows_p, cols_p = [], np.zeros((m_rows, k_max), dtype=np.int64)
        src_p = np.full((m_rows, k_max), zero, dtype=np.int64)
        for local in range(sizes[p]):
            f = int(offsets[p]) + local
            if global_of[f] >= 0:
                idx[local], sgn[local] = global_of[f], 1
                continue
            sup = sorted(support.get(f, ()))
            if not sup:
                continue
            slot = len(rows_p)
            rows_p.append(local)
            cols_p[slot, : len(sup)] = global_of[sup]
            src_p[slot, : len(sup)] = [where[(f, m)] for m in sup]
        index.append(idx)
        signs.append(sgn)
        w_rows.append(np.asarray(rows_p, dtype=np.int64))
        w_cols.append(cols_p[: max(len(rows_p), 0)])
        w_src.append(src_p)
    n_weighted = [r.size for r in w_rows]
    pattern_w = []
    for p in range(len(spaces)):
        mask = np.zeros((m_rows, k_max), dtype=np.int8)
        mask[: n_weighted[p]] = (w_src[p][: n_weighted[p]] != zero).astype(np.int8)
        pattern_w.append(mask)
        rows_pad = np.zeros(m_rows, dtype=np.int64)
        rows_pad[: n_weighted[p]] = w_rows[p]
        w_rows[p] = rows_pad
        cols_pad = np.zeros((m_rows, k_max), dtype=np.int64)
        cols_pad[: n_weighted[p]] = w_cols[p]
        w_cols[p] = cols_pad
    structure = ExtractionOperator(
        index=index,
        n_global=n_global,
        masters=masters,
        signs=signs,
        rows=w_rows,
        cols=w_cols,
        weights=[np.zeros((m_rows, k_max)) for _ in spaces],
        n_weighted=n_weighted,
        pattern=pattern_w,
    )
    rng = np.random.default_rng(seed)
    traced = TracedContinuityExtraction(
        extraction=structure,
        reference_maps=reference_maps,
        rows=rows,
        row_scale=scimba.xp.asarray(scale),
        block_shape=(n_c, s_max, width),
        block_targets=_table(np.asarray(targets, dtype=np.int64)),
        block_entries=_table(np.asarray(sources, dtype=np.int64)),
        block_padding=scimba.xp.asarray(padding),
        weight_sources=_table(np.concatenate(w_src).reshape(-1)),
        reference_condition=scimba.xp.ones((n_c,)),
        probes=scimba.xp.asarray(rng.standard_normal((n_global, 2))),
        n_clusters=len(plan),
        largest_cluster=int(s_max if plan else 0),
        residual_tol=float(residual_tol),
        condition_growth=float(condition_growth),
    )
    with scimba.ensure_compile_time_eval():
        conditions = np.asarray(_conditions(traced, [None] * len(spaces)))
        traced.reference_condition = scimba.xp.asarray(conditions)
        weights, _, _ = _solve(traced, [None] * len(spaces))
    traced.extraction = structure.with_weights(
        tuple(scimba.xp.asarray(np.asarray(w)) for w in weights)
    )
    return traced, report


@scimba.jit
def _values(rows: _ConstraintRows, maps: Any) -> tuple:
    """The :meth:`_ConstraintRows.values` in one compiled call (setup)."""
    return rows.values(maps)


@scimba.jit
def _solve(traced: TracedContinuityExtraction, maps: Any) -> tuple:
    """The :meth:`TracedContinuityExtraction.solve` in one compiled call (setup)."""
    return traced.solve(maps)


@scimba.jit
def _conditions(traced: TracedContinuityExtraction, maps: Any) -> Any:
    """The :meth:`TracedContinuityExtraction.conditions` call (setup)."""
    return traced.conditions(maps)
