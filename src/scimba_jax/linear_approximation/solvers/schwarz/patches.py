"""Patches of DOFs for the Schwarz methods, and the rules that build them.

A rule is a callable ``scheme -> tuple of DOF index arrays`` (the contract of
the historical ``face_patches``, ``cell_patches``...). ``PatchSet`` turns the
arrays into what an application reads: a padded index table, a mask, the
multiplicities, a partition of unity and a colouring. ``Subdomains`` is the
rule of a domain decomposition: cells grouped by mesh kind (index boxes on a
Cartesian mesh, the blocks of a block-structured container, labels or a
coordinate bisection on an unstructured mesh), grown by ``overlap`` layers of
face neighbours, and turned into DOFs by the ``"closure"`` or ``"interior"``
rule (notes/schwarz_dd_plan.md).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.unstructured_mesh import cell_corners
from scimba_jax.linear_approximation.solvers.preconditioners import (
    _face_neighbours,
    _patch_cell_dofs,
    _space_cell_dofs,
)
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.host_graph import (
    members_of,
    padded_groups,
    pattern_colours,
    table_pattern,
)
from scimba_jax.utils.scimba_pytree import array_digest, pytree_value_key


def value_key(obj: Any) -> tuple:
    """A hashable key for the value of a pytree: its structure and bytes.

    For the objects a preconditioner holds (a coarse space, a model scheme):
    the preconditioner sits in the hashed, static solver of a jitted solve, so
    an identity comparison recompiles the solve for every new but identical
    object (measured: 2 compilations for a second identical two-level
    Schwarz).

    Args:
        obj: A pytree, or None.

    Returns:
        ``(treedef, digest)``.
    """
    return (None,) if obj is None else pytree_value_key(obj)


def blocks_of_dof(blocks: list, n_dofs: int) -> np.ndarray:
    """``(n_dofs, max_multiplicity)`` of block indices, padded with ``-1``.

    Args:
        blocks: One index array per block.
        n_dofs: The number of DOFs.

    Returns:
        The table.
    """
    sizes = [len(block) for block in blocks]
    owner = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.int64)
    index = np.repeat(np.arange(len(blocks)), sizes)
    return padded_groups(owner.astype(np.int64), (index,), n_dofs, (-1,))[0]


def overlap_colours(table: np.ndarray, n_blocks: int) -> np.ndarray:
    """Colour the blocks so that two of the same colour are disjoint.

    Args:
        table: ``blocks_of_dof``.
        n_blocks: The number of blocks.

    Returns:
        One colour per block.
    """
    return pattern_colours(table_pattern(np.asarray(table), n_blocks))


class PatchSet:
    """DOF patches as a padded table, with what the Schwarz methods read.

    ``idx (n_patch, width)`` holds each patch's DOFs, padded with the
    scratch slot ``n_dofs``; ``mask`` marks the real slots. DOFs no block
    covers become singleton patches (``cover=True``), listed after the
    ``n_core`` blocks of the rule.

    Args:
        blocks: One index array per patch.
        n_dofs: The number of DOFs.
        cover: Add the uncovered DOFs as singletons.
        owner: The patch owning each DOF for the restricted partition, or
            None (the first patch holding it).
    """

    def __init__(self, blocks: Any, n_dofs: int, cover: bool = True, owner: Any = None):
        blocks = [np.unique(np.asarray(b, dtype=np.int64).reshape(-1)) for b in blocks]
        self.n_core = len(blocks)
        if cover:
            covered = np.zeros(n_dofs, dtype=bool)
            for block in blocks:
                covered[block] = True
            blocks += [np.array([dof]) for dof in np.flatnonzero(~covered)]
        self.blocks = tuple(blocks)
        self.n_dofs = int(n_dofs)
        sizes = [len(block) for block in blocks]
        self.width = max(sizes)
        rows = np.repeat(np.arange(len(blocks)), sizes)
        (self.idx,) = padded_groups(
            rows, (np.concatenate(blocks),), len(blocks), (n_dofs,)
        )
        self.mask = (self.idx < n_dofs).astype(float)
        self.multiplicity = np.bincount(
            np.concatenate(blocks), minlength=n_dofs
        ).astype(np.int64)
        self._table = None
        self._colours = None
        self._owner = None if owner is None else np.asarray(owner, dtype=np.int64)
        #: The stars of the singular points, a second ``PatchSet`` solved apart
        #: (``Schwarz._topology``); ``stars.border`` marks the singular DOFs.
        self.stars = None

    @property
    def n_patches(self) -> int:
        """All patches, singletons included."""
        return len(self.blocks)

    @property
    def table(self) -> np.ndarray:
        """``blocks_of_dof`` of the patches."""
        if self._table is None:
            self._table = blocks_of_dof(list(self.blocks), self.n_dofs)
        return self._table

    @property
    def colours(self) -> np.ndarray:
        """One colour per patch, two patches of a colour disjoint."""
        if self._colours is None:
            self._colours = overlap_colours(self.table, self.n_patches)
        return self._colours

    def partition(self, kind: str) -> np.ndarray:
        """Weights ``D_i`` on each patch's slots, ``(n_patch, width)``.

        Args:
            kind: ``"none"`` (ones), ``"multiplicity"`` (``1 / m``, summing
                to one over the patches of a DOF) or ``"owner"`` (one for the
                first patch holding the DOF, zero elsewhere: the restricted
                prolongation of RAS).

        Returns:
            The weights, zero on the padding.

        Raises:
            ValueError: On an unknown kind.
        """
        if kind == "none":
            return self.mask.copy()
        safe = np.minimum(self.idx, self.n_dofs - 1)
        if kind == "multiplicity":
            return self.mask / np.maximum(self.multiplicity[safe], 1)
        if kind == "owner":
            owner = self.table[:, 0].copy()
            if self._owner is not None:
                # given owners, where the patch holds the DOF (else the first)
                given = self._owner
                holds = (given >= 0) & np.any(self.table == given[:, None], axis=1)
                owner[holds] = given[holds]
            patch = np.arange(self.n_patches)[:, None]
            return self.mask * (owner[safe] == patch)
        raise ValueError(f"partition {kind!r}: expected none, multiplicity or owner")

    def restrict(self, r: Any) -> Any:
        """``R_i r`` for every patch, ``(n_patch, width)``.

        Args:
            r: A global vector, flat.

        Returns:
            The patch values, zero on the padding.
        """
        padded = scimba.xp.concatenate([r, scimba.xp.zeros(1, dtype=r.dtype)])
        return padded[scimba.xp.asarray(self.idx)] * scimba.xp.asarray(self.mask)

    def prolong(self, z: Any) -> Any:
        """``sum_i R_i^T z_i``, by scatter-add.

        Args:
            z: Patch values, ``(n_patch, width)``.

        Returns:
            The global vector, flat.
        """
        out = scimba.xp.zeros(self.n_dofs + 1, dtype=z.dtype)
        return scimba.at(out)[scimba.xp.asarray(self.idx)].add(z)[: self.n_dofs]


# ── Subdomains: cells grouped, grown, turned into DOFs ───────────────────────


def _cell_table(scheme: Any) -> np.ndarray:
    """Global DOFs of every cell, ``(n_cells, k)``, cells of a container stacked."""
    if hasattr(scheme, "schemes"):
        rows = _patch_cell_dofs(scheme, scheme.schemes)
        width = max(r.shape[1] for r in rows)
        # pad with each row's first DOF (a repeat, not a new DOF)
        return np.concatenate(
            [np.pad(r, ((0, 0), (0, width - r.shape[1])), mode="edge") for r in rows]
        )
    spaces = getattr(scheme, "variables_list", None) or [scheme.variables]
    offset, parts = 0, []
    for variables in spaces:
        parts.append(_space_cell_dofs(variables, offset))
        offset += int(scimba.xp.size(variables.dofsl))
    return np.concatenate(parts, axis=1)


def _cell_graph(scheme: Any) -> tuple:
    """Face neighbours of the stacked cells, across a container's traces too."""
    # a multi-space scheme has no single `variables`: its spaces share one mesh
    meshes = [_mesh_of(s) for s in getattr(scheme, "schemes", [scheme])]
    starts = np.cumsum([0] + [int(m.n_cells_total) for m in meshes])
    left, right = [], []
    for start, mesh in zip(starts, meshes):
        a, b = _face_neighbours(mesh)
        left.append(start + a)
        right.append(start + b)
    traces = getattr(scheme, "traces", None)
    block = getattr(scheme, "block_mesh", None)
    if traces is not None and len(traces.patch_left):
        left.append(starts[traces.patch_left] + traces.cell_left)
        right.append(starts[traces.patch_right] + traces.cell_right)
    elif block is not None and int(getattr(block, "n_interface_faces", 0)):
        # a conforming container keeps no traces: the interface topology
        # (overlap layers did not cross the patches before, silently)
        patch_l, patch_r, cell_l, cell_r = block.interface_topology()
        left.append(starts[np.asarray(patch_l)] + np.asarray(cell_l))
        right.append(starts[np.asarray(patch_r)] + np.asarray(cell_r))
    return np.concatenate(left), np.concatenate(right), int(starts[-1])


def _mesh_of(scheme: Any) -> Any:
    spaces = getattr(scheme, "variables_list", None) or [scheme.variables]
    return spaces[0].mesh


def grow(cells: np.ndarray, graph: tuple, layers: int) -> np.ndarray:
    """``cells`` and ``layers`` rings of face neighbours around them.

    Args:
        cells: Cell indices.
        graph: ``(left, right, n_cells)`` of the face neighbours.
        layers: How many rings.

    Returns:
        The grown cell set, sorted.
    """
    left, right, n_cells = graph
    inside = np.zeros(n_cells, dtype=bool)
    inside[cells] = True
    for _ in range(layers):
        touched = inside[left] | inside[right]
        inside[left[touched]] = True
        inside[right[touched]] = True
    return np.flatnonzero(inside)


def cartesian_boxes(n_cells: tuple, parts: tuple) -> list:
    """Index boxes of a structured mesh, cells numbered in C order.

    Args:
        n_cells: Cells per axis.
        parts: Boxes per axis.

    Returns:
        One cell array per box.
    """
    grid = np.arange(int(np.prod(n_cells))).reshape(n_cells)
    ranges = [np.array_split(np.arange(n), p) for n, p in zip(n_cells, parts)]
    boxes = []
    for choice in np.ndindex(*parts):
        sub = grid[np.ix_(*[ranges[a][c] for a, c in enumerate(choice)])]
        boxes.append(sub.reshape(-1))
    return boxes


def coordinate_bisection(centres: np.ndarray, parts: int) -> np.ndarray:
    """Recursive coordinate bisection: ``parts`` groups of nearly equal size.

    Each step splits the largest group across its widest coordinate, at the
    median weighted by how the remaining parts divide.

    Args:
        centres: ``(n_cells, dim)`` cell centres.
        parts: The number of groups.

    Returns:
        One label per cell.
    """
    labels = np.zeros(len(centres), dtype=np.int64)

    def split(members, count, first):
        if count == 1:
            labels[members] = first
            return
        points = centres[members]
        axis = int(np.argmax(np.ptp(points, axis=0)))
        order = members[np.argsort(points[:, axis], kind="stable")]
        low = count // 2
        cut = int(round(len(order) * low / count))
        split(order[:cut], low, first)
        split(order[cut:], count - low, first + low)

    split(np.arange(len(centres)), int(parts), 0)
    return labels


def _cell_centres(mesh: Any) -> np.ndarray:
    """Mean of each cell's nodes (unstructured) for the bisection."""
    nodes = np.asarray(mesh.nodes)
    return nodes[np.asarray(mesh.cells)].mean(axis=1)


#: The bisections of unstructured meshes, by (parts, cells, nodes), and the
#: latest one by (parts, cells): read back inside a trace, where the nodes
#: are tracers (NOTES.md).
_BISECTIONS = BoundedCache(32)


def _bisection_seeds(mesh: Any, parts: int) -> list:
    """The coordinate bisection of an unstructured mesh, cached."""

    def digest(table: Any) -> str:
        return array_digest((getattr(table, "array", table),))

    latest = (int(parts), digest(mesh.cells))
    nodes = mesh.nodes
    if scimba.is_tracing(nodes):
        seeds = _BISECTIONS.get(latest)
        if seeds is None:
            raise ValueError(
                "Subdomains bisects an unstructured mesh by its node "
                "coordinates, which are traced here: set the rule up once "
                "outside the trace (Schwarz.prepare(scheme), which solve_pure "
                "and solve_pure_batch call), or name cell groups with labels=."
            )
        return seeds
    key = latest + (digest(nodes),)
    seeds = _BISECTIONS.get(key)
    if seeds is None:
        labels = coordinate_bisection(_cell_centres(mesh), int(parts))
        seeds = [np.flatnonzero(labels == k) for k in range(int(parts))]
        _BISECTIONS[key] = seeds
    _BISECTIONS[latest] = seeds
    return seeds


def dofs_of_cells(
    table: np.ndarray, cells: np.ndarray, rule: str, everywhere: Any = None
) -> np.ndarray:
    """The DOFs of a cell set by the ``"closure"`` or ``"interior"`` rule.

    ``"closure"``: every DOF of the cells (an overlapping decomposition, DG).
    ``"interior"``: the DOFs whose every cell is in the set, the others being
    the artificial boundary, Dirichlet for the local problem (continuous
    elements: Lagrange, RT, Nedelec, splines).

    Args:
        table: ``(n_cells, k)`` global DOFs of every cell.
        cells: The cell set.
        rule: ``"closure"`` or ``"interior"``.
        everywhere: :func:`cells_per_dof` of the whole table, for a caller
            that asks for many cell sets of one table; computed if None.

    Returns:
        Sorted DOF indices.

    Raises:
        ValueError: On an unknown rule.
    """
    inside = table[cells].reshape(-1)
    if rule == "closure":
        return np.unique(inside)
    if rule != "interior":
        raise ValueError(f"rule {rule!r}: expected 'closure' or 'interior'")
    if everywhere is None:
        everywhere = cells_per_dof(table)
    n = everywhere.size
    here = _cells_per_dof(table, np.asarray(cells), n)
    candidates = np.unique(inside)
    return candidates[here[candidates] == everywhere[candidates]]


def cells_per_dof(table: np.ndarray) -> np.ndarray:
    """How many cells of ``table`` hold each DOF (for :func:`dofs_of_cells`).

    Args:
        table: ``(n_cells, k)`` global DOFs of every cell.

    Returns:
        ``(n_dofs,)`` counts.
    """
    return _cells_per_dof(table, np.arange(table.shape[0]), int(table.max()) + 1)


def _cells_per_dof(table: np.ndarray, cells: np.ndarray, n: int) -> np.ndarray:
    """How many of ``cells`` hold each DOF (a DOF listed twice in a row once)."""
    rows = np.repeat(cells, table.shape[1])
    pairs = np.unique(np.stack([rows, table[cells].reshape(-1)], axis=1), axis=0)
    return np.bincount(pairs[:, 1], minlength=n)


class _CellStars:
    """The DOFs of the cell stars a subclass's ``cells`` gives (empty ones dropped)."""

    def __call__(self, scheme: Any) -> tuple:
        """The stars' DOFs.

        Args:
            scheme: A scheme or a conforming container.

        Returns:
            One sorted DOF array per star.
        """
        table = _cell_table(scheme)
        constrained = (
            constrained_dofs(scheme)
            if self.constrained == "drop"
            else np.zeros(0, dtype=np.int64)
        )
        everywhere = cells_per_dof(table) if self.rule == "interior" else None
        blocks = (
            np.setdiff1d(dofs_of_cells(table, c, self.rule, everywhere), constrained)
            for c in self.cells(scheme)
        )
        return tuple(b for b in blocks if len(b))


@dataclasses.dataclass(frozen=True)
class SplineSupportStars(_CellStars):
    """One patch per H1 B-spline: the cells of its support (AFW for splines).

    The spline counterpart of :class:`VertexStars`. On a smooth spline space
    (``C^{p-1}``) no H(curl) or H(div) function fits in the four cells around
    a mesh vertex, so the vertex star of Arnold, Falk and Winther is empty;
    the support of an H1 B-spline (``(p + 1)^2`` cells, fewer at a C^0 line)
    is the star that carries the kernel: the gradient (or rot) of that
    B-spline is a combination of the vector functions supported inside it,
    which the ``"interior"`` rule keeps. With the lowest regularity the
    support of a hat function is the vertex star, so this is AFW itself.
    The constrained DOFs are left out, as for :class:`VertexStars`.

    The H1 numbering is rebuilt from the vector space's own meshes and spline
    degree (``basis.spline_multipatch``): on a container its conforming
    extraction, so a star crosses the patch interfaces.

    Args:
        rule: ``"interior"`` (AFW) or ``"closure"``.
        constrained: ``"drop"`` or ``"keep"`` (see :class:`VertexStars`).
        layers: Rings of face neighbours added around each support (0: the
            support itself).
    """

    rule: str = "interior"
    constrained: str = "drop"
    layers: int = 0

    def cells(self, scheme: Any) -> list:
        """The stacked cells of the support of each H1 B-spline.

        Args:
            scheme: A spline H(curl) / H(div) scheme or conforming container.

        Returns:
            One cell array per H1 function.
        """
        from scimba_jax.linear_approximation.basis.spline_multipatch import (
            spline_derham_extraction,
            spline_derham_space,
        )

        patches = getattr(scheme, "schemes", [scheme])
        basis = patches[0].variables.trial_basis
        p = int(np.max(basis.spline_order))
        r = int(np.max(basis.spline_regularity))
        meshes = [s.variables.mesh for s in patches]
        tables = [
            np.asarray(spline_derham_space(m, "h1", p, r).connectivity) for m in meshes
        ]
        if hasattr(scheme, "schemes"):
            index = spline_derham_extraction(scheme.block_mesh, "h1", p, r).index
            tables = [t_.array[t] for t_, t in zip(index, tables)]
        stars = [s for s in members_of(np.concatenate(tables)) if len(s)]
        if self.layers:
            graph = _cell_graph(scheme)
            stars = [grow(star, graph, self.layers) for star in stars]
        return stars


@dataclasses.dataclass(frozen=True)
class Subdomains:
    """A domain decomposition as a patch rule, by mesh kind.

    - a block-structured container: its blocks are the subdomains, or the
      unions of blocks that ``merge`` lists (a block in no group stays
      alone): a stack of thin blocks strongly coupled across them (the
      layers of a flux-aligned mesh) is one subdomain then;
    - a Cartesian mesh: ``parts`` index boxes per axis;
    - an unstructured mesh: the cell groups named ``labels``
      (``mesh.cell_groups``, e.g. gmsh physical groups), or else a recursive
      coordinate bisection into ``parts`` groups.

    Each is grown by ``overlap`` layers of face neighbours and turned into
    DOFs by ``rule``. Equal by value (it sits in a smoother's identity key).

    Args:
        parts: Boxes per axis (Cartesian) or the number of groups (bisection);
            ignored for a container or with ``labels``.
        overlap: Layers of cells added around each subdomain.
        rule: ``"closure"`` or ``"interior"`` (see ``dofs_of_cells``).
        labels: Names of cell groups of an unstructured mesh, or None.
        merge: For a container, groups of block indices (a tuple of tuples)
            each made one subdomain; None: one subdomain per block.
        cells_per_part: An unstructured mesh's bisection: the number of
            groups from the cell count, ``max(2, round(n_cells /
            cells_per_part))``, in place of ``parts`` (a size rule for the
            coarse space of a two-level method; NOTES, "GDSW
            subdomains by size").
    """

    parts: Any = 2
    overlap: int = 1
    rule: str = "closure"
    labels: tuple | None = None
    merge: tuple | None = None
    cells_per_part: int | None = None

    def cells(self, scheme: Any) -> list:
        """The (grown) cell sets, in the stacked numbering of ``_cell_table``.

        Args:
            scheme: A scheme or a block-structured container.

        Returns:
            One cell array per subdomain.
        """
        graph = _cell_graph(scheme)  # once, not per subdomain
        return [grow(seed, graph, int(self.overlap)) for seed in self.seeds(scheme)]

    def seeds(self, scheme: Any) -> list:
        """The cell sets before the overlap: a partition of the cells.

        Args:
            scheme: A scheme or a block-structured container.

        Returns:
            One cell array per subdomain.
        """
        if hasattr(scheme, "schemes"):
            starts = np.cumsum(
                [0] + [int(s.variables.mesh.n_cells_total) for s in scheme.schemes]
            )
            seeds = [np.arange(a, b) for a, b in zip(starts[:-1], starts[1:])]
            if self.merge is not None:
                seeds = _merged_seeds(seeds, self.merge)
        else:
            mesh = _mesh_of(scheme)
            if self.labels is not None:
                groups = mesh.cell_groups
                seeds = [np.asarray(groups[name]) for name in self.labels]
            elif hasattr(mesh, "cells"):
                parts = int(self.parts)
                if self.cells_per_part is not None:
                    n = int(np.asarray(mesh.cells).shape[0])
                    parts = max(2, round(n / int(self.cells_per_part)))
                seeds = _bisection_seeds(mesh, parts)
            else:
                n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
                parts = self.parts
                if np.isscalar(parts):
                    parts = (int(parts),) * len(n_cells)
                seeds = cartesian_boxes(n_cells, tuple(int(p) for p in parts))
        return seeds

    def owners(self, scheme: Any) -> np.ndarray:
        """The subdomain owning each DOF: the first seed whose cells hold it.

        The restricted (RAS / ORAS) partition of the non-overlapping split,
        not of the grown patches.

        Args:
            scheme: A scheme or a block-structured container.

        Returns:
            ``(n_dofs,)`` subdomain indices (-1 where no seed holds the DOF).
        """
        table = _cell_table(scheme)
        owner = np.full(int(table.max()) + 1, -1, dtype=np.int64)
        for index, seed in reversed(list(enumerate(self.seeds(scheme)))):
            owner[np.unique(table[seed])] = index
        return owner

    def __call__(self, scheme: Any) -> tuple:
        """The subdomains' DOFs.

        Args:
            scheme: A scheme or a block-structured container.

        Returns:
            One sorted DOF array per subdomain.
        """
        table = _cell_table(scheme)
        everywhere = cells_per_dof(table) if self.rule == "interior" else None
        return tuple(
            dofs_of_cells(table, c, self.rule, everywhere) for c in self.cells(scheme)
        )


def _merged_seeds(seeds: list, merge: tuple) -> list:
    """Block seeds joined by the groups of ``merge``, the others alone, in order."""
    group_of = {}
    for g, group in enumerate(merge):
        for block in group:
            block = int(block)
            if not 0 <= block < len(seeds) or block in group_of:
                raise ValueError(
                    f"merge: block {block} is out of range or in two groups."
                )
            group_of[block] = g
    out, done = [], set()
    for block, seed in enumerate(seeds):
        g = group_of.get(block)
        if g is None:
            out.append(seed)
        elif g not in done:
            done.add(g)
            out.append(np.concatenate([seeds[int(b)] for b in sorted(merge[g])]))
    return out


def constrained_dofs(scheme: Any) -> np.ndarray:
    """The flat DOFs a scheme imposes strongly (Dirichlet rows), maybe empty.

    Read off the scheme (``constrained_flat_dofs``), not off a ``Level``: a
    level of a block-linearised scheme assembles its element matrices.

    Args:
        scheme: A scheme.

    Returns:
        Sorted indices.
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        constrained_flat_dofs,
    )

    try:
        found = constrained_flat_dofs(scheme)
    except AttributeError:  # a stub without the scheme API (tests)
        return np.zeros(0, dtype=np.int64)
    return np.zeros(0, dtype=np.int64) if found is None else np.unique(found)


def cell_vertices(mesh: Any) -> np.ndarray:
    """The ``2**dim`` vertices of each cell, ``(n_cells, 2**dim)``.

    Corner nodes of an unstructured mesh; on a Cartesian mesh the vertex grid
    ``(n + 1)`` per axis, numbered in C order like the cells.

    Args:
        mesh: The mesh.

    Returns:
        Vertex ids.
    """
    if hasattr(mesh, "cells"):
        return cell_corners(np.asarray(mesh.cells), int(mesh.order), int(mesh.dim))
    n_cells = tuple(int(n) for n in np.atleast_1d(mesh.n_cells))
    vertex_grid = np.arange(int(np.prod([n + 1 for n in n_cells]))).reshape(
        tuple(n + 1 for n in n_cells)
    )
    cells = np.stack(
        np.meshgrid(*[np.arange(n) for n in n_cells], indexing="ij"), -1
    ).reshape(-1, len(n_cells))
    corners = np.array(list(np.ndindex(*(2,) * len(n_cells))))
    return np.stack([vertex_grid[tuple((cells + c).T)] for c in corners], axis=1)


@dataclasses.dataclass(frozen=True)
class VertexStars(_CellStars):
    """One patch per mesh vertex: the cells around it (Arnold-Falk-Winther).

    With ``rule="interior"`` the DOFs are those of the faces (RT), edges
    (Nedelec) or nodes inside the star, the patch's boundary held at zero:
    the smoother of Arnold, Falk and Winther, uniform in the weight of the
    divergence (or curl) term, since the stars carry a basis of the kernel.
    The constrained DOFs (Dirichlet rows) are left out, as in the space of
    the theory: a boundary face has one cell, so the interior rule would put
    it in the stars of all that cell's vertices (multiplicity 4 on quads
    against 2 inside, ``lambda_max(M^-1 A) = 4``).

    Args:
        rule: ``"interior"`` (AFW) or ``"closure"``.
        constrained: ``"drop"`` (the constrained DOFs left out, solved as
            exact singletons) or ``"keep"`` (in every star the rule puts
            them in).
    """

    rule: str = "interior"
    constrained: str = "drop"

    def cells(self, scheme: Any) -> list:
        """The cells around each vertex.

        Args:
            scheme: A one-mesh scheme.

        Returns:
            One cell array per vertex that has cells.
        """
        return [s for s in members_of(cell_vertices(_mesh_of(scheme))) if len(s)]
