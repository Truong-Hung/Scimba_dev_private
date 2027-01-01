"""Fast volume assembly of the CG-FEM schemes (internal, ``assembly="auto"``).

The weak form is read point by point through jet probes: its flux ``N_s`` and
tangents ``D_{s,t}`` meet tables of basis jets, ``T_c = M_c(q) @ T_0``.
What is not covered falls back to the general path.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import functools
import hashlib
import math
import re
import types
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.galerkin import (
    as_param_function,
    placeholder_pre_computation_context,
)
from scimba_jax.linear_approximation.galerkin.jet_probe import (
    JetOrderError,
    probe_param_function,
    probes_relaxed,
    relaxed_probes,
    strict_probes,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    stored_volume_geometry,
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.variables.variables_dg import cell_projection
from scimba_jax.physical_models.abstract_field_model import static_field_memo
from scimba_jax.physical_models.abstract_postprocessing_op import (
    apply_post_processing,
    wrap_post_processed,
)
from scimba_jax.physical_models.abstract_weak_form import (
    CellContext,
    TablePoint,
    evaluate_in_cell,
    known_fields_as_zeros,
    patch_fields,
    table_point,
)
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.memo import memo
from scimba_jax.utils.scimba_pytree import pytree_value_key

# ----------------------------------------------------------------------------
# Spaces and layouts
# ----------------------------------------------------------------------------


# Frozen dataclasses: the plan travels in the aux_data (value equality, hash).
@dataclass(frozen=True)
class Layout:
    """How one space's jet is laid out.

    Args:
        kind: ``"nodal"`` or ``"field"``.
        n_rep: Components sharing one block (nodal) or 1 (field).
        n_b: Entries of one block jet (``jet_length(dim, order)`` nodal,
            ``size`` times that for a field).
        k: Basis functions per cell.
        size: Components of the field the probe carries.
        signed: Orientation signs on the coefficients (vector elements).
        order: Highest derivative the jet carries: 1 (value, gradient) or 2
            (and the Hessian's upper triangle).
    """

    kind: str
    n_rep: int
    n_b: int
    k: int
    size: int
    signed: bool
    order: int = 1


class Spaces(NamedTuple):
    """What the engine reads of a scheme, single- or multi-space.

    Args:
        variables: One FE space per unknown.
        offsets: Where each space's components start in the form's output.
        n_eqs: Equations (rows) per space.
        single: The form takes one argument, not a list.
    """

    variables: tuple
    offsets: tuple
    n_eqs: tuple
    single: bool


def _x_dim(mesh: Any) -> int:
    """Dimension of the points the basis is evaluated at: the ambient one."""
    return int(getattr(mesh, "ambient_dim", None) or mesh.dim)


def _nodal_contract(variables: Any) -> bool:
    """Whether the space expands its coefficients the nodal way."""
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE

    if not isinstance(variables, VariablesFE):
        return False
    cls = type(variables)
    return (
        cls.local_expansion_from_gathered is VariablesFE.local_expansion_from_gathered
        and cls.local_test_expansion_pure is VariablesFE.local_test_expansion_pure
        and variables.trial_basis is variables.test_basis
    )


def _dg_contract(variables: Any) -> bool:
    """Whether the space is a DG space read the nodal way (one block per cell)."""
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

    return (
        type(variables).local_test_expansion_pure
        is VariablesDG.local_test_expansion_pure
        if isinstance(variables, VariablesDG)
        else False
    ) and variables.trial_basis is variables.test_basis


def _vector_contract(variables: Any) -> bool:
    """Whether the space is a signed vector element (Raviart-Thomas, Nedelec)."""
    from scimba_jax.linear_approximation.variables.variables_vector_element import (
        VariablesVectorElement,
    )

    return (
        isinstance(variables, VariablesVectorElement)
        and getattr(variables, "signs", None) is not None
        and variables.trial_basis is variables.test_basis
        # several fields per space: read by the general assembly
        and getattr(variables, "n_fields", 1) == 1
    )


def jet_length(dim: int, order: int) -> int:
    """Entries of one component's jet: value, gradient, Hessian's upper triangle.

    Args:
        dim: Space dimension.
        order: 1 or 2.

    Returns:
        ``1 + dim``, plus ``dim (dim + 1) / 2`` at order 2.
    """
    return 1 + dim + (dim * (dim + 1) // 2 if order == 2 else 0)


def _symmetric(entries: scimba.xp.ndarray, dim: int) -> scimba.xp.ndarray:
    """``(..., dim (dim + 1) / 2)`` upper-triangle entries -> ``(..., dim, dim)``."""
    rows, cols = np.triu_indices(dim)
    full = scimba.xp.zeros(entries.shape[:-1] + (dim, dim), entries.dtype)
    full = scimba.at(full)[..., rows, cols].set(entries)
    return scimba.at(full)[..., cols, rows].set(entries)


def layout_of(variables: Any, dim: int, order: int = 1) -> Layout | None:
    """The jet layout of a space, or ``None`` if the engine does not cover it.

    Args:
        variables: The FE space.
        dim: Space dimension.
        order: The jet's order.

    Returns:
        The layout, or ``None`` (an unknown element, or a post-processed
        vector element).
    """
    k = int(variables.trial_basis.nb_basis)
    n = jet_length(dim, order)
    op = getattr(variables, "post_processing", None)
    if op is not None and not getattr(op, "pointwise", True):
        return None  # Op(u) at a point reads the whole cell: no jet
    if _nodal_contract(variables) or _dg_contract(variables):
        # Components last: (n_nodes, o) in CG, (n_cells, k, o) in DG.
        o = int(variables.dofsl.shape[-1])
        return Layout("nodal", o, n, k, o, False, order)
    if getattr(variables, "post_processing", None) is not None:
        return None
    if _vector_contract(variables):
        size = int(variables.trial_basis.out_dim)
        return Layout("field", 1, size * n, k, size, True, order)
    return None


def _component_jet(s: int, n_comp: int, dim: int, order: int = 1) -> list[int]:
    """Positions of component ``s`` in a field jet (values, gradients, Hessians)."""
    out = [s] + [n_comp + s * dim + k for k in range(dim)]
    if order == 2:
        h = dim * (dim + 1) // 2
        out += [n_comp * (1 + dim) + s * h + m for m in range(h)]
    return out


def _unpack(jet: scimba.xp.ndarray, size: int, dim: int) -> tuple:
    """``(value, slope, hess or None)`` of a field jet."""
    value = jet[:size]
    slope = jet[size : size * (1 + dim)].reshape(size, dim)
    if jet.shape[0] == size * (1 + dim):
        return value, slope, None
    hess = _symmetric(jet[size * (1 + dim) :].reshape(size, -1), dim)
    return value, slope, hess


def _field_jet(
    layout: Layout, blocks: scimba.xp.ndarray, dim: int
) -> scimba.xp.ndarray:
    """The probe's field jet (values, gradients, Hessians) from block jets."""
    if layout.kind == "field":
        return blocks[..., 0, :]
    values = blocks[..., 0]
    grads = blocks[..., 1 : 1 + dim].reshape(*blocks.shape[:-2], -1)
    hess = blocks[..., 1 + dim :].reshape(*blocks.shape[:-2], -1)
    return scimba.xp.concatenate([values, grads, hess], axis=-1)


def _split_trial(layout: Layout, d: scimba.xp.ndarray, dim: int) -> scimba.xp.ndarray:
    """A tangent's trial axis (a field jet) split into ``(n_rep, n_b)`` blocks."""
    if layout.kind == "field":
        return d[..., None, :]
    idx = [
        np.asarray(_component_jet(o, layout.n_rep, dim, layout.order))
        for o in range(layout.n_rep)
    ]
    xp = np if isinstance(d, np.ndarray) else scimba.xp  # host input: no program
    return xp.stack([d[..., i] for i in idx], axis=-2)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


#: Cells per batch when the tables are computed (see ``_space_tables``).
_TABLE_CELL_CHUNK = 64


def _reduced_table(table: Any, components: tuple | None) -> Any:
    """One cell's table, or its first component and how far the others are."""
    if components is None:
        return table
    parts = [table[:, np.asarray(rows)] for rows in components]
    first = parts[0]
    diffs = [scimba.xp.max(scimba.xp.abs(part - first)) for part in parts[1:]]
    mags = [scimba.xp.max(scimba.xp.abs(part)) for part in parts]
    # Never empty: the batched loop around it cannot stack zero-sized outputs.
    return (
        first,
        scimba.xp.stack(diffs) if diffs else scimba.xp.zeros((1,)),
        scimba.xp.stack(mags),
    )


def _cell_tables(
    scheme: Any, s: int, order: int, reduce: tuple | None, cell: Any
) -> tuple:
    """Weights and points of one cell of space ``s``'s mesh, every space's jets."""
    variables = scheme._fast_spaces().variables
    mesh = variables[s].mesh
    x_hat_quad = unit_cell_quad_points(mesh)
    rows, cols = np.triu_indices(_x_dim(mesh))

    def jet(f, x):
        parts = [f(x), scimba.jacfwd(f)(x).reshape(-1)]
        if order == 2:
            parts.append(scimba.hessian(f)(x)[:, rows, cols].reshape(-1))
        return scimba.xp.concatenate(parts)

    w, x_quad = mesh._local_weights_points(cell)
    geom_quad = stored_volume_geometry(mesh, cell)

    def at(x, x_hat, geom):
        out = []
        for var_t in variables:

            def test(c, _v=var_t):
                return jet(
                    lambda y: _v.local_test_expansion_pure(_v, c, cell, y, x_hat, geom),
                    x,
                )

            out.append(scimba.jacfwd(test)(scimba.xp.zeros(var_t.test_basis.nb_basis)))
        return tuple(out)

    if x_hat_quad is None:
        tables = scimba.vmap(lambda x: at(x, None, None))(x_quad)
    elif geom_quad is not None:
        tables = scimba.vmap(at)(x_quad, x_hat_quad, geom_quad)
    else:
        tables = scimba.vmap(lambda x, xh: at(x, xh, None))(x_quad, x_hat_quad)
    if reduce is not None:
        tables = tuple(
            _reduced_table(table, rows) for table, rows in zip(tables, reduce)
        )
    return w, x_quad, tables


def _space_tables(
    scheme: Any, s: int, order: int = 1, reduce: tuple | None = None
) -> tuple:
    """Weights and points of space ``s``'s mesh, and every space's jets there."""
    mesh = scheme._fast_spaces().variables[s].mesh

    def cell_tables(cell):
        return _cell_tables(scheme, s, order, reduce, cell)

    # In chunks of cells, not one vmap over all of them: on ROCm (MI210) the single
    # batched kernel aborts with HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION for some
    # mesh sizes (3D Q2: 6^3, 14^3, 18^3, 20^3, 28^3, ... cells; 8^3, 12^3, 16^3, 24^3
    # pass), and chunks of 64 cells do not. The cause is localised at that vmap, the
    # faulty XLA kernel was not identified. Run once at construction, then cached.
    return scimba.map(
        cell_tables, scimba.xp.arange(mesh.n_cells_total), batch_size=_TABLE_CELL_CHUNK
    )


# Module level, so that its identity is stable across constructions.
_jitted_space_tables = scimba.jit(_space_tables, static_argnums=(1, 2, 3))


def _blocks_from_tables(layout: Layout, table: Any, signs: Any, dim: int) -> Any:
    """One space's unsigned block table from its full jet table."""
    if layout.kind == "nodal":
        idx = _component_jet(0, layout.n_rep, dim, layout.order)
        return table[:, :, np.asarray(idx)]
    return table * signs[:, None, None, :]


#: Weights and points by (value of the spaces, test space), shared across
#: schemes; LRU order. The jet tables themselves are not kept (see NOTES).
_TABLES: collections.OrderedDict = collections.OrderedDict()
_TABLES_KEPT = 8


def _table_reduction(layouts: tuple, dim: int) -> tuple:
    """Per space, the jet rows of each component of a nodal table, or ``None``."""
    return tuple(
        tuple(
            tuple(_component_jet(o, lay.n_rep, dim, lay.order))
            for o in range(lay.n_rep)
        )
        if lay.kind == "nodal"
        else None
        for lay in layouts
    )


def _full_tables(concrete: Any, s: int, order: int, reduce: tuple) -> tuple:
    """``_space_tables`` as numpy: weights, points and every space's jet tables."""
    entry = _FAMILY_BATCHES.get(id(concrete))
    if entry is not None and s == 0 and order == 1:
        batch, index = entry
        if reduce not in batch.results:
            batch.results[reduce] = _batch_tables(batch, reduce)
        return batch.results[reduce][index]
    w, x, tables = _jitted_space_tables(concrete, s, order, reduce)
    as_numpy = scimba.tree_util.tree_map(np.asarray, tables)
    return np.asarray(w), np.asarray(x), tuple(as_numpy)


#: id of a concrete copy -> ``(batch, index)`` while :func:`prepare_stable_groups`
#: runs: the copies of one family of cells (meshes/cell_family.py), their
#: tables computed together.
_FAMILY_BATCHES: dict = {}


class _FamilyBatch:
    """The concrete copies of one family of cells and their tables by ``reduce``."""

    def __init__(self, copies: list, family: Any):
        self.copies, self.family, self.results = copies, family, {}


def _batch_tables(batch: _FamilyBatch, reduce: tuple) -> list:
    """Per copy, ``_full_tables`` at order 1, every cell by one program."""
    from scimba_jax.linear_approximation.meshes.cell_family import cell_points, piola

    spaces = [c._fast_spaces().variables[0] for c in batch.copies]
    quad = spaces[0].mesh.ref_quad
    y = scimba.to_numpy(quad.volumic_points)
    # a Piola family's gradients read the map's second derivatives
    hess = None
    if piola(batch.family.key) is None:
        x, jac = cell_points(spaces, y)
    else:
        x, jac, hess = cell_points(spaces, y, order=2)
        hess = scimba.xp.asarray(hess)
    w, tables = _family_tables(
        batch.family.key,
        reduce[0],
        scimba.xp.asarray(batch.family.params),
        scimba.xp.asarray(jac),
        quad.volumic_points,
        quad.volumic_weights,
        hess,
    )
    w = np.asarray(w)
    tables = scimba.tree_util.tree_map(np.asarray, tables)
    if batch.family.signs is not None:
        # the tables of _full_tables are signed (local_test_expansion_pure)
        tables = tables * batch.family.signs[:, None, None, :]
    counts = np.bincount(batch.family.patch, minlength=len(batch.copies))
    cut = np.concatenate([[0], np.cumsum(counts)])
    return [
        (
            w[a:b],
            x[a:b],
            (scimba.tree_util.tree_map(lambda t, _a=a, _b=b: t[_a:_b], tables),),
        )
        for a, b in zip(cut[:-1], cut[1:])
    ]


@functools.partial(scimba.jit, static_argnums=(0, 1))
def _family_tables(key, reduce, params, jac, y, w, hess=None):
    """The weights and order-1 jet tables of every cell of one family."""
    from scimba_jax.linear_approximation.meshes.cell_family import cell_basis

    xp = scimba.xp

    def at(bp, jq, yq):
        phi = cell_basis(key, bp, yq)  # (nb, out)
        grad = scimba.jacfwd(lambda z: cell_basis(key, bp, z))(yq) @ xp.linalg.inv(jq)
        nb, out, d = grad.shape
        rows = xp.reshape(xp.transpose(grad, (1, 2, 0)), (out * d, nb))
        return xp.concatenate([phi.T, rows])  # (jet, nb), the jet of each function

    def at_piola(bp, jq, hq, yq):
        def mapped(z):
            return cell_basis(key, bp, z, jq + xp.einsum("Dab,b->Da", hq, z - yq))

        phi = mapped(yq)  # (nb, out), the physical functions
        grad = scimba.jacfwd(mapped)(yq) @ xp.linalg.inv(jq)
        nb, out, d = grad.shape
        rows = xp.reshape(xp.transpose(grad, (1, 2, 0)), (out * d, nb))
        return xp.concatenate([phi.T, rows])

    def per_cell(cell):
        if hess is None:
            table = scimba.vmap(lambda jq, yq: at(params[cell], jq, yq))(jac[cell], y)
        else:
            table = scimba.vmap(lambda jq, hq, yq: at_piola(params[cell], jq, hq, yq))(
                jac[cell], hess[cell], y
            )
        return _reduced_table(table, reduce)

    tables = scimba.map(
        per_cell, xp.arange(params.shape[0]), batch_size=_TABLE_CELL_CHUNK
    )
    return xp.abs(xp.linalg.det(jac)) * w, tables


def _register_family(concretes: list) -> list:
    """Register one-space copies forming one family of cells; their ids."""
    from scimba_jax.linear_approximation.meshes.cell_family import cell_family

    if any(len(c._fast_spaces().variables) != 1 for c in concretes):
        return []
    family = cell_family([c._fast_spaces().variables[0] for c in concretes])
    if family is None:
        return []
    batch = _FamilyBatch(concretes, family)
    for index, c in enumerate(concretes):
        _FAMILY_BATCHES[id(c)] = (batch, index)
    return [id(c) for c in concretes]


def _table_space(spaces: Spaces, s: int) -> int:
    """The first space on the mesh of space ``s``: they give the same tables."""
    mesh = spaces.variables[s].mesh
    key = None
    for t, variables in enumerate(spaces.variables[:s]):
        if variables.mesh is mesh:
            return t
        key = pytree_value_key(mesh) if key is None else key
        if pytree_value_key(variables.mesh) == key:
            return t
    return s


def _cached_tables(concrete: Any, s: int, order: int, layouts: tuple) -> tuple:
    """Weights and points of ``_space_tables``, computed once per set of spaces."""
    spaces = concrete._fast_spaces()
    s = _table_space(spaces, s)
    reduce = _table_reduction(layouts, _x_dim(spaces.variables[0].mesh))
    key = (
        pytree_value_key(tuple((v.trial_basis, v.mesh) for v in spaces.variables)),
        s,
        tuple(int(v.dofsl.shape[-1]) for v in spaces.variables),
        order,
        reduce,
    )
    cached = _TABLES.get(key)
    if cached is None:
        w, x, tables = _full_tables(concrete, s, order, reduce)
        _TABLES[key] = (w, x)
        while len(_TABLES) > _TABLES_KEPT:
            _TABLES.popitem(last=False)
        return w, x, tables, key
    _TABLES.move_to_end(key)
    return (*cached, None, key)


#: Blocks and reference maps by (tables, trial space, layout, signs): derived
#: from the cached tables alone, so shared across schemes as they are; LRU.
_MAPS: collections.OrderedDict = collections.OrderedDict()
_MAPS_KEPT = 16


def _cached_blocks_and_maps(
    tables_key: tuple,
    t: int,
    lay: Layout,
    table_of: Callable[[int], Any],
    signs: np.ndarray | None,
    dim: int,
    order: int,
) -> tuple | None:
    """``(blocks, maps)`` of trial space ``t``, once per tables."""
    key = (tables_key, t, lay, None if signs is None else signs.tobytes())
    if key in _MAPS:
        _MAPS.move_to_end(key)
        return _MAPS[key]
    table = table_of(t)
    if lay.kind == "nodal":
        # The first component, and per cell how far the others are from it.
        first, diffs, mags = table
        equal = all(
            float(np.max(diffs[:, o - 1]))
            <= 1e-11 * max(float(np.max(mags[:, o])), float(np.max(mags[:, 0])), 1e-300)
            for o in range(1, lay.n_rep)
        )
        result = (first, _reference_maps(first)) if equal else None
    else:
        blocks = table * signs[:, None, None, :]
        result = (blocks, _reference_maps(blocks))
    if result is not None and result[1] is not None:
        # A "ref" plan reads cell 0 and the maps: the per-cell table is not kept.
        result = (result[0][:1].copy(), result[1])
    _MAPS[key] = result
    while len(_MAPS) > _MAPS_KEPT:
        _MAPS.popitem(last=False)
    return result


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b))) <= 1e-11 * scale


#: Cells per numpy chunk in the checks of :func:`_reference_maps`.
_CHECK_CHUNK = 256


def _cell_chunks(n_cells: int) -> list[slice]:
    starts = range(0, n_cells, _CHECK_CHUNK)
    return [slice(i, min(i + _CHECK_CHUNK, n_cells)) for i in starts]


def _rebuilds(maps: np.ndarray, ref: np.ndarray, blocks: np.ndarray) -> bool:
    """``_same(maps @ ref, blocks)``, without a temporary the size of ``blocks``."""
    err, scale = 0.0, 1e-300
    for cells in _cell_chunks(blocks.shape[0]):
        rebuilt = maps[cells] @ ref
        err = max(err, float(np.max(np.abs(rebuilt - blocks[cells]))))
        scale = max(
            scale,
            float(np.max(np.abs(rebuilt))),
            float(np.max(np.abs(blocks[cells]))),
        )
    return err <= 1e-11 * scale


def _reference_maps(blocks: np.ndarray) -> np.ndarray | None:
    """``M_c`` with ``blocks[c] = M_c @ blocks[0]`` at every point, or ``None``."""
    maps = blocks @ np.linalg.pinv(blocks[0])
    if not _rebuilds(maps, blocks[0], blocks):
        return None
    # Snap least-squares round-off to zero, relative to each row (rows differ
    # by 1/h): the maps' support decides which entries of D are kept.
    row = np.max(
        [
            np.max(np.abs(blocks[cells]), axis=(0, 1, 3))
            for cells in _cell_chunks(len(blocks))
        ],
        axis=0,
    )
    col = np.max(np.abs(blocks[0]), axis=-1)
    snapped = np.where(
        np.abs(maps) * col[None, :, None, :] <= 1e-9 * row[:, None], 0.0, maps
    )
    return snapped if _rebuilds(snapped, blocks[0], blocks) else maps


# ----------------------------------------------------------------------------
# The plan
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class PairPlan:
    """How the blocks of the pair ``(s, t)`` are contracted.

    Args:
        t: The trial space.
        strategy: ``"gemm"`` (against reference products) or ``"point"``.
        kept: For ``"gemm"``, per ``(e, o)`` the kept flat ``(beta, alpha)``
            entries of ``D``; ``()`` otherwise.
    """

    t: int
    strategy: str
    kept: tuple


@dataclass(frozen=True)
class TestPlan:
    """The static plan of one test space.

    Args:
        s: The test space.
        modes: Per space: ``"ref"`` (one table and a map per cell), ``"cell"``
            (one table per cell, stored) or ``"live"`` (recomputed at every
            evaluation: a learned basis, or a traced space).
        layouts: Per space, its :class:`Layout`.
        pairs: One :class:`PairPlan` per non-zero trial space.
    """

    s: int
    modes: tuple
    layouts: tuple
    pairs: tuple


#: Largest map always applied by a fused product and sum (see _apply_maps).
FUSED_MAPS = 4

#: Draws of the zero-pattern probe of D.
PROBE_DRAWS = 3

#: Flops of the full block contraction above which a form is probed for zeros of D.
PROBE_FLOPS = 2e8

#: Probe every scalar form, whatever its cost (tests of the probe itself).
PROBE_SCALAR = False

#: The GEMM is kept while its flops are at most this many times the point ones.
GEMM_EFFICIENCY = 3.0

#: Fewer cells per patch than this: point-by-point, no reference products.
GEMM_MIN_CELLS = 4

#: Unfolded zero patterns of D, by form structure or by the program computing
#: D (see :func:`_program_key`).
_ZERO_PATTERNS: dict = {}

#: Non-zero trial spaces per test space, by form structure and layouts.
_NONZERO_PAIRS: dict = {}

#: Space structures a concrete preparation verified (plans rebuildable in a trace).
_VERIFIED: set = set()

#: Ids of schemes being prepared (their flattening must not prepare again).
_PREPARING: set = set()


def _structure_key(spaces: Spaces, s: int) -> tuple:
    return (
        scimba.tree_util.tree_structure(
            tuple((v.trial_basis, v.mesh) for v in spaces.variables)
        ),
        s,
        tuple(int(v.dofsl.shape[-1]) for v in spaces.variables),
    )


def _nonzero_pairs(concrete: Any, s: int, x: Any, dim: int, order: int = 1) -> list:
    """The trial spaces ``N_s`` reads, from its jaxpr (exact, no probe)."""
    from jax._src.interpreters import partial_eval as pe

    spaces = concrete._fast_spaces()
    if len(spaces.variables) == 1:
        return [0]
    if not scimba.has("jaxpr"):
        # BACKEND DIFFERENCE (torch): no program to read; every pair is kept
        # (a structurally zero block is assembled as zeros: correct, dearer)
        return list(range(len(spaces.variables)))
    layouts = tuple(layout_of(v, dim, order) for v in spaces.variables)
    key = (scimba.tree_util.tree_structure(concrete.pde), s, layouts)
    if key in _NONZERO_PAIRS:
        return list(_NONZERO_PAIRS[key])
    x_hat_quad = unit_cell_quad_points(spaces.variables[s].mesh)
    xh = None if x_hat_quad is None else scimba.xp.asarray(x_hat_quad)[0]
    jets = tuple(scimba.xp.zeros(lay.size * jet_length(dim, order)) for lay in layouts)

    def flux(*js):
        return _point_flux(concrete, s, 0, scimba.xp.asarray(x[0, 0]), xh, js, None)

    # Which trial spaces the flux reads does not depend on the known fields (a time
    # stage's previous state): zeros, as for the order probe. Read for real here, on the
    # stand-in's numpy leaves, they would be indexed by a traced connectivity.
    with known_fields_as_zeros():
        closed = scimba.make_jaxpr(flux)(*jets)
    jaxpr = pe.convert_constvars_jaxpr(closed.jaxpr)
    _, used = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
    used = used[len(closed.consts) :]
    nonzero = tuple(t for t, is_used in enumerate(used) if is_used)
    _NONZERO_PAIRS[key] = nonzero
    return list(nonzero)


def _program_key(concrete: Any, s: int, x: Any, dim: int, order: int = 1) -> tuple:
    """The traced program computing ``D_s`` at one point, as a cache key."""
    from jax._src.interpreters import partial_eval as pe

    spaces = concrete._fast_spaces()
    layouts = [layout_of(v, dim, order) for v in spaces.variables]
    x_hat_quad = unit_cell_quad_points(spaces.variables[s].mesh)

    def d_at(sp, xq, xh, *jets):
        return _point_tangents(
            sp,
            s,
            0,
            xq,
            None if x_hat_quad is None else xh,
            jets,
            None,
            tuple(range(len(jets))),
        )[1]

    # host arrays: an eager zeros or slice is a program each
    xh = scimba.xp.asarray(
        np.zeros(dim) if x_hat_quad is None else np.asarray(x_hat_quad)[0]
    )
    from scimba_jax.utils.padded_batch import is_concrete

    sizes = [lay.size * jet_length(dim, order) for lay in layouts]
    jets = tuple(scimba.xp.asarray(np.zeros(n)) for n in sizes)
    x0 = scimba.xp.asarray(scimba.to_numpy(x)[0, 0]) if is_concrete(x) else x[0, 0]
    closed = scimba.make_jaxpr(d_at)(concrete, x0, xh, *jets)
    jaxpr = pe.convert_constvars_jaxpr(closed.jaxpr)
    jaxpr, used = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
    text = re.sub(r" at 0x[0-9a-f]+", "", str(jaxpr))
    digest = hashlib.sha1(text.encode())
    for const, is_used in zip(closed.consts, used[: len(closed.consts)]):
        if is_used:
            array = np.asarray(const)
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    return ("program", digest.hexdigest(), s, order)


def _perturbed(pde: Any, key: Any) -> Any:
    """``pde`` with every floating leaf randomly perturbed (probe only)."""
    leaves, treedef = scimba.tree_util.tree_flatten(pde)
    keys = scimba.random.split(key, max(len(leaves), 1))
    out = []
    for leaf, k in zip(leaves, keys):
        if hasattr(leaf, "dtype") and scimba.xp.issubdtype(
            leaf.dtype, scimba.xp.floating
        ):
            k1, k2 = scimba.random.split(k)
            leaf = leaf * (1.0 + 0.3 * scimba.random.normal(k1, scimba.xp.shape(leaf)))
            leaf = leaf + 0.1 * scimba.random.normal(k2, scimba.xp.shape(leaf))
        out.append(leaf)
    return scimba.tree_util.tree_unflatten(treedef, out)


def _probe_draw(
    scheme: Any, s: int, x: Any, key: Any, sizes: tuple, nonzero: tuple
) -> tuple:
    """One draw of the zero-pattern probe, entirely inside one jit."""
    keys = scimba.random.split(key, len(sizes) + 1)
    jets = tuple(
        scimba.random.normal(k, x.shape[:2] + (n,), x.dtype)
        for k, n in zip(keys, sizes)
    )
    probe = copy.copy(scheme)
    probe.pde = _perturbed(scheme.pde, keys[-1])
    _, ds = _over_points(probe, s, x, jets, None, nonzero, tangents=True)
    return tuple(scimba.xp.any(d != 0, axis=(0, 1)) for d in ds)


_jitted_probe_draw = scimba.jit(_probe_draw, static_argnums=(1, 4, 5))


def _unfolded_patterns(
    concrete: Any, s: int, x: Any, dim: int, layouts: tuple, nonzero: tuple
) -> tuple:
    """Per non-zero trial space, the entries of ``D_{s,t}`` ever non-zero."""
    # the probe points enter the keys: a coefficient of x may vanish on one
    # mesh only (fem NOTES, "Zero pattern of D keyed by the points")
    points = hashlib.sha1(np.ascontiguousarray(scimba.to_numpy(x)).tobytes())
    traced = (scimba.tree_util.tree_structure(concrete.pde), s, layouts, nonzero)
    key = traced + (points.hexdigest(),)
    patterns = _ZERO_PATTERNS.get(key)
    if patterns is None:
        order = layouts[s].order
        # BACKEND DIFFERENCE (torch): no program to key on; patterns are then
        # shared by form structure only
        program = (
            _program_key(concrete, s, x, dim, order) + key[1:]
            if scimba.has("jaxpr")
            else None
        )
        patterns = None if program is None else _ZERO_PATTERNS.get(program)
        if patterns is None:
            sizes = tuple(lay.size * jet_length(dim, order) for lay in layouts)
            draw = scimba.random.key(0)

            hits = None
            for _ in range(PROBE_DRAWS):
                draw, sub = scimba.random.split(draw)
                hit = tuple(
                    np.asarray(h)
                    for h in _jitted_probe_draw(concrete, s, x, sub, sizes, nonzero)
                )
                hits = hit if hits is None else tuple(a | b for a, b in zip(hits, hit))
            patterns = tuple(
                np.asarray(_split_trial(layouts[t], np.asarray(h), dim))
                for t, h in zip(nonzero, hits)
            )
            if program is not None:
                _ZERO_PATTERNS[program] = patterns
        _ZERO_PATTERNS[key] = patterns
        # a plan built in a trace (traced points) reads the union over meshes
        seen = _ZERO_PATTERNS.get(traced)
        _ZERO_PATTERNS[traced] = (
            patterns if seen is None else tuple(a | b for a, b in zip(seen, patterns))
        )
    return patterns


def _strategy(
    layout_s: Layout,
    layout_t: Layout,
    n_eq: int,
    n_q: int,
    nnz: int,
    folded: bool,
    n_cells: int = GEMM_MIN_CELLS,
) -> str:
    """GEMM against reference products, or a point-by-point contraction."""
    if n_cells < GEMM_MIN_CELLS:
        return "point"
    if not folded:
        return "gemm"
    if "field" in (layout_s.kind, layout_t.kind):
        return "point"
    k_s, k_t = layout_s.k, layout_t.k
    gemm = n_q * nnz * k_s * k_t
    point = (
        n_q
        * n_eq
        * layout_t.n_rep
        * (layout_s.n_b * layout_t.n_b * k_t + layout_s.n_b * k_s * k_t)
    )
    return "gemm" if gemm <= GEMM_EFFICIENCY * point else "point"


def _support(maps: Any, n: int) -> np.ndarray:
    """Boolean ``(n, n)`` support of a field of maps, identity when ``None``."""
    if maps is None:
        return np.eye(n, dtype=bool)
    return np.any(np.asarray(maps) != 0, axis=(0, 1))


def _support_if_any(maps: Any, n: int) -> np.ndarray:
    """Full support with maps, identity without: blind to the geometry."""
    return np.eye(n, dtype=bool) if maps is None else np.ones((n, n), dtype=bool)


def _fold_pattern(
    pattern: np.ndarray, support_s: np.ndarray, support_t: np.ndarray
) -> np.ndarray:
    """The pattern of ``M_s^T D M_t``: a superset of the true one."""
    return (
        np.einsum(
            "bB,ebra,aA->eBrA",
            support_s.astype(int),
            pattern.astype(int),
            support_t.astype(int),
        )
        > 0
    )


# ----------------------------------------------------------------------------
# The weak form, read once per quadrature point
# ----------------------------------------------------------------------------


def _pde_from_scheme(sp: Any) -> Any:
    return sp.pde.weak_form


def _space_op(sp: Any, t: int) -> Any:
    """Space ``t``'s post-processing operator, reached through the live pytree."""
    return sp._fast_spaces().variables[t].post_processing


def _point_flux(
    sp: Any,
    s: int,
    cell: Any,
    x: scimba.xp.ndarray,
    x_hat: Any,
    jets: tuple,
    points: Any,
) -> scimba.xp.ndarray:
    """``N_s[e, b]``: coefficient of test-jet entry ``b`` in equation ``e``."""
    # each static coefficient once per point (eager torch paid every read)
    with static_field_memo():
        return _point_flux_body(sp, s, cell, x, x_hat, jets, points)


def _point_flux_body(
    sp: Any,
    s: int,
    cell: Any,
    x: scimba.xp.ndarray,
    x_hat: Any,
    jets: tuple,
    points: Any,
) -> scimba.xp.ndarray:
    """The body of :func:`_point_flux`."""
    if not scimba.is_torch_compiling():
        # BACKEND DIFFERENCE (torch): dynamo guards on a module list mutated
        # in traced code, a recompilation at every call (measured on the FEM
        # cell assembly); a compiled preparation reads the form again instead
        _FLUX_TRACES[0] += 1
    spaces = sp._fast_spaces()
    variables = spaces.variables
    mesh = variables[s].mesh
    dim = _x_dim(mesh)
    form = sp.pde.weak_form
    context = CellContext(cell, x_hat, mesh)
    layouts = [layout_of(v, dim) for v in variables]
    # read by an operator declaring pde_fields (the PDE's parameters)
    weak_form = (form, _pde_from_scheme)
    # The jets' length gives their order (one order for the scheme).
    order = 1 if jets[0].shape[0] == layouts[0].size * (1 + dim) else 2
    # the plain probes are the reference ones taken at this very point
    x_q = x if probes_relaxed() else None
    trials = []
    for t, (var_t, lay, jet) in enumerate(zip(variables, layouts, jets)):
        value, slope, hess = _unpack(jet, lay.size, dim)
        op = getattr(var_t, "post_processing", None)
        trials.append(
            probe_param_function(
                var_t.trial_basis,
                dim,
                value,
                slope,
                x_q=x_q,
                hess=hess,
                post_processing=None
                if op is None
                else (op, lambda pytree, _t=t: _space_op(pytree, _t), weak_form),
            )
        )
    layout_s = layout_of(variables[s], dim, order)
    offset, n_eq = spaces.offsets[s], spaces.n_eqs[s]

    def integrand(v_jet):
        tests = []
        for t, (var_t, lay) in enumerate(zip(variables, layouts)):
            size = lay.size
            if t != s:
                jet = scimba.xp.zeros(size * jet_length(dim, order), v_jet.dtype)
            elif layout_s.kind == "nodal":
                # The test field is the same scalar on every component.
                jet = scimba.xp.repeat(v_jet[None, :], size, axis=0)
                jet = scimba.xp.concatenate(
                    [jet[:, 0], jet[:, 1 : 1 + dim].reshape(-1)]
                    + ([jet[:, 1 + dim :].reshape(-1)] if order == 2 else [])
                )
            else:
                jet = v_jet
            value, slope, hess = _unpack(jet, size, dim)
            tests.append(
                probe_param_function(
                    var_t.test_basis, dim, value, slope, x_q=x_q, hess=hess
                )
            )
        u = trials[0] if spaces.single else trials
        v = tests[0] if spaces.single else tests
        b = form._eval_bilinear_form(
            u, v, pde_accessor=_pde_from_scheme, cell_context=context
        )
        lin = form._eval_linear_form(
            v, pde_accessor=_pde_from_scheme, cell_context=context
        )
        full = scimba.xp.atleast_1d(
            evaluate_in_cell(context, lambda: b(sp, x) - lin(sp, x))
        )
        if spaces.single and layout_s.kind == "field" and full.shape[0] > n_eq:
            # A vector element has one equation per test function: a form
            # written componentwise (``u * v``, MassWeakForm) is contracted
            # over its components, as ``u . v``. Slicing kept component 0
            # alone (NOTES "Componentwise forms on a vector element").
            if full.shape[0] != layout_s.size or n_eq != 1:
                raise ValueError(
                    f"The weak form returns {full.shape[0]} values on a vector "
                    f"element of {layout_s.size} components and {n_eq} "
                    "equation(s): write it as a scalar (u.dot(v))."
                )
            return scimba.xp.sum(full, keepdims=True)
        return full[offset : offset + n_eq]

    # N is (n_eq, n_b): forward mode when the test jet is not longer than the
    # output (a DG system: 1 + dim entries, one equation per component), one
    # tangent per entry and no transposed program; reverse mode otherwise
    # (a scalar equation). On torch, jvp is two vjps: reverse mode always.
    n_out = 1 if spaces.single and layout_s.kind == "field" else n_eq
    jacobian = (
        scimba.jacfwd
        if layout_s.n_b <= n_out and scimba.has("jaxpr")
        else scimba.jacrev
    )
    with table_point(points, x_q):
        return jacobian(integrand)(scimba.xp.zeros(layout_s.n_b, jets[0].dtype))


def _point_tangents(
    sp: Any,
    s: int,
    cell: Any,
    x: scimba.xp.ndarray,
    x_hat: Any,
    jets: tuple,
    points: Any,
    nonzero: tuple,
) -> tuple:
    """``N_s`` and one tangent ``D_{s,t}`` per non-zero trial space, at a point."""

    def flux(*js):
        return _point_flux(sp, s, cell, x, x_hat, js, points)

    if not nonzero:
        return flux(*jets), ()
    # N is the primal output of the first jvp (one trace of the weak form less).
    n, tangents = None, []
    for t in nonzero:
        if not scimba.has("jaxpr"):
            # BACKEND DIFFERENCE (torch): the same columns as the vmapped jvp
            # below, by `jacfwd` (N as its aux): torch takes each jvp as two
            # vjps, a double backward per direction, where its jacfwd takes
            # one backward per entry of N when N is not longer than the jet
            # (see `scimba._backends._torch._jacfwd_by_vjps`). Measured in NOTES.

            def with_primal(jet, _t=t):
                js = tuple(jet if k == _t else j for k, j in enumerate(jets))
                out = flux(*js)
                return out, out

            tangent, primal = scimba.jacfwd(with_primal, has_aux=True)(jets[t])
            n = primal if n is None else n
            tangents.append(tangent)
            continue

        def directional(e, _t=t):
            tang = tuple(
                e if k == _t else scimba.xp.zeros_like(j) for k, j in enumerate(jets)
            )
            return scimba.jvp(flux, tuple(jets), tang)

        primal, tangent = scimba.vmap(directional, out_axes=(None, -1))(
            scimba.xp.eye(jets[t].shape[0], dtype=jets[t].dtype)
        )
        n = primal if n is None else n
        tangents.append(tangent)
    return n, tuple(tangents)


def _over_points(
    sp: Any,
    s: int,
    x: scimba.xp.ndarray,
    jets: tuple,
    points: Any,
    nonzero: tuple,
    tangents: bool,
) -> Any:
    """The point program at every quadrature point of ``s``'s mesh."""
    mesh = sp._fast_spaces().variables[s].mesh
    x_hat_quad = unit_cell_quad_points(mesh)
    n_q = x.shape[1]
    x_hats = scimba.xp.zeros((n_q, 0), x.dtype) if x_hat_quad is None else x_hat_quad
    cells = scimba.xp.arange(mesh.n_cells_total)

    def at(cell, xq, xh, jq, pt):
        xh = None if x_hat_quad is None else xh
        if tangents:
            return _point_tangents(sp, s, cell, xq, xh, jq, pt, nonzero)
        return _point_flux(sp, s, cell, xq, xh, jq, pt)

    if points is None:

        def per_cell(cell, xc, jc):
            return scimba.vmap(lambda xq, xh, jq: at(cell, xq, xh, jq, None))(
                xc, x_hats, jc
            )

        return scimba.vmap(per_cell)(cells, x, jets)

    structures, rows, maps = points

    def per_cell_tables(cell, xc, jc, mc):
        def at_point(xq, xh, jq, rq, mq):
            pt = tuple(TablePoint(st, r, m) for st, r, m in zip(structures, rq, mq))
            return at(cell, xq, xh, jq, pt)

        return scimba.vmap(at_point)(xc, x_hats, jc, rows, mc)

    return scimba.vmap(per_cell_tables, in_axes=(0, 0, 0, 0))(cells, x, jets, maps)


# ----------------------------------------------------------------------------
# Rows and blocks
# ----------------------------------------------------------------------------


def _jets(
    layout: Layout, mode: str, table: Any, maps: Any, signs: Any, theta: Any
) -> Any:
    """A space's block jets at the points, from its coefficients."""
    if layout.kind == "field":
        theta = theta * signs[:, :, None]
    if mode == "ref":
        blocks = scimba.xp.einsum("qbk,ckr->cqrb", table, theta)
    else:
        blocks = scimba.xp.einsum("cqbk,ckr->cqrb", table, theta)
    if maps is not None:
        blocks = _apply_maps(maps, blocks)
    return blocks


def _apply_maps(maps: Any, blocks: Any) -> Any:
    """``M_c(q) @ block`` for every block, as a fused product and sum."""
    extra = blocks.ndim - 3
    n_b = maps.shape[-1]
    # math.prod, not np.prod: under torch.compile a numpy reduction of a
    # one-element shape is traced as a tensor and int() of it breaks the graph
    vectors = math.prod(blocks.shape[2:-1])
    if n_b > FUSED_MAPS and vectors < n_b:
        flat = blocks.reshape(blocks.shape[:2] + (vectors, n_b))
        out = scimba.xp.einsum("cqab,cqvb->cqva", maps, flat)
        return out.reshape(out.shape[:2] + blocks.shape[2:])
    m = maps.reshape(maps.shape[:2] + (1,) * extra + maps.shape[2:])
    return scimba.xp.sum(m * blocks[..., None, :], axis=-1)


def _physical(mode: str, table: Any, maps: Any) -> scimba.xp.ndarray:
    """The physical table ``M_c T`` at every point, ``(n_cells, n_q, n_b, k)``."""
    if mode != "ref":
        return table
    if maps is None:
        return table[None]
    return scimba.xp.swapaxes(
        _apply_maps(maps, scimba.xp.swapaxes(table, -1, -2)[None]), -1, -2
    )


def _rows(mode: str, table: Any, maps: Any, signs: Any, w: Any, n: Any) -> Any:
    """Rows ``(n_cells, k_s, n_eq)`` of the test space from its flux."""
    if mode == "ref":
        if maps is not None:
            n = _apply_maps(scimba.xp.swapaxes(maps, -1, -2), n)
        rows = scimba.xp.einsum("cq,cqeb,qbj->cje", w, n, table)
    else:
        rows = scimba.xp.einsum("cq,cqeb,cqbj->cje", w, n, table)
    if signs is not None:
        rows = rows * signs[:, :, None]
    return rows


def _pair_blocks(
    pair: PairPlan,
    layout_s: Layout,
    layout_t: Layout,
    s_side: tuple,
    t_side: tuple,
    w: Any,
    d: Any,
    products: Any,
    dim: int,
) -> scimba.xp.ndarray:
    """Blocks ``(n_cells, k_s, n_eq, k_t, n_dof_comp_t)`` of the pair ``(s, t)``."""
    mode_s, table_s, maps_s, signs_s = s_side
    mode_t, table_t, maps_t, signs_t = t_side
    d = _split_trial(layout_t, d, dim)  # (c, q, e, b, r, a)
    n_cells, n_q, n_eq = d.shape[:3]
    k_s, k_t, n_rep = layout_s.k, layout_t.k, layout_t.n_rep
    if pair.strategy == "gemm":
        # (c, q, e, r, b, a): the fold reads it as is, then the GEMM rows.
        n_eo, n_bb = n_eq * n_rep, d.shape[3] * d.shape[5]
        d = scimba.xp.transpose(d, (0, 1, 2, 4, 3, 5))
        # M_s^T D M_t for every (e, r), fused (see _apply_maps).
        if maps_t is not None:
            d = _apply_maps(scimba.xp.swapaxes(maps_t, -1, -2), d)
        if maps_s is not None:
            d = scimba.xp.swapaxes(
                _apply_maps(
                    scimba.xp.swapaxes(maps_s, -1, -2), scimba.xp.swapaxes(d, -1, -2)
                ),
                -1,
                -2,
            )
        d = d * (w / w[:1])[:, :, None, None, None, None]
        d = scimba.xp.transpose(d, (0, 2, 3, 1, 4, 5)).reshape(n_cells, n_eo, n_q, n_bb)
        if len(set(pair.kept)) == 1 and pair.kept[0]:
            # Every (e, o) keeps the same entries: one GEMM for all; a mixed
            # pattern keeps one GEMM per (e, o).
            kept = pair.kept[0]
            m = d if len(kept) == n_bb else d[..., np.asarray(kept)]
            out = (m.reshape(n_cells * n_eo, -1) @ products[0]).reshape(
                n_cells, n_eo, k_s * k_t
            )
        else:
            out = scimba.xp.zeros((n_cells, n_eo, k_s * k_t), d.dtype)
            for eo, kept in enumerate(pair.kept):
                if not kept:
                    continue
                m = d[:, eo][..., np.asarray(kept)].reshape(n_cells, -1)
                out = scimba.at(out)[:, eo].set(m @ products[eo])
        blocks = scimba.xp.transpose(
            out.reshape(n_cells, n_eq, n_rep, k_s, k_t), (0, 3, 1, 4, 2)
        )
    else:
        x_s = _physical(mode_s, table_s, maps_s)
        x_t = _physical(mode_t, table_t, maps_t)
        x_s = scimba.xp.broadcast_to(x_s, (n_cells,) + x_s.shape[1:])
        x_t = scimba.xp.broadcast_to(x_t, (n_cells,) + x_t.shape[1:])
        # Order fixed by hand: D X point by point, then one contraction over
        # (points x jet) per cell (faster than einsum(optimize=True)).
        dw = d * w[:, :, None, None, None, None]
        n_b_s, n_b_t = layout_s.n_b, layout_t.n_b
        dx = scimba.xp.matmul(
            dw.reshape(n_cells, n_q, n_eq * n_b_s * n_rep, n_b_t), x_t
        )  # (c, q, e b r, i)
        dx = dx.reshape(n_cells, n_q, n_eq, n_b_s, n_rep, k_t)
        dx = scimba.xp.transpose(dx, (0, 1, 3, 2, 4, 5)).reshape(
            n_cells, n_q * n_b_s, -1
        )
        blocks = scimba.xp.matmul(
            scimba.xp.swapaxes(x_s.reshape(n_cells, n_q * n_b_s, k_s), 1, 2), dx
        ).reshape(n_cells, k_s, n_eq, n_rep, k_t)
        blocks = scimba.xp.transpose(blocks, (0, 1, 2, 4, 3))
    if signs_s is not None:
        blocks = blocks * signs_s[:, :, None, None, None]
    if signs_t is not None:
        blocks = blocks * signs_t[:, None, None, :, None]
    return blocks


# ----------------------------------------------------------------------------
# The scheme side: preparation, and the two volume computations
# ----------------------------------------------------------------------------


def _outside_any_trace() -> bool:
    """Whether no ``jit``, ``vmap`` or ``grad`` is being traced right now."""
    return scimba.outside_traces()


def _has_placeholders(obj: Any) -> bool:
    """Whether ``obj`` holds JAX's ``object()`` placeholders (backward pass)."""
    return any(type(leaf) is object for leaf in scimba.tree_util.tree_leaves(obj))


def _is_traced(obj: Any) -> bool:
    return any(scimba.is_tracing(leaf) for leaf in scimba.tree_util.tree_leaves(obj))


#: Values the walk of :func:`_captures_traced` never enters.
_OPAQUE = (str, bytes, bool, int, float, complex, type, types.ModuleType, np.generic)


def _captures_traced(obj: Any) -> bool:
    """Whether a traced value hides in ``obj`` where its leaves do not show it."""
    seen: set = set()
    stack = [obj]
    while stack:
        item = stack.pop()
        if item is None or isinstance(item, _OPAQUE) or id(item) in seen:
            continue
        seen.add(id(item))
        if scimba.is_tracing(item):
            return True
        if isinstance(item, np.ndarray) or (
            hasattr(item, "shape") and hasattr(item, "dtype")
        ):
            continue  # a concrete array
        if isinstance(item, types.FunctionType):
            for cell in item.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:  # an empty cell
                    pass
            stack.extend(item.__defaults__ or ())
            stack.extend((item.__kwdefaults__ or {}).values())
        elif isinstance(item, types.MethodType):
            stack.extend((item.__func__, item.__self__))
        elif isinstance(item, functools.partial):
            stack.extend((item.func, *item.args, *item.keywords.values()))
        elif isinstance(item, (list, tuple, set, frozenset)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        else:
            attributes = getattr(item, "__dict__", None)
            if isinstance(attributes, dict):
                stack.extend(attributes.values())
    return False


def _has_trainable_leaf(obj: Any) -> bool:
    """Whether ``obj`` declares a leaf an optimiser may move."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        has_trainable_leaf,
    )

    return has_trainable_leaf(obj)


def _points_differentiated(sp: Any) -> bool:
    """Whether the quadrature points depend on an input differentiated in reverse."""
    if scimba.has("jaxpr"):
        return False  # JAX: met in the linearization, never here (no cost)
    trees = [var.mesh for var in sp._fast_spaces().variables]
    trees.append(sp._fast_refs)
    return any(
        getattr(leaf, "requires_grad", False)
        for leaf in scimba.tree_util.tree_leaves(trees)
    )


def _probes_for(sp: Any) -> Any:
    """The jet probes of a prepared scheme's assembly."""
    if scimba.has("jaxpr"):
        return contextlib.nullcontext()
    trees = [var.mesh for var in sp._fast_spaces().variables]
    trees.append(sp._fast_refs)
    if scimba.is_torch_compiling():
        traced = any(
            getattr(leaf, "requires_grad", False)
            for leaf in scimba.tree_util.tree_leaves(trees)
        )
    else:
        traced = _is_traced(trees)
    return contextlib.nullcontext() if traced else relaxed_probes()


def _concrete_copy(scheme: Any) -> Any:
    """A never-prepared copy of ``scheme`` whose traced leaves are ones."""

    def concrete(leaf: Any) -> Any:
        if scimba.is_tracing(leaf):
            # numpy: under an outer trace, scimba.xp.ones would be a tracer itself
            # (the dtype by its name: a torch dtype is not a numpy one)
            return np.ones(leaf.shape, str(leaf.dtype).removeprefix("torch."))
        # a constant made under torch.func.grad carries the grad's wrapper
        return scimba.concrete_value(leaf)

    leaves, treedef = scimba.tree_util.tree_flatten(scheme)
    copied = scimba.tree_util.tree_unflatten(
        treedef, [concrete(leaf) for leaf in leaves]
    )
    copied._skip_preparation = True
    return copied


@functools.cache
def _warn_unprepared() -> None:
    warnings.warn(
        "a CG-FEM scheme reached its assembly unprepared and with a traced "
        "space never verified concretely: the general volume assembly is used. "
        "Correct, but slower; prepare a scheme on the same spaces before "
        "tracing, or pass assembly='general' to silence this.",
        stacklevel=3,
    )


def _preparing(fn: Any) -> Any:
    """``fn(scheme, ...)``, the scheme prepared first when it is concrete."""

    def wrapped(scheme: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(scheme, FastAssembly):
            scheme.prepare()
        return fn(scheme, *args, **kwargs)

    return wrapped


#: The assembly choices a scheme accepts.
ASSEMBLIES = ("auto", "general")

#: Jet order per form and layouts structure: 1, 2, or ``None`` (general path).
_FORM_ORDER: dict = {}


def _order_key(scheme: Any) -> tuple:
    spaces = scheme._fast_spaces()
    dim = _x_dim(spaces.variables[0].mesh)
    return (
        scimba.tree_util.tree_structure(scheme.pde),
        tuple(layout_of(v, dim) for v in spaces.variables),
        tuple(sorted(set(scheme._fast_test_spaces()))),
    )


#: Traces of the point program: a preparation that read the form skips a re-read.
_FLUX_TRACES = [0]


def _readable_at(concrete: Any, order: int) -> bool:
    """Whether the form can be read with jets of ``order``: an abstract trace."""
    spaces = concrete._fast_spaces()
    dim = _x_dim(spaces.variables[0].mesh)
    try:
        with known_fields_as_zeros():
            _trace_every_test_space(concrete, spaces, dim, order)
    except JetOrderError:
        return False
    return True


def _trace_every_test_space(concrete: Any, spaces: Spaces, dim: int, order: int):
    """Trace the point program of every test space, abstractly."""
    for s in sorted(set(concrete._fast_test_spaces())):
        mesh = spaces.variables[s].mesh
        xh = None if unit_cell_quad_points(mesh) is None else scimba.xp.zeros(dim)
        jets = tuple(
            scimba.xp.zeros(layout_of(v, dim).size * jet_length(dim, order))
            for v in spaces.variables
        )
        scimba.eval_shape(
            lambda js, _s=s, _xh=xh: _point_flux(
                concrete, _s, 0, scimba.xp.zeros(dim), _xh, js, None
            ),
            jets,
        )


def _form_order(concrete: Any) -> int | None:
    """The lowest jet order the form can be read at, by tracing it (no compile)."""
    key = _order_key(concrete)
    if key not in _FORM_ORDER:
        found = next((o for o in (1, 2) if _readable_at(concrete, o)), None)
        _FORM_ORDER[key] = found
    return _FORM_ORDER[key]


def _field_k(basis: Any, space_dim: int, fn: Any, frozen: Any, k: int, n: int) -> Any:
    """Field ``k`` of a space holding ``n`` vector fields, as a ParamFunction."""

    def pick(evaluate):
        return lambda sp, x: evaluate(sp, x).reshape(n, -1)[k]

    result = as_param_function(basis, space_dim, pick(fn))
    result._register_frozen_variant("dofsl", pick(frozen))
    return result


class FastAssembly:
    """Mixin: the fast volume assembly of a CG-FEM scheme.

    The scheme gives :meth:`_fast_spaces`, :meth:`_fast_test_spaces` and routes
    its volume hooks through :meth:`_fast_or_general`.
    """

    #: What ``assembly=None`` means for this class.
    DEFAULT_ASSEMBLY = "auto"

    def _space_functions(
        self, cell_idx: Any, dofsl_list: list, x_hat: Any = None, geom: Any = None
    ) -> list:
        """One ParamFunction per space: its expansion in this cell."""

        def expansion(s: int, freeze: bool) -> Any:
            return self._expansion(s, freeze, cell_idx, dofsl_list, x_hat, geom)

        def post_processed(s: int, freeze: bool) -> tuple:
            variables = self.variables_list[s]
            op = variables.post_processing
            projection = None
            if not op.pointwise:
                if x_hat is not None:
                    raise NotImplementedError(
                        f"{type(op).__name__} reads the whole cell (a cell "
                        "projection): meshes evaluated at unit-cell points are "
                        "not supported."
                    )
                projection = cell_projection(
                    lambda sp, _s=s: sp.variables_list[_s], cell_idx
                )
            return apply_post_processing(
                op,
                variables.trial_basis,
                _x_dim(variables.mesh),
                expansion(s, freeze),
                lambda sp, _s=s: sp.variables_list[_s].post_processing,
                projection,
                weak_form,
            )

        # read by an operator declaring pde_fields (the PDE's parameters)
        pde = getattr(self, "pde", None)
        weak_form = (
            None
            if getattr(pde, "weak_form", None) is None
            else (pde.weak_form, _pde_from_scheme)
        )

        space_dim = _x_dim(self.variables_list[0].mesh)
        out = []
        for s, variables in enumerate(self.variables_list):
            if variables.post_processing is not None:
                (fn, raw), (frozen, _) = (
                    post_processed(s, False),
                    post_processed(s, True),
                )
                if getattr(variables, "n_fields", 1) == 1:
                    out.append(
                        wrap_post_processed(
                            variables.post_processing,
                            variables.trial_basis,
                            space_dim,
                            fn,
                            frozen,
                            raw,
                        )
                    )
                    continue
                if variables.post_processing.changes_output():
                    raise NotImplementedError(
                        "a declared output type on a space of several fields"
                    )
            else:
                fn, frozen = expansion(s, False), expansion(s, True)
            n_fields = getattr(variables, "n_fields", 1)
            if n_fields > 1:
                # Several vector fields in one space: one ParamFunction each,
                # so that a form reads curl, div... of each (a tuple, as the
                # spaces of a multi-space scheme).
                out.append(
                    tuple(
                        _field_k(
                            variables.trial_basis, space_dim, fn, frozen, k, n_fields
                        )
                        for k in range(n_fields)
                    )
                )
                continue
            # Each space keeps its function type (field, scalar).
            result = as_param_function(variables.trial_basis, space_dim, fn)
            result._register_frozen_variant("dofsl", frozen)
            out.append(result)
        return out

    def local_variables_for_equation(
        self,
        eq_idx: int,
        cell_idx: Any,
        dofsl_list: list,
        x_hat: Any = None,
        geom: Any = None,
    ) -> Any:
        """The trial functions an equation's form reads in one cell.

        Args:
            eq_idx: Equation index (unused: every equation reads every space).
            cell_idx: Cell index.
            dofsl_list: Per-space DOF arrays (see :meth:`_space_functions`).
            x_hat: Unit-cell coordinates, or ``None``.
            geom: Stored cell-map geometry, or ``None``.

        Returns:
            One function per space, or the function itself for one space.
        """
        return self._one_or_all(
            self._space_functions(cell_idx, dofsl_list, x_hat, geom)
        )

    def _fast_spaces(self) -> Spaces:
        return Spaces(
            tuple(self.variables_list),
            tuple(self.component_offsets),
            tuple(self.out_dims),
            # As local_variables_for_equation: one space -> the function.
            self.n_spaces == 1,
        )

    def _fast_test_spaces(self) -> tuple:
        return tuple(self.equation_spaces)

    @staticmethod
    def _cell_integrals(
        scheme_pytree: Any,
        dofsl_list: list,
        eq_idx: int,
        cell_idx: Any,
        test: Callable,
    ) -> tuple:
        """``(a(u, v), l(v))`` integrated on a cell, ``v = test(x_hat, geom)``."""
        space_s = scheme_pytree.equation_spaces[eq_idx]
        mesh = scheme_pytree.variables_list[space_s].mesh
        w_quad, x_quad = mesh._local_weights_points(cell_idx)

        def _pde_from_scheme(sp):
            return sp.pde.weak_form

        def forms_at(x, x_hat, geom=None):
            u = scheme_pytree.local_variables_for_equation(
                eq_idx, cell_idx, dofsl_list, x_hat, geom
            )
            v = test(x_hat, geom)
            context = CellContext(cell_idx, x_hat, mesh)
            b_func = scheme_pytree.pde.weak_form._eval_bilinear_form(
                u, v, pde_accessor=_pde_from_scheme, cell_context=context
            )
            l_func = scheme_pytree.pde.weak_form._eval_linear_form(
                v, pde_accessor=_pde_from_scheme, cell_context=context
            )
            # Evaluated in the cell, where a RegionValue field is read.
            return evaluate_in_cell(
                context,
                lambda: (b_func(scheme_pytree, x), l_func(scheme_pytree, x)),
            )

        offset = scheme_pytree.component_offsets[space_s]
        out_dim_s = scheme_pytree.out_dims[space_s]
        x_hat_quad = unit_cell_quad_points(mesh)
        geom_quad = stored_volume_geometry(mesh, cell_idx)
        if x_hat_quad is None:
            b_eval, l_eval = scimba.vmap(lambda x: forms_at(x, None))(x_quad)
        elif geom_quad is not None:
            b_eval, l_eval = scimba.vmap(forms_at)(x_quad, x_hat_quad, geom_quad)
        else:
            b_eval, l_eval = scimba.vmap(forms_at)(x_quad, x_hat_quad)
        b_int = scimba.xp.sum(b_eval * w_quad[:, None], axis=0)
        l_int = scimba.xp.sum(l_eval * w_quad[:, None], axis=0)
        return b_int[offset : offset + out_dim_s], l_int[offset : offset + out_dim_s]

    def _test_functions(self, eq_idx: int, cell_idx: Any, value: Callable) -> Any:
        """Per space, an equation's test function, ``value(space, x)``: zero off it."""
        space_s = self.equation_spaces[eq_idx]

        def one_space(s):
            def fn(scheme_pytree, x):
                if s != space_s:
                    return scimba.xp.zeros(
                        scheme_pytree.variables_list[s].test_basis.out_dim
                    )
                return value(scheme_pytree.variables_list[space_s], x)

            return fn

        space_dim = _x_dim(self.variables_list[space_s].mesh)
        return self._one_or_all(
            [
                as_param_function(
                    self.variables_list[s].test_basis, space_dim, one_space(s)
                )
                for s in range(self.n_spaces)
            ]
        )

    def _init_fast(self, assembly: str | None = None) -> None:
        assembly = type(self).DEFAULT_ASSEMBLY if assembly is None else assembly
        if assembly not in ASSEMBLIES:
            raise ValueError(
                f"assembly={assembly!r}: expected 'auto' (the fast volume "
                "assembly where it applies, the general one elsewhere) or "
                "'general' (always the general one)."
            )
        #: ``"auto"`` or ``"general"``.
        self._assembly = assembly
        #: Set by a multi-patch container (see :meth:`use_stable_plan`).
        self._stable_plan = False
        #: The jets' order, chosen at preparation (see :func:`_form_order`).
        self._jet_order = 1
        #: Static plan: one :class:`TestPlan` per test space, or ``None``.
        self._fast_plan = None
        #: Numeric plan, per test space: ``(x, w, sides, products)``.
        self._fast_refs = None
        #: Set on a Galerkin-coarsened level's copy: never assembled nor prepared.
        self._skip_preparation = False
        #: Whether :meth:`prepare` ran (lazily, never at construction).
        self._prepared = False
        #: The sum-factorised volume plan of a tensor space, or ``None``
        #: (``sum_factorisation.py``); set by the preparation.
        self._sumfact_plan = None
        #: Its point geometry on a mapped layout (floats: children), or None.
        self._sumfact_geometry = None

    # -- preparation --------------------------------------------------------

    def tree_flatten(self) -> tuple:
        """Prepare on the way into a trace, then flatten as any ``ScimbaPytree``.

        Returns:
            What ``ScimbaPytree.tree_flatten`` returns.
        """
        ready = getattr(self, "_prepared", None) is False
        if (
            ready
            and not self._skip_preparation
            and id(self) not in _PREPARING
            and not _has_placeholders(self.__dict__)
        ):
            self.prepare()
        return super().tree_flatten()

    @classmethod
    def galerkin_level_scheme(cls, coarse_scheme: Any) -> Any:
        """The parent's level scheme, as a copy that is never prepared.

        A Galerkin level gets its blocks given and never assembles.

        Args:
            coarse_scheme: The coarse scheme as built.

        Returns:
            A shallow copy marked to skip the plan.
        """
        released = super().galerkin_level_scheme(coarse_scheme)
        if released is coarse_scheme:
            released = copy.copy(coarse_scheme)
        released._skip_preparation = True
        return released

    def use_stable_plan(self) -> Any:
        """Make the plan depend on the discretisation and the form only.

        Keeps the maps (identity included) and folds ``D`` on a full support, so
        patches with equal spaces share one pytree structure.

        Returns:
            ``self``, unprepared if it had been prepared.
        """
        self._stable_plan = True
        self._fast_plan, self._fast_refs, self._prepared = None, None, False
        # prepared again: a sum-factorised patch takes a stable plan too
        # (mapped tables, a structural support; sum_factorisation.py)
        self._sumfact_plan, self._sumfact_geometry = None, None
        return self

    def prepare(self) -> Any:
        """Build the plan, once; a no-op afterwards, or under a traced space.

        Returns:
            ``self``.
        """
        if self._prepared or id(self) in _PREPARING:
            return self
        with strict_probes():  # the jet order is chosen by probes that raise
            return self._prepare()

    def _prepare(self) -> Any:
        """:meth:`prepare`, its probes strict."""
        if self._assembly == "general":
            self._prepared = True
            return self
        from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly

        if tensor_assembly.applies(self):
            # A product of one tensor family (HB x HB, B-splines x B-splines)
            # is itself a tensor space: the d-axis sum factorisation serves
            # it when its layout checks (fem NOTES, 2026-10-31).
            _PREPARING.add(id(self))
            try:
                scimba.run_outside_traces(self._prepare_product)
            except JetOrderError:
                pass
            finally:
                _PREPARING.discard(id(self))
            # Else sum-factorised volume rows: the engine's tables of the
            # product basis (n_q x nb^2 reference products) are what it avoids.
            self._fast_plan, self._fast_refs, self._prepared = None, None, True
            return self
        spaces = self._fast_spaces()
        # Only a traced space stops the preparation (it runs on a concrete copy).
        space_objects = [
            (v.trial_basis, v.test_basis, v.mesh) for v in spaces.variables
        ]
        if _is_traced(space_objects):
            return self
        if _captures_traced(space_objects):
            # A space traced through a closure (see NOTES): general path, for good.
            self._fast_plan, self._fast_refs, self._prepared = None, None, True
            return self
        _PREPARING.add(id(self))
        try:
            # The plan reads concrete values only (a concrete copy, its
            # spaces): built where no trace runs. Prepared first inside a
            # trace, op by op under ensure_compile_time_eval, it compiled 191
            # programs on the ROM Stokes channel, 2 now (NOTES).
            scimba.run_outside_traces(self._prepare_concrete)
        except JetOrderError:
            # A derivative the chosen order cannot give, met while probing.
            _FORM_ORDER[_order_key(self)] = None
            self._fast_plan, self._fast_refs, self._prepared = None, None, True
        finally:
            _PREPARING.discard(id(self))
        return self

    def _prepare_product(self) -> None:
        """The sum-factorisation plan of a product space, when it has one."""
        from scimba_jax.linear_approximation.basis.tensor_factors import (
            tensor_factor_of,
        )

        if any(
            tensor_factor_of(v.trial_basis) is None
            for v in self._fast_spaces().variables
        ):
            return  # not one tensor family (Fourier modes): factorised rows
        concrete = _concrete_copy(self)
        with self._preparation_context(concrete):
            from scimba_jax.linear_approximation.galerkin.fem import (
                sum_factorisation,
            )

            context = (
                contextlib.nullcontext()
                if _outside_any_trace()
                else scimba.ensure_compile_time_eval()
            )
            with context:
                plan = _sum_factorisation_plan(concrete, self)
                if plan is None:
                    return
                geometry = sum_factorisation.geometry_for(concrete, plan)
            self._sumfact_geometry = geometry
            self._sumfact_plan = plan

    def _prepare_concrete(self) -> None:
        """The plan of :meth:`_prepare`, built on a concrete copy of ``self``."""
        # Inside an outer trace that could not be left (torch), evaluated now
        # (else the tables come back traced); outside one, that context would
        # run the setup op by op.
        # the copy prepare_stable_groups made already, when it did
        concrete = _GROUP_COPIES.pop(id(self), None)
        if concrete is None:
            concrete = _concrete_copy(self)
        with self._preparation_context(concrete):
            from scimba_jax.linear_approximation.galerkin.fem import (
                sum_factorisation,
            )

            if _outside_any_trace():
                plan = _sum_factorisation_plan(concrete, self)
                geometry = sum_factorisation.geometry_for(concrete, plan)
            else:
                with scimba.ensure_compile_time_eval():
                    plan = _sum_factorisation_plan(concrete, self)
                    geometry = sum_factorisation.geometry_for(concrete, plan)
            if plan is not None:
                self._sumfact_geometry = geometry
                # A tensor space: its volume operator is sum-factorised
                # (sum_factorisation.py); the engine's tables are not built.
                self._sumfact_plan = plan
                self._fast_plan, self._fast_refs, self._prepared = None, None, True
                return
            if _outside_any_trace():
                self._build_fast_plan(concrete)
            else:
                with scimba.ensure_compile_time_eval():
                    self._build_fast_plan(concrete)

    def _preparation_context(self, concrete: Any) -> Any:
        """Placeholders for what the forms read outside an assembly (shapes only)."""
        stack = contextlib.ExitStack()
        stack.enter_context(
            placeholder_pre_computation_context(
                concrete, [v.dofsl for v in concrete.variables_list]
            )
        )
        if len(concrete.variables_list) == 1:
            variables = concrete.variables_list[0]
            shape = tuple(variables.dofsl.shape)
            stack.enter_context(
                patch_fields(None, variables, lambda _g: scimba.xp.ones(shape))
            )
        return stack

    def _prepare_extra(self, concrete: Any) -> None:
        """What a scheme adds to the volume plan once it exists (nothing here)."""

    def _learned(self) -> bool:
        return any(
            _has_trainable_leaf(obj)
            for v in self._fast_spaces().variables
            for obj in (v.trial_basis, getattr(v.mesh, "mapping", None))
        )

    def _build_fast_plan(self, concrete: Any) -> None:
        spaces = self._fast_spaces()
        dim = _x_dim(spaces.variables[0].mesh)
        layouts = tuple(layout_of(v, dim) for v in spaces.variables)
        if any(lay is None for lay in layouts):
            self._prepared = True
            return
        # The jet order: known for this form, else try order 1, then 2.
        key = _order_key(self)
        known = key in _FORM_ORDER
        for order in (_FORM_ORDER[key],) if known else (1, 2):
            if order is None:
                break
            traces = _FLUX_TRACES[0]
            try:
                built = self._plan_at(concrete, dim, order)
            except JetOrderError:
                continue
            if not (known or _FLUX_TRACES[0] > traces or _readable_at(concrete, order)):
                continue
            _FORM_ORDER[key] = order
            if built is not None:
                self._jet_order = order
                self._fast_plan, self._fast_refs = built
                self._prepare_extra(concrete)
            self._prepared = True
            return
        _FORM_ORDER[key] = None
        self._prepared = True

    def _plan_at(self, concrete: Any, dim: int, order: int) -> Any:
        """``(plan, refs)`` with jets of ``order``, or ``None`` (no plan)."""
        spaces = self._fast_spaces()
        layouts = tuple(layout_of(v, dim, order) for v in spaces.variables)
        plan, refs = [], []
        learned = self._learned()
        for s in sorted(set(self._fast_test_spaces())):
            if learned:
                built = self._plan_live(concrete, s, layouts, dim)
            else:
                built = self._plan_concrete(concrete, s, layouts, dim)
            if built is None:
                return None
            plan.append(built[0])
            refs.append(built[1])
        return tuple(plan), tuple(refs)

    def _plan_concrete(self, concrete: Any, s: int, layouts: tuple, dim: int) -> Any:
        spaces = concrete._fast_spaces()
        order = layouts[s].order
        w, x, tables, tables_key = _cached_tables(concrete, s, order, layouts)
        computed = [tables]

        def table_of(t: int) -> Any:
            # The tables, computed at most once here, on a cache miss.
            if computed[0] is None:
                computed[0] = _full_tables(
                    concrete,
                    _table_space(spaces, s),
                    order,
                    _table_reduction(layouts, dim),
                )[2]
            return computed[0][t]

        modes, sides = [], []
        for t, (lay, var_t) in enumerate(zip(layouts, spaces.variables)):
            signs = np.asarray(var_t.signs, float) if lay.signed else None
            cached = _cached_blocks_and_maps(
                tables_key, t, lay, table_of, signs, dim, order
            )
            if cached is None:
                return None
            blocks, maps = cached
            if maps is None:
                modes.append("cell")
                sides.append((scimba.xp.asarray(blocks), None, _jnp(signs)))
            else:
                identity = not getattr(self, "_stable_plan", False) and _same(
                    maps, np.broadcast_to(np.eye(lay.n_b), maps.shape)
                )
                modes.append("ref")
                sides.append(
                    (
                        scimba.xp.asarray(blocks[0]),
                        None if identity else scimba.xp.asarray(maps),
                        _jnp(signs),
                    )
                )
        _VERIFIED.add(_structure_key(spaces, s))
        nonzero = tuple(_nonzero_pairs(concrete, s, x, dim, order))
        return self._pairs(concrete, s, layouts, modes, sides, w, x, nonzero, dim)

    def _plan_live(self, concrete: Any, s: int, layouts: tuple, dim: int) -> Any:
        """A learned basis: tables recomputed at every evaluation, point by point."""
        order = layouts[s].order
        nonzero = tuple(_nonzero_pairs(concrete, s, np.zeros((1, 1, dim)), dim, order))
        pairs = tuple(PairPlan(t, "point", ()) for t in nonzero)
        modes = tuple("live" for _ in layouts)
        return TestPlan(s, modes, layouts, pairs), None

    def _pairs(
        self,
        concrete: Any,
        s: int,
        layouts: tuple,
        modes: list,
        sides: list,
        w: Any,
        x: Any,
        nonzero: tuple,
        dim: int,
    ) -> tuple:
        n_q = w.shape[1]
        n_eq = concrete._fast_spaces().n_eqs[s]
        layout_s = layouts[s]
        all_nodal = all(layouts[t].kind == "nodal" for t in (s, *nonzero))
        full_flops = (
            sum(
                2
                * n_q
                * n_eq
                * layouts[t].n_rep
                * layout_s.n_b
                * layouts[t].n_b
                * layout_s.k
                * layouts[t].k
                for t in nonzero
            )
            * x.shape[0]
        )
        probe = all_nodal and (PROBE_SCALAR or full_flops >= PROBE_FLOPS)
        if probe:
            patterns = _unfolded_patterns(concrete, s, x, dim, layouts, nonzero)
        else:
            patterns = tuple(
                np.ones((n_eq, layout_s.n_b, layouts[t].n_rep, layouts[t].n_b), bool)
                for t in nonzero
            )
        pairs, products = [], []
        maps_s = sides[s][1]
        for t, pattern in zip(nonzero, patterns):
            lay_t = layouts[t]
            maps_t = sides[t][1]
            if modes[s] != "ref" or modes[t] != "ref":
                pairs.append(PairPlan(t, "point", ()))
                products.append(None)
                continue
            if getattr(self, "_stable_plan", False):
                support_s = _support_if_any(maps_s, layout_s.n_b)
                support_t = _support_if_any(maps_t, lay_t.n_b)
            else:
                support_s = _support(maps_s, layout_s.n_b)
                support_t = _support(maps_t, lay_t.n_b)
            kept_pattern = _fold_pattern(pattern, support_s, support_t)
            nnz = int(kept_pattern.sum())
            folded = (maps_s is not None) or (maps_t is not None)
            strategy = _strategy(layout_s, lay_t, n_eq, n_q, nnz, folded, x.shape[0])
            if strategy == "point":
                pairs.append(PairPlan(t, "point", ()))
                products.append(None)
                continue
            p = np.einsum(
                "q,qbj,qai->qbaji",
                w[0],
                np.asarray(sides[s][0]),
                np.asarray(sides[t][0]),
            ).reshape(n_q, layout_s.n_b * lay_t.n_b, layout_s.k * lay_t.k)
            kept, prods, shared = [], [], {}
            for e in range(n_eq):
                for o in range(lay_t.n_rep):
                    entries = np.flatnonzero(kept_pattern[e, :, o, :].reshape(-1))
                    key = tuple(int(i) for i in entries)
                    if key and key not in shared:
                        product = p[:, entries].reshape(-1, p.shape[-1])
                        shared[key] = scimba.xp.asarray(product)
                    kept.append(key)
                    prods.append(shared.get(key))
            pairs.append(PairPlan(t, "gemm", tuple(kept)))
            products.append(tuple(prods))
        plan = TestPlan(s, tuple(modes), layouts, tuple(pairs))
        refs = (
            scimba.xp.asarray(x),
            scimba.xp.asarray(w),
            tuple(sides),
            tuple(products),
        )
        return plan, refs

    def _prepare_in_trace(self) -> bool:
        """The plan of a scheme whose spaces are traced, built in the trace."""
        spaces = self._fast_spaces()
        dim = _x_dim(spaces.variables[0].mesh)
        layouts = tuple(layout_of(v, dim) for v in spaces.variables)
        if any(lay is None for lay in layouts) or self._learned():
            return False
        test_spaces = sorted(set(self._fast_test_spaces()))
        if any(_structure_key(spaces, s) not in _VERIFIED for s in test_spaces):
            return False
        stand_in = _concrete_copy(self)
        # The form's order, read (abstractly) on the concrete stand-in.
        with self._preparation_context(stand_in):
            order = _form_order(stand_in)
        if order is None:
            return False
        self._jet_order = order
        layouts = tuple(layout_of(v, dim, order) for v in spaces.variables)
        plan, refs = [], []
        for s in test_spaces:
            w, x, tables = _space_tables(self, s, order)
            modes, sides = [], []
            for t, (lay, var_t) in enumerate(zip(layouts, spaces.variables)):
                signs = var_t.signs if lay.signed else None
                blocks = _blocks_from_tables(lay, tables[t], signs, dim)
                maps = scimba.xp.matmul(blocks, scimba.xp.linalg.pinv(blocks[0]))
                modes.append("ref")
                sides.append((blocks[0], maps, signs))
            nonzero = tuple(
                _nonzero_pairs(stand_in, s, np.zeros((1, 1, dim)), dim, order)
            )
            n_q, n_eq = w.shape[1], spaces.n_eqs[s]
            pairs, products = [], []
            for t in nonzero:
                lay_t, lay_s = layouts[t], layouts[s]
                key = (scimba.tree_util.tree_structure(self.pde), s, layouts, nonzero)
                cached = _ZERO_PATTERNS.get(key)
                if cached is not None and lay_s.kind == lay_t.kind == "nodal":
                    pattern = cached[nonzero.index(t)]
                else:
                    pattern = np.ones((n_eq, lay_s.n_b, lay_t.n_rep, lay_t.n_b), bool)
                # Traced maps: their support is unknown, taken as full.
                kept_pattern = _fold_pattern(
                    pattern,
                    np.ones((lay_s.n_b, lay_s.n_b), bool),
                    np.ones((lay_t.n_b, lay_t.n_b), bool),
                )
                nnz = int(kept_pattern.sum())
                strategy = _strategy(lay_s, lay_t, n_eq, n_q, nnz, True, x.shape[0])
                if strategy == "point":
                    pairs.append(PairPlan(t, "point", ()))
                    products.append(None)
                    continue
                p = scimba.xp.einsum(
                    "q,qbj,qai->qbaji", w[0], sides[s][0], sides[t][0]
                ).reshape(n_q, lay_s.n_b * lay_t.n_b, lay_s.k * lay_t.k)
                kept, prods = [], []
                for e in range(n_eq):
                    for o in range(lay_t.n_rep):
                        entries = np.flatnonzero(kept_pattern[e, :, o, :].reshape(-1))
                        kept.append(tuple(int(i) for i in entries))
                        prods.append(p[:, entries].reshape(-1, p.shape[-1]))
                pairs.append(PairPlan(t, "gemm", tuple(kept)))
                products.append(tuple(prods))
            plan.append(TestPlan(s, tuple(modes), layouts, tuple(pairs)))
            refs.append((x, w, tuple(sides), tuple(products)))
        self._fast_plan = tuple(plan)
        self._fast_refs = tuple(refs)
        self._prepared = True
        return True

    # Every assembly entry point prepares the scheme it is handed, eagerly.
    @classmethod
    @memo
    def _make_assembly_fn(cls):  # noqa: D102
        return _preparing(super()._make_assembly_fn())

    @classmethod
    @memo
    def _make_jacobian_fn(cls):  # noqa: D102
        return _preparing(super()._make_jacobian_fn())

    @classmethod
    @memo
    def _make_jvp_base_fn(cls):  # noqa: D102
        return _preparing(super()._make_jvp_base_fn())

    @classmethod
    @memo
    def _make_element_matrices_fn(cls):  # noqa: D102
        return _preparing(super()._make_element_matrices_fn())

    @classmethod
    @memo
    def _make_linearisation_blocks_fn(cls):  # noqa: D102
        return _preparing(super()._make_linearisation_blocks_fn())

    @classmethod
    @memo
    def _make_linearize_fn(cls):  # noqa: D102
        return _preparing(super()._make_linearize_fn())

    @classmethod
    @memo
    def _make_factorise_fn(cls):  # noqa: D102
        return _preparing(super()._make_factorise_fn())

    # -- the two volume computations ----------------------------------------

    @staticmethod
    def _fast_ready(sp: Any) -> bool:
        """Prepare ``sp`` if needed; whether the fast path applies."""
        if getattr(sp, "_assembly", "general") == "general":
            return False
        if not (sp._prepared or sp._skip_preparation):
            sp.prepare()
            # A learned basis built in the trace takes the general path, no
            # warning; its plan is not built here (pytree structure changes).
            if not sp._prepared and not sp._prepare_in_trace() and not sp._learned():
                _warn_unprepared()
        return sp._fast_plan is not None

    @staticmethod
    def _fast_or_general(sp: Any, fast: Any, general: Any) -> Any:
        """``fast()`` where the engine applies, ``general()`` elsewhere."""
        if not FastAssembly._fast_ready(sp) or _points_differentiated(sp):
            return general()
        try:
            with _probes_for(sp):
                return fast()
        except JetOrderError:
            _FORM_ORDER[_order_key(sp)] = None
            return general()

    @staticmethod
    def _sides(sp: Any, s: int) -> tuple:
        """Per space, ``(mode, table, maps, signs)`` at the points of ``s``."""
        index = [p.s for p in sp._fast_plan].index(s)
        plan = sp._fast_plan[index]
        if all(mode == "live" for mode in plan.modes):
            dim = _x_dim(sp._fast_spaces().variables[0].mesh)
            w, x, tables = _space_tables(sp, s, plan.layouts[s].order)
            sides = []
            for lay, var_t, table in zip(
                plan.layouts, sp._fast_spaces().variables, tables
            ):
                signs = var_t.signs if lay.signed else None
                sides.append(
                    ("live", _blocks_from_tables(lay, table, signs, dim), None, signs)
                )
            return plan, x, w, tuple(sides), tuple(None for _ in plan.pairs)
        x, w, sides, products = sp._fast_refs[index]
        sides = tuple((mode,) + tuple(side) for mode, side in zip(plan.modes, sides))
        return plan, x, w, sides, products

    @staticmethod
    def _known_field_points(sp: Any, plan: TestPlan, sides: tuple) -> Any:
        """The tables ``known_field`` reads at every point (nodal spaces)."""
        structures, rows, maps = [], [], []
        for lay, var_t, (mode, table, mp, _) in zip(
            plan.layouts, sp._fast_spaces().variables, sides
        ):
            # Order 2, post-processed and DG spaces read known fields the
            # general way.
            if (
                lay.kind != "nodal"
                or mode != "ref"
                or lay.order != 1
                or getattr(var_t, "post_processing", None) is not None
                or not _nodal_contract(var_t)
            ):
                return None
            structures.append(scimba.tree_util.tree_structure(var_t.trial_basis))
            rows.append(table)
            maps.append(None if mp is None else mp[:, :, 1:, 1:])
        return tuple(structures), tuple(rows), tuple(maps)

    @staticmethod
    def _fast_rows(sp: Any, s: int, thetas: list) -> scimba.xp.ndarray:
        """Rows ``(n_cells, k_s, n_eq_s)`` of the test space ``s``."""
        plan, x, w, sides, _ = FastAssembly._sides(sp, s)
        dim = x.shape[-1]
        jets = tuple(
            _field_jet(lay, _jets(lay, mode, table, maps, signs, th), dim)
            for lay, (mode, table, maps, signs), th in zip(plan.layouts, sides, thetas)
        )
        points = FastAssembly._known_field_points(sp, plan, sides)
        n = _over_points(sp, s, x, jets, points, (), tangents=False)
        mode, table, maps, signs = sides[s]
        return _rows(mode, table, maps, signs, w, n)

    @staticmethod
    def _fast_blocks_and_rows(sp: Any, s: int, thetas: list, slopes: list) -> tuple:
        """Blocks (one per trial space) and rows of the test space ``s``."""
        plan, x, w, sides, products = FastAssembly._sides(sp, s)
        dim = x.shape[-1]
        jets = tuple(
            _field_jet(lay, _jets(lay, mode, table, maps, signs, th), dim)
            for lay, (mode, table, maps, signs), th in zip(plan.layouts, sides, thetas)
        )
        nonzero = tuple(p.t for p in plan.pairs)
        points = FastAssembly._known_field_points(sp, plan, sides)
        n, ds = _over_points(sp, s, x, jets, points, nonzero, tangents=True)
        mode, table, maps, signs = sides[s]
        rows = _rows(mode, table, maps, signs, w, n)
        n_cells = x.shape[0]
        n_eq = n.shape[2]
        blocks = []
        for t, lay_t in enumerate(plan.layouts):
            if t not in nonzero:
                blocks.append(
                    scimba.xp.zeros(
                        (n_cells, plan.layouts[s].k, n_eq, lay_t.k, slopes[t].shape[-1])
                    )
                )
                continue
            index = nonzero.index(t)
            block = _pair_blocks(
                plan.pairs[index],
                plan.layouts[s],
                lay_t,
                sides[s],
                sides[t],
                w,
                ds[index],
                products[index],
                dim,
            )
            blocks.append(block * slopes[t][:, None, None, :, :])
        return tuple(blocks), rows


#: Plans of the sum-factorised path, per scheme structure and space values.
_SUMFACT_PLANS = BoundedCache(64)

#: Group plans (:func:`prepare_stable_groups`), per structure and the values
#: of every member.
_SUMFACT_GROUP_PLANS = BoundedCache(16)

#: Plans given to the schemes being prepared by :func:`prepare_stable_groups`,
#: and the concrete copies it made of them, by ``id`` of the scheme.
_GROUP_PLANS: dict = {}
_GROUP_COPIES: dict = {}

#: Set by :func:`deferred_preparation`: containers built meanwhile do not prepare.
_DEFERRED = [False]


@contextlib.contextmanager
def deferred_preparation() -> Iterator[None]:
    """Build containers whose patches never prepare (a Galerkin-coarsened level).

    A multigrid level whose blocks are ``P^T A P`` of the level above never
    assembles, yet a container prepares all of its patches when it is built
    (tables, tensor-layout check, probes: one compiled program per patch
    structure, 1.6 s each on a flux-aligned mesh of 20 structures, measured).
    Inside this context a container skips that, and its patches are marked
    :attr:`~FastAssembly._skip_preparation`, so that flattening them for a
    ``jit`` does not prepare them either. Such a container must not be
    assembled (its volume terms would take the general path); build it for
    ``coarse_blocks="galerkin"``.

    Yields:
        None: inside the context.
    """
    previous = _DEFERRED[0]
    _DEFERRED[0] = True
    try:
        yield
    finally:
        _DEFERRED[0] = previous


def preparation_deferred() -> bool:
    """Whether :func:`deferred_preparation` is active."""
    return _DEFERRED[0]


#: Whether a container prepares its stable patches group by group (one
#: sum-factorisation probe per group of one structure); False: patch by patch.
GROUP_STABLE_PLANS = True


def prepare_stable_groups(schemes: list) -> None:
    """Prepare the stable patches of a container one group of patches at a time.

    A stable plan depends on the discretisation and the form, and on the
    zero pattern of ``D`` probed at points of the patch, which can differ
    between patches (a coefficient that vanishes on some of them). The
    patches of one structure (same pytree structure and leaf shapes,
    unprepared) are given one sum-factorisation plan: its layout checked on
    every patch, its kept entries the union of every patch's probe
    (``sum_factorisation.plan_for(..., group=...)``), each probe draw one
    compiled call for the whole group. Then each patch is prepared as
    before, with that plan. Patches that cannot take part (a traced or
    learned space, a product space, ``assembly="general"``, a structure
    with one patch) are left to their own preparation.

    Args:
        schemes: The container's patch schemes (stable copies).
    """
    from scimba_jax.linear_approximation.galerkin.fem import (
        sum_factorisation,
        tensor_assembly,
    )

    if not GROUP_STABLE_PLANS or not _outside_any_trace():
        return
    candidates = [
        scheme
        for scheme in schemes
        if isinstance(scheme, FastAssembly)
        and getattr(scheme, "_stable_plan", False)
        and not getattr(scheme, "_prepared", True)
        and scheme._assembly != "general"
        and getattr(scheme, "SUM_FACTORISATION", True)
    ]
    if len(candidates) < 2:
        return
    plans, copies = {}, {}
    ids = {id(scheme) for scheme in candidates}
    _PREPARING.update(ids)
    try:
        copies = {id(scheme): _concrete_copy(scheme) for scheme in candidates}
        # every structure's probe at once when the form allows (one program)
        shared = {"schemes": list(copies.values())}
        buckets: dict = {}
        for scheme in candidates:
            concrete = copies[id(scheme)]
            leaves, treedef = scimba.tree_util.tree_flatten(concrete)
            key = (type(scheme), treedef, tuple(scimba.xp.shape(a) for a in leaves))
            buckets.setdefault(key, []).append(scheme)
        for members in buckets.values():
            # Equal structures: what _prepare tests on the spaces' closures
            # and trainable flags is the same for every member.
            first = members[0]
            spaces = first._fast_spaces()
            objects = [(v.trial_basis, v.test_basis, v.mesh) for v in spaces.variables]
            if (
                len(members) < 2
                or _is_traced(objects)
                or _captures_traced(objects)
                or first._learned()
                or tensor_assembly.applies(first)
            ):
                continue
            group = [copies[id(scheme)] for scheme in members]
            try:
                with strict_probes(), first._preparation_context(group[0]):
                    plan = _group_plan(group, sum_factorisation, shared)
            except JetOrderError:
                continue  # each patch finds its jet order on its own
            plans.update((id(scheme), plan) for scheme in members)
    finally:
        _PREPARING.difference_update(ids)
    # one family of cells: every patch prepared here, its tables computed
    # with the others' (one program, meshes/cell_family.py)
    family = _register_family([copies[id(scheme)] for scheme in candidates])
    batched = set(plans) | ({id(scheme) for scheme in candidates} if family else set())
    _GROUP_PLANS.update(plans)
    _GROUP_COPIES.update((key, copies[key]) for key in batched)
    try:
        for scheme in candidates:
            if id(scheme) in batched:
                scheme.prepare()
    finally:
        for key in family:
            _FAMILY_BATCHES.pop(key, None)
        for key in batched:
            _GROUP_PLANS.pop(key, None)
            _GROUP_COPIES.pop(key, None)


def _group_plan(copies: list, sum_factorisation: Any, shared: Any = None) -> Any:
    """``plan_for`` of a group of concrete copies, cached by their values."""
    first = copies[0]
    try:
        key = (
            scimba.tree_util.tree_structure(first),
            pytree_value_key(
                (
                    first.pde,
                    *[
                        getattr(v.mesh, "mapping", None)
                        for c in copies
                        for v in c.variables_list
                    ],
                )
            ),
        )
    except Exception:  # an unhashable structure: no cache
        key = None
    if key is not None and key in _SUMFACT_GROUP_PLANS:
        return _SUMFACT_GROUP_PLANS.get(key)
    plan = sum_factorisation.plan_for(first, group=copies, shared=shared)
    if key is not None:
        _SUMFACT_GROUP_PLANS[key] = plan
    return plan


def _sum_factorisation_plan(concrete: Any, owner: Any = None) -> Any:
    """The sum-factorised plan of a concrete scheme copy, or ``None`` (cached)."""
    from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation

    if not getattr(concrete, "SUM_FACTORISATION", True):
        return None
    if owner is not None and id(owner) in _GROUP_PLANS:
        return _GROUP_PLANS[id(owner)]
    try:
        key = (
            bool(concrete._stable_plan),
            scimba.tree_util.tree_structure(concrete),
            pytree_value_key(
                (
                    concrete.pde,
                    *[
                        getattr(v.mesh, "mapping", None)
                        for v in concrete.variables_list
                    ],
                )
            ),
        )
    except Exception:  # an unhashable structure: no cache
        key = None
    if key is not None and key in _SUMFACT_PLANS:
        return _SUMFACT_PLANS.get(key)
    plan = sum_factorisation.plan_for(concrete)
    if key is not None:
        _SUMFACT_PLANS[key] = plan
    return plan


def _jnp(array: Any) -> Any:
    return None if array is None else scimba.xp.asarray(array)
