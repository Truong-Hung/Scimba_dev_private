"""A tensor space's operator stored as a stencil: one array per offset of the grid.

On a tensor space (B-splines of degree ``p``, Lagrange ``Q_k`` on a structured
mesh, Hermite-Bezier: :class:`~.sum_factorisation.TensorLayout`) two functions
couple only within ``band[a]`` 1D indices along each axis ``a``, so a row of
the operator has at most ``prod (2 band[a] + 1)`` entries at fixed offsets of
the tensor grid of the DOFs. Stored per offset ``o`` as an array ``S_o`` on the
grid, the product is

    (K v)[I] = sum_o S_o[I] v[I + o],

shifted multiply-adds on dense arrays: no gather of the cells' DOFs, no
scatter-add of their products (measured, 9 patches of 99 x 99 cubic splines in
float32: 0.29 ms against 2.9 ms for the 83 000 element matrices of 16 x 16,
17 MB read against 85 MB). The element matrices stay beside it
(:class:`StencilBlock`): what reads entries (triplets, diagonal, the fits of
the smoothers, the coarse levels) reads them as before; only the product
reads the stencil.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree


@dataclasses.dataclass(frozen=True, eq=False)
class StencilPlan:
    """Where each entry of the element matrices goes in the stencil (host).

    Args:
        offsets: ``(n_off, dim)``, the grid offsets ``J - I``.
        target: ``(n_cells nb^2,)``, the flat index ``o N + I`` of entry
            ``(e, i, j)`` (``I`` row ``i``'s tensor index, ``N`` the grid size).
        n_off: Number of offsets.
    """

    offsets: np.ndarray
    target: np.ndarray
    n_off: int


@functools.lru_cache(maxsize=32)
def stencil_plan(layout: Any) -> StencilPlan:
    """The plan of a layout (cached: the layout is frozen).

    The local functions of a cell are numbered in C order over the axes, as
    the element matrices are (``kronecker_sum_fit`` reads them so).

    Args:
        layout: The space's :class:`~.sum_factorisation.TensorLayout`.

    Returns:
        The :class:`StencilPlan`.

    Raises:
        ValueError: If a coupling lies beyond the layout's band.
    """
    dim = layout.dim
    band = np.asarray(layout.band)
    widths = 2 * band + 1
    grid = tuple(int(n) for n in layout.n_global)
    n_cells = tuple(int(n) for n in layout.n_cells)
    # per cell (C order) and local function (C order): its index along each axis
    cell_sub = np.unravel_index(np.arange(math.prod(n_cells)), n_cells)
    local_sub = np.unravel_index(np.arange(math.prod(layout.n_local)), layout.n_local)
    index = np.stack(
        [
            layout.local_1d[a].array[cell_sub[a][:, None], local_sub[a][None, :]]
            for a in range(dim)
        ],
        axis=-1,
    )  # (n_cells, nb, dim)
    rows = index[:, :, None, :]
    cols = index[:, None, :, :]
    offset = cols - rows  # (n_cells, nb, nb, dim)
    if np.any(np.abs(offset) > band):
        raise ValueError("a coupling beyond the layout's band")
    o = np.ravel_multi_index(tuple((offset + band)[..., a] for a in range(dim)), widths)
    flat_row = np.ravel_multi_index(
        tuple(np.broadcast_to(rows[..., a], offset.shape[:-1]) for a in range(dim)),
        grid,
    )
    n = math.prod(grid)
    offsets = (
        np.stack(np.unravel_index(np.arange(math.prod(widths)), widths), axis=-1) - band
    )
    return StencilPlan(offsets, (o * n + flat_row).reshape(-1), int(math.prod(widths)))


def stencil_values(layout: Any, blocks: Any) -> Any:
    """The stencil of element matrices ``(n_cells, nb, 1, nb, 1)`` (one component).

    Args:
        layout: The space's tensor layout.
        blocks: The element matrices.

    Returns:
        ``(n_off, *n_global)``.
    """
    plan = stencil_plan(layout)
    n = math.prod(layout.n_global)
    flat = scimba.xp.reshape(blocks, (-1,))
    out = scimba.at(scimba.xp.zeros((plan.n_off * n,), dtype=flat.dtype))[
        scimba.xp.asarray(plan.target)
    ].add(flat)
    return out.reshape((plan.n_off,) + tuple(layout.n_global))


@functools.lru_cache(maxsize=32)
def stencil_values_program(layout: Any) -> Any:
    """:func:`stencil_values` of a layout as one compiled program.

    Built eagerly (the coarse levels of a projector), op by op it compiled a
    dozen programs per level.
    """
    return scimba.jit(functools.partial(stencil_values, layout))


def stencil_apply(layout: Any, values: Any, x: Any) -> Any:
    """``K x`` from the stencil, ``x`` in the space's flat DOF order.

    Args:
        layout: The space's tensor layout.
        values: ``(n_off, *n_global)``.
        x: ``(n_dofs,)`` or ``(n_dofs, 1)``.

    Returns:
        The product, shaped like ``x``.
    """
    xp = scimba.xp
    shape = x.shape
    grid = tuple(int(n) for n in layout.n_global)
    flat = xp.reshape(x, (-1,)).astype(values.dtype)
    if not layout.identity_order:
        flat = flat[xp.asarray(layout.tensor_to_flat.array)]
    v = xp.reshape(flat, grid)
    band = tuple(int(b) for b in layout.band)
    padded = xp.pad(v, tuple((b, b) for b in band))
    plan = stencil_plan(layout)
    out = None
    for o, offset in enumerate(plan.offsets):
        window = tuple(
            slice(b + int(d), b + int(d) + g) for b, d, g in zip(band, offset, grid)
        )
        term = values[o] * padded[window]
        out = term if out is None else out + term
    out = scimba.lax.optimization_barrier(out)
    out = xp.reshape(out, (-1,))
    if not layout.identity_order:
        out = out[xp.asarray(layout.flat_to_tensor.array)]
    return xp.reshape(out.astype(x.dtype), shape)


class StencilBlock(ScimbaPytree):
    """Element matrices and their stencil: the product reads the stencil.

    What a block linearisation stores for a scalar tensor space when the
    scheme's ``block_format`` is ``"stencil"``. Every reader of entries
    takes :attr:`dense` (:func:`dense_blocks`); the product takes
    :meth:`apply`.

    Args:
        dense: The element matrices ``(n_cells, nb, 1, nb, 1)``.
        layout: The space's tensor layout (static).
        values: The stencil; computed from ``dense`` if None.
    """

    layout: Any = None  #: a frozen dataclass: aux_data

    def __init__(self, dense: Any, layout: Any, values: Any = None):
        self.dense = dense
        self.layout = layout
        if values is None:
            values = stencil_values_program(layout)(dense)
        self.values = values

    def apply(self, x: Any, connectivity: Any = None) -> Any:
        """``K x`` (the connectivity is the layout's).

        Args:
            x: ``(n_dofs, 1)``.
            connectivity: Unused.

        Returns:
            ``(n_dofs, 1)``.
        """
        del connectivity
        return stencil_apply(self.layout, self.values, x)


def dense_blocks(blocks: Any) -> Any:
    """The element matrices of a :class:`StencilBlock`, the blocks otherwise.

    Applied to nested tuples and lists of blocks too.

    Args:
        blocks: Blocks, or a nested structure of them.

    Returns:
        The same with every :class:`StencilBlock` replaced by its dense part.
    """
    if isinstance(blocks, StencilBlock):
        return blocks.dense
    if isinstance(blocks, (tuple, list)):
        return type(blocks)(dense_blocks(b) for b in blocks)
    return blocks


__all__ = [
    "StencilBlock",
    "StencilPlan",
    "dense_blocks",
    "stencil_apply",
    "stencil_plan",
    "stencil_values",
    "stencil_values_program",
]
