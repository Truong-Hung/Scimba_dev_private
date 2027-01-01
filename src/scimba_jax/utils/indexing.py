"""Gathers and scatters of rows with indices known to be in bounds.

``x[idx]`` and ``x.at[idx].add(v)`` wrap negative indices: a compare, a select
and an add per index array in every program that indexes, which grows the
compiled multigrid cycle with each level and each sweep colour (solvers NOTES,
"Fused local residuals"; Schwarz NOTES, "Compile of the cycle"). Same values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba


def in_bounds(idx: Any) -> bool:
    """Whether ``idx`` may skip the wrap of negative indices (a JAX run).

    A JAX run, and a host table without a negative entry (a traced table is
    the caller's).

    Args:
        idx: The indices.

    Returns:
        Whether the bare gather or scatter applies.
    """
    if scimba.get_backend() != "jax":
        return False
    return not isinstance(idx, np.ndarray) or idx.size == 0 or int(idx.min()) >= 0


def rows_in_bounds(x: Any, idx: Any) -> Any:
    """``x[idx]`` (rows of ``x``) without the wrap of negative indices.

    Args:
        x: ``(n, ...)``.
        idx: Integer indices into the first axis, any shape.

    Returns:
        ``idx.shape + x.shape[1:]``.
    """
    if not in_bounds(idx):
        return x[idx]
    lax = scimba.lax
    idx = scimba.xp.asarray(idx)
    trailing = tuple(x.shape[1:])
    return lax.gather(
        x,
        idx[..., None],
        lax.GatherDimensionNumbers(
            offset_dims=tuple(range(idx.ndim, idx.ndim + len(trailing))),
            collapsed_slice_dims=(0,),
            start_index_map=(0,),
        ),
        (1, *trailing),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def rows_add_in_bounds(out: Any, idx: Any, values: Any) -> Any:
    """``out.at[idx].add(values)`` (rows) without the wrap of negative indices.

    Args:
        out: ``(n, ...)``.
        idx: Integer indices into the first axis, any shape.
        values: ``idx.shape + out.shape[1:]``.

    Returns:
        ``out`` with ``values`` added at ``idx``.
    """
    if not in_bounds(idx):
        return scimba.at(out)[idx].add(values)
    lax = scimba.lax
    idx = scimba.xp.asarray(idx)
    trailing = tuple(out.shape[1:])
    return lax.scatter_add(
        out,
        idx[..., None],
        values.astype(out.dtype),  # as ``.at[].add``: the operand's dtype
        lax.ScatterDimensionNumbers(
            update_window_dims=tuple(range(idx.ndim, idx.ndim + len(trailing))),
            inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,),
        ),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )
