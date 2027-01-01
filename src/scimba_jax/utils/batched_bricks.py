"""Bricks whose ``vmap`` sees what is batched (EXPERIMENTAL, JAX only).

A ``vmap`` of a solve batches every operation the same way, whatever is
shared. These bricks carry a ``custom_vmap`` rule that reads ``in_batched``
and takes the block path when only the vector is batched: one pass over the
shared operator data for the ``B`` members (multi right-hand side).

``element_apply``: gather, local dense matrices, scatter-add, the product of
element matrices (FEM ``_block_apply``), and of any operator of the same form
(cell-block Jacobi, the dense patch inverses of an additive Schwarz sweep).

Differentiation: the primal goes through the ``custom_vmap``; the tangent
through the plain function (``custom_jvp``). ``linear_transpose`` (the
adjoint solve) gets the transposed brick, block path included.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import scimba
from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds

#: Switch for the experiment (``False``: the plain functions everywhere).
ENABLED = True

#: Which path the batched-blocks case takes: "classic" (the vmap of the plain
#: function) or "shared_tables" (gather/scatter in the B-last layout, the
#: products per member). Measured: classic is faster (NOTES of the experiment).
BATCHED_BLOCKS_PATH = "classic"


def _plain(blocks, conn_in, x, conn_out, n_out, out_dim, transposed):
    """One member: ``out[conn_out] += A_e x[conn_in]`` (``A_e^T`` if transposed).

    Transposed, ``x`` is read at ``conn_out`` and written at ``conn_in``.
    """
    read, write = (conn_out, conn_in) if transposed else (conn_in, conn_out)
    g = rows_in_bounds(x, read)  # (c, k_read, *o_read)
    c = g.shape[0]
    k_read = math.prod(g.shape[1:])
    if transposed:
        k_write = blocks.size // (c * k_read)
        flat = blocks.reshape(c, k_read, k_write)
        local = scimba.xp.einsum("erc,er->ec", flat, g.reshape(c, k_read))
    else:
        from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
            cell_products,
        )

        local = cell_products(blocks, g)  # the library's product, unchanged
    out = scimba.xp.zeros((n_out,) + out_dim, dtype=x.dtype)
    return rows_add_in_bounds(out, write.reshape(-1), local.reshape((-1,) + out_dim))


def _block_path(blocks, conn_in, xb, conn_out, n_out, out_dim, transposed, batched):
    """``xb`` is ``(B, n, *o)``; ``blocks`` shared (``batched=False``) or ``(B, ...)``.

    The vector in the B-last layout: a gathered row is ``B`` contiguous
    values; with shared blocks, one small GEMM per cell reads them once.
    """
    import jax

    read, write = (conn_out, conn_in) if transposed else (conn_in, conn_out)
    n_batch = xb.shape[0]
    xt = scimba.xp.moveaxis(xb, 0, -1)  # (n, *o, B)
    g = rows_in_bounds(xt, read)  # (c, k_read, *o, B)
    c = g.shape[0]
    k_read = math.prod(g.shape[1:-1])
    g = g.reshape(c, k_read, n_batch)
    per = blocks[0] if batched else blocks
    k_other = per.size // (c * k_read)
    if not batched:
        if transposed:
            # contracting the rows: a dot_general copies the blocks first
            # (8x slower, measured); a broadcast product and sum does not
            flat = blocks.reshape(c, k_read, k_other)
            local = jax.lax.optimization_barrier(
                (flat[:, :, :, None] * g[:, :, None, :]).sum(1)
            )
        else:
            flat = blocks.reshape(c, k_other, k_read)
            dims = (((2,), (1,)), ((0,), (0,)))
            local = jax.lax.dot_general(flat, g, dims)  # (c, k_write, B)
    else:
        if transposed:
            flat = blocks.reshape(n_batch, c, k_read, k_other)
            dims = (((2,), (1,)), ((1, 0), (0, 2)))
        else:
            flat = blocks.reshape(n_batch, c, k_other, k_read)
            dims = (((3,), (1,)), ((1, 0), (0, 2)))
        local = scimba.xp.moveaxis(jax.lax.dot_general(flat, g, dims), 1, -1)
    out = scimba.xp.zeros((n_out,) + out_dim + (n_batch,), dtype=xb.dtype)
    out = rows_add_in_bounds(
        out, write.reshape(-1), local.reshape((write.size,) + out_dim + (n_batch,))
    )
    return scimba.xp.moveaxis(out, -1, 0)


@functools.lru_cache(maxsize=None)
def _brick(n_out: int, out_dim: tuple, n_in: int, in_dim: tuple, transposed: bool):
    """The ``custom_jvp(custom_vmap(...))`` brick for one shape and direction."""
    import jax
    from jax.custom_batching import custom_vmap

    _register_transpose()

    def plain(blocks, conn_in, x, conn_out):
        return _plain(blocks, conn_in, x, conn_out, n_out, out_dim, transposed)

    batched_fn = custom_vmap(plain)

    def rule(axis_size, in_batched, blocks, conn_in, x, conn_out):
        b_blocks, b_in, b_x, b_out = in_batched
        axes = tuple(0 if b else None for b in in_batched)
        classic = (
            b_in or b_out or not b_x or (b_blocks and BATCHED_BLOCKS_PATH == "classic")
        )
        if classic:
            return jax.vmap(plain, in_axes=axes)(blocks, conn_in, x, conn_out), True
        out = _block_path(
            blocks, conn_in, x, conn_out, n_out, out_dim, transposed, b_blocks
        )
        return out, True

    # what the transpose rule reads: x -> the brick in the other direction
    def transpose_x(blocks, conn_in, conn_out, ct):
        return _brick(n_in, in_dim, n_out, out_dim, not transposed)(
            blocks, conn_in, ct, conn_out
        )

    rule.transpose_x = transpose_x
    batched_fn.def_vmap(rule)

    @jax.custom_jvp
    def brick(blocks, conn_in, x, conn_out):
        return batched_fn(blocks, conn_in, x, conn_out)

    @brick.defjvp
    def brick_jvp(primals, tangents):
        blocks, conn_in, x, conn_out = primals
        d_blocks, _, d_x, _ = tangents
        out = batched_fn(blocks, conn_in, x, conn_out)
        # linear in (blocks, x): the tangent is the brick at d_x plus the
        # plain product at d_blocks (that part, transposed, is the blocks'
        # cotangent: outer products, through the plain function)
        tangent = brick(blocks, conn_in, d_x, conn_out)
        if type(d_blocks).__name__ != "SymbolicZero":
            tangent = tangent + plain(d_blocks, conn_in, x, conn_out)
        return out, tangent

    return brick


def _register_transpose() -> None:
    """Make ``custom_vmap`` linear-transposable (JAX defines no such rule).

    ``linear_transpose`` of an operator built on a brick (the adjoint solve,
    a Schwarz set-up) failed. A brick rule carrying ``transpose_x`` is
    transposed in ``x`` by the brick in the other direction; any other
    ``custom_vmap`` through its plain body (classic speed under a batch).
    EXPERIMENT: a registration in JAX's tables.
    """
    import jax
    from jax._src import core
    from jax._src.custom_batching import custom_vmap_p
    from jax._src.interpreters import ad

    if custom_vmap_p in ad.primitive_transposes:
        return

    def transpose(cts, *args, call, rule, in_tree, out_tree):
        del in_tree, out_tree
        linear = [ad.is_undefined_primal(a) for a in args]
        cts = [ad.instantiate_zeros(ct) for ct in cts]
        brick_t = getattr(getattr(rule, "rule", None), "transpose_x", None)
        if brick_t is not None and len(args) == 4 and linear == [0, 0, 1, 0]:
            blocks, conn_in, _, conn_out = args
            return [None, None, brick_t(blocks, conn_in, conn_out, cts[0]), None]
        body = core.jaxpr_as_fun(call)

        def f(*lin_vals):
            it = iter(lin_vals)
            return body(*[next(it) if lin else a for a, lin in zip(args, linear)])

        examples = [
            jax.ShapeDtypeStruct(a.aval.shape, a.aval.dtype)
            for a, lin in zip(args, linear)
            if lin
        ]
        out = iter(jax.linear_transpose(f, *examples)(cts))
        return [next(out) if lin else None for lin in linear]

    ad.primitive_transposes[custom_vmap_p] = transpose


def element_apply(blocks: Any, conn_in: Any, x: Any, conn_out: Any, n_out: int):
    """``out[conn_out[e]] += blocks[e] @ x[conn_in[e]]`` over the cells ``e``.

    Args:
        blocks: ``(n_cells, *rows, *cols)``; ``cols`` is ``(k_in, *x.shape[1:])``.
        conn_in: ``(n_cells, k_in)`` rows of ``x`` each cell reads.
        x: ``(n_in, *o_in)``.
        conn_out: ``(n_cells, k_out)`` rows of the output each cell writes.
        n_out: Rows of the output.

    Returns:
        ``(n_out, *o_out)``.
    """
    in_dim = tuple(x.shape[1:])
    k_in = conn_in.shape[1] * math.prod(in_dim)
    rows = blocks.size // (blocks.shape[0] * k_in)
    out_dim = (rows // conn_out.shape[1],) if in_dim else ()
    if not ENABLED or scimba.get_backend() != "jax":
        return _plain(blocks, conn_in, x, conn_out, int(n_out), out_dim, False)
    brick = _brick(int(n_out), out_dim, int(x.shape[0]), in_dim, False)
    return brick(blocks, conn_in, x, conn_out)
