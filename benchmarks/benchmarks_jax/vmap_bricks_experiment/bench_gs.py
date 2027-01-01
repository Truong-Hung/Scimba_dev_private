"""Gather / scatter in the B-last layout, octet tables: where the block matvec goes."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from octet_setup import EllipticFEscheme, build
from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds

scheme, mg, basis6, tol = build()
d0 = scheme._initial_dofs()
_, op = EllipticFEscheme._linearize_scheme(scheme, d0)
conn = scheme.variables_list[0].connectivity
nn, comp = d0.shape
c = conn.shape[0]
blocks = op.blocks.reshape(c, 24, 24)
perm = jnp.asarray(np.argsort(np.asarray(conn).reshape(-1), kind="stable").astype(np.int32))
sorted_rows = conn.reshape(-1)[perm]
rng = np.random.default_rng(0)


def best(f, *a):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(7):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


for B in (1, 16, 64):
    X = jnp.asarray(rng.standard_normal((nn, comp, B)))
    L = jnp.asarray(rng.standard_normal((c * 8, comp, B)))
    G = jnp.asarray(rng.standard_normal((c, 24, B)))
    t_g = best(jax.jit(lambda X: rows_in_bounds(X, conn)), X)
    t_d = best(jax.jit(lambda G: jax.lax.dot_general(blocks, G, (((2,), (1,)), ((0,), (0,))))), G)
    t_s = best(jax.jit(lambda L: rows_add_in_bounds(jnp.zeros((nn, comp, B)), conn.reshape(-1), L)), L)
    t_ss = best(
        jax.jit(
            lambda L: jax.ops.segment_sum(L[perm], sorted_rows, num_segments=nn, indices_are_sorted=True)
        ),
        L,
    )
    print(
        f"B={B:>3}: gather {t_g:.2f}  gemm {t_d:.2f}  scatter-add {t_s:.2f}  "
        f"sorted segment_sum {t_ss:.2f} ms   (per member: {(t_g + t_d + t_s) / B:.3f} ms)",
        flush=True,
    )
