"""element_apply with per-member blocks (case B brick), octet sizes: loop / classic / shared tables."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from octet_setup import EllipticFEscheme, batched_bricks, build
from scimba_jax.utils.batched_bricks import _block_path, _plain

scheme, mg, basis6, tol = build()
d0 = scheme._initial_dofs()
_, op = EllipticFEscheme._linearize_scheme(scheme, d0)
conn = scheme.variables_list[0].connectivity
nn, comp = d0.shape
rng = np.random.default_rng(0)


def best(f, *a):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


def one(bl, x):
    return _plain(bl, conn, x, conn, nn, (comp,), False)


for B in (4, 16):
    scale = jnp.asarray(rng.uniform(0.5, 1.5, (B, 1, 1, 1, 1, 1)))
    BL = op.blocks[None] * scale  # (B, c, 8, 3, 8, 3), per member
    X = jnp.asarray(rng.standard_normal((B, nn, comp)))
    loop = jax.jit(lambda BL, X: jax.lax.map(lambda a: one(*a), (BL, X)))
    classic = jax.jit(lambda BL, X: jax.vmap(one)(BL, X))
    shared = jax.jit(lambda BL, X: _block_path(BL, conn, X, conn, nn, (comp,), False, True))
    # the low-rank case: shared reference blocks, a per-member per-cell scale
    cell_scale = jnp.asarray(rng.uniform(0.5, 1.5, (B, conn.shape[0])))

    from scimba_jax.utils.indexing import rows_add_in_bounds, rows_in_bounds

    c = conn.shape[0]
    flat = op.blocks.reshape(c, 24, 24)

    @jax.jit
    def scaled(S, X):  # blocks_b[e] = S[b, e] * K[e]: K read once
        xt = jnp.moveaxis(X, 0, -1)
        g = rows_in_bounds(xt, conn).reshape(c, 24, X.shape[0])
        loc = jax.lax.dot_general(flat, g, (((2,), (1,)), ((0,), (0,)))) * S.T[:, None, :]
        out = jnp.zeros((nn, comp, X.shape[0]))
        out = rows_add_in_bounds(out, conn.reshape(-1), loc.reshape(c * 8, comp, -1))
        return jnp.moveaxis(out, -1, 0)

    BLs = op.blocks[None] * cell_scale[:, :, None, None, None, None]
    tsc_loop = best(loop, BLs, X)
    tsc = best(scaled, cell_scale, X)
    errs = float(jnp.abs(scaled(cell_scale, X) - loop(BLs, X)).max() / jnp.abs(loop(BLs, X)).max())
    print(f"B={B}: per-cell scaled blocks: loop {tsc_loop:.2f} ms, classic {best(classic, BLs, X):.2f} ms, low-rank brick {tsc:.2f} ms (x{tsc_loop / tsc:.1f}) err {errs:.0e}")
    tl, tc, ts = best(loop, BL, X), best(classic, BL, X), best(shared, BL, X)
    ref = loop(BL, X)
    err = float(jnp.abs(shared(BL, X) - ref).max() / jnp.abs(ref).max())
    print(
        f"B={B}: loop {tl:.2f} ms  classic vmap {tc:.2f} ms (x{tl / tc:.1f})  "
        f"shared tables {ts:.2f} ms (x{tl / ts:.1f}) err {err:.0e}",
        flush=True,
    )
