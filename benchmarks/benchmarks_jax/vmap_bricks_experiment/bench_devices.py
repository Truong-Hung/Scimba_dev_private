"""Do several host devices run a batched matvec in parallel? (XLA_FLAGS set by caller)"""

import os
import sys
import time

if len(sys.argv) > 1:
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={sys.argv[1]}"
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

ndev = len(jax.devices())
c, k, nn = 14016, 24, 18568
rng = np.random.default_rng(0)
blocks = jnp.asarray(rng.standard_normal((c, k, k)))
conn = jnp.asarray(rng.integers(0, nn, (c, 8)).astype(np.int32))


def mv(blocks, conn, x):  # one member, (nn*3,)
    g = x.reshape(nn, 3)[conn].reshape(c, k)
    loc = (blocks * g[:, None, :]).sum(-1)
    return jnp.zeros((nn, 3)).at[conn.reshape(-1)].add(loc.reshape(-1, 3)).reshape(-1)


def mv_block(blocks, conn, X):  # (B, n) shared blocks, B trailing inside
    Bn = X.shape[0]
    Xt = X.reshape(Bn, nn, 3).transpose(1, 2, 0)
    g = Xt[conn].reshape(c, k, Bn)
    loc = jax.lax.dot_general(blocks, g, (((2,), (1,)), ((0,), (0,))))
    out = jnp.zeros((nn, 3, Bn)).at[conn.reshape(-1)].add(loc.reshape(c * 8, 3, Bn))
    return out.transpose(2, 0, 1).reshape(Bn, -1)


def best(f, *a):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


def mv_block_chunks(blocks, conn, X, n_chunks=6):
    """Independent chunks of cells: can XLA run them concurrently?"""
    Bn = X.shape[0]
    Xt = X.reshape(Bn, nn, 3).transpose(1, 2, 0)
    size = -(-c // n_chunks)
    outs = []
    for a in range(0, c, size):
        bl, cn = blocks[a : a + size], conn[a : a + size]
        g = Xt[cn].reshape(-1, k, Bn)
        loc = jax.lax.dot_general(bl, g, (((2,), (1,)), ((0,), (0,))))
        outs.append(jnp.zeros((nn, 3, Bn)).at[cn.reshape(-1)].add(loc.reshape(-1, 3, Bn)))
    return sum(outs).transpose(2, 0, 1).reshape(Bn, -1)


for B in (12, 48):
    X = jnp.asarray(rng.standard_normal((B, nn * 3)))
    print("chunks", best(jax.jit(mv_block_chunks), blocks, conn, X))
    X = jnp.asarray(rng.standard_normal((B, nn * 3)))
    loop = jax.jit(lambda b, cn, X: jax.lax.map(lambda x: mv(b, cn, x), X))
    t_loop = best(loop, blocks, conn, X)
    t_blk = best(jax.jit(mv_block), blocks, conn, X)
    line = f"ndev={ndev} B={B}: loop {t_loop:.1f} ms, block 1 dev {t_blk:.1f} ms"
    if ndev > 1:
        mesh = jax.make_mesh((ndev,), ("b",))
        Xs = jax.device_put(X, NamedSharding(mesh, P("b")))
        rep = NamedSharding(mesh, P())
        bs, cs = jax.device_put(blocks, rep), jax.device_put(conn, rep)
        sh = jax.jit(
            jax.shard_map(mv_block, mesh=mesh, in_specs=(P(), P(), P("b")), out_specs=P("b"))
        )
        t_sh = best(sh, bs, cs, Xs)
        shv = jax.jit(
            jax.shard_map(
                lambda b, cn, X: jax.vmap(lambda x: mv(b, cn, x))(X),
                mesh=mesh, in_specs=(P(), P(), P("b")), out_specs=P("b"),
            )
        )
        t_shv = best(shv, bs, cs, Xs)
        line += f", block sharded {t_sh:.1f} ms, classic vmap sharded {t_shv:.1f} ms"
    print(line, flush=True)
