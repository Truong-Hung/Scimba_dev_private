"""Learned basis: blocks path (jacrev over cell dofs, basis inside) vs static with B recomputed."""
import sys, time; sys.path.insert(0, __import__('os').path.dirname(__file__))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jetprobe import jet_probe

d = 2
def mlp_init(key, sizes):
    ks = jax.random.split(key, len(sizes))
    return [(jax.random.normal(k, (a, b)) / jnp.sqrt(a), jnp.zeros(b)) for k, a, b in zip(ks, sizes[:-1], sizes[1:])]
def mlp(params, x):
    for W, b in params[:-1]: x = jnp.tanh(x @ W + b)
    W, b = params[-1]; return x @ W + b

# weak form written on functions of x (as a user writes it): NLElliptic-like
def form(u, v, x):
    gu, gv = jax.grad(u)(x), jax.grad(v)(x)
    return (1 + u(x) ** 2) * (1 + x[0] ** 2) * gu @ gv + (jnp.array([1.0, 0.5]) @ gu) * v(x) + 2.0 * u(x) * v(x)

def blocks_path(theta, xq, wq, dofs):
    """Today's 'blocks': per cell, rows(dofs) = d/dc of sum_q w I(u_dofs, v_c), then jacrev over dofs."""
    def cell(xc, dc):
        def rows(dc):
            def integral(c):
                def at(x, w):
                    u = lambda y: mlp(theta, y) @ dc
                    v = lambda y: mlp(theta, y) @ c
                    return w * form(u, v, x)
                return jnp.sum(jax.vmap(at)(xc, wq))
            return jax.jacfwd(integral)(jnp.zeros(dc.shape))
        return jax.jacrev(rows)(dc)
    return jax.vmap(cell)(xq, dofs)

def static_path(theta, xq, wq, dofs):
    """Static with a learned basis: B recomputed (values + gradients), N and D once per point, Bt D B."""
    nc, nqr, _ = xq.shape
    X = xq.reshape(-1, d)
    phi = jax.vmap(lambda x: mlp(theta, x))(X)                       # (P, k)
    dphi = jax.vmap(lambda x: jax.jacfwd(lambda y: mlp(theta, y))(x))(X)   # (P, k, d)
    B = jnp.concatenate([phi[:, None, :], jnp.swapaxes(dphi, 1, 2)], axis=1)  # (P, 1+d, k)
    dofsP = jnp.repeat(dofs, nqr, axis=0)
    jet = jnp.einsum("pmk,pk->pm", B, dofsP)                          # (P, 1+d)
    def N(x, j):
        I = lambda tj: form(lambda y: jet_probe(y, j[0], j[1:]), lambda y: jet_probe(y, tj[0], tj[1:]), x)
        return jax.grad(I)(jnp.zeros(1 + d))
    D = jax.vmap(jax.jacfwd(N, argnums=1))(X, jet)                     # (P, 1+d, 1+d)
    W = jnp.tile(wq, nc)
    K = jnp.einsum("pai,pab,pbj->pij", B, D * W[:, None, None], B)
    return K.reshape(nc, nqr, *K.shape[1:]).sum(1)

def bench(f, *a, rep=10):
    jax.block_until_ready(f(*a)); t = time.perf_counter()
    for _ in range(rep): jax.block_until_ready(f(*a))
    return (time.perf_counter() - t) / rep * 1e3

key = jax.random.PRNGKey(0)
for k, nqr, width, nc in [(9, 9, 32, 4000), (9, 9, 64, 4000), (16, 16, 32, 2000), (25, 25, 32, 1000)]:
    theta = mlp_init(key, [d, width, width, k])
    xq = jax.random.uniform(key, (nc, nqr, d)); wq = jnp.full(nqr, 1.0 / nqr)
    dofs = jax.random.normal(key, (nc, k))
    fb, fs = jax.jit(blocks_path), jax.jit(static_path)
    Kb, Ks = fb(theta, xq, wq, dofs), fs(theta, xq, wq, dofs)
    err = float(jnp.max(jnp.abs(Kb - Ks)) / jnp.max(jnp.abs(Kb)))
    tb, ts = bench(fb, theta, xq, wq, dofs), bench(fs, theta, xq, wq, dofs)
    # and with the gradient w.r.t. theta of a scalar of the blocks (training through the operator)
    gb = jax.jit(jax.grad(lambda th: jnp.sum(blocks_path(th, xq, wq, dofs) ** 2)))
    gs = jax.jit(jax.grad(lambda th: jnp.sum(static_path(th, xq, wq, dofs) ** 2)))
    tgb, tgs = bench(gb, theta), bench(gs, theta)
    print(f"k={k:2d} nq/cell={nqr:2d} net width={width:2d} cells={nc}: blocks {tb:7.1f} ms, static {ts:6.1f} ms (x{tb/ts:4.1f}) | "
          f"with grad theta: blocks {tgb:7.1f}, static {tgs:6.1f} (x{tgb/tgs:4.1f}) | rel diff {err:.0e}")
