"""Transposed per-cell GEMM layouts: which one avoids copying the blocks?"""

import time

import jax
import jax.numpy as jnp
import numpy as np

c, k, B = 14016, 24, 16
rng = np.random.default_rng(0)
A = jnp.asarray(rng.standard_normal((c, k, k)))
G = jnp.asarray(rng.standard_normal((c, k, B)))


def best(f, *a):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(7):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


fns = {
    "A g      (c,k,k)x(c,k,B) contract 2": lambda A, G: jax.lax.dot_general(A, G, (((2,), (1,)), ((0,), (0,)))),
    "A^T g    contract 1": lambda A, G: jax.lax.dot_general(A, G, (((1,), (1,)), ((0,), (0,)))),
    "g^T A -> (c,B,k) then T": lambda A, G: jnp.moveaxis(jax.lax.dot_general(G, A, (((1,), (1,)), ((0,), (0,)))), 1, 2),
    "broadcast sum over rows": lambda A, G: (A[:, :, :, None] * G[:, :, None, :]).sum(1),
}
for name, f in fns.items():
    print(f"{name:40s} {best(jax.jit(f), A, G):.2f} ms")
