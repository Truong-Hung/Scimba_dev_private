"""The transposed brick: correct, and on the block path under vmap?"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import scimba
from octet_setup import EllipticFEscheme, batched_bricks, build

scheme, mg, basis6, tol = build()
d0 = scheme._initial_dofs()
_, op = EllipticFEscheme._linearize_scheme(scheme, d0)
n = d0.size
rng = np.random.default_rng(0)
V = jnp.asarray(rng.standard_normal((16, n)))
U = jnp.asarray(rng.standard_normal((16, n)))


def best(f, *a):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


fwd = jax.jit(lambda op, V: jax.vmap(op)(V))
tr = jax.jit(lambda op, V: jax.vmap(lambda v: jax.linear_transpose(op, v)(v)[0])(V))
vjp = jax.jit(lambda op, V: jax.vmap(lambda v: jax.vjp(op, v)[1](v)[0])(V))
print(f"vmap A v: {best(fwd, op, V):.2f} ms, vmap A^T v (linear_transpose): {best(tr, op, V):.2f} ms, vmap vjp: {best(vjp, op, V):.2f} ms")
# <U, A V> = <A^T U, V>
lhs = jnp.sum(U * fwd(op, V))
rhs = jnp.sum(tr(op, U) * V)
print("adjoint identity rel err", float(abs(lhs - rhs) / abs(lhs)))
