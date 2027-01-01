"""Case A: cost of the linearisation (blocks + residual) per solve, and its vmap."""

import time

import jax
import numpy as np

import scimba
from octet_setup import EllipticFEscheme, build, cell_problem, strains_batch

scheme, mg, basis6, tol = build()
d0 = scheme._initial_dofs()


def best(fn, rep=5):
    scimba.block_until_ready(fn())
    ts = []
    for _ in range(rep):
        t = time.perf_counter()
        scimba.block_until_ready(fn())
        ts.append(time.perf_counter() - t)
    return min(ts)


lin = jax.jit(lambda sc, s: EllipticFEscheme._linearize_scheme(cell_problem(sc, s), d0)[0])
lin_full = jax.jit(
    lambda sc, s: jax.tree_util.tree_leaves(
        EllipticFEscheme._linearize_scheme(cell_problem(sc, s), d0)
    )
)
S = strains_batch(basis6, 16)
print(f"linearise (blocks+residual) one member: {best(lambda: lin_full(scheme, S[0])) * 1e3:.1f} ms")
vm = jax.jit(lambda sc, S: jax.vmap(lambda s: EllipticFEscheme._linearize_scheme(cell_problem(sc, s), d0)[0])(S))
print(f"residual only, vmap B=16: {best(lambda: vm(scheme, S)) * 1e3:.1f} ms")
loop = jax.jit(lambda sc, S: jax.lax.map(lambda s: lin(sc, s), S))
print(f"residual only, loop B=16: {best(lambda: loop(scheme, S)) * 1e3:.1f} ms")
