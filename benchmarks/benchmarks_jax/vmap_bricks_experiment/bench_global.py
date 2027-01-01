"""Case A: composed bricks (solve_pure_batch) vs a global block solve (reference)."""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import scimba
from global_block_solve import block_pcg, mg_cycle, trailing_matvec
from octet_setup import EllipticFEscheme, build, cell_problem, solver, strains_batch

B_LIST = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [4, 16]
REP = 2
scheme, mg, basis6, tol = build()
d0 = scheme._initial_dofs()
n_nodes, comp = d0.shape
_, op = EllipticFEscheme._linearize_scheme(scheme, d0)
assembly = EllipticFEscheme._make_assembly_fn()


@jax.jit
def loads_of(scheme, strains):
    return jax.vmap(lambda s: assembly(cell_problem(scheme, s), d0).reshape(-1))(strains)


@jax.jit
def global_solve(op, mg, F):
    A = trailing_matvec(op.blocks, op.scheme.variables_list[0].connectivity, n_nodes, comp)
    M = mg_cycle(mg, A)
    X, its, res = block_pcg(A, M, -F.T, tol, 1000)
    return X.T, its


@scimba.jit
def batch(scheme, mg, strains):
    return EllipticFEscheme.solve_pure_batch(
        cell_problem, scheme, strains, solver=solver(mg, tol)
    )


def best(fn):
    ts = []
    for _ in range(REP):
        t = time.perf_counter()
        scimba.block_until_ready(fn())
        ts.append(time.perf_counter() - t)
    return min(ts)


for B in B_LIST:
    S = strains_batch(basis6, B)
    F = loads_of(scheme, S)
    n_g = scimba.count_compilations(lambda: scimba.block_until_ready(global_solve(op, mg, F)))
    t_g = best(lambda: global_solve(op, mg, F))
    t_b = best(lambda: batch(scheme, mg, S))
    Xg, its_g = global_solve(op, mg, F)
    Xb, rep = batch(scheme, mg, S)
    err = np.abs(np.asarray(Xg) - np.asarray(Xb).reshape(B, -1)).max() / np.abs(np.asarray(Xb)).max()
    print(
        f"B={B}: composed bricks (solve_pure_batch) {t_b:.3f}s   global block {t_g:.3f}s "
        f"(compil {n_g})  ratio {t_b / t_g:.2f}  diff {err:.1e}  its global "
        f"{np.asarray(its_g).tolist()[:8]} batch {np.asarray(rep.n_linear).tolist()[:8]}",
        flush=True,
    )
