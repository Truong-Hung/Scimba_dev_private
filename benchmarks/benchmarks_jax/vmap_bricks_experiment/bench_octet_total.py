"""Case A totals: jitted loop vs solve_pure_batch, B given in argv.

Options: --MODE=both|loop|vmap  --REP=3  --BRICKS=1|0
"""

import os
import sys
import time

import numpy as np

import scimba
from octet_setup import EllipticFEscheme, build, cell_problem, solver, strains_batch

B_LIST = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [4]
REP = int(os.environ.get("REP", "3"))
MODE = os.environ.get("MODE", "both")
scheme, mg, basis6, tol = build()


@scimba.jit
def one(scheme, mg, strain):
    return EllipticFEscheme.solve_pure(cell_problem(scheme, strain), solver=solver(mg, tol))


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
    line = f"B={B}:"
    if MODE in ("both", "loop"):
        n_c = scimba.count_compilations(
            lambda: scimba.block_until_ready(one(scheme, mg, S[0]))
        )
        loop_out = [one(scheme, mg, S[b]) for b in range(B)]
        t_loop = best(lambda: [one(scheme, mg, S[b]) for b in range(B)])
        line += f" loop {t_loop:.3f}s ({t_loop / B * 1e3:.1f} ms/solve, compil {n_c})"
    if MODE in ("both", "vmap"):
        n_b = scimba.count_compilations(
            lambda: scimba.block_until_ready(batch(scheme, mg, S))
        )
        t_batch = best(lambda: batch(scheme, mg, S))
        d, rep = batch(scheme, mg, S)
        line += (
            f"  vmap {t_batch:.3f}s ({t_batch / B * 1e3:.1f} ms/solve, compil {n_b})"
            f" its {np.asarray(rep.n_linear).tolist()[:8]}"
        )
    if MODE == "both":
        ref = np.stack([np.asarray(o[0]).ravel() for o in loop_out])
        err = np.abs(np.asarray(d).reshape(B, -1) - ref).max() / np.abs(ref).max()
        its_loop = [int(o[1].n_linear) for o in loop_out]
        line += f"  speedup {t_loop / t_batch:.2f}x relerr {err:.1e} its loop {its_loop[:8]}"
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    print(line + f"  maxrss {rss:.2f} GB", flush=True)
