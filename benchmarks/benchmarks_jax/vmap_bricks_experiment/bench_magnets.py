"""Case B (mixed): magnets_and_poles, operator per member, nominal MG shared.

Options: --BRICKS=1|0 --BB_PATH=classic|shared_tables --MODE=both|loop|vmap --REP=3
argv[1]: B list.
"""

import copy
import os
import sys
import time

for _a in list(sys.argv):
    if _a.startswith("--") and "=" in _a:
        _k, _v = _a[2:].split("=", 1)
        os.environ[_k] = _v
        sys.argv.remove(_a)

import numpy as np

import scimba
from scimba_jax.utils import batched_bricks

batched_bricks.ENABLED = os.environ.get("BRICKS", "1") == "1"
batched_bricks.BATCHED_BLOCKS_PATH = os.environ.get("BB_PATH", "classic")
print("bricks", batched_bricks.ENABLED, batched_bricks.BATCHED_BLOCKS_PATH)
B_LIST = [int(b) for b in sys.argv[1].split(",")] if len(sys.argv) > 1 else [4]
REP = int(os.environ.get("REP", "3"))
MODE = os.environ.get("MODE", "both")

SRC = (
    "/Users/franck/Desktop/projets/Gitlab_SciML/scimba/.claude/worktrees/"
    "agent-a7b3611679349f9df/examples/examples_jax/fem/solve/classical_approach/"
    "free_boundary/magnets_and_poles.py"
)
code = open(SRC).read().split("# %% b) One problem")[0]
g = {"__name__": "magnets", "__file__": SRC}
exec(compile(code, SRC, "exec"), g)
domain, build_model, EllipticFEscheme = g["domain"], g["build_model"], g["EllipticFEscheme"]
LinearKrylov = g["LinearKrylov"]
t0 = time.perf_counter()
multigrid = domain.multigrid()
scheme, condition = domain.finest, domain.condition
print(f"MG setup {time.perf_counter() - t0:.1f}s, fine dofs {scheme.variables.dofsl.size}")


def solver(mg):
    return LinearKrylov(tol=1e-12, cg_solver="lax", preconditioner=mg, max_iter_linear=200)


def member(scheme, bc, mu):
    seen = copy.copy(scheme)
    seen.pde = build_model(condition, bc, mu)
    return seen


@scimba.jit
def one(scheme, mg, bc, mu):
    return EllipticFEscheme.solve_pure(member(scheme, bc, mu), solver=solver(mg))


@scimba.jit
def batch(scheme, mg, bcs, mus):
    return scimba.vmap(
        lambda bc, mu: EllipticFEscheme.solve_pure(member(scheme, bc, mu), solver=solver(mg))
    )(bcs, mus)


def best(fn):
    ts = []
    for _ in range(REP):
        t = time.perf_counter()
        scimba.block_until_ready(fn())
        ts.append(time.perf_counter() - t)
    return min(ts)


rng = np.random.default_rng(0)
for B in B_LIST:
    bcs = scimba.xp.asarray(rng.uniform(0.4, 1.04, size=(B, 7)))
    mus = scimba.xp.asarray(rng.uniform(1.005, 1.05, size=(B, 7)))
    line = f"B={B}:"
    if MODE in ("both", "loop"):
        n_c = scimba.count_compilations(
            lambda: scimba.block_until_ready(one(scheme, multigrid, bcs[0], mus[0]))
        )
        outs = [one(scheme, multigrid, bcs[b], mus[b]) for b in range(B)]
        t_l = best(lambda: [one(scheme, multigrid, bcs[b], mus[b]) for b in range(B)])
        line += f" loop {t_l:.3f}s ({t_l / B * 1e3:.1f} ms/solve, compil {n_c})"
    if MODE in ("both", "vmap"):
        n_b = scimba.count_compilations(
            lambda: scimba.block_until_ready(batch(scheme, multigrid, bcs, mus))
        )
        t_b = best(lambda: batch(scheme, multigrid, bcs, mus))
        d, rep = batch(scheme, multigrid, bcs, mus)
        line += (
            f"  vmap {t_b:.3f}s ({t_b / B * 1e3:.1f} ms/solve, compil {n_b}) "
            f"its {np.asarray(rep.n_linear).tolist()[:6]}"
        )
    if MODE == "both":
        ref = np.stack([np.asarray(o[0]).ravel() for o in outs])
        err = np.abs(np.asarray(d).reshape(B, -1) - ref).max() / np.abs(ref).max()
        line += f"  speedup {t_l / t_b:.2f}x relerr {err:.1e} its loop {[int(o[1].n_linear) for o in outs][:6]}"
    print(line, flush=True)
