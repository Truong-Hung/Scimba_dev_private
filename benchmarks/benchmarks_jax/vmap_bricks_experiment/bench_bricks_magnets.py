"""Case B bricks (magnets): linearisation, fine matvec (per-member blocks), MG cycle.

Each brick: jitted loop (lax.map) / classic vmap; --BRICKS=0|1 switches the brick.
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

import jax
import jax.numpy as jnp
import numpy as np

import scimba
from scimba_jax.utils import batched_bricks

batched_bricks.ENABLED = os.environ.get("BRICKS", "1") == "1"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
SRC = (
    "/Users/franck/Desktop/projets/Gitlab_SciML/scimba/.claude/worktrees/"
    "agent-a7b3611679349f9df/examples/examples_jax/fem/solve/classical_approach/"
    "free_boundary/magnets_and_poles.py"
)
code = open(SRC).read().split("# %% b) One problem")[0]
g = {"__name__": "magnets", "__file__": SRC}
exec(compile(code, SRC, "exec"), g)
domain, build_model, EFS = g["domain"], g["build_model"], g["EllipticFEscheme"]
mg = copy.copy(domain.multigrid())
mg.shared_in_batch = True
scheme, condition = domain.finest, domain.condition
d0 = scheme._initial_dofs()
n = d0.size
rng = np.random.default_rng(0)
bcs = jnp.asarray(rng.uniform(0.4, 1.04, size=(B, 7)))
mus = jnp.asarray(rng.uniform(1.005, 1.05, size=(B, 7)))
V = jnp.asarray(rng.standard_normal((B, n)))
print("bricks", batched_bricks.ENABLED, "n", n, "B", B)


def member(bc, mu):
    seen = copy.copy(scheme)
    seen.pde = build_model(condition, bc, mu)
    return seen


def timeit(fn, *a):
    scimba.block_until_ready(fn(*a))
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        scimba.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


def compare(name, single):
    loop = jax.jit(lambda bc, mu, V: jax.lax.map(lambda a: single(*a), (bc, mu, V)))
    vm = jax.jit(lambda bc, mu, V: jax.vmap(single)(bc, mu, V))
    tl, tv = timeit(loop, bcs, mus, V), timeit(vm, bcs, mus, V)
    print(f"{name:>22}: loop {tl:8.2f} ms  vmap {tv:8.2f} ms (x{tl / tv:.1f})", flush=True)


def lin(bc, mu, v):
    r, op = EFS._linearize_scheme(member(bc, mu), d0)
    return r.reshape(-1)[:1] + jax.tree_util.tree_leaves(op.blocks)[0].reshape(-1)[:1]


def matvec(bc, mu, v):
    _, op = EFS._linearize_scheme(member(bc, mu), d0)
    return op(v)


def matvec_shared(bc, mu, v):  # nominal operator (unbatched) applied to v
    _, op = EFS._linearize_scheme(scheme, d0)
    return op(v)


def cycle_own(bc, mu, v):
    _, op = EFS._linearize_scheme(member(bc, mu), d0)
    return mg.build(operator=op)(v)


def cycle_nominal(bc, mu, v):
    _, op = EFS._linearize_scheme(scheme, d0)
    return mg.build(operator=op)(v)


compare("linearise", lin)
compare("lin+matvec (own op)", matvec)
compare("lin+matvec (shared)", matvec_shared)
compare("lin+cycle (own op)", cycle_own)
compare("lin+cycle (shared)", cycle_nominal)
