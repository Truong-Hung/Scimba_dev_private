"""One fresh scheme, one solve, in a fresh process: what a simple case pays in all.

Usage: python fresh_solve.py general|fast DIM ORDER N MODEL
Construction, preparation, compilation and the solve are all timed, as a user
running a script once would see them.
"""

import sys
import time

T0 = time.perf_counter()

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

VARIANT, DIM, ORDER, N, MODEL = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]
sys.argv = ["bench_nd.py", str(DIM), str(ORDER), str(N)]
src = open("notes/runs/static_space_2026-10-02/bench_nd.py").read()
exec(src[: src.index("DIM = int(sys.argv[1])\nORDER")])

T_IMPORT = time.perf_counter() - T0
model, out_dim = models()[MODEL]
t0 = time.perf_counter()
g, f = pair(ORDER, N, "uniform", model, out_dim)
scheme = g if VARIANT == "general" else f
dofs, rep = type(scheme).solve_pure(scheme, None, tol=1e-8)
jax.block_until_ready(dofs)
total = time.perf_counter() - t0
print(
    f"{VARIANT:7s} {DIM}D Q{ORDER} {N}^{DIM} {MODEL:9s} dofs {dofs.size:6d} | "
    f"build+solve {total:5.2f} s (imports {T_IMPORT:4.1f} s) | it {int(rep.n_linear)}",
    flush=True,
)
