"""DG (SIPG Laplacian, 2D) assembly: general vs fast volume terms.

Usage: python bench_dg.py ORDER N   (from the repository root)
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import test_dg_block_linearization as T  # noqa: E402
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (  # noqa: E402
    EllipticDGscheme as C,
)

ORDER, N = int(sys.argv[1]), int(sys.argv[2])


def bench(fn, *a, rep=5):
    fn = jax.jit(fn)
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


for taylor in (False, True):
    g = T._scheme(2, ORDER, N, T._laplacian(2), taylor=taylor, assembly="general")
    f = T._scheme(2, ORDER, N, T._laplacian(2), taylor=taylor)
    d = 0.1 + 0.0 * g.variables.dofsl
    out = []
    for what, fn in (
        ("blocks+res", C.element_matrices_and_residual),
        ("residual", C._assembly_scheme_pure),
    ):
        jax.clear_caches()
        cg, tg = bench(fn, g, d)
        cf, tf = bench(fn, f, d)
        out.append(f"{what} {tg:6.1f} -> {tf:5.1f} ms (x{tg / tf:4.1f}; 1st {cg:4.2f} -> {cf:4.2f} s)")
    print(f"{'Taylor' if taylor else 'Lagrange':8s} Q{ORDER} {N}^2 | " + " | ".join(out), flush=True)
