"""DG multi-space (two advection-diffusion unknowns, 2D): general vs fast assembly.

The fast assembly covers the volume terms and, since 2026-10-03, the interior faces.

Usage: python bench_dg_multispace.py N   (from the repository root)
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "tests")
sys.path.insert(0, ".")

from test_jax.linear_approximation import (  # noqa: E402
    test_multi_space_block_linearization as T,
)

N = int(sys.argv[1])


def bench(fn, *a, rep=5):
    fn = jax.jit(fn)
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


for orders in ((1, 1), (1, 2), (2, 2)):
    out = []
    timings = {}
    for assembly in ("general", "auto"):
        scheme = T._dg_system(orders, N, "blocks")
        if assembly == "general":
            scheme._assembly = "general"
        cls = type(scheme)
        n = int(sum(v.dofsl.size for v in scheme.variables_list))
        d = 0.1 + 0.0 * jax.numpy.zeros(n)
        jax.clear_caches()
        timings[assembly] = (
            bench(cls.element_matrices_and_residual, scheme, d),
            bench(cls._assembly_scheme_pure, scheme, d),
        )
    (bg, rg), (bf, rf) = timings["general"], timings["auto"]
    print(
        f"Q{orders[0]}+Q{orders[1]} {N}^2 | blocks+res {bg[1]:6.1f} -> {bf[1]:5.1f} ms "
        f"(x{bg[1] / bf[1]:4.1f}) | residual {rg[1]:6.1f} -> {rf[1]:5.1f} ms (x{rg[1] / rf[1]:4.1f})",
        flush=True,
    )
