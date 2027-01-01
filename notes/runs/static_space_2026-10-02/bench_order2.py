"""Order-2 jets and post-processed unknowns: general vs fast assembly, 2D.

Usage: python bench_order2.py ORDER N   (from the repository root)
Cases from test_fast_assembly.py: a form reading the Laplacian of u, and the
Laplacian of Op(u) with Op(u) = u**2 (order 1) or du/dx (order 2).
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import test_fast_assembly as T  # noqa: E402
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)

ORDER, N = int(sys.argv[1]), int(sys.argv[2])


def bench(fn, *a, rep=5):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


for case, (make_model, op, _) in T.ORDER_CASES.items():
    for mesh_kind in ("uniform", "stretched"):
        general, fast = T.ORDER_MESHES[mesh_kind](
            ORDER, N, make_model(), 1, post_processing=None if op is None else op()
        )
        d = 0.3 + 0.0 * general.variables.dofsl
        out = []
        for what, fn in (
            ("blocks+res", EllipticFEscheme.element_matrices_and_residual),
            ("residual", EllipticFEscheme._assembly_scheme_pure),
        ):
            jax.clear_caches()
            cg, tg = bench(jax.jit(fn), general, d)
            cf, tf = bench(jax.jit(fn), fast, d)
            out.append(f"{what} {tg:7.1f} -> {tf:6.1f} ms (x{tg / tf:4.1f})")
        print(
            f"{case:15s} Q{ORDER} {N}^2 {mesh_kind:9s} order {fast._jet_order} | "
            + " | ".join(out),
            flush=True,
        )
