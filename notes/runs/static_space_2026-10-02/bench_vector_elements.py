"""RT / Nedelec assembly, general vs fast (dense fallback or plan), 2D.

Usage: python bench_vector_elements.py N   (from the repository root)
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import (  # noqa: E402
    test_fast_assembly as T,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)

N = int(sys.argv[1])



def _plan_kind(fast):
    """Which plan the scheme runs, under the old (split) or unified engine."""
    plan = getattr(fast, "_fast_plan", None)
    if plan is not None:
        return plan[0].layouts[0].kind
    if getattr(fast, "_vector_refs", None) is not None:
        return "vector"
    return "nodal" if getattr(fast, "_block_plan", None) else "dense"

def bench(f, *a, rep=5):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


real_mesh = T.Mesh


def mesh_n(**kw):
    kw["n_cells"] = (N, N)
    return real_mesh(**kw)


T.Mesh = mesh_n
for family, order in (("RT", 0), ("RT", 1), ("Nedelec", 0), ("Nedelec", 1)):
    for mesh_kind in ("uniform", "stretched"):
        general, fast = T._vector_pair(family, order, mesh_kind)
        d = 0.1 + general.variables.dofsl
        out = []
        for what, fn in (
            ("blocks+res", EllipticFEscheme.element_matrices_and_residual),
            ("residual", EllipticFEscheme._assembly_scheme_pure),
        ):
            cg, tg = bench(jax.jit(fn), general, d)
            cf, tf = bench(jax.jit(fn), fast, d)
            out.append(
                f"{what} {tg:7.1f} -> {tf:6.1f} ms (x{tg / tf:4.1f}; 1st {cg:4.2f} -> {cf:4.2f} s)"
            )
        print(
            f"{family:7s} order {order} {N}^2 {mesh_kind:9s} {d.size:6d} dofs "
            f"plan={_plan_kind(fast)} | " + " | ".join(out),
            flush=True,
        )
