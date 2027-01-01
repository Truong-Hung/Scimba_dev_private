"""Multi-space (Taylor-Hood) assembly: general vs fast, at realistic sizes.

Usage: python bench_multispace.py N   (from the repository root)
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, ".")

from tests.test_jax.linear_approximation import (  # noqa: E402
    test_fast_assembly_multi_space as T,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_multi_space import (  # noqa: E402,E501
    EllipticFEschemeMultipleSpaces as G,
)

N = int(sys.argv[1])


def bench(f, *a, rep=5):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - t0) / rep * 1e3


for case in ("Stokes TH", "Navier-Stokes TH"):
    for mesh_kind in ("uniform", "stretched"):
        make_model, spaces = T.CASES[case]
        mesh = T._mesh(mesh_kind, N)
        model = make_model()
        general = G(model, [T._space(mesh, *sp) for sp in spaces], assembly="general")
        fast = G(model, [T._space(mesh, *sp) for sp in spaces])
        t0 = time.perf_counter()
        fast.prepare()
        prep = time.perf_counter() - t0
        dofs = general._initial_dofs() + 0.1
        v = dofs + 1.0
        out = []
        for what, fn, extra in (
            ("blocks+res", G.element_matrices_and_residual, ()),
            ("residual", G._assembly_scheme_pure, ()),
        ):
            cg, tg = bench(jax.jit(fn), general, dofs, *extra)
            cf, tf = bench(jax.jit(fn), fast, dofs, *extra)
            out.append(
                f"{what} {tg:7.1f} -> {tf:6.1f} ms (x{tg / tf:4.1f}; 1st {cg:4.2f} -> {cf:4.2f} s)"
            )
        cg, tg = bench(jax.jit(G._jacobian_vector_product), general, dofs, v)
        cf, tf = bench(jax.jit(G._jacobian_vector_product), fast, dofs, v)
        out.append(f"jvp {tg:6.1f} -> {tf:5.1f} ms (x{tg / tf:4.1f})")
        print(
            f"{case:17s} {N}^2 {mesh_kind:9s} {dofs.size:6d} dofs prep {prep:4.2f} s | "
            + " | ".join(out),
            flush=True,
        )
