"""Larger FEM / DG multigrid solves and FAS, JAX or torch, on the quasilinear problem.

    -div((1 + lam u^2) grad u) = 50 sin(pi x) sin(pi y),  u = 0 on the sides

The problem and the strategies of benchmarks/benchmarks_jax/nonlinear_solvers
(nonlinear__scimba.py: that module rewritten through scimba). One case per
process: the scheme and its hierarchy are built, then solved twice on the
same objects (cold: compilation included; warm).

Usage: mg_fas_compare.py STRATEGY SPACE N N_LEVELS   (backend from SCIMBA_BACKEND)
    STRATEGY  newton-mg | fas
    SPACE     fem-lagrange | dg-lagrange
"""

import pathlib
import sys
import time

import scimba

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import nonlinear__scimba as nl  # noqa: E402

strategy, space, n, n_levels = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
ORDER, LAM, TOL = 2, 10.0, 1e-9
if "affine" in sys.argv[5:]:
    # experiment: the jet probe in plain autodiff (same value and first derivative)
    from scimba_jax.linear_approximation.galerkin import jet_probe as jp

    jp.jet_probe = lambda y, value, slope: value + slope @ (y - y.detach())

t0 = time.perf_counter()
scheme = nl.make_scheme(n, LAM, space, ORDER)
hierarchy = nl.make_hierarchy(n, LAM, space, ORDER, n_levels)
build = time.perf_counter() - t0


def solve():
    if strategy == "newton-mg":
        return nl.solve_newton_mg(scheme, hierarchy, TOL, every=1)
    return nl.solve_fas(scheme, hierarchy, TOL)


times = []
for _ in range(2):
    t0 = time.perf_counter()
    dofsl, outer, inner, _ = solve()
    scimba.block_until_ready(dofsl)
    times.append(time.perf_counter() - t0)
residual = nl.residual_norm(scheme, dofsl)
mode = scimba.get_backend()
if mode == "torch":
    mode += "-" + scimba.get_torch_compile()
print(
    f"{strategy:9s} {space:12s} n={n:3d} L={n_levels} ndof={int(scimba.xp.size(dofsl)):6d} "
    f"{mode:9s} build {build:6.2f} s  cold {times[0]:7.2f} s  warm {times[1]:7.2f} s  "
    f"outer {outer:2d} inner {inner:4d}  ||F|| {residual:.1e}",
    flush=True,
)
