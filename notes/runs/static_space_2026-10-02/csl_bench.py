import sys, time, warnings
sys.path.insert(0, ".")
import jax
jax.config.update("jax_enable_x64", True)
from benchmark_utils import helmholtz
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import EllipticFEscheme
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import EllipticFEscheme_fast
N = 96
for case, n_sources in [("homogeneous", 1), ("homogeneous", 4), ("heterogeneous", 1)]:
    out = {}
    for lab, cls in [("general", EllipticFEscheme), ("fast", EllipticFEscheme_fast)]:
        helmholtz.EllipticFEscheme = cls
        jax.clear_caches()
        t = time.perf_counter()
        helmholtz.run_row(case, N, 60.0, 90.0, 300, True, eps_coeff=2.0, n_levels=2, omega=0.5, n_sources=n_sources)
        first = time.perf_counter() - t
        t = time.perf_counter()
        r = helmholtz.run_row(case, N, 60.0, 90.0, 300, True, eps_coeff=2.0, n_levels=2, omega=0.5, n_sources=n_sources)
        second = time.perf_counter() - t
        out[lab] = (first, second, r)
    (fg, sg, rg), (ff, sf, rf) = out["general"], out["fast"]
    print(f"{case:13s} sources {n_sources}: dofs {rg['n_dofs']} it {rg['n_linear']}/{rf['n_linear']} res {rg['residual']:.1e}/{rf['residual']:.1e} | "
          f"1st (setup+compile+solve) {fg:6.2f} -> {ff:6.2f} s (x{fg/ff:.2f}) | 2nd {sg:6.2f} -> {sf:6.2f} s (x{sg/sf:.2f})", flush=True)
