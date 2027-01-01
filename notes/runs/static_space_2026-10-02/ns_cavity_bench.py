"""Lid-driven cavity (Q2/Q1, continuation to Re 400), Newton-Krylov with the
block Schur preconditioner rebuilt at every Newton step: general vs fast.

Usage: python ns_cavity_bench.py general|fast [N] [schur] [smoother] [sweep]
Run from the repository root.
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "benchmarks/benchmarks_jax/navier_stokes_preconditioners")
from benchmark_utils import navier_stokes as ns  # noqa: E402

from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_multi_space import (  # noqa: E402,E501
    EllipticFEschemeMultipleSpaces,
)

variant = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
schur = sys.argv[3] if len(sys.argv) > 3 else "pcd"
smoother = sys.argv[4] if len(sys.argv) > 4 else "schwarz"
sweep = sys.argv[5] if len(sys.argv) > 5 else "triangular"
# "fast" is the default of every scheme now; "general" forces the old path.
if variant == "general":
    EllipticFEscheme.DEFAULT_ASSEMBLY = "general"
    EllipticFEschemeMultipleSpaces.DEFAULT_ASSEMBLY = "general"

t0 = time.perf_counter()
row = ns.run_row("cavity", n, 400.0, schur, smoother, sweep)
total = time.perf_counter() - t0
t0 = time.perf_counter()
row2 = ns.run_row("cavity", n, 400.0, schur, smoother, sweep)
second = time.perf_counter() - t0
print(
    f"[{variant}] cavity {n}^2 Re 400 {schur}/{smoother}/{sweep}: 1st {total:6.1f} s, "
    f"2nd {second:6.1f} s | Newton {row['n_newton']} FGMRES {row['n_krylov']} "
    f"converged {row['converged']} residual {row['residual']:.1e} "
    f"Ghia gap {row['ghia_gap']:.3e} | dofs {row['n_dofs']}",
    flush=True,
)
