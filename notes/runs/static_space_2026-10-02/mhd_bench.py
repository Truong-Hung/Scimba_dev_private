"""Reduced MHD current hole, 200 steps, with the general or the fast elliptic scheme.

Usage: python mhd_bench.py general|fast [t_final]
The stage schemes (TimeDiscreteFEscheme) and the example's scalar schemes (the
Schur complement and the Laplacian hierarchies) are switched together.
"""

import importlib.util
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_multi_space import (  # noqa: E402,E501
    EllipticFEschemeMultipleSpaces,
)

VARIANT = sys.argv[1]
T_FINAL = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
PATH = (
    "examples/examples_jax/fem/solve/time_dependent/advanced_examples/"
    "2d_current_hole_reduced_mhd.py"
)
spec = importlib.util.spec_from_file_location("mhd", PATH)
mhd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mhd)

# "fast" is the default of every scheme now; "general" forces the old path.
if VARIANT == "general":
    EllipticFEscheme.DEFAULT_ASSEMBLY = "general"
    EllipticFEschemeMultipleSpaces.DEFAULT_ASSEMBLY = "general"

start = time.perf_counter()
scheme, dofsl, times, magnetic, kinetic, _ = mhd.run(t_final=T_FINAL, snapshots=())
total = time.perf_counter() - start
print(
    f"RESULT {VARIANT}: total {total:.1f} s for {int(T_FINAL)} steps | "
    f"E_mag {magnetic[-1]:.9f} E_kin {kinetic[-1]:.6e} | "
    f"max|dofs| {float(np.max(np.abs(np.asarray(dofsl)))):.6f}",
    flush=True,
)
