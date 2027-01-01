"""Full reduced MHD current hole (T_FINAL of the example), timing every chunk.

Usage: python mhd_full.py general|fast
Prints one line per chunk of CHUNK steps: wall time of the chunk, energies.
"""

import importlib.util
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.galerkin.fem import time_discrete_fe_scheme as tdfe
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_fast import (
    EllipticFEscheme_fast,
)

VARIANT = sys.argv[1]
PATH = (
    "examples/examples_jax/fem/solve/time_dependent/advanced_examples/"
    "2d_current_hole_reduced_mhd.py"
)
spec = importlib.util.spec_from_file_location("mhd", PATH)
mhd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mhd)
if VARIANT == "fast":
    tdfe.EllipticFEscheme = EllipticFEscheme_fast
    mhd.EllipticFEscheme = EllipticFEscheme_fast

t_start = time.perf_counter()
hierarchy = mhd.make_mesh_hierarchy(mhd.MESH_SIZE, mhd.N_LEVELS)
mesh = mhd.make_mesh(hierarchy[mhd.N_LEVELS - 1])
scalar_scheme, psi0 = mhd.initial_flux(mesh)
variables = mhd.make_variables(mesh, 4)
preconditioner = mhd.make_preconditioner(hierarchy, variables, 0.5 * mhd.DT, mhd.ETA)
scheme = mhd.make_time_scheme(variables, preconditioner, mhd.ETA, mhd.NU, mhd.DT)
dofsl = scheme.initialize(
    lambda x: jax.numpy.array([0.0, 0.0, mhd.driven_current(x), 0.0])
)
dofsl = dofsl.at[:, 0].set(psi0[:, 0])
setup = time.perf_counter() - t_start
print(f"[{VARIANT}] setup {setup:.1f} s", flush=True)

n_steps = int(round(mhd.T_FINAL / mhd.DT))
done = 0
while done < n_steps:
    n = min(mhd.CHUNK, n_steps - done)
    t0 = time.perf_counter()
    dofsl, _ = scheme.solve(dofsl, t0=done * mhd.DT, nt=n, keep_history=False)
    jax.block_until_ready(dofsl)
    chunk = time.perf_counter() - t0
    done += n
    e_mag, e_kin = mhd.energies(scalar_scheme, dofsl)
    print(
        f"[{VARIANT}] t = {done * mhd.DT:7.1f}  chunk {chunk:7.2f} s "
        f"({chunk / n * 1e3:6.1f} ms/step)  E_mag {e_mag:.9f}  E_kin {e_kin:.6e}",
        flush=True,
    )
total = time.perf_counter() - t_start
print(
    f"[{VARIANT}] TOTAL {total:.1f} s for {n_steps} steps "
    f"(setup {setup:.1f} s), max|dofs| {float(np.max(np.abs(np.asarray(dofsl)))):.6f}",
    flush=True,
)
