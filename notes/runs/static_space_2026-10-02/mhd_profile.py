"""Profile the setup of the reduced MHD current hole, general or fast.

Usage: JAX_LOG_COMPILES=1 python mhd_profile.py general|fast
"""

import collections
import importlib.util
import logging
import sys
import time
import traceback

import jax

jax.config.update("jax_enable_x64", True)

from scimba_jax.linear_approximation.galerkin.fem import elliptic_fe_scheme_fast as F
from scimba_jax.linear_approximation.galerkin.fem import time_discrete_fe_scheme as tdfe
from scimba_jax.linear_approximation.solvers import multigrid as mgmod
from scimba_jax.linear_approximation.transfer import hierarchy as H

VARIANT = sys.argv[1]
PATH = (
    "examples/examples_jax/fem/solve/time_dependent/advanced_examples/"
    "2d_current_hole_reduced_mhd.py"
)
spec = importlib.util.spec_from_file_location("mhd", PATH)
mhd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mhd)
if VARIANT == "fast":
    tdfe.EllipticFEscheme = F.EllipticFEscheme_fast
    mhd.EllipticFEscheme = F.EllipticFEscheme_fast

# ── compile counter, by phase ────────────────────────────────────────────────
PHASE = ["import"]
COMPILES = collections.Counter()


class _CountCompiles(logging.Filter):
    def filter(self, record):
        if "Compiling" in record.getMessage():
            COMPILES[PHASE[0]] += 1
        return False


for name in ("jax._src.interpreters.pxla", "jax._src.dispatch"):
    logging.getLogger(name).addFilter(_CountCompiles())

# ── timers ────────────────────────────────────────────────────────────────────
T = collections.defaultdict(float)
N = collections.Counter()


def timed(owner, attr, label, block=True):
    orig = getattr(owner, attr)

    def wrapper(*a, **k):
        t0 = time.perf_counter()
        out = orig(*a, **k)
        if block and out is not None:
            try:
                jax.block_until_ready(out)
            except Exception:
                pass
        T[(PHASE[0], label)] += time.perf_counter() - t0
        N[(PHASE[0], label)] += 1
        return out

    setattr(owner, attr, wrapper)


timed(H.Level, "__init__", "Level.__init__ (own blocks)")
timed(H, "galerkin_coarse_blocks", "galerkin coarse blocks")
timed(mgmod.MG, "setup", "MG.setup (smoothers + coarse LU)")
timed(H, "build_hierarchy_nested", "build_hierarchy_nested (total)")
if VARIANT == "fast":
    timed(F.EllipticFEscheme_fast, "_prepare_tables_and_plan", "prepare (total)", block=False)
    timed(F, "_jitted_test_tables", "  prepare: test tables")
    timed(F, "_jitted_tables", "  prepare: FULL tables (no plan)")
    timed(F.EllipticFEscheme_fast, "_probe_zero_pattern", "  prepare: zero pattern", block=False)
    timed(F, "_jitted_probe_draw", "    probe draws")
    orig_warn = F._warn_unprepared.__wrapped__

    def warn_with_stack():
        print("DENSE FALLBACK at:")
        for frame in traceback.extract_stack()[-14:-2]:
            print(f"    {frame.filename.split('scimba/')[-1]}:{frame.lineno} {frame.name}")
        orig_warn()

    F._warn_unprepared = warn_with_stack

PHASE[0] = "setup"
t0 = time.perf_counter()
hierarchy = mhd.make_mesh_hierarchy(mhd.MESH_SIZE, mhd.N_LEVELS)
mesh = mhd.make_mesh(hierarchy[mhd.N_LEVELS - 1])
scalar_scheme, psi0 = mhd.initial_flux(mesh)
variables = mhd.make_variables(mesh, 4)
t_mesh = time.perf_counter() - t0
t0 = time.perf_counter()
preconditioner = mhd.make_preconditioner(hierarchy, variables, 0.5 * mhd.DT, mhd.ETA)
t_prec = time.perf_counter() - t0
scheme = mhd.make_time_scheme(variables, preconditioner, mhd.ETA, mhd.NU, mhd.DT)
dofsl = scheme.initialize(
    lambda x: jax.numpy.array([0.0, 0.0, mhd.driven_current(x), 0.0])
)
dofsl = dofsl.at[:, 0].set(psi0[:, 0])

PHASE[0] = "first chunk (20 steps, compile)"
t0 = time.perf_counter()
d1, _ = scheme.solve(dofsl, t0=0.0, nt=20, keep_history=False)
jax.block_until_ready(d1)
t_first = time.perf_counter() - t0
PHASE[0] = "second chunk (20 steps)"
t0 = time.perf_counter()
d2, _ = scheme.solve(d1, t0=20.0, nt=20, keep_history=False)
jax.block_until_ready(d2)
t_second = time.perf_counter() - t0

print(f"\n===== {VARIANT} =====")
print(f"mesh + psi0 + variables {t_mesh:.2f} s | make_preconditioner {t_prec:.2f} s | "
      f"first 20 steps {t_first:.2f} s | next 20 steps {t_second:.2f} s "
      f"({t_second / 20 * 1e3:.0f} ms/step)")
for phase in ("setup", "first chunk (20 steps, compile)", "second chunk (20 steps)"):
    print(f"-- {phase}: {COMPILES[phase]} compilations")
    for (p, label), v in sorted(T.items(), key=lambda kv: -kv[1]):
        if p == phase:
            print(f"   {label:40s} {v:7.3f} s  x{N[(p, label)]}")
if VARIANT == "fast":
    print(f"zero patterns cached (forms probed): {len(F._ZERO_PATTERNS)}")
