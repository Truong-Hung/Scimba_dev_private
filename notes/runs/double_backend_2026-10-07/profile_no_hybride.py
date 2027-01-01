"""A few epochs of the NO hybride example's first case, timed and profiled.

Usage: profile_no_hybride.py N_EPOCHS [profile]   (backend from SCIMBA_BACKEND)
"""

import cProfile
import io
import pathlib
import pstats
import sys
import time

import scimba

sys.path.insert(0, "examples/examples_jax/no_hybride")
import advection_diffusion_1d_learned_basis as ex  # noqa: E402

ex.N_EPOCHS = int(sys.argv[1])
key = scimba.random.PRNGKey(ex.SEED)
domain = ex.Segment1D((0.0, 1.0), is_main_domain=True)
x_eval = scimba.xp.linspace(0.0, 1.0, ex.GRID_SIZE)[:, None]
source_name, source = ex.SOURCES[0]
key, data = ex.prepare_family(key, domain, x_eval, source)
n_cells, order = ex.CASES[0]
t0 = time.perf_counter()
key, result = ex.run_case(key, n_cells, order, data, domain, x_eval, source)
print(f"first run_case: {time.perf_counter() - t0:.2f} s (train {result['seconds']:.2f} s)")
if "profile" not in sys.argv[2:]:
    key, result = ex.run_case(key, n_cells, order, data, domain, x_eval, source)
    print(f"second run_case: train {result['seconds']:.2f} s")
    sys.exit()
profile = cProfile.Profile()
profile.enable()
key, result = ex.run_case(key, n_cells, order, data, domain, x_eval, source)
profile.disable()
print(f"second run_case under cProfile: train {result['seconds']:.2f} s")
out = io.StringIO()
stats = pstats.Stats(profile, stream=out)
stats.sort_stats("cumulative").print_callers("wrappers.py:128")
stats.sort_stats("cumulative").print_callers("_ops.py:910")
print("--- callers of the torch._refs wrapper / OpOverload")
print("\n".join(line.replace(str(pathlib.Path.cwd()) + "/", "")[:200] for line in out.getvalue().splitlines()[:60]))
for key_ in ("tottime", "cumulative"):
    out = io.StringIO()
    pstats.Stats(profile, stream=out).sort_stats(key_).print_stats(30)
    lines = out.getvalue().splitlines()
    start = next(i for i, line in enumerate(lines) if "ncalls" in line)
    print(f"--- by {key_}")
    for line in lines[start : start + 31]:
        print(line.replace(str(pathlib.Path.cwd()) + "/", "")[:170])
