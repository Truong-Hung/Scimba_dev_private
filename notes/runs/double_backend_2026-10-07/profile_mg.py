"""Where the warm time of a multigrid / FAS solve goes, and what compiles.

Usage: profile_mg.py STRATEGY SPACE N N_LEVELS   (backend from SCIMBA_BACKEND)

Cold solve first, then the warm solve under cProfile: the top functions by
own time and by cumulative time (scimba code and torch calls). With
SCIMBA_TORCH_COMPILE=on, dynamo's per-function compile times and counters.
"""

import cProfile
import io
import pathlib
import pstats
import sys
import time

import scimba

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import nonlinear__scimba as nl  # noqa: E402

strategy, space, n, n_levels = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if "affine" in sys.argv[5:]:
    # experiment: the jet probe in plain autodiff (same value and first derivative)
    from scimba_jax.linear_approximation.galerkin import jet_probe as jp

    jp.jet_probe = lambda y, value, slope: value + slope @ (y - y.detach())
    print("experiment: affine jet probe")
scheme = nl.make_scheme(n, 10.0, space, 2)
hierarchy = nl.make_hierarchy(n, 10.0, space, 2, n_levels)


def solve():
    if strategy == "newton-mg":
        out = nl.solve_newton_mg(scheme, hierarchy, 1e-9, every=1)
    else:
        out = nl.solve_fas(scheme, hierarchy, 1e-9)
    scimba.block_until_ready(out[0])
    return out


t0 = time.perf_counter()
solve()
print(f"cold {time.perf_counter() - t0:.2f} s")
if scimba.get_backend() == "torch" and scimba.get_torch_compile() != "off":
    from torch._dynamo.utils import compile_times, counters

    print(compile_times(repr="str", aggregate=True)[:3000])
    print({k: dict(v) for k, v in counters.items() if k in ("stats", "graph_break")})
profile = cProfile.Profile()
t0 = time.perf_counter()
profile.enable()
solve()
profile.disable()
print(f"warm {time.perf_counter() - t0:.2f} s")
stats = pstats.Stats(profile)
print(f"profiled total {stats.total_tt:.2f} s")
out = io.StringIO()
pstats.Stats(profile, stream=out).sort_stats("cumulative").print_stats("src/scimba_jax|src/scimba/", 45)
print(out.getvalue()[-6000:].replace(str(pathlib.Path.cwd()) + "/", ""))
for key in ("tottime", "cumulative"):
    out = io.StringIO()
    pstats.Stats(profile, stream=out).sort_stats(key).print_stats(25)
    lines = out.getvalue().splitlines()
    start = next(i for i, line in enumerate(lines) if "ncalls" in line)
    print(f"--- by {key}")
    for line in lines[start : start + 26]:
        print(line.replace(str(pathlib.Path.cwd()) + "/", "")[:170])
