"""Benchmark: the finite-volume examples, step time, cold set-up and compilations.

Each case runs in its own process (under ``/usr/bin/time -l`` for the peak
memory footprint on macOS). Per case it records:

* ``build``: mesh + scheme construction, seconds and compiled programs;
* ``first``: the first run of ``K`` steps (compilation included);
* ``step_ms``: the warm time of one step (best of three runs of ``K`` steps;
  for the NACA march, the body of its chunk in a module-level jit);
* ``cold``: ``build + first - K * step``, the set-up and compilation cost;
* ``second_compiles``: programs compiled by a second identical run;
* ``rebuild_compiles``: programs compiled by an identical rebuild and run
  (0 is the target: structure on the host, values in named jits);
* ``footprint_mb``: the peak memory footprint of the process.

Cases (``name-size``): ``sod1-200``/``sod1-2000`` (P0 HLLC + Euler),
``sod2-200``/``sod2-2000`` (MUSCL MC + SSPRK2), ``exp1-100``/``exp1-200`` and
``exp2-100``/``exp2-200`` (cylindrical explosion, P0 HLLC / MUSCL BJ),
``rt-50``/``rt-100`` (Rayleigh-Taylor MUSCL MC + SSPRK2, 50 x 200 and
100 x 400), ``naca1-quick``/``naca2-quick`` and ``naca1-full``/``naca2-full``
(NACA0012 march, P0 HLLC / MUSCL Venkatakrishnan).

    python benchmarks/perf_tracking/fv_pipeline.py [cases...] [--no-record]

One JSON line per case is appended to ``fv_pipeline.jsonl`` (date, commit,
machine). The comparisons are in ``finite_volume/NOTES.md``.
"""

from __future__ import annotations

import argparse
import datetime
import functools
import json
import logging
import os
import pathlib
import platform
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDS = HERE / "fv_pipeline.jsonl"
EXAMPLES = ROOT / "examples" / "examples_jax" / "vf" / "hyperbolic"

CASES = [
    "sod1-200",
    "sod1-2000",
    "sod2-200",
    "sod2-2000",
    "exp1-100",
    "exp1-200",
    "exp2-100",
    "exp2-200",
    "rt-50",
    "rt-100",
    "naca1-quick",
    "naca2-quick",
    "naca1-full",
    "naca2-full",
]


class _Count(logging.Filter):
    def __init__(self):
        super().__init__()
        self.n = 0

    def filter(self, record):
        if "Compiling" in record.getMessage():
            self.n += 1
        return False


def _builders(case: str):
    """``(build, run_k, warm_k, k)``: builders and runners of one case."""
    import numpy as np

    import scimba

    sys.path.insert(0, str(EXAMPLES))
    name, size = case.split("-")
    if name.startswith("sod"):
        import euler_sod_1d as sod

        from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
            EulerHLLCFlux,
        )

        sod.N_CELLS = int(size)
        muscl = name == "sod2"
        dt = 0.4 / int(size) / sod.SPEED_BOUND

        def build():
            scheme = sod.make_time_scheme(EulerHLLCFlux(sod.GAMMA), dt, muscl)
            return scheme, scheme.initialize(sod.initial_condition)

        k = 200
    elif name.startswith("exp"):
        import euler_cylindrical_explosion_2d as ex

        from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
            EulerHLLCFlux,
        )

        n, muscl = int(size), name == "exp2"
        dt = ex.time_step(2.0 / n, 2, ex.CFL_MUSCL if muscl else ex.CFL)

        def build():
            scheme = ex.make_2d_scheme(EulerHLLCFlux(ex.GAMMA), dt, muscl, n)
            return scheme, scheme.initialize(ex.initial_condition)

        k = 50
    elif name == "rt":
        import euler_rayleigh_taylor_2d as rt

        n_x = int(size)
        n_y = 4 * n_x
        dt = rt.time_step(n_x, n_y)

        def build():
            scheme = rt.make_scheme(n_x, n_y, dt, True)
            state = scheme.variables.projector(scimba.vmap(rt.initial_condition))
            return scheme, state

        k = 50
    else:
        import euler_naca0012_2d as nc

        from scimba_jax.linear_approximation.finite_volume import (
            MUSCLReconstruction,
            VenkatakrishnanLimiter,
            march_to_steady_state,
        )
        from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
            EulerHLLCFlux,
        )
        from scimba_jax.linear_approximation.finite_volume.steady import (
            local_time_steps,
        )

        quick = size == "quick"
        muscl = name == "naca2"
        mesh_holder = []

        def build():
            if not mesh_holder:
                mesh_holder.append(
                    nc.make_mesh(nc.H_WALL_QUICK, nc.GROWTH_QUICK)
                    if quick
                    else nc.make_mesh()
                )
            mesh = mesh_holder[0]
            rec = (
                MUSCLReconstruction(VenkatakrishnanLimiter(), variables="primitive")
                if muscl
                else None
            )
            scheme = nc.make_scheme(mesh, EulerHLLCFlux(nc.GAMMA), rec)
            rng = np.random.default_rng(0)
            # A perturbed free stream: every face does work.
            scale = 1.0 + 0.01 * rng.random((mesh.n_cells_total, 1))
            state = scimba.xp.asarray(np.asarray(nc.W_INF)[None, :] * scale)
            return scheme, state

        k = 200
        cfl = nc.CFL_MUSCL if muscl else nc.CFL

        def run_k(scheme, state):
            return march_to_steady_state(
                scheme,
                state,
                nc.wave_speed,
                cfl=cfl,
                n_steps=k,
                report_every=k,
                tolerance=0.0,
                verbose=False,
            )[0]

        # The warm step: the body of the march's chunk in one module-level jit,
        # whatever ``march_to_steady_state`` does with its own compilations.
        @functools.partial(scimba.jit, static_argnums=2)
        def warm_k(scheme, state, n):
            def body(current, _):
                steps = local_time_steps(scheme, current, nc.wave_speed, cfl)
                return current + steps[:, None] * scheme.spatial_rhs(current), None

            return scimba.lax.scan(body, state, None, length=n)[0]

        return build, run_k, lambda scheme, state: warm_k(scheme, state, k), k

    def run_k(scheme, state):
        return scheme.solve_final(state, 0.0, k)

    return build, run_k, run_k, k


def _worker(case: str) -> dict:
    import jax

    jax.config.update("jax_log_compiles", True)
    count = _Count()
    logging.getLogger("jax._src.interpreters.pxla").addFilter(count)
    import scimba

    build, run_k, warm_k, k = _builders(case)
    out = {}
    start = time.perf_counter()
    scheme, state = build()
    scimba.block_until_ready(state)
    out["build_s"] = round(time.perf_counter() - start, 3)
    out["build_compiles"] = count.n
    count.n = 0
    start = time.perf_counter()
    scimba.block_until_ready(run_k(scheme, state))
    out["first_s"] = round(time.perf_counter() - start, 3)
    out["first_compiles"] = count.n
    count.n = 0
    scimba.block_until_ready(run_k(scheme, state))
    out["second_compiles"] = count.n
    scimba.block_until_ready(warm_k(scheme, state))
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        scimba.block_until_ready(warm_k(scheme, state))
        best = min(best, time.perf_counter() - start)
    out["step_ms"] = round(best / k * 1e3, 4)
    out["cold_s"] = round(out["build_s"] + out["first_s"] - best, 3)
    count.n = 0
    scheme, state = build()
    scimba.block_until_ready(run_k(scheme, state))
    out["rebuild_compiles"] = count.n
    out["n_cells"] = int(state.shape[0])
    out["k"] = k
    return out


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _run(case: str) -> dict:
    env = dict(os.environ, MPLBACKEND="Agg")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    command = [sys.executable, __file__, "--worker", case]
    if pathlib.Path("/usr/bin/time").exists() and platform.system() == "Darwin":
        command = ["/usr/bin/time", "-l", *command]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    result = None
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("{"):
            result = json.loads(line)
            break
    if result is None:
        raise RuntimeError(f"{case} failed:\n{done.stderr[-3000:]}")
    match = re.search(r"(\d+)\s+peak memory footprint", done.stderr)
    if match:
        result["footprint_mb"] = round(int(match.group(1)) / 2**20, 1)
    return result


def main() -> int:
    """Run the cases (or one worker) and record them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", default=CASES)
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args.worker)))
        return 0
    machine = f"{platform.node()} {platform.machine()}"
    for case in args.cases:
        result = _run(case)
        print(case, json.dumps(result), flush=True)
        if not args.no_record:
            record = {
                "date": datetime.datetime.now().isoformat(timespec="seconds"),
                "commit": _commit(),
                "machine": machine,
                "label": args.label,
                "case": case,
                **result,
            }
            with RECORDS.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
