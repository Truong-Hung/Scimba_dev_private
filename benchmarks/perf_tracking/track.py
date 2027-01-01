"""Wall-time tracking of reference set-ups, cold and warm, against the last record.

Each case runs in its own process, twice: COLD (an empty persistent
compilation cache, nothing compiled) then WARM (the cache the cold run
filled). Per phase it records the seconds and the number of compilations,
plus the iterations; one JSON line per (case, mode) is appended to
``records.jsonl`` with the date, the commit and the machine. Every phase is
compared with the last record of the same case, mode and machine, and a
phase slower by more than ``--threshold`` (20 % by default, and 0.5 s) is
flagged; the exit status is 1 when something is flagged.

    python benchmarks/perf_tracking/track.py              # every case
    python benchmarks/perf_tracking/track.py disk-10k c1  # some cases
    python benchmarks/perf_tracking/track.py --no-record  # compare only

Cases: ``disk-10k``, ``disk-40k``, ``disk-105k`` (geometries_2d row 4: five
Nitsche patches, Q2, CG + mg-jacobi on 3, 4, 4 levels) and ``c1``
(:mod:`c1_container`: a C^1 B-spline container with many patch shapes).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import logging
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDS = HERE / "records.jsonl"

#: case -> (geometries_2d cells per patch side, MG levels), or None (C^1 case).
CASES = {
    "disk-10k": (20, 3),
    "disk-40k": (48, 4),
    "disk-105k": (72, 4),
    "c1": None,
}


class _Phases(logging.Filter):
    """Seconds and compilations per phase (pxla's ``Compiling`` events)."""

    def __init__(self):
        super().__init__()
        self.phase, self.start = None, None
        self.seconds = {}
        self.compiles = collections.Counter()

    def filter(self, record):
        if self.phase is not None and "Compiling" in record.getMessage():
            self.compiles[self.phase] += 1
        return False

    def enter(self, name):
        self.leave()
        self.phase, self.start = name, time.perf_counter()

    def leave(self):
        if self.phase is not None:
            self.seconds[self.phase] = time.perf_counter() - self.start
            self.phase = None


def _worker(case: str) -> dict:
    """Run one case in this process; its phases, compilations and results."""
    import jax

    jax.config.update("jax_log_compiles", True)
    phases = _Phases()
    logging.getLogger("jax._src.interpreters.pxla").addFilter(phases)
    import numpy as np

    out = {}
    if CASES[case] is not None:
        sys.path.insert(
            0, str(ROOT / "benchmarks" / "benchmarks_jax" / "geometries_2d")
        )
        from benchmark_utils import geometries

        import scimba

        n, levels = CASES[case]
        _, build = geometries.CASES[3]
        phases.enter("setup")
        scheme, built = geometries._preconditioner(
            "mg-jacobi", build, n, "fem", 2, levels
        )
        from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

        solver = LinearKrylov(
            tol=geometries.CG_TOL,
            max_iter_linear=geometries.MAX_CG,
            preconditioner=built,
            cg_solver="lax",
            operator_source="preconditioner",
        )
        run = geometries._runner(type(scheme), solver)
        initial = scheme._initial_dofs()
        phases.enter("first solve")
        _, report = scimba.block_until_ready(run(scheme, initial))
        phases.enter("second solve")
        scimba.block_until_ready(run(scheme, initial))
        phases.leave()
        out["n_dofs"] = int(scimba.xp.size(initial))
        out["iterations"] = int(report.n_linear)
    else:
        sys.path.insert(0, str(HERE))
        import c1_container as c1

        from scimba_jax.linear_approximation.error_analysis import l2_error
        from scimba_jax.linear_approximation.solvers.multigrid import MG
        from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
        from scimba_jax.linear_approximation.transfer import build_hierarchy_structured

        phases.enter("hierarchy")
        hierarchy = build_hierarchy_structured(
            lambda k: c1.container(k[0]), (2,), 2, coarse_blocks="galerkin"
        )
        mg = MG(hierarchy, c1.smoother(), nu_pre=2, nu_post=2)
        fine = hierarchy.finest.scheme
        solver = LinearKrylov(
            tol=1e-10, cg_solver="lax", preconditioner=mg, max_iter_linear=3000
        )
        phases.enter("first solve")
        solved, report = fine.solve(solver=solver, return_report=True)
        phases.enter("second solve")
        fine.solve(solver=solver, return_report=True)
        phases.enter("error")
        l2 = np.sqrt(sum(float(l2_error(s, c1.exact)) ** 2 for s in solved.schemes))
        phases.leave()
        out["n_dofs"] = int(hierarchy.finest.n_dofs)
        out["iterations"] = int(report.n_linear)
        out["l2"] = float(l2)
    out["seconds"] = {k: round(v, 3) for k, v in phases.seconds.items()}
    out["compiles"] = dict(phases.compiles)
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


def _run(case: str, cache: str) -> dict:
    env = dict(os.environ, SCIMBA_COMPILATION_CACHE=cache)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    done = subprocess.run(
        [sys.executable, __file__, "--worker", case],
        env=env,
        capture_output=True,
        text=True,
    )
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"{case} failed:\n{done.stderr[-3000:]}")


def _last(records: list, key: tuple) -> dict | None:
    for record in reversed(records):
        if (record["case"], record["mode"], record["machine"]) == key:
            return record
    return None


def main() -> int:
    """Run the cases (or one worker), record and compare."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args.worker)))
        return 0
    records = (
        [json.loads(line) for line in RECORDS.read_text().splitlines() if line]
        if RECORDS.exists()
        else []
    )
    machine = f"{platform.node()} {platform.machine()} {platform.processor()}"
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    commit, flagged, new = _commit(), [], []
    for case in args.cases:
        with tempfile.TemporaryDirectory() as cache:
            for mode in ("cold", "warm"):
                result = _run(case, cache)
                record = dict(
                    case=case, mode=mode, machine=machine, date=stamp, commit=commit
                )
                record.update(result)
                previous = _last(records, (case, mode, machine))
                line = []
                for phase, seconds in result["seconds"].items():
                    before = (
                        None if previous is None else previous["seconds"].get(phase)
                    )
                    mark = ""
                    if (
                        before is not None
                        and seconds > (1.0 + args.threshold) * before
                        and seconds - before > 0.5
                    ):
                        mark = f" SLOWER (was {before:.1f} s at {previous['commit']})"
                        flagged.append(f"{case} {mode} {phase}{mark}")
                    count = result["compiles"].get(phase, 0)
                    line.append(f"{phase} {seconds:.1f} s / {count} compiles{mark}")
                print(
                    f"{case:10s} {mode}: {result['n_dofs']} DOFs, "
                    f"{result['iterations']} its; " + "; ".join(line)
                )
                new.append(record)
    if not args.no_record:
        with RECORDS.open("a") as handle:
            for record in new:
                handle.write(json.dumps(record) + "\n")
    if flagged:
        print("\nSlower than the last record:\n  " + "\n  ".join(flagged))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
