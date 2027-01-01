"""Benchmark: one program for every patch of the multipatch spline de Rham members.

End to end (layout -> spaces -> conforming container -> solve -> L2 error), per
member, on layouts whose patches differ by their breaks only (the annulus,
four sectors of four angular gradings) and by their shapes (the T-junction):
it records, per build, the wall time, the number of compiled programs (all,
and the per-patch set-up kernels), the error and the peak RSS, and appends one
dated JSON line per case to ``spline_derham_cells.jsonl`` (plan P3 item 6).

    python benchmarks/perf_tracking/spline_derham_cells.py [--no-record]

Run it under the memory guard on a loaded machine. Reference (2026-11-14, see
the plan note): before item 6 a distinct-break patch cost about 5 set-up
programs; after it, 0 on a rebuild with new breaks of the same pattern.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import pathlib
import resource
import subprocess
import sys
import time

import jax
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORDS = HERE / "spline_derham_cells.jsonl"
sys.path.insert(0, str(ROOT / "tests" / "test_jax" / "linear_approximation"))

import test_spline_derham_multipatch as T  # noqa: E402, N812

import scimba  # noqa: E402
from scimba_jax.linear_approximation.basis.spline_multipatch import (  # noqa: E402
    SplineDeRham,
)
from scimba_jax.linear_approximation.error_analysis import l2_error  # noqa: E402

SETUP = T._SETUP_KERNELS


class _Count(logging.Handler):
    def __init__(self):
        super().__init__()
        self.names = []

    def emit(self, record):
        message = record.getMessage()
        if "Compiling" in message:
            self.names.append(message.split()[1])


#: One weak form per (layout, member), shared by every build: a new form (new
#: closures) is a new model, which recompiles by design.
_FORMS: dict = {}


def _run(block, kind, p, counter, layout):
    if (layout, kind) not in _FORMS:
        _FORMS[(layout, kind)] = T._problem(layout, kind)
    form, exact = _FORMS[(layout, kind)]
    counter.names.clear()
    start = time.perf_counter()
    seq = SplineDeRham(block, p)
    container = seq.container(kind, form)
    container.solve_linear(tol=1e-10)
    error = float(l2_error(container, exact, True))
    names = list(counter.names)
    return {
        "seconds": round(time.perf_counter() - start, 3),
        "compiles": len(names),
        "setup_compiles": [n for n in names if any(k in n for k in SETUP)],
        "l2_relative": error,
        "n_dofs": int(container.n_dofs),
    }


def main():
    """Run every case, print and record one JSON line each; 1 if a rebuild compiled."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()
    counter = _Count()
    jax.config.update("jax_log_compiles", True)
    logging.getLogger("jax").addHandler(counter)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    rows = []
    for kind in ("h1", "hcurl", "hdiv"):
        builds = {
            "annulus equal": T._annulus_with((8.0,) * 4, n=8),
            "annulus distinct": T._annulus_with((2.0, 3.0, 5.0, 8.0), n=8),
            "annulus distinct rebuild": T._annulus_with((1.5, 2.5, 4.0, 6.0), n=8),
            "tjunction graded": T._layout("tjunction", 4, T.GRADING),
            "tjunction new breaks": T._layout("tjunction", 4, 3.0),
        }
        for name, block in builds.items():
            layout = name.split()[0]
            row = {"case": name, "kind": kind, "p": 2}
            row.update(_run(block, kind, 2, counter, layout))
            row["peak_rss_mb"] = round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    if not args.no_record:
        stamp = {
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "commit": commit,
            "backend": scimba.get_backend(),
        }
        with RECORDS.open("a") as out:
            for row in rows:
                out.write(json.dumps({**stamp, **row}) + "\n")
    return (
        0
        if np.all(
            [
                not r["setup_compiles"]
                for r in rows
                if "rebuild" in r["case"] or "new" in r["case"]
            ]
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
