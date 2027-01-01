# ruff: noqa: D102, D103, E501
"""Reference of the ODE and flow examples: compile counts and result summaries.

``python examples_reference.py [--timeout S] [--out FILE] [names...]`` runs every
script of ``examples/examples_jax/{ode,flows}`` in its own process,
``nice -n 19``, ``MPLBACKEND=Agg``, and records per script: the number of XLA
compilations and the names of the compiled programs, the summaries (size, sum, sum
of abs, first, last) of every plotted line, the printed numbers of the output, the
wall time and the return status. The criterion for the later refactor
(``benchmarks/.../README``): same summaries up to rounding, compile counts not larger,
time and memory not worse; the program names are a diagnostic.

Child mode (internal): ``python examples_reference.py --child script``.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import logging
import os
import pathlib
import re
import runpy
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIRS = ["ode", "flows"]


def child(script: str) -> None:
    os.environ["MPLBACKEND"] = "Agg"
    import jax
    import matplotlib.pyplot as plt
    import numpy as np

    names: collections.Counter = collections.Counter()

    class Counter(logging.Filter):
        def filter(self, record):
            msg = record.getMessage()
            m = re.match(r"Compiling (\S+)", msg)
            if m:
                names[m.group(1)] += 1
            return False

    jax.config.update("jax_log_compiles", True)
    logging.getLogger("jax._src.interpreters.pxla").addFilter(Counter())
    summaries = []

    def snapshot(*_a, **_k):
        for num in plt.get_fignums():
            for ax in plt.figure(num).axes:
                for line in ax.get_lines():
                    xy = np.asarray(line.get_xydata(), dtype=float)
                    if xy.size:
                        summaries.append(
                            [
                                int(xy.size),
                                float(np.nansum(xy)),
                                float(np.nansum(np.abs(xy))),
                                float(xy.ravel()[0]),
                                float(xy.ravel()[-1]),
                            ]
                        )

    plt.show = snapshot
    plt.savefig = lambda *a, **k: snapshot()
    plt.Figure.savefig = lambda *a, **k: snapshot()
    out = io.StringIO()
    real = sys.stdout

    class Tee:
        def write(self, s):
            real.write(s)
            out.write(s)

        def flush(self):
            real.flush()

    sys.stdout = Tee()
    start = time.perf_counter()
    status = "ok"
    try:
        sys.path.insert(0, str(pathlib.Path(script).parent))
        os.chdir(pathlib.Path(script).parent)
        runpy.run_path(script, run_name="__main__")
    except BaseException as err:  # noqa: BLE001
        status = f"{type(err).__name__}: {err}"[:300]
    wall = time.perf_counter() - start
    snapshot()
    sys.stdout = real
    nums = re.findall(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", out.getvalue())
    print(
        "\n@@RESULT@@"
        + json.dumps(
            {
                "status": status,
                "wall_s": wall,
                "compiles": sum(names.values()),
                "programs": dict(sorted(names.items())),
                "lines": summaries,
                "printed_numbers": len(nums),
                "maxrss_mb": __import__("resource")
                .getrusage(__import__("resource").RUSAGE_SELF)
                .ru_maxrss
                / 1048576,
            }
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--child")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default=str(HERE / "results" / "examples_reference.jsonl"))
    args = ap.parse_args()
    if args.child:
        child(args.child)
        return
    scripts = [
        p
        for d in DIRS
        for p in sorted((ROOT / "examples/examples_jax" / d).glob("*.py"))
    ]
    if args.names:
        scripts = [p for p in scripts if p.stem in args.names]
    out = pathlib.Path(args.out)
    out.parent.mkdir(exist_ok=True)
    for path in scripts:
        rec = {
            "script": str(path.relative_to(ROOT)),
            "load_1min": round(os.getloadavg()[0], 2),
        }
        try:
            proc = subprocess.run(
                ["nice", "-n", "19", sys.executable, __file__, "--child", str(path)],
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            tail = proc.stdout.split("@@RESULT@@")
            rec.update(
                json.loads(tail[-1])
                if len(tail) > 1
                else {"status": "crash", "stderr": proc.stderr[-300:]}
            )
        except subprocess.TimeoutExpired:
            rec["status"] = f"timeout {args.timeout}s"
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(rec["script"], rec.get("status"), rec.get("compiles"), flush=True)


if __name__ == "__main__":
    main()
