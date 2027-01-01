# ruff: noqa: D102, D103, E501
"""Full-size reference timings: ``python full_run.py CASE [--rounds 5]``.

Variants are run round-robin (variant 1..k, then again), one fresh process each,
``nice -n 19``. The load is read before each run (waits up to ``--wait`` s for it
to fall to 2); a record is a reference only if the load was <= 2 before AND after.
The summary gives, per variant, the median over the rounds of the warm time per
step and the spread; spread > 5 % flags the variant.
"""

import argparse
import datetime
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--round0", type=int, default=0)
    ap.add_argument("--wait", type=int, default=120)
    ap.add_argument("--variants", nargs="*")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import cases

    variants = args.variants or cases.CASES[args.case][0]("full")
    out = HERE / "results" / f"{datetime.date.today()}_full_{args.case}.jsonl"
    for rnd in range(args.round0, args.round0 + args.rounds):
        for v in variants:
            t0 = time.time()
            while os.getloadavg()[0] > 2.0 and time.time() - t0 < args.wait:
                time.sleep(5)
            before = os.getloadavg()[0]
            if before > 2.0:  # never record a non-reference timing here
                print(rnd, v, "SKIPPED load", round(before, 2), flush=True)
                continue
            proc = subprocess.run(
                [
                    "nice",
                    "-n",
                    "19",
                    sys.executable,
                    str(HERE / "run.py"),
                    args.case,
                    "--variant",
                    v,
                    "--size",
                    "full",
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "MPLBACKEND": "Agg"},
            )
            after = os.getloadavg()[0]
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
            rec = (
                json.loads(line[-1])
                if line
                else {"case": args.case, "variant": v, "error": proc.stderr[-500:]}
            )
            rec.update(
                round=rnd,
                load_before=round(before, 2),
                load_after=round(after, 2),
                timing_is_reference=before <= 2.0 and after <= 2.0,
            )
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(rnd, v, rec.get("us_per_step"), before, after, flush=True)


def summary(path):
    rows = [json.loads(ln) for ln in open(path)]
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    res = {}
    for v, rs in by.items():
        ok = [r for r in rs if r.get("timing_is_reference") and "us_per_step" in r]
        key = "us_per_step"
        vals = [r[key] for r in ok]
        res[v] = {
            "n_ref": len(ok),
            "n_all": len(rs),
            "median_us_per_step": statistics.median(vals) if vals else None,
            "spread": (max(vals) - min(vals)) / statistics.median(vals)
            if len(vals) > 1
            else None,
        }
    return res


if __name__ == "__main__":
    main()
