# ruff: noqa: D102, D103, E501
"""Driver: ``python run.py CASE [--variant V] [--size tiny|full] [--out DIR]``.

Without ``--variant`` every variant of the case runs in its own process (fresh
``ru_maxrss``), one after the other, ``nice -n 19``. One JSON line per variant.
Results are appended to ``results/<date>_<size>.jsonl`` when ``--out`` is given
(default ``results``). Run from anywhere; one run at a time; ``MPLBACKEND=Agg``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["c1", "c2", "c3", "c5"])
    ap.add_argument("--variant")
    ap.add_argument("--size", choices=["tiny", "full"], default="tiny")
    ap.add_argument("--out", default=str(common.HERE / "results"))
    args = ap.parse_args()
    import cases

    variants, run = cases.CASES[args.case]
    if args.variant is None:
        records = common.run_variants_in_subprocesses(
            __file__, args.case, variants(args.size), args.size
        )
        out = pathlib.Path(args.out)
        out.mkdir(exist_ok=True)
        path = out / f"{datetime.date.today()}_{args.size}.jsonl"
        with path.open("a") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
                print(json.dumps(r))
        return
    rec = {
        "case": args.case,
        "variant": args.variant,
        "size": args.size,
        **common.machine_info(),
        **run(args.variant, args.size),
    }
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
