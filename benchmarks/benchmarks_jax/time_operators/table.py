# ruff: noqa: D102, D103, E501
"""Reference = load before <= 2 and (the run itself raises the load).

Markdown table of a ``results/*_full_<case>.jsonl``: ``python table.py FILE...``."""

import json
import statistics
import sys


def main():
    for path in sys.argv[1:]:
        by = {}
        for ln in open(path):
            r = json.loads(ln)
            by.setdefault(r["variant"], []).append(r)
        print(f"\n### {path}\n")
        print(
            "| variant | refs/runs | median us/step | spread | ns/item-step | compile s | cold compiles | temp MB | rss MB | flag |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|")
        for v, rs in by.items():
            ok = [
                r for r in rs if r.get("load_before", 9) <= 2.0 and "us_per_step" in r
            ]
            if not ok:
                extra = (
                    rs[0].get("compiles") or rs[0].get("python_call_n1_us_median") or ""
                )
                print(
                    f"| {v} | {len(rs)} | - | - | - | - | - | - | - | {extra if not isinstance(extra, dict) else json.dumps(extra)} |"
                )
                continue
            med = statistics.median(r["us_per_step"] for r in ok)
            spread = (
                max(r["us_per_step"] for r in ok) - min(r["us_per_step"] for r in ok)
            ) / med
            npp = [r["ns_per_item_step"] for r in ok if "ns_per_item_step" in r]
            ct = statistics.median(r.get("compile_time_s", float("nan")) for r in ok)
            mem = ok[0].get("memory", {}).get("temp_bytes")
            flag = "SPREAD>5%" if spread > 0.05 else ""
            print(
                f"| {v} | {len(ok)}/{len(rs)} | {med:.4g} | {spread:.1%} | {statistics.median(npp):.4g} | {ct:.2f} | {ok[0].get('compiles_cold')} | {mem / 1e6 if mem else float('nan'):.3g} | {ok[0].get('maxrss_mb')} | {flag} |"
                if npp
                else f"| {v} | {len(ok)}/{len(rs)} | {med:.4g} | {spread:.1%} | - | {ct:.2f} | {ok[0].get('compiles_cold')} | {mem / 1e6 if mem else float('nan'):.3g} | {ok[0].get('maxrss_mb')} | {flag} |"
            )


main()
