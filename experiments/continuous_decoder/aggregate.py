"""Seed aggregation (mean +- std) per problem, encoder, lambda, pooling, mesh.

Reads ``runs/*/metrics.json`` + ``config.json`` only; writes
``article_assets/aggregate.csv`` and ``aggregate.json``.

    PYTHONPATH=. python experiments/continuous_decoder/aggregate.py
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from experiments.continuous_decoder import common as C

OUT = C.ROOT / "article_assets"

FIELDS = {
    "recon": lambda m: m["X1_reconstruction"]["homogeneous_mass_mean"],
    "galerkin": lambda m: m["X2_online"]["galerkin_mean"]["mean"],
    "lspg": lambda m: m["X2_online"]["lspg_mean"]["mean"],
    "galerkin_zero": lambda m: m["X2_online"].get("galerkin_zero", {"mean": np.nan})["mean"],
    "lspg_zero": lambda m: m["X2_online"].get("lspg_zero", {"mean": np.nan})["mean"],
    "galerkin_warm": lambda m: m["X2_online"]["galerkin_warm"]["mean"],
    "lspg_warm": lambda m: m["X2_online"]["lspg_warm"]["mean"],
    "galerkin_conv": lambda m: m["X2_online"]["galerkin_mean"]["converged_fraction"],
    "lspg_conv": lambda m: m["X2_online"]["lspg_mean"]["converged_fraction"],
    "galerkin_iters": lambda m: m["X2_online"]["galerkin_mean"]["iterations_mean"],
    "lspg_iters": lambda m: m["X2_online"]["lspg_mean"]["iterations_mean"],
    "lspg_energy": lambda m: (
        m["lspg_energy"]["mean"]["mean"] if "lspg_energy" in m else np.nan
    ),
    "lspg_energy_conv": lambda m: (
        m["lspg_energy"]["mean"]["converged_fraction"] if "lspg_energy" in m else np.nan
    ),
    "r2": lambda m: m["X3_latent_chart"]["r2_mean"],
    "cond_max": lambda m: m["X3_latent_chart"]["cond_max"],
    "train_time": lambda m: m["X7_cost"]["train_time"],
    "online_galerkin_s": lambda m: m["X2_online"]["galerkin_mean"][
        "time_online_per_solve"
    ],
    "online_lspg_s": lambda m: m["X2_online"]["lspg_mean"]["time_online_per_solve"],
    "compile_s": lambda m: m["X2_online"]["galerkin_mean"]["time_compile_estimate"],
    "fom_s": lambda m: m["X7_cost"]["fom_time_per_solve"],
}


def decoder_runs():
    """``(config, metrics, folder)`` of every finished decoder run."""
    for folder in sorted(C.RUNS.glob("*")):
        mpath, cpath = folder / "metrics.json", folder / "config.json"
        if not mpath.exists() or not cpath.exists():
            continue
        m = json.loads(mpath.read_text())
        if "X2_online" not in m:
            continue
        extra = folder / "metrics_lspg_energy.json"
        if extra.exists():
            m["lspg_energy"] = json.loads(extra.read_text())
        yield json.loads(cpath.read_text()), m, folder


def group_key(cfg: dict) -> tuple:
    mesh = C.mesh_tag(cfg["mesh"])
    return (
        cfg["problem"],
        cfg["encoder"],
        float(cfg["lambda_mu"]),
        cfg["pooling"],
        mesh,
    )


def aggregate() -> list[dict]:
    groups = defaultdict(list)
    for cfg, m, folder in decoder_runs():
        groups[group_key(cfg)].append(m)
    rows = []
    for key, items in sorted(groups.items()):
        row = dict(zip(("problem", "encoder", "lambda_mu", "pooling", "mesh"), key))
        row["n_seeds"] = len(items)
        for name, get in FIELDS.items():
            vals = np.array([get(m) for m in items], dtype=float)
            row[f"{name}_mean"] = float(np.nanmean(vals))
            row[f"{name}_std"] = float(np.nanstd(vals))
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    C.write_csv(OUT / "aggregate.csv", rows)
    (OUT / "aggregate.json").write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    for r in aggregate():
        print(
            r["problem"],
            r["encoder"],
            r["lambda_mu"],
            r["pooling"],
            r["mesh"],
            r["n_seeds"],
            f"recon {r['recon_mean']:.2e}+-{r['recon_std']:.1e}",
            f"gal {r['galerkin_mean']:.2e}+-{r['galerkin_std']:.1e}",
            f"lspg {r['lspg_mean']:.2e}+-{r['lspg_std']:.1e}",
        )
