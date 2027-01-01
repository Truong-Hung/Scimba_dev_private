"""Reload a trained run and solve for a new mu (no training), compared to a FOM solve.

    PYTHONPATH=. python experiments/continuous_decoder/load_and_solve.py \
        experiments/continuous_decoder/runs/<run> --mu 0.1 -0.2 [--projection lspg] [--fmt pth]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import scimba
from experiments.continuous_decoder import common as C
from scimba_jax.rom.manifold.continuous_io import load_model
from scimba_jax.rom.nonlinear import NonlinearROM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mu", type=float, nargs="+", required=True)
    ap.add_argument("--projection", default="galerkin", choices=["galerkin", "lspg"])
    ap.add_argument("--fmt", default="npz", choices=["npz", "pth"])
    ap.add_argument(
        "--last", action="store_true", help="last checkpoint instead of best"
    )
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    problem = C.make_problem(cfg["problem"], cfg["mesh"])
    mu = scimba.xp.asarray(args.mu)
    free = problem.free(mu)
    manifold, encoder, spec = load_model(
        run, problem.shared, free, args.fmt, not args.last
    )
    # `build` reads training parameters for the residual scale and the mean
    # start (20 FOM snapshots of the stored training split; no training)
    train = scimba.xp.asarray(np.asarray(cfg["splits"]["train"])[:20])
    start = time.perf_counter()
    snaps = problem.snapshots(train)
    rom = NonlinearROM.build(
        problem,
        None,
        train,
        snapshots=snaps,
        manifold=manifold,
        projection=args.projection,
        hyper_reduction="none",
        n_iterates=0,
    )
    t_build = time.perf_counter() - start
    z, report = rom.solve_pure(mu, initial="mean")
    u = np.asarray(rom.field(z, mu).dofs())
    fom, _ = problem.solve(mu)
    fom = np.asarray(fom.dofs() if hasattr(fom, "dofs") else fom).reshape(-1)
    mass = C.mass_matrix(problem)
    err = C.rel_errors(u[None], fom[None], mass)[0]
    print(f"run {run.name} ({cfg['problem']}, {cfg['encoder']}), mu = {args.mu}")
    print(
        f"z* = {np.asarray(z)}, converged {bool(report.converged)}, iterations {int(report.n_iter)}"
    )
    print(
        f"relative L2 (mass) error vs FOM: {err:.3e}   (model set-up {t_build:.1f} s)"
    )


if __name__ == "__main__":
    main()
