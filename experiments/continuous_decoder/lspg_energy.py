"""Post-hoc LSPG in the energy metric (no retraining): reload each finished run.

The default LSPG metric is the inverse L2 mass, ``||R||_{M^{-1}}``. For a
diffusion operator ``K`` this weights the high-frequency residual by ~ h^-2,
and on a nonlinear manifold its minimiser is far from the best L2 fit
(measured on P1: 0.16 vs 0.016 for Galerkin, warm start included). With
``Y = K_0^{-1}`` (``InnerProduct.energy`` of the scheme at the centre of the
box) LSPG minimises the error in the energy norm of ``K_0`` (exactly for
P1 / P3, whose operator does not depend on mu).

Writes ``metrics_lspg_energy.json`` in each decoder run folder and
``runs/<ts>_<P>_podlspgenergy/metrics.json`` (POD-LSPG, same metric).

    PYTHONPATH=. python experiments/continuous_decoder/lspg_energy.py
"""

from __future__ import annotations

import json
import time

import numpy as np

import scimba
from experiments.continuous_decoder import common as C
from experiments.continuous_decoder.aggregate import decoder_runs
from experiments.continuous_decoder.run import _run_dir
from scimba_jax.rom.basis import POD
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.manifold.continuous_io import load_model
from scimba_jax.rom.nonlinear import NonlinearROM
from tests.test_jax.helpers import rom_continuous_cases as cc

_CACHE = {}


def _problem(name, mesh):
    key = (name, C.mesh_tag(mesh))
    if key not in _CACHE:
        problem = C.make_problem(name, mesh)
        cfg = C.PROBLEMS[name]
        sets = C.splits(name, cfg["n_train"], cfg["n_val"], cfg["n_test"])
        data = C.fom_data(name, problem, mesh, sets)
        low, high = (np.asarray(v) for v in cc.BOXES[name])
        centre = scimba.xp.asarray((low + high) / 2)
        metric = InnerProduct.energy(problem.scheme(centre))
        _CACHE[key] = (problem, sets, data, C.mass_matrix(problem), metric)
    return _CACHE[key]


def _solve(problem, manifold, sets, data, mass, metric, warm):
    nb = min(20, len(sets["train"]))
    rom = NonlinearROM.build(
        problem,
        None,
        scimba.xp.asarray(sets["train"][:nb]),
        snapshots=scimba.xp.asarray(data["train"]["homogeneous"][:nb].T),
        manifold=manifold,
        projection="lspg",
        hyper_reduction="none",
        residual_metric=metric,
        n_iterates=0,
    )
    test = scimba.xp.asarray(sets["test"])
    out = {}
    starts = [("mean", "mean"), ("warm", warm)]
    if problem.build is cc.build_p2:  # cost: P2 solves hit the 30-step cap
        starts = starts[:1]
    for label, init in starts:
        t0 = time.perf_counter()
        z, rep = C.solve_chunks(rom, test, init)
        z = scimba.block_until_ready(z)
        t = time.perf_counter() - t0
        u = np.stack([np.asarray(rom.field(zi, mu).dofs()) for zi, mu in zip(z, test)])
        err = C.rel_errors(u, data["test"]["full"], mass)
        out[label] = {
            "mean": float(err.mean()),
            "std": float(err.std()),
            "max": float(err.max()),
            "converged_fraction": float(np.mean(np.asarray(rep.converged))),
            "iterations_mean": float(np.mean(np.asarray(rep.n_iter))),
            "time_first_call": t,
            "error": err.tolist(),
        }
    return out


def main():
    for cfg, m, folder in list(decoder_runs()):
        target = folder / "metrics_lspg_energy.json"
        if target.exists():
            continue
        problem, sets, data, mass, metric = _problem(cfg["problem"], cfg["mesh"])
        free = problem.free(scimba.xp.asarray(sets["train"][0]))
        manifold, enc, _ = load_model(folder, problem.shared, free)
        warm = scimba.xp.asarray(
            json.loads((folder / "per_mu.json").read_text())["z_encoded"]
        )
        res = _solve(problem, manifold, sets, data, mass, metric, warm)
        C.write_json(
            target, {"metric": "energy of the scheme at the box centre", **res}
        )
        print(folder.name, f"LSPG-energy {res['mean']['mean']:.3e}", flush=True)
    for name in C.PROBLEMS:
        if not any(C.RUNS.glob(f"*_{name}_podbaseline")):
            continue
        run = _run_dir(f"{name}_podlspgenergy")
        if (run / "metrics.json").exists():
            continue
        problem, sets, data, mass, metric = _problem(name, C.PROBLEMS[name]["mesh"])
        snaps = scimba.xp.asarray(data["train"]["homogeneous"].T)
        free = problem.free(scimba.xp.asarray(sets["train"][0]))
        rows = []
        for r in (1, 2, 4, 8, 16) if name == "P2" else range(1, 17):
            basis = POD(r=r, space=problem.shared).build(snaps)
            try:
                from scimba_jax.rom.linear import _check_no_zero_mode

                _check_no_zero_mode(basis.full_modes(), basis.reduced_mask())
            except ValueError:
                break
            man = cc.pod_manifold(problem, basis, free)
            res = _solve(problem, man, sets, data, mass, metric, "mean")
            rows.append(
                {
                    "projection": "lspg_energy",
                    "r": r,
                    "mean": res["mean"]["mean"],
                    "std": res["mean"]["std"],
                    "converged_fraction": res["mean"]["converged_fraction"],
                }
            )
            print(name, "POD-LSPG-energy", r, f"{res['mean']['mean']:.3e}", flush=True)
        C.write_csv(run / "figures" / "pod_lspg_energy.csv", rows)
        C.write_json(run / "metrics.json", {"problem": name, "rows": rows})
        C.write_json(run / "env.json", C.environment())


if __name__ == "__main__":
    main()
