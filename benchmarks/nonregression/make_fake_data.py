"""Populate the archive with synthetic runs, to exercise the tooling.

Running the real benchmarks takes hours, so the archiving and reporting
scripts are developed and checked against fabricated results instead. The
scenarios below deliberately cover every case the report must handle:

* a clear loss regression on one solver (ENG, between 1.1.0 and 1.2.0);
* a benchmark that did not exist yet in the oldest version (``heat_1d``);
* a whole benchmark *family* added later (``neural_operators``);
* a dataset whose configuration changed (hidden layer sizes 32 -> 64), so the
  two versions have nothing comparable for it;
* a run with fewer epochs than the others (the ``test`` mode dev run), so the
  largest epoch counts have no counterpart;
* a differing number of repetitions, shown in the "runs A/B" column;
* a second, GPU machine, to exercise the machine selector;
* a failed dev run: a solver raising an exception on one dataset, and a
  crash in another family, which leave no row in the results and are recorded
  in the metadata as ``archive.py`` does from the run log;
* releases: every run but the last is a dev run attached to a release in
  ``releases.json``, as ``attach.py`` does, one of them with ``--force`` and
  one not confirmed against its tag yet.

Several of these end up displayed as "data not available" cells.

Every run written here carries ``"fake": true`` in its metadata, and so does
every attachment in ``releases.json``, so that the report can show a banner
and ``make clean-fake`` can remove them.

Usage::

    python make_fake_data.py [--out DIR] [--force] [--clean-only]
"""

import argparse
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from benchopt.results import save_results

from common import (
    BACKENDS,
    DEV,
    RESULTS_DIR,
    load_releases,
    machine_details,
    machine_slug,
    save_releases,
)

#: Per-solver (initial loss, decay per doubling of the epoch count, seconds per
#: epoch), for each benchmark family.
SOLVERS = {
    "pinns": {
        "PINN[optimizer=Adam]": (95.0, 0.93, 0.004),
        "PINN[optimizer=SS-BFGS]": (95.0, 0.55, 0.011),
        "PINN[optimizer=ENG]": (95.0, 0.18, 0.055),
    },
    "neural_operators": {
        "FNO[optimizer=Adam]": (12.0, 0.80, 0.030),
        "DeepONet[optimizer=Adam]": (18.0, 0.86, 0.022),
    },
}

#: benchopt records ``stop_val``, which the scimba solvers pass straight to
#: ``solve(epochs=...)``; it starts at 0 (the untrained loss) and doubles.
EPOCHS_FULL = [0, 1, 2, 4, 8, 16, 32, 64, 128]
EPOCHS_TEST = [0, 1, 2, 4, 8]

#: Datasets as (base name, benchopt parameters). The parameters end up inside
#: ``dataset_name``, exactly as benchopt writes them, so that a configuration
#: change makes the two versions genuinely non-comparable.
LAPLACIAN_2D_32 = ("laplacian_2d_square_weak_bc", {"hidden_layer_sizes": "[32, 32]"})
LAPLACIAN_2D_64 = ("laplacian_2d_square_weak_bc", {"hidden_layer_sizes": "[64, 64]"})
LAPLACIAN_4D = ("laplacian_4d_hypercube_strong_bc", {})
BI_MATERIAL = ("bi_material_electrostatic", {})
HEAT_1D = ("heat_1d", {})
DARCY_2D = ("darcy_2d", {})

PINNS_V1 = [LAPLACIAN_2D_32, LAPLACIAN_4D, BI_MATERIAL]
PINNS_V2 = [LAPLACIAN_2D_32, LAPLACIAN_4D, BI_MATERIAL, HEAT_1D]
PINNS_V3 = [LAPLACIAN_2D_64, LAPLACIAN_4D, BI_MATERIAL, HEAT_1D]

MACHINE_LAPTOP = {
    "platform": "Darwin",
    "platform-architecture": "arm64",
    "platform-release": "24.6.0",
    "system-cpus": 10,
    "system-processor": "Apple M1 Pro",
    "system-ram (GB)": 32,
    "version-cuda": None,
    "version-numpy": "2.1.3",
    "version-scipy": "1.14.1",
    "env-OMP_NUM_THREADS": None,
}
MACHINE_GPU = {
    "platform": "Linux",
    "platform-architecture": "x86_64",
    "platform-release": "6.8.0-45-generic",
    "system-cpus": 64,
    "system-processor": "AMD EPYC 7543 32-Core Processor",
    "system-ram (GB)": 512,
    # as benchopt records it, from nvidia-smi: "<GPU name>: cuda_<version>"
    "version-cuda": "NVIDIA H100 80GB HBM3: cuda_12.4",
    "version-numpy": "2.1.3",
    "version-scipy": "1.14.1",
    "env-OMP_NUM_THREADS": "8",
}

SCENARIOS = [
    dict(  # oldest release: only PINNs, and heat_1d does not exist yet
        label="f1a0000", release="1.0.0", machine=MACHINE_LAPTOP, mode="full",
        days_ago=90, time_factor=1.0, loss_factors={}, n_reps=2,
        families={"pinns": PINNS_V1}, epochs=EPOCHS_FULL,
    ),
    dict(  # heat_1d and the whole neural_operators family appear here
        label="f1b0000", release="1.1.0", machine=MACHINE_LAPTOP, mode="full",
        days_ago=60, time_factor=0.97,
        loss_factors={"PINN[optimizer=ENG]": 0.7}, n_reps=2,
        families={"pinns": PINNS_V2, "neural_operators": [DARCY_2D]},
        epochs=EPOCHS_FULL,
    ),
    dict(  # ENG regressed badly, everything got slower, and the 2D dataset was
           # reconfigured (32 -> 64 hidden units), making it non-comparable;
           # attached against develop, the release is not tagged yet
        label="f1c0000", release="1.2.0", machine=MACHINE_LAPTOP, mode="full",
        pending=True,
        days_ago=20, time_factor=1.18,
        loss_factors={"PINN[optimizer=ENG]": 55.0}, n_reps=2,
        families={"pinns": PINNS_V3, "neural_operators": [DARCY_2D]},
        epochs=EPOCHS_FULL,
    ),
    dict(  # same release on another machine: exercises the machine selector,
           # and a run attached with --force
        label="f1c0000", release="1.2.0", machine=MACHINE_GPU,
        forced=["jax/pinns: 1 file(s) differ between its commit f1c0000 and "
                "v1.2.0: src/scimba_jax/optimizers.py"], mode="full",
        days_ago=19, time_factor=0.35,
        loss_factors={"PINN[optimizer=ENG]": 48.0}, n_reps=2,
        families={"pinns": PINNS_V3, "neural_operators": [DARCY_2D]},
        epochs=EPOCHS_FULL,
    ),
    dict(  # dev run in test mode: fewer epochs, and more repetitions; ENG
           # raises on heat_1d and DeepONet crashes the neural operators' run
        label="a1b2c3d", machine=MACHINE_LAPTOP, mode="test",
        days_ago=1, time_factor=1.05,
        loss_factors={"PINN[optimizer=ENG]": 0.9}, n_reps=3,
        families={"pinns": PINNS_V3, "neural_operators": [DARCY_2D]},
        epochs=EPOCHS_TEST,
        failures={
            "pinns": ([("heat_1d", "PINN[optimizer=ENG]", "error")], []),
            "neural_operators": (
                [("darcy_2d", "DeepONet[optimizer=Adam]", "crashed")],
                ["[run_test_darcy_2d] Segmentation fault (core dumped)"],
            ),
        },
    ),
]


def dataset_name(base, params):
    """Format a dataset name the way benchopt does for parametrized datasets."""
    if not params:
        return base
    inner = ", ".join(f"{k}={v}" for k, v in params.items())
    return f"{base}[{inner}]"


def build_dataframe(scenario, family, backend, rng):
    """Build one benchopt-shaped result DataFrame for a fake run.

    Args:
        scenario: one entry of :data:`SCENARIOS`.
        family: the benchmark family, e.g. ``"pinns"``.
        backend: ``"jax"`` or ``"torch"``.
        rng: the random generator producing the run-to-run noise.

    Returns:
        A DataFrame with the columns benchopt writes in its result parquets.
    """
    rows = []
    # torch and jax do not converge identically; keep them distinguishable.
    backend_factor = 1.0 if backend == "jax" else 1.4
    # a failed solver leaves no row at all, as with benchopt
    entries, _ = scenario.get("failures", {}).get(family, ([], []))
    failed = {(dataset, solver) for dataset, solver, _ in entries}

    for base, params in scenario["families"][family]:
        for solver, (loss0, decay, sec_per_epoch) in SOLVERS[family].items():
            if (dataset_name(base, params), solver) in failed:
                continue
            factor = scenario["loss_factors"].get(solver, 1.0)
            for epochs in scenario["epochs"]:
                for idx_rep in range(scenario["n_reps"]):
                    # epochs == 0 is the untrained network: no decay, no time.
                    decayed = decay ** np.log2(epochs) if epochs else 1.0
                    loss = (
                        loss0 * decayed * factor * backend_factor
                        * (1 + 0.01 * rng.standard_normal())
                    )
                    duration = (
                        epochs
                        * sec_per_epoch
                        * scenario["time_factor"]
                        * (1 + 0.08 * rng.standard_normal())
                    )
                    rows.append({
                        "objective_name": f"{family}_benchmarks",
                        "dataset_name": dataset_name(base, params),
                        "solver_name": solver,
                        "stop_val": epochs,
                        "idx_rep": idx_rep,
                        "time": max(duration, 1e-4),
                        "objective_value": float(loss),
                        "sampling_strategy": "Iteration",
                        **scenario["machine"],
                    })
    return pd.DataFrame(rows)


def run_status(scenario, family):
    """The run information ``archive.py`` reads from a family's run log."""
    entries, make_errors = scenario.get("failures", {}).get(family, ([], []))
    failures = [
        {"dataset": dataset, "objective": f"{family}_benchmarks", "solver": solver,
         "status": status, "count": scenario["n_reps"]}
        for dataset, solver, status in entries
    ]
    failed = bool(failures or make_errors)
    return {
        "status": "failed" if failed else "ok",
        "exit_code": 2 if make_errors else 0,
        "failures": failures,
        "make_errors": make_errors,
    }


def write_run(scenario, family, backend, out_dir, rng):
    """Write the parquet and the metadata of one fake run into the archive.

    Args:
        scenario: one entry of :data:`SCENARIOS`.
        family: the benchmark family, e.g. ``"pinns"``.
        backend: ``"jax"`` or ``"torch"``.
        out_dir: root of the archive.
        rng: the random generator producing the run-to-run noise.

    Returns:
        The :class:`~pathlib.Path` of the directory that was written.
    """
    df = build_dataframe(scenario, family, backend, rng)
    date = (datetime.now() - timedelta(days=scenario["days_ago"])).isoformat()
    df["run_date"] = date

    run_dir = (
        Path(out_dir) / DEV / scenario["label"]
        / machine_slug(df) / backend / family
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    save_results(df, run_dir / "benchopt_run_fake.parquet", uniquify=False)

    metadata = {
        "kind": DEV,
        "label": scenario["label"],
        "backend": backend,
        "benchmark": family,
        "machine": machine_slug(df),
        "machine_details": machine_details(df),
        "mode": scenario["mode"],
        "date": date,
        "git_commit": scenario["label"],
        "git_branch": "main" if "release" in scenario else "feature/xyz",
        "git_dirty": False,
        "run": run_status(scenario, family),
        "fake": True,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return run_dir


def attach_releases(out_dir):
    """Attach the scenarios naming a release to it, as ``attach.py`` does.

    Args:
        out_dir: root of the archive.
    """
    releases = load_releases(out_dir)
    for scenario in SCENARIOS:
        if "release" not in scenario:
            continue
        version = scenario["release"]
        release = releases.setdefault(version, {"tag": f"v{version}", "runs": []})
        machine = machine_slug(pd.DataFrame([scenario["machine"]]))
        release["runs"] = [run for run in release["runs"]
                           if (run["label"], run["machine"])
                           != (scenario["label"], machine)]
        release["runs"].append({
            "label": scenario["label"],
            "machine": machine,
            "commit": scenario["label"],
            "families": sorted(f"{backend}/{family}" for backend in BACKENDS
                               for family in scenario["families"]),
            "attached": datetime.now().isoformat(timespec="seconds"),
            "ref": "develop",
            "ref_commit": "dddd000",
            "tag_commit": None if scenario.get("pending") else "eeee000",
            "forced": scenario.get("forced", []),
            "fake": True,
        })
    save_releases(releases, out_dir)


def remove_fake_attachments(out_dir):
    """Remove the fake attachments from ``releases.json``, keeping the others.

    Args:
        out_dir: root of the archive.

    Returns:
        The number of attachments removed.
    """
    releases = load_releases(out_dir)
    removed = 0
    for release in releases.values():
        kept = [run for run in release["runs"] if not run.get("fake")]
        removed += len(release["runs"]) - len(kept)
        release["runs"] = kept
    save_releases(releases, out_dir)
    return removed


def prune_empty_dirs(root):
    """Remove the directories left empty after fake runs were deleted."""
    for path in sorted(root.rglob("*"), key=lambda p: -len(p.parts)):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def main():
    """Write every scenario of :data:`SCENARIOS` into the archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=RESULTS_DIR, type=Path, help="root of the archive"
    )
    parser.add_argument(
        "--force", action="store_true", help="remove existing fake runs first"
    )
    parser.add_argument(
        "--clean-only", action="store_true",
        help="remove the fake runs without writing new ones",
    )
    args = parser.parse_args()

    if args.force or args.clean_only:
        removed = 0
        for meta_path in Path(args.out).glob("*/*/*/*/*/metadata.json"):
            # Only ever delete synthetic runs: real archived results live here
            # too, and they are the point of the whole directory.
            if json.loads(meta_path.read_text()).get("fake"):
                shutil.rmtree(meta_path.parent)
                removed += 1
        prune_empty_dirs(Path(args.out))
        print(f"removed {removed} fake run(s) and "
              f"{remove_fake_attachments(args.out)} fake attachment(s)")
    if args.clean_only:
        return

    rng = np.random.default_rng(0)
    for scenario in SCENARIOS:
        for backend in BACKENDS:
            for family in scenario["families"]:
                print(f"wrote {write_run(scenario, family, backend, args.out, rng)}")
    attach_releases(args.out)
    print(f"attached the release scenarios in {Path(args.out) / 'releases.json'}")


if __name__ == "__main__":
    main()
