"""Shared pieces of the continuous-decoder experiments (problems, data, tracking).

Every number of a run is written to its folder (``metrics.json``); plots are
made from those files only (``make_article_assets.py``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import scimba
from tests.test_jax.helpers import rom_continuous_cases as cc

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
RUNS = ROOT / "runs"
DATA = ROOT / "data"
INDEX = ROOT / "results_index.csv"

#: Problem settings of the experiments (mesh, splits, r, seeds of the splits).
PROBLEMS = {
    "P1": {
        "mesh": {"n_nodes": 65},
        "r": 2,
        "steps": 8000,
        "n_train": 100,
        "n_val": 20,
        "n_test": 50,
    },
    "P2": {
        "mesh": {"n_nodes": 65},
        "r": 4,
        "steps": 8000,
        "n_train": 400,
        "n_val": 50,
        "n_test": 50,
    },
    "P3": {
        "mesh": {"mesh_size": 0.05},
        "r": 1,
        "steps": 12000,
        "n_train": 20,
        "n_val": 5,
        "n_test": 10,
    },
}


def make_problem(name: str, mesh: dict):
    """The ``ParametricProblem`` of a benchmark on a mesh."""
    if name == "P1":
        return cc.p1(int(mesh["n_nodes"]))
    if name == "P2":
        return cc.p2(int(mesh["n_nodes"]))
    if name == "P3":
        return cc.p3(float(mesh["mesh_size"]))
    raise ValueError(name)


def splits(name: str, n_train: int, n_val: int, n_test: int) -> dict:
    """Train (Latin hypercube), validation and test parameters (fixed seeds)."""
    train = np.asarray(cc.latin_hypercube(name, 100, n_train))
    val = np.asarray(cc.uniform(name, 101, n_val))
    test = np.asarray(cc.uniform(name, 102, n_test))
    if name == "P2":
        test = np.concatenate([np.asarray(cc.P2_TEST), test[: n_test - 3]])
    return {"train": train, "val": val, "test": test}


def mesh_tag(mesh: dict) -> str:
    return "_".join(f"{k}{v}" for k, v in sorted(mesh.items()))


def fom_data(name: str, problem, mesh: dict, sets: dict) -> dict:
    """FOM snapshots of every split (cached in ``data/``).

    Returns:
        ``{split: {"mus", "full" (n, N), "homogeneous" (n, N), "time"}}``.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}_{mesh_tag(mesh)}.npz"
    key = hashlib.sha256(
        b"".join(np.ascontiguousarray(sets[s]).tobytes() for s in sorted(sets))
    ).hexdigest()
    if path.exists():
        data = np.load(path, allow_pickle=False)
        if str(data["key"]) == key:
            return {
                s: {
                    "mus": data[f"{s}_mus"],
                    "full": data[f"{s}_full"],
                    "homogeneous": data[f"{s}_hom"],
                }
                for s in sets
            } | {"time_per_solve": float(data["time_per_solve"])}
    out, arrays, times = {}, {"key": key}, []
    for s, mus in sets.items():
        start = time.perf_counter()
        # chunks: a batched assembled FOM solve holds one sparse system per member
        hom = np.concatenate(
            [
                np.asarray(
                    problem.snapshots(scimba.xp.asarray(mus[i : i + 10])).values
                ).T
                for i in range(0, len(mus), 10)
            ]
        )
        lift = np.stack(
            [np.asarray(problem.lifting(scimba.xp.asarray(m))) for m in mus]
        )
        times.append((time.perf_counter() - start) / len(mus))
        out[s] = {"mus": mus, "full": hom + lift, "homogeneous": hom}
        arrays |= {f"{s}_mus": mus, f"{s}_full": hom + lift, f"{s}_hom": hom}
    arrays["time_per_solve"] = float(np.median(times))
    np.savez(path, **arrays)
    out["time_per_solve"] = float(np.median(times))
    return out


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def environment() -> dict:
    """``env.json``: commit, dirty flag, versions, device, lock hash, command."""
    import jax
    import optax

    try:
        import jaxlib

        jaxlib_version = jaxlib.__version__
    except Exception:  # noqa: BLE001
        jaxlib_version = "unknown"
    try:
        import torch

        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    lock = REPO / "uv.lock"
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "jax": jax.__version__,
        "jaxlib": jaxlib_version,
        "optax": optax.__version__,
        "torch": torch_version,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "device": str(jax.devices()[0]),
        "x64": bool(jax.config.read("jax_enable_x64")),
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()
        if lock.exists()
        else None,
        "command": " ".join(sys.argv),
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_default))
    tmp.replace(path)


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


INDEX_FIELDS = [
    "run",
    "problem",
    "encoder",
    "lambda_mu",
    "pooling",
    "seed",
    "r",
    "n_dof",
    "recon_test_mean",
    "galerkin_mean",
    "lspg_mean",
    "galerkin_converged",
    "lspg_converged",
    "train_time",
    "commit",
    "path",
]


def append_index(row: dict) -> None:
    """One row of ``results_index.csv`` (append-only)."""
    new = not INDEX.exists()
    with INDEX.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def mass_matrix(problem) -> np.ndarray:
    """The dense L2 mass of the FE space (experiments: N <= ~5000)."""
    from scimba_jax.rom.hyperreduction.operator_eim import l2_product

    inner = l2_product((problem.shared,))
    n = int(problem.shared.n_nodes_total)
    return np.asarray(inner.apply(scimba.xp.eye(n)))


def rel_errors(a: np.ndarray, b: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Row-wise ``||a - b||_M / ||b||_M``."""
    d = a - b
    num = np.sqrt(np.einsum("ij,jk,ik->i", d, mass, d))
    den = np.sqrt(np.einsum("ij,jk,ik->i", b, mass, b))
    return num / den


def exact_at_nodes(name: str, coords: np.ndarray, mus: np.ndarray) -> np.ndarray | None:
    """The exact solution at the DOFs (P1, P3), or None (P2)."""
    if name == "P1":
        return np.stack(
            [np.asarray(cc.p1_exact_np(coords[:, 0], coords[:, 1], m)) for m in mus]
        )
    if name == "P3":
        return np.stack(
            [np.asarray(cc.p3_exact_np(coords[:, 0], coords[:, 1], m)) for m in mus]
        )
    return None


def solve_chunks(rom, mus, initial=None, chunk: int = 10):
    """``rom.solve_batch`` in chunks of ``chunk`` (bounded memory; same program
    for every full chunk). Returns ``(z (B, r), report)`` with stacked fields."""
    import jax

    zs, reps = [], []
    n = int(mus.shape[0])
    for i in range(0, n, chunk):
        init = initial
        if initial is not None and not isinstance(initial, str):
            arr = scimba.xp.asarray(initial)
            init = arr[i : i + chunk] if arr.ndim == 2 else arr
        z, rep = rom.solve_batch(mus[i : i + chunk], return_report=True, initial=init)
        zs.append(z)
        reps.append(rep)
    z = scimba.xp.concatenate(zs)
    rep = jax.tree_util.tree_map(
        lambda *a: scimba.xp.concatenate([scimba.xp.atleast_1d(x) for x in a]), *reps
    )
    return z, rep
