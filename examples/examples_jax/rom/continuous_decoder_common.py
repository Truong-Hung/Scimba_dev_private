"""Shared driver of the continuous-decoder validation runs (phase C1).

Used by ``continuous_decoder_{poisson,anisotropic,annulus}.py``. For one
problem: FOM snapshots (train / held-out test), POD-Galerkin and POD-LSPG for
``r = 1..16`` (the full-decode route of a linear feature map, equal to the
linear ROM: test T3), then the continuous decoder ``D(z, x)`` trained on the
snapshots, its encoder dropped after the build, solved by Galerkin and LSPG
without hyper-reduction then with ECSW. Prints tables, saves a PNG and a JSON
under ``outputs/``. The trained models are saved in ``outputs/<name>/checkpoints``
(``last`` and ``best``, best on held-out validation snapshots; see
``scimba_jax.rom.manifold.continuous_io``); a rerun reloads them instead of
retraining, and the reduced solves use the best checkpoint.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Callable

import jax
import matplotlib
import matplotlib.tri

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import scimba  # noqa: E402
from scimba_jax.nonlinear_approximation.networks.mlp import MLP  # noqa: E402
from scimba_jax.rom.basis import POD  # noqa: E402
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature  # noqa: E402
from scimba_jax.rom.manifold.base import FeatureManifold, FeatureMap  # noqa: E402
from scimba_jax.rom.manifold.continuous import (  # noqa: E402
    ContinuousDecoderManifold,
    dof_coordinates,
    drop_encoder,
)
from scimba_jax.rom.manifold.continuous_io import load_model, save_model  # noqa: E402
from scimba_jax.rom.manifold.continuous_training import (  # noqa: E402
    TrainingConfig,
    TrainingHistory,
    train_continuous_decoder,
)
from scimba_jax.rom.nonlinear import NonlinearROM  # noqa: E402
from scimba_jax.rom.snapshots import Snapshots  # noqa: E402

jax.config.update("jax_enable_x64", True)

OUT = Path(__file__).parent / "outputs"

#: Entities of the ECSW fit on the closure. The default (NNLS to tolerance)
#: picks so many 2D cells that ``retarget`` on the dense closure selection
#: (maps of size |C| x |C| per entity) ran out of 7 GB at N = 289: capped.
ECSW_ENTITIES = 60
#: The ECSW fit assembles (states x (n^2 + n)) x entities; with n = proxy rank
#: 16, 160 states and 4096 cells it is 8.6 GB (refused by max_fit_bytes).
#: The fit uses the first ECSW_TRAIN training parameters, no Newton iterates,
#: and a proxy basis of ECSW_PROXY_RANK modes.
ECSW_TRAIN = 40
ECSW_PROXY_RANK = 6
#: Largest FOM size the ECSW closure route is run at (2 CPUs, 7 GB). Measured
#: on P1: N = 4225, the build had not finished after 25 min (4.8 GB, growing);
#: N = 1089 (60 entities, proxy rank 6), killed by the OOM killer at 7.9 GB;
#: N = 289 ran (equal to the full decode). Above this size the ECSW row is
#: skipped, printed and recorded (not a silent fallback).
ECSW_MAX_DOFS = 300


class ModesFeatures(FeatureMap):
    """``z -> Phi z``: POD as a feature map with ``modes=None`` (T3: = linear ROM)."""

    def __init__(self, modes: Any) -> None:
        self.modes = scimba.xp.asarray(modes)

    def __call__(self, z: Any) -> Any:
        return self.modes @ z


class ExactEncoder(FeatureMap):
    """``u -> Phi^T X u``."""

    def __init__(self, basis: Any) -> None:
        self.rows = basis.inner_product.apply(basis.modes).T

    def __call__(self, u: Any) -> Any:
        return self.rows @ u


#: Parameters per vmapped online solve (bounds memory; the compiled solve of
#: 5 mu is 0.18 GB at N = 4225, measured with memory_analysis).
CHUNK = 5


#: Parameters per batched FOM solve: the mu-dependent operator of P2 under
#: vmap held ~100 N^2 floats per batch (14.6 GB at N = 4225, 400 mu).
FOM_CHUNK = 20


def _snapshots_by_chunks(problem: Any, mus: Any) -> Any:
    parts = [
        problem.snapshots(mus[s : s + FOM_CHUNK])
        for s in range(0, int(mus.shape[0]), FOM_CHUNK)
    ]
    return Snapshots(
        scimba.xp.concatenate([p.values for p in parts], axis=1),
        scimba.xp.concatenate([p.lifting for p in parts], axis=1),
        parts[0].space,
    )


def _solve_chunks(rom: Any, mus: Any) -> tuple:
    zs, reps = [], []
    for s in range(0, int(mus.shape[0]), CHUNK):
        z, rep = rom.solve_batch(mus[s : s + CHUNK], return_report=True, initial="mean")
        zs.append(np.asarray(z))
        reps.append((np.asarray(rep.n_iter), np.asarray(rep.converged)))
    n_iter = np.concatenate([r[0] for r in reps])
    converged = np.concatenate([r[1] for r in reps])
    return np.concatenate(zs), n_iter, converged


def _timed_solves(rom: Any, mus: Any) -> tuple:
    """Solves by chunks; compile = first chunk minus a steady chunk."""
    first_mus = mus[:CHUNK]
    start = time.perf_counter()
    scimba.block_until_ready(rom.solve_batch(first_mus, initial="mean"))
    first = time.perf_counter() - start
    best = np.inf
    for _ in range(3):
        start = time.perf_counter()
        scimba.block_until_ready(rom.solve_batch(first_mus, initial="mean"))
        best = min(best, time.perf_counter() - start)
    z, n_iter, converged = _solve_chunks(rom, mus)
    n = int(first_mus.shape[0])
    timing = {"compile_s": first - best, "online_per_solve_ms": 1e3 * best / n}
    return scimba.xp.asarray(z), n_iter, converged, timing


def run(
    name: str,
    problem: Any,
    train: np.ndarray,
    test: np.ndarray,
    r_decoder: int,
    config: TrainingConfig,
    hidden: list,
    exact: Callable | None = None,
    pod_ranks: range = range(1, 17),
    *,
    validation: np.ndarray,
    problem_spec: dict,
) -> dict:
    """The whole validation of one problem (see the module docstring).

    Args:
        name: Output file stem.
        problem: The ``ParametricProblem``.
        train: ``(S, p)`` training parameters.
        test: ``(T, p)`` held-out parameters.
        r_decoder: Latent dimension of the decoder.
        config: Training settings.
        hidden: Hidden sizes of the decoder MLP.
        exact: ``(x (N, d), mu) -> (N,)`` exact solution at the DOFs, or None.
        pod_ranks: The POD sizes of the baseline.
        validation: ``(V, p)`` validation parameters (the best checkpoint is
            chosen on them; neither trained nor tested on).
        problem_spec: ``{"name", "args"}`` of the problem, saved in the
            checkpoints (``continuous_io.build_problem``).

    Returns:
        The results (also written as JSON).
    """
    OUT.mkdir(exist_ok=True)
    res: dict = {"name": name}
    train_j, test_j = scimba.xp.asarray(train), scimba.xp.asarray(test)
    t0 = time.perf_counter()
    snaps = _snapshots_by_chunks(problem, train_j)
    fom = np.concatenate(
        [
            np.asarray(problem.solve_batch(test_j[s : s + FOM_CHUNK])[0])
            for s in range(0, len(test), FOM_CHUNK)
        ]
    )
    res["fom_s"] = time.perf_counter() - t0
    values = np.asarray(snaps.values)
    n = values.shape[0]
    space = problem.shared
    free = problem.free(train_j[0])
    coords = dof_coordinates(space, n)
    big = POD(r=max(pod_ranks), space=space).build(snaps)
    l2 = big.full_inner_product()
    ref_norm = np.asarray(l2.norm(fom.T))
    res.update(n_dofs=int(n), n_train=len(train), n_test=len(test))
    print(
        f"== {name}: N = {n}, {len(train)} train / {len(test)} test, FOM {res['fom_s']:.1f} s"
    )

    def errors(rom: Any, z: Any) -> np.ndarray:
        u = np.asarray(rom.field(z, test_j).dofs())
        return np.asarray(l2.norm((u - fom).T)) / ref_norm

    if exact is not None:
        ue = np.stack([np.asarray(exact(coords, mu)) for mu in test])
        e = np.asarray(l2.norm((fom - ue).T)) / np.asarray(l2.norm(ue.T))
        res["fom_vs_exact"] = {"mean": float(e.mean()), "max": float(e.max())}
        print(f"FOM vs exact: mean {e.mean():.2e}, max {e.max():.2e}")

    # -- POD baselines ------------------------------------------------------
    res["pod"] = {}
    print(
        f"{'r':>3} {'POD-G mean':>11} {'POD-G max':>10} {'POD-LSPG mean':>14} {'max':>9}"
    )
    for r in pod_ranks:
        basis = POD(r=r, space=space).build(snaps)
        manifold = FeatureManifold(
            ModesFeatures(basis.modes),
            None,
            space=space,
            r=r,
            encoder=ExactEncoder(basis),
            free=free,
        )
        row = {}
        for projection in ("galerkin", "lspg"):
            rom = NonlinearROM.build(
                problem,
                None,
                train_j[:ECSW_TRAIN],
                manifold=manifold,
                snapshots=values[:, :ECSW_TRAIN],
                hyper_reduction="none",
                projection=projection,
                n_iterates=0,
            )
            z = scimba.xp.asarray(_solve_chunks(rom, test_j)[0])
            e = errors(rom, z)
            row[projection] = {"mean": float(e.mean()), "max": float(e.max())}
        res["pod"][r] = row
        print(
            f"{r:>3} {row['galerkin']['mean']:>11.3e} {row['galerkin']['max']:>10.3e} "
            f"{row['lspg']['mean']:>14.3e} {row['lspg']['max']:>9.3e}"
        )

    # -- continuous decoder -------------------------------------------------
    # The POD loop leaves 32 compiled ROMs behind: P2 (N = 4225) then ran out of
    # 7.9 GB during training. Free them first.
    jax.clear_caches()
    gc.collect()
    d = coords.shape[1]
    manifold = ContinuousDecoderManifold(
        MLP(r_decoder + d, 1, hidden, key=scimba.random.key(config.seed)),
        space,
        r_decoder,
        encoder=MLP(n, r_decoder, [64], key=scimba.random.key(config.seed + 1)),
        free=free,
        coordinates=coords,
    )
    run_dir = OUT / name
    val_values = np.asarray(
        _snapshots_by_chunks(problem, scimba.xp.asarray(validation)).values
    )
    k_mean = min(ECSW_TRAIN, len(train))
    if (run_dir / "checkpoints" / "best" / "spec.json").exists():
        # the trained models of a previous run: reloaded, not retrained
        trained, spec, _ = load_model(run_dir, best=True, space=space)
        saved = spec["training"]
        assert saved["config"] == _config_dict(config) and saved["hidden"] == hidden
        history = TrainingHistory(
            saved["steps"],
            saved["batch_loss"],
            saved["full_error"],
            saved["seconds"],
            saved["compile_seconds"],
            saved["validation_error"],
            saved["best_step"],
        )
        print(f"training: reloaded {run_dir.name}/checkpoints/best")
    else:
        last, history = train_continuous_decoder(
            manifold, values.T, config, validation=val_values.T
        )
        trained = history.best
        training = {
            "config": _config_dict(config),
            "hidden": hidden,
            "n_validation": len(validation),
            **{
                k: getattr(history, k)
                for k in (
                    "steps",
                    "batch_loss",
                    "full_error",
                    "seconds",
                    "compile_seconds",
                    "validation_error",
                    "best_step",
                )
            },
        }
        for which, model in (("last", last), ("best", trained)):
            encode = scimba.jit(scimba.vmap(model.encode))
            mean_code = np.asarray(
                encode(scimba.xp.asarray(values[:, :k_mean].T))
            ).mean(0)
            save_model(
                run_dir,
                model,
                which=which,
                mean_code=mean_code,
                metadata={
                    "problem": problem_spec,
                    "training": training,
                    "seed": config.seed,
                    "step": history.steps[-1] if which == "last" else history.best_step,
                    "validation_error": history.validation_error[-1]
                    if which == "last"
                    else min(history.validation_error),
                },
            )
    res["training"] = {
        "seconds": history.seconds,
        "compile_s": history.compile_seconds,
        "steps": history.steps,
        "batch_loss": history.batch_loss,
        "train_reconstruction": history.full_error,
        "config": _config_dict(config),
        "hidden": hidden,
        "validation_error": history.validation_error,
        "best_step": history.best_step,
        "checkpoints": str(run_dir.relative_to(OUT.parent)),
    }
    print(
        f"training: {history.seconds:.0f} s ({config.steps} steps), reconstruction "
        f"error on the training snapshots {history.full_error[-1]:.2e}; best "
        f"validation error {min(history.validation_error):.2e} at step "
        f"{history.best_step} (the checkpoint the solves use)"
    )
    res["decoder"] = {}
    fields = {}
    # ECSW is a Galerkin hyper-reduction (the LSPG normal equations hold X^-1,
    # not a sum over entities): LSPG is run without hyper-reduction.
    for hyper, projection in (
        ("none", "galerkin"),
        ("none", "lspg"),
        ("ecsw", "galerkin"),
    ):
        if hyper == "ecsw" and n > ECSW_MAX_DOFS:
            reason = (
                f"skipped: N = {n} > ECSW_MAX_DOFS = {ECSW_MAX_DOFS} (the closure "
                "route ran out of memory at N = 1089 on 7 GB; see the notes)"
            )
            res["decoder"][f"{projection}/{hyper}"] = {"skipped": reason}
            print(f"decoder r={r_decoder} {projection}/{hyper}: {reason}")
            continue
        if True:
            key = f"{projection}/{hyper}"
            t0 = time.perf_counter()
            # The build runs reduced Newton iterates at every training mu
            # (training states of the hyper-reduction): with 400 mu at N = 4225
            # this ran out of memory even for "none", which does not use them.
            # Every build reads the first ECSW_TRAIN training mu (the mean start
            # z0 is their mean code), without iterates.
            k = min(ECSW_TRAIN, len(train))
            extra = {"mus": train_j[:k], "snapshots": values[:, :k], "n_iterates": 0}
            if hyper == "none":
                extra["hyper_reduction"] = "none"
            else:
                extra["hyper_reduction"] = EmpiricalQuadrature(n_entities=ECSW_ENTITIES)
                extra["proxy_rank"] = ECSW_PROXY_RANK
            rom, report = NonlinearROM.build(
                problem,
                None,
                manifold=trained,
                projection=projection,
                return_report=True,
                **extra,
            )
            build_s = time.perf_counter() - t0
            rom.manifold = drop_encoder(rom.manifold)  # deployment: decoder only
            rom.__dict__.pop("_scimba_online", None)
            z, n_iter, converged, timing = _timed_solves(rom, test_j)
            e = errors(rom, z)
            finite = np.isfinite(e)
            entry = {
                # NaN-aware: a diverged solve gives NaN; counted, not averaged
                "mean": float(e[finite].mean()) if finite.any() else float("nan"),
                "max": float(e[finite].max()) if finite.any() else float("nan"),
                "n_nan": int((~finite).sum()),
                "errors": e.tolist(),
                "build_s": build_s,
                **timing,
                "n_iter": n_iter.tolist(),
                "converged": converged.tolist(),
                "online_cost": rom.report().get("online_cost", ""),
                "entities": report.get("entity_programs", None),
                "ecsw_fit_residual": getattr(rom.hyper_reduction, "fit_residual", None),
            }
            res["decoder"][key] = entry
            fields[key] = np.asarray(rom.field(z, test_j).dofs())
            print(
                f"decoder r={r_decoder} {key:>14}: mean {entry['mean']:.3e} max "
                f"{entry['max']:.3e} (finite; {entry['n_nan']} NaN)"
                f" | online {timing['online_per_solve_ms']:.2f} ms/solve, compile "
                f"{timing['compile_s']:.1f} s | GN/Newton iters {entry['n_iter']}"
                f" converged {int(np.sum(entry['converged']))}/{len(test)}"
            )
            if exact is not None:
                ee = np.asarray(l2.norm((fields[key] - ue).T)) / np.asarray(
                    l2.norm(ue.T)
                )
                entry["vs_exact"] = {"mean": float(ee.mean()), "max": float(ee.max())}

    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    _plot(name, res, coords, fom, fields, r_decoder)
    return res


def _config_dict(config: TrainingConfig) -> dict:
    return {k: getattr(config, k) for k in config.__dataclass_fields__}


def _plot(name, res, coords, fom, fields, r_decoder):
    ranks = sorted(res["pod"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for projection, style in (("galerkin", "o-"), ("lspg", "s--")):
        ax[0].semilogy(
            ranks,
            [res["pod"][r][projection]["mean"] for r in ranks],
            style,
            label=f"POD-{projection} (mean)",
        )
    for key, marker in (
        ("galerkin/none", "*"),
        ("lspg/none", "P"),
        ("galerkin/ecsw", "x"),
    ):
        if "mean" not in res["decoder"][key]:
            continue
        ax[0].semilogy(
            [r_decoder],
            [res["decoder"][key]["mean"]],
            marker,
            ms=12,
            label=f"decoder {key}",
        )
    ax[0].set_xlabel("r")
    ax[0].set_ylabel("relative L2 error vs FOM (held-out mean)")
    ax[0].legend(fontsize=7)
    ax[0].set_title(f"{name}: POD vs continuous decoder")
    best = fields["galerkin/none"]
    rel = np.linalg.norm(best - fom, axis=1) / np.linalg.norm(fom, axis=1)
    j = int(np.nanargmax(np.where(np.isfinite(rel), rel, -1.0)))
    for k, (vals, title) in enumerate(
        (
            (fom[j], "FOM (worst test mu)"),
            (best[j] - fom[j], "decoder Galerkin - FOM (worst finite)"),
        )
    ):
        tri = matplotlib.tri.Triangulation(coords[:, 0], coords[:, 1])
        if "annulus" in name:  # no triangle across the hole
            corners = coords[tri.triangles]  # (t, 3, 2)
            mids = 0.5 * (corners + np.roll(corners, 1, axis=1))
            tri.set_mask((np.linalg.norm(mids, axis=2) < 0.249).any(axis=1))
        sc = ax[k + 1].tricontourf(tri, vals, 40, cmap="viridis")
        fig.colorbar(sc, ax=ax[k + 1])
        ax[k + 1].set_aspect("equal")
        ax[k + 1].set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(fig)
