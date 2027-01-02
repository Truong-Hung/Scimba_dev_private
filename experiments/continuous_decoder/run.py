"""Driver of the continuous-decoder experiments (resumable).

Examples (from the repository root)::

    PYTHONPATH=. python experiments/continuous_decoder/run.py baseline P1
    PYTHONPATH=. python experiments/continuous_decoder/run.py train P1 pointnet \
        --lam 0.0 --seed 0
    PYTHONPATH=. python experiments/continuous_decoder/run.py grid --seeds 0 1 2 3 4

A run whose ``metrics.json`` exists is skipped (same problem, encoder, lambda,
pooling, seed, mesh and steps). The test set is used for the final numbers
only; the best checkpoint is chosen on the validation set.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

import numpy as np

import scimba
from experiments.continuous_decoder import common as C
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.basis import POD
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    dof_coordinates,
)
from scimba_jax.rom.manifold.continuous_encoders import (
    AutoDecoderLatents,
    PODCoefficientEncoder,
    PointNetEncoder,
)
from scimba_jax.rom.manifold.continuous_io import save_model
from scimba_jax.rom.manifold.continuous_training import (
    TrainConfig,
    reconstruction_errors,
)
from scimba_jax.rom.manifold.continuous_training import train_continuous
from scimba_jax.rom.nonlinear import NonlinearROM
from tests.test_jax.helpers import rom_continuous_cases as cc

DECODER = {"hidden": [64, 64, 64, 64], "activation": "tanh", "fourier": None}
FRACTIONS = (0.1, 0.2, 0.5, 1.0)


def _setup(name: str, mesh: dict | None = None):
    cfg = C.PROBLEMS[name]
    mesh = mesh or cfg["mesh"]
    problem = C.make_problem(name, mesh)
    sets = C.splits(name, cfg["n_train"], cfg["n_val"], cfg["n_test"])
    data = C.fom_data(name, problem, mesh, sets)
    return problem, mesh, sets, data


def _run_dir(key: str):
    existing = sorted(C.RUNS.glob(f"*_{key}"))
    if existing:
        return existing[-1]
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    return C.RUNS / f"{stamp}_{key}"


# ---------------------------------------------------------------------------
# POD baselines (X5)
# ---------------------------------------------------------------------------
def baseline(name: str, ranks=tuple(range(1, 17))) -> None:
    """POD-Galerkin and POD-LSPG, ``r = 1..16``, exact operators (ECSW full)."""
    run = _run_dir(f"{name}_podbaseline")
    if (run / "metrics.json").exists():
        print("skip", run.name)
        return
    problem, mesh, sets, data = _setup(name)
    mass = C.mass_matrix(problem)
    coords = dof_coordinates(problem.shared)
    snaps = scimba.xp.asarray(data["train"]["homogeneous"].T)
    test = scimba.xp.asarray(sets["test"])
    fom = data["test"]["full"]
    exact = C.exact_at_nodes(name, coords, sets["test"])
    free = problem.free(scimba.xp.asarray(sets["train"][0]))
    rows = []
    for proj in ("galerkin", "lspg"):
        for r in ranks:
            if r > len(sets["train"]):
                continue
            basis = POD(r=r, space=problem.shared).build(snaps)
            start = time.perf_counter()
            try:
                from scimba_jax.rom.linear import _check_no_zero_mode

                _check_no_zero_mode(basis.full_modes(), basis.reduced_mask())
                nb = min(20, len(sets["train"]))
                rom = NonlinearROM.build(
                    problem,
                    None,
                    scimba.xp.asarray(sets["train"][:nb]),
                    snapshots=scimba.xp.asarray(data["train"]["homogeneous"][:nb].T),
                    manifold=cc.pod_manifold(problem, basis, free),
                    projection=proj,
                    hyper_reduction="none",
                    n_iterates=0,
                )
            except ValueError as exc:  # r above the numerical rank of the snapshots
                rows.append({"projection": proj, "r": r, "note": str(exc)[:80]})
                break
            t_build = time.perf_counter() - start
            a = C.solve_chunks(rom, test)[0]
            start = time.perf_counter()
            a, brep = C.solve_chunks(rom, test)
            a = scimba.block_until_ready(a)
            t_online = (time.perf_counter() - start) / len(sets["test"])
            u = np.stack(
                [np.asarray(rom.field(ai, mu).dofs()) for ai, mu in zip(a, test)]
            )
            err = C.rel_errors(u, fom, mass)
            proj_err = C.rel_errors(
                np.asarray(
                    basis.project(scimba.xp.asarray(data["test"]["homogeneous"].T))
                ).T
                + (fom - data["test"]["homogeneous"]),
                fom,
                mass,
            )
            row = {
                "projection": proj,
                "r": r,
                "converged_fraction": float(np.mean(np.asarray(brep.converged))),
                "mean": float(err.mean()),
                "std": float(err.std()),
                "max": float(err.max()),
                "projection_error_mean": float(proj_err.mean()),
                "time_build": t_build,
                "time_online_per_solve": t_online,
            }
            if exact is not None:
                row["vs_exact_mean"] = float(C.rel_errors(u, exact, mass).mean())
            rows.append(row)
            print(name, proj, r, f"{row['mean']:.3e}", flush=True)
    C.write_csv(run / "figures" / "pod_baseline.csv", rows)
    metrics = {
        "problem": name,
        "mesh": mesh,
        "rows": rows,
        "fom_time_per_solve": data["time_per_solve"],
    }
    if exact is not None:
        metrics["fom_vs_exact_mean"] = float(C.rel_errors(fom, exact, mass).mean())
    C.write_json(
        run / "config.json",
        {
            "problem": name,
            "mesh": mesh,
            "ranks": list(ranks),
            "splits": {k: v.tolist() for k, v in sets.items()},
        },
    )
    C.write_json(run / "env.json", C.environment())
    C.write_json(run / "metrics.json", metrics)
    (run / "report.md").write_text(
        f"# POD baselines {name}\n\nPOD-Galerkin / POD-LSPG without hyper-reduction "
        "(full residual; LSPG in the inverse L2 mass), r = 1..16, test split.\n"
    )


# ---------------------------------------------------------------------------
# One decoder run
# ---------------------------------------------------------------------------
def _encoder(kind, coords, r, values, problem, sets, pooling, seed):
    key = scimba.random.key(1000 + seed)
    scale = float(np.abs(values).max())
    if kind == "pointnet":
        return PointNetEncoder(coords, r, pooling=pooling, value_scale=scale, key=key)
    if kind == "pod":
        snaps = scimba.xp.asarray(values.T)
        m = min(32, len(sets["train"]))
        basis = POD(r=m, space=problem.shared).build(snaps)
        proj = basis.inner_product.apply(basis.modes).T
        coef = np.asarray(proj @ values.T)
        return PODCoefficientEncoder(
            proj, r, (64, 64), coefficient_scale=float(np.abs(coef).max()), key=key
        )
    return AutoDecoderLatents(values.shape[0], r, key=key)


def _online(name, problem, manifold, sets, data, mass, warm_latents, exact):
    """X2: Galerkin / LSPG, no hyper-reduction, cold (mean, zero) and warm starts."""
    n_build = min(20, len(sets["train"]))
    mus_b = scimba.xp.asarray(sets["train"][:n_build])
    test = scimba.xp.asarray(sets["test"])
    fom = data["test"]["full"]
    out, per_mu = {}, {}
    for proj in ("galerkin", "lspg"):
        start = time.perf_counter()
        rom = NonlinearROM.build(
            problem,
            None,
            mus_b,
            snapshots=scimba.xp.asarray(data["train"]["homogeneous"][:n_build].T),
            manifold=manifold,
            projection=proj,
            hyper_reduction="none",
            n_iterates=0,
        )
        t_build = time.perf_counter() - start
        starts = [("mean", "mean"), ("zero", None), ("warm", warm_latents)]
        if name == "P2":  # cost: the cold LSPG solves hit the 30-step cap (C1 notes)
            starts = [starts[0], starts[2]]
        for start_name, init in starts:
            t0 = time.perf_counter()
            z, rep = C.solve_chunks(rom, test, init)
            z = scimba.block_until_ready(z)
            t_first = time.perf_counter() - t0
            # timing pass on the first chunk only (same compiled program)
            n_time = min(10, len(sets["test"]))
            init_t = init
            if init is not None and not isinstance(init, str):
                init_t = init[:n_time]
            t0 = time.perf_counter()
            scimba.block_until_ready(C.solve_chunks(rom, test[:n_time], init_t)[0])
            t_batch = (time.perf_counter() - t0) * len(sets["test"]) / n_time
            u = np.stack(
                [np.asarray(rom.field(zi, mu).dofs()) for zi, mu in zip(z, test)]
            )
            err = C.rel_errors(u, fom, mass)
            conv = np.asarray(rep.converged)
            res = {
                "mean": float(err.mean()),
                "std": float(err.std()),
                "median": float(np.median(err)),
                "max": float(err.max()),
                "mean_converged": float(err[conv].mean()) if conv.any() else None,
                "converged_fraction": float(conv.mean()),
                "iterations_mean": float(np.asarray(rep.n_iter).mean()),
                "iterations_max": int(np.asarray(rep.n_iter).max()),
                "time_online_per_solve": t_batch / len(sets["test"]),
                "time_compile_estimate": max(t_first - t_batch, 0.0),
                "time_build": t_build,
                "label": "warm start z=E(u_FOM), test only"
                if start_name == "warm"
                else "cold start",
            }
            if exact is not None:
                res["vs_exact_mean"] = float(C.rel_errors(u, exact, mass).mean())
            out[f"{proj}_{start_name}"] = res
            per_mu[f"{proj}_{start_name}"] = {
                "error": err.tolist(),
                "converged": conv.tolist(),
                "iterations": np.asarray(rep.n_iter).tolist(),
                "z": np.asarray(z).tolist(),
            }
        # F7: residual history of the first test mu, one solver step at a time
        # (the same program each step: max_iter=1 from the previous iterate)
        from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
        from scimba_jax.rom.nonlinear import ReducedGaussNewton

        cls = ReducedGaussNewton if proj == "lspg" else NewtonSolver
        rom.solver = cls(max_iter=1, tol=1e-12, line_search="armijo")
        rom.__dict__.pop("_scimba_online", None)
        zk = rom.mean_coefficients
        hist = []
        for k in range(31):
            g = float(np.linalg.norm(np.asarray(rom.residual(zk, test[0]))))
            hist.append({"iteration": k, "reduced_residual": g})
            if g <= 1e-12:
                break
            zk, _ = rom.solve_pure(test[0], zk)
        per_mu[f"{proj}_history"] = hist
    return out, per_mu


def _latent_chart(name, manifold, z_test, sets):
    """X3: R^2 of a linear fit z ~ mu_tilde, conditioning of the decoder tangent."""
    mt = cc.rescale(name, sets["test"])
    design = np.concatenate([mt, np.ones((len(mt), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(design, z_test, rcond=None)
    fit = design @ coef
    ss_res = ((z_test - fit) ** 2).sum(0)
    ss_tot = ((z_test - z_test.mean(0)) ** 2).sum(0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-300)
    jac = scimba.jit(scimba.vmap(lambda z: manifold.tangent(z).matrix()))(
        scimba.xp.asarray(z_test)
    )
    sv = np.linalg.svd(np.asarray(jac), compute_uv=False)
    cond = sv[:, 0] / sv[:, -1]
    return {
        "r2_per_latent": r2.tolist(),
        "r2_mean": float(r2.mean()),
        "cond_mean": float(cond.mean()),
        "cond_max": float(cond.max()),
        "singular_values": sv.tolist(),
    }


def _subsets(encoder, kind, manifold, data, coords, mass, seed):
    """X4: encode random subsets of the DOFs (PointNet; POD by zero-filling)."""
    rng = np.random.default_rng(500 + seed)
    hom = data["test"]["homogeneous"]
    z_full = np.asarray(scimba.jit(scimba.vmap(encoder))(scimba.xp.asarray(hom)))
    rows = []
    enc = scimba.jit(scimba.vmap(lambda u, m: encoder(u, mask=m)))
    dec = scimba.jit(scimba.vmap(manifold.decode))
    for frac in FRACTIONS:
        for rep in range(3):
            mask = rng.uniform(size=hom.shape) < frac
            mask[:, 0] = True
            z = np.asarray(enc(scimba.xp.asarray(hom), scimba.xp.asarray(mask)))
            u = np.asarray(dec(scimba.xp.asarray(z)))
            err = C.rel_errors(u, hom, mass)
            rows.append(
                {
                    "fraction": frac,
                    "repeat": rep,
                    "z_error_mean": float(
                        np.linalg.norm(z - z_full, axis=1).mean()
                        / np.linalg.norm(z_full, axis=1).mean()
                    ),
                    "field_error_mean": float(err.mean()),
                }
            )
    return rows


def train_run(name, kind, lam, seed, pooling="mean+max", steps=None, mesh=None, tag=""):
    """Train and evaluate one configuration; write its run folder."""
    pcfg = C.PROBLEMS[name]
    mesh = mesh or pcfg["mesh"]
    steps = steps or pcfg["steps"]
    key = (
        f"{name}_{kind}_{lam:g}_s{seed}"
        + (f"_{pooling}" if pooling != "mean+max" else "")
        + tag
    )
    run = _run_dir(key)
    if (run / "metrics.json").exists():
        print("skip", run.name)
        return run
    print("run", run.name, flush=True)
    problem, mesh, sets, data = _setup(name, mesh)
    coords = dof_coordinates(problem.shared)
    free = problem.free(scimba.xp.asarray(sets["train"][0]))
    mass = C.mass_matrix(problem)
    r = pcfg["r"]
    u_tr, u_va = data["train"]["homogeneous"], data["val"]["homogeneous"]
    scale = float(np.abs(u_tr).max())
    spec = {"in_size": r + coords.shape[1], **DECODER}
    net = MLP(
        r + coords.shape[1],
        1,
        DECODER["hidden"],
        activation="tanh",
        key=scimba.random.key(seed),
    )
    manifold = ContinuousDecoderManifold(
        net, coords, space=problem.shared, r=r, free=free, scale=scale
    )
    encoder = _encoder(kind, coords, r, u_tr, problem, sets, pooling, seed)
    tcfg = TrainConfig(
        steps=steps, lambda_mu=lam, seed=seed, eval_every=max(steps // 60, 1)
    )
    config = {
        "problem": name,
        "encoder": kind,
        "lambda_mu": lam,
        "pooling": pooling,
        "seed": seed,
        "r": r,
        "mesh": mesh,
        "n_dof": int(coords.shape[0]),
        "decoder": spec,
        "decoder_scale": scale,
        "encoder_spec": encoder.spec(),
        "train": tcfg.__dict__,
        "splits": {k: v.tolist() for k, v in sets.items()},
        "loss": "mean squared DOF error / mean(u^2) + lambda_mu ||z - mu_tilde||^2"
        + (" + lambda_z ||z||^2" if kind == "autodecoder" else ""),
        "sobolev": "not used (weight 0)",
    }
    C.write_json(run / "config.json", config)
    C.write_json(run / "env.json", C.environment())
    logs = []

    def log(row):
        logs.append(row)
        C.write_csv(run / "logs.csv", logs)

    anchor_tr = (
        cc.rescale(name, sets["train"])[:, :r] if lam else np.zeros((len(u_tr), r))
    )
    anchor_va = (
        cc.rescale(name, sets["val"])[:, :r] if lam else np.zeros((len(u_va), r))
    )
    out = train_continuous(
        manifold, encoder, u_tr, u_va, anchor_tr, anchor_va, tcfg, log=log
    )
    meta = {
        "problem": name,
        "mesh": mesh,
        "train": tcfg.__dict__,
        "seed": seed,
        "commit": C.git("rev-parse", "HEAD"),
    }

    def assemble(which):
        dec_net, enc = out[which]
        m = manifold.with_network(dec_net)
        if kind == "autodecoder":
            m.latent_mean = scimba.xp.mean(enc.latents, axis=0)
            m.encoder = "least_squares"
        else:
            m.encoder = enc
        return m, enc

    for which in ("best", "last"):
        m, enc = assemble(which)
        spec_files = save_model(run, m, spec, enc, tag=which, metadata=meta)
    m, enc = assemble("best")
    # X1 reconstruction
    hom_te = data["test"]["homogeneous"]
    recon = reconstruction_errors(m, None, hom_te, inner=None)
    z_enc = np.asarray(scimba.jit(scimba.vmap(m.encode))(scimba.xp.asarray(hom_te)))
    dec_te = np.asarray(scimba.jit(scimba.vmap(m.decode))(scimba.xp.asarray(z_enc)))
    recon_m = C.rel_errors(dec_te, hom_te, mass)
    recon_full = C.rel_errors(
        dec_te + (data["test"]["full"] - hom_te), data["test"]["full"], mass
    )
    exact = C.exact_at_nodes(name, coords, sets["test"])
    t0 = time.perf_counter()
    online, per_mu = _online(
        name, problem, m, sets, data, mass, scimba.xp.asarray(z_enc), exact
    )
    t_online_total = time.perf_counter() - t0
    chart = _latent_chart(name, m, z_enc, sets)
    subsets = (
        _subsets(enc, kind, m, data, coords, mass, seed)
        if kind in ("pointnet", "pod")
        else []
    )
    metrics = {
        "config_key": key,
        "best_step": out["best_step"],
        "best_val_rel_l2": out["best_val"],
        "X1_reconstruction": {
            "homogeneous_mass_mean": float(recon_m.mean()),
            "homogeneous_mass_std": float(recon_m.std()),
            "homogeneous_euclid_mean": float(np.mean(recon)),
            "full_field_mass_mean": float(recon_full.mean()),
        },
        "X2_online": online,
        "X3_latent_chart": chart,
        "X4_subsets": subsets,
        "X7_cost": {
            "train_time": out["time"],
            "online_eval_total": t_online_total,
            "fom_time_per_solve": data["time_per_solve"],
        },
        "checkpoints": spec_files["files"],
    }
    C.write_json(
        run / "per_mu.json",
        per_mu | {"z_encoded": z_enc.tolist(), "recon_error": recon_m.tolist()},
    )
    C.write_json(run / "metrics.json", metrics)
    _run_figures(run, logs, name, z_enc, sets, per_mu)
    g, lsp = online["galerkin_mean"], online["lspg_mean"]
    (run / "report.md").write_text(
        f"# {key}\n\n- best step {out['best_step']} (validation {out['best_val']:.3e})\n"
        f"- X1 reconstruction (test, mass norm, homogeneous): {recon_m.mean():.3e}\n"
        f"- X2 Galerkin (cold, mean start): {g['mean']:.3e}, converged {g['converged_fraction']:.2f}\n"
        f"- X2 LSPG (cold, mean start): {lsp['mean']:.3e}, converged {lsp['converged_fraction']:.2f}\n"
        f"- X3 R^2 z vs mu_tilde: {chart['r2_mean']:.3f}; tangent cond max {chart['cond_max']:.2e}\n"
        f"- train time {out['time']:.0f} s\n"
    )
    C.append_index(
        {
            "run": run.name,
            "problem": name,
            "encoder": kind,
            "lambda_mu": lam,
            "pooling": pooling,
            "seed": seed,
            "r": r,
            "n_dof": int(coords.shape[0]),
            "recon_test_mean": float(recon_m.mean()),
            "galerkin_mean": g["mean"],
            "lspg_mean": lsp["mean"],
            "galerkin_converged": g["converged_fraction"],
            "lspg_converged": lsp["converged_fraction"],
            "train_time": out["time"],
            "commit": C.git("rev-parse", "HEAD"),
            "path": str(run.relative_to(C.ROOT)),
        }
    )
    print(
        run.name,
        f"recon {recon_m.mean():.3e} gal {g['mean']:.3e} lspg {lsp['mean']:.3e}",
        flush=True,
    )
    return run


def _run_figures(run, logs, name, z_enc, sets, per_mu):
    """Per-run figures (training curve, latent chart) with their CSVs."""
    from experiments.continuous_decoder import plotting as P

    P.training_curve(run / "figures", "training_curve", logs)
    mt = cc.rescale(name, sets["test"])
    rows = [
        {
            **{f"mu_tilde_{k}": mt[i, k] for k in range(mt.shape[1])},
            **{f"z_{k}": z_enc[i, k] for k in range(z_enc.shape[1])},
        }
        for i in range(len(mt))
    ]
    P.latent_chart(run / "figures", "latent_chart", rows)


# ---------------------------------------------------------------------------
def grid(
    seeds,
    problems=("P3", "P1", "P2"),
    kinds=("pod", "pointnet", "autodecoder"),
    lams=(0.0, 0.1),
) -> None:
    for name in problems:
        baseline(name)
        for seed in seeds:
            for kind in kinds:
                for lam in lams:
                    train_run(name, kind, lam, seed)


def ablation(seeds) -> None:
    for seed in seeds:
        for pooling in ("max", "mean"):
            for lam in (0.0, 0.1):
                train_run("P1", "pointnet", lam, seed, pooling=pooling)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "what", choices=["baseline", "train", "grid", "ablation", "transfer"]
    )
    ap.add_argument("problem", nargs="?")
    ap.add_argument("kind", nargs="?")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--pooling", default="mean+max")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--problems", nargs="*", default=["P3", "P1", "P2"])
    ap.add_argument("--kinds", nargs="*", default=["pod", "pointnet", "autodecoder"])
    args = ap.parse_args()
    if args.what == "baseline":
        baseline(args.problem)
    elif args.what == "train":
        train_run(
            args.problem, args.kind, args.lam, args.seed, args.pooling, args.steps
        )
    elif args.what == "grid":
        grid(args.seeds, tuple(args.problems), tuple(args.kinds))
    elif args.what == "ablation":
        ablation(args.seeds)
    else:
        from experiments.continuous_decoder.transfer import transfer

        transfer(args.seed)


if __name__ == "__main__":
    main()
