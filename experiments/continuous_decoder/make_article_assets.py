"""Regenerate ALL article figures (F1-F9) and LaTeX tables (T1-T4).

Inputs: ``runs/*/{config,metrics,per_mu}.json``, ``logs.csv``, the run
figure CSVs, and the saved checkpoints (F5 and F9 reload a model and decode
saved latents or encode FOM fields: no training). Outputs go to
``article_assets/`` (each figure as PDF, PNG and CSV).

    PYTHONPATH=. python experiments/continuous_decoder/make_article_assets.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

from experiments.continuous_decoder import common as C
from experiments.continuous_decoder import plotting as P
from experiments.continuous_decoder.aggregate import aggregate, decoder_runs

plt = P.plt
OUT = C.ROOT / "article_assets"
ENC = {"pointnet": "PointNet", "pod": "POD-coef.", "autodecoder": "Auto-decoder"}
MAIN_POOL = "mean+max"
PROJ = {"galerkin": "GAL", "lspg": "LSPG", "lspg_energy": "LSPG-energy"}


def _main(cfg):
    return (
        cfg["pooling"] == MAIN_POOL
        and cfg["mesh"] == C.PROBLEMS[cfg["problem"]]["mesh"]
    )


def _read_csv(path):
    with open(path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _baselines():
    out = {}
    for folder in sorted(C.RUNS.glob("*_podbaseline")):
        m = folder / "metrics.json"
        if m.exists():
            data = json.loads(m.read_text())
            out[data["problem"]] = data
    for folder in sorted(C.RUNS.glob("*_podlspgenergy")):
        m = folder / "metrics.json"
        if m.exists():
            data = json.loads(m.read_text())
            if data["problem"] in out:
                out[data["problem"]]["rows"] += data["rows"]
    return out


def fig_training(runs):
    """F1: validation curves per encoder (seed 0, lambda 0)."""
    for prob in ("P1", "P2", "P3"):
        sel = [
            (c, f)
            for c, m, f in runs
            if c["problem"] == prob
            and c["seed"] == 0
            and c["lambda_mu"] == 0
            and _main(c)
        ]
        if not sel:
            continue
        fig, ax = plt.subplots()
        rows = []
        for cfg, folder in sel:
            logs = _read_csv(folder / "logs.csv")
            ax.semilogy(
                [r["step"] for r in logs],
                [r["val_rel_l2"] for r in logs],
                label=ENC[cfg["encoder"]],
            )
            ax.semilogy(
                [r["step"] for r in logs],
                [r["train_reconstruction"] for r in logs],
                ":",
                color=ax.lines[-1].get_color(),
            )
            rows += [{"encoder": cfg["encoder"], **r} for r in logs]
        ax.set_xlabel("optimiser step")
        ax.set_ylabel("rel. error (solid: val. L2, dotted: train MSE)")
        ax.set_title(prob)
        ax.legend()
        P.save(fig, OUT, f"F1_training_{prob}", rows)


def fig_latent(runs):
    """F2: latent chart of PointNet, lambda 0 and 0.1 (seed 0)."""
    for cfg, m, folder in runs:
        if cfg["encoder"] == "pointnet" and cfg["seed"] == 0 and _main(cfg):
            rows = _read_csv(folder / "figures" / "latent_chart.csv")
            P.latent_chart(
                OUT, f"F2_latent_{cfg['problem']}_lam{cfg['lambda_mu']:g}", rows
            )


def fig_errors(runs):
    """F3: test-error distributions per encoder and projection (all seeds, lambda 0)."""
    for prob in ("P1", "P2", "P3"):
        data, labels, rows = [], [], []
        for enc in ENC:
            for proj in ("galerkin", "lspg"):
                errs = []
                for cfg, m, folder in runs:
                    if (
                        cfg["problem"] == prob
                        and cfg["encoder"] == enc
                        and cfg["lambda_mu"] == 0
                        and _main(cfg)
                    ):
                        pm = json.loads((folder / "per_mu.json").read_text())
                        errs += pm[f"{proj}_mean"]["error"]
                if errs:
                    data.append(errs)
                    labels.append(f"{ENC[enc]}\n{PROJ[proj]}")
                    rows += [
                        {"encoder": enc, "projection": proj, "error": e} for e in errs
                    ]
        if not data:
            continue
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        ax.boxplot(data, showfliers=True, flierprops={"markersize": 2})
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=6)
        ax.set_yscale("log")
        ax.set_ylabel("rel. L2 error vs FOM")
        ax.set_title(f"{prob}, test set, all seeds")
        P.save(fig, OUT, f"F3_errors_{prob}", rows)


def fig_rank(agg, base):
    """F4: error vs latent dimension, decoder vs POD-Galerkin / POD-LSPG."""
    for prob, b in base.items():
        fig, ax = plt.subplots()
        rows = []
        for proj, mk in (("galerkin", "o-"), ("lspg", "s--"), ("lspg_energy", "^:")):
            pts = [r for r in b["rows"] if r.get("projection") == proj and "mean" in r]
            ax.semilogy(
                [r["r"] for r in pts],
                [r["mean"] for r in pts],
                mk,
                label=f"POD-{PROJ[proj]}",
            )
            rows += [
                {
                    "method": f"pod_{proj}",
                    "r": r["r"],
                    "mean": r["mean"],
                    "std": r["std"],
                }
                for r in pts
            ]
        r_dec = C.PROBLEMS[prob]["r"]
        for i, enc in enumerate(ENC):
            for a in agg:
                if (
                    a["problem"] == prob
                    and a["encoder"] == enc
                    and a["lambda_mu"] == 0
                    and a["pooling"] == MAIN_POOL
                    and a["mesh"] == C.mesh_tag(C.PROBLEMS[prob]["mesh"])
                ):
                    x = r_dec + 0.12 * (i - 1)
                    ax.errorbar(
                        x,
                        a["galerkin_mean"],
                        yerr=a["galerkin_std"],
                        fmt="*",
                        ms=6,
                        label=f"decoder+{ENC[enc]} (GAL)",
                    )
                    rows.append(
                        {
                            "method": f"decoder_{enc}_galerkin",
                            "r": r_dec,
                            "mean": a["galerkin_mean"],
                            "std": a["galerkin_std"],
                        }
                    )
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_xlabel("latent / basis dimension r")
        ax.set_ylabel("mean rel. L2 error vs FOM")
        ax.set_title(prob)
        ax.legend(fontsize=5.5)
        P.save(fig, OUT, f"F4_rank_{prob}", rows)


def cc_inner():
    from tests.test_jax.helpers import rom_continuous_cases as cc

    return cc.P3_INNER * 1.001


def fig_fields(runs):
    """F5: FOM, ROM (PointNet lambda 0 seed 0, Galerkin) and |error| at test mu #0."""
    import scimba
    from scimba_jax.rom.manifold.continuous import dof_coordinates
    from scimba_jax.rom.manifold.continuous_io import load_model

    for cfg, m, folder in runs:
        if not (
            cfg["encoder"] == "pointnet"
            and cfg["seed"] == 0
            and cfg["lambda_mu"] == 0
            and _main(cfg)
        ):
            continue
        prob = cfg["problem"]
        problem = C.make_problem(prob, cfg["mesh"])
        mu = np.asarray(cfg["splits"]["test"][0])
        free = problem.free(scimba.xp.asarray(mu))
        man, _, _ = load_model(folder, problem.shared, free)
        z = np.asarray(
            json.loads((folder / "per_mu.json").read_text())["galerkin_mean"]["z"][0]
        )
        lift = np.asarray(problem.lifting(scimba.xp.asarray(mu)))
        rom = lift + np.asarray(man.decode(scimba.xp.asarray(z)))
        snaps = problem.snapshots(scimba.xp.asarray(mu[None]))
        fom = np.asarray(snaps.values)[:, 0] + lift
        xy = dof_coordinates(problem.shared)
        fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.1))
        for ax, val, title in zip(
            axes,
            (fom, rom, np.abs(rom - fom)),
            ("FOM", "ROM (decoder, GAL)", "|ROM - FOM|"),
        ):
            import matplotlib.tri as mtri

            tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
            if prob == "P3":  # do not fill the hole of the annulus
                c = xy[tri.triangles].mean(axis=1)
                tri.set_mask(np.hypot(c[:, 0], c[:, 1]) < cc_inner())
            tc = ax.tricontourf(tri, val, levels=30, cmap="viridis")
            fig.colorbar(
                tc, ax=ax, shrink=0.8, format="%.1e" if title.startswith("|") else None
            )
            ax.set_aspect("equal")
            ax.set_title(title)
            ax.set_xlabel("x")
        axes[0].set_ylabel("y")
        fig.subplots_adjust(wspace=0.45)
        fig.suptitle(f"{prob}, mu = {np.round(mu, 3).tolist()}", fontsize=7)
        rows = [
            {"x": a, "y": b, "fom": f, "rom": r}
            for a, b, f, r in zip(xy[:, 0], xy[:, 1], fom, rom)
        ]
        P.save(fig, OUT, f"F5_field_{prob}", rows)


def fig_subsets(runs):
    """F6: subsampling robustness (PointNet vs POD-coef., lambda 0) and cross-mesh transfer."""
    for prob in ("P1", "P2", "P3"):
        fig, ax = plt.subplots()
        rows = []
        for enc in ("pointnet", "pod"):
            by = defaultdict(list)
            for cfg, m, folder in runs:
                if (
                    cfg["problem"] == prob
                    and cfg["encoder"] == enc
                    and cfg["lambda_mu"] == 0
                    and _main(cfg)
                ):
                    for r in m["X4_subsets"]:
                        by[r["fraction"]].append(r["field_error_mean"])
            if by:
                fr = sorted(by)
                ax.errorbar(
                    fr,
                    [np.mean(by[f]) for f in fr],
                    yerr=[np.std(by[f]) for f in fr],
                    marker="o",
                    label=ENC[enc],
                )
                rows += [
                    {
                        "encoder": enc,
                        "fraction": f,
                        "mean": np.mean(by[f]),
                        "std": np.std(by[f]),
                    }
                    for f in fr
                ]
        if not rows:
            plt.close(fig)
            continue
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("fraction of DOFs given to the encoder")
        ax.set_ylabel("rel. error of decoded field")
        ax.set_title(f"{prob} (POD-coef.: missing values set to 0)")
        ax.legend()
        P.save(fig, OUT, f"F6_subsets_{prob}", rows)
    for folder in sorted(C.RUNS.glob("*_P1_transfer_s*")):
        if (folder / "metrics.json").exists():
            m = json.loads((folder / "metrics.json").read_text())
            fig, ax = plt.subplots()
            labels = ["cartesian49", "unstructured"]
            a = [m[k]["field_error_encoded_on_target_mean"] for k in labels]
            b = [m[k]["field_error_source_latent_mean"] for k in labels]
            x = np.arange(2)
            ax.bar(x - 0.2, a, 0.4, label="encoded on target mesh")
            ax.bar(x + 0.2, b, 0.4, label="latent of training mesh")
            ax.set_xticks(x, ["49x49 Cartesian", "unstructured"])
            ax.set_yscale("log")
            ax.set_ylabel("rel. L2 error (target mesh)")
            ax.set_title("P1, trained on 33x33")
            ax.legend()
            P.save(
                fig,
                OUT,
                "F6_transfer_P1",
                [
                    {"mesh": k, "encoded": u, "source_latent": v}
                    for k, u, v in zip(labels, a, b)
                ],
            )


def fig_newton(runs):
    """F7: reduced-residual histories (seed 0, lambda 0) and iteration counts."""
    for prob in ("P1", "P2", "P3"):
        fig, ax = plt.subplots()
        rows = []
        for cfg, m, folder in runs:
            if (
                cfg["problem"] == prob
                and cfg["seed"] == 0
                and cfg["lambda_mu"] == 0
                and _main(cfg)
            ):
                pm = json.loads((folder / "per_mu.json").read_text())
                for proj, ls in (("galerkin", "-"), ("lspg", "--")):
                    h = pm[f"{proj}_history"]
                    key = (
                        "reduced_residual" if "reduced_residual" in h[0] else "residual"
                    )
                    ax.semilogy(
                        [r["iteration"] for r in h],
                        [max(r[key], 1e-17) for r in h],
                        ls,
                        marker="o",
                        label=f"{ENC[cfg['encoder']]} {PROJ[proj]}",
                    )
                    rows += [
                        {"encoder": cfg["encoder"], "projection": proj, **r} for r in h
                    ]
        if not rows:
            plt.close(fig)
            continue
        ax.set_xlabel("Newton / Gauss-Newton iteration")
        ax.set_ylabel("scaled reduced residual")
        ax.set_title(f"{prob}, test mu #0, start: training mean")
        ax.legend(fontsize=5.5)
        P.save(fig, OUT, f"F7_newton_{prob}", rows)


def fig_timing(agg):
    """F8: offline training, online per solve, compile estimate and FOM solve."""
    rows = [
        a
        for a in agg
        if a["lambda_mu"] == 0
        and a["pooling"] == MAIN_POOL
        and a["mesh"] == C.mesh_tag(C.PROBLEMS[a["problem"]]["mesh"])
    ]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    labels = [f"{a['problem']}\n{ENC[a['encoder']]}" for a in rows]
    x = np.arange(len(rows))
    axes[0].bar(
        x,
        [a["train_time_mean"] for a in rows],
        yerr=[a["train_time_std"] for a in rows],
    )
    axes[0].set_ylabel("training time [s]")
    for k, (key, lab) in enumerate(
        (
            ("online_galerkin_s", "online GAL"),
            ("online_lspg_s", "online LSPG"),
            ("compile_s", "compile (est.)"),
            ("fom_s", "FOM solve"),
        )
    ):
        axes[1].bar(
            x + (k - 1.5) * 0.2, [a[f"{key}_mean"] for a in rows], 0.2, label=lab
        )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("time [s]")
    axes[1].legend(fontsize=5.5)
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=5.5)
    fig.tight_layout()
    P.save(fig, OUT, "F8_timing", rows)


def fig_tangent(runs):
    """F9: singular values of the decoder tangent along the diagonal of the box."""
    import scimba
    from scimba_jax.rom.manifold.continuous_io import load_model
    from tests.test_jax.helpers import rom_continuous_cases as cc

    for cfg, m, folder in runs:
        if not (
            cfg["encoder"] == "pointnet"
            and cfg["seed"] == 0
            and cfg["lambda_mu"] == 0
            and _main(cfg)
        ):
            continue
        prob = cfg["problem"]
        problem = C.make_problem(prob, cfg["mesh"])
        low, high = (np.asarray(v) for v in cc.BOXES[prob])
        t = np.linspace(0, 1, 15)
        mus = low + t[:, None] * (high - low)
        free = problem.free(scimba.xp.asarray(mus[0]))
        man, enc, _ = load_model(folder, problem.shared, free)
        hom = np.asarray(problem.snapshots(scimba.xp.asarray(mus)).values).T
        z = np.asarray(scimba.vmap(man.encode)(scimba.xp.asarray(hom)))
        jac = np.asarray(
            scimba.vmap(lambda zz: man.tangent(zz).matrix())(scimba.xp.asarray(z))
        )
        sv = np.linalg.svd(jac, compute_uv=False)
        fig, ax = plt.subplots()
        for k in range(sv.shape[1]):
            ax.semilogy(t, sv[:, k], marker="o", label=rf"$\sigma_{k + 1}$")
        ax.set_xlabel("t (mu = low + t (high - low))")
        ax.set_ylabel("singular value of dD/dz")
        ax.set_title(f"{prob}, PointNet, seed 0")
        ax.legend()
        P.save(
            fig,
            OUT,
            f"F9_tangent_{prob}",
            [
                {"t": ti, **{f"sigma_{k + 1}": sv[i, k] for k in range(sv.shape[1])}}
                for i, ti in enumerate(t)
            ],
        )


def _pm(a, key, fmt="{:.2e}"):
    if a is None or np.isnan(a[f"{key}_mean"]):
        return "--"
    return f"${fmt.format(a[f'{key}_mean'])} \\pm {fmt.format(a[f'{key}_std'])}$"


def tables(agg, base):
    """T1-T4 (booktabs)."""
    t1 = r"""\begin{tabular}{llllll}
\toprule
Problem & Domain & PDE / BC & $\mu$ & $p$ & $r$ \\
\midrule
P1 & $(-\pi/2,\pi/2)^2$ & $-\Delta u=f$, $u=0$ & $[-0.5,0.5]^2$ & 2 & 2 \\
P2 & $(0,1)^2$ & $-\nabla\cdot(D\nabla u)=f$, $u=0$ & $[0.4,0.6]^2\times[0.01,1]\times[0.1,0.8]$ & 4 & 4 \\
P3 & $0.25<|x|<1$ & $-\Delta u=0$, Dirichlet outer, Robin inner & $[2.4,2.6]$ & 1 & 1 \\
\bottomrule
\end{tabular}
"""
    (OUT / "T1_benchmarks.tex").write_text(t1)
    lines = [
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Problem & Method & Recon. & Galerkin & LSPG ($M^{-1}$) & LSPG ($K_0^{-1}$) \\",
        r"\midrule",
    ]
    for prob in ("P1", "P2", "P3"):
        r_dec = C.PROBLEMS[prob]["r"]
        b = base.get(prob)
        if b:
            ranks = [
                x["r"]
                for x in b["rows"]
                if x.get("projection") == "galerkin" and "mean" in x
            ]
            for rr in sorted({r_dec, max(ranks)}):
                g = next(
                    (
                        x
                        for x in b["rows"]
                        if x.get("projection") == "galerkin"
                        and x["r"] == rr
                        and "mean" in x
                    ),
                    None,
                )
                s = next(
                    (
                        x
                        for x in b["rows"]
                        if x.get("projection") == "lspg"
                        and x["r"] == rr
                        and "mean" in x
                    ),
                    None,
                )
                e = next(
                    (
                        x
                        for x in b["rows"]
                        if x.get("projection") == "lspg_energy" and x["r"] == rr
                    ),
                    None,
                )
                if g:
                    lines.append(
                        f"{prob} & POD $r={rr}$ & ${g['projection_error_mean']:.2e}$ & ${g['mean']:.2e}$ & "
                        f"{'$%.2e$' % s['mean'] if s else '--'} & "
                        f"{'$%.2e$' % e['mean'] if e else '--'} \\\\"
                    )
        for enc in ENC:
            for lam in (0.0, 0.1):
                a = next(
                    (
                        x
                        for x in agg
                        if x["problem"] == prob
                        and x["encoder"] == enc
                        and x["lambda_mu"] == lam
                        and x["pooling"] == MAIN_POOL
                        and x["mesh"] == C.mesh_tag(C.PROBLEMS[prob]["mesh"])
                    ),
                    None,
                )
                if a:
                    lines.append(
                        f"{prob} & {ENC[enc]}, $\\lambda={lam:g}$ ({a['n_seeds']}) & {_pm(a, 'recon')} & "
                        f"{_pm(a, 'galerkin')} & {_pm(a, 'lspg')} & "
                        f"{_pm(a, 'lspg_energy')} \\\\"
                    )
        if lines[-1] != r"\midrule":
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (OUT / "T2_main_errors.tex").write_text("\n".join(lines) + "\n")
    lines = [
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Pooling & $\lambda$ & seeds & Recon. & Galerkin & $R^2(z,\tilde\mu)$ \\",
        r"\midrule",
    ]
    for pool in ("max", "mean", "mean+max"):
        for lam in (0.0, 0.1):
            a = next(
                (
                    x
                    for x in agg
                    if x["problem"] == "P1"
                    and x["encoder"] == "pointnet"
                    and x["lambda_mu"] == lam
                    and x["pooling"] == pool
                    and x["mesh"] == C.mesh_tag(C.PROBLEMS["P1"]["mesh"])
                ),
                None,
            )
            if a:
                lines.append(
                    f"{pool} & {lam:g} & {a['n_seeds']} & {_pm(a, 'recon')} & {_pm(a, 'galerkin')} & "
                    f"{_pm(a, 'r2', '{:.3f}')} \\\\"
                )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T3_pointnet_ablation.tex").write_text("\n".join(lines) + "\n")
    lines = [
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Problem & Encoder & Train [s] & Online GAL [ms] & Online LSPG [ms] & FOM [ms] \\",
        r"\midrule",
    ]
    for a in agg:
        if (
            a["lambda_mu"] == 0
            and a["pooling"] == MAIN_POOL
            and a["mesh"] == C.mesh_tag(C.PROBLEMS[a["problem"]]["mesh"])
        ):
            lines.append(
                f"{a['problem']} & {ENC[a['encoder']]} & {_pm(a, 'train_time', '{:.0f}')} & "
                f"${1e3 * a['online_galerkin_s_mean']:.1f}$ & ${1e3 * a['online_lspg_s_mean']:.1f}$ & "
                f"${1e3 * a['fom_s_mean']:.0f}$ \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T4_costs.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = list(decoder_runs())
    agg = aggregate()
    base = _baselines()
    for step in (
        lambda: fig_training(runs),
        lambda: fig_latent(runs),
        lambda: fig_errors(runs),
        lambda: fig_rank(agg, base),
        lambda: fig_subsets(runs),
        lambda: fig_newton(runs),
        lambda: fig_timing(agg),
        lambda: tables(agg, base),
        lambda: fig_fields(runs),
        lambda: fig_tangent(runs),
    ):
        step()
    print("assets in", OUT)


if __name__ == "__main__":
    main()
