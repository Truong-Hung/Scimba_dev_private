"""Figures of the continuous-decoder study: each saved as PDF + PNG + CSV."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.continuous_decoder import common as C  # noqa: E402

STYLE = Path(__file__).with_name("article.mplstyle")
plt.style.use(str(STYLE))


def save(fig, folder: Path, name: str, rows: list[dict]) -> None:
    """Write ``name.pdf``, ``name.png`` and the plotted data ``name.csv``."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    C.write_csv(folder / f"{name}.csv", rows)


def training_curve(folder: Path, name: str, logs: list[dict]) -> None:
    """F1 of one run: training loss and validation error vs step."""
    fig, ax = plt.subplots()
    steps = [r["step"] for r in logs]
    ax.semilogy(
        steps, [r["train_reconstruction"] for r in logs], label="train (rel. MSE)"
    )
    ax.semilogy(steps, [r["val_rel_l2"] for r in logs], label="validation (rel. L2)")
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("error")
    ax.legend()
    save(fig, folder, name, logs)


def latent_chart(folder: Path, name: str, rows: list[dict]) -> None:
    """F2 of one run: each latent against each rescaled parameter."""
    zs = sorted(k for k in rows[0] if k.startswith("z_"))
    ms = sorted(k for k in rows[0] if k.startswith("mu_tilde_"))
    fig, axes = plt.subplots(
        len(zs),
        len(ms),
        figsize=(1.7 * len(ms) + 0.6, 1.5 * len(zs) + 0.4),
        squeeze=False,
    )
    for i, z in enumerate(zs):
        for j, m in enumerate(ms):
            ax = axes[i][j]
            ax.plot([r[m] for r in rows], [r[z] for r in rows], "o", ms=2.5)
            ax.set_xlabel(rf"$\tilde\mu_{j + 1}$")
            ax.set_ylabel(f"$z_{i + 1}$")
    fig.tight_layout()
    save(fig, folder, name, rows)
