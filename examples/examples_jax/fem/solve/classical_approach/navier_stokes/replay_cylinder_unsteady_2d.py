"""Draw again a saved run of ``solve_cylinder_schaefer_turek_unsteady_2d.py``.

From the ``.npz`` history, without solving anything: the snapshots (vorticity, speed
or pressure, one colour scale), C_D, C_L and Delta p in time, the spectrum of C_L,
and the solver's iterations per step.

Usage: ``python replay_cylinder_unsteady_2d.py [cylinder_unsteady.npz]
[--times t1,t2,...] [--fields vorticity,speed,pressure] [--movie flow.gif]
[--save prefix] [--no-plot]``. ``--times`` picks among the snapshots stored
by the run (its own ``--times``), the nearest one to each; ``--movie`` animates the
stored snapshots (ask the run for many of them).
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from schaefer_turek import CX, CY, DIAMETER, Channel, H, L, R

import scimba
from scimba_jax.plots.plots_galerkin import flow_grid_2d, plot_flow_snapshots_2d


def outside_cylinder(x, y):
    return (x - CX) ** 2 + (y - CY) ** 2 > R**2


def sampled(config, history, times=None, channel=None, n_plot=440):
    """``(times, grids)``: the stored snapshots nearest to ``times`` (all of them)."""
    stored = history["snapshot_times"]
    picked = np.arange(len(stored))
    if times is not None:
        picked = np.unique([np.argmin(np.abs(stored - t)) for t in times])
    if channel is None:
        channel = Channel(config["mesh_size"], config["levels"])
    velocity, pressure = channel.velocity, channel.pressure
    n_u = int(velocity.ndof_linear)
    grids = []
    for k in picked:
        dofs = scimba.xp.asarray(history["snapshots"][k], dtype=float)
        velocity.dofsl = dofs[:n_u].reshape(velocity.dofsl.shape)
        pressure.dofsl = dofs[n_u:].reshape(pressure.dofsl.shape)
        grids.append(
            flow_grid_2d(velocity, pressure, (0.0, L, 0.0, H), n_plot, outside_cylinder)
        )
    return stored[picked], grids


def shedding(history):
    """``(times of the maxima of C_L, period)`` of the last cycles, or None."""
    from solve_cylinder_schaefer_turek_unsteady_2d import benchmark_values, peaks

    values = benchmark_values(history)
    if values is None:
        return None
    period = DIAMETER / values["Strouhal"]
    late = history["t"] > history["t"][-1] - 1.5
    return peaks(history["t"][late], history["cl"][late])[0], period


def time_title(t, cycle):
    """The time, and its phase from a maximum of C_L once the shedding is there."""
    title = f"t = {t:.3f}"
    if cycle is None or t < cycle[0][0] or len(cycle[0]) < 2:
        return title
    maxima, period = cycle
    phase = (t - maxima[maxima <= t][-1]) / period
    return title + f"   (max $C_L$ + {phase:.2f} T)"


def draw_histories(config, history):
    """C_D, C_L and Delta p in time; the spectrum of C_L; the iterations."""
    t = history["t"]
    cycle = shedding(history)
    late = t > t[-1] - min(1.0, 0.4 * (t[-1] - t[0]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), layout="constrained")
    solver = "FAS" if config["solver"] == "fas" else f"Newton, {config['schur']}"
    case = f" {config['case'].upper()}" if config["re"] == 100.0 else ""
    fig.suptitle(
        f"Cylinder{case}, Re = {config['re']:g}, {config['n_dofs']} DOFs, "
        f"{config['tableau']}, dt = {config['dt']:.5f}, {solver}"
    )
    names = ("cd", "cl", "dp")
    labels = ("$C_D$", "$C_L$", r"$\Delta p$")
    for ax, name, label in zip(axes[0], names, labels):
        ax.plot(t, history[name], lw=1.0)
        ax.set_title(label)
        ax.set_xlabel("t")
        ax.grid(alpha=0.3)
        if cycle is None or name == "cl":
            continue
        # the oscillation, small against the mean: the last unit of time
        inset = ax.inset_axes([0.42, 0.1, 0.55, 0.38])
        inset.plot(t[late], history[name][late], lw=1.0)
        inset.grid(alpha=0.3)
        inset.tick_params(labelsize=8)
        inset.set_title(f"last {t[-1] - t[late][0]:.1f}", fontsize=8)
    ax = axes[1, 0]
    if cycle is not None:
        window = t > t[-1] - min(2.0, 0.4 * (t[-1] - t[0]))
        signal = history["cl"][window] - history["cl"][window].mean()
        padded = 32 * signal.size
        power = np.abs(np.fft.rfft(signal * np.hanning(signal.size), padded))
        strouhal = np.fft.rfftfreq(padded, t[1] - t[0]) * DIAMETER
        ax.semilogy(strouhal, power / power.max(), lw=1.0)
        ax.set_ylim(1e-5, 2.0)
        ax.set_xlim(0.0, 1.5)
        ax.axvline(DIAMETER / cycle[1], color="C3", lw=0.8, ls="--")
        ax.set_title(f"Spectrum of $C_L$, St = {DIAMETER / cycle[1]:.4f}")
        ax.set_xlabel(r"$f D / \bar U$")
        ax.grid(alpha=0.3)
    else:
        ax.set_axis_off()
        last = "\n".join(
            f"{label} = {history[name][-1]:.5f}" for name, label in zip(names, labels)
        )
        ax.text(0.1, 0.5, f"no established shedding\nat the end:\n{last}", fontsize=13)
    ax = axes[1, 1]
    nonlinear = "FAS cycles" if config["solver"] == "fas" else "Newton"
    ax.step(t, history["krylov"], label="FGMRES", lw=1.0)
    ax.step(t, history["nonlinear"], label=nonlinear, lw=1.0)
    ax.set_ylim(bottom=0)
    ax.set_title("Iterations per step (all stages)")
    ax.set_xlabel("t")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1, 2]
    if cycle is None:
        ax.set_axis_off()
        return fig
    ax.plot(history["cd"][late], history["cl"][late], lw=1.0)
    ax.set_xlabel("$C_D$")
    ax.set_ylabel("$C_L$")
    ax.set_title(f"Limit cycle, last {t[-1] - t[late][0]:.1f}")
    ax.grid(alpha=0.3)
    return fig


def draw(config, history, times=None, fields=("vorticity",), channel=None):
    """Every figure of a run; returns ``{name: figure}`` (shown by the caller)."""
    figures = {"histories": draw_histories(config, history)}
    if len(history["snapshot_times"]):
        stored, grids = sampled(config, history, times, channel)
        cycle = shedding(history)
        titles = [time_title(t, cycle) for t in stored]
        for field in fields:
            fig, axes = plot_flow_snapshots_2d(grids, titles, field, show=False)
            for ax in axes.ravel()[: len(grids)]:
                ax.add_patch(plt.Circle((CX, CY), R, color="0.6"))
            figures[field] = fig
    return figures


def movie(config, history, path, field="vorticity", channel=None):
    """The stored snapshots as an animation (a ``.gif``)."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    stored, grids = sampled(config, history, None, channel, n_plot=300)
    limit = np.percentile(np.abs(np.stack([g[field].filled(0) for g in grids])), 95)
    levels = np.linspace(-limit, limit, 31)
    fig, ax = plt.subplots(figsize=(10, 2.4), layout="constrained")

    def frame(k):
        ax.clear()
        g = grids[k]
        ax.contourf(
            g["X"], g["Y"], g[field], levels=levels, cmap="RdBu_r", extend="both"
        )
        ax.add_patch(plt.Circle((CX, CY), R, color="0.6"))
        ax.set_aspect("equal")
        ax.set_title(f"{field}, t = {stored[k]:.3f}")

    FuncAnimation(fig, frame, frames=len(grids)).save(path, PillowWriter(fps=12))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("history", nargs="?", default="cylinder_unsteady.npz")
    parser.add_argument("--times", type=lambda s: [float(t) for t in s.split(",")])
    parser.add_argument("--fields", default="vorticity,speed,pressure")
    parser.add_argument("--movie", help="write the snapshots to this .gif")
    parser.add_argument("--save", help="save the figures as <save>_<name>.png")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    saved = np.load(args.history)
    config = json.loads(str(saved["config"]))
    history = {k: saved[k] for k in saved.files if k != "config"}
    channel = Channel(config["mesh_size"], config["levels"])
    figures = draw(config, history, args.times, args.fields.split(","), channel)
    if args.save:
        for name, fig in figures.items():
            fig.savefig(f"{args.save}_{name}.png", dpi=110)
    if args.movie:
        movie(config, history, args.movie, channel=channel)
    if not args.no_plot:
        plt.show()


if __name__ == "__main__":
    main()
