"""Stage solvers of the unsteady cylinder, side by side.

The same steps with each solver of ``SOLVERS`` (``--solvers`` picks some): nonlinear
and linear iterations per step, time per step warm, first chunk (compilation
included), C_D and C_L reached (which must agree). The options of
``solve_cylinder_schaefer_turek_unsteady_2d.py`` set the mesh, dt, Re...; ``--restart
file.npz`` starts from a saved developed flow of the same mesh, which is where the
solvers differ (from rest otherwise).

Usage: ``python compare_cylinder_unsteady_solvers.py [--solvers a,b,...] [--chunks 3]
[--json table.json] [--no-plot] [options of the run]``.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from schaefer_turek import Channel
from solve_cylinder_schaefer_turek_unsteady_2d import NotConvergedError, parse, run

SOLVERS = {
    "cahouet_chabat": "--schur cahouet_chabat",
    "pcd": "--schur pcd",
    "lsc": "--schur lsc",
    "linear_cahouet_chabat": "--schur cahouet_chabat --linearly-implicit",
    "linear_lsc": "--schur lsc --linearly-implicit",
    "schwarz": "--schur cahouet_chabat --smoother schwarz",
    "fas": "--solver fas",
    "fas_stage": "--solver fas --vanka stage",
    "newton_plain": "--chord 1 --guess 1",
}


def compare(names, options, n_chunks):
    """One row per solver, the same steps."""
    base = parse(options)
    channel = Channel(base.mesh_size, base.levels)
    print(channel.describe())
    start, t0 = None, 0.0
    if base.restart:
        saved = np.load(base.restart)
        start, t0 = saved["final"], float(saved["t"][-1])
    rows = []
    for name in names:
        args = parse([*options, *SOLVERS[name].split()])
        args.t_end = t0 + n_chunks * args.chunk * args.dt
        try:
            history, info = run(args, channel, start, t0, quiet=True)
        except NotConvergedError as failure:
            rows.append(dict(solver=name, failed=str(failure)))
            print(f"{name:24s} NOT CONVERGED: {failure}", flush=True)
            continue
        rows.append(
            dict(
                solver=name,
                nonlinear=float(history["nonlinear"].mean()),
                krylov=float(history["krylov"].mean()),
                cd=float(history["cd"][-1]),
                cl=float(history["cl"][-1]),
                **info,
            )
        )
        r = rows[-1]
        print(
            f"{name:24s} per step: {r['nonlinear']:5.1f} nonlinear {r['krylov']:6.1f} "
            f"linear {r['ms_per_step']:7.0f} ms | set-up {r['setup_s']:5.1f} s, first "
            f"chunk {r['cold_s']:5.1f} s | C_D {r['cd']:.5f} C_L {r['cl']:+.5f}",
            flush=True,
        )
    return rows


def draw(rows, dt):
    rows = [r for r in rows if "failed" not in r]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    names = [r["solver"] for r in rows]
    for ax, key, title in zip(
        axes, ("ms_per_step", "krylov"), ("ms per step", "linear iterations per step")
    ):
        ax.barh(names, [r[key] for r in rows])
        ax.invert_yaxis()
        ax.set_title(f"{title}, dt = {dt:.5f}")
        ax.grid(axis="x", alpha=0.3)
    return fig


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], allow_abbrev=False
    )
    parser.add_argument("--solvers", default=",".join(SOLVERS))
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--json", default="cylinder_unsteady_solvers.json")
    parser.add_argument("--no-plot", action="store_true")
    args, options = parser.parse_known_args()
    if "--chunk" not in options:
        options += ["--chunk", "6"]
    rows = compare(args.solvers.split(","), options, args.chunks)
    base = parse(options)
    with open(args.json, "w") as f:
        json.dump(dict(options=vars(base), rows=rows), f, indent=2)
    print(f"table in {args.json}")
    if not args.no_plot:
        draw(rows, base.dt)
        plt.show()


if __name__ == "__main__":
    main()
