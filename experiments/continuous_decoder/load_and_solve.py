r"""Load a saved continuous decoder and solve for one mu, with no training.

Reads ``<run_dir>/checkpoints/{best,last}`` (written by the C1 example runs or
``scimba_jax.rom.manifold.continuous_io.save_model``), rebuilds the problem
and mesh from spec.json, solves the reduced problem at ``mu`` (Galerkin or
LSPG, full decode, start at the saved mean code), then solves the FOM at the
same ``mu`` and prints the relative L2 error between the two.

No training snapshot is read: the ROM is assembled on ``mu`` itself with a
zero snapshot (it only feeds the encoder-based start, which is replaced by the
saved mean code) and no Newton iterates.

Example::

    uv run python experiments/continuous_decoder/load_and_solve.py \\
        examples/examples_jax/rom/outputs/continuous_decoder_poisson --mu 0.1 -0.2
"""

from __future__ import annotations

import argparse
import time

import jax
import numpy as np

import scimba
from scimba_jax.rom.manifold.continuous import drop_encoder
from scimba_jax.rom.manifold.continuous_io import build_problem, load_model, load_spec
from scimba_jax.rom.nonlinear import NonlinearROM

jax.config.update("jax_enable_x64", True)


def main() -> None:
    """Parse the arguments, load, solve, compare with the FOM."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="run folder holding checkpoints/")
    parser.add_argument("--mu", type=float, nargs="+", required=True)
    parser.add_argument("--fmt", choices=("npz", "pth"), default="npz")
    parser.add_argument("--last", action="store_true", help="last, not best checkpoint")
    parser.add_argument(
        "--projection", choices=("galerkin", "lspg"), default="galerkin"
    )
    args = parser.parse_args()

    best = not args.last
    spec = load_spec(args.run_dir, best=best)
    problem = build_problem(spec)
    t0 = time.perf_counter()
    manifold, spec, extras = load_model(
        args.run_dir, fmt=args.fmt, best=best, space=problem.shared
    )
    print(
        f"loaded {spec['checkpoint']} checkpoint ({args.fmt}): problem "
        f"{spec['problem']}, r = {spec['r']}, step {spec.get('step')}, validation "
        f"error {spec.get('validation_error')}, commit {spec['git_commit'][:10]} "
        f"({time.perf_counter() - t0:.1f} s)"
    )
    mu = scimba.xp.asarray([args.mu])
    n = int(spec["coordinates"]["shape"][0])
    rom = NonlinearROM.build(
        problem,
        None,
        mu,
        manifold=manifold,
        snapshots=np.zeros((n, 1)),
        hyper_reduction="none",
        projection=args.projection,
        n_iterates=0,
    )
    rom.manifold = drop_encoder(rom.manifold)
    rom.__dict__.pop("_scimba_online", None)
    initial = extras.get("mean_code")
    if initial is None:
        print("no mean code saved: starting at z = 0")
    t0 = time.perf_counter()
    z, report = rom.solve_batch(mu, return_report=True, initial=initial)
    z = scimba.block_until_ready(z)
    t_rom = time.perf_counter() - t0
    u_rom = np.asarray(rom.field(z, mu).dofs())[0]
    t0 = time.perf_counter()
    u_fom = np.asarray(problem.solve_batch(mu)[0])[0]
    t_fom = time.perf_counter() - t0
    mass = manifold.full_inner_product()  # the L2 mass of the space
    err = float(mass.norm(u_rom - u_fom) / mass.norm(u_fom))
    print(
        f"mu = {args.mu}: z* = {np.asarray(z)[0]}, {args.projection} iterations "
        f"{int(np.asarray(report.n_iter)[0])}, converged "
        f"{bool(np.asarray(report.converged)[0])}"
    )
    print(
        f"relative L2 error vs FOM: {err:.3e}  (ROM {t_rom:.2f} s, FOM {t_fom:.2f} s)"
    )


if __name__ == "__main__":
    main()
