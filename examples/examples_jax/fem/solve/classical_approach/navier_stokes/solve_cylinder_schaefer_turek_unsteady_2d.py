r"""Unsteady flow past a cylinder, Schäfer-Turek 2D-2 (Re = 100, vortex shedding).

    d_t u + (u . grad) u - nu Delta u + grad p = 0,   -div u = 0

Channel [0, 2.2] x [0, 0.41], cylinder of radius 0.05 centred at (0.2, 0.2), rho =
1, parabolic inflow of maximum 1.5 (U_mean = 1, D = 0.1), no-slip on the walls and
the cylinder, do-nothing outflow, nu = U_mean D / Re (1e-3 at Re = 100). The inflow
is ramped from rest over ``--ramp`` (default 1) by (1 - cos(pi t)) / 2; the shedding
is established around t = 5.5. ``--case 2d-3``: the inflow times sin(pi t / 8) on
[0, 8], without ramp. Mesh, spaces, multigrids and forces: ``schaefer_turek.py``.

Space: Taylor-Hood Q2/Q1 on a curved gmsh mesh. Time: ``TimeDiscreteFEschemeMultiSpace``
with a stiffly accurate DIRK; the pressure is an algebraic component (mass weight
0). TR-BDF2 by default: L-stable, and second order for the velocity AND the
pressure, where the SDIRK methods (Pareschi-Russo, Alexander) lose the pressure to
order 1 (index 2). One compiled program for the whole run (chunks of a scan).

Forces by the residual at every step, inertia included: the unsteady momentum
residual M d_t u + A(u), the cylinder left free, summed over its nodes, with the
rate d_t u of the last stage (``TimeDiscreteFEscheme.reaction``).

Stage solver (``--solver``, ``--schur``, ``--smoother``): each stage starts from an
extrapolation in time (``--guess``), then Newton steps on one linearisation
(``--chord``), FGMRES, a block triangular preconditioner, one velocity V(1,1) and a Schur
complement among Cahouet-Chabat (default), PCD and LSC; ``--linearly-implicit`` stops
after one Newton step; ``--solver fas`` is the nonlinear multigrid with Vanka stars, all
the patches at once, ``F`` once per smoothing and the Jacobian between the sweeps, the
patch inverses kept over a chunk of steps (``--vanka``). Per time step (2 stages), warm,
quiet machine, 24 092 DOFs, developed shedding, ||F|| <= 1e-6 dt:

    solver (Newton steps or cycles / FGMRES)    dt = 1/120           dt = 1/480
    Newton, Cahouet-Chabat                      4 / 22.4 / 71.5 ms   2 / 16.2 / 57.3 ms
    the same, --guess 3                         2 / 21.9 / 65.9 ms   2 / 17.9 / 60.0 ms
    Newton, LSC                                 4 / 15.0 / 113 ms
    linearly implicit                           2 / 19.4 / 58.5 ms
    FAS V(4,4)                                  4.3 cycles / 141 ms  4.0 cycles / 123 ms
    before (2026-11-24): Newton                 4 / 28.0 / 130 ms    4 / 17.6 / 103 ms
                         FAS V(1,1)             6 cycles / 1090 ms   4 cycles / 792 ms

On 95 128 DOFs (dt = 1/200): 417 -> 246 ms, FGMRES 20.0 -> 21.6. At Re = 400 (dt = 1/250)
the convection makes the Jacobi sweeps of fixed weight 0.5 amplify (78 FGMRES per step in
the mean, 727 at worst); the l1 weights (``--smoother l1_jacobi``, the choice of ``auto``
above Re = 200) take 44, and 34 with ``--guess 3`` (718 -> 409 and 343 ms).

A run that does not converge STOPS with the step, the residual and what to try. From
rest, the inflow ramp plays the part of a continuation; ``--re-start R0`` also
brings the viscosity from its value at R0 to the one at Re over ``--re-ramp``.

Reference: max C_D, max C_L, Strouhal, Delta p(t0 + 1/(2f)), t0 a maximum of C_L.
FEATFLOW's official series of 2014 (level 6, dt = 1/1600, downloaded from its 2D-2 page
and analysed here): 3.2274, 0.9866, 0.30184, 2.4852. Schäfer & Turek 1996: 3.22-3.24,
0.99-1.01, 0.295-0.305, 2.46-2.50, as tabulated in arXiv:1902.06168 (the paper itself was
not accessible; FEATFLOW's C_L is just below its interval).
Measured here: 24 092 DOFs, dt = 1/120: 3.2221, 0.9820, 0.3012, 2.5071 (190 s);
95 128 DOFs, dt = 1/200: 3.2256, 0.9854, 0.3018, 2.4914 (752 s). See the README for the
other Reynolds numbers and what is not verified.

Usage: ``python solve_cylinder_schaefer_turek_unsteady_2d.py [--mesh-size 0.12]
[--levels 3] [--re 100] [--dt 0.00833] [--t-end 8] [--solver newton|fas]
[--schur cahouet_chabat|pcd|lsc] [--tableau tr_bdf2] [--times t1,t2,...]
[--output file.npz] [--no-plot] ...`` (``--help``). The history goes to a ``.npz`` that
``replay_cylinder_unsteady_2d.py`` draws again; ``compare_cylinder_unsteady_solvers.py``
compares solvers. Needs the optional mesh extra (gmsh).
"""

import argparse
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from schaefer_turek import (
    DIAMETER,
    NO_SLIP,
    Channel,
    Inflow,
    P,
    U,
    coefficients,
    force_on_cylinder,
    zero_velocity,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEschemeMultiSpace,
    stage_coefficients,
)
from scimba_jax.linear_approximation.solvers import NewtonKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG, FASSolver
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    MultigridInverse,
)
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
    vanka_star_patches,
)
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
)
from scimba_jax.time_discrete import butcher_tableau
from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
    ExtrapolatedGuess,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic

xp = scimba.xp
U_MAX, U_MEAN = 1.5, 1.0
TABLEAUX = {
    "tr_bdf2": butcher_tableau.build_tr_bdf2_tableau,
    "implicit_euler": butcher_tableau.build_implicit_euler_tableau,
    "pareschi_russo": butcher_tableau.build_pareschi_russo_tableau,
    "alexander": butcher_tableau.build_alexander_tableau,
}
REFERENCE = {  # (low, high) of Schäfer & Turek 1996, FEATFLOW's level 6 series
    "max C_D": (3.22, 3.24, 3.2274),
    "max C_L": (0.99, 1.01, 0.9866),
    "Strouhal": (0.295, 0.305, 0.30184),
    "Delta p": (2.46, 2.50, 2.4852),
}


# ── The problem: data that move in time, every number a leaf ─────────────────


def smooth_step(s):
    """0 for s <= 0, 1 for s >= 1, (1 - cos(pi s)) / 2 between."""
    return 0.5 * (1.0 - xp.cos(np.pi * xp.clip(s, 0.0, 1.0)))


class Dirichlet2D(ScimbaPytree):
    """``t -> {side: datum}``: the inflow history, no-slip elsewhere."""

    ramp = dynamic()

    def __init__(self, case, ramp):
        self.case = case
        self.ramp = ramp

    def __call__(self, t):
        if self.case == "2d-3":
            u_max = U_MAX * xp.sin(np.pi * t / 8.0)
        else:
            u_max = U_MAX * smooth_step(t / self.ramp)
        sides = {f"0/{side}": zero_velocity for side in NO_SLIP}
        return {"0/inlet": Inflow(u_max), **sides}


class NavierStokesInTime(ScimbaPytree):
    """``t -> weak form``: nu from its value at ``re_start`` to the one at ``re``."""

    re = dynamic()
    re_start = dynamic()
    re_ramp = dynamic()

    def __init__(self, re, re_start=None, re_ramp=1.0):
        self.re = xp.asarray(re, dtype=float)
        self.re_start = (
            self.re if re_start is None else xp.asarray(re_start, dtype=float)
        )
        self.re_ramp = xp.asarray(re_ramp, dtype=float)

    def __call__(self, t):
        start, end = (U_MEAN * DIAMETER / re for re in (self.re_start, self.re))
        nu = start + (end - start) * smooth_step(t / self.re_ramp)
        return NavierStokesWeakForm(dim=2, viscosity=nu)


def stage_step_and_viscosity(scheme):
    """``(a_ii dt, nu)`` of the stage being solved, for the preconditioners."""
    return stage_coefficients(scheme, "viscosity")


# ── The discretisation and its stage solver ──────────────────────────────────


def time_scheme(args, spaces, solver):
    scheme = TimeDiscreteFEschemeMultiSpace(
        NavierStokesInTime(args.re, args.re_start, args.re_ramp),
        spaces,
        TABLEAUX[args.tableau](),
        args.dt,
        dirichlet_factory=Dirichlet2D(args.case, xp.asarray(args.ramp, dtype=float)),
        mass_weights=(1.0, 1.0, 0.0),
        solver=solver,
    )
    if args.guess > 1:  # each stage starts from an extrapolation in time
        scheme.stage_initial_guess = ExtrapolatedGuess(args.guess)
    return scheme


def smoother_name(args):
    """``--smoother``; ``auto``: Jacobi, and its l1 weights above Re = 200."""
    if args.smoother != "auto":
        return args.smoother
    return "jacobi" if args.re <= 200.0 else "l1_jacobi"


def block_preconditioner(args, channel):
    """One sweep [p, u]: the Schur complement, then one velocity V-cycle."""
    smoother = {
        "jacobi": DampedJacobiSmoother(omega=0.5),
        "l1_jacobi": DampedJacobiSmoother(omega=1.0, l1=True),
        "schwarz": Schwarz(),
    }[smoother_name(args)]
    # mass dominated: V(1,1), the coarsest level smoothed and not factorised
    mg = channel.velocity_multigrid(
        smoother, coarse="smoother", nu_pre=1, nu_post=1, nu_coarse=2
    )
    return BlockSchurPreconditioner(
        sweep=[P, U],
        inverses={
            U: MultigridInverse(mg, component=U),
            P: channel.schur_inverse(args.schur, stage_step_and_viscosity),
        },
    )


def fas_multigrid(args, channel):
    """The FAS template: every level a stage of the time scheme, Vanka stars."""

    def stage(level):
        spaces = channel.spaces_of(level)
        return time_scheme(args, spaces, NewtonKrylov()).stage_probe()

    hierarchy = build_hierarchy_nested(
        stage, channel.levels, coarse_blocks="rediscretised"
    )
    # All the patches at once (the shared DOFs weighted), the residual evaluated
    # at the start of the sweeps and updated by the Jacobian between them.
    smoother = Schwarz(
        patches=vanka_star_patches,
        nonlinear=True,
        linear_updates=True,
        combine="additive",
        scaling="multiplicity",
        omega=0.7,
        precision="float32",
    )
    return MG(
        hierarchy,
        smoother,
        nu_pre=4,
        nu_post=4,
        fas=True,
        setup=False,
        coarse_solver="chord",
    )


@scimba.jit
def set_up(template, scheme, dofs):
    """The FAS cycle set up on a stage (patch inverses, coarse factors)."""
    return template.on_scheme(scheme, dofs)


def stage_solver(args, channel):
    if args.solver == "fas":
        freeze = "smoothers" if args.vanka == "chunk" else False
        mg = fas_multigrid(args, channel)
        return FASSolver(mg, tol=args.tol, max_cycles=60, freeze=freeze)
    options = dict(
        tol=args.tol,
        cg_solver="fgmres:20",
        preconditioner=block_preconditioner(args, channel),
        max_iter_linear=300,
    )
    if args.linearly_implicit:
        return LinearKrylov(**options)
    return NewtonKrylov(
        max_iter=20, chord_steps=args.chord, rebuild_preconditioner=True, **options
    )


# ── The time loop, its forces and its failures ───────────────────────────────


class Observer(ScimbaPytree):
    """C_D, C_L, Delta p, the solver's iterations and the state of every step."""

    drop = dynamic()

    def __init__(self, channel):
        self.nodes = channel.cylinder_nodes()
        self.n_u = int(channel.velocity.ndof_linear)
        self.drop = channel.pressure_drop_weights()

    def __call__(self, record):
        residual = record.scheme.reaction(record.dofsl, record.rate, record.t)
        drag, lift = coefficients(
            force_on_cylinder(residual[: self.n_u], self.nodes), U_MEAN
        )
        reports = record.reports
        return {
            "t": record.t,
            "cd": drag,
            "cl": lift,
            "dp": self.drop @ record.dofsl[self.n_u :],
            "nonlinear": sum(r.n_iter for r in reports),
            "krylov": sum(r.n_linear for r in reports),
            "residual": xp.stack([r.residual for r in reports]).max(),
            "converged": xp.stack([r.converged for r in reports]).all(),
            "dofs": record.dofsl,
        }


class NotConvergedError(RuntimeError):
    """A stage solve stopped above its tolerance: the run is abandoned."""


def check(args, out, first_step):
    """Raise at the first step of a chunk whose stage solves did not converge."""
    good = out["converged"] & np.isfinite(out["residual"]) & np.isfinite(out["cd"])
    if good.all():
        return
    k = int(np.argmin(good))
    raise NotConvergedError(
        f"the stage solver did not converge at step {first_step + k + 1} (t = "
        f"{out['t'][k]:.4f}): ||F|| = {out['residual'][k]:.2e} > {args.tol:.1e} after "
        f"{int(out['nonlinear'][k])} nonlinear and {int(out['krylov'][k])} linear "
        "iterations. Try a smaller --dt, a finer mesh (--levels), a start at a lower "
        "Reynolds number (--re-start), or another --schur."
    )


def default_times(args):
    """Eight snapshots: the onset of the wake, then one shedding period (St ~ 0.3)."""
    period = DIAMETER / (0.3 * U_MEAN)
    late = [args.t_end - k * period / 4.0 for k in (3, 2, 1, 0)]
    onset = [f * args.t_end for f in (0.125, 0.25, 0.5, 0.75)]
    return [t for t in (*onset, *late) if t > 0.0]


def run(args, channel=None, start=None, t0=0.0, quiet=False):
    """Time-step and return ``(history, info)``, numpy arrays.

    Args:
        args: The options (:func:`parse`).
        channel: The :class:`Channel`, or None to build it.
        start: The DOFs at ``t0``; at rest by default.
        t0: The initial time.
        quiet: Do not print the progress.
    """
    began = time.perf_counter()
    channel = Channel(args.mesh_size, args.levels) if channel is None else channel
    scheme = time_scheme(
        args, [channel.velocity, channel.pressure], stage_solver(args, channel)
    )
    observe = Observer(channel)
    dofs = xp.zeros(channel.n_dofs) if start is None else xp.asarray(start)
    setup = time.perf_counter() - began
    n_steps = int(round((args.t_end - t0) / args.dt))
    n_chunks = max(1, -(-n_steps // args.chunk))
    nu = U_MEAN * DIAMETER / args.re
    if not quiet:
        print(f"{channel.describe()}; Re = {args.re:g}, nu = {nu:.3e}")
        print(f"{args.tableau}, dt = {args.dt:.5f}, {n_chunks * args.chunk} steps; "
              f"{solver_name(args)}, ||F|| <= {args.tol:.1e}; set-up {setup:.1f} s")  # fmt: skip
    wanted = np.array(args.times if args.times else default_times(args))
    chunks, seconds, snapshots = [], [], {}
    for k in range(n_chunks):
        if args.solver == "fas" and args.vanka == "chunk":
            # The patch inverses of this chunk, at its first state.
            probe = scheme.stage_probe(t0, dofs)
            template = scheme._stage_preconditioner
            scheme._stage_preconditioner = set_up(template, probe, dofs)
        began = time.perf_counter()
        dofs, out = scheme.solve(dofs, t0, args.chunk, no_tqdm=True, observe=observe)
        out = {name: np.asarray(value) for name, value in out.items()}
        seconds.append(time.perf_counter() - began)
        check(args, out, k * args.chunk)
        states = out.pop("dofs")
        for t in wanted[(wanted > t0) & (wanted <= out["t"][-1] + 0.5 * args.dt)]:
            snapshots[float(t)] = states[np.argmin(np.abs(out["t"] - t))]
        t0 = float(out["t"][-1])
        chunks.append(out)
        if not quiet and (k % max(1, n_chunks // 12) == 0 or k == n_chunks - 1):
            print(
                f"  t = {t0:6.3f}  C_D {out['cd'][-1]:7.4f}  C_L "
                f"[{out['cl'].min():7.4f}, {out['cl'].max():7.4f}]  per step: "
                f"{out['nonlinear'].mean():.1f} nonlinear, {out['krylov'].mean():.1f} "
                f"linear, {seconds[-1] / args.chunk * 1e3:.0f} ms",
                flush=True,
            )
    history = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    times = np.array(sorted(snapshots))
    history["snapshot_times"] = times
    history["snapshots"] = np.array([snapshots[t] for t in times], dtype=np.float32)
    history["final"] = np.asarray(dofs)
    history["chunk_seconds"] = np.array(seconds)
    warm = float(np.mean(seconds[1:]) if len(seconds) > 1 else seconds[0]) / args.chunk
    info = dict(setup_s=setup, cold_s=seconds[0], ms_per_step=1e3 * warm,
                n_dofs=channel.n_dofs, total_s=setup + float(np.sum(seconds)))  # fmt: skip
    return history, info


def solver_name(args):
    if args.solver == "fas":
        return f"FAS, Vanka stars set up per {args.vanka}"
    kind = "linearly implicit" if args.linearly_implicit else "Newton"
    return f"{kind}, FGMRES, {args.schur}, {smoother_name(args)}"


# ── The 2D-2 values ──────────────────────────────────────────────────────────


def peaks(t, y):
    """The maxima of a sampled signal, by the parabola through three samples."""
    k = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    left, mid, right = y[k - 1], y[k], y[k + 1]
    shift = 0.5 * (left - right) / (left - 2.0 * mid + right)
    return t[k] + shift * (t[1] - t[0]), mid - 0.25 * (left - right) * shift


def benchmark_values(history, window=1.5):
    """max C_D, max C_L, Strouhal and Delta p(t0 + 1/(2f)) over the last ``window``."""
    last = history["t"] > history["t"][-1] - window
    t, cd, cl, dp = (history[k][last] for k in ("t", "cd", "cl", "dp"))
    t_peaks, cl_peaks = peaks(t, cl)
    (_, cd_high), (_, cd_low), (_, cl_low) = (peaks(t, y) for y in (cd, -cd, -cl))
    if min(t_peaks.size - 1, cd_high.size, cd_low.size, cl_low.size) < 1:
        return None  # no oscillation
    if np.ptp(cl) < 1e-2:
        return None
    period = float(np.mean(np.diff(t_peaks)))
    t0 = t_peaks[t_peaks + 0.5 * period <= t[-1]][-1]
    return {
        "max C_D": float(cd_high.max()),
        "max C_L": float(cl_peaks.max()),
        "Strouhal": DIAMETER / (U_MEAN * period),
        "Delta p": float(np.interp(t0 + 0.5 * period, t, dp)),
        "min C_D": float(-cd_low.max()),
        "min C_L": float(-cl_low.max()),
    }


def print_values(args, history):
    """The table against the reference (Re = 100 only)."""
    if args.case == "2d-3":
        k, j = np.argmax(history["cd"]), np.argmax(history["cl"])
        print(
            f"2D-3: max C_D {history['cd'][k]:.4f} at t = {history['t'][k]:.3f} "
            f"(FEATFLOW level 6: 2.9438 at 3.937), max C_L {history['cl'][j]:.4f} at t = "
            f"{history['t'][j]:.3f} (0.4775 at 5.693), Delta p(8) "
            f"{history['dp'][-1]:.4f} (-0.1115)"
        )
        return
    values = benchmark_values(history)
    if values is None:
        print(
            f"no established shedding: C_D {history['cd'][-1]:.4f}, C_L {history['cl'][-1]:.4f}, "
            f"Delta p {history['dp'][-1]:.4f}"
        )
        return
    print(f"C_D in [{values['min C_D']:.4f}, {values['max C_D']:.4f}], "
          f"C_L in [{values['min C_L']:.4f}, {values['max C_L']:.4f}]")  # fmt: skip
    for name, (low, high, featflow) in REFERENCE.items():
        line = f"  {name:9s} {values[name]:8.4f}"
        if args.re == 100.0:
            line += f"   1996: {low}-{high}   FEATFLOW: {featflow}"
        print(line)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add = parser.add_argument
    add("--case", choices=("2d-2", "2d-3"), default="2d-2")
    add("--re", type=float, default=100.0, help="Reynolds number, nu = U_mean D / Re")
    add("--re-start", type=float, help="start at this Re and ramp the viscosity")
    add("--re-ramp", type=float, default=2.0, help="duration of that ramp")
    add("--mesh-size", type=float, default=0.12, help="coarsest cells")
    add("--levels", type=int, default=3, help="nested levels, the last one solved on")
    add("--dt", type=float, default=1.0 / 120.0)
    add("--t-end", type=float, default=8.0)
    add("--ramp", type=float, default=1.0, help="duration of the inflow ramp")
    add("--tableau", choices=tuple(TABLEAUX), default="tr_bdf2")
    add("--solver", choices=("newton", "fas"), default="newton")
    add("--schur", choices=("cahouet_chabat", "pcd", "lsc"), default="cahouet_chabat")
    add("--smoother", choices=("auto", "jacobi", "l1_jacobi", "schwarz"), default="auto",
        help="of the velocity cycle; auto: l1_jacobi above Re = 200")  # fmt: skip
    add("--linearly-implicit", action="store_true", help="one Newton step per stage")
    add("--vanka", choices=("chunk", "stage"), default="chunk",
        help="FAS: the patch inverses are set up per chunk of steps or per stage")  # fmt: skip
    add("--chord", type=int, default=5,
        help="Newton steps on one linearisation (1: a fresh one at each step)")  # fmt: skip
    add("--guess", type=int, default=2,
        help="states extrapolated for the start of a stage (1: from u_n)")  # fmt: skip
    add("--tol", type=float, help="||F|| of a stage, 1e-6 dt by default")
    add("--chunk", type=int, default=20, help="steps per compiled chunk")
    add("--times", type=lambda s: [float(t) for t in s.split(",")],
        help="snapshot times t1,t2,...")  # fmt: skip
    add("--output", default="cylinder_unsteady.npz", help="saved history")
    add("--restart", help="start from the final state of a saved history")
    add("--fields", default="vorticity,speed,pressure", help="fields drawn")
    add("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    args.tol = 1e-6 * args.dt if args.tol is None else args.tol
    return args


def main():
    args = parse()
    start, t0 = None, 0.0
    if args.restart:
        saved = np.load(args.restart)
        start, t0 = saved["final"], float(saved["t"][-1])
    try:
        history, info = run(args, start=start, t0=t0)
    except NotConvergedError as failure:
        sys.exit(f"STOPPED: {failure}")
    config = {**vars(args), **info}
    np.savez_compressed(args.output, config=json.dumps(config), **history)
    print(
        f"{info['total_s']:.0f} s in all, first chunk {info['cold_s']:.1f} s "
        f"(compilation included), then {info['ms_per_step']:.0f} ms per step; "
        f"history in {args.output}"
    )
    print_values(args, history)
    if not args.no_plot:
        from replay_cylinder_unsteady_2d import draw

        draw(config, history, fields=args.fields.split(","))
        plt.show()


if __name__ == "__main__":
    main()
