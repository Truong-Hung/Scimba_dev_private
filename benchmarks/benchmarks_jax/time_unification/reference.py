"""Phase 0 of ``notes/time_discrete_unification_plan.md``: the time schemes before.

    python reference.py                 # every case, one process each, saves reference/
    python reference.py --compare       # every case, compared with reference/
    python reference.py td_fe_heat ...  # some cases

Each case runs in its own process (``nice -n 19``, ``MPLBACKEND=Agg``): setup, first
call (compilation included), minimum of three warm calls, peak RSS, the 1-minute load
(timings are a reference only at load <= 2), and the final state (or gradient),
saved as ``reference/<case>.npz``. ``--compare`` reports the largest absolute and
relative gaps to the saved state instead of overwriting it. Newton / Krylov counts
are not reported: they do not leave the time ``scan``; equal states to rounding with
no slower time is the acceptance test (plan, section 6).

The FE / DG reference cases of ``galerkin/notes/schemes_and_modules.md`` (heat 1.0 ms,
SDIRK3 + Schwarz 3.2 ms, SIPG Q1 16^2 3.7 ms, 64^2 132 ms) are the ``td_*`` cases of
``notes/runs/torch_gap_2026-10-24/torch_gap.py``, reused as they are.
"""

import argparse
import datetime
import importlib.util
import json
import os
import pathlib
import resource
import subprocess
import sys
import time

import jax
import numpy as np

import scimba

jax.config.update("jax_enable_x64", True)

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "benchmarks/benchmarks_jax/heat_time_convergence"))

_spec = importlib.util.spec_from_file_location(
    "torch_gap", ROOT / "notes/runs/torch_gap_2026-10-24/torch_gap.py"
)
gap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gap)
xp = scimba.xp

CASES = {name: gap.CASES[name] for name in gap.CASES if name.startswith("td_")}


def case(fn):
    """Register ``fn`` (``() -> run``, ``run() -> (array, check)``) by its name."""
    CASES[fn.__name__] = fn
    return fn


def _tableau(name):
    from scimba_jax.time_discrete import butcher_tableau

    return getattr(butcher_tableau, f"build_{name}_tableau")()


# -- FE ------------------------------------------------------------------------------


def _fe(variables, tableau, dt, **kwargs):
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=gap._rough_source),
        variables=variables,
        butcher_tableau=_tableau(tableau),
        dt=dt,
        dirichlet=gap._zero,
        **kwargs,
    )


@case
def td_fe_cn_q2():
    """Heat, Q2 16 x 16, Crank-Nicolson, 5 steps, default Newton."""
    return gap._time_run(
        _fe(gap._poisson(16, order=2).variables, "crank_nicolson", 1e-3), 5
    )


@case
def td_fe_rk4():
    """Heat, Q1 16 x 16, explicit RK4, 20 steps (dt at 0.3 of the limit)."""
    return gap._time_run(_fe(gap._poisson(16).variables, "rk4", 1.5e-4), 20)


@case
def td_fe_bspline_pr():
    """Heat, S^{2,1} B-splines 16 x 16, Pareschi-Russo (DIRK), 5 steps."""
    from benchmark_utils import heat

    variables = heat.make_variables(2, 16, "bspline", 2, 1)
    return gap._time_run(_fe(variables, "pareschi_russo", 1e-3), 5)


@case
def td_fe_container():
    """Heat, 2-patch conforming container, 8 x 8 Q2 each, implicit Euler, 5 steps."""
    from test_jax.linear_approximation import test_time_discrete_fe_container as t

    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEschemeContainer,
    )
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov

    t.N = 8
    scheme = TimeDiscreteFEschemeContainer(
        t._FORM,
        t._lagrange_container(),
        _tableau("implicit_euler"),
        1e-2,
        solver=NewtonKrylov(tol=1e-13),
        dirichlet_factory=t._datum,
    )
    start = scheme.initialize(t._u0)

    def run():
        final, _ = scheme.solve(start, 0.0, 5, no_tqdm=True, keep_history=False)
        flat = xp.concatenate([xp.ravel(leaf) for leaf in scimba.tree.leaves(final)])
        return flat, f"|u| {float(xp.max(xp.abs(flat))):.12f}"

    return run


def _nonlinear_form():
    from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

    class NonlinearDiffusion(AbstractWeakForm):
        def bilinear_form(self, u, v):
            return (1.0 + 10.0 * u * u) * u.gradient("x").dot(v.gradient("x"))

        def linear_form(self, v):
            return v * 0.0

    return NonlinearDiffusion(dim=2)


def _bump(x):
    return 16.0 * gap._initial(x)


@case
def td_fe_nl_sdirk3():
    """Nonlinear diffusion (1 + 10 u^2), Q1 32 x 32, SDIRK3, 5 steps, Newton."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
    )
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov

    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=_nonlinear_form(),
        variables=gap._poisson(32).variables,
        butcher_tableau=_tableau("alexander"),
        dt=1e-3,
        dirichlet=gap._zero,
        solver=NewtonKrylov(tol=1e-10),
    )
    start = scheme.initialize(_bump)

    def run():
        final, _ = scheme.solve(start, t0=0.0, nt=5, keep_history=False, no_tqdm=True)
        return final, f"|u| {float(xp.max(xp.abs(final))):.12f}"

    return run


# -- DG ------------------------------------------------------------------------------


def _dg(n, tableau, dt, explicit=False):
    from test_jax.linear_approximation.test_multigrid_dg import _space

    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
        ExplicitTimeDiscreteDGscheme,
        TimeDiscreteDGscheme,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    cls = ExplicitTimeDiscreteDGscheme if explicit else TimeDiscreteDGscheme
    return cls(
        spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=gap._rough_source),
        variables=_space(n),
        flux=SIPGFlux(sigma=10.0, h=None),
        butcher_tableau=_tableau(tableau),
        dt=dt,
        dirichlet=gap._zero,
    )


@case
def td_dg_heat_32():
    """Heat, SIPG Q1 32 x 32, implicit Euler, 5 steps."""
    return gap._time_run(_dg(32, "implicit_euler", 1e-3), 5)


@case
def td_dg_heat_64():
    """Heat, SIPG Q1 64 x 64, implicit Euler, 5 steps."""
    return gap._time_run(_dg(64, "implicit_euler", 1e-3), 5)


@case
def td_dg_pr():
    """Heat, SIPG Q1 16 x 16, Pareschi-Russo (DIRK), 5 steps."""
    return gap._time_run(_dg(16, "pareschi_russo", 1e-3), 5)


@case
def td_dg_rk4():
    """Heat, SIPG Q1 16 x 16, explicit RK4 by cell mass inverses, 20 steps."""
    return gap._time_run(_dg(16, "rk4", 2e-5, explicit=True), 20)


# -- collocation, FV -----------------------------------------------------------------


@case
def td_colloc_ie():
    """Heat 1D, RBF collocation (12 centres), implicit Euler, 10 steps."""
    from test_jax.linear_approximation import test_time_discrete_collocation as t

    scheme = t._heat_scheme(_tableau("implicit_euler"), dt=0.01)
    start = scheme.initialize(t.u0_heat)

    def run():
        final, _ = scheme.solve(start, t0=0.0, nt=10, keep_history=False, no_tqdm=True)
        return final, f"|u| {float(xp.max(xp.abs(final))):.12f}"

    return run


@case
def td_fv_burgers():
    """Burgers 1D, Rusanov, 200 cells, explicit Euler, 50 steps."""
    from test_jax.linear_approximation import test_time_discrete_fv as t

    from scimba_jax.linear_approximation.finite_volume import TimeDiscreteFVscheme
    from scimba_jax.linear_approximation.finite_volume.hyperbolic import RusanovFlux

    n = 200
    scheme = TimeDiscreteFVscheme(
        t._burgers_scheme(RusanovFlux(t._burgers_speed), n_cells=n),
        _tableau("explicit_euler"),
        2e-3,
    )
    start = xp.full((n, 1), 0.5)

    def run():
        final = scheme.solve_final(start, t0=0.0, nt=50)
        return final, f"|u| {float(xp.max(xp.abs(final))):.12f}"

    return run


# -- adjoint in time -----------------------------------------------------------------


def _grad_run(scheme, start, nt):
    """``d/dtheta sum(u_h(T, x_obs)^2)`` over the scheme's trainable leaves, jitted."""
    from test_jax.linear_approximation import test_time_discrete_inverse as t

    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        auto_combine,
        auto_partition,
    )

    active, frozen = auto_partition(scheme)
    theta, unravel = scimba.ravel(active)

    def objective(theta):
        sch = auto_combine(unravel(theta), frozen)
        _, history = sch.solve(start, t0=0.0, nt=nt, no_tqdm=True)
        return xp.sum(t._readings(sch.variables, history) ** 2)

    grad = scimba.jit(scimba.grad(objective))

    def run():
        g = grad(theta)
        return g, f"|g| {float(xp.max(xp.abs(g))):.12e}"

    return run


@case
def td_grad_fe():
    """Gradient through 8 implicit Euler FE steps to a learned diffusion network."""
    from test_jax.linear_approximation import test_time_discrete_inverse as t

    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_lagrange_basis,
    )
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
    )
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP

    variables = VariablesFE(basis=t._basis(6, 1, local_lagrange_basis), nb_variables=1)
    network = MLP(in_size=1, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    k = ApproximationSpace(
        {"x": 1},
        [(network, "scalar", None)],
        post_processing=lambda *a: scimba.nn.softplus(a[0]),
    )
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=t._LearnedDiffusion(k),
        variables=variables,
        butcher_tableau=_tableau("implicit_euler"),
        dt=0.01,
        dirichlet=lambda x: xp.zeros(1),
    )
    return _grad_run(scheme, scheme.initialize(t.u0), 8)


@case
def td_grad_dg():
    """Gradient through 8 implicit Euler DG steps (SIPG) to a constant diffusion."""
    from test_jax.linear_approximation import test_time_discrete_inverse as t

    from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
        TimeDiscreteDGscheme,
    )
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

    variables = VariablesDG(basis=t._basis(6, 1, local_taylor_basis), nb_variables=1)
    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=t._ConstantDiffusion(np.log(0.8)),
        variables=variables,
        flux=SIPGFlux(sigma=6.0, h=None),
        butcher_tableau=_tableau("implicit_euler"),
        dt=0.01,
        dirichlet=lambda x: xp.zeros(1),
    )
    return _grad_run(scheme, scheme.initialize(t.u0), 8)


# -- driver --------------------------------------------------------------------------


def one(name, compare, repeat):
    """Measure ``name`` in this process and print one JSON record."""
    t0 = time.perf_counter()
    run = CASES[name]()
    setup = time.perf_counter() - t0
    times = []
    for _ in range(repeat + 1):  # the first call, then the warm ones
        t0 = time.perf_counter()
        out, check = run()
        scimba.block_until_ready(out)
        times.append(time.perf_counter() - t0)
    first, warm = times[0], times[1:]
    state = np.asarray(out)
    path = HERE / "reference" / f"{name}.npz"
    record = dict(
        case=name,
        setup_s=round(setup, 3),
        first_s=round(first, 3),
        warm_ms=round(1e3 * min(warm), 3),
        peak_rss_mb=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1
        ),
        load_1min=round(os.getloadavg()[0], 2),
        check=check,
        shape=list(state.shape),
    )
    if compare:
        ref = np.load(path)["state"]
        gap_abs = float(np.max(np.abs(state - ref)))
        record.update(max_abs=gap_abs, max_rel=gap_abs / float(np.max(np.abs(ref))))
    else:
        path.parent.mkdir(exist_ok=True)
        np.savez(path, state=state)
    print("RECORD " + json.dumps(record), flush=True)


def main():
    """Every requested case in its own process; records appended to results/."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(args.cases[0], args.compare, args.repeat)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    tag = "compare" if args.compare else "reference"
    out = results / f"{datetime.date.today()}_{tag}.jsonl"
    env = dict(os.environ, MPLBACKEND="Agg")
    for name in args.cases:
        cmd = ["nice", "-n", "19", sys.executable, __file__, name, "--one"]
        cmd += ["--repeat", str(args.repeat)] + (["--compare"] if args.compare else [])
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RECORD ")]
        if not lines:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:]
            record = dict(case=name, failed=tail[0] if tail else proc.returncode)
        else:
            record = json.loads(lines[-1][len("RECORD ") :])
        print(json.dumps(record), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
