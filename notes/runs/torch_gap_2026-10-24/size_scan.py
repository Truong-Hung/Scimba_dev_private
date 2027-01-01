"""Size scan of the Schwarz, Krylov and time-discrete FEM cases of torch_gap.py.

One process per backend and mode, as torch_gap.py:

    python size_scan.py CASE:ARGS [...] [--repeat N] [--save PREFIX]
    SCIMBA_BACKEND=torch [SCIMBA_TORCH_COMPILE=on] python size_scan.py ...

CASE:ARGS: ``s2:32:4`` (frozen two-level Schwarz + CG, Q1 32^2, 4 x 4
subdomains, a coarse cell per subdomain), ``gdsw:64:8``, ``oras:20:4``
(Helmholtz k, 4 x 4 subdomains, 2 k cells per side), ``heat:32:5`` (n,
steps), ``sdirk:16:4:5`` (n, parts, steps), ``dgheat:16:5``,
``newton:32:1`` (Q2, NewtonKrylov, with a Schwarz), ``cg:64``. One thread:
``OMP_NUM_THREADS=1`` and ``XLA_FLAGS="--xla_cpu_multi_thread_eigen=false
intra_op_parallelism_threads=1"``.
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch_gap as tg  # noqa: E402

import scimba  # noqa: E402

xp = scimba.xp


def s2(n, parts):
    """Frozen two-level additive Schwarz (geometric coarse space) + CG."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GeometricCoarse,
        Schwarz,
        Subdomains,
    )

    scheme = tg._poisson(n)
    frozen = Schwarz(
        Subdomains(parts=(parts, parts), overlap=1),
        combine="additive",
        coarse=GeometricCoarse(tg._poisson(parts)),
    ).freeze(scheme)
    return tg._galerkin_solve(scheme, LinearKrylov(tol=1e-8, preconditioner=frozen))


def gdsw(n, parts):
    """Frozen two-level additive Schwarz with a GDSW coarse space + CG."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GDSWCoarse,
        Schwarz,
        Subdomains,
    )

    scheme = tg._poisson(n)
    frozen = Schwarz(
        Subdomains(parts=(parts, parts), overlap=1),
        combine="additive",
        coarse=GDSWCoarse(Subdomains(parts=(parts, parts), overlap=0)),
    ).freeze(scheme)
    return tg._galerkin_solve(scheme, LinearKrylov(tol=1e-8, preconditioner=frozen))


def oras(k, parts):
    """Helmholtz, frozen ORAS (impedance, complex inverses) + BiCGStab."""
    sys.path.insert(
        0, str(tg.ROOT / "examples/examples_jax/fem/solve/classical_approach/helmholtz")
    )
    import solve_helmholtz_schwarz_oras_vs_shifted_laplacian as ex

    from scimba_jax.linear_approximation.solvers.schwarz import (
        Schwarz,
        Subdomains,
        complex_robin,
    )

    k = float(k)
    n = int(round(2 * k))
    scheme = ex.make_factory(k)((n, n))
    frozen = Schwarz(
        Subdomains(parts=(parts, parts), overlap=1),
        combine="restricted",
        transmission=complex_robin(0.0, -k),
        local_solver="complex_inverse",
    ).freeze(scheme)
    return tg._galerkin_solve(scheme, ex.krylov(frozen))


def cg(n):
    """Q1 Poisson, plain CG to 1e-8 (the FEM reference)."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    scheme = tg._poisson(n)
    return tg._galerkin_solve(scheme, LinearKrylov(tol=1e-8, max_iter_linear=4000))


def heat(n, nt):
    """Heat, Q1, implicit Euler, CG to 1e-10 per stage."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
    )
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=tg._rough_source),
        variables=tg._poisson(n).variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=1e-3,
        dirichlet=tg._zero,
        solver=LinearKrylov(tol=1e-10),
    )
    return tg._time_run(scheme, nt)


def sdirk(n, parts, nt):
    """Heat, Q1, SDIRK3, a frozen two-level Schwarz per stage."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
        stage_scheme,
    )
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GeometricCoarse,
        Schwarz,
        Subdomains,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_alexander_tableau

    form = LaplacianWeakForm(dim=2, f=tg._rough_source)
    tableau = build_alexander_tableau()
    gamma = float(tableau.A_imp[0, 0])
    stage = stage_scheme(
        form, tg._poisson(n).variables, gamma, 1e-3, dirichlet=tg._zero
    )
    frozen = Schwarz(
        Subdomains(parts=(parts, parts), overlap=1),
        combine="additive",
        coarse=GeometricCoarse(tg._poisson(parts)),
    ).freeze(stage)
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=form,
        variables=tg._poisson(n).variables,
        butcher_tableau=tableau,
        dt=1e-3,
        dirichlet=tg._zero,
        solver=LinearKrylov(tol=1e-10, preconditioner=frozen),
    )
    return tg._time_run(scheme, nt)


def dgheat(n, nt):
    """torch_gap's td_dg_heat at n x n cells."""
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
        TimeDiscreteDGscheme,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    sys.path.insert(0, str(tg.ROOT / "tests"))
    from test_jax.linear_approximation.test_multigrid_dg import _space

    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=tg._rough_source),
        variables=_space(n),
        flux=SIPGFlux(sigma=10.0, h=None),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=1e-3,
        dirichlet=tg._zero,
    )
    return tg._time_run(scheme, nt)


def newton(n, with_schwarz=0):
    """torch_gap's fem_newton_q2 (Q2 Poisson, NewtonKrylov), optionally Schwarz."""
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GeometricCoarse,
        Schwarz,
        Subdomains,
    )

    scheme = tg._poisson(n, order=2)
    frozen = None
    if with_schwarz:
        frozen = Schwarz(
            Subdomains(parts=(4, 4), overlap=1),
            combine="additive",
            coarse=GeometricCoarse(tg._poisson(4, order=2)),
        ).freeze(scheme)
    return tg._galerkin_solve(
        scheme, NewtonKrylov(tol=1e-8, max_iter=3, preconditioner=frozen)
    )


BUILDERS = {
    "newton": newton,
    "s2": s2,
    "gdsw": gdsw,
    "oras": oras,
    "cg": cg,
    "heat": heat,
    "sdirk": sdirk,
    "dgheat": dgheat,
}


def measure(build, repeat):
    """``(setup, first, warm runs, check, result)`` of one case."""
    t0 = time.perf_counter()
    run = build()
    setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    out, check = run()
    scimba.block_until_ready(out)
    first = time.perf_counter() - t0
    warm = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out, check = run()
        scimba.block_until_ready(out)
        warm.append(time.perf_counter() - t0)
    return setup, first, warm, check, out


def main():
    """Run the cases, one line each, and the peak memory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    mode = tg.label()
    for spec in args.cases:
        name, *rest = spec.split(":")
        build = BUILDERS[name]
        try:
            setup, first, warm, check, out = measure(
                lambda: build(*map(int, rest)), args.repeat
            )
        except Exception as error:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"{mode:10s} {spec:16s} FAILED {type(error).__name__}: {error}"[:300])
            continue
        if args.save:
            import numpy as np

            np.save(
                f"{args.save}_{mode}_{spec.replace(':', '_')}.npy",
                scimba.to_numpy(out),
            )
        print(
            f"{mode:10s} {spec:16s} setup {setup:7.2f} s  first {first:7.2f} s  "
            f"warm {1e3 * min(warm):9.2f} ms  {check}",
            flush=True,
        )


if __name__ == "__main__":
    main()
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"PEAK_RSS {rss / 2**20:.1f} MB", flush=True)
