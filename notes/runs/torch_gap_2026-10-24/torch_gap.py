"""Torch against JAX on the Schwarz, FEM, DG and time-discrete paths.

One process per backend (the backend is chosen at import):

    python torch_gap.py [CASE ...] [--repeat N]
    SCIMBA_BACKEND=torch python torch_gap.py ...
    SCIMBA_BACKEND=torch SCIMBA_TORCH_COMPILE=on python torch_gap.py ...

Each case is set up once (``setup``: meshes, schemes, frozen preconditioners),
then run: ``first`` is the first call (compilation included), ``warm`` the
minimum over the next ``--repeat`` calls on the same objects. ``check`` is a
scalar of the result, to compare the backends (same iterations, same values).
"""

import argparse
import pathlib
import sys
import time

import jax
import numpy as np

import scimba

jax.config.update("jax_enable_x64", True)

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
xp = scimba.xp

CASES = {}


def case(name):
    """Register a case: ``() -> run``, ``run() -> (array, check)``."""

    def register(fn):
        CASES[name] = fn
        return fn

    return register


# -- shared builders ----------------------------------------------------------------


def _rough_source(x):
    return xp.sin(13 * x[0]) * xp.cos(7 * x[1]) + x[0]


def _unit_source(x):
    return xp.ones(())


def _zero(x):
    return xp.zeros(1)


def _poisson(n, order=1, rough=True):
    """Q1 Poisson on the unit square (the Schwarz tests' problem)."""
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        LocalBasis,
        local_lagrange_basis,
    )
    from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        local_basis=LocalBasis(local_lagrange_basis, order=order, out_dim=1),
        basis_type="scalar",
    )
    pde = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_rough_source if rough else _unit_source),
        dirichlet=_zero,
    )
    return EllipticFEscheme(pde, VariablesFE(basis=basis, nb_variables=1))


def _galerkin_solve(scheme, solver, **kw):
    """``run()`` of a Galerkin solve from zero DOFs on the same scheme."""
    start = xp.zeros_like(scheme._initial_dofs())
    cls = type(scheme)

    def run():
        solved, report = cls.solve(
            scheme, dofsl_init=start, solver=solver, return_report=True, **kw
        )
        dofs = solved.variables.dofsl
        return (
            dofs,
            f"{int(report.n_linear):4d} it |u| {float(xp.max(xp.abs(dofs))):.10f}",
        )

    return run


# -- FEM --------------------------------------------------------------------------


@case("fem_cg")
def fem_cg():
    """Q1 Poisson 64 x 64, rough source, plain CG to 1e-8 (LinearKrylov)."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    scheme = _poisson(64)
    return _galerkin_solve(scheme, LinearKrylov(tol=1e-8, max_iter_linear=1000))


@case("fem_newton_q2")
def fem_newton_q2():
    """Q2 Poisson 32 x 32, default Newton-Krylov (one Newton step, CG inside)."""
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov

    scheme = _poisson(32, order=2)
    return _galerkin_solve(scheme, NewtonKrylov(tol=1e-8, max_iter=3))


@case("fem_mg_cg")
def fem_mg_cg():
    """Q1 Poisson 64 x 64, CG preconditioned by a 3-level V-cycle (damped Jacobi)."""
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    hierarchy = build_hierarchy_structured(
        lambda counts: _poisson(int(counts[0])), (64, 64), 3
    )
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    scheme = hierarchy.finest.scheme
    return _galerkin_solve(scheme, LinearKrylov(tol=1e-8, preconditioner=mg))


# -- Schwarz ----------------------------------------------------------------------


@case("schwarz_2lvl")
def schwarz_2lvl():
    """Frozen two-level additive Schwarz (4 x 4, overlap 1, Q1 coarse) + CG, 32 x 32."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GeometricCoarse,
        Schwarz,
        Subdomains,
    )

    scheme = _poisson(32)
    frozen = Schwarz(
        Subdomains(parts=(4, 4), overlap=1),
        combine="additive",
        coarse=GeometricCoarse(_poisson(4)),
    ).freeze(scheme)
    return _galerkin_solve(scheme, LinearKrylov(tol=1e-8, preconditioner=frozen))


@case("schwarz_gdsw")
def schwarz_gdsw():
    """Frozen two-level Schwarz with a GDSW coarse space + CG, 32 x 32."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GDSWCoarse,
        Schwarz,
        Subdomains,
    )

    scheme = _poisson(32)
    frozen = Schwarz(
        Subdomains(parts=(4, 4), overlap=1),
        combine="additive",
        coarse=GDSWCoarse(Subdomains(parts=(4, 4), overlap=0)),
    ).freeze(scheme)
    return _galerkin_solve(scheme, LinearKrylov(tol=1e-8, preconditioner=frozen))


@case("schwarz_oras")
def schwarz_oras():
    """Helmholtz k = 20 (40 x 40 Q1), frozen ORAS 4 x 4 (impedance) + BiCGStab."""
    sys.path.insert(
        0, str(ROOT / "examples/examples_jax/fem/solve/classical_approach/helmholtz")
    )
    import solve_helmholtz_schwarz_oras_vs_shifted_laplacian as ex

    from scimba_jax.linear_approximation.solvers.schwarz import (
        Schwarz,
        Subdomains,
        complex_robin,
    )

    k = 20.0
    n = int(round(2 * k))
    scheme = ex.make_factory(k)((n, n))
    frozen = Schwarz(
        Subdomains(parts=(4, 4), overlap=1),
        combine="restricted",
        transmission=complex_robin(0.0, -k),
        local_solver="complex_inverse",
    ).freeze(scheme)
    return _galerkin_solve(scheme, ex.krylov(frozen))


# -- DG -----------------------------------------------------------------------------


def _dg_scheme(n, order=1):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_jax.linear_approximation.test_multigrid_dg import _scheme

    return _scheme(n, order)


@case("dg_sipg")
def dg_sipg():
    """SIPG Q1 32 x 32, CG to 1e-8 (LinearKrylov)."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    scheme = _dg_scheme(32)
    return _galerkin_solve(scheme, LinearKrylov(tol=1e-8, max_iter_linear=2000))


@case("dg_newton_q2")
def dg_newton_q2():
    """SIPG Q2 16 x 16, default Newton-Krylov."""
    from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov

    scheme = _dg_scheme(16, order=2)
    return _galerkin_solve(scheme, NewtonKrylov(tol=1e-8, max_iter=3))


# -- time-discrete ------------------------------------------------------------------


def _initial(x):
    return x[0] * (1 - x[0]) * x[1] * (1 - x[1])


def _time_run(scheme, nt):
    start = scheme.initialize(_initial)

    def run():
        final, _ = scheme.solve(start, t0=0.0, nt=nt, keep_history=False, no_tqdm=True)
        return final, f"|u| {float(xp.max(xp.abs(final))):.12f}"

    return run


@case("td_fe_heat")
def td_fe_heat():
    """Heat, Q1 32 x 32, implicit Euler, 5 steps, CG to 1e-10 per stage."""
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
    )
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=_rough_source),
        variables=_poisson(32).variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=1e-3,
        dirichlet=_zero,
        solver=LinearKrylov(tol=1e-10),
    )
    return _time_run(scheme, 5)


@case("td_fe_sdirk_schwarz")
def td_fe_sdirk_schwarz():
    """Heat, Q1 16 x 16, SDIRK3 (Alexander), 5 steps, frozen two-level Schwarz."""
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

    form = LaplacianWeakForm(dim=2, f=_rough_source)
    tableau = build_alexander_tableau()
    gamma = float(tableau.A_imp[0, 0])
    stage = stage_scheme(form, _poisson(16).variables, gamma, 1e-3, dirichlet=_zero)
    frozen = Schwarz(
        Subdomains(parts=(4, 4), overlap=1),
        combine="additive",
        coarse=GeometricCoarse(_poisson(4)),
    ).freeze(stage)
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=form,
        variables=_poisson(16).variables,
        butcher_tableau=tableau,
        dt=1e-3,
        dirichlet=_zero,
        solver=LinearKrylov(tol=1e-10, preconditioner=frozen),
    )
    return _time_run(scheme, 5)


@case("td_dg_heat")
def td_dg_heat():
    """Heat, SIPG Q1 16 x 16, implicit Euler, 5 steps (the DG stage Newton)."""
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
        TimeDiscreteDGscheme,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    sys.path.insert(0, str(ROOT / "tests"))
    from test_jax.linear_approximation.test_multigrid_dg import _space

    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=2, f=_rough_source),
        variables=_space(16),
        flux=SIPGFlux(sigma=10.0, h=None),
        butcher_tableau=build_implicit_euler_tableau(),
        dt=1e-3,
        dirichlet=_zero,
    )
    return _time_run(scheme, 5)


# -- driver -------------------------------------------------------------------------


def label():
    """The backend and the torch compile mode."""
    name = scimba.get_backend()
    if name == "torch":
        name += "-" + scimba.get_torch_compile()
    return name


def measure(build, repeat):
    """``(setup, first, warm runs, check)`` of one case."""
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
    return setup, first, warm, check


def main():
    """Run the cases, one table row each."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    mode = label()
    for name in args.cases:
        try:
            setup, first, warm, check = measure(CASES[name], args.repeat)
        except Exception as error:  # noqa: BLE001 (a failing case is a result)
            print(f"{mode:10s} {name:20s} FAILED {type(error).__name__}", flush=True)
            continue
        print(
            f"{mode:10s} {name:20s} setup {setup:7.2f} s  first {first:7.2f} s  "
            f"warm {1e3 * min(warm):9.1f} ms  {check}",
            flush=True,
        )


if __name__ == "__main__":
    main()
