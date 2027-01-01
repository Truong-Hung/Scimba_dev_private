"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_per_solve_preconditioners import (
    BUILDS,
    DG_SPACE,
    MUS,
    PRESSURE,
    N,
    _batch,
    _build_dg,
    _build_stokes,
    _dense,
    _dg,
    _dg_space,
    _thermal_mg,
    _velocity_scheme,
    _viscosity,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.preconditioners import (
    PerSolve,
    per_solve,
)
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.smoothers import (
    BlockJacobiSmoother,
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import MassWeakForm


@pytest.mark.parametrize(
    "order, coarse_blocks", [(1, "galerkin"), (1, "rediscretised")]
)
def bench_per_mu_multigrid_on_the_thermal_block(order, coarse_blocks):
    """Slow check: per mu multigrid on the thermal block."""
    build = BUILDS[order]
    # a reference cycle in the batch, declared (else refused: see the test below)
    reference = _thermal_mg(order, coarse_blocks, MUS[0], shared_in_batch=True)
    template = _thermal_mg(order, coarse_blocks, MUS[0], setup=False)
    preconditioner = per_solve(template)
    assert isinstance(preconditioner, PerSolve)
    with pytest.raises(ValueError, match="setup=False"):
        template.build()

    exact = _dense(build, MUS)
    dofs, report = _batch(build, MUS, preconditioner)
    assert bool(np.all(np.asarray(report.converged)))
    np.testing.assert_allclose(dofs, exact, rtol=1e-8, atol=1e-10)
    per_mu = np.asarray(report.n_linear)

    # The multigrid built on each parameter's scheme alone, solved alone.
    alone = []
    for mu in MUS:
        _, single = _batch(build, mu[None], _thermal_mg(order, coarse_blocks, mu))
        alone.append(int(np.asarray(single.n_linear)[0]))
    _, fixed = _batch(build, MUS, reference)
    print(
        f"\n[per-mu MG Q{order} {coarse_blocks}] CG iterations per mu {per_mu}, "
        f"own MG alone {alone}, MG of mu_0 {np.asarray(fixed.n_linear)}"
    )
    # Measured identical (3 parameters, Q1 and Q2; Q1 only is run here): the same
    # cycle, set up in the batch; one iteration of slack for rounding.
    assert np.all(np.abs(per_mu - np.asarray(alone)) <= 1)
    # The reference cycle (mu_0 everywhere) is far worse on the contrasted
    # conductivities: measured 6-10 against 136 to 800 (the cap).
    assert per_mu[1:].max() * 3 < np.asarray(fixed.n_linear)[1:].min()


def bench_per_mu_dg_multigrid():
    """Slow check: per mu dg multigrid."""
    mus = scimba.xp.asarray([[1.0], [0.01], [0.1]])

    def factory(n_cells):
        return _dg(DG_SPACE if n_cells[0] == N else _dg_space(n_cells[0]), mus[0])

    hierarchy = build_hierarchy_structured(
        factory, (N, N), 2, coarse_blocks="rediscretised"
    )
    smoother = BlockJacobiSmoother()
    dofs, report = _batch(
        _build_dg, mus, per_solve(MG(hierarchy, smoother, setup=False)), "bicgstab"
    )
    _, fixed = _batch(
        _build_dg, mus, MG(hierarchy, smoother, shared_in_batch=True), "bicgstab"
    )
    print(
        f"\n[per-mu DG MG] BiCGStab per mu {np.asarray(report.n_linear)}, MG of "
        f"kappa_0 {np.asarray(fixed.n_linear)}"
    )
    assert bool(np.all(np.asarray(report.converged)))
    np.testing.assert_allclose(dofs, _dense(_build_dg, mus), rtol=1e-7, atol=1e-9)
    assert np.all(np.asarray(report.n_linear) <= np.asarray(fixed.n_linear))
    assert np.asarray(report.n_linear).sum() < np.asarray(fixed.n_linear).sum()


def bench_per_mu_block_schur_on_stokes():
    """Slow check: per mu block schur on stokes."""
    mus = scimba.xp.asarray([[1.0], [0.01], [30.0]])
    hierarchy = build_hierarchy_structured(_velocity_scheme, (4, 4), 2)
    smoother = DampedJacobiSmoother(omega=2.0 / 3.0)
    mass_model = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=2))
    mass = ChebyshevInverse(EllipticFEscheme(mass_model, PRESSURE), degree=8)
    reference = _build_stokes(None, mus[0])

    def frozen(parameter_free):
        return BlockSchurPreconditioner(
            [0, 1],
            {
                0: MultigridInverse.frozen_component(
                    MG(hierarchy, smoother),
                    reference,
                    reference._initial_dofs(),
                    0,
                    parameter_free=parameter_free,
                ),
                1: ScaledInverse(
                    ChebyshevInverse(
                        EllipticFEscheme(mass_model, PRESSURE),
                        degree=8,
                        parameter_free=parameter_free,
                    ),
                    1.0,
                ),
            },
            mode="jacobi",
        )

    # The pressure mass is frozen and unscaled: refused unless declared
    # parameter free; the frozen component is rebuilt on the solved blocks.
    with pytest.raises(ValueError, match="parameter_free"):
        per_solve(frozen(False))
    with pytest.raises(ValueError, match="batch"):
        _batch(_build_stokes, mus, frozen(False), "minres")
    each = per_solve(
        BlockSchurPreconditioner(
            [0, 1],
            {
                0: MultigridInverse(MG(hierarchy, smoother, setup=False), component=0),
                1: ScaledInverse(mass, _viscosity),
            },
            mode="jacobi",
        )
    )
    dofs, report = _batch(_build_stokes, mus, each, "minres")
    _, fixed = _batch(_build_stokes, mus, frozen(True), "minres")
    print(
        f"\n[per-mu block Schur] MINRES per mu {np.asarray(report.n_linear)}, "
        f"blocks of nu_0 {np.asarray(fixed.n_linear)}"
    )
    assert bool(np.all(np.asarray(report.converged)))
    np.testing.assert_allclose(dofs, _dense(_build_stokes, mus), rtol=1e-7, atol=1e-9)
    # Measured 49-53 against 73-75 (nu = 0.01 and 30, the blocks of nu = 1):
    # the gain is the relative scaling of the two blocks.
    per_mu, reference_its = np.asarray(report.n_linear), np.asarray(fixed.n_linear)
    assert per_mu[1:].max() < 0.85 * reference_its[1:].min()
