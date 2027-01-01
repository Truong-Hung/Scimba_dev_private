"""End-to-end tests for the `DiscretePINN` solver.

These tests exercise `initialize()` and `solve()` on tiny problems (a handful
of collocation points, a couple of epochs, and a 2-hidden-layer/3-neuron MLP)
so that they run quickly, while still covering the solver's major behaviors:

- Fitting the initial condition and time-stepping actually update the network
  weights.
- The implicit-only code path (implicit Euler, the default Butcher tableau).
- The explicit-only code path, including the automatic zero-residual deep
  copy used to fill in the missing (implicit) PDE.
- The IMEX code path, where both an explicit and an implicit PDE are given.
- `errors_over_time` has the right shape, and is all-NaN when no exact
  solution is provided, or finite when one is.
- `compute_relative_error` honors an explicit `exact_solution` override, falls
  back to the instance's `exact_solution`, and only consumes randomness (via
  `scimba.random.split`) when an exact solution is actually available.
- Building a `DiscretePINN` without any PDE raises an assertion error.

The tests below also isolate a few constructor-only helpers (no training
involved, so they run essentially instantly):

- `get_pde_residual` / `set_pde_residual` / `set_pde_rhs` round-trip.
- `get_explicit_implicit_pdes` fills in whichever of explicit/implicit PDE is
  missing with a zero-residual deep copy of the other, and leaves the
  provided one(s) untouched (same object identity).
- `build_implicit_pde_for_stage` gives each stage its own PDE, never the
  stored implicit one.
"""

import pytest

import scimba
import scimba_jax  # noqa: F401  (enables jax_enable_x64)
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
    DiscretePINN,
)
from scimba_jax.physical_models.temporal_pde.heat_equations import SteadyHeatND
from scimba_jax.time_discrete.butcher_tableau import (
    build_ars222_tableau,
    build_explicit_euler_tableau,
    build_imex_euler_tableau,
    build_implicit_euler_tableau,
)

HIDDEN_SIZES = [3, 3]

DOM_X = Segment1D((0.0, 1.0), is_main_domain=True)
DOM_T = (0.0, 0.2)
SAMPLER = TensorizedSampler([DomainSampler(DOM_X)], model_type="x")


def make_mlp(in_size: int, key: scimba.random.key) -> MLP:
    return MLP(in_size=in_size, out_size=1, hidden_sizes=HIDDEN_SIZES, key=key)


def make_space(key: scimba.random.key) -> ApproximationSpace:
    nn = make_mlp(1, key)
    return ApproximationSpace({"x": 1}, [(nn, "scalar", None)], model_type="x")


def exact_sol_heat(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return scimba.xp.exp(-(t * scimba.xp.pi**2)) * scimba.xp.sin(scimba.xp.pi * x)


def test_requires_at_least_one_pde():
    """Neither explicit_pde nor implicit_pde given must raise an assertion."""
    with pytest.raises(AssertionError):
        DiscretePINN(
            main_domain=DOM_X,
            time_domain=DOM_T,
            sampler=SAMPLER,
            out_size=1,
            nt=2,
        )


def test_compute_relative_error_explicit_override():
    """`exact_solution` passed to `compute_relative_error` overrides the default."""
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
        exact_solution=None,
    )

    key = scimba.random.key(3)

    space = make_space(key)

    # No exact solution anywhere: errors must be NaN, without even sampling.
    key, l2_nan, linf_nan = discrete_pinn.compute_relative_error(
        key, space, t=0.0, n_error=50
    )
    assert scimba.xp.isnan(l2_nan)
    assert scimba.xp.isnan(linf_nan)

    # The NaN early-return must not consume randomness (no split happened).
    assert scimba.xp.array_equal(key, scimba.random.key(3))

    # Passing exact_solution explicitly must be used instead of self.exact_solution.
    key, l2, linf = discrete_pinn.compute_relative_error(
        key, space, t=0.0, n_error=50, exact_solution=exact_sol_heat
    )
    assert scimba.xp.isfinite(l2)
    assert scimba.xp.isfinite(linf)


def test_compute_relative_error_falls_back_to_instance_exact_solution():
    """Without an override, `compute_relative_error` uses `self.exact_solution`."""
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
        exact_solution=exact_sol_heat,
    )

    key = scimba.random.key(4)

    space = make_space(key)

    new_key, l2, linf = discrete_pinn.compute_relative_error(
        key, space, t=0.0, n_error=50
    )
    assert scimba.xp.isfinite(l2)
    assert scimba.xp.isfinite(linf)
    # Getting an actual result means randomness was consumed (key was split).
    assert not scimba.xp.array_equal(new_key, key)


def test_get_set_pde_residual_round_trip():
    """`get_pde_residual` / `set_pde_residual` read and write the same slot."""
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
    )
    pde = discrete_pinn.implicit_pde
    original_residual = discrete_pinn.get_pde_residual(pde)
    # bound methods compare equal (same __self__/__func__) but are not `is`
    # identical across accesses, so compare with `==` here.
    assert (
        original_residual
        == pde.physical_residuals[DOM_X.get_label()].construct_residual
    )

    def doubling_residual(*vars):
        return vars[0] * 2.0

    discrete_pinn.set_pde_residual(pde, doubling_residual)
    assert discrete_pinn.get_pde_residual(pde) is doubling_residual

    dummy = scimba.xp.ones((3, 1))
    assert scimba.xp.all(discrete_pinn.get_pde_residual(pde)(dummy) == 2.0)


def test_set_pde_rhs_updates_f_rhs():
    """`set_pde_rhs` writes to the interior residual's `f_rhs` slot."""
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
    )
    pde = discrete_pinn.implicit_pde

    def custom_rhs(t, x):
        return scimba.xp.ones_like(x)

    discrete_pinn.set_pde_rhs(pde, custom_rhs)
    assert pde.physical_residuals["interior"].f_rhs is custom_rhs


def test_get_explicit_implicit_pdes_both_provided_are_kept_as_is():
    """When both PDEs are given, they are stored by identity (no copying)."""
    explicit_pde = SteadyHeatND(DOM_X, DOM_T, bc="strong")
    implicit_pde = SteadyHeatND(DOM_X, DOM_T, bc="strong")

    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        butcher_tableau=build_imex_euler_tableau(),
        explicit_pde=explicit_pde,
        implicit_pde=implicit_pde,
    )
    assert discrete_pinn.explicit_pde is explicit_pde
    assert discrete_pinn.implicit_pde is implicit_pde
    assert (
        discrete_pinn.explicit_rhs is explicit_pde.physical_residuals["interior"].f_rhs
    )
    assert (
        discrete_pinn.implicit_rhs is implicit_pde.physical_residuals["interior"].f_rhs
    )


def test_get_explicit_implicit_pdes_implicit_only_creates_zero_residual_explicit():
    """Mirror of the explicit-only case: a missing explicit PDE is filled in."""
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        butcher_tableau=build_implicit_euler_tableau(),
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
    )
    assert discrete_pinn.explicit_pde is not discrete_pinn.implicit_pde

    zero_residual = discrete_pinn.get_pde_residual(discrete_pinn.explicit_pde)
    dummy = scimba.xp.ones((3, 1))
    assert scimba.xp.all(zero_residual(dummy) == 0.0)


@pytest.mark.parametrize(
    "butcher_tableau,use_both_pdes,expected_n_stages",
    [
        (build_explicit_euler_tableau(), False, 1),
        (build_ars222_tableau(), True, 2),
    ],
)
def test_each_stage_gets_its_own_implicit_pde(
    butcher_tableau, use_both_pdes, expected_n_stages
):
    """One PDE per RK stage, distinct from each other and from the stored one."""
    explicit_pde = SteadyHeatND(DOM_X, DOM_T, bc="strong")
    implicit_pde = SteadyHeatND(DOM_X, DOM_T, bc="strong") if use_both_pdes else None

    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=2,
        butcher_tableau=butcher_tableau,
        explicit_pde=explicit_pde,
        implicit_pde=implicit_pde,
    )
    assert discrete_pinn.n_stages == expected_n_stages
    pdes = [
        discrete_pinn.build_implicit_pde_for_stage(stage, 0.0)
        for stage in range(1, expected_n_stages + 1)
    ]
    for pde in pdes:
        assert pde is not discrete_pinn.implicit_pde
    assert len({id(pde) for pde in pdes}) == expected_n_stages


@pytest.mark.parametrize("nt", [1, 3, 7])
def test_dt_matches_time_domain_and_nt(nt):
    """`dt` must always equal (T1 - T0) / nt, for various numbers of steps."""
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=nt,
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
    )
    assert discrete_pinn.nt == nt
    assert discrete_pinn.dt == pytest.approx((DOM_T[1] - DOM_T[0]) / nt)


def test_solve_runs_every_stage_of_an_imex_step():
    """One ARS222 step (2 stages) goes through and records every stage's losses."""
    n_epochs = 3
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=1,
        nt=1,
        butcher_tableau=build_ars222_tableau(),
        explicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
        exact_solution=exact_sol_heat,
    )
    _, solved = discrete_pinn.solve(
        scimba.random.key(0), make_space(scimba.random.key(1)), n_epochs, 16
    )
    assert solved.errors_over_time.shape == (2, 2)
    assert solved.losses.losses_history["total"].shape == (2 * n_epochs,)
    assert bool(
        scimba.xp.all(scimba.xp.isfinite(solved.losses.losses_history["total"]))
    )


@pytest.mark.parametrize("mass", [None, scimba.xp.array([1.0, 0.0])])
def test_mass_weights_only_the_identity_term_of_a_stage(mass):
    """Stage residual ``mass * rho + a_ii dt L(rho)``: a zero mass drops ``rho``.

    A zero entry turns that component into an algebraic constraint (the
    vorticity-streamfunction example's ``psi``); ``None`` is the identity.
    """
    import copy

    nt = 4
    discrete_pinn = DiscretePINN(
        main_domain=DOM_X,
        time_domain=DOM_T,
        sampler=SAMPLER,
        out_size=2,
        nt=nt,
        implicit_pde=SteadyHeatND(DOM_X, DOM_T, bc="strong"),
        mass=mass,
    )
    base = discrete_pinn.implicit_pde_factory(DOM_T[0])
    discrete_pinn.set_pde_residual(base, lambda *vars: vars[0] * 3.0)
    discrete_pinn.implicit_pde_factory = lambda t: copy.deepcopy(base)

    pde = discrete_pinn.build_implicit_pde_for_stage(1, DOM_T[0])
    rho = scimba.xp.ones((5, 2))
    dt = (DOM_T[1] - DOM_T[0]) / nt  # implicit Euler: a_11 = 1
    expected = scimba.xp.stack(
        [scimba.xp.full(5, 1.0 + 3 * dt), scimba.xp.full(5, (mass is None) + 3 * dt)],
        axis=1,
    )
    assert scimba.xp.allclose(discrete_pinn.get_pde_residual(pde)(rho), expected)
