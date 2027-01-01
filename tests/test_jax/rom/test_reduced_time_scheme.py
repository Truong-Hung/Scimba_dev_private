"""``ReducedTimeScheme`` and the reduced residuals of levels 2 and 3 (phase T2).

Modules: ``rom/time_scheme.py``, ``rom/residual.py``, ``rom/dynamics.py``.

1. Galerkin: the projected implicit Euler residual is the continuous ROM stepped
   by ``ImplicitEulerFlow`` (the same Newton, ``n_iter`` iterations).
2. LSPG on 1D viscous Burgers (``ResidualDEIM`` in the ``X^-1`` norm): error
   against ``r`` on unseen ``mu``, one Gauss-Newton iteration per step.
3. Acceptance: ``vmap`` = loop, no recompilation (``dt`` is a leaf), online cost
   at two FOM sizes, no array of the full size in a step.
4. Level 2 (``reduced``: a pointwise residual of the decoded field) and level 3
   (functions in ``z``: the energy, a user ``ParamFunction``).

Measured numbers are printed (``pytest -s``).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamVecFunction,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.hyperreduction import ResidualDEIM
from scimba_jax.rom.residual import fit_point_weights, reduced
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_time_cases as base

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.5, 0.02], [1.5, 0.08]
DT, STEPS = 0.002, 100


class Burgers:
    """1D viscous Burgers: FOM by implicit Euler, the scheme the ROM projects."""

    def __init__(self, n_cells=32):
        self.problem = base.burgers(n_cells)
        self.train_mus = base.uniform(0, LOW, HIGH, 8)
        self.test_mus = base.uniform(1, LOW, HIGH, 3)
        kw = {"flow": ImplicitEulerFlow}
        self.train = TimeSnapshots.compute(
            self.problem, self.train_mus, 0.0, DT, STEPS, **kw
        )
        self.test = TimeSnapshots.compute(
            self.problem, self.test_mus, 0.0, DT, STEPS, **kw
        )
        self.space = self.train.spaces[0]

    def rom(self, r, projection="galerkin", hyper=None, **kw):
        basis = TimePOD(r=r, space=self.space).build(self.train)
        return ReducedModel.build(
            self.problem,
            basis,
            self.train,
            time_stride=2,
            projection=projection,
            hyper_reduction=hyper,
            **kw,
        )

    def lspg(self, r):
        return self.rom(r, "lspg", ResidualDEIM(oversampling=2.0))

    def error(self, rom, z):
        u = np.asarray(rom.decode_states(z, self.test.mus))
        ref = np.asarray(self.test.full())
        return float(
            np.max(
                np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
            )
        )


@pytest.fixture(scope="module")
def burgers():
    return Burgers()


# ----------------------------------------------------------------------
# 1. Galerkin
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n_iter", [1, 5])
def test_galerkin_scheme_is_the_continuous_rom_with_the_same_scheme(burgers, n_iter):
    rom = burgers.rom(6, hyper="ecsw")
    scheme = ReducedTimeScheme(rom, DT, "galerkin", n_iter)
    flow = rom.flow(ImplicitEulerFlow, DT, newton_iter=n_iter)
    z_scheme = np.asarray(scheme.trajectories(burgers.test_mus, 0.0, STEPS))
    z_flow = np.asarray(rom.trajectories(flow, burgers.test_mus, 0.0, DT, STEPS))
    gap = np.abs(z_scheme - z_flow).max()
    print(
        f"Galerkin scheme vs continuous ROM (implicit Euler, {n_iter} Newton): "
        f"{gap:.2e}"
    )
    assert gap < 1e-12


# ----------------------------------------------------------------------
# 2. LSPG
# ----------------------------------------------------------------------


def test_lspg_error_falls_with_r_on_unseen_mu(burgers):
    lspg, galerkin = [], []
    for r in (3, 6, 9):
        rom = burgers.lspg(r)
        z = ReducedTimeScheme(rom, DT, "lspg", 1).trajectories(
            burgers.test_mus, 0.0, STEPS
        )
        lspg.append(burgers.error(rom, z))
        rom_g = burgers.rom(r, hyper="ecsw")
        zg = ReducedTimeScheme(rom_g, DT, "galerkin", 3).trajectories(
            burgers.test_mus, 0.0, STEPS
        )
        galerkin.append(burgers.error(rom_g, zg))
    print(
        "burgers r=3,6,9: LSPG (1 GN)",
        " ".join(f"{e:.2e}" for e in lspg),
        "| Galerkin ECSW",
        " ".join(f"{e:.2e}" for e in galerkin),
    )
    assert lspg[0] > lspg[1] > lspg[2]
    assert lspg[2] < 2e-5
    # LSPG is as accurate as the Galerkin projection at low r
    assert lspg[0] < 2.0 * galerkin[0]


def test_lspg_needs_a_hyper_reduction_in_the_residual_norm(burgers):
    rom = burgers.rom(4, hyper="ecsw")
    with pytest.raises(ValueError, match="gradient of an energy"):
        burgers.rom(
            4, hyper="ecsw", structure="gradient_flow"
        )  # advection: no potential
    with pytest.raises(ValueError, match="lspg"):
        ReducedTimeScheme(rom, DT, "lspg")
    with pytest.raises(NotImplementedError, match="LSPG"):
        rom.reduced_residual(test="lspg")
    rom_l = burgers.lspg(4)
    assert rom_l.reduced_residual(test="lspg").f_type == "t_z_mu"
    heat = base.heat(8)
    snaps = TimeSnapshots.compute(
        heat, base.uniform(0, [0.05, 0.5], [0.2, 2.0], 4), 0.0, 0.01, 10
    )
    structured = ReducedModel.build(
        heat,
        TimePOD(r=3, space=snaps.spaces[0]).build(snaps),
        snaps,
        structure="gradient_flow",
    )
    with pytest.raises(ValueError, match="generic"):
        ReducedTimeScheme(structured, DT, "galerkin")


def test_lspg_gauss_newton_iterations_converge(burgers):
    rom = burgers.lspg(6)
    z1 = np.asarray(
        ReducedTimeScheme(rom, DT, "lspg", 1).trajectories(burgers.test_mus, 0.0, STEPS)
    )
    z3 = np.asarray(
        ReducedTimeScheme(rom, DT, "lspg", 3).trajectories(burgers.test_mus, 0.0, STEPS)
    )
    z6 = np.asarray(
        ReducedTimeScheme(rom, DT, "lspg", 6).trajectories(burgers.test_mus, 0.0, STEPS)
    )
    scale = np.abs(z6).max()
    print(
        f"LSPG iterations: 1 vs 6 {np.abs(z1 - z6).max() / scale:.2e}, "
        f"3 vs 6 {np.abs(z3 - z6).max() / scale:.2e}"
    )
    assert np.abs(z3 - z6).max() < np.abs(z1 - z6).max()
    assert np.abs(z3 - z6).max() < 1e-6 * scale


# ----------------------------------------------------------------------
# 3. Acceptance
# ----------------------------------------------------------------------


@pytest.mark.parametrize("projection", ["galerkin", "lspg"])
def test_vmap_equals_the_loop_and_no_recompilation(burgers, projection):
    rom = burgers.lspg(5) if projection == "lspg" else burgers.rom(5, hyper="ecsw")
    scheme = ReducedTimeScheme(rom, DT, projection, 1)
    batch = np.asarray(scheme.trajectories(burgers.test_mus, 0.0, 20))
    loop = np.stack(
        [
            np.asarray(scheme.trajectories(burgers.test_mus[j : j + 1], 0.0, 20))[0]
            for j in range(3)
        ]
    )
    gap = np.abs(batch - loop).max()
    print(f"{projection} scheme: vmap vs loop {gap:.2e}")
    assert gap < 1e-12
    new_mus = base.uniform(7, LOW, HIGH, 3)
    other = ReducedTimeScheme(rom, 0.5 * DT, projection, 1)  # a new dt, a new object

    def again():
        scheme.trajectories(new_mus, 0.0, 20)
        other.trajectories(burgers.test_mus, 0.0, 20)
        scheme.trajectories(burgers.test_mus, 0.1, 20)

    count = scimba.count_compilations(again)
    print(f"{projection} scheme: compilations for new mu / dt / t0: {count}")
    assert count == 0


# ----------------------------------------------------------------------
# 4. Reduced residuals, levels 2 and 3
# ----------------------------------------------------------------------


def source(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])


def strong_residual(x, u, grad_u, mu):
    """``u^3 - u - mu_1 sin(pi x) sin(pi y)``: a PINN-style pointwise residual."""
    return u**3 - u - mu[1] * scimba.xp.sin(np.pi * x[0]) * scimba.xp.sin(np.pi * x[1])


@pytest.fixture(scope="module")
def heat():
    problem = base.heat(8)
    mus = base.uniform(0, [0.05, 0.5], [0.2, 2.0], 6)
    snaps = TimeSnapshots.compute(problem, mus, 0.0, 0.01, 20)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(problem, basis, snaps)
    return rom, mus, snaps


def _grid(n):
    g = (np.arange(n) + 0.5) / n
    x, y = np.meshgrid(g, g, indexing="ij")
    return np.stack([x.ravel(), y.ravel()], axis=1), np.full(n * n, 1.0 / n**2)


def test_level_2_galerkin_residual_of_a_pointwise_residual(heat):
    rom, mus, _ = heat
    points, weights = _grid(12)
    level2 = reduced(rom, strong_residual, points, weights)
    f = level2.function()
    assert f.f_type == "t_z_mu"
    mu, t = mus[0], scimba.xp.asarray([0.0])
    rng = np.random.default_rng(0)
    z = scimba.xp.asarray(0.3 * rng.standard_normal(rom.n_reduced))
    value = np.asarray(f(level2, t, z, mu))
    # the same number by hand: modes and field at the points, then the quadrature sum
    field = ReducedField(rom.basis, z, rom.field.problem.lifting({"mu": mu, "t": t[0]}))
    u = np.asarray(field.evaluate(points))[:, 0]
    modes = np.stack(
        [
            np.asarray(
                ReducedField(rom.basis, scimba.xp.eye(rom.n_reduced)[i], None).evaluate(
                    points
                )
            )[:, 0]
            for i in range(rom.n_reduced)
        ],
        axis=1,
    )
    r = u**3 - u - float(mu[1]) * np.array([source(x) for x in points])
    by_hand = modes.T @ (weights * r)
    gap = np.abs(value - by_hand).max() / np.abs(by_hand).max()
    print(f"level 2 Galerkin residual vs by hand: {gap:.2e}")
    assert gap < 1e-12
    # differentiable in z by the ParamFunction algebra
    jac = np.asarray(f.jacobian("z")(level2, t, z, mu))
    fd = np.asarray(scimba.jacfwd(lambda zz: level2(t, zz, mu))(z))
    assert np.abs(jac - fd).max() < 1e-10 * np.abs(fd).max()


def test_level_2_lspg_rows_and_the_sampled_weights(heat):
    rom, mus, snaps = heat
    points, weights = _grid(12)
    rows = reduced(rom, strong_residual, points, weights, test="lspg")
    mu, t = mus[1], scimba.xp.asarray([0.0])
    z = scimba.xp.asarray(np.random.default_rng(1).standard_normal(rom.n_reduced))
    values = np.asarray(rows(t, z, mu))
    assert values.shape == (points.shape[0],)
    pointwise = rows.pointwise
    r = np.asarray(pointwise.values(rom, t, z, mu))[:, 0]
    assert abs(values @ values - np.sum(weights * r * r)) < 1e-12 * (values @ values)
    # an empirical subset of the points reproduces the Galerkin residual
    galerkin = reduced(rom, strong_residual, points, weights)
    states = rom.basis.coefficients(
        snaps.states[:, ::4].reshape(-1, snaps.states.shape[-1]).T
    ).T
    pair_mus = scimba.xp.repeat(
        snaps.mus, states.shape[0] // snaps.mus.shape[0], axis=0
    )
    times = scimba.xp.tile(snaps.times[::4], snaps.mus.shape[0])
    sampled = fit_point_weights(
        rom, galerkin.pointwise, states, pair_mus, times, None, 1e-8
    )
    n_used = int((np.asarray(sampled) > 0).sum())
    from scimba_jax.rom.residual import PointwiseResidual

    subset = reduced(rom, strong_residual, points, sampled)
    gap = 0.0
    for k in range(0, states.shape[0], 5):  # the training states: where the fit holds
        full_value = np.asarray(galerkin(t, states[k], pair_mus[k]))
        sub_value = np.asarray(subset(t, states[k], pair_mus[k]))
        gap = max(gap, np.abs(sub_value - full_value).max() / np.abs(full_value).max())
    print(
        f"level 2 sampled points: {n_used} of {points.shape[0]}, residual gap {gap:.2e}"
    )
    assert n_used < points.shape[0] // 2 and gap < 1e-6
    assert isinstance(subset.pointwise, PointwiseResidual)


def test_level_3_functions_in_z(heat):
    """A ``ParamFunction`` in ``z`` with ``reduced_operator``, and its gradient."""
    rom, mus, _ = heat
    n, p = rom.n_reduced, rom.params_dim

    def energy(model, t, z, mu):
        k, f = model.reduced_operator(mu, t[0])
        return 0.5 * z @ (k @ z) + f @ z

    from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
        ParamScalarFunction,
    )

    pf = ParamScalarFunction({"t": 1, "z": n, "mu": p}, energy, "t_z_mu")
    gradient = pf.gradient("z")
    mu, t = mus[2], scimba.xp.asarray([0.0])
    z = scimba.xp.asarray(np.random.default_rng(2).standard_normal(n))
    k, f = rom.reduced_operator(mu, 0.0)
    expected = np.asarray(0.5 * (k + k.T) @ z + f)
    got = np.asarray(gradient(rom, t, z, mu))
    assert np.abs(got - expected).max() < 1e-12 * np.abs(expected).max()
    # the level-1 residual of the model is K z + f: the same function
    weak = np.asarray(rom.reduced_residual()(rom, t, z, mu))
    assert np.abs(weak - np.asarray(k @ z + f)).max() < 1e-12 * np.abs(weak).max()
    assert isinstance(rom.reduced_residual(), ParamVecFunction)
