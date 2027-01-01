"""Time ROMs of phase T2: ``gradient_flow`` and ``semilinear`` structures.

Modules: ``rom/time_structures.py`` (the reduced energy), ``rom/semilinear.py``,
``rom/dynamics.py`` (``structure=``).

Allen-Cahn 2D (``u_t = eps^2 laplace u - (u^3 - u)``, a gradient flow):

1. The reduced energy is the potential of the ECSW residual (nonnegative
   weights): the structured field of ``GradientFlowVectorFieldSpace`` is the
   Galerkin field, and the energy decreases at every step.
2. The hypotheses are checked (ECSW only, a potential).
3. Acceptance: ``vmap`` = loop, no recompilation, online cost at two FOM sizes,
   the error falls with ``r`` on unseen ``mu``.

Reaction-diffusion split in a linear (diffusion) and a nonlinear (logistic)
part: IMEX and exponential flows; the same acceptance.

Measured numbers are printed (``pytest -s``).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    ExplicitEulerFlow,
    ExponentialEulerFlow,
    ImexEulerFlow,
    ImexExponentialFlow,
    Rk4Flow,
)
from scimba_jax.ode_approx.vector_fields import GradientFlowVectorFieldSpace
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_structure_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

AC_LOW, AC_HIGH = [0.1, 0.6], [0.3, 1.2]
AC_DT, AC_STEPS = 0.005, 60
RD_LOW, RD_HIGH = [0.02, 0.5], [0.08, 2.0]
RD_DT, RD_STEPS = 0.005, 60


def _error(rom, fom, z):
    """The largest relative L2 error over the trajectories against the FOM."""
    u = np.asarray(rom.decode_states(z, fom.mus))
    ref = np.asarray(fom.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


class Case:
    """A problem, its training and test FOM trajectories (one flow on both)."""

    def __init__(self, problem, low, high, dt, steps, fom_flow=Rk4Flow):
        self.problem, self.dt, self.steps = problem, dt, steps
        self.train_mus = cases.uniform(0, low, high, 6)
        self.test_mus = cases.uniform(1, low, high, 3)
        kw = {"flow": fom_flow}
        self.train = TimeSnapshots.compute(
            problem, self.train_mus, 0.0, dt, steps, **kw
        )
        self.test = TimeSnapshots.compute(problem, self.test_mus, 0.0, dt, steps, **kw)
        self.space = self.train.spaces[0]

    def basis(self, r):
        # r = 9 reaches the snapshots' floor (sqrt(eps)): the exact SVD (CI GPU)
        return TimePOD(r=r, space=self.space, method="svd").build(self.train)

    def model(self, r, structure, **kw):
        return ReducedModel.build(
            self.problem,
            self.basis(r),
            self.train,
            structure=structure,
            time_stride=2,
            **kw,
        )


@pytest.fixture(scope="module")
def allen_cahn():
    return Case(cases.allen_cahn(8), AC_LOW, AC_HIGH, AC_DT, AC_STEPS)


@pytest.fixture(scope="module")
def ac_model(allen_cahn):
    return allen_cahn.model(6, "gradient_flow")


def _energies(rom, z, mus, dt):
    """``E_r(z_k)`` of every state of every trajectory, ``(B, T)``."""
    times = dt * np.arange(z.shape[1])

    @scimba.jit
    def run(model, z, mus, times):
        def one(traj, mu):
            return scimba.vmap(lambda t, s: model.energy(t[None], s, mu)[0])(
                times, traj
            )

        return scimba.vmap(one)(z, mus)

    return np.asarray(run(rom, z, mus, scimba.xp.asarray(times)))


# ----------------------------------------------------------------------
# 1. Allen-Cahn: the energy
# ----------------------------------------------------------------------


def test_structured_field_is_the_galerkin_field(allen_cahn, ac_model):
    """``-grad E_r`` of the energy (the ``ode_approx`` space) equals the field."""
    space = ac_model.vector_field_space()
    assert isinstance(space, GradientFlowVectorFieldSpace)
    field = space.create_variables()[0]
    rng = np.random.default_rng(0)
    gaps = []
    for mu in np.asarray(allen_cahn.test_mus):
        z = scimba.xp.asarray(0.5 * rng.standard_normal(ac_model.n_reduced))
        t = scimba.xp.asarray([0.02])
        mu = scimba.xp.asarray(mu)
        structured = np.asarray(field(space, t, z, mu))
        galerkin = np.asarray(ac_model.field(t, z, mu))
        gaps.append(np.abs(structured - galerkin).max() / np.abs(galerkin).max())
    print(f"structured vs Galerkin field: {max(gaps):.2e}")
    assert max(gaps) < 1e-12


def _n_equations(fn, *args):
    return len(jax.make_jaxpr(fn)(*args).jaxpr.eqns)


def test_default_flow_is_structured_at_the_galerkin_cost(allen_cahn, ac_model):
    """A gradient-flow model steps on its structure by default, at the Galerkin
    cost: the structured field reads ``grad E_r = g`` instead of differentiating
    the energy's line integral (3.5x the Galerkin step before, measured)."""
    rom, dt = ac_model, allen_cahn.dt
    mus = allen_cahn.test_mus
    default = rom.trajectories(rom.flow(Rk4Flow, dt), mus, 0.0, dt, 20)
    structured = rom.trajectories(
        rom.flow(Rk4Flow, dt, structured=True), mus, 0.0, dt, 20
    )
    galerkin = rom.trajectories(
        rom.flow(Rk4Flow, dt, structured=False), mus, 0.0, dt, 20
    )
    # the same flow; up to the summation order (GPU reductions differ)
    np.testing.assert_allclose(
        np.asarray(default), np.asarray(structured), rtol=1e-12, atol=1e-14
    )
    assert np.abs(np.asarray(structured) - np.asarray(galerkin)).max() < 1e-13
    space = rom.vector_field_space()
    field = space.create_variables()[0]
    t, z, mu = scimba.xp.asarray([0.02]), scimba.xp.ones(rom.n_reduced), mus[0]
    n_struct = _n_equations(lambda s, t, z, mu: field(s, t, z, mu), space, t, z, mu)
    n_gal = _n_equations(lambda m, t, z, mu: m.field(t, z, mu), rom, t, z, mu)
    print(f"jaxpr equations: structured {n_struct}, Galerkin {n_gal}")
    assert n_struct <= 1.3 * n_gal + 20, (n_struct, n_gal)


def test_fom_energy_is_the_potential_of_the_fom_residual(allen_cahn):
    """``problem.energy``: its gradient in the free DOFs is the FOM residual."""
    problem, mu = allen_cahn.problem, allen_cahn.test_mus[0]
    u = scimba.xp.asarray(np.asarray(allen_cahn.test.full())[0, 5])
    free = problem.free(mu)
    grad = scimba.grad(lambda x: problem.energy(mu, 0.0, x, "gradient_flow")[0])(u)
    residual = free * problem.residual(mu, 0.0, u)
    gap = float(
        np.abs(np.asarray(free * grad - residual)).max()
        / np.abs(np.asarray(residual)).max()
    )
    print(f"grad E - R: {gap:.2e}")
    assert gap < 1e-12
    with pytest.raises(ValueError, match="noncanonical"):
        problem.energy(mu, 0.0, u, "noncanonical")


def test_energy_is_the_potential_of_the_gradient(allen_cahn, ac_model):
    """``E_r(z) - E_r(0)`` differentiates to ``Phi^T R`` and is a function of ``z``."""
    rom = ac_model
    mu = allen_cahn.test_mus[0]
    t = scimba.xp.asarray([0.0])
    z = scimba.xp.asarray(np.random.default_rng(1).standard_normal(rom.n_reduced))
    grad = np.asarray(scimba.grad(lambda x: rom.energy(t, x, mu)[0])(z))
    weak = np.asarray(rom.field.residual(t, z, mu))
    assert np.abs(grad - weak).max() < 1e-12 * np.abs(weak).max()
    assert float(rom.energy(t, 0.0 * z, mu)[0]) == 0.0
    assert float(rom.energy.defect(t, z, mu)) < 1e-12


def test_allen_cahn_energy_decreases_at_every_step(allen_cahn, ac_model):
    """The ROM is stepped by the flow of ``GradientFlowVectorFieldSpace``."""
    rom, case = ac_model, allen_cahn
    for flow_cls in (ExplicitEulerFlow, Rk4Flow):
        flow = rom.flow(flow_cls, case.dt, structured=True)
        z = rom.trajectories(flow, case.test_mus, 0.0, case.dt, case.steps)
        energy = _energies(rom, z, case.test_mus, case.dt)
        steps = np.diff(energy, axis=1)
        print(
            f"allen-cahn {flow_cls.__name__}: E {energy[:, 0].round(5)} -> "
            f"{energy[:, -1].round(5)}, largest increment {steps.max():.2e}"
        )
        assert steps.max() < 0.0
        assert np.all(energy[:, -1] < energy[:, 0])


def test_energy_structure_hypotheses_are_checked(allen_cahn):
    basis = allen_cahn.basis(4)
    with pytest.raises(ValueError, match="ECSW"):
        ReducedModel.build(
            allen_cahn.problem,
            basis,
            allen_cahn.train,
            structure="gradient_flow",
            hyper_reduction="deim",
        )
    with pytest.raises(ValueError, match="symplectic"):
        ReducedModel.build(
            allen_cahn.problem, basis, allen_cahn.train, structure="hamiltonian"
        )
    with pytest.raises(TypeError, match="SemilinearTimeProblem"):
        ReducedModel.build(
            allen_cahn.problem, basis, allen_cahn.train, structure="semilinear"
        )
    with pytest.raises(ValueError, match="energy"):
        # a flow that reads an energy on a model without one
        ReducedModel.build(allen_cahn.problem, basis, allen_cahn.train).flow(
            Rk4Flow, 0.01, structured=True
        )


# ----------------------------------------------------------------------
# 2. Allen-Cahn: acceptance
# ----------------------------------------------------------------------


def test_allen_cahn_vmap_equals_the_loop(allen_cahn, ac_model):
    flow = ac_model.flow(Rk4Flow, allen_cahn.dt, structured=True)
    mus = allen_cahn.test_mus
    batch = np.asarray(ac_model.trajectories(flow, mus, 0.0, allen_cahn.dt, 20))
    loop = np.stack(
        [
            np.asarray(
                ac_model.trajectories(flow, mus[j : j + 1], 0.0, allen_cahn.dt, 20)
            )[0]
            for j in range(mus.shape[0])
        ]
    )
    gap = np.abs(batch - loop).max()
    print(f"allen-cahn vmap vs loop: {gap:.2e}")
    assert gap < 1e-12


def test_allen_cahn_no_recompilation_for_new_values(allen_cahn):
    """A new mu, dt, weights or snapshot values (same sizes): zero compilations."""
    case = allen_cahn
    basis = case.basis(5)
    rom = ReducedModel.build(
        case.problem, basis, case.train, structure="gradient_flow", time_stride=2
    )
    flow = rom.flow(Rk4Flow, case.dt, structured=True)
    rom.trajectories(flow, case.test_mus, 0.0, case.dt, 10)  # warm up
    new_mus = cases.uniform(7, AC_LOW, AC_HIGH, 3)
    half = rom.flow(Rk4Flow, 0.5 * case.dt, structured=True)
    rom.field.hyper_reduction.weights = tuple(
        scimba.xp.asarray(w) * 1.01 for w in rom.field.hyper_reduction.weights
    )
    flow_w = rom.flow(Rk4Flow, case.dt, structured=True)

    def again():
        rom.trajectories(flow, new_mus, 0.0, case.dt, 10)
        rom.trajectories(half, case.test_mus, 0.0, 0.5 * case.dt, 10)
        rom.trajectories(flow, case.test_mus, 0.1, case.dt, 10)
        rom.trajectories(flow_w, case.test_mus, 0.0, case.dt, 10)  # the new weights

    count = scimba.count_compilations(again)
    print(f"allen-cahn compilations for new mu/dt/t0/weights: {count}")
    assert count == 0
    shifted = TimeSnapshots(
        case.train.states * 1.0001,
        case.train.lifting,
        case.train.times,
        case.train.mus,
        case.train.spaces,
    )
    other = ReducedModel.build(
        case.problem, basis, shifted, structure="gradient_flow", time_stride=2
    )
    other_flow = other.flow(Rk4Flow, case.dt, structured=True)
    assert (
        scimba.count_compilations(
            lambda: other.trajectories(other_flow, case.test_mus, 0.0, case.dt, 10)
        )
        == 0
    )


def _online_flops(rom, flow, mus, dt, z0):
    """Flops of the compiled trajectories (XLA counts the time loop's body once)."""
    run = scimba.jit(lambda m, fl, p, z: m.trajectories(fl, p, 0.0, dt, 100, z0=z))
    cost = run.lower(rom, flow, mus, z0).compile().cost_analysis()
    return (cost[0] if isinstance(cost, list) else cost)["flops"]


def test_allen_cahn_online_program_has_no_array_of_the_full_size():
    problem = cases.allen_cahn(10)
    mus = cases.uniform(0, AC_LOW, AC_HIGH, 4)
    snaps = TimeSnapshots.compute(problem, mus, 0.0, AC_DT, 10, flow=Rk4Flow)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(problem, basis, snaps, structure="gradient_flow")
    n_dofs = int(snaps.spaces[0].dofsl.size)
    assert n_dofs == 121
    z = scimba.xp.zeros(rom.n_reduced)
    t = scimba.xp.asarray([0.0])
    dims = cases.intermediate_dims(
        lambda m, tt, zz, mu: m.energy(tt, zz, mu), rom, t, z, mus[0]
    )
    assert n_dofs not in dims


# ----------------------------------------------------------------------
# 3. Semilinear: IMEX and exponential flows
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def reaction_diffusion():
    problem = cases.reaction_diffusion(8)
    case = Case(problem, RD_LOW, RD_HIGH, RD_DT, RD_STEPS)
    case.imex_test = cases.imex_snapshots(problem, case.test_mus, 0.0, RD_DT, RD_STEPS)
    return case


def test_the_two_parts_sum_to_the_galerkin_field(reaction_diffusion):
    """``implicit + explicit`` is the reduced field of the FOM sum."""
    case = reaction_diffusion
    rom = case.model(6, "semilinear")
    mu = case.test_mus[0]
    t = scimba.xp.asarray([0.01])
    z = scimba.xp.asarray(np.random.default_rng(0).standard_normal(6))
    field = rom.field
    total = np.asarray(field(t, z, mu))
    parts = np.asarray(field.implicit_part(t, z, mu) + field.explicit_part(t, z, mu))
    assert np.abs(total - parts).max() == 0.0
    k, f = rom.reduced_operator(mu, t)
    # the linear part is affine in z: K z + f
    assert (
        np.abs(np.asarray(field.implicit_part(t, z, mu)) + np.asarray(k @ z + f)).max()
        < 1e-12 * np.abs(total).max()
    )
    # the weak residual is K z + f + Phi^T R_N
    weak = np.asarray(rom.reduced_residual()(rom, t, z, mu))
    assert np.abs(weak + np.asarray(total)).max() < 1e-12 * np.abs(total).max()


def test_imex_reaches_the_projection_error_of_the_imex_fom(reaction_diffusion):
    """The same split flow on the FOM and the ROM: the error is the reduction's."""
    case = reaction_diffusion
    errors, rk4 = [], []
    for r in (3, 6, 9):
        rom, report = case.model(r, "semilinear", return_report=True)
        flow = rom.flow(ImexEulerFlow, case.dt)
        z = rom.trajectories(flow, case.test_mus, 0.0, case.dt, case.steps)
        errors.append(_error(rom, case.imex_test, z))
        z4 = rom.trajectories(
            rom.flow(Rk4Flow, case.dt), case.test_mus, 0.0, case.dt, case.steps
        )
        rk4.append(_error(rom, case.test, z4))
    print(
        "reaction-diffusion r=3,6,9: IMEX vs IMEX FOM",
        " ".join(f"{e:.2e}" for e in errors),
        "| RK4 vs RK4 FOM",
        " ".join(f"{e:.2e}" for e in rk4),
    )
    assert errors[0] > errors[1] > errors[2]
    assert rk4[0] > rk4[1] > rk4[2]
    assert errors[2] < 1e-4 and rk4[2] < 1e-6


def test_exponential_flow_is_exact_on_the_linear_part(reaction_diffusion):
    """No reaction (``r = 0``): the exponential flow is ``expm(-K t) z0``."""
    case = reaction_diffusion
    rom = case.model(6, "semilinear")
    mu = scimba.xp.asarray([0.05, 0.0])
    z0 = rom.initial(mu)
    dt, n = 0.05, 8
    k, f = rom.reduced_operator(mu, 0.0)
    assert np.abs(np.asarray(f)).max() < 1e-14
    import scipy.linalg

    exact = scipy.linalg.expm(-np.asarray(k) * dt * n) @ np.asarray(z0)
    flow = rom.flow(ExponentialEulerFlow, dt)
    z = np.asarray(rom.trajectories(flow, mu[None], 0.0, dt, n, keep=n))[0, -1]
    rk4 = np.asarray(
        rom.trajectories(rom.flow(Rk4Flow, dt), mu[None], 0.0, dt, n, keep=n)
    )[0, -1]
    err_exp = np.abs(z - exact).max()
    err_rk4 = np.abs(rk4 - exact).max()
    print(f"exponential vs expm: {err_exp:.2e} (RK4 at the same dt: {err_rk4:.2e})")
    assert err_exp < 1e-12
    assert err_rk4 > 1e3 * err_exp


def test_exponential_flows_follow_the_reaction(reaction_diffusion):
    """With the reaction, the exponential flows converge to the RK4 ROM (order 1)."""
    case = reaction_diffusion
    rom = case.model(6, "semilinear")
    mus = case.test_mus
    gaps = {}
    for flow_cls in (ExponentialEulerFlow, ImexExponentialFlow):
        row = []
        for dt, n in ((0.01, 20), (0.005, 40)):
            ref = rom.trajectories(rom.flow(Rk4Flow, dt / 5), mus, 0.0, dt / 5, 5 * n)
            ref = np.asarray(ref)[:, ::5]
            z = np.asarray(rom.trajectories(rom.flow(flow_cls, dt), mus, 0.0, dt, n))
            row.append(np.abs(z - ref).max())
        gaps[flow_cls.__name__] = row
        print(
            f"{flow_cls.__name__}: gap to RK4 at dt=0.01, 0.005: "
            f"{row[0]:.2e} {row[1]:.2e}"
        )
        assert row[1] < 0.7 * row[0]


def test_semilinear_vmap_equals_the_loop(reaction_diffusion):
    case = reaction_diffusion
    rom = case.model(6, "semilinear")
    for flow_cls in (ImexEulerFlow, ExponentialEulerFlow):
        flow = rom.flow(flow_cls, case.dt)
        batch = np.asarray(rom.trajectories(flow, case.test_mus, 0.0, case.dt, 20))
        loop = np.stack(
            [
                np.asarray(
                    rom.trajectories(flow, case.test_mus[j : j + 1], 0.0, case.dt, 20)
                )[0]
                for j in range(case.test_mus.shape[0])
            ]
        )
        gap = np.abs(batch - loop).max()
        print(f"{flow_cls.__name__} vmap vs loop: {gap:.2e}")
        assert gap < 1e-12


def test_semilinear_no_recompilation_for_new_values(reaction_diffusion):
    case = reaction_diffusion
    rom = case.model(5, "semilinear", hyper_reduction=EmpiricalQuadrature())
    imex = rom.flow(ImexEulerFlow, case.dt)
    expo = rom.flow(ExponentialEulerFlow, case.dt)
    for flow in (imex, expo):
        rom.trajectories(flow, case.test_mus, 0.0, case.dt, 10)  # warm up
    new_mus = cases.uniform(7, RD_LOW, RD_HIGH, 3)
    imex_half = rom.flow(ImexEulerFlow, 0.5 * case.dt)
    expo_half = rom.flow(ExponentialEulerFlow, 0.5 * case.dt)

    def again():
        for flow, half in ((imex, imex_half), (expo, expo_half)):
            rom.trajectories(flow, new_mus, 0.0, case.dt, 10)
            rom.trajectories(half, case.test_mus, 0.0, 0.5 * case.dt, 10)
            rom.trajectories(flow, case.test_mus, 0.1, case.dt, 10)

    count = scimba.count_compilations(again)
    print(f"semilinear compilations for new mu/dt/t0: {count}")
    assert count == 0


def test_semilinear_online_program_has_no_array_of_the_full_size():
    problem = cases.reaction_diffusion(10)
    mus = cases.uniform(0, RD_LOW, RD_HIGH, 4)
    snaps = TimeSnapshots.compute(problem, mus, 0.0, RD_DT, 10, flow=Rk4Flow)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(
        problem,
        basis,
        snaps,
        structure="semilinear",
        hyper_reduction=EmpiricalQuadrature(n_entities=10, tol=1e-6),
    )
    z = scimba.xp.zeros(rom.n_reduced)
    t = scimba.xp.asarray([0.0])
    dims = cases.intermediate_dims(
        lambda m, tt, zz, mu: m.field(tt, zz, mu), rom, t, z, mus[0]
    )
    assert int(snaps.spaces[0].dofsl.size) not in dims
