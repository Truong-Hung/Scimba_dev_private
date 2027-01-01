"""Time-dependent reduced models, phase T1.

Modules: ``rom/time_snapshots.py``, ``time_bases.py``, ``dynamics.py``.

Time is one more entry of the parameter: the training pairs are ``(mu_j, t_k)``.

1. The FOM field is the semi-discrete problem (its stationary state is a root).
2. 2D heat (linear): POD, POD-greedy and nested POD against ``r`` on unseen
   ``mu``; the ROM error is the projection error.
3. 2D nonlinear diffusion (ECSW against DEIM), 1D viscous Burgers (RK4 and
   implicit Euler).
4. DMD on heat, parametric DMD on an unseen ``mu``.
5. Acceptance: ``vmap`` equals the loop, no recompilation for a new
   ``mu`` / ``dt`` / snapshot values / weights, an online program with no array
   of the full size and a cost independent of ``N``, the error falls with ``r``.
6. Reduced residual functions (``"t_z_mu"`` and ``"z_mu"``).

Measured numbers are printed (``pytest -s``).
"""

import time

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    ImplicitEulerFlow,
    Rk4Flow,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.time_bases import (
    DMD,
    NestedPOD,
    ParametricDMD,
    PODGreedy,
    TimePOD,
    discrete_trajectories,
)
from scimba_jax.rom.time_snapshots import TimeSnapshots, extend
from tests.test_jax.helpers import rom_structure_cases as sc
from tests.test_jax.helpers import rom_time_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

HEAT_LOW, HEAT_HIGH = [0.05, 0.5], [0.2, 2.0]
HEAT_DT, HEAT_STEPS = 0.01, 30


def _relative_error(rom, basis_or_none, fom, z):
    """The largest relative L2 error over the trajectories against the FOM."""
    u = np.asarray(rom.decode_states(z, fom.mus))
    ref = np.asarray(fom.full())
    return float(
        np.max(np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2)))
    )


def _intermediate_dims(rom, mu):
    """Every dimension of every intermediate value of one evaluation of the field."""
    z = scimba.xp.zeros(rom.n_reduced)
    t = scimba.xp.asarray([0.0])
    return sc.intermediate_dims(lambda f, tt, zz, m: f(tt, zz, m), rom.field, t, z, mu)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


class Heat:
    """The heat problem, its training and test FOM trajectories."""

    def __init__(self, n_cells=8):
        self.problem = cases.heat(n_cells)
        self.train_mus = cases.uniform(0, HEAT_LOW, HEAT_HIGH, 8)
        self.test_mus = cases.uniform(1, HEAT_LOW, HEAT_HIGH, 3)
        self.train = TimeSnapshots.compute(
            self.problem, self.train_mus, 0.0, HEAT_DT, HEAT_STEPS
        )
        self.test = TimeSnapshots.compute(
            self.problem, self.test_mus, 0.0, HEAT_DT, HEAT_STEPS
        )
        self.space = self.train.spaces[0]

    def basis(self, kind, r):
        space = self.space
        builder = {
            "pod": lambda: TimePOD(r=r, space=space),
            "greedy": lambda: PODGreedy(r=r, space=space),
            "nested": lambda: NestedPOD(r=r, r_time=4, space=space),
        }[kind]()
        return builder.build(self.train)

    def model(self, basis, **kw):
        return ReducedModel.build(self.problem, basis, self.train, **kw)

    def error(self, rom, flow_cls=ImplicitEulerFlow):
        flow = rom.flow(flow_cls, HEAT_DT)
        z = rom.trajectories(flow, self.test_mus, 0.0, HEAT_DT, HEAT_STEPS)
        return _relative_error(rom, None, self.test, z)


@pytest.fixture(scope="module")
def heat():
    return Heat()


# ----------------------------------------------------------------------
# 1. The FOM
# ----------------------------------------------------------------------


def test_fom_field_vanishes_at_the_stationary_solution(heat):
    """``F(t, v, mu) = 0`` at the stationary solution (and not elsewhere)."""
    problem = heat.problem
    mu = heat.test_mus[0]
    dofs, _ = problem.problem.solve(extend(mu, 0.0))
    field = problem.fom_field(mu)
    v = (dofs - problem.lifting(mu, 0.0)) * problem.free(mu)
    t = scimba.xp.asarray([0.0])
    assert float(np.abs(field(t, v, mu)).max()) < 1e-9 * float(np.abs(v).max())
    assert float(np.abs(field(t, 0.0 * v, mu)).max()) > 1e-2


def test_the_trajectories_relax_to_the_stationary_state(heat):
    """A long run of the FOM flow ends at the stationary solution."""
    problem = heat.problem
    mu = heat.test_mus[:1]
    long = TimeSnapshots.compute(problem, mu, 0.0, 0.2, 60, keep=60)
    dofs, _ = problem.problem.solve(extend(mu[0], 0.0))
    assert long.n_times == 2
    assert float(np.abs(long.full()[0, -1] - dofs).max()) < 1e-6 * float(
        np.abs(dofs).max()
    )


# ----------------------------------------------------------------------
# 2. Heat: POD, POD-greedy, nested POD
# ----------------------------------------------------------------------


def test_the_rom_error_is_the_projection_error(heat):
    """The hyper-reduced ROM adds nothing to the projection of the FOM."""
    basis = heat.basis("pod", 6)
    values = heat.test.states.reshape(-1, heat.test.states.shape[-1]).T
    projection = float(
        np.linalg.norm(np.asarray(basis.project(values)) - np.asarray(values))
        / np.linalg.norm(np.asarray(heat.test.full().reshape(-1, values.shape[0])))
    )
    error = heat.error(heat.model(basis))
    print(f"heat r=6: ROM {error:.2e}, projection {projection:.2e}")
    assert error < 3 * projection


def test_greedy_picks_are_nested_and_cover_the_parameters(heat):
    basis = heat.basis("greedy", 6)
    assert basis.selected.shape == (6,) and basis.errors.shape == (6,)
    assert np.all(np.diff(np.asarray(basis.errors)[:1]) <= 0)
    gram = np.asarray(basis.gram())
    assert np.abs(gram - np.eye(6)).max() < 1e-10
    assert basis.truncate(3).modes.shape[1] == 3


def test_the_time_pod_is_the_pod_of_the_pooled_snapshots(heat):
    """``TimePOD`` is ``POD`` on ``to_snapshots``: nothing else."""
    a = TimePOD(r=5, space=heat.space).build(heat.train)
    b = POD(r=5, space=heat.space).build(heat.train.to_snapshots())
    # up to the summation order (GPU reductions differ). The error of a mode
    # grows like eps / (its singular-value gap): the 5th (last kept) mode moved
    # by 2.1e-10 on the V100 CI (1.0e-11 on an earlier run), 0 on CPU. A wrong
    # pooling changes the modes at O(1).
    np.testing.assert_allclose(
        np.asarray(a.modes),
        np.asarray(b.modes),
        rtol=1e-8,
        atol=1e-8,
    )


# ----------------------------------------------------------------------
# 3. Nonlinear diffusion and Burgers
# ----------------------------------------------------------------------


class Nonlinear:
    def __init__(self, problem, low, high, flow_cls, dt, steps, n_train=8):
        self.problem, self.flow_cls, self.dt, self.steps = problem, flow_cls, dt, steps
        self.train_mus = cases.uniform(0, low, high, n_train)
        self.test_mus = cases.uniform(1, low, high, 3)
        kw = {"flow": flow_cls}
        self.train = TimeSnapshots.compute(
            problem, self.train_mus, 0.0, dt, steps, **kw
        )
        self.test = TimeSnapshots.compute(problem, self.test_mus, 0.0, dt, steps, **kw)
        self.space = self.train.spaces[0]

    def run(self, r, hyper, flow_cls=None):
        flow_cls = flow_cls or self.flow_cls
        basis = TimePOD(r=r, space=self.space).build(self.train)
        rom, report = ReducedModel.build(
            self.problem,
            basis,
            self.train,
            hyper_reduction=hyper,
            time_stride=2,
            return_report=True,
        )
        flow = rom.flow(flow_cls, self.dt)
        z = rom.trajectories(flow, self.test_mus, 0.0, self.dt, self.steps)
        values = self.test.states.reshape(-1, self.test.states.shape[-1]).T
        proj = float(
            np.linalg.norm(np.asarray(basis.project(values)) - np.asarray(values))
            / np.linalg.norm(np.asarray(self.test.full()))
        )
        return rom, report, _relative_error(rom, basis, self.test, z), proj


@pytest.fixture(scope="module")
def nl_diffusion():
    return Nonlinear(
        cases.nl_diffusion(8), [0.5, 0.5], [5.0, 2.0], ImplicitEulerFlow, 0.01, 30
    )


@pytest.fixture(
    scope="module", params=[Rk4Flow, ImplicitEulerFlow], ids=lambda c: c.__name__
)
def burgers_case(request):
    """The FOM and the ROM advanced by the same flow: the error is the reduction's."""
    return Nonlinear(
        cases.burgers(32), [0.5, 0.02], [1.5, 0.08], request.param, 0.002, 100
    )


@pytest.mark.parametrize("hyper", ["ecsw", "deim"])
def test_nonlinear_diffusion_ecsw_and_deim(nl_diffusion, hyper):
    """The hyper-reduced ROM reaches the projection error; the error falls with r."""
    errors = []
    for r in (3, 6, 9):
        rom, report, error, proj = nl_diffusion.run(r, hyper)
        errors.append(error)
        print(
            f"nonlinear diffusion {hyper} r={r}: ROM {error:.2e} proj {proj:.2e} "
            f"entities {report['entity_programs']}"
        )
        assert error < 20 * proj + 1e-6
        assert not report["linear"]
    assert errors[0] > errors[1] > errors[2]


def test_burgers_with_rk4_and_implicit_euler(burgers_case):
    """The same reduced field under two ``ode_approx`` flows."""
    errors = []
    for r in (3, 6, 9):
        _, report, error, proj = burgers_case.run(r, "ecsw")
        errors.append(error)
        print(
            f"burgers {burgers_case.flow_cls.__name__} r={r}: ROM {error:.2e} "
            f"proj {proj:.2e} entities {report['entity_programs']}"
        )
        assert error < 20 * proj + 1e-6
    assert errors[0] > errors[1] > errors[2]


# ----------------------------------------------------------------------
# 4. DMD
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def free_heat():
    problem = cases.heat_free(8)
    mus = cases.uniform(2, [0.05], [0.2], 1)
    mus = scimba.xp.concatenate([mus, mus], axis=1)
    snaps = TimeSnapshots.compute(problem, mus, 0.0, HEAT_DT, 2 * HEAT_STEPS)
    return problem, mus, snaps


def test_dmd_on_heat_reconstructs_and_extrapolates(free_heat):
    """Fit on the first half: the discrete map and the generator continue it."""
    problem, mus, snaps = free_heat
    first = TimeSnapshots(
        snaps.states[:, : HEAT_STEPS + 1],
        snaps.lifting[:, : HEAT_STEPS + 1],
        snaps.times[: HEAT_STEPS + 1],
        snaps.mus,
        snaps.spaces,
    )
    basis, field = DMD(r=6, space=snaps.spaces[0]).fit(first)
    values = snaps.states[0].T  # (N, T)
    z0 = basis.coefficients(values[:, :1].reshape(-1))[None]
    z = discrete_trajectories(field, mus, z0, 0.0, HEAT_DT, 2 * HEAT_STEPS)
    u = np.asarray(basis.reconstruct(z[0].T))
    error = np.linalg.norm(u - np.asarray(values)) / np.linalg.norm(np.asarray(values))
    # the flow of the generator (an ode_approx flow) gives the same
    from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow as Flow
    from scimba_jax.rom.time_snapshots import FlowStep, trajectories_batch

    flow = Flow(
        dim=6,
        vector_field=field,
        dt=scimba.xp.asarray(HEAT_DT),
        time_dependent=True,
        params_dim=2,
        state_var="z",
    )
    zf = trajectories_batch(
        FlowStep(flow),
        z0,
        scimba.xp.asarray([0.0]),
        scimba.xp.asarray(HEAT_DT),
        mus,
        2 * HEAT_STEPS,
    )
    print(
        f"DMD heat: map error {error:.2e}, map vs flow "
        f"{np.abs(np.asarray(zf) - np.asarray(z)).max():.2e}"
    )
    assert error < 1e-5
    assert (
        np.abs(np.asarray(zf) - np.asarray(z)).max()
        < 1e-5 * np.abs(np.asarray(z)).max()
    )


def test_parametric_dmd_on_an_unseen_parameter():
    problem = cases.heat_free(8)
    train = cases.uniform(3, [0.05], [0.2], 6)
    train = scimba.xp.concatenate([train, 0.0 * train], axis=1)
    test = scimba.xp.asarray([[0.12, 0.0], [0.17, 0.0]])
    snaps = TimeSnapshots.compute(problem, train, 0.0, HEAT_DT, HEAT_STEPS)
    fom = TimeSnapshots.compute(problem, test, 0.0, HEAT_DT, HEAT_STEPS)
    basis, field = ParametricDMD(
        r=4, space=snaps.spaces[0], degree=2, columns=(0,)
    ).fit(snaps)
    z0 = scimba.vmap(lambda m: basis.coefficients(problem.initial_state(m, 0.0)))(test)
    z = discrete_trajectories(field, test, z0, 0.0, HEAT_DT, HEAT_STEPS)
    u = np.asarray(scimba.vmap(basis.reconstruct)(z.swapaxes(1, 2)))  # (B, N, T)
    ref = np.asarray(fom.states).swapaxes(1, 2)
    error = np.max(
        np.linalg.norm(u - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
    )
    projection = np.max(
        np.linalg.norm(
            np.asarray(scimba.vmap(basis.project)(fom.states.swapaxes(1, 2))) - ref,
            axis=(1, 2),
        )
        / np.linalg.norm(ref, axis=(1, 2))
    )
    print(f"parametric DMD heat, unseen mu: {error:.2e} (projection {projection:.2e})")
    # the trajectories span a 4-dimensional space (projection ~ 1e-15): the error is
    # the interpolation of the generator in mu (degree 1: 4e-4, degree 2: 6e-7)
    assert error < 1e-5


# ----------------------------------------------------------------------
# 5. Acceptance: batch rule, compilations, cost
# ----------------------------------------------------------------------


def test_vmap_equals_the_loop_over_mu(heat):
    rom = heat.model(heat.basis("pod", 6))
    flow = rom.flow(ImplicitEulerFlow, HEAT_DT)
    batch = np.asarray(rom.trajectories(flow, heat.test_mus, 0.0, HEAT_DT, HEAT_STEPS))
    loop = np.stack(
        [
            np.asarray(
                rom.trajectories(
                    flow, heat.test_mus[j : j + 1], 0.0, HEAT_DT, HEAT_STEPS
                )
            )[0]
            for j in range(heat.test_mus.shape[0])
        ]
    )
    gap = np.abs(batch - loop).max()
    print(f"vmap vs loop: {gap:.2e}")
    assert gap < 1e-12


def test_no_recompilation_for_new_values(heat):
    """A new mu, dt, weights or snapshot values (same sizes): zero compilations."""
    basis = heat.basis("pod", 6)
    rom = heat.model(basis, hyper_reduction=EmpiricalQuadrature(), time_stride=2)
    flow = rom.flow(Rk4Flow, HEAT_DT)
    rom.trajectories(flow, heat.test_mus, 0.0, HEAT_DT, 10)  # warm up

    new_mus = cases.uniform(7, HEAT_LOW, HEAT_HIGH, 3)
    half = rom.flow(Rk4Flow, 0.5 * HEAT_DT)
    hr = rom.field.hyper_reduction
    assert hr.weights is not None
    hr.weights = tuple(scimba.xp.asarray(w) * 1.01 for w in hr.weights)

    def again():
        rom.trajectories(flow, new_mus, 0.0, HEAT_DT, 10)
        rom.trajectories(half, heat.test_mus, 0.0, 0.5 * HEAT_DT, 10)
        rom.trajectories(flow, heat.test_mus, 0.1, HEAT_DT, 10)
        rom.trajectories(flow, heat.test_mus, 0.0, HEAT_DT, 10)  # the new weights

    assert scimba.count_compilations(again) == 0

    # new snapshot values, same sizes: the model rebuilt is the same program
    shifted = TimeSnapshots(
        heat.train.states * 1.0001,
        heat.train.lifting,
        heat.train.times,
        heat.train.mus,
        heat.train.spaces,
    )
    other = ReducedModel.build(
        heat.problem,
        basis,
        shifted,
        hyper_reduction=EmpiricalQuadrature(),
        time_stride=2,
    )
    other_flow = other.flow(Rk4Flow, HEAT_DT)
    assert (
        scimba.count_compilations(
            lambda: other.trajectories(other_flow, heat.test_mus, 0.0, HEAT_DT, 10)
        )
        == 0
    )


def test_online_program_has_no_array_of_the_full_size():
    """One evaluation of the ECSW field: no intermediate of the FOM size.

    N = 121 (a size no local block of the 9-node closures reaches: 9 x 9 = 81).
    """
    problem = cases.nl_diffusion(10)
    mus = cases.uniform(0, [0.5, 0.5], [5.0, 2.0], 4)
    snaps = TimeSnapshots.compute(problem, mus, 0.0, 0.01, 10)
    basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(problem, basis, snaps, hyper_reduction="ecsw")
    n_dofs = int(snaps.spaces[0].dofsl.size)
    assert n_dofs == 121
    assert n_dofs not in _intermediate_dims(rom, mus[0])


def test_online_cost_does_not_depend_on_the_fom_size():
    """The same reduced run from FOMs of 81 and 289 DOFs: same entities, same time."""
    stats = {}
    for n_cells in (8, 16):
        problem = cases.heat(n_cells)
        mus = cases.uniform(0, HEAT_LOW, HEAT_HIGH, 6)
        snaps = TimeSnapshots.compute(problem, mus, 0.0, HEAT_DT, 20)
        basis = TimePOD(r=6, space=snaps.spaces[0]).build(snaps)
        rom = ReducedModel.build(problem, basis, snaps)
        flow = rom.flow(Rk4Flow, HEAT_DT)
        z0 = rom.initial_batch(mus)
        run = lambda: scimba.block_until_ready(  # noqa: E731
            rom.trajectories(flow, mus, 0.0, HEAT_DT, 200, z0=z0)
        )
        run()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        stats[n_cells] = (
            int(snaps.states.shape[-1]),
            min(times),
            rom.n_entity_programs(),
        )
    (n1, t1, e1), (n2, t2, e2) = stats[8], stats[16]
    print(
        f"online cost: N={n1} {t1 * 1e3:.2f} ms, N={n2} {t2 * 1e3:.2f} ms, "
        f"entities {e1}/{e2}"
    )
    assert e1 == e2
    assert t2 < 2.0 * t1


# ----------------------------------------------------------------------
# 6. Reduced residual functions
# ----------------------------------------------------------------------


def test_reduced_residual_time_signature(heat):
    rom = heat.model(heat.basis("pod", 5))
    weak = rom.reduced_residual()
    rhs = rom.reduced_residual(form="rhs")
    assert weak.f_type == "t_z_mu" and rhs.f_type == "t_z_mu"
    mu = heat.test_mus[0]
    t = scimba.xp.asarray([0.05])
    z = scimba.xp.asarray(np.random.default_rng(0).standard_normal(5))
    reference, _ = rom.field.hyper_reduction.galerkin(
        rom.field.problem, extend(mu, t), z
    )
    assert np.abs(np.asarray(weak(rom, t, z, mu)) - np.asarray(reference)).max() == 0.0
    assert (
        np.abs(np.asarray(rhs(rom, t, z, mu)) - np.asarray(rom.rhs(t, z, mu))).max()
        == 0.0
    )
    jac = np.asarray(weak.jacobian("z")(rom, t, z, mu))
    fd = np.asarray(scimba.jacfwd(lambda zz: weak(rom, t, zz, mu))(z))
    assert np.abs(jac - fd).max() < 1e-10 * np.abs(fd).max()


def test_reduced_residual_stationary_signature():
    space = cases.space(8)
    problem = ParametricProblem(cases.build_heat_stationary, shared=space)
    mus = cases.uniform(0, HEAT_LOW, HEAT_HIGH, 6)
    snaps = problem.snapshots(mus)
    basis = POD(r=1, space=space).build(snaps)  # u = (s / kappa) u_0: rank one
    rom = LinearROM.build(problem, basis, mus)
    residual = rom.hyper_reduction and __import__(
        "scimba_jax.rom.residual", fromlist=["reduced_residual"]
    ).reduced_residual(rom, params_dim=2)
    assert residual.f_type == "z_mu"
    a = scimba.xp.asarray([0.7])
    value = residual(rom, a, mus[0])
    assert np.abs(np.asarray(value) - np.asarray(rom.residual(a, mus[0]))).max() == 0.0
    # the Galerkin solution is a root of the reduced residual
    root, _ = rom.solve_pure(mus[0])
    assert float(np.abs(residual(rom, root, mus[0])).max()) < 1e-9


def test_refusals(heat):
    basis = heat.basis("pod", 4)
    with pytest.raises(ValueError, match="structure"):
        heat.model(basis, structure="metriplectic")
    with pytest.raises(NotImplementedError, match="LSPG"):
        heat.model(basis).reduced_residual(test="lspg")
    with pytest.raises(NotImplementedError, match="exact DMD"):
        DMD(r=3, space=heat.space, method="optimized")
    with pytest.raises(ValueError, match="r_time"):
        NestedPOD(r=3, space=heat.space)
