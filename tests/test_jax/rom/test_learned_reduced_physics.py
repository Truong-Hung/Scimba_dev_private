"""Learned reduced models, phase T3: the hyper-reduced physics loss and the NO wrapping.

1D viscous Burgers, a POD basis, a ``ReducedModel`` built with a
``CollocatedResidual`` (LSPG on sampled rows).

1. The physics loss is the sampled FOM residual: the rows of
   ``LearnedReducedModel.physics_rows`` are ``S_P^T (X Phi (z_i - z_{i-1}) / dt +
   R(decode(z_i), t_i))`` computed on the full FOM; ``reduced_residual(test=
   "collocation")`` is ``S_P^T R``; the loss and its gradient in theta are
   finite, and one ENG step lowers it.
2. ``ReducedPhysicNO`` with a learned propagator: an untrained network runs
   through the wrapper (outside = inside, the operator's output is the decoded
   last state of the learned trajectories), the trainable gate opens the
   propagator only, and the refusals.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow, Rk4Flow
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import CollocatedResidual
from scimba_jax.rom.learned_dynamics import (
    LearnedReducedField,
    LearnedReducedFlow,
    learned_losses,
    learned_rom_data,
    learned_rom_projector,
    project_learned,
)
from scimba_jax.rom.physic_no import ReducedPhysicNO
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_time_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.5, 0.02], [1.5, 0.08]
DT, STEPS, R, P = 0.002, 20, 5, 2


@pytest.fixture(scope="module")
def burgers():
    problem = cases.burgers(32)
    snaps = TimeSnapshots.compute(
        problem, cases.uniform(0, LOW, HIGH, 4), 0.0, DT, STEPS, flow=ImplicitEulerFlow
    )
    basis = TimePOD(r=R, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(
        problem,
        basis,
        snaps,
        time_stride=2,
        hyper_reduction=CollocatedResidual(),
        projection="lspg",
    )
    return problem, snaps, basis, rom


def _field(key=0):
    return LearnedReducedField(MLP(R + P, R, [8], key=scimba.random.key(key)), R, P)


def test_the_physics_loss_is_the_sampled_fom_residual(burgers):
    problem, snaps, basis, rom = burgers
    model = rom.learned(_field(), DT)
    mu = snaps.mus[1]
    t0 = scimba.xp.asarray([0.0])
    z0 = rom.initial(mu)
    states = model.rollout(t0, z0, mu, 3)
    rows = np.asarray(model.physics_rows(t0, z0, states, mu))
    hyper = rom.field.hyper_reduction
    idx = np.asarray(hyper.indices)
    x, phi = basis.full_inner_product(), basis.full_modes()
    ref, before = [], z0
    for i in range(3):
        t = DT * (i + 1)
        r_full = problem.residual(mu, t, rom.decode_dofs(states[i], mu, t))
        ref.append(np.asarray(x.apply(phi @ (states[i] - before)) / DT + r_full)[idx])
        before = states[i]
    gap = np.abs(rows - np.stack(ref)).max() / np.abs(np.stack(ref)).max()
    level1 = rom.reduced_residual(test="collocation")
    value = np.asarray(level1(rom, t0, states[0], mu))
    full = np.asarray(problem.residual(mu, 0.0, rom.decode_dofs(states[0], mu)))[idx]
    gap1 = np.abs(value - full).max() / np.abs(full).max()
    print(
        f"physics rows vs FOM {gap:.1e} ({idx.size} rows of {basis.n}); "
        f"level-1 collocation vs FOM {gap1:.1e}"
    )
    assert rows.shape == (3, idx.size) and value.shape == (idx.size,)
    assert gap < 1e-13 and gap1 < 1e-13
    with pytest.raises(ValueError, match="weak form"):
        rom.reduced_residual(test="collocation", form="rhs")


def test_the_physics_loss_trains(burgers):
    """The three losses evaluated, gradients finite, one ENG step lowers them."""
    _, snaps, _, rom = burgers
    model = rom.learned(_field(), DT)
    data = learned_rom_data(model, snaps, 2, ("latent", "decoded", "physics"))
    projector = learned_rom_projector(model, data, 2)
    before = learned_losses(projector)
    n_sample = {k: v[0].shape[0] for k, v in data.items()}
    _, sample = projector.sample_all_vars(scimba.random.key(0), 0, 0, 0, n_sample)
    grad = np.asarray(projector.evaluate_grad_loss(projector.space, sample))
    _, projector = project_learned(projector, 2)
    after = learned_losses(projector)
    print(
        "physics + data losses: "
        + ", ".join(
            f"{k} {float(np.sum(before[k])):.2e} -> {float(np.sum(after[k])):.2e}"
            for k in ("latent", "decoded", "physics", "total")
        )
    )
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0.0
    assert float(after["total"]) < float(before["total"])


def _wrapped(rom, prop, coders="outside", **kw):
    return ReducedPhysicNO(
        rom.learned(prop, DT), None, DT, 6, lambda p: p, rom_coders=coders, **kw
    )


@pytest.mark.parametrize("kind", ["field", "step"])
def test_reduced_physic_no_with_a_learned_propagator(burgers, kind):
    _, snaps, _, rom = burgers
    prop = (
        _field()
        if kind == "field"
        else LearnedReducedFlow(MLP(R + P, R, [8], key=scimba.random.key(2)), R, P)
    )
    mus = snaps.mus[:2]
    u0 = scimba.vmap(rom.initial_dofs)(mus)
    out = {}
    for coders in ("outside", "inside"):
        operator = _wrapped(rom, prop, coders).discrete_operator()
        out[coders] = np.asarray(scimba.vmap(operator)(u0, mus))
    learned = rom.learned(prop, DT)
    z = learned.trajectories(mus, 0.0, 6)
    decoded = np.asarray(learned.decode_states(z, mus))[:, -1]
    gap = np.abs(out["outside"] - out["inside"]).max()
    gap_rollout = np.abs(out["outside"] - decoded).max()
    print(
        f"{kind}: outside vs inside {gap:.1e}, "
        f"vs learned trajectories {gap_rollout:.1e}"
    )
    assert gap < 1e-12 and gap_rollout < 1e-12
    # the gate: frozen by default, the propagator only when opened
    assert _wrapped(rom, prop).ndof() == 0
    opened = _wrapped(rom, prop, trainable={"propagator": True})
    assert opened.ndof() == n_trainable(prop) > 0
    assert dict(opened.trainable_gate)["propagator"] is True
    # the user's propagator is not marked
    assert n_trainable(prop) > 0


def test_reduced_physic_no_refusals(burgers):
    _, _, _, rom = burgers
    with pytest.raises(ValueError, match="flow_cls=None"):
        ReducedPhysicNO(rom.learned(_field(), DT), Rk4Flow, DT, 3, lambda p: p)
    with pytest.raises(ValueError, match="dt="):
        ReducedPhysicNO(rom.learned(_field(), DT), None, 2 * DT, 3, lambda p: p)
    with pytest.raises(ValueError, match="no decoder network"):
        _wrapped(rom, _field(), trainable={"decoder": True})
    with pytest.raises(NotImplementedError, match="T3"):
        ReducedPhysicNO(
            rom, Rk4Flow, DT, 3, lambda p: p, trainable={"propagator": True}
        )


def test_trajectory_loss_trains_the_learned_propagator(burgers):
    """End to end: the decoded rollout against FOM trajectories, one projector."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
        DiscreteBatchedProjector,
    )

    _, snaps, _, rom = burgers
    prop = LearnedReducedFlow(MLP(R + P, R, [8], key=scimba.random.key(3)), R, P)
    no = _wrapped(rom, prop, trainable={"propagator": True})
    operator = no.discrete_operator(keep="all")
    full = snaps.full()
    data = (full[:, 0], snaps.mus, full[:, 1:7])
    learned = rom.learned(prop, DT)
    z = learned.trajectories(snaps.mus, 0.0, 6)
    decoded = np.asarray(learned.decode_states(z, snaps.mus))[:, 1:]
    projector = DiscreteBatchedProjector(operator, data, "ENG")
    assert np.abs(np.asarray(projector.evaluate()) - decoded).max() < 1e-12
    before = float(projector.losses_function(operator, {"data": data})["total"])
    _, projector = projector.project(scimba.random.key(0), operator, 2)
    after = float(
        projector.losses_function(projector.operator, {"data": data})["total"]
    )
    print(f"trajectory loss {before:.2e} -> {after:.2e}")
    assert after < before
    # only the propagator moved: the POD coders declare nothing
    assert projector.operator.no.ndof() == n_trainable(prop)
