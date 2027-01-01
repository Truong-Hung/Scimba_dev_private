"""``ReducedPhysicNO``: a time ROM wrapped as a neural operator (T1 skeleton).

The NO wrapping test of the plan (common criterion 5): the model wrapped,
a forward pass of both batched projectors on a batch of two problems,
untrained.

1. ``"outside"`` and ``"inside"`` give the same field for the same weights,
   through ``ContinuousBatchedProjector`` (the field at a point) and through
   ``DiscreteBatchedProjector`` (the DOFs).
2. ``use_propagator=False`` evaluates no flow: the program has no ``scan``,
   and the field is ``decode(encode(u0))``.
3. The wrapped model is the ROM: the operator's output is the decoded last
   state of ``ReducedModel.trajectories``, and it approximates the FOM.
4. The trainable gate: all slots false are accepted, a true slot is T3.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DiscreteBatchedProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.physic_no_projectors import (
    PhysicNOProjector,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.physic_no import ReducedPhysicNO
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_snapshots import TimeSnapshots
from tests.test_jax.helpers import rom_time_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

DT, STEPS = 0.01, 10
LOW, HIGH = [0.05, 0.5], [0.2, 2.0]


class HeatPDE(AbstractPhysicalModel):
    """A problem of the batch: it carries its parameter and a few data points."""

    def __init__(self, domain, mu, data):
        super().__init__(main_domain=domain)
        self.mu = scimba.xp.asarray(mu, dtype=float)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data, batchable_args=False
        )


def mu_of(pde):
    return pde.mu


def mu_pde(mu):
    """A problem reduced to its parameter (the encoder reads nothing else)."""
    return type("P", (), {"mu": mu})()


@pytest.fixture(scope="module")
def setup():
    problem = cases.heat(8)
    train = cases.uniform(0, LOW, HIGH, 6)
    snaps = TimeSnapshots.compute(problem, train, 0.0, DT, STEPS)
    basis = TimePOD(r=5, space=snaps.spaces[0]).build(snaps)
    rom = ReducedModel.build(problem, basis, snaps)
    mus = cases.uniform(1, LOW, HIGH, 2)
    fom = TimeSnapshots.compute(problem, mus, 0.0, DT, STEPS)
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    x_data = scimba.xp.asarray(np.random.default_rng(0).uniform(0.1, 0.9, (7, 2)))
    pdes = [
        HeatPDE(domain, mu, (x_data, scimba.xp.zeros((7, 1)))) for mu in np.asarray(mus)
    ]
    return rom, mus, fom, domain, pdes


def _no(rom, coders="outside", use_propagator=True, **kw):
    return ReducedPhysicNO(
        rom,
        Rk4Flow,
        DT,
        STEPS,
        mu_of,
        rom_coders=coders,
        use_propagator=use_propagator,
        **kw,
    )


def _continuous(no, domain, pdes):
    space = PhysicNOApproximationSpace(dims={"x": 2}, list_models=[no], model_type="x")
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True, model_type="x")
    projector = PhysicNOProjector(pdes, space, sampler, only_data=True)
    return space, projector


def test_continuous_projector_forward_outside_equals_inside(setup):
    rom, mus, fom, domain, pdes = setup
    x_test = scimba.xp.asarray(np.random.default_rng(1).uniform(0.1, 0.9, (9, 2)))
    fields, losses = {}, {}
    for coders in ("outside", "inside"):
        space, projector = _continuous(_no(rom, coders), domain, pdes)
        fields[coders] = np.stack(
            [np.asarray(projector.evaluate(p, x_test)) for p in pdes]
        )
        key, batched, _ = projector.sample_physical_models(scimba.random.key(0), 2)
        key, sample = projector.sample_physical_domain(key, batched, 4, 4, n_dl=7)
        losses[coders] = float(projector.evaluate_loss(space, batched, sample))
    gap = np.abs(fields["outside"] - fields["inside"]).max()
    print(f"outside vs inside: {gap:.2e}; losses {losses}")
    assert fields["outside"].shape == (2, 9, 1)
    assert gap < 1e-12
    assert np.isfinite(list(losses.values())).all()
    assert abs(losses["outside"] - losses["inside"]) < 1e-12 * (
        1 + abs(losses["outside"])
    )
    # two problems, two different fields
    assert np.abs(fields["outside"][0] - fields["outside"][1]).max() > 1e-4


def test_discrete_projector_forward_outside_equals_inside(setup):
    rom, mus, fom, domain, pdes = setup
    inputs = scimba.vmap(rom.initial_dofs)(mus)
    targets = fom.full()[:, -1]
    outputs, losses = {}, {}
    for coders in ("outside", "inside"):
        operator = _no(rom, coders).discrete_operator()
        projector = DiscreteBatchedProjector(operator, (inputs, mus, targets))
        outputs[coders] = np.asarray(projector.evaluate())
        losses[coders] = float(
            projector.losses_function(operator, {"data": (inputs, mus, targets)})[
                "total"
            ]
        )
    gap = np.abs(outputs["outside"] - outputs["inside"]).max()
    print(f"discrete: outside vs inside {gap:.2e}; losses {losses}")
    assert outputs["outside"].shape == targets.shape
    assert gap < 1e-12
    # the wrapped model is the ROM: its output is the decoded last reduced state
    flow = rom.flow(Rk4Flow, DT)
    z = rom.trajectories(flow, mus, 0.0, DT, STEPS)
    decoded = np.asarray(rom.decode_states(z, mus))[:, -1]
    assert np.abs(outputs["outside"] - decoded).max() < 1e-12
    # and it approximates the FOM (the Rk4 reduced flow against the implicit Euler FOM)
    assert losses["outside"] < 1e-3


def test_use_propagator_false_evaluates_no_flow(setup):
    rom, mus, fom, domain, pdes = setup
    x = scimba.xp.asarray([[0.4, 0.3]])
    for coders in ("outside", "inside"):
        on = _no(rom, coders, use_propagator=True)
        off = _no(rom, coders, use_propagator=False)
        jaxpr_on = str(jax.make_jaxpr(lambda p: on(p, x[0]))(pdes[0]))
        jaxpr_off = str(jax.make_jaxpr(lambda p: off(p, x[0]))(pdes[0]))
        assert "scan" in jaxpr_on
        assert "scan" not in jaxpr_off and "while" not in jaxpr_off
        # decode(encode(u0)): the projection of the initial state, evaluated at x
        u0 = rom.initial_dofs(mus[0])
        projected = rom.decode_dofs(rom.encode(u0, mus[0]), mus[0])
        space = rom.basis.spaces[0]
        expected = type(space)._classical_local_evaluate_pure(
            space, projected.reshape(space.dofsl.shape), x[0]
        )
        assert (
            np.abs(np.asarray(off(pdes[0], x[0])) - np.asarray(expected)).max() < 1e-12
        )


def test_the_wrapper_is_batched_over_problems(setup):
    """The code of two problems differs, and the propagated codes follow."""
    rom, mus, fom, domain, pdes = setup
    no = _no(rom)
    alpha = scimba.vmap(lambda m: no.encoder(mu_pde(m)))(mus)
    beta = scimba.vmap(no.propagator)(alpha)
    assert alpha.shape == (2, 5 + 2) == beta.shape
    assert no.alpha_shape() == (7,) and no.beta_shape() == (7,)
    assert np.abs(np.asarray(beta[0] - beta[1])).max() > 1e-4
    assert no.ndof() == 0


def test_trainable_gate_and_options(setup):
    rom, *_ = setup
    no = _no(rom, trainable={"encoder": False, "decoder": False})
    assert dict(no.trainable_gate) == {
        "encoder": False,
        "propagator": False,
        "decoder": False,
    }
    with pytest.raises(NotImplementedError, match="T3"):
        _no(rom, trainable={"decoder": True})
    with pytest.raises(ValueError, match="slot"):
        _no(rom, trainable={"closure": False})
    with pytest.raises(ValueError, match="rom_coders"):
        _no(rom, coders="middle")
    with pytest.raises(ValueError, match="refit"):
        _no(rom, hyper_reduction_training="sometimes")


def test_discrete_operator_keeps_the_decoded_trajectory(setup):
    """``keep="all"`` / ``k``: the decoded rollout, vmap = loop, no recompilation."""
    rom, mus, fom, domain, pdes = setup
    inputs = scimba.vmap(rom.initial_dofs)(mus)
    flow = rom.flow(Rk4Flow, DT)
    z = rom.trajectories(flow, mus, 0.0, DT, STEPS)
    decoded = np.asarray(rom.decode_states(z, mus))[:, 1:]
    run = scimba.jit(lambda op, u, m: scimba.vmap(op)(u, m))
    out = {}
    for keep in ("all", 2, "last"):
        out[keep] = np.asarray(run(_no(rom).discrete_operator(keep=keep), inputs, mus))
    assert out["all"].shape == decoded.shape == (2, STEPS, inputs.shape[1])
    assert np.abs(out["all"] - decoded).max() < 1e-12
    assert np.abs(out[2] - decoded[:, 1::2]).max() < 1e-12
    assert np.abs(out["last"] - decoded[:, -1]).max() < 1e-12
    operator = _no(rom).discrete_operator(keep="all")
    loop = np.stack([np.asarray(operator(inputs[j], mus[j])) for j in range(2)])
    assert np.abs(loop - out["all"]).max() < 1e-12
    # new parameter values, same sizes: the compiled program is reused
    other = mus[::-1] * 1.01
    new = scimba.vmap(rom.initial_dofs)(other)
    assert scimba.count_compilations(lambda: run(operator, new, other)) == 0
    with pytest.raises(ValueError, match="dividing"):
        _no(rom).discrete_operator(keep=3)
    with pytest.raises(ValueError, match="rollout"):
        _no(rom, use_propagator=False).discrete_operator(keep="all")
