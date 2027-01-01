"""Learned reduced models, phase T3 (``rom/learned_dynamics.py``), on 2D heat.

The case: heat with a source, one diffusivity ``kappa = 0.1`` and two source
amplitudes ``s``; the Galerkin field is then exactly linear in ``[z, kappa, s]``
(``z' = L z + s c_1``), so a linear network has a known exact value.

1. Oracles: a linear ``LearnedReducedField`` set to the Galerkin operator is the
   projected model (field and RK4 trajectories); a linear ``LearnedReducedFlow``
   set to the DMD map is DMD's step; the three losses vanish on data generated
   by the projected model.
2. The Projector learns: a linear step trained by ENG on the encoded FOM
   trajectories is the least-squares map (DMD with the parameter as input).
3. An untrained MLP runs end to end (field and step, ``rollout=k`` at training,
   any ``n`` at inference), each loss finite with a finite gradient in theta.
4. Acceptance: ``vmap`` = loop, no recompilation for new weights, ``mu`` or
   data values; the closure slot (``LearnedClosure``, ``ReducedTimeScheme(
   closure=)``); the manifold coders; the refusals.

Measured numbers are printed (``pytest -s``).
"""

import copy

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow, Rk4Flow
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.learned_dynamics import (
    LearnedClosure,
    LearnedReducedField,
    LearnedReducedFlow,
    LearnedReducedModel,
    LearnedROMSpace,
    ManifoldCoders,
    encode_trajectories,
    learned_losses,
    learned_rom_data,
    learned_rom_projector,
    project_learned,
)
from scimba_jax.rom.manifold import FeatureManifold, LinearManifold
from scimba_jax.rom.time_bases import DMD, TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeSnapshots, trajectories_batch
from tests.test_jax.helpers import rom_feature_cases as fc
from tests.test_jax.helpers import rom_time_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

DT, STEPS, R, P = 0.01, 20, 4, 2
MUS = [[0.1, 0.8], [0.1, 1.5]]


def _linear(weight):
    layer = Linear(
        weight.shape[1], weight.shape[0], use_bias=False, key=scimba.random.key(0)
    )
    layer.weight = scimba.xp.asarray(weight)
    return layer


def _mlp(n_in, key=0):
    return MLP(n_in, R, [8], key=scimba.random.key(key))


class Heat:
    """The FOM snapshots, the projected model and its exact linear field."""

    def __init__(self):
        self.problem = cases.heat(8)
        self.mus = scimba.xp.asarray(MUS)
        self.snaps = TimeSnapshots.compute(
            self.problem, self.mus, 0.0, DT, STEPS, store_rhs=True
        )
        self.basis = TimePOD(r=R, space=self.snaps.spaces[0]).build(self.snaps)
        self.rom = ReducedModel.build(self.problem, self.basis, self.snaps)
        t = scimba.xp.asarray([0.0])
        zero = scimba.xp.zeros(R)
        self.L = scimba.jacfwd(lambda z: self.rom.rhs(t, z, self.mus[0]))(zero)
        self.c1 = self.rom.rhs(t, zero, self.mus[0]) / self.mus[0, 1]
        self.weight = scimba.xp.concatenate(
            [self.L, scimba.xp.zeros((R, 1)), self.c1[:, None]], axis=1
        )

    def oracle_field(self):
        return LearnedReducedField(_linear(self.weight), R, P)

    def rom_snapshots(self):
        """Trajectories of the projected model, decoded (rhs: ``Phi F_r``)."""
        z = self.rom.trajectories(self.rom.flow(Rk4Flow, DT), self.mus, 0.0, DT, STEPS)
        phi = self.basis.full_modes()
        t = scimba.xp.asarray(self.snaps.times)[:, None]
        f = scimba.vmap(
            lambda zz, mu: scimba.vmap(lambda tt, s: self.rom.rhs(tt, s, mu))(t, zz)
        )(z, self.mus)
        return TimeSnapshots(
            z @ phi.T,
            self.snaps.lifting,
            self.snaps.times,
            self.mus,
            self.snaps.spaces[0],
            f @ phi.T,
        ), z


@pytest.fixture(scope="module")
def heat():
    return Heat()


# ----------------------------------------------------------------------
# 1. Oracles
# ----------------------------------------------------------------------


def test_linear_field_at_the_galerkin_operator_is_the_projected_model(heat):
    rom, mus = heat.rom, heat.mus
    field = heat.oracle_field()
    z = scimba.xp.asarray(np.random.default_rng(0).normal(size=R))
    t = scimba.xp.asarray([0.3])
    gap_field = max(
        float(np.abs(field(t, z, mu) - rom.rhs(t, z, mu)).max()) for mu in mus
    )
    gaps = {}
    for flow_cls in (Rk4Flow, ImplicitEulerFlow):
        learned = rom.learned(field, DT, flow_cls)
        z_l = learned.trajectories(mus, 0.0, STEPS)
        z_g = rom.trajectories(rom.flow(flow_cls, DT), mus, 0.0, DT, STEPS)
        gaps[flow_cls.__name__] = float(np.abs(z_l - z_g).max())
    print(f"linear field = Galerkin: field {gap_field:.1e}, trajectories {gaps}")
    assert gap_field < 1e-13
    assert max(gaps.values()) < 1e-12
    # only the network is trained (the projected model declares nothing)
    assert n_trainable(rom.learned(field, DT)) == R * (R + P)


def test_linear_step_at_the_dmd_map_is_dmds_step(heat):
    basis, dmd = DMD(r=R, space=heat.snaps.spaces[0]).fit(heat.snaps)
    rom = ReducedModel.build(heat.problem, basis, heat.snaps)
    weight = scimba.xp.concatenate([dmd.step_matrix(), scimba.xp.zeros((R, P))], 1)
    step = LearnedReducedFlow(_linear(weight), R, P, increment=False)
    learned = LearnedReducedModel(rom, step, DT)
    z0 = rom.initial_batch(heat.mus)
    t0 = scimba.xp.asarray([0.0])
    ref = trajectories_batch(dmd.discrete_step(), z0, t0, DT, heat.mus, STEPS)
    gap = float(np.abs(learned.trajectories(heat.mus, 0.0, STEPS) - ref).max())
    print(f"linear step = DMD map: {gap:.1e}")
    assert gap < 1e-13


def test_the_losses_vanish_on_the_true_dynamics(heat):
    snaps, z = heat.rom_snapshots()
    model = heat.rom.learned(heat.oracle_field(), DT)
    # the coders encode the projected model's states exactly
    gap = float(np.abs(encode_trajectories(model, snaps) - z).max())
    rows = np.arange(0, heat.basis.n, 7)
    data = learned_rom_data(
        model, snaps, 3, ("latent", "decoded", "derivative"), rows=rows
    )
    projector = learned_rom_projector(model, data, 3, rows=rows)
    losses = learned_losses(projector)
    print(f"encode {gap:.1e}; losses on the true dynamics {float(losses['total']):.1e}")
    assert gap < 1e-13
    assert float(losses["total"]) < 1e-24
    # and they do not vanish for another field
    other = heat.rom.learned(LearnedReducedField(_mlp(R + P), R, P), DT)
    projector = learned_rom_projector(other, data, 3, rows=rows)
    assert float(learned_losses(projector)["total"]) > 1e-6


# ----------------------------------------------------------------------
# 2. The Projector learns
# ----------------------------------------------------------------------


def test_the_projector_learns_the_linear_step(heat):
    """ENG on the latent loss: the least-squares map of ``[z_j, mu] -> z_{j+1}``."""
    rom, mus = heat.rom, heat.mus
    step = LearnedReducedFlow(
        Linear(R + P, R, use_bias=False, key=scimba.random.key(1)),
        R,
        P,
        increment=False,
    )
    model = rom.learned(step, DT)
    data = learned_rom_data(model, heat.snaps, 1, ("latent",))
    projector = learned_rom_projector(model, data, 1, matrix_regularization=1e-14)
    before = float(learned_losses(projector)["total"])
    trained, projector = project_learned(projector, 5)
    after = float(learned_losses(projector)["total"])
    z = encode_trajectories(rom, heat.snaps)
    mu_rows = [np.tile(np.asarray(mus[j]), (STEPS, 1)) for j in range(2)]
    x = np.concatenate(
        [np.concatenate([np.asarray(z[j, :-1]), mu_rows[j]], 1) for j in range(2)]
    )
    y = np.concatenate([np.asarray(z[j, 1:]) for j in range(2)])
    w, *_ = np.linalg.lstsq(x, y, rcond=None)
    gap = np.abs(np.asarray(trained.propagator.network.weight) - w.T).max()
    print(
        f"latent loss {before:.2e} -> {after:.2e} (5 ENG steps); "
        f"weights vs lstsq {gap:.1e}"
    )
    assert after < 1e-6 * before
    assert gap < 1e-9 * np.abs(w).max()
    # the user's model is not modified
    assert np.abs(np.asarray(step.network.weight) - w.T).max() > 1e-2


# ----------------------------------------------------------------------
# 3. Untrained networks end to end
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind", ["field", "time_field", "step", "closure", "scheme_closure"]
)
def test_an_untrained_network_runs_end_to_end(heat, kind):
    rom = heat.rom
    if kind == "field":
        prop = LearnedReducedField(_mlp(R + P), R, P)
    elif kind == "time_field":
        prop = LearnedReducedField(_mlp(R + P + 1), R, P, time_dependent=True)
    elif kind == "step":
        prop = LearnedReducedFlow(_mlp(R + P), R, P)
    elif kind == "closure":
        prop = LearnedClosure(rom.field, LearnedReducedField(_mlp(R + P), R, P))
    else:
        closure = LearnedReducedField(_mlp(R + P), R, P)
        prop = ReducedTimeScheme(rom, DT, closure=closure)
    model = rom.learned(prop, DT)
    losses = ("latent", "decoded") + (("derivative",) if model.continuous else ())
    data = learned_rom_data(model, heat.snaps, 3, losses, rows=np.arange(0, 81, 5))
    projector = learned_rom_projector(model, data, 3, rows=np.arange(0, 81, 5))
    values = learned_losses(projector)
    _, sample = projector.sample_all_vars(
        scimba.random.key(0), 0, 0, 0, {k: v[0].shape[0] for k, v in data.items()}
    )
    grad = np.asarray(projector.evaluate_grad_loss(projector.space, sample))
    # inference: any number of steps
    z = model.trajectories(heat.mus, 0.0, 2 * STEPS)
    print(
        f"{kind}: total {float(values['total']):.2e}, |grad| {np.abs(grad).max():.2e}"
    )
    assert np.isfinite(float(values["total"]))
    assert grad.shape == (n_trainable(model),) == (projector.space.ndof,)
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0.0
    assert z.shape == (2, 2 * STEPS + 1, R) and np.isfinite(np.asarray(z)).all()


# ----------------------------------------------------------------------
# 4. Acceptance, slots, coders, refusals
# ----------------------------------------------------------------------


def test_vmap_equals_the_loop_and_nothing_recompiles(heat):
    rom, mus = heat.rom, heat.mus
    model = rom.learned(LearnedReducedField(_mlp(R + P), R, P), DT)
    batch = np.asarray(model.trajectories(mus, 0.0, STEPS))
    t0 = scimba.xp.asarray([0.0])
    loop = np.stack(
        [np.asarray(model.rollout(t0, rom.initial(mu), mu, STEPS)) for mu in mus]
    )
    gap = np.abs(batch[:, 1:] - loop).max()
    other = copy.deepcopy(model)
    other.propagator.network.layers[0].weight = (
        1.1 * other.propagator.network.layers[0].weight
    )
    new_mus = mus * 1.05
    count = scimba.count_compilations(lambda: other.trajectories(new_mus, 0.0, STEPS))
    # the losses: new weights and new data values
    data = learned_rom_data(model, heat.snaps, 2, ("latent", "derivative"))
    projector = learned_rom_projector(model, data, 2)
    learned_losses(projector)
    shifted = {k: (*v[:-1], v[-1] + 1.0) for k, v in data.items()}
    projector2 = learned_rom_projector(other, shifted, 2)
    n_sample = {k: v[0].shape[0] for k, v in data.items()}
    _, sample = projector2.sample_all_vars(scimba.random.key(0), 0, 0, 0, n_sample)
    projector.evaluate_losses(projector.space, sample)
    count_loss = scimba.count_compilations(
        lambda: projector.evaluate_losses(projector2.space, sample)
    )
    print(f"vmap vs loop {gap:.1e}; compilations {count} (flow), {count_loss} (loss)")
    assert gap < 1e-14
    assert count == 0 and count_loss == 0


def test_closure_slots(heat):
    rom, mus = heat.rom, heat.mus
    zero = LearnedReducedField(_linear(np.zeros((R, R + P))), R, P)
    t = scimba.xp.asarray([0.2])
    z = rom.initial(mus[0])
    closed = LearnedClosure(rom.field, zero)
    assert np.array_equal(
        np.asarray(closed(t, z, mus[0])), np.asarray(rom.rhs(t, z, mus[0]))
    )
    plain = ReducedTimeScheme(rom, DT).trajectories(mus, 0.0, 8)
    with_zero = ReducedTimeScheme(rom, DT, closure=zero).trajectories(mus, 0.0, 8)
    # Not bitwise: the closure term changes the fused program, so XLA may round
    # differently (seen on the CI GPU, identical to the print precision). A wrong
    # zero closure moves the trajectory by O(DT), far above this bound.
    gap = np.max(np.abs(np.asarray(plain) - np.asarray(with_zero)))
    assert gap < 1e-12
    # a linear closure c = a z: the implicit step of F_r + c, as ImplicitEulerFlow
    a = 0.3 * np.eye(R, R + P)
    closure = LearnedReducedField(_linear(a), R, P)
    scheme = ReducedTimeScheme(rom, DT, n_iter=2, closure=closure)
    flow = rom.learned(LearnedClosure(rom.field, closure), DT, ImplicitEulerFlow)
    gap = float(
        np.abs(scheme.trajectories(mus, 0.0, 8) - flow.trajectories(mus, 0.0, 8)).max()
    )
    print(f"closure in ReducedTimeScheme vs ImplicitEulerFlow: {gap:.1e}")
    assert gap < 1e-10
    with pytest.raises(ValueError, match="galerkin"):
        ReducedTimeScheme(rom, DT, projection="lspg", closure=closure)


def test_manifold_coders(heat):
    rom, mus, basis = heat.rom, heat.mus, heat.basis
    coders = ManifoldCoders(heat.problem, LinearManifold(basis), P)
    u = heat.snaps.full()[1, 5]
    assert float(np.abs(coders.encode(u, mus[1]) - rom.encode(u, mus[1])).max()) < 1e-14
    z = rom.encode(u, mus[1])
    assert (
        float(np.abs(coders.decode_dofs(z, mus[1]) - rom.decode_dofs(z, mus[1])).max())
        < 1e-14
    )
    # an autoencoder: the decoder consistency trains the decoder network too
    phi = fc.near_identity_decoder(R, basis.full_modes())
    manifold = FeatureManifold(
        phi, None, space=heat.snaps.spaces[0], r=R, encoder=fc.exact_encoder(basis)
    )
    field = LearnedReducedField(_mlp(R + P), R, P)
    model = LearnedReducedModel(ManifoldCoders(heat.problem, manifold, P), field, DT)
    rows = np.arange(0, 81, 4)
    data = learned_rom_data(model, heat.snaps, 2, ("latent", "decoded"), rows=rows)
    projector = learned_rom_projector(model, data, 2, rows=rows)
    n_sample = {k: v[0].shape[0] for k, v in data.items()}
    _, sample = projector.sample_all_vars(scimba.random.key(0), 0, 0, 0, n_sample)
    grad = np.asarray(projector.evaluate_grad_loss(projector.space, sample))
    n_field = n_trainable(field)
    print(f"autoencoder coders: {grad.size} trained reals ({n_field} in the field)")
    assert grad.size == n_trainable(model) > n_field
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0.0
    # the gate freezes what it does not open
    assert n_trainable(model.gated(True)) == n_field
    assert n_trainable(model.gated(False, decoder=True)) == n_trainable(phi)
    with pytest.raises(ValueError, match="physics"):
        LearnedROMSpace(model, 1, ("physics",))
    with pytest.raises(ValueError, match="no encoder"):
        rom.learned(field, DT).gated(True, encoder=True)


def test_refusals(heat):
    rom = heat.rom
    step = LearnedReducedFlow(_mlp(R + P), R, P)
    with pytest.raises(ValueError, match="flow_cls=None"):
        rom.learned(step, DT, Rk4Flow)
    model = rom.learned(step, DT)
    with pytest.raises(ValueError, match="derivative"):
        LearnedROMSpace(model, 1, ("derivative",))
    with pytest.raises(ValueError, match="CollocatedResidual"):
        LearnedROMSpace(model, 1, ("physics",))
    with pytest.raises(ValueError, match="pick among"):
        learned_rom_data(model, heat.snaps, 1, ("energy",))
    with pytest.raises(ValueError, match="spacing"):
        learned_rom_data(rom.learned(step, 2 * DT), heat.snaps, 1)
    with pytest.raises(ValueError, match="CollocatedResidual"):
        rom.reduced_residual(test="collocation")
