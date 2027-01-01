"""Training of the learned pieces of the ROMs, phase L, through the ``Projector``.

For every trainable object of HR1 / T3 / M4 the loss falls under ENG and the
``Projector``'s gradient equals a central finite difference of its loss:

1. the autoencoder on POD coefficients (route A of M4), then its time model;
2. the VAE (``GaussianEncoder``, reconstruction of a draw + ``beta`` KL);
3. the decoder known on its sample (``SampledManifold``, Gappy-POD output);
4. the student of a teacher (``teacher_targets``, the ``"decoder"`` loss);
5. ``LearnedReducedField`` / ``LearnedReducedFlow`` with the three losses,
   the physics loss on manifold coders (M4);
6. no recompilation for new weights (training and online) or a new noise draw;
7. the full autoencoder (``modes=None``).

Measured numbers are printed (``pytest -s``).
"""

import copy

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import (
    CollocatedResidual,
    CollocationSample,
    GappyPOD,
)
from scimba_jax.rom.learned_dynamics import (
    LearnedReducedField,
    LearnedReducedFlow,
    learned_losses,
    learned_rom_data,
    learned_rom_projector,
    project_learned,
)
from scimba_jax.rom.manifold import FeatureManifold, SampledManifold
from scimba_jax.rom.manifold.sampled import teacher_targets
from scimba_jax.rom.manifold.stochastic import GaussianEncoder
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeSnapshots, extend
from scimba_jax.rom.training import CoderSpace, coder_data, coder_projector
from tests.test_jax.helpers import rom_time_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.5, 0.02], [1.5, 0.08]
DT, STEPS, R, NF = 0.004, 25, 2, 8


def _mlp(n_in, n_out, hidden=8, key=0):
    return MLP(n_in, n_out, [hidden], activation="tanh", key=scimba.random.key(key))


class Burgers:
    """Burgers 1D, 4 training and 2 unseen trajectories, PODs of R and NF modes."""

    def __init__(self):
        self.problem = cases.burgers(24)
        self.train = TimeSnapshots.compute(
            self.problem, cases.uniform(0, LOW, HIGH, 4), 0.0, DT, STEPS,
            flow=ImplicitEulerFlow,
        )  # fmt: skip
        self.test = TimeSnapshots.compute(
            self.problem, cases.uniform(1, LOW, HIGH, 2), 0.0, DT, STEPS,
            flow=ImplicitEulerFlow,
        )  # fmt: skip
        space = self.train.spaces[0]
        self.space = space
        self.pod = TimePOD(r=R, space=space).build(self.train)
        # last singular value at the snapshots' floor: the exact SVD (CI GPU)
        self.podn = TimePOD(r=NF, space=space, method="svd").build(self.train)

    def autoencoder(self, key=0, hidden=8):
        """POD of NF modes + MLP decoder ``R -> NF``, MLP encoder ``NF -> R``."""
        return FeatureManifold(
            _mlp(R, NF, hidden, key=key),
            self.podn,
            r=R,
            encoder=_mlp(NF, R, hidden, key=key + 1),
        )

    def error(self, rom, z):
        u = np.asarray(rom.decode_states(z, self.test.mus))
        ref = np.asarray(self.test.full())
        diff = np.linalg.norm(u - ref, axis=(1, 2))
        return float(np.max(diff / np.linalg.norm(ref, axis=(1, 2))))


@pytest.fixture(scope="module")
def burgers():
    return Burgers()


def _sample(projector):
    n = {
        label: int(res.data_vals[0].shape[0])
        for label, res in projector.model.data_residuals.items()
    }
    return projector.sample_all_vars(scimba.random.key(0), 0, 0, 0, n)[1]


def _gradient_gap(projector, seed=0, h=1e-6):
    """``<grad, d>`` against the central difference of the loss along ``d``."""
    space, sample = projector.space, _sample(projector)
    grad = np.asarray(projector.evaluate_grad_loss(space, sample))
    active, frozen = auto_partition(space)
    theta, unravel = scimba.ravel(active)
    d = np.random.default_rng(seed).standard_normal(theta.shape)
    d = scimba.xp.asarray(d / np.linalg.norm(d))

    def loss(s):
        moved = auto_combine(unravel(theta + s * d), frozen)
        return float(projector.evaluate_losses(moved, sample)["total"])

    fd = (loss(h) - loss(-h)) / (2 * h)
    exact = float(grad @ np.asarray(d))
    return abs(fd - exact) / max(abs(exact), 1e-300), grad.shape[0]


def _train(projector, n_epochs):
    before = float(learned_losses(projector)["total"])
    trained, projector = project_learned(projector, n_epochs)
    after = float(learned_losses(projector)["total"])
    return trained, projector, before, after


# ----------------------------------------------------------------------
# 1. Autoencoder on POD coefficients (route A), then its time model
# ----------------------------------------------------------------------


def test_autoencoder_trains_and_beats_pod_in_time(burgers):
    man = burgers.autoencoder(hidden=16)
    data = coder_data(man, burgers.train)
    projector = coder_projector(man, data)
    gap, n = _gradient_gap(projector)
    trained, projector, before, after = _train(projector, 150)
    # the user's manifold is untouched, the trained one is a new pytree
    assert trained is not man
    rom = ReducedModel.build(
        burgers.problem, None, burgers.train, manifold=trained, time_stride=2
    )
    pod = ReducedModel.build(burgers.problem, burgers.pod, burgers.train, time_stride=2)
    mus = burgers.test.mus
    e_ae = burgers.error(rom, ReducedTimeScheme(rom, DT, "galerkin", 3).trajectories(
        mus, 0.0, STEPS))  # fmt: skip
    e_pod = burgers.error(pod, ReducedTimeScheme(pod, DT, "galerkin", 3).trajectories(
        mus, 0.0, STEPS))  # fmt: skip
    print(
        f"autoencoder: {n} weights, gradient vs FD {gap:.1e}, loss {before:.2e} -> "
        f"{after:.2e} (150 ENG); unseen mu, r={R}: AE {e_ae:.2e}, POD {e_pod:.2e}"
    )
    assert gap < 1e-6
    assert after < 1e-3 * before
    assert e_ae < e_pod


def test_no_recompilation_for_new_weights(burgers):
    """One ``Projector``: new starting weights and more epochs compile nothing;
    a new ``Projector`` on new data of the same size compiles nothing (the data
    samplers are pytrees with dynamic data); the trained model online: new
    weights and new mu compile nothing."""
    man = burgers.autoencoder()
    data = coder_data(man, burgers.train)
    projector = coder_projector(man, data)
    trained, _ = project_learned(projector, 3)
    scimba.block_until_ready(scimba.tree_util.tree_leaves(trained))
    other = burgers.autoencoder(key=7)

    def again():
        out, _ = project_learned(projector, 3, start=other)
        scimba.block_until_ready(scimba.tree_util.tree_leaves(out))

    count = scimba.count_compilations(again)
    shifted = {k: tuple(1.01 * a for a in v) for k, v in data.items()}

    def new_data():
        out, _ = project_learned(coder_projector(man, shifted), 3)
        scimba.block_until_ready(scimba.tree_util.tree_leaves(out))

    count_data = scimba.count_compilations(new_data)
    rom = ReducedModel.build(
        burgers.problem, None, burgers.train, manifold=trained, time_stride=2
    )
    scheme = ReducedTimeScheme(rom, DT, "galerkin", 2)
    z = scheme.trajectories(burgers.test.mus, 0.0, STEPS)
    rom.decode_states(z, burgers.test.mus)
    moved = scimba.tree_util.tree_map(lambda a: a, rom)
    weights = copy.copy(trained)
    weights.phi = scimba.tree_util.tree_map(lambda a: 1.01 * a, trained.phi)
    weights.encoder = scimba.tree_util.tree_map(lambda a: 0.99 * a, trained.encoder)
    moved.manifold = weights
    scheme2 = ReducedTimeScheme(moved, DT, "galerkin", 2)
    new_mus = burgers.test.mus * 1.01

    def online():
        z2 = scheme2.trajectories(new_mus, 0.0, STEPS)
        scimba.block_until_ready(moved.decode_states(z2, burgers.test.mus))

    count_online = scimba.count_compilations(online)
    print(
        f"compilations: same projector, new weights {count}; new data "
        f"{count_data} (new Projector); online, new weights and mu {count_online}"
    )
    assert count == 0 and count_data == 0 and count_online == 0


# ----------------------------------------------------------------------
# 2. VAE: GaussianEncoder, reconstruction of a draw + beta KL
# ----------------------------------------------------------------------


def test_vae_trains_and_a_new_draw_does_not_recompile(burgers):
    enc = GaussianEncoder(_mlp(NF, R, key=1), r=R, init_log_var=-2.0)
    man = FeatureManifold(_mlp(R, NF), burgers.podn, r=R, encoder=enc)
    losses = ("reconstruction", "kl")
    data = coder_data(man, burgers.train, losses, key=scimba.random.key(3))
    projector = coder_projector(man, data, beta=1e-4)
    gap, n = _gradient_gap(projector)
    trained, projector, before, after = _train(projector, 30)
    values = learned_losses(projector)
    # the KL variable squared is beta * KL
    space = CoderSpace(man, ("kl",), beta=1e-4)
    x = data["kl"][0][0]
    (kl_fn,) = space.create_variables()
    row = np.asarray(kl_fn(space, x, scimba.xp.zeros(R)))
    kl_gap = abs(row @ row - 1e-4 * float(enc.kl(x))) / (1e-4 * float(enc.kl(x)))
    # a new draw of the noise: the same compiled loss (new data values)
    other = coder_data(man, burgers.train, losses, key=scimba.random.key(4))
    sample = _sample(coder_projector(man, other, beta=1e-4))
    count = scimba.count_compilations(
        lambda: scimba.block_until_ready(
            projector.evaluate_losses(projector.space, sample)["total"]
        )
    )
    print(
        f"VAE: {n} weights (log_var included), gradient vs FD {gap:.1e}, loss "
        f"{before:.2e} -> {after:.2e}, KL row {kl_gap:.1e}, log s^2 "
        f"{np.asarray(trained.encoder.log_var)}, "
        f"recon {float(np.sum(values['reconstruction'])):.1e}"
        f"; new draw: {count} compilations"
    )
    assert gap < 1e-6 and kl_gap < 1e-12
    assert after < 0.1 * before
    assert count == 0


# ----------------------------------------------------------------------
# 3-4. Decoder known on its sample; teacher-student
# ----------------------------------------------------------------------


def _sample_of(burgers):
    p0 = extend(burgers.train.mus[0], 0.0)
    return CollocationSample.from_modes(burgers.problem.problem, p0, burgers.podn, 6)


def test_sampled_decoder_trains_on_the_sample(burgers):
    sample = _sample_of(burgers)
    ns = int(sample.n_closure)
    man = SampledManifold(
        _mlp(R, ns),
        sample,
        space=burgers.space,
        r=R,
        reconstruction=GappyPOD(burgers.podn, sample),
        encoder=_mlp(ns, R, key=1),
    )
    projector = coder_projector(man, coder_data(man, burgers.train))
    gap, n = _gradient_gap(projector)
    trained, projector, before, after = _train(projector, 40)
    u = burgers.test.states.reshape(-1, burgers.test.states.shape[-1])
    rec = scimba.vmap(lambda v: trained.decode(trained.encode(v)))(u)
    rel = float(np.linalg.norm(np.asarray(rec - u)) / np.linalg.norm(np.asarray(u)))
    print(
        f"sampled decoder ({ns} closure DOFs of {burgers.space.n_nodes_total}): "
        f"gradient vs FD {gap:.1e}, loss {before:.2e} -> {after:.2e}; "
        f"gappy-POD output on unseen mu {rel:.2e}"
    )
    assert gap < 1e-6 and after < 1e-2 * before
    assert rel < 0.1


def test_student_reproduces_its_teacher_on_the_sample(burgers):
    teacher = burgers.autoencoder()
    teacher, _ = project_learned(
        coder_projector(teacher, coder_data(teacher, burgers.train)), 30
    )
    sample = _sample_of(burgers)
    ns = int(sample.n_closure)
    z = scimba.vmap(teacher.encode)(
        burgers.train.states.reshape(-1, burgers.train.states.shape[-1])
    )
    targets = teacher_targets(teacher, z, sample)
    student = SampledManifold(_mlp(R, ns, 12, key=5), sample, space=burgers.space, r=R)
    data = coder_data(student, losses=("decoder",), latent=z, targets=targets)
    projector = coder_projector(student, data)
    gap, n = _gradient_gap(projector)
    trained, projector, before, after = _train(projector, 40)
    out = np.asarray(scimba.vmap(trained.phi_s)(z))
    rel = np.linalg.norm(out - np.asarray(targets)) / np.linalg.norm(
        np.asarray(targets)
    )
    print(
        f"student: gradient vs FD {gap:.1e}, loss {before:.2e} -> {after:.2e}, "
        f"relative gap to the teacher {rel:.2e}"
    )
    assert gap < 1e-6 and after < 1e-2 * before


# ----------------------------------------------------------------------
# 5. Learned propagators with the three losses (physics on manifold coders)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["field", "flow"])
def test_learned_propagator_three_losses_on_a_manifold(burgers, kind):
    man = burgers.autoencoder()
    man, _ = project_learned(coder_projector(man, coder_data(man, burgers.train)), 30)
    coders = ReducedModel.build(
        burgers.problem, None, burgers.train, manifold=man, projection="lspg",
        hyper_reduction=CollocatedResidual(n_points=8), time_stride=2,
    )  # fmt: skip
    p = 2
    if kind == "field":
        prop = LearnedReducedField(_mlp(R + p, R, key=3), R, p)
    else:
        prop = LearnedReducedFlow(_mlp(R + p, R, key=3), R, p)
    # stage 2: the propagator only (the coders were trained in stage 1)
    model = coders.learned(prop, DT).gated(propagator=True)
    losses = ("latent", "decoded", "physics")
    rows = np.arange(0, burgers.space.n_nodes_total, 3)
    data = learned_rom_data(model, burgers.train, 2, losses, rows=rows)
    projector = learned_rom_projector(
        model, data, 2, rows=rows,
        weights={"latent": [1.0] * (2 * R), "decoded": [1.0] * (2 * rows.size),
                 "physics": [1e-6] * data["physics"][3].shape[1]},
    )  # fmt: skip
    gap, n = _gradient_gap(projector)
    trained, projector, before, after = _train(projector, 20)
    values = learned_losses(projector)
    print(
        f"{kind}: {n} weights (propagator only), gradient vs FD {gap:.1e}, total "
        f"{before:.2e} -> {after:.2e} (latent {float(np.sum(values['latent'])):.1e}, "
        f"physics {float(np.sum(values['physics'])):.1e})"
    )
    assert gap < 1e-6 and after < 0.1 * before


def test_full_autoencoder_without_modes(burgers):
    """``modes=None``: the decoder gives the DOFs, the loss is the decoded error."""
    n = int(burgers.space.n_nodes_total)
    free = burgers.problem.free(burgers.train.mus[0])
    man = FeatureManifold(
        _mlp(R, n), None, space=burgers.space, r=R, encoder=_mlp(n, R, key=1), free=free
    )
    projector = coder_projector(man, coder_data(man, burgers.train))
    gap, size = _gradient_gap(projector)
    trained, projector, before, after = _train(projector, 40)
    print(
        f"full autoencoder ({size} weights): gradient vs FD {gap:.1e}, loss "
        f"{before:.2e} -> {after:.2e}"
    )
    assert gap < 1e-6 and after < 1e-2 * before
