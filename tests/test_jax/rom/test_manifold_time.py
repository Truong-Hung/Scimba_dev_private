"""Time models on a nonlinear trial manifold, phase M4 (``rom/manifold/time.py``).

1. A disguised linear manifold (``B = Phi``, ``phi(z) = A z`` an identity-activation
   MLP, encoder ``A^-1 Phi^T X``) is the POD ROM on every path: the Galerkin field
   in explicit and implicit flows, ``ReducedTimeScheme`` Galerkin / LSPG (also in
   a residual metric) / collocation, implicit Euler and BDF2, route B (an
   autoencoder without modes, collocation).
2. The full decode is the unreduced Galerkin model (field and implicit step).
3. The quadratic closure against POD at equal ``r`` on Burgers (no training);
   a gradient flow on the closure manifold (Allen-Cahn).
4. Initial states, outputs, the physics rows of a learned model, refusals.
5. Acceptance: no recompilation for a new mu, dt, t0, z0, weights or
   hyper-reduction values; ``vmap`` = loop; no intermediate of the FOM size in
   an online step; the online cost does not depend on N.

Measured numbers are printed (``pytest -s``).
"""

import copy

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.ode_approx.basic_discrete_ode_nets import ImplicitEulerFlow, Rk4Flow
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.hyperreduction import (
    CollocatedResidual,
    CollocationSample,
    EmpiricalQuadrature,
    GappyPOD,
    GivenPoints,
    ResidualDEIM,
)
from scimba_jax.rom.learned_dynamics import LearnedReducedField
from scimba_jax.rom.manifold import (
    FeatureManifold,
    PODClosureManifold,
    SampledManifold,
)
from scimba_jax.rom.manifold.networks import ClosureDecoder
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.rom.time_snapshots import TimeSnapshots, extend
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from tests.test_jax.helpers import rom_feature_cases as fc
from tests.test_jax.helpers import rom_structure_cases as sc
from tests.test_jax.helpers import rom_time_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)

LOW, HIGH = [0.5, 0.02], [1.5, 0.08]
DT, STEPS, R = 0.002, 40, 4


def _linear_net(a, key=0):
    """``z -> a z``: an identity-activation MLP with its weights set."""
    r = int(a.shape[0])
    net = MLP(int(a.shape[1]), r, [r], activation="id", key=scimba.random.key(key))
    net.layers[0].weight = a
    net.layers[0].bias = scimba.xp.zeros(r)
    net.layers[1].weight = scimba.xp.eye(r)
    net.layers[1].bias = scimba.xp.zeros(r)
    return net


class Burgers:
    """Burgers 1D: training and test FOM trajectories, a POD of ``R`` modes."""

    def __init__(self, n_cells=36, steps=STEPS):
        self.problem = cases.burgers(n_cells)
        self.train = TimeSnapshots.compute(
            self.problem,
            cases.uniform(0, LOW, HIGH, 6),
            0.0,
            DT,
            steps,
            flow=ImplicitEulerFlow,
        )
        self.mus = cases.uniform(1, LOW, HIGH, 3)
        self.basis = TimePOD(r=R, space=self.train.spaces[0]).build(self.train)
        rng = np.random.default_rng(3)
        self.a = scimba.xp.asarray(np.eye(R) + 0.3 * rng.standard_normal((R, R)))

    def disguised(self):
        """``B = Phi``, ``phi(z) = A z``, encoder ``A^-1 Phi^T X``."""
        return FeatureManifold(
            _linear_net(self.a),
            self.basis,
            r=R,
            encoder=_linear_net(scimba.xp.linalg.inv(self.a), 1),
        )

    def nonlinear(self, w=0.5, key=0):
        """``B = Phi``, ``phi(z) = tanh(w z) / w`` (a POD + MLP manifold)."""
        net = fc.near_identity_decoder(R, scimba.xp.eye(R), w, key)
        return FeatureManifold(net, self.basis, r=R)

    def build(self, hyper, manifold=None, projection="galerkin", **kw):
        basis = self.basis if manifold is None else None
        return ReducedModel.build(
            self.problem,
            basis,
            self.train,
            manifold=manifold,
            hyper_reduction=hyper,
            projection=projection,
            time_stride=2,
            **kw,
        )

    def gap(self, rom_a, z_a, rom_b, z_b):
        """The largest decoded gap, relative to the largest decoded value."""
        a = np.asarray(rom_a.decode_states(z_a, self.mus))
        b = np.asarray(rom_b.decode_states(z_b, self.mus))
        return float(np.abs(a - b).max() / np.abs(a).max())


@pytest.fixture(scope="module")
def burgers():
    return Burgers()


# ----------------------------------------------------------------------
# 1. The disguised linear manifold is the POD ROM
# ----------------------------------------------------------------------

HYPERS = {
    "deim_galerkin": (lambda: ResidualDEIM(m=8), "galerkin", {}),
    "deim_lspg": (lambda: ResidualDEIM(m=8, n_points=12), "lspg", {}),
    "deim_lspg_metric": (lambda: ResidualDEIM(m=8, n_points=12), "lspg", "metric"),
    "collocation": (lambda: CollocatedResidual(n_points=10), "lspg", {}),
}


def test_disguised_linear_with_the_pod_ecsw_is_the_pod_rom(burgers):
    """The ECSW of the POD in the manifold field: the algebra alone (the tangent
    route fits its own weights: measured 8.9e-7 from the POD ones here)."""
    pod = burgers.build(EmpiricalQuadrature(n_entities=12))
    man = burgers.build(EmpiricalQuadrature(n_entities=12), burgers.disguised())
    field = copy.copy(man.field)
    field.hyper_reduction = pod.field.hyper_reduction
    swapped = copy.copy(man)
    swapped.field = field
    gaps = []
    for flow in (Rk4Flow, ImplicitEulerFlow):
        za = pod.trajectories(pod.flow(flow, DT), burgers.mus, 0.0, DT, 20)
        zb = swapped.trajectories(swapped.flow(flow, DT), burgers.mus, 0.0, DT, 20)
        gaps.append(burgers.gap(pod, za, swapped, zb))
    za = ReducedTimeScheme(pod, DT, n_iter=2, scheme="bdf2")
    zb = ReducedTimeScheme(swapped, DT, n_iter=2, scheme="bdf2")
    gaps.append(
        burgers.gap(
            pod,
            za.trajectories(burgers.mus, 0.0, 20),
            swapped,
            zb.trajectories(burgers.mus, 0.0, 20),
        )
    )
    zc = man.trajectories(man.flow(Rk4Flow, DT), burgers.mus, 0.0, DT, 20)
    za = pod.trajectories(pod.flow(Rk4Flow, DT), burgers.mus, 0.0, DT, 20)
    own = burgers.gap(pod, za, man, zc)
    print(f"ECSW swapped: {max(gaps):.1e}; own tangent-route fit vs POD {own:.1e}")
    assert max(gaps) < 1e-12
    assert own < 1e-5  # measured 8.9e-7 (the two ECSW fits differ)


def test_ecsw_tangent_assembly_is_the_feature_assembly_pulled_back(burgers):
    """``galerkin_tangent`` (each entity on its columns ``Q_e^T T``) against
    ``galerkin`` in the features then ``T^T K T``: the system and the Newton
    trajectories (Galerkin implicit Euler and BDF2)."""
    rom = burgers.build(EmpiricalQuadrature(n_entities=12), burgers.nonlinear())
    hyper = rom.field.hyper_reduction
    assert hyper.tangent_maps is not None
    columns = hyper.tangent_maps[0][0]
    assert int(columns.shape[0]) == R and int(columns.shape[1]) < 2 * R * 12
    plain = copy.copy(hyper)
    plain.tangent_maps = None
    field = rom.field
    gaps = []
    for k, mu in enumerate(burgers.mus):
        z = rom.initial(mu) * (1.0 + 0.1 * k)
        c, tj = field.features_and_tangent(z)
        p = extend(mu, scimba.xp.asarray([0.01]))
        r1, k1 = hyper.galerkin_tangent(field.problem, p, c, tj)
        r0, k0 = plain.galerkin(field.problem, p, c)
        gaps.append(float(np.abs(r1 - r0).max() / np.abs(r0).max()))
        gaps.append(float(np.abs(k1 - tj.T @ k0 @ tj).max() / np.abs(k1).max()))
    swapped = copy.copy(rom)
    swapped.field = copy.copy(field)
    swapped.field.hyper_reduction = plain
    for scheme in ("implicit_euler", "bdf2"):
        a = ReducedTimeScheme(rom, DT, n_iter=2, scheme=scheme)
        b = ReducedTimeScheme(swapped, DT, n_iter=2, scheme=scheme)
        gaps.append(
            burgers.gap(
                rom,
                a.trajectories(burgers.mus, 0.0, 20),
                rom,
                b.trajectories(burgers.mus, 0.0, 20),
            )
        )
    print(f"tangent vs feature assembly (residual, matrix, IE, BDF2): {gaps}")
    assert max(gaps) < 1e-12


def _autoencoder(burgers):
    """Route B: the disguised linear map as a full decoder and encoder (no modes)."""
    phi = burgers.basis.full_modes()
    n = int(phi.shape[0])
    dec = MLP(R, n, [R], activation="id", key=scimba.random.key(4))
    dec.layers[0].weight = burgers.a
    dec.layers[0].bias = scimba.xp.zeros(R)
    dec.layers[1].weight = phi
    dec.layers[1].bias = scimba.xp.zeros(n)
    enc = MLP(n, R, [R], activation="id", key=scimba.random.key(5))
    enc.layers[0].weight = burgers.basis.full_inner_product().apply(phi).T
    enc.layers[0].bias = scimba.xp.zeros(R)
    enc.layers[1].weight = scimba.xp.linalg.inv(burgers.a)
    enc.layers[1].bias = scimba.xp.zeros(R)
    return FeatureManifold(dec, None, space=burgers.train.spaces[0], r=R, encoder=enc)


def test_route_b_collocation_is_the_pod_collocation(burgers):
    """Same QDEIM points (read on the snapshots), ``A = X[P, C]`` on the closure."""
    pod = burgers.build(CollocatedResidual(n_points=10), projection="lspg")
    auto, report = burgers.build(
        CollocatedResidual(n_points=10),
        _autoencoder(burgers),
        "lspg",
        return_report=True,
    )
    gaps = []
    for scheme in ("implicit_euler", "bdf2"):
        za = ReducedTimeScheme(pod, DT, "lspg", 2, scheme)
        zb = ReducedTimeScheme(auto, DT, "lspg", 2, scheme)
        gaps.append(
            burgers.gap(
                pod,
                za.trajectories(burgers.mus, 0.0, 20),
                auto,
                zb.trajectories(burgers.mus, 0.0, 20),
            )
        )
    print(f"route B collocation vs POD: {max(gaps):.1e}; {report['online_cost']}")
    assert max(gaps) < 1e-12
    assert report["online_cost"].startswith("independent of N")


def test_sampled_manifold_in_time_is_the_full_decoder_on_its_sample(burgers):
    """A ``SampledManifold`` (the closure restriction of a full decoder) solved by
    collocation on its own sample: bitwise the full decoder on the same sample."""
    problem = burgers.problem
    full = FeatureManifold(
        fc.near_identity_decoder(R, burgers.basis.modes),
        None,
        space=burgers.train.spaces[0],
        r=R,
        encoder=fc.exact_encoder(burgers.basis),
    )
    # 8th singular value 1.4e-8 s_0, at the method of snapshots' floor (sqrt(eps)):
    # the exact SVD keeps it on every platform (the V100 zeroed it)
    long = TimePOD(r=8, space=burgers.train.spaces[0], method="svd").build(
        burgers.train
    )
    p0 = extend(burgers.train.mus[0], 0.0)
    sample = CollocationSample.from_modes(problem.problem, p0, long, 8)
    closure_encoder = MLP(sample.closure.size, R, [R], activation="id")
    x_phi = burgers.basis.full_inner_product().apply(burgers.basis.modes)
    closure_encoder.layers[0].weight = x_phi.T[:, sample.closure]
    closure_encoder.layers[0].bias = scimba.xp.zeros(R)
    closure_encoder.layers[1].weight = scimba.xp.eye(R)
    closure_encoder.layers[1].bias = scimba.xp.zeros(R)
    sampled = SampledManifold(
        ClosureDecoder(full.phi, sample.closure),
        sample,
        space=burgers.train.spaces[0],
        r=R,
        reconstruction=GappyPOD(long, sample),
        encoder=closure_encoder,
    )
    hyper = CollocatedResidual(points=GivenPoints(sample))
    a = burgers.build(hyper, full, "lspg")
    b, report = burgers.build(hyper, sampled, "lspg", return_report=True)
    z0 = a.initial_batch(burgers.mus)
    za = ReducedTimeScheme(a, DT, "lspg", 2).trajectories(burgers.mus, 0, 20, z0=z0)
    zb = ReducedTimeScheme(b, DT, "lspg", 2).trajectories(burgers.mus, 0, 20, z0=z0)
    print(f"sampled vs full decoder in time: {np.abs(np.asarray(za - zb)).max():.1e}")
    # up to the summation order (GPU reductions differ; V100: 4.3e-17)
    np.testing.assert_allclose(np.asarray(za), np.asarray(zb), rtol=1e-12, atol=1e-14)
    assert report["decode"].startswith("approximate")


# ----------------------------------------------------------------------
# 2. The full decode is the unreduced Galerkin model
# ----------------------------------------------------------------------


class Unreduced(ScimbaPytree):
    """``z' = -(Phi^T X Phi)^-1 Phi^T R(lifting + Phi z)`` with the FOM residual."""

    def __init__(self, problem, phi, mass):
        self.problem, self.phi, self.mass = problem, phi, mass

    def residual(self, t, z, mu):
        p = extend(mu, t)
        u = self.problem.lifting(p) + self.phi @ z
        return self.phi.T @ self.problem.residual(p, u)

    def __call__(self, t, z, mu):
        return -scimba.xp.linalg.solve(self.mass, self.residual(t, z, mu))


def test_full_decode_is_the_unreduced_galerkin_model(burgers):
    ref = burgers.build("auto")
    full, report = burgers.build("none", burgers.disguised(), return_report=True)
    phi = burgers.basis.full_modes()
    mass = phi.T @ burgers.basis.full_inner_product().apply(phi)
    oracle = Unreduced(ref.field.problem, phi, mass)
    flow = Rk4Flow(
        dim=R,
        vector_field=oracle,
        dt=scimba.xp.asarray(DT),
        time_dependent=True,
        params_dim=2,
        state_var="z",
    )
    za = ref.trajectories(flow, burgers.mus, 0.0, DT, 20)
    zb = full.trajectories(full.flow(Rk4Flow, DT), burgers.mus, 0.0, DT, 20)
    field_gap = burgers.gap(ref, za, full, zb)

    # one implicit Euler step, 2 exact Newton iterations, against the oracle's
    mu, t = burgers.mus[0], scimba.xp.asarray([0.0])
    a0 = ref.initial(mu)

    def oracle_step(a_n):
        a = a_n
        for _ in range(2):
            f = lambda x: mass @ (x - a_n) / DT + oracle.residual(t + DT, x, mu)  # noqa: E731
            a = a - scimba.xp.linalg.solve(scimba.jacfwd(f)(a), f(a))
        return a

    step = ReducedTimeScheme(full, DT, "galerkin", 2)
    z1 = step(t, full.initial(mu), mu)
    u_ref = np.asarray(ref.decode_dofs(oracle_step(a0), mu))
    u_man = np.asarray(full.decode_dofs(z1, mu))
    step_gap = np.abs(u_ref - u_man).max() / np.abs(u_ref).max()
    print(f"full decode: field {field_gap:.1e}, implicit step {step_gap:.1e}")
    assert field_gap < 1e-12 and step_gap < 1e-12
    assert report["online_cost"].startswith("O(N)")
    lspg = ReducedTimeScheme(full, DT, "lspg", 2, "bdf2")
    assert np.all(np.isfinite(np.asarray(lspg.trajectories(burgers.mus, 0.0, 5))))


# ----------------------------------------------------------------------
# 3. Quadratic closure against POD; a gradient flow on a manifold
# ----------------------------------------------------------------------


def test_quadratic_closure_beats_pod_at_equal_r():
    case = Burgers(32, 100)
    fom = TimeSnapshots.compute(
        case.problem, case.mus, 0.0, DT, 100, flow=ImplicitEulerFlow
    )
    ref = np.asarray(fom.full())

    def error(rom, z):
        u = np.asarray(rom.decode_states(z, case.mus))
        num = np.linalg.norm(u - ref, axis=(1, 2))
        return float(np.max(num / np.linalg.norm(ref, axis=(1, 2))))

    big = TimePOD(r=R + 10, space=case.train.spaces[0]).build(case.train)
    closure = PODClosureManifold.fit(big, R, case.train.to_snapshots("time_parameter"))
    out = {}
    for name, rom in (
        ("pod", case.build("ecsw")),
        ("quadratic", case.build("ecsw", closure)),
    ):
        flow = rom.flow(ImplicitEulerFlow, DT, newton_iter=3)
        z = rom.trajectories(flow, case.mus, 0.0, DT, 100)
        zs = ReducedTimeScheme(rom, DT, "galerkin", 3).trajectories(case.mus, 0.0, 100)
        out[name] = (error(rom, z), error(rom, zs))
    print(f"r={R}: POD (flow, scheme) {out['pod']}, quadratic {out['quadratic']}")
    # measured 6.3e-4 (POD) and 2.5e-4 (quadratic), both paths
    for k in range(2):
        assert out["quadratic"][k] < 0.6 * out["pod"][k]


def test_gradient_flow_on_a_closure_manifold():
    """The structured (potential) field of a ``gradient_flow`` ROM on a POD
    closure manifold is the Galerkin field, and the potential defect is zero.
    Four snapshots times 6 steps are enough to fit the closure (no time
    stepping of the ROM here: the energy that never rises along RK4
    trajectories is the benchmark of the same name)."""
    low, high, dt, steps = [0.1, 0.6], [0.3, 1.2], 0.005, 6
    problem = sc.allen_cahn(6)
    train = TimeSnapshots.compute(
        problem, sc.uniform(0, low, high, 2), 0.0, dt, steps, flow=Rk4Flow
    )
    mus = sc.uniform(1, low, high, 1)
    big = TimePOD(r=8, space=train.spaces[0]).build(train)
    closure = PODClosureManifold.fit(big, 3, train.to_snapshots("time_parameter"))
    rom, report = ReducedModel.build(
        problem,
        None,
        train,
        manifold=closure,
        structure="gradient_flow",
        time_stride=2,
        return_report=True,
    )
    space = rom.vector_field_space()
    field = space.create_variables()[0]
    z = scimba.xp.asarray([0.3, -0.2, 0.1])
    t = scimba.xp.asarray([0.01])
    structured = np.asarray(field(space, t, z, mus[0]))
    galerkin = np.asarray(rom.field(t, z, mus[0]))
    assert np.abs(galerkin).max() > 1e-3
    gap = np.abs(structured - galerkin).max() / np.abs(galerkin).max()
    assert gap < 1e-12 and report["potential_defect"] < 1e-12


# ----------------------------------------------------------------------
# 4. Initial states, outputs, physics rows, refusals
# ----------------------------------------------------------------------


def test_initial_states(burgers):
    pod = burgers.build("ecsw")
    closure = PODClosureManifold.fit(
        TimePOD(r=R + 6, space=burgers.train.spaces[0]).build(burgers.train),
        R,
        burgers.train.to_snapshots("time_parameter"),
    )
    man = burgers.build("ecsw", closure)
    mus = burgers.mus
    # a basis: "project" is the encoding, the default is unchanged
    z0 = np.asarray(pod.initial_batch(mus))
    assert np.array_equal(z0, np.asarray(pod.initial_batch(mus, "project")))
    # the manifold: the projection is closer than the encoding
    x = burgers.basis.full_inner_product()
    errors = {}
    for how in ("encode", "project"):
        z = man.initial_batch(mus, how)
        errors[how] = max(
            float(x.norm(man.decode_dofs(z[i], mus[i]) - man.initial_dofs(mus[i])))
            for i in range(mus.shape[0])
        )
    print(
        f"initial: ||u(z0) - u0||_X encode {errors['encode']:.2e}, "
        f"project {errors['project']:.2e}"
    )
    assert errors["project"] < errors["encode"]
    # arrays and functions of mu
    z = man.initial_batch(mus)
    assert np.array_equal(np.asarray(man.initial_batch(mus, z[0])[1]), np.asarray(z[0]))
    assert np.array_equal(np.asarray(man.initial_batch(mus, z)), np.asarray(z))
    via_fn = man.initial_batch(mus, lambda mu: 2.0 * mu[:1] * scimba.xp.ones(R))
    assert np.allclose(np.asarray(via_fn[:, 0]), 2.0 * np.asarray(mus[:, 0]))
    out = man.trajectories(man.flow(Rk4Flow, DT), mus, 0.0, DT, 3, initial="project")
    assert np.array_equal(
        np.asarray(out[:, 0]), np.asarray(man.initial_batch(mus, "project"))
    )
    with pytest.raises(ValueError, match="initial="):
        man.initial(mus[0], initial="mean")


def test_outputs_go_through_the_manifold(burgers):
    closure = PODClosureManifold.fit(
        TimePOD(r=R + 6, space=burgers.train.spaces[0]).build(burgers.train),
        R,
        burgers.train.to_snapshots("time_parameter"),
    )
    man = burgers.build("ecsw", closure)
    z = man.trajectories(man.flow(Rk4Flow, DT), burgers.mus, 0.0, DT, 5)
    states = np.asarray(man.decode_states(z, burgers.mus))
    one = np.asarray(man.decode_states(z[1], burgers.mus[1]))
    ref = np.asarray(man.decode_dofs(z[1, 3], burgers.mus[1]))
    lifting = man.field.problem.lifting(extend(burgers.mus[1], 0.0))
    direct = np.asarray(lifting + closure.decode(z[1, 3]))
    field = man.decode(z[1, 3], burgers.mus[1])
    assert np.abs(states[1, 3] - ref).max() < 1e-14
    assert np.abs(one[3] - ref).max() < 1e-14
    assert np.abs(ref - direct).max() < 1e-14
    assert field.basis is closure
    assert man.n_reduced == R and man.manifold is closure
    encoded = np.asarray(
        man.encode(man.decode_dofs(z[1, 3], burgers.mus[1]), burgers.mus[1])
    )
    assert (
        np.abs(encoded - np.asarray(closure.encode(closure.decode(z[1, 3])))).max()
        < 1e-13
    )


def test_physics_rows_on_a_manifold_are_the_sampled_fom_residual(burgers):
    """Loss 3 of T3 on manifold coders: ``S_P^T (X (u_i - u_{i-1}) / dt + R(u_i))``."""
    man = burgers.build(CollocatedResidual(n_points=10), burgers.nonlinear(), "lspg")
    model = man.learned(LearnedReducedField(MLP(R + 2, R, [8]), R, 2), DT)
    mu, t0 = burgers.mus[1], scimba.xp.asarray([0.0])
    z0 = man.initial(mu)
    states = model.rollout(t0, z0, mu, 3)
    rows = np.asarray(model.physics_rows(t0, z0, states, mu))
    hyper = man.field.hyper_reduction
    idx = np.asarray(hyper.indices)
    x = burgers.basis.full_inner_product()
    problem = burgers.problem
    ref, before = [], man.decode_dofs(z0, mu)
    for i in range(3):
        u = man.decode_dofs(states[i], mu)
        r_full = problem.residual(mu, DT * (i + 1), u)
        ref.append(np.asarray(x.apply(u - before) / DT + r_full)[idx])
        before = u
    ref = np.stack(ref)
    gap = np.abs(rows - ref).max() / np.abs(ref).max()
    level1 = man.reduced_residual(test="collocation")
    value = np.asarray(level1(man, t0, states[0], mu))
    full = np.asarray(problem.residual(mu, 0.0, man.decode_dofs(states[0], mu)))[idx]
    gap1 = np.abs(value - full).max() / np.abs(full).max()
    print(f"manifold physics rows vs FOM {gap:.1e}, level-1 {gap1:.1e}")
    assert gap < 1e-12 and gap1 < 1e-12


def test_refusals(burgers):
    closure = burgers.nonlinear()
    for structure, word in (
        ("hamiltonian", "SymplecticPOD"),
        ("noncanonical", "theta="),
        ("semilinear", "structure='generic'"),
    ):
        with pytest.raises(ValueError, match=word):
            burgers.build("ecsw", closure, structure=structure)
    with pytest.raises(ValueError, match="CollocatedResidual"):
        burgers.build("ecsw", _autoencoder(burgers))
    man = burgers.build("ecsw", closure)
    with pytest.raises(ValueError, match="after M4"):
        ReducedTimeScheme(
            man, DT, closure=LearnedReducedField(MLP(R + 2, R, [4]), R, 2)
        )
    with pytest.raises(ValueError, match="lspg"):
        ReducedTimeScheme(man, DT, "lspg")
    with pytest.raises(ValueError, match="no constant reduced operator"):
        man.reduced_operator(burgers.mus[0])


# ----------------------------------------------------------------------
# 5. Acceptance: compilations, vmap, sizes, cost
# ----------------------------------------------------------------------


def _with_weights(rom, manifold):
    out = copy.copy(rom)
    out.manifold = manifold
    return out


def _with_hyper_values(rom):
    out = copy.copy(rom)
    field = copy.copy(rom.field)
    hyper = copy.copy(field.hyper_reduction)
    hyper.weights = tuple(w * 1.1 for w in hyper.weights)
    field.hyper_reduction = hyper
    out.field = field
    return out


def test_no_recompilation_for_new_values(burgers):
    rom = burgers.build(EmpiricalQuadrature(n_entities=12), burgers.nonlinear())
    other = _with_weights(rom, burgers.nonlinear(0.7, 3))
    hyper = _with_hyper_values(rom)
    mus = burgers.mus
    z0 = rom.initial_batch(mus)
    count = scimba.count_compilations

    def flow_run(model, dt=DT, t0=0.0, mus=mus, z0=z0):
        z = model.trajectories(model.flow(Rk4Flow, dt), mus, t0, dt, 10, z0=z0)
        scimba.block_until_ready(z)

    def scheme_run(model, dt=DT, t0=0.0, mus=mus, z0=z0, projection="galerkin"):
        step = ReducedTimeScheme(model, dt, projection, 2, "bdf2")
        scimba.block_until_ready(step.trajectories(mus, t0, 10, z0=z0))

    new_mus, new_z0 = mus * 1.01, z0 * 1.01
    counts = {}
    for name, run in (("flow", flow_run), ("scheme", scheme_run)):
        first = count(lambda run=run: run(rom))
        counts[name] = (
            first,
            count(lambda run=run: run(rom, mus=new_mus)),
            count(lambda run=run: run(rom, dt=0.0015)),
            count(lambda run=run: run(rom, t0=0.1)),
            count(lambda run=run: run(rom, z0=new_z0)),
            count(lambda run=run: run(other)),
            count(lambda run=run: run(hyper)),
        )
    scimba.block_until_ready(rom.initial_batch(new_mus, "project"))
    traj = new_z0[:, None]
    scimba.block_until_ready(rom.decode_states(traj, mus))
    new_traj = traj * 1.01
    outputs = (
        count(lambda: scimba.block_until_ready(rom.initial_batch(mus))),
        count(lambda: scimba.block_until_ready(other.initial_batch(mus, "project"))),
        count(lambda: scimba.block_until_ready(other.decode_states(new_traj, new_mus))),
    )
    print(
        f"compilations (first, mu, dt, t0, z0, weights, hyper) {counts}; "
        f"initial / project / decode_states again {outputs}"
    )
    for first, *again in counts.values():
        # same-run invariant only: the first run's count depends on the worker's
        # persistent cache and test order (3 on the CI once, 1 locally)
        assert first >= 1 and again == [0] * 6
    assert outputs == (0, 0, 0)


def test_vmap_equals_the_loop(burgers):
    rom = burgers.build(EmpiricalQuadrature(n_entities=12), burgers.nonlinear())
    col = burgers.build(CollocatedResidual(n_points=10), burgers.nonlinear(), "lspg")
    mus = cases.uniform(7, LOW, HIGH, 6)
    runs = {
        "rk4": lambda m: rom.trajectories(rom.flow(Rk4Flow, DT), m, 0.0, DT, 20),
        "galerkin": lambda m: ReducedTimeScheme(rom, DT, n_iter=2).trajectories(
            m, 0.0, 20
        ),
        "collocation": lambda m: ReducedTimeScheme(col, DT, "lspg", 2).trajectories(
            m, 0.0, 20
        ),
    }
    gaps = {}
    for name, run in runs.items():
        batch = np.asarray(run(mus))
        loop = np.stack([np.asarray(run(mus[i : i + 1]))[0] for i in range(6)])
        gaps[name] = float(np.abs(batch - loop).max() / np.abs(batch).max())
    print(f"vmap vs loop {gaps}")
    assert max(gaps.values()) < 1e-12


def test_online_step_has_no_array_of_the_full_size(burgers):
    """N = 37 (36 cells): one field evaluation and one implicit step, route A."""
    n_dofs = int(burgers.train.states.shape[-1])
    assert n_dofs == 37
    rom = burgers.build(EmpiricalQuadrature(n_entities=12), burgers.nonlinear())
    col = burgers.build(CollocatedResidual(n_points=10), burgers.nonlinear(), "lspg")
    z = rom.initial(burgers.mus[0])
    t = scimba.xp.asarray([0.0])
    mu = burgers.mus[0]
    dims = [
        sc.intermediate_dims(lambda f, tt, zz, m: f(tt, zz, m), rom.field, t, z, mu),
        sc.intermediate_dims(
            lambda s, tt, zz, m: s(tt, zz, m), ReducedTimeScheme(rom, DT), t, z, mu
        ),
        sc.intermediate_dims(
            lambda s, tt, zz, m: s(tt, zz, m),
            ReducedTimeScheme(col, DT, "lspg", 1, "bdf2"),
            t,
            (z, z),
            mu,
        ),
    ]
    assert all(n_dofs not in d for d in dims)
