"""The continuous decoder ``D(z, x)`` (phase C1, ``rom/manifold/continuous.py``).

T1 ``decode_at`` = rows of ``decode``; T2 tangent vs finite differences; T3 a
decoder linear in ``z`` = the linear ROM (Galerkin, LSPG); T4 first-order
conditions at ``z*``; T5 sampled (ECSW, all entities) vs full decode; T6 no
recompilation; T7 gradient in ``mu``; T8 Dirichlet handling; T9 P3 exact
line; T10 P1 source; T11 P2 tensor; T12 determinism of the training.
"""

import copy

import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction.quadrature import EmpiricalQuadrature
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    CoordinateFeatures,
    dof_coordinates,
)
from scimba_jax.rom.manifold.continuous_encoders import PODCoefficientEncoder
from scimba_jax.rom.manifold.continuous_training import TrainConfig, train_continuous
from scimba_jax.rom.nonlinear import NonlinearROM
from tests.test_jax.helpers import rom_continuous_cases as cc

R = 2


class Case:
    """A problem, POD modes, a modal and a network decoder, held-out mu."""

    def __init__(self, problem, name, n_train, r=R):
        self.problem, self.name = problem, name
        self.train = cc.uniform(name, 0, n_train)
        self.test = cc.uniform(name, 1, 4)
        self.snapshots = problem.snapshots(self.train)
        self.basis = POD(r=r, space=problem.shared).build(self.snapshots)
        self.modes = self.basis.full_modes()
        self.coords = dof_coordinates(problem.shared)
        self.free = problem.free(self.train[0])
        self.inner = self.basis.full_inner_product()
        self.scale = float(np.abs(np.asarray(self.snapshots.values)).max())

    def modal(self, encoder="least_squares"):
        return ContinuousDecoderManifold(
            cc.ModalNetwork(self.modes, self.coords),
            self.coords,
            space=self.problem.shared,
            r=self.modes.shape[1],
            encoder=encoder,
            free=self.free,
        )

    def network(self, key=0, r=R):
        net = MLP(r + 2, 1, [16, 16], activation="tanh", key=scimba.random.key(key))
        return ContinuousDecoderManifold(
            net,
            self.coords,
            space=self.problem.shared,
            r=r,
            encoder="least_squares",
            free=self.free,
            scale=self.scale,
        )

    def perturbed(self, key=0, eps=0.05):
        r = int(self.modes.shape[1])
        mlp = MLP(r + 2, 1, [16], activation="tanh", key=scimba.random.key(key))
        s = float(np.abs(np.asarray(self.modes)).max())
        return ContinuousDecoderManifold(
            cc.PerturbedModalNetwork(self.modes, self.coords, mlp, eps, s),
            self.coords,
            space=self.problem.shared,
            r=r,
            encoder="least_squares",
            free=self.free,
        )

    def build(self, manifold, projection, hyper="none"):
        return NonlinearROM.build(
            self.problem,
            None,
            self.train,
            snapshots=self.snapshots,
            manifold=manifold,
            projection=projection,
            hyper_reduction=hyper,
            n_iterates=0,
        )


@pytest.fixture(scope="module")
def p1():
    return Case(cc.p1(9), "P1", 12)


@pytest.fixture(scope="module")
def p3():
    return Case(cc.p3(0.3), "P3", 6)


def test_t1_decode_at_is_the_rows_of_decode(p1):
    m = p1.network()
    z = scimba.xp.asarray([0.3, -0.7])
    rows = np.array([0, 5, 17, 40])
    full = np.asarray(m.decode(z))
    assert np.array_equal(
        np.asarray(m.phi.at(z, rows)) * np.asarray(p1.free)[rows], full[rows]
    )
    # at() reads |rows| points: its output (and its largest intermediate) is small
    jaxpr = scimba.make_jaxpr(lambda zz: m.phi.at(zz, rows))(z)
    sizes = [v.aval.shape for eq in jaxpr.jaxpr.eqns for v in eq.outvars]
    assert all(p1.coords.shape[0] not in s for s in sizes)


def test_t2_tangent_vs_central_differences(p1):
    m = p1.network(key=3)
    z = scimba.xp.asarray([0.2, 0.4])
    jac = np.asarray(m.tangent(z).matrix())
    h = 1e-6
    for k in range(R):
        e = np.zeros(R)
        e[k] = h
        fd = (np.asarray(m.decode(z + e)) - np.asarray(m.decode(z - e))) / (2 * h)
        assert np.max(np.abs(fd - jac[:, k])) / np.max(np.abs(jac)) < 1e-7


@pytest.mark.parametrize("projection", ["galerkin", "lspg"])
def test_t3_linear_decoder_equals_linear_rom(p3, projection):
    rom = p3.build(p3.modal(), projection)
    assert "O(N)" in rom.report()["online_cost"]
    for mu in p3.test:
        z, report = rom.solve_pure(mu)
        assert bool(report.converged)
        u = np.asarray(rom.field(z, mu).dofs())
        ref = np.asarray(
            cc.linear_reference(p3.problem, p3.modes, mu, projection, p3.inner)
        )
        assert np.linalg.norm(u - ref) / np.linalg.norm(ref) < 1e-10


@pytest.mark.parametrize("projection", ["galerkin", "lspg"])
def test_t4_first_order_condition(p1, projection):
    m = p1.perturbed(key=5)
    rom = p1.build(m, projection)
    mu = p1.test[0]
    z, report = rom.solve_pure(mu, initial="mean")
    lift = p1.problem.lifting(mu)

    def resid(zz):
        return p1.problem.residual(mu, lift + m.decode(zz))

    res = resid(z)
    if projection == "galerkin":  # J^T R, J = d decode / dz
        jac = m.tangent(z).matrix()
        g, g0 = jac.T @ res, jac.T @ resid(0 * z)
    else:  # (dR/dz)^T X^{-1} R, the gradient of ||R||^2_{X^{-1}} / 2
        jac = scimba.jacfwd(resid)(z)
        g = jac.T @ p1.inner.solve(res)
        g0 = jac.T @ p1.inner.solve(resid(0 * z))
    print(projection, bool(report.converged), float(np.linalg.norm(g)))
    assert bool(report.converged)
    assert float(np.linalg.norm(g)) <= 1e-9 * max(1.0, float(np.linalg.norm(g0)))


def test_t5_sampled_vs_full_decode(p1):
    m = p1.perturbed(key=7)
    full = p1.build(m, "galerkin")
    ecsw = p1.build(m, "galerkin", EmpiricalQuadrature(full=True))
    assert "independent of N" in ecsw.report()["online_cost"]
    for mu in p1.test[:2]:
        a = np.asarray(full.solve_pure(mu, initial="mean")[0])
        b = np.asarray(ecsw.solve_pure(mu, initial="mean")[0])
        assert np.max(np.abs(a - b)) < 1e-8


def test_t6_no_recompilation(p1):
    m = p1.perturbed(key=9)
    rom = p1.build(m, "lspg")
    rom.solve_batch(p1.test, initial="mean")

    def again():
        rom.solve_batch(cc.uniform("P1", 7, 4), initial="mean")
        rom.manifold = copy.copy(m).with_network(
            scimba.tree_util.tree_map(lambda w: 1.01 * w, m.network)
        )
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(cc.uniform("P1", 8, 4), initial="mean")

    assert scimba.count_compilations(again, match="_solve") == 0


def test_t7_gradient_in_mu(p3):
    rom = p3.build(p3.modal(), "galerkin")

    def output(mu):
        z, _ = rom.solve_pure(mu)
        return scimba.xp.sum(rom.field(z, mu).dofs() ** 2)

    mu = p3.test[0]
    grad = float(scimba.grad(output)(mu)[0])
    h = 1e-5
    fd = (float(output(mu + h)) - float(output(mu - h))) / (2 * h)
    assert abs(grad - fd) / abs(fd) < 1e-6


def test_t8_dirichlet(p1, p3):
    z = scimba.xp.asarray([0.5, -0.3])
    u = np.asarray(p1.network().decode(z))
    assert np.all(u[np.asarray(p1.free) == 0] == 0.0)
    rom = p3.build(p3.modal(), "galerkin")
    mu = p3.test[0]
    field = np.asarray(rom.field(rom.solve_pure(mu)[0], mu).dofs())
    outer = np.asarray(p3.problem.shared.boundary_dofs("outer"))
    g_e = 1.0 - np.log(float(mu[0])) / np.log(4.0)
    assert np.max(np.abs(field[outer] - g_e)) < 1e-14


def test_t9_p3_exact_line(p3):
    """Linear ROM r = 2 (the modal decoder) reproduces the FOM on 10 held-out mu."""
    rom = p3.build(p3.modal(), "galerkin")
    mus = cc.uniform("P3", 11, 10)
    fom, _ = p3.problem.solve_batch(mus)
    for mu, ref in zip(mus, np.asarray(fom)):
        u = np.asarray(rom.field(rom.solve_pure(mu)[0], mu).dofs())
        gap = float(p3.inner.norm(scimba.xp.asarray(u - ref)))
        assert gap / float(p3.inner.norm(scimba.xp.asarray(ref))) < 1e-10


def test_t10_p1_source_is_minus_laplacian():
    rng = np.random.default_rng(0)
    for _ in range(5):
        mu = scimba.xp.asarray(rng.uniform(-0.5, 0.5, 2))
        x = scimba.xp.asarray(rng.uniform(-np.pi / 2, np.pi / 2, 2))
        hess = scimba.hessian(lambda p: cc.p1_exact_np(p[0], p[1], mu))(x)
        assert abs(float(-np.trace(hess) - cc.P1Source(mu)(x))) < 1e-10


def test_t11_p2_tensor_spd():
    """SPD on the closed square minus the corner (0, 0), where det = eps |x|^4 = 0."""
    grid = np.linspace(0.0, 1.0, 21)
    for mu in cc.P2_TEST:
        d = cc.P2Diffusion(mu)
        for a in grid:
            for b in grid:
                if a == 0.0 and b == 0.0:
                    continue
                mat = np.asarray(d(scimba.xp.asarray([a, b])))
                assert np.allclose(mat, mat.T)
                assert np.linalg.eigvalsh(mat).min() > 0.0


def test_t12_training_is_deterministic(p1):
    values = np.asarray(p1.snapshots.values).T
    proj = p1.basis.inner_product.apply(p1.basis.modes).T

    def run():
        m = p1.network(key=11)
        enc = PODCoefficientEncoder(proj, R, key=scimba.random.key(12))
        out = train_continuous(
            m,
            enc,
            values,
            values[:3],
            np.zeros((12, R)),
            np.zeros((3, R)),
            TrainConfig(steps=10, batch=4, points=20, eval_every=5, seed=3),
        )
        return scimba.tree_util.tree_leaves(out["last"])

    for a, b in zip(run(), run()):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_coordinate_features_mesh_free(p1):
    phi = CoordinateFeatures(p1.network().network, p1.coords, R)
    z = scimba.xp.asarray([0.1, 0.2])
    assert np.allclose(np.asarray(phi.evaluate(z, p1.coords)), np.asarray(phi(z)))
