"""The continuous decoder ``u = lifting(mu) + free * D(z, x)`` (phase C1).

T1 ``decode_at`` = rows of ``decode``, no ``N``-sized value; T2 tangent vs
central differences; T3 a decoder linear in ``z`` = the linear Galerkin / LSPG
solve; T4 first-order conditions at ``z*``; T5 ECSW(full) on the closure = the
full decode; T6 no recompilation; T7 ``d u / d mu`` vs finite differences; T8
Dirichlet DOFs; T9 the annulus solutions lie on a line; T10 P1's ``f`` =
``-Lap u``; T11 P2's ``D`` is SPD; T12 training is deterministic.

Measured numbers are printed (``pytest -s``).
"""

import copy

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature
from scimba_jax.rom.hyperreduction.operator_eim import l2_product
from scimba_jax.rom.manifold import ClosureDecoder, FullDecode
from scimba_jax.rom.manifold import continuous_problems as cp
from scimba_jax.rom.manifold.centered import CenteredManifold, center_snapshots
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    CoordinateFeatures,
    drop_encoder,
)
from scimba_jax.rom.manifold.continuous_training import (
    TrainingConfig,
    train_continuous_decoder,
)
from scimba_jax.rom.manifold.elliptic import manifold_galerkin_residual
from scimba_jax.rom.manifold.linear import LinearManifold
from scimba_jax.rom.nonlinear import NonlinearROM, _system, decodes_in_full
from scimba_jax.rom.reduced_solve import scheme_residual
from tests.test_jax.helpers import rom_continuous_cases as cc
from tests.test_jax.helpers import rom_structure_cases as sc

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)


@pytest.fixture(scope="module")
def poisson():
    return cc.ContinuousCase("poisson", 2, 24, 4)


@pytest.fixture(scope="module")
def anisotropic():
    return cc.ContinuousCase("anisotropic", 4, 24, 3)


@pytest.fixture(scope="module")
def annulus():
    return cc.ContinuousCase("annulus", 2, 12, 10)


def build(case, manifold, hyper="none", projection="galerkin", **kw):
    return NonlinearROM.build(
        case.problem,
        None,
        case.train,
        manifold=manifold,
        snapshots=case.snapshots,
        hyper_reduction=hyper,
        projection=projection,
        **kw,
    )


def _z(seed, r, scale=0.3):
    return scimba.xp.asarray(np.random.default_rng(seed).normal(size=r)) * scale


def _full_residual(case, mu):
    residual = scheme_residual(case.problem.scheme(mu))
    lifting = case.problem.lifting(mu)
    return residual, lifting


# ----------------------------------------------------------------------
# T1, T2: decode_at and the tangent
# ----------------------------------------------------------------------


def test_t1_decode_at_is_the_rows_of_decode(poisson):
    m = poisson.manifold(key=3)
    z = _z(0, 2)
    rows = np.array([0, 5, 17, poisson.n - 1, 40])
    full = np.asarray(m.decode(z))
    part = np.asarray(m.free[rows] * m.phi.at(z, rows))
    assert np.array_equal(part, full[rows])
    # at() never builds a value of size N: every intermediate is small.
    dims = sc.intermediate_dims(lambda p, x: p.at(x, rows), m.phi, z)
    assert max(dims) < poisson.n, dims
    assert not decodes_in_full(m)
    print(f"T1: decode_at = decode[rows] bitwise; largest intermediate {max(dims)}")


def test_t2_tangent_against_central_differences(anisotropic):
    m = anisotropic.manifold(key=4)
    z = _z(1, 4)
    jac = np.asarray(m.tangent(z).matrix())
    h = 1e-5
    fd = np.stack(
        [
            (np.asarray(m.decode(z + h * e)) - np.asarray(m.decode(z - h * e)))
            / (2 * h)
            for e in np.eye(4)
        ],
        axis=1,
    )
    err = np.abs(jac - fd).max()
    print(f"T2: tangent vs central differences {err:.1e}")
    assert err < 1e-7


# ----------------------------------------------------------------------
# T3, T4: linear equivalence and the first-order conditions
# ----------------------------------------------------------------------


def _linear_reference(case, mu, projection):
    """The POD Galerkin / LSPG (in M^-1) solve of the affine FOM, dense."""
    residual, lifting = _full_residual(case, mu)
    phi = np.asarray(case.basis.modes)
    k = np.asarray(scimba.jacfwd(residual)(lifting))
    r0 = np.asarray(residual(lifting))
    if projection == "galerkin":
        return np.linalg.solve(phi.T @ k @ phi, -phi.T @ r0)
    mass = np.asarray(
        scimba.vmap(l2_product(case.basis.spaces).apply, in_axes=1, out_axes=1)(
            scimba.xp.eye(case.n)
        )
    )
    kp = k @ phi
    w_kp = np.linalg.solve(mass, kp)
    return np.linalg.solve(kp.T @ w_kp, -w_kp.T @ r0)


@pytest.mark.parametrize("projection", ["galerkin", "lspg"])
def test_t3_a_decoder_linear_in_z_is_the_linear_rom(poisson, projection):
    rom = build(poisson, poisson.linear_manifold(), "none", projection)
    z = np.asarray(rom.solve_batch(poisson.test))
    worst = 0.0
    for zi, mu in zip(z, poisson.test):
        ref = _linear_reference(poisson, mu, projection)
        worst = max(worst, np.abs(zi - ref).max() / np.abs(ref).max())
    print(f"T3 {projection}: continuous linear decoder vs linear ROM {worst:.1e}")
    assert worst < 1e-10


@pytest.mark.parametrize("projection", ["galerkin", "lspg"])
def test_t4_first_order_condition_at_the_solution(poisson, projection):
    m = poisson.manifold(key=7, scale=0.3)
    rom = build(poisson, m, "none", projection)
    z, report = rom.solve_batch(poisson.test, return_report=True)
    mass = l2_product(m.spaces)
    worst = 0.0
    for zi, mu in zip(z, poisson.test):
        residual, lifting = _full_residual(poisson, mu)

        def gradient(x, residual=residual, lifting=lifting):
            value = residual(lifting + m.decode(x))
            if projection == "lspg":
                value = mass.solve(value)
            return m.tangent(x).matrix().T @ value

        g_star, g_zero = gradient(zi), gradient(scimba.xp.zeros(2))
        worst = max(worst, float(np.linalg.norm(g_star) / np.linalg.norm(g_zero)))
    print(f"T4 {projection}: |J^T W R(z*)| / |J^T W R(0)| = {worst:.1e}")
    assert bool(np.asarray(report.converged).all())
    assert worst < 1e-8


# ----------------------------------------------------------------------
# T5, T6, T7: hyper-reduction, compilations, gradients
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def sampled(poisson):
    m = poisson.manifold(key=7, scale=0.3)
    full = build(poisson, m, "none")
    ecsw = build(poisson, m, EmpiricalQuadrature(full=True), proxy_rank=8)
    return m, full, ecsw


def test_t5_ecsw_over_every_entity_is_the_full_decode(poisson, sampled):
    m, full, ecsw = sampled
    assert isinstance(ecsw.features, ClosureDecoder)
    assert isinstance(full.hyper_reduction, FullDecode)
    worst = 0.0
    for seed, mu in zip(range(3), poisson.test):
        z = _z(seed + 30, 2)
        residual, lifting = _full_residual(poisson, mu)
        galerkin = manifold_galerkin_residual(residual, m, lifting)
        f, j = _system(ecsw._online(unscaled=True), mu, z)
        worst = max(
            worst,
            float(np.abs(np.asarray(f - galerkin(z))).max()),
            float(np.abs(np.asarray(j - scimba.jacfwd(galerkin)(z))).max()),
        )
    z_s, z_f = (np.asarray(r.solve_batch(poisson.test)) for r in (ecsw, full))
    # The random decoder saturates for one mu (z ~ 5e2, a flat direction): z is
    # ill-conditioned there, the decoded field is not. Compare the fields.
    u_s, u_f = (np.stack([np.asarray(m.decode(x)) for x in zz]) for zz in (z_s, z_f))
    gap = np.abs(u_s - u_f).max() / np.abs(u_f).max()
    z_gap = np.abs(z_s - z_f).max() / np.abs(z_f).max()
    print(
        f"T5: ECSW(full) F, J vs J^T R {worst:.1e}; decoded solve gap {gap:.1e} "
        f"(z gap {z_gap:.1e}, |z| max {np.abs(z_f).max():.1e})"
    )
    assert worst < 1e-9
    assert gap < 1e-8
    assert not ecsw.report()["online_cost"].startswith("O(N)")
    assert full.report()["online_cost"].startswith("O(N)")


def test_t6_no_recompilation_on_mu_weights_and_ecsw_weights(poisson, sampled):
    m, _, ecsw = sampled
    rom = copy.copy(ecsw)
    rom.solve_batch(poisson.test)
    other = cp.latin_hypercube(4, cp.POISSON_BOX, 77)

    def again():
        rom.solve_batch(scimba.xp.asarray(other))
        rom.manifold = copy.copy(m)  # the fixture stays as it is
        rom.manifold.phi = copy.copy(m.phi)
        rom.manifold.phi.network = cc.random_decoder(2, key=99, scale=0.3)
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(scimba.xp.asarray(other))
        hr = copy.copy(rom.hyper_reduction)
        hr.weights = tuple(scimba.xp.array(w) * 1.01 for w in hr.weights)
        rom.hyper_reduction = hr
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(scimba.xp.asarray(other))

    count = scimba.count_compilations(again, match="_solve")
    print(f"T6: compilations on new mu / weights / ECSW weights: {count}")
    assert count == 0


def test_t7_gradient_of_the_decoded_field_in_mu(poisson, sampled):
    _, full, _ = sampled
    mu = poisson.test[0]

    def field(p):
        z, _ = full.solve_pure(p)
        return full.manifold.decode(z) + full.lifting(p)

    grad = np.asarray(scimba.jacrev(field)(mu))
    h = 1e-6
    fd = np.stack(
        [
            (np.asarray(field(mu + h * e)) - np.asarray(field(mu - h * e))) / (2 * h)
            for e in np.eye(2)
        ],
        axis=1,
    )
    rel = np.abs(grad - fd).max() / np.abs(fd).max()
    print(f"T7: du/dmu vs finite differences {rel:.1e}")
    assert rel < 1e-6


# ----------------------------------------------------------------------
# T8, T9: boundary conditions and the annulus line
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["poisson", "anisotropic", "annulus"])
def test_t8_dirichlet_dofs(request, name):
    case = request.getfixturevalue(name)
    m = case.manifold(key=5)
    fixed = np.asarray(case.free) == 0.0
    decoded = np.asarray(m.decode(_z(2, case.r)))
    assert fixed.any()
    assert np.all(decoded[fixed] == 0.0)
    if name == "annulus":
        mu = case.test[0]
        lifting = np.asarray(case.problem.lifting(mu))
        g_e = 1.0 - np.log(float(mu[0])) / cp.LN4
        radius = np.linalg.norm(case.coordinates, axis=1)
        outer = np.isclose(radius, cp.R_OUT)
        assert np.array_equal(fixed, outer)
        assert np.abs(lifting[outer] - g_e).max() < 1e-14
    print(f"T8 {name}: {int(fixed.sum())} constrained DOFs decode to 0 exactly")


def test_t9_annulus_fom_lies_on_a_line(annulus):
    values = annulus.values
    pod2 = POD(r=2, space=annulus.space).build(annulus.snapshots)
    rom2 = NonlinearROM.build(
        annulus.problem, pod2, annulus.train, snapshots=annulus.snapshots
    )
    centred, reference = center_snapshots(annulus.snapshots)
    pod1 = POD(r=1, space=annulus.space).build(centred)
    rom1 = NonlinearROM.build(
        annulus.problem,
        None,
        annulus.train,
        manifold=CenteredManifold(LinearManifold(pod1), reference),
        snapshots=centred,
        hyper_reduction="none",
    )
    e2 = annulus.errors(rom2, rom2.solve_batch(annulus.test))
    e1 = annulus.errors(rom1, rom1.solve_batch(annulus.test))
    sv = np.linalg.svd(values, compute_uv=False)
    print(
        f"T9: singular values s2/s0 {sv[1] / sv[0]:.1e}, s3/s0 {sv[2] / sv[0]:.1e}; "
        f"POD r=2 max {e2.max():.1e}, centred r=1 max {e1.max():.1e}"
    )
    assert sv[2] / sv[0] < 1e-12
    assert e2.max() < 1e-10
    assert e1.max() < 1e-10


# ----------------------------------------------------------------------
# T10, T11: the data of P1 and P2
# ----------------------------------------------------------------------


def test_t10_poisson_source_is_minus_the_laplacian():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        x = scimba.xp.asarray(rng.uniform(-np.pi / 2, np.pi / 2, 2))
        mu = scimba.xp.asarray(rng.uniform(-0.5, 0.5, 2))
        hess = scimba.hessian(lambda p: cp.poisson_exact(p, mu))(x)
        gap = float(cp.poisson_source(x, mu) + np.trace(np.asarray(hess)))
        worst = max(worst, abs(gap))
    print(f"T10: |f + Lap u| max {worst:.1e}")
    assert worst < 1e-10


def test_t11_anisotropic_diffusion_is_spd():
    axis = np.linspace(0.02, 1.0, 12)
    smallest = np.inf
    for mu in cp.ANISOTROPIC_TESTS:
        for a in axis:
            for b in axis:
                d = np.asarray(cp.anisotropic_diffusion(scimba.xp.asarray([a, b]), mu))
                assert np.array_equal(d, d.T)
                smallest = min(smallest, np.linalg.eigvalsh(d).min())
    print(f"T11: smallest eigenvalue of D on the grid {smallest:.2e}")
    assert smallest > 0.0


# ----------------------------------------------------------------------
# T12: determinism, and the encoder is dropped
# ----------------------------------------------------------------------


def test_t12_training_is_deterministic(poisson):
    config = TrainingConfig(steps=40, batch_snapshots=8, batch_dofs=32, seed=3)
    runs = [
        train_continuous_decoder(poisson.manifold(key=0), poisson.values.T, config)
        for _ in range(2)
    ]
    leaves = [scimba.tree_util.tree_leaves((m.phi.network, m.encoder)) for m, _ in runs]
    assert all(np.array_equal(a, b) for a, b in zip(*leaves))
    assert runs[0][1].full_error[-1] < runs[0][1].full_error[0] * 1.5
    deployed = drop_encoder(runs[0][0])
    assert deployed.encoder is None and runs[0][0].encoder is not None
    assert isinstance(deployed.phi, CoordinateFeatures)
    assert isinstance(deployed, ContinuousDecoderManifold)
    print(f"T12: same seed -> same weights bitwise; losses {runs[0][1].batch_loss}")
