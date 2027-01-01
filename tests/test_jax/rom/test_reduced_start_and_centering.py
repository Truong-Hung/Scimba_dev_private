"""Starting point of the reduced solvers, centred POD, ``norm=`` alias (phase PC).

1. ``norm=`` is a DEPRECATED alias of ``residual_metric=``: a
   ``DeprecationWarning`` naming the replacement, the same model bit for bit.
2. ``initial=`` of ``NonlinearROM.solve / solve_pure / solve_batch``: ``"zero"``
   is the default (bitwise), ``"mean"`` the mean training coefficients, an
   array, or a function of ``mu``.
3. ``CenteredManifold``: ``u = u_ref + decode(z)``, ``u_ref`` the mean snapshot
   (or a vector), a constant column of the modes; every hyper-reduction sees
   it. The TP of the course. Measured numbers are printed (``pytest -s``).
4. ECSW (Galerkin) on the closure manifold of the TP (``n = 208`` features,
   ``r = 4``): the fit is made in the tangent space (``r^2 + r`` rows per
   state); on the ``n^2 + n`` rows of the feature system it was a 53 GB matrix.
   Above ``max_fit_bytes`` the fit refuses before assembling.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature, ResidualDEIM
from scimba_jax.rom.hyperreduction.quadrature import tangent_route
from scimba_jax.rom.manifold import CenteredManifold, center_snapshots
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.residual_metric import PreconditionedMetric
from tests.test_jax.helpers import rom_tp_cases as tp

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)


def _inverse(case):
    return PreconditionedMetric.from_matrix(
        np.linalg.inv(np.asarray(case.energy.dense()))
    )


def _rom(case, **kwargs):
    return NonlinearROM.build(
        case.problem,
        None,
        case.train,
        manifold=case.manifold,
        snapshots=case.snapshots,
        hyper_reduction=ResidualDEIM(m=40),
        projection="lspg",
        **kwargs,
    )


@pytest.fixture(scope="module")
def case():
    return tp.TPCase(n_train=150, n_test=12)


@pytest.fixture(scope="module")
def centred():
    return tp.TPCase(n_train=150, n_test=12, center="mean")


@pytest.fixture(scope="module")
def inverse(case):
    return _inverse(case)


@pytest.fixture(scope="module")
def rom(case, inverse):
    return _rom(case, residual_metric=inverse)


# ----------------------------------------------------------------------
# 1. norm= is a deprecated alias
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# 2. initial=
# ----------------------------------------------------------------------


def test_mean_coefficients_are_the_mean_of_the_encoded_snapshots(case, rom):
    values = getattr(case.snapshots, "values", case.snapshots)
    expected = np.mean(np.asarray(case.manifold.coefficients(values)), axis=1)
    assert np.allclose(rom.mean_coefficients, expected, atol=1e-14)
    assert np.allclose(rom.mean_coefficients, case.a0, atol=1e-14)


def test_initial_zero_is_the_default_bitwise(case, rom):
    mus = case.test
    default = rom.solve_batch(mus)
    assert np.array_equal(default, rom.solve_batch(mus, initial="zero"))
    assert np.array_equal(default, rom.solve_batch(mus, initial=None))
    zero = scimba.xp.zeros(rom.n_reduced)
    one, _ = rom.solve_pure(mus[0], initial="zero")
    assert np.array_equal(one, rom.solve_pure(mus[0])[0])
    assert np.array_equal(one, rom.solve_pure(mus[0], zero)[0])


def test_start_at_the_mean_fixes_the_stall_of_the_uncentred_pod(case, rom):
    def error(z):
        u = np.asarray(
            scimba.vmap(lambda zz, mm: rom.field(zz, mm).dofs())(z, case.test)
        )
        return case.error(u)

    zero, mean = (
        error(rom.solve_batch(case.test)),
        error(rom.solve_batch(case.test, initial="mean")),
    )
    print(f"\nTP, uncentred POD, P = L0^-1: start zero {zero:.2e}, mean {mean:.2e}")
    assert zero > 1e-2 and mean < 1e-3


def test_initial_refusals(case, rom):
    mu = case.test[0]
    with pytest.raises(ValueError, match="not both"):
        rom.solve_pure(mu, rom.mean_coefficients, initial="mean")
    with pytest.raises(ValueError, match="initial="):
        rom.solve_batch(case.test, initial="median")
    with pytest.raises(ValueError, match="shape"):
        rom.solve_batch(case.test, initial=np.zeros(3))
    stripped = _rom(case, residual_metric=case.energy)
    stripped.mean_coefficients = None
    with pytest.raises(ValueError, match="mean"):
        stripped.solve_batch(case.test, initial="mean")


# ----------------------------------------------------------------------
# 3. centred POD
# ----------------------------------------------------------------------


def test_center_snapshots_moves_the_mean_from_the_values_to_the_lifting(case):
    plain = case.snapshots
    shifted, ref = center_snapshots(plain, "mean")
    assert np.allclose(plain.full(), shifted.full(), atol=1e-14)
    assert np.abs(np.mean(shifted.values, axis=1)).max() < 1e-14
    assert np.allclose(ref, np.mean(plain.values, axis=1), atol=1e-14)
    again, ref2 = center_snapshots(plain.values, ref)
    assert np.array_equal(ref, ref2)
    assert np.allclose(again, shifted.values, atol=0)
    with pytest.raises(ValueError, match="center"):
        center_snapshots(plain, "median")
    with pytest.raises(ValueError, match="shape"):
        center_snapshots(plain, np.zeros(3))


def test_centered_manifold_decodes_the_offset_and_encodes_without_it(case, centred):
    manifold = centred.manifold
    assert isinstance(manifold, CenteredManifold)
    ref = np.asarray(manifold.reference)
    assert np.allclose(ref, np.mean(case.snapshots.values, axis=1), atol=1e-14)
    inner = manifold.centered_encoder
    z = np.asarray(case.a0) * 0.3
    assert np.allclose(manifold.decode(z), ref + inner.decode(z), atol=1e-13)
    u = np.asarray(case.snapshots.values[:, 5])
    assert np.allclose(manifold.encode(u), inner.encode(u - ref), atol=0)
    # tangent: the offset is constant
    assert np.allclose(
        manifold.tangent(z).matrix(), inner.tangent(z).matrix(), atol=1e-13
    )
    with pytest.raises(ValueError, match="shape"):
        CenteredManifold(inner, np.zeros(3))


def test_centered_manifold_full_decode(centred):
    """The full decode (no hyper-reduction) from ``z = 0``: no stall."""
    model = NonlinearROM.build(
        centred.problem,
        None,
        centred.train,
        manifold=centred.manifold,
        snapshots=centred.snapshots,
        hyper_reduction="none",
        projection="lspg",
        residual_metric=_inverse(centred),
    )
    error = centred.error(centred.solve(model, initial="zero"))
    print(f"TP centred, full decode LSPG, start zero: {error:.2e}")
    assert error < 1e-3


# ----------------------------------------------------------------------
# 4. ECSW in the tangent space of the closure manifold
# ----------------------------------------------------------------------


def _galerkin(case, hyper_reduction):
    return NonlinearROM.build(
        case.problem,
        None,
        case.train,
        manifold=case.manifold,
        snapshots=case.snapshots,
        hyper_reduction=hyper_reduction,
        projection="galerkin",
    )


def test_ecsw_refuses_a_fit_above_max_fit_bytes(case):
    with pytest.raises(ValueError, match="max_fit_bytes.*tangent space"):
        _galerkin(case, EmpiricalQuadrature(n_entities=40, max_fit_bytes=1e6))


def test_tangent_route_only_for_a_nonlinear_manifold_with_modes(case):
    from scimba_jax.rom.hyperreduction.base import TrainingData

    def data(manifold, phi):
        return TrainingData(
            None, None, None, None, None, None, None, phi, None,
            linear=False, coefficients=np.zeros((1, 4)), manifold=manifold,
        )  # fmt: skip

    assert tangent_route(data(case.manifold, case.manifold.feature_modes()))
    assert not tangent_route(data(None, case.full.full_modes()))
    # the proxy basis of a manifold fitted on other columns than B
    assert not tangent_route(data(case.manifold, case.full.full_modes()))
