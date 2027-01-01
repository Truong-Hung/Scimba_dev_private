"""``normal_flux(w, n)`` equals ``flux(w) @ n`` to rounding, for every override."""

import numpy as np
import pytest

import scimba
from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE
from scimba_jax.physical_models.conservative_pde.euler import (
    EulerPDE,
    IsentropicEulerPDE,
    LinearizedEulerPDE,
    RadialEulerPDE,
)
from scimba_jax.physical_models.conservative_pde.shallow_water import ShallowWaterPDE


def _euler_state(rng, dim):
    rho = rng.uniform(0.3, 2.0)
    v = rng.normal(size=dim)
    p = rng.uniform(0.2, 3.0)
    return np.concatenate([[rho], rho * v, [p / 0.4 + 0.5 * rho * np.dot(v, v)]])


def _cases():
    rng = np.random.default_rng(0)
    cases = [(EulerPDE(d), d, lambda d=d: _euler_state(rng, d)) for d in (1, 2, 3)]
    cases.append((RadialEulerPDE(), 1, lambda: _euler_state(rng, 1)))
    cases.append(
        (IsentropicEulerPDE(), 1, lambda: np.array([rng.uniform(0.5, 2), rng.normal()]))
    )
    cases.append(
        (LinearizedEulerPDE(), 1, lambda: np.array([rng.normal(), rng.normal()]))
    )
    cases.append(
        (
            ShallowWaterPDE(1, 9.81),
            1,
            lambda: np.array([rng.uniform(0.5, 2), rng.normal()]),
        )
    )
    cases.append(
        (
            ShallowWaterPDE(2, 9.81),
            2,
            lambda: np.concatenate([[rng.uniform(0.5, 2)], rng.normal(size=2)]),
        )
    )
    return cases


@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"{type(c[0]).__name__}{c[1]}")
def test_normal_flux_matches_tensor(case):
    pde, dim, make_state = case
    assert pde.has_fast_normal_flux
    rng = np.random.default_rng(1)
    for _ in range(5):
        w = scimba.xp.asarray(make_state())
        n = rng.normal(size=dim)
        n = scimba.xp.asarray(n / np.linalg.norm(n))
        reference = np.asarray(
            ConservationLawPDE.normal_flux(pde, w, n)
        )  # default: flux(w) @ n
        np.testing.assert_allclose(
            np.asarray(pde.normal_flux(w, n)), reference, rtol=1e-12, atol=1e-12
        )


def test_default_normal_flux_is_tensor_contraction():
    law = ConservationLawPDE(
        flux=lambda w: scimba.xp.stack([w, 0.5 * w * w], axis=-1), dim=2
    )
    assert not law.has_fast_normal_flux
    w = scimba.xp.array([0.7])
    n = scimba.xp.array([0.6, 0.8])
    expected = (0.7 * 0.6 + 0.5 * 0.49 * 0.8) * np.ones(1)
    np.testing.assert_allclose(np.asarray(law.normal_flux(w, n)), expected)
