"""Slow runs moved from tests/test_jax/linear_approximation/test_frequency_mg.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_frequency_mg import (
    _dense,
    _iterations,
    _mg,
    _scheme,
    _space,
)

import scimba
from scimba_jax.linear_approximation.solvers.schwarz import frequencies as fr


@pytest.mark.parametrize("kind", ["modes", "dft"])
def bench_converged_inner_solves_are_the_inverse(kind):
    """40 cycles per frequency: ``M^-1 r = A^-1 r`` (the FFT path and the mode
    path alike), and CG converges in one iteration (113 / 33 without).
    """
    space = _space(kind, n_section=4)
    scheme = _scheme(space)
    frequencies = fr.factor_frequencies(space)
    frozen = fr.FrequencyMG(_mg(frequencies.width, 4), cycles=40).freeze(scheme)
    r = np.random.default_rng(1).normal(
        size=frequencies.n_section * frequencies.n_factor
    )
    exact = np.linalg.solve(_dense(scheme), r)
    np.testing.assert_allclose(
        np.asarray(frozen.apply(scimba.xp.asarray(r))),
        exact,
        atol=1e-9 * np.abs(exact).max(),
    )
    assert _iterations(scheme, frozen) == 1


@pytest.mark.parametrize("kind", ["modes", "dft"])
def bench_one_shared_section_multigrid_for_every_frequency(kind):
    """``shared=True``: one scalar multigrid of the angle-free operator,
    Richardson steps per frequency. A stage-like (mass-dominated) operator:
    exact with 20 steps on a 4 x 4 section (kept small: the 8 x 8 version
    peaked at 12 GB), 7 / 9 iterations
    with one step and contractions 0.10-0.19 per frequency (modes / DFT).
    On the unit reaction the angle-free part is not close enough and the
    steps diverge: the option is for time steps."""
    space = _space(kind, n_section=4)
    scheme = _scheme(space, mass=100.0)
    frequencies = fr.factor_frequencies(space)
    exact = fr.FrequencyMG(_mg(1, 4), cycles=20, shared=True).freeze(scheme)
    r = np.random.default_rng(1).normal(
        size=frequencies.n_section * frequencies.n_factor
    )
    reference = np.linalg.solve(_dense(scheme), r)
    np.testing.assert_allclose(
        np.asarray(exact.apply(scimba.xp.asarray(r))),
        reference,
        atol=1e-9 * np.abs(reference).max(),
    )
    one = fr.FrequencyMG(_mg(1, 4), shared=True).freeze(scheme)
    assert _iterations(scheme, one) <= 10
    assert one.contraction(5).max() < 0.25


def bench_one_cycle_is_flat_in_the_section_and_the_angle():
    """One V(2, 2) Jacobi cycle per frequency, DFT path: measured 8, 8, 8, 9
    iterations (4 / 8 section cells, 6 / 12 angle cells), 98-207 without."""
    counts = []
    for n_phi in (6, 12):
        for n_section in (4, 8):
            scheme = _scheme(_space("dft", n_section, n_phi))
            frozen = fr.FrequencyMG(_mg(4, n_section)).freeze(scheme)
            counts.append(_iterations(scheme, frozen))
    assert max(counts) <= 11, counts


@pytest.mark.parametrize("kind", ["modes", "dft"])
def bench_the_operator_is_the_sum_of_kronecker_products(kind):
    """``A = sum_t S_t (x) F_t`` for an angle-independent form (measured 4e-16)."""
    space = _space(kind)
    scheme = _scheme(space)
    frequencies = fr.factor_frequencies(space)
    s = np.asarray(fr.section_operators(scheme))
    f = fr.factor_matrices(space, frequencies)
    n_a = frequencies.n_section
    sections = np.zeros((4, n_a, n_a))
    for c, idx in enumerate(frequencies.section_cells):
        sections[:, idx[:, None], idx[None, :]] += s[c]
    product = sum(np.kron(sections[t], f[t]) for t in range(4))
    reference = _dense(scheme)
    assert np.abs(product - reference).max() < 1e-12 * np.abs(reference).max()
