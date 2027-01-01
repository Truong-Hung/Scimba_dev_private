"""Point selectors, collocation samples and gappy POD (phase HR1, no training).

1. ``sopt_indices``: planted rows, invariance to a positive column scaling,
   determinism; DEIM / Q-DEIM selectors = the existing functions.
2. ``CollocationSample``: the closure holds the points, ``restrict`` reads it.
3. ``GappyPOD``: exact in the span of the modes, the ``lstsq`` fit otherwise.

Measured numbers are printed (``pytest -s``).
"""

import itertools

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.rom.basis import POD
from scimba_jax.rom.hyperreduction import (
    CollocationSample,
    DEIMPoints,
    GappyPOD,
    GivenPoints,
    QDEIMPoints,
    SOPTPoints,
    sopt_indices,
)
from scimba_jax.rom.hyperreduction.collateral import _deim_indices
from scimba_jax.rom.hyperreduction.residual_deim import qdeim_indices
from tests.test_jax.helpers import rom_manifold_cases as cases

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="ROM: JAX only (user decision 2026-10-28)"
)


def _s_value(u, rows):
    up = u[np.asarray(rows)]
    k = u.shape[1]
    det = np.linalg.det(up.T @ up)
    return (np.sqrt(max(det, 0.0)) / np.prod(np.linalg.norm(up, axis=0))) ** (1 / k)


def test_sopt_picks_planted_rows_and_is_scale_invariant():
    rng = np.random.default_rng(0)
    n, k = 40, 4
    u = 1e-3 * rng.standard_normal((n, k))
    planted = np.array([31, 7, 19, 2])
    u[planted] = 3.0 * np.eye(k)
    picks = np.asarray(sopt_indices(scimba.xp.asarray(u), k))
    assert sorted(picks.tolist()) == sorted(planted.tolist())
    v = rng.standard_normal((n, k))
    scaled = v * np.array([1e-3, 1.0, 50.0, 7.0])
    for m in (k, k + 3):
        a = np.asarray(sopt_indices(scimba.xp.asarray(v), m))
        b = np.asarray(sopt_indices(scimba.xp.asarray(scaled), m))
        assert np.array_equal(a, b)
        assert np.array_equal(a, np.asarray(sopt_indices(scimba.xp.asarray(v), m)))
        assert len(set(a.tolist())) == m


def test_sopt_against_exhaustive_search_on_a_tiny_case():
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.standard_normal((8, 2)))
    greedy = _s_value(u, np.asarray(sopt_indices(scimba.xp.asarray(u), 3)))
    best = max(_s_value(u, c) for c in itertools.combinations(range(8), 3))
    print(f"S-OPT greedy / exhaustive optimum (N=8, k=2, m=3): {greedy / best:.3f}")
    assert greedy > 0.5 * best


def test_deim_and_qdeim_selectors_are_the_existing_functions():
    rng = np.random.default_rng(1)
    u = scimba.xp.asarray(rng.standard_normal((30, 6)))
    assert np.array_equal(
        QDEIMPoints().select(u, 4), np.asarray(qdeim_indices(u[:, :4]))
    )
    assert np.array_equal(
        DEIMPoints().select(u, 4), np.asarray(_deim_indices(u[:, :4]))
    )
    with pytest.raises(ValueError, match="SOPTPoints"):
        QDEIMPoints().select(u, 7)
    assert SOPTPoints().select(u, 9).size == 9
    with pytest.raises(ValueError, match="source"):
        QDEIMPoints(source="stat")
    with pytest.raises(ValueError, match="holds 3 rows"):
        GivenPoints([1, 2, 3]).select(None, 4)


@pytest.fixture(scope="module")
def pulse():
    problem = cases.pulse(40)
    train = cases.grid(8)
    snaps = problem.snapshots(train)
    basis = POD(r=6, space=problem.shared).build(snaps)
    return problem, train, snaps, basis


def test_collocation_sample_closure_holds_the_points(pulse):
    problem, train, snaps, basis = pulse
    sample = CollocationSample.from_modes(problem, train[0], basis, 6)
    free = np.asarray(problem.free(train[0]))
    assert np.array_equal(
        sample.indices,
        np.asarray(qdeim_indices(basis.full_modes() * free[:, None])),
    )
    assert np.isin(sample.indices, sample.closure).all()
    assert np.all(np.diff(sample.closure) > 0)
    values = np.asarray(snaps.values if hasattr(snaps, "values") else snaps).T
    restricted = np.asarray(sample.restrict(values))
    assert np.array_equal(restricted, values[:, sample.closure])
    print(
        f"sample of 6 points: closure {sample.n_closure} DOFs of {sample.n}, "
        f"{sample.plan.n_cells} cells"
    )


def test_gappy_pod_is_exact_in_the_span_and_lstsq_otherwise(pulse):
    problem, train, snaps, basis = pulse
    sample = CollocationSample.from_modes(problem, train[0], basis, 6)
    gappy = GappyPOD(basis, sample)
    phi = np.asarray(basis.full_modes())
    c = np.random.default_rng(2).standard_normal(phi.shape[1])
    field = phi @ c
    rec = np.asarray(gappy(scimba.xp.asarray(field[sample.closure])))
    assert np.abs(rec - field).max() < 1e-12 * np.abs(field).max()
    other = np.asarray(problem.snapshots(cases.uniform(5, 1)).values)[:, 0]
    rec = np.asarray(gappy(scimba.xp.asarray(other[sample.closure])))
    fit = np.linalg.lstsq(phi[sample.closure], other[sample.closure], rcond=None)[0]
    assert np.abs(rec - phi @ fit).max() < 1e-12 * np.abs(other).max()
    report = gappy.report()
    assert "approximate" in report["decode"] and "O(N r_g)" in report["output_cost"]
    with pytest.raises(ValueError, match="rank deficient"):
        GappyPOD(phi, sample.closure[:3])
