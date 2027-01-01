"""Slow runs moved from tests/test_jax/rom/test_reduced_start_and_centering.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.rom.test_reduced_start_and_centering import (  # noqa: F401
    EmpiricalQuadrature,
    _galerkin,
    _inverse,
    _rom,
    case,
    centred,
    inverse,
    rom,
)


def bench_norm_is_a_deprecated_alias_of_residual_metric(case):
    new = _rom(case, residual_metric=case.energy)
    with pytest.warns(DeprecationWarning, match="residual_metric"):
        old = _rom(case, norm=case.energy)
    # the same build up to the summation order (GPU reductions differ)
    np.testing.assert_allclose(
        old.hyper_reduction.weight, new.hyper_reduction.weight, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(case.solve(old), case.solve(new), rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError, match="not both"):
        _rom(case, norm=case.energy, residual_metric=case.energy)


def bench_initial_mean_array_and_function_agree(case, rom):
    mus = case.test
    mean = rom.solve_batch(mus, initial="mean")
    by_array = rom.solve_batch(mus, initial=rom.mean_coefficients)
    stacked = rom.solve_batch(
        mus, initial=np.tile(np.asarray(rom.mean_coefficients), (len(mus), 1))
    )
    by_function = rom.solve_batch(mus, initial=lambda mu: rom.mean_coefficients)
    assert np.array_equal(mean, by_array)
    assert np.allclose(mean, stacked, rtol=0, atol=1e-12)
    assert np.allclose(mean, by_function, rtol=0, atol=1e-12)
    one, _ = rom.solve_pure(mus[3], initial="mean")
    also, _ = rom.solve_pure(mus[3], rom.mean_coefficients)
    assert np.array_equal(one, also)
    assert np.allclose(one, mean[3], rtol=0, atol=1e-10)
    field = rom.solve(mus[3], initial="mean")
    assert np.allclose(field.dofs(), rom.field(one, mus[3]).dofs())


def bench_centered_pod_needs_no_start(case, centred):
    rows = {}
    for label, c in (("uncentred", case), ("centred", centred)):
        model = _rom(c, residual_metric=_inverse(c))
        for start in ("zero", "mean"):
            rows[(label, start)] = c.error(c.solve(model, initial=start))
    for (label, start), value in rows.items():
        print(f"TP {label:9s} POD, DEIM(m=40), start {start:4s}: error {value:.3e}")
    assert rows[("uncentred", "zero")] > 1e-2
    assert rows[("uncentred", "mean")] < 1e-3
    assert rows[("centred", "zero")] < 1e-3
    assert rows[("centred", "mean")] < 1e-3


def bench_ecsw_on_the_closure_manifold_fits_in_the_tangent_space(case):
    """150 snapshots, 257 cells: measured 1.69e-2 (40 cells) vs 1.56e-2 (full)."""
    ecsw = _galerkin(case, EmpiricalQuadrature(n_entities=40))
    full = _galerkin(case, "none")
    u_ecsw, u_full = case.solve(ecsw), case.solve(full)
    e_ecsw, e_full = case.error(u_ecsw), case.error(u_full)
    gap = case.l2.norm((u_ecsw - u_full).T) / case.l2.norm(u_full.T)
    gap = float(np.mean(np.asarray(gap)))
    print(
        f"TP closure, Galerkin: ECSW(40) {e_ecsw:.3e}, full decode {e_full:.3e}, "
        f"ECSW vs full decode {gap:.3e}"
    )
    assert ecsw.report()["entity_programs"] <= 40
    assert e_full < 2e-2
    # ECSW close to the full decode, absolutely: the manifold's own error is
    # platform dependent (CPU 1.56e-2, CI V100 1.78e-4; gap 2.2e-3 vs 5.1e-4)
    assert e_ecsw < 2e-2
    assert gap < 5e-3
    assert gap < 1e-2
