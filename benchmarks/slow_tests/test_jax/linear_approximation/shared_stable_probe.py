"""Slow runs moved from tests/test_jax/linear_approximation/test_shared_stable_probe.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_shared_stable_probe import (
    _ADVECTION,
    _container,
    strip,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)


@pytest.mark.parametrize(
    "weak_form",
    [LaplacianWeakForm(dim=2, f=lambda x: 1.0 + x[..., :1]), _ADVECTION],
    ids=["laplacian", "advection"],
)
def bench_the_shared_probe_is_the_union_of_the_groups(strip, monkeypatch, weak_form):
    found, groups = [], []
    shared, group = sf._shared_kept, sf._group_kept
    monkeypatch.setattr(
        sf, "_shared_kept", lambda *a: found.append(shared(*a)) or found[-1]
    )
    monkeypatch.setattr(
        sf, "_group_kept", lambda *a: groups.append(group(*a)) or groups[-1]
    )
    one = _container(strip, weak_form)
    assert len(found) == 1 and found[0] is not None and not groups
    monkeypatch.setattr(sf, "_shared_kept", lambda *a: None)
    each = _container(strip, weak_form)
    assert len(groups) == 2
    union = set().union(*map(set, groups))
    assert set(found[0]) == union
    # the plans built on it (here refused by the cost test or kept: the same)
    assert [s._sumfact_plan is None for s in one.schemes] == [
        s._sumfact_plan is None for s in each.schemes
    ]
    cls = type(one)
    n = int(one.n_dofs)
    x = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    (flat, blocks), residual = cls._make_linearisation_blocks_fn()(one, x)
    (_, blocks_e), residual_e = cls._make_linearisation_blocks_fn()(each, x)
    scale = float(np.max(np.abs(np.asarray(residual_e))))
    assert float(np.max(np.abs(np.asarray(residual - residual_e)))) < 1e-12 * scale
    v = scimba.random.normal(scimba.random.key(1), (n,))
    product = np.asarray(cls._block_apply(one, (flat, blocks), v))
    product_e = np.asarray(cls._block_apply(each, (flat, blocks_e), v))
    assert np.max(np.abs(product - product_e)) < 1e-12 * np.max(np.abs(product_e))
