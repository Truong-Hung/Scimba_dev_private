"""Slow runs moved from tests/test_jax/rom/test_reduced_basis.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.rom.test_reduced_basis import DG_SPACE, FE_SPACE, MUS, build_dg, build_fe

import scimba
from scimba_jax.rom.basis import POD, WeakGreedy
from scimba_jax.rom.field import ReducedField
from scimba_jax.rom.snapshots import snapshots


@pytest.mark.parametrize("kind", ["fem", "dg"])
def bench_reconstruction_with_all_modes_is_the_fom_field(kind):
    build = build_fe if kind == "fem" else build_dg
    space = FE_SPACE if kind == "fem" else DG_SPACE
    snaps = snapshots(build, MUS, matrix_free=False)
    basis = POD(r=3, space=space).build(snaps)
    a = basis.coefficients(snaps.values)  # (r, Ns)
    field = ReducedField(basis, a.T, snaps.lifting.T)
    points = scimba.xp.asarray(np.random.default_rng(4).uniform(0.05, 0.95, (5, 1)))
    values, grads = field.evaluate(points), field.gradient(points)
    assert values.shape == (3, 5, 1) and grads.shape == (3, 5, 1, 1)
    for k in range(3):
        scheme = build(None, MUS[k])
        dofs, _ = type(scheme).solve_pure(scheme, matrix_free=False)
        fom = scheme.field(dofs)
        np.testing.assert_allclose(
            np.asarray(values[k]), np.asarray(fom.evaluate(points)), atol=1e-10
        )
        fom_grad = scimba.vmap(scimba.jacfwd(fom.local_evaluate))(points)
        np.testing.assert_allclose(
            np.asarray(grads[k]), np.asarray(fom_grad), atol=1e-9
        )
        one = ReducedField(basis, a[:, k], snaps.lifting[:, k])
        np.testing.assert_allclose(
            np.asarray(one.evaluate(points)), np.asarray(values[k]), atol=1e-13
        )


def bench_weak_greedy_on_fom_residuals():
    snaps = snapshots(build_fe, MUS, with_residuals=True, matrix_free=False)
    residual = snaps.residual
    for j in range(3):
        r = residual(j, snaps.values[:, j])
        assert float(scimba.xp.max(scimba.xp.abs(r))) < 1e-10
    builder = WeakGreedy(r=3, space=FE_SPACE)
    basis = builder.build(snaps, residuals=residual)
    first = scimba.xp.stack(
        [
            builder.inner_product.dual_norm(residual(j, scimba.xp.zeros(basis.n)))
            for j in range(3)
        ]
    )
    assert int(basis.selected[0]) == int(scimba.xp.argmax(first))
    assert sorted(np.asarray(basis.selected).tolist()) == [0, 1, 2]
    # the last estimate is the residual of a candidate the basis nearly spans
    assert float(basis.errors[0]) > float(basis.errors[-1])
