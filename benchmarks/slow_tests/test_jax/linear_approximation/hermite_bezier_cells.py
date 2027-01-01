# ruff: noqa: E402
# ruff: noqa: F821
import numpy as np
import pytest
from test_jax.linear_approximation.test_hermite_bezier_cells import (
    QUAD,
    _annulus,
    _cells,
    _disk,
    _scheme,
    xp,
)

from scimba_jax.linear_approximation.basis.hermite_bezier_cells import (
    hermite_cells_hierarchy,
)
from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between


@pytest.mark.parametrize("name", ["annulus", "disk"])
def bench_prolongation_is_exact(name):
    rng = np.random.default_rng(1)
    cells = _cells(_annulus, 2, 2) if name == "annulus" else _cells(_disk, 2, 8)
    hierarchy = hermite_cells_hierarchy(cells, QUAD, (1, 3))
    coarse, fine = _scheme(hierarchy.levels[0]), _scheme(hierarchy.levels[1])
    transfer = transfer_between(coarse, fine, hierarchy.children_of(0))
    u = xp.asarray(rng.normal(size=coarse.variables.dofsl.shape))
    coarse.variables.dofsl = u
    fine.variables.dofsl = transfer.prolong(u)
    points = cells.points(rng.uniform(0.05, 0.95, size=(4, 2))).reshape(-1, 2)
    a = np.asarray(coarse.variables.evaluate(xp.asarray(points)))
    b = np.asarray(fine.variables.evaluate(xp.asarray(points)))
    assert np.max(np.abs(a - b)) < 1e-12 * np.max(np.abs(a))
    np.testing.assert_allclose(
        transfer.restrict_primal(fine.variables.dofsl), u, atol=1e-12
    )


import test_jax.linear_approximation.test_hermite_bezier_cells as _src

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


def bench_annulus_rates_and_interpolant():
    errors, interpolants = [], []
    for n in (2, 4):
        mesh = hermite_bezier_cell_mesh(_cells(_annulus, n, n), QUAD)
        assert mesh.frames.report["c0"] == 0  # one C^1 frame per vertex
        assert mesh.frames.n_dofs == 4 * (n + 1) ** 2
        scheme = _scheme(mesh)
        errors.append(_solve(scheme)[:2])
        scheme.variables.dofsl = hermite_cell_interpolant(
            mesh, lambda x: _exact(x).reshape(1)
        ).reshape(scheme.variables.dofsl.shape)
        interpolants.append(float(l2_error(scheme, _exact)))
    l2_rate, h1_rate = np.log2(np.array(errors[0]) / np.array(errors[1]))
    # measured 4.19 / 3.32 (4 -> 8: 3.94 / 2.94), interpolant 4.11
    assert l2_rate > 3.6 and h1_rate > 2.8
    assert np.log2(interpolants[0] / interpolants[1]) > 3.6


def bench_pole_is_c0_and_converges():
    errors = []
    for n_s, n_t in ((2, 8), (4, 16)):
        mesh = hermite_bezier_cell_mesh(_cells(_disk, n_s, n_t), QUAD)
        report = mesh.frames.report
        assert (
            report["poles"] == 1 and report["c0"] == n_t
        )  # the radial edges at the axis
        errors.append(_solve(_scheme(mesh))[:2])
    l2_rate, h1_rate = np.log2(np.array(errors[0]) / np.array(errors[1]))
    # measured 3.98 / 3.09
    assert l2_rate > 3.6 and h1_rate > 2.8
