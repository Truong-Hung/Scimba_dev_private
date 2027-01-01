import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation.test_singular_points import (
    _DISK,
    _STAR5,
    _container,
    _errors,
    _glued,
    _jets_at,
    _pentagon_plate,
    _random_field,
    _star,
    xp,
)

from scimba_jax.linear_approximation.basis.singular_points import block_singular_points
from scimba_jax.linear_approximation.transfer import transfer_between


def bench_a_plate_converges_at_the_vertex_with_c1_and_not_with_c0():
    """Simply supported plate on the pentagon, valence 5 (C^2 at 4, C^0 at 2 cells).

    Measured L2 8.2e-4, 2.3e-5, 1.1e-6 (C^2 at the vertex, rates 5.2, 4.4;
    H1 4.1, 3.3), the exact C^1 space alike (4.7e-4, 2.2e-5, 1.1e-6). C^0
    at the vertex (every interface through it glued C^0): 9.7, 44, 265.
    """
    # one level each (the rates under refinement are a convergence study)
    c2 = _errors(_STAR5, 4, "plate", _pentagon_plate, vertex="c2")
    assert c2[0] < 1.2e-3, c2  # measured 8.2e-4
    c0 = _errors(_STAR5, 2, "plate", _pentagon_plate, vertex="c0")[0]
    assert c0 > 1e3 * c2[0], (c0, c2)  # measured 9.7


def bench_the_polar_prolongation_reproduces_the_coarse_field():
    """Coarse 2 cells per sector side, fine 4.

    The prolongation ``R_f P_loc E_c`` reproduces the coarse field (the
    polar conditions do not depend on the level: nested spaces)."""
    coarse = _container(_DISK, 2, "poisson", pole="c1")
    fine = _container(_DISK, 4, "poisson", pole="c1")
    transfer = transfer_between(coarse, fine)
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    g_fine = transfer.prolong(g)
    for p, (c_part, f_part) in enumerate(zip(coarse.split(g), fine.split(g_fine))):
        v_c, v_f = coarse.schemes[p].variables, fine.schemes[p].variables
        x = v_c.mesh.mapping.local_mapping(xp.asarray(rng.random((50, 2))))
        v_c.dofsl = c_part.reshape(v_c.dofsl.shape)
        v_f.dofsl = f_part.reshape(v_f.dofsl.shape)
        a, b = np.asarray(v_c.evaluate(x)), np.asarray(v_f.evaluate(x))
        assert np.abs(a - b).max() < 1e-13 * np.abs(a).max()


@pytest.mark.parametrize("nu", [5])  # nu = 8: same path, benchmark material
def bench_the_gradient_is_continuous_at_and_around_the_vertex(nu):
    """Random global DOFs. Across the interfaces (1000 points): measured
    gradient jumps 2.7e-13 (nu = 5) and 9.0e-14 (nu = 8) with C^2 at the
    vertex. At the vertex the Hessians of the patches agree to 1e-12 with
    C^2, differ by O(1) with C^1 alone; with C^0 the gradient jumps O(1)."""
    block = g1._block(_star(nu), 2)
    (corners,) = [c for _, c in block_singular_points(block).vertices]
    places = [(p, np.array([c], dtype=float)) for p, c in corners]
    spread = {}
    for mode in ("c0", "c1", "c2"):
        spaces, patches, extraction, _ = _glued(block, vertex=mode)
        field = _random_field(extraction)
        jets = _jets_at(patches, extraction, places, 2, field)  # (nu, 6)
        scale = np.abs(jets).max(axis=0)
        spread[mode] = np.ptp(jets, axis=0) / scale
        if mode != "c0":
            grad, _ = g1._jumps(block, spaces, patches, extraction)
            assert grad < 1e-11, (mode, grad)
    assert spread["c2"].max() < 1e-11, spread["c2"]
    assert spread["c1"][:3].max() < 1e-11 and spread["c1"][3:].max() > 1e-2
    assert spread["c0"][1:3].max() > 1e-2


def bench_the_gradient_is_continuous_at_and_around_the_pole():
    """Random global DOFs. The physical gradient on the circle of radius
    ``r`` around the pole, over the three sectors: its spread is measured
    0.42, 0.042, 0.0042 at r = 1e-2, 1e-3, 1e-4 (C^1: it tends to one
    vector, linearly in ``r``), 2.9 at every ``r`` with C^0. Across the
    sector interfaces the gradient jump is 2.1e-15."""
    block = g1._block(_DISK, 2)
    spread = {}
    for mode in ("c0", "c1"):
        spaces, patches, extraction, _ = _glued(block, pole=mode)
        field = _random_field(extraction)
        spread[mode] = []
        for r in (1e-2, 1e-3, 1e-4):
            s = np.linspace(0.0, 1.0, 9)
            places = [(p, np.stack([np.full_like(s, r), s], 1)) for p in range(3)]
            grads = _jets_at(patches, extraction, places, 1, field)[:, 1:]
            spread[mode].append(np.ptp(grads, axis=0).max())
        if mode == "c1":
            grad, _ = g1._jumps(block, spaces, patches, extraction)
            assert grad < 1e-12, grad
    c1, c0 = np.array(spread["c1"]), np.array(spread["c0"])
    assert np.all(c1[1:] < 0.2 * c1[:-1]) and c1[-1] < 1e-2, c1
    assert c0.min() > 0.5, c0
