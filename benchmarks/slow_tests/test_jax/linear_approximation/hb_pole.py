"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
from test_jax.linear_approximation.test_hb_pole import _container, _core, _shaped, xp


def bench_the_refined_pole_frame_contains_the_coarse_one():
    """Children by bisection: ``P = R_f P_loc E_c`` reproduces the coarse field."""
    from scimba_jax.linear_approximation.transfer import transfer_between

    core = _core(
        _shaped, 4, 1
    )  # 4 sectors, 1 ring: the exact property at the smallest size
    coarse, fine = _container(core, 1), _container(core, 2)
    transfer = transfer_between(coarse, fine)
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    g_fine = transfer.prolong(g)
    gap = 0.0
    for p, (c_part, f_part) in enumerate(zip(coarse.split(g), fine.split(g_fine))):
        v_c, v_f = coarse.schemes[p].variables, fine.schemes[p].variables
        x = v_c.mesh.mapping.local_mapping(xp.asarray(rng.random((40, 2))))
        v_c.dofsl = c_part.reshape(v_c.dofsl.shape)
        v_f.dofsl = f_part.reshape(v_f.dofsl.shape)
        a, b = np.asarray(v_c.evaluate(x)), np.asarray(v_f.evaluate(x))
        gap = max(gap, np.abs(a - b).max() / np.abs(a).max())
    assert gap < 1e-13, gap
