"""A V-cycle on a spline hierarchy (chain kept: the only test of the spline
Dirichlet rows inside a cycle in this family).

The spline transfer itself is held to the common properties in
``test_transfers.py``. ``_spline_scheme`` stays importable here
(``test_galerkin_coarse_blocks.py`` uses it).
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
from scimba_jax.linear_approximation.transfer.spline import SplineTransfer
from tests.test_jax.helpers.la_transfers import contraction
from tests.test_jax.helpers.la_transfers import spline_laplace_scheme as _spline_scheme

__all__ = ["_spline_scheme"]


def test_the_cycle_contracts_on_a_spline_hierarchy():
    """V(2,2) on splines: measured 0.22 on two levels (0.19 on three).

    ⚠ Nothing of the cycle knows the space: only the transfer changes, and the
    dispatcher picks it.
    """
    hierarchy = build_hierarchy_structured(
        lambda cells: _spline_scheme(cells[0]), (4, 4), 2
    )
    assert all(isinstance(t, SplineTransfer) for t in hierarchy.transfers)
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=hierarchy.finest.n_dofs))
    rate, _ = contraction(
        lambda u: mg.cycle(u, b), scimba.jit(hierarchy.finest.matvec), b, 4
    )
    assert rate < 0.35, f"contraction {rate:.3f}"
