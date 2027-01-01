"""Multigrid on levels whose scheme says ``linearization="blocks"``.

A ``Level`` built on such a scheme carries its element matrices (a pytree
child), and its ``matvec`` is the block product instead of a JVP -- the cycle,
the smoother setup and the coarse assembly read ``Level.matvec`` and follow.
What is checked against the same hierarchy built in ``"jvp"`` mode: the fine
operator, the assembled coarse operator, the cycle's contraction, and that
``relinearise`` reassembles the blocks at the new point. FEM Q1 and DG Q2.
"""

import numpy as np
from test_jax.linear_approximation import test_multigrid as fem
from test_jax.linear_approximation import test_multigrid_dg as dg

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer import (
    CellwiseTransfer,
    structured_children,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    build_hierarchy_structured,
    level_from_scheme,
)


def _fem_hierarchy(linearization, n_coarse=4, n_levels=2):
    def scheme(n_cells):
        base = fem._scheme(n_cells[0])
        return EllipticFEscheme(base.pde, base.variables, linearization=linearization)

    n_fine = n_coarse * 2 ** (n_levels - 1)
    # ⚠ Rediscretised on purpose: this file compares the two LINEARISATIONS
    # of one and the same discretisation, level by level. The default
    # ("auto") would project the coarse blocks of the "blocks" hierarchy by
    # Galerkin and rediscretise those of the "jvp" one, which differ by the
    # penalty on the coarse faces -- see test_galerkin_coarse_blocks.py.
    return build_hierarchy_structured(
        scheme, (n_fine, n_fine), n_levels, coarse_blocks="rediscretised"
    )


def _dg_hierarchy(linearization, n_coarse=4, n_levels=2):
    def scheme(n_cells):
        base = dg._scheme(n_cells)
        return EllipticDGscheme(
            base.pde,
            base.variables,
            base.flux,
            linearization=linearization,
        )

    levels = [level_from_scheme(scheme(n_coarse * 2**k)) for k in range(n_levels)]
    transfers = [
        CellwiseTransfer(
            levels[k].space,
            levels[k + 1].space,
            structured_children((n_coarse * 2**k, n_coarse * 2**k)),
        )
        for k in range(n_levels - 1)
    ]
    return Hierarchy(levels, transfers)


@scimba.jit
def _apply(level, v):
    # Jitted, the level as an ARGUMENT: eager, the matrix-free JVP compiled
    # every operation on its own (445 compilations, 6 s on the DG level).
    return level.matvec(v)


def _rate(mg, hierarchy, b, n_steps=5):
    cycle = scimba.jit(lambda m, u, rhs: m.cycle(u, rhs))
    u = scimba.xp.zeros_like(b)
    norms = [float(scimba.xp.linalg.norm(b))]
    for _ in range(n_steps):
        u = cycle(mg, u, b)
        norms.append(float(scimba.xp.linalg.norm(b - _apply(hierarchy.finest, u))))
    return (norms[-1] / norms[0]) ** (1.0 / n_steps)


def test_the_drift_probe_decides_the_refresh():
    """``drift`` is zero at the kept point, grows away, and gates the rebuild."""

    def scheme(n_cells):
        base = fem._nonlinear_scheme(n_cells)
        return EllipticFEscheme(base.pde, base.variables, linearization="blocks")

    hierarchy = build_hierarchy_structured(scheme, (6, 6), 2, coarse_blocks="galerkin")
    mg = MG(hierarchy, DampedJacobiSmoother(omega=0.6))
    zeros = scimba.xp.zeros(hierarchy.finest.n_dofs)
    assert mg.drift(zeros) < 1e-12
    same, measured = mg.relinearise_if_drifted(zeros, 1e-8)
    assert same is mg and measured < 1e-12
    point = scimba.xp.asarray(
        np.random.default_rng(0).normal(size=hierarchy.finest.n_dofs)
    )
    # A = 1 + 10 u^2: the operator at a random point is nowhere near the one at 0.
    assert mg.drift(point) > 1e-2
    kept, _ = mg.relinearise_if_drifted(point, 10.0)
    assert kept is mg
    fresh, _ = mg.relinearise_if_drifted(point, 1e-8)
    assert fresh is not mg
    assert fresh.drift(point) < 1e-12
    # With the scheme's PARAMETERS moved, the probe follows the scheme it is given.
    moved = fresh.hierarchy.finest.scheme
    assert fresh.drift(point, scheme=moved) < 1e-12
