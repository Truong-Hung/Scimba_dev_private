"""Slow runs moved from tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_block_structured_nitsche_vector_elements import (
    CASES,
    _block,
    _container,
    _cycle_rate,
    _exact,
    _hiptmair,
    _interface_jumps,
    _quadrature_values,
    _relative_l2,
    _solve,
    _square,
    _study,
    xp,
)

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def bench_a_non_conforming_interface_is_localised(kind):
    """Patch 0 refined twice (2:1 on its two interfaces), order 1, one cell per
    coarse patch, the fine faces localised in the coarse cells as for Lagrange:
    a wrong localisation leaves an O(1) error and jump. Measured error 0.013 /
    0.016 and glued jump 0.0058 / 0.0032 (RT_1 / N_1); the rates 2.77 / 2.60
    and 2.50 / 2.49 over two levels are a study (``test_the_solves_converge``
    of the former file).
    """
    order, n = 1, 1
    counts = [(2 * n, 2 * n) if p == 0 else (n, n) for p in range(4)]
    block = BlockStructuredMesh(
        _square(), counts, UnitSquareTensorized(dim=2, order=order + 2)
    )
    assert np.sum(block.interface_pairs[:, 5] >= 0) == 4 * n
    container = _solve(_container(block, kind, order, "nitsche"))
    weights, points, got = _quadrature_values(container)
    exact = np.asarray(scimba.vmap(_exact(kind))(xp.asarray(points)))
    normal, tangential = _interface_jumps(container)
    glued = normal if kind == "rt" else tangential
    assert _relative_l2(weights, got, exact) < 0.05
    assert glued < 0.05, glued


@pytest.mark.parametrize(
    ("dim", "kind", "bound"),
    # Measured (C0 container on the same cells): 2D RT_0 / N_0 0.298 (0.314),
    # 3D RT_0 0.337 (0.316), 3D N_0 0.645 (0.326); point Jacobi 0.80 to 0.90.
    # Flat in h and levels (3D at 4 cells per patch, 2 / 3 levels: 0.317 /
    # 0.329 RT_0, 0.644 / 0.653 N_0). The 3D Nedelec gap is left open (NOTES).
    # (3D RT_0, 0.337, is dropped: 3D Nedelec, the open case, keeps the 3D path.)
    [(2, "rt", 0.4), (2, "nedelec", 0.4), (3, "nedelec", 0.72)],
)
def bench_the_hiptmair_cycle_contracts(dim, kind, bound):
    """Two Galerkin levels (2 cells per patch from 1), V(2,2), order 0. The
    potential is glued across the interfaces while the field is not: its
    gradients are the kernel the penalty leaves alone.
    """
    order = 0
    hierarchy = build_hierarchy_structured(
        lambda counts: _container(
            _block(dim, int(counts[0]), order), kind, order, "nitsche"
        ),
        (2,),
        2,
        coarse_blocks="galerkin",
    )
    n_dofs = hierarchy.finest.n_dofs
    hiptmair = _cycle_rate(MG(hierarchy, _hiptmair(kind, order, dim)), n_dofs)
    jacobi = _cycle_rate(MG(hierarchy, DampedJacobiSmoother(omega=0.25)), n_dofs)
    assert hiptmair < bound, (hiptmair, jacobi)
    assert jacobi > 0.75, (hiptmair, jacobi)


@pytest.mark.parametrize(("dim", "kind", "order"), CASES)
def bench_the_solution_approaches_the_c0_container(dim, kind, order):
    """The two gluings of the same cells (one cell per patch) differ by the
    interface treatment only: the gap is far below the error to the exact field
    (measured gap / error 0.077 RT_0, 0.041 N_0; the error is 0.21 / 0.20 and
    the glued trace jumps by 0.079 / 0.042)."""
    row = _study(dim, kind, order, levels=(1,))[0]
    assert row["gap"] < 0.2 * row["error"], row
    assert row["glued"] < 0.5 * row["error"], row


def bench_without_the_penalty_the_trace_is_not_glued(kind="nedelec"):
    """``sigma = 0`` keeps the consistency terms only: the glued trace jumps 9.4x
    (RT_0) and 230x (N_0) more at one cell per patch (15x and 690x at two), and
    the N_0 solution is off by 1.6 relative (0.20 with the penalty). RT_0 alone still
    converges here: the jump, not the error, is the signal shared by both."""
    with_penalty = _study(2, kind, 0, levels=(1,), gap=False)[0]
    without = _study(2, kind, 0, sigma=0.0, levels=(1,))[0]
    assert without["glued"] > 5.0 * with_penalty["glued"], (without, with_penalty)
    if kind == "nedelec":
        assert without["error"] > 5.0 * with_penalty["error"], (without, with_penalty)
