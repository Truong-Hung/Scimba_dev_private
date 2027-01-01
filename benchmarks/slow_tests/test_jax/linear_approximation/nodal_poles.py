# ruff: noqa: E402
# ruff: noqa: F821
"""Slow runs moved from tests/test_jax/linear_approximation/test_nodal_poles.py (each took more than 10 s)."""

from test_jax.linear_approximation.test_nodal_poles import (
    SECTORS,
    LinearSolve,
    _container,
    _exact,
    _values_near_the_pole,
    np,
    pytest,
    xp,
)


@pytest.mark.parametrize("q", [1])  # q = 3 runs the same path (benchmark)
def bench_the_container_default_merges_the_pole_and_the_field_is_single_valued(q):
    """The container's own table has one DOF at the centre; the solved field
    read next to the centre in each sector is one value (the sectors differ by
    O(r) at most), and the pole nodes of every sector hold one number."""
    block, container = _container(2, q)
    assert container.n_nodes_global == 1 + SECTORS * (2 * q) ** 2
    container.solve(solver=LinearSolve())
    near = _values_near_the_pole(block, container)
    assert np.ptp(near) < 1e-4, near
    for scheme in container.schemes:
        pole_nodes = np.asarray(scheme.variables.dofsl).reshape(2 * q + 1, 2 * q + 1)[0]
        assert np.ptp(pole_nodes) == 0.0
    assert abs(near.mean() - float(_exact(xp.zeros((1, 2)))[0, 0])) < 1e-2


import numpy as np
import pytest
import test_jax.linear_approximation.test_nodal_poles as _src
from test_jax.linear_approximation.test_nodal_poles import (
    SECTORS,
    _container,
    _exact,
    _node_reference,
    _values_near_the_pole,
    xp,
)

from scimba_jax.linear_approximation.solvers.newton import LinearSolve

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


@pytest.mark.parametrize("q", [1, 3])
def bench_poisson_converges_with_the_merged_pole(q):
    """2 / 4 cells per sector side: L2 rate close to ``q + 1``, H1 close
    to ``q`` (measured rates in basis/NOTES.md, on 2 / 4 / 8; the 4 -> 8 level
    and q = 2 are a convergence study, kept out of the tests).
    """
    # thresholds not probed on the 2 -> 4 pair alone
    errors = np.array([_errors(n, q) for n in (2, 4)])
    rates = np.log2(errors[:-1] / errors[1:])
    assert rates[:, 0].min() > q + 1 - 0.5, (errors, rates)
    assert rates[:, 1].min() > q - 0.5, (errors, rates)


def bench_without_the_merge_the_field_is_multivalued_at_the_pole():
    """``poles=None`` keeps the old numbering, whose pole nodes are free: the
    sectors disagree at the centre (measured 4e-2 at Q1, 1.2e-2 at Q2, 2 cells; 2e-6
    with the merge, the slope times r)."""
    block, container = _container(2, 2, poles=None)
    container.solve(solver=LinearSolve())
    assert np.ptp(_values_near_the_pole(block, container)) > 1e-3


def bench_dirichlet_is_unaffected_by_the_pole():
    """The Dirichlet rows are those of the circle, whatever the pole numbering:
    the nodes on the circle hold the datum, and the collapsed sides carry none."""
    _, merged = _container(2, 2)
    _, plain = _container(2, 2, poles=None)
    assert merged.n_nodes_global == plain.n_nodes_global - 11  # 3 N - 1, N = 4
    for container in (merged, plain):
        container.solve(solver=LinearSolve())
        n_checked = 0
        for scheme in container.schemes:
            names = scheme.boundary_scale.names
            for name, weight in zip(names, np.asarray(scheme.boundary_scale.values)):
                if weight == 0.0:
                    continue
                nodes = np.asarray(scheme._boundary_nodes(name)[0])
                x = scheme.variables.mesh.mapping.local_mapping(
                    xp.asarray(_node_reference(scheme, nodes, 2))
                )
                got = np.asarray(scheme.variables.dofsl).reshape(-1)[nodes]
                assert np.abs(got - np.asarray(_exact(x))[:, 0]).max() < 1e-10
                n_checked += len(nodes)
        assert n_checked == SECTORS * 5  # the circle: 5 nodes per sector
