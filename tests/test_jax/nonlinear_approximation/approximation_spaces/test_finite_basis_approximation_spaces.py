"""Tests for the FBPINN space and its window builders."""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (  # noqa: E501
    FiniteBasisApproximationSpace,
    NormalizedWindows,
    make_cartesian_window_function,
    make_ring_window_function,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP


@pytest.mark.parametrize("n, dim", [(4, 1), (3, 2), (2, 3)])
def test_cartesian_windows_partition_of_unity(n, dim):
    windows, n_subdomains = make_cartesian_window_function([(0.0, 1.0)] * dim, n)
    assert n_subdomains == n**dim
    x = scimba.xp.full((dim,), 0.37) if dim > 1 else scimba.xp.array(0.37)
    each = windows.each(x)
    assert len(each) == n_subdomains
    assert scimba.xp.allclose(sum(each), 1.0, atol=1e-14)
    assert scimba.xp.allclose(windows.all(x), scimba.xp.stack(each))
    for i in range(n_subdomains):
        assert windows(x, i) == each[i]


@pytest.mark.parametrize(
    "edges, quadrant_split, n_expected",
    [
        ([0.0, 0.5, 1.0], [False, False], 2),
        ([0.0, 0.5, 1.0], [False, True], 5),
        ([0.0, 1.0], [True], 4),
    ],
)
def test_ring_windows_partition_of_unity(edges, quadrant_split, n_expected):
    windows, n_subdomains = make_ring_window_function(edges, quadrant_split)
    assert n_subdomains == n_expected
    points = scimba.xp.array(
        [[0.0, 0.0], [0.3, 0.0], [0.0, 0.7], [0.6, 0.6], [0.1, -0.8]]
    )
    each = scimba.vmap(lambda p: windows.all(p))(points)
    assert scimba.xp.allclose(each.sum(-1), 1.0, atol=1e-14)
    # every window is smooth at the origin: no NaN in its gradient there
    for i in range(n_subdomains):
        grad = scimba.grad(lambda p: windows(p, i))(scimba.xp.zeros(2))
        assert scimba.xp.isfinite(grad).all()


def _space(window_function, n_subdomains):
    nets = [
        MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(k))
        for k in range(n_subdomains)
    ]
    return FiniteBasisApproximationSpace(
        {"x": 2},
        [(nets, "scalar", None)],
        window_function=window_function,
        model_type="x",
    )


def test_normalized_windows_path_matches_per_index_path():
    windows, n_subdomains = make_cartesian_window_function([(0.0, 1.0)] * 2, 3)
    fast = _space(windows, n_subdomains)
    # A plain (x, i) callable takes the per-index path of the space.
    slow = _space(lambda x, i: windows(x, i), n_subdomains)
    xs = scimba.random.uniform(scimba.random.key(0), (16, 2))

    u_fast = fast.create_variables()[0]
    u_slow = slow.create_variables()[0]
    values_fast = scimba.vmap(lambda p: u_fast(fast, p))(xs)
    values_slow = scimba.vmap(lambda p: u_slow(slow, p))(xs)
    assert scimba.xp.allclose(values_fast, values_slow, rtol=1e-12, atol=1e-14)


@pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="JAX only: counts JAX traces (make_jaxpr)"
)
def test_raw_bumps_traced_once_per_evaluation():
    calls = []
    n_subdomains = 4

    def raw_windows(x):
        calls.append(1)
        return [1.0 + scimba.xp.sum(x) * (j + 1) for j in range(n_subdomains)]

    space = _space(NormalizedWindows(raw_windows), n_subdomains)
    u = space.create_variables()[0]
    scimba.make_jaxpr(lambda p: u(space, p))(scimba.xp.array([0.2, 0.4]))
    assert len(calls) == 1
