"""Tests of the Lagrange core ``scimba_jax.lagrange``.

One place for what the former copies tested separately (the quad-mapping,
mesh-hierarchy, nested and tensor transfer, corner-jet and field-mapping
Lagrange functions): the two traced forms, the host rows and their
derivatives, the masked-product form on given nodes, the tensor table and the
node grids, over degrees and dimensions.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax import lagrange

xp = scimba.xp
T = np.linspace(0.0, 1.0, 17) ** 1.3  # not on the nodes, ends included
ORDERS = [0, 1, 2, 3, 5, 6]


@pytest.mark.parametrize("p", ORDERS)
def test_forms_rows_and_monomials_agree(p):
    """The two traced forms, ``node_values``, host rows and the monomials agree."""
    host = lagrange.rows(p, T)
    # The monomial forms lose a few digits to cancellation (4.5e-13 at p = 6).
    for form, tol in (("axpy", 1e-11), ("dot", 1e-11)):
        traced = np.asarray(lagrange.values(xp.asarray(T), p, form))
        assert np.abs(traced - host).max() < tol
    nodes = xp.asarray(lagrange.nodes(p))
    masked = np.stack([np.asarray(lagrange.node_values(t, nodes)) for t in T])
    assert np.abs(masked - host).max() < 1e-13
    mono = np.stack(
        [
            np.polynomial.polynomial.polyval(T, c)
            for c in lagrange.monomial_coefficients(p)
        ],
        -1,
    )
    assert np.abs(mono - host).max() < 1e-11
    assert np.abs(host.sum(-1) - 1.0).max() < 1e-13


@pytest.mark.parametrize("p", ORDERS)
def test_kronecker_delta_at_the_nodes_is_exact(p):
    """Host rows are the identity at the nodes, bit for bit (corner jets need it)."""
    assert np.array_equal(lagrange.rows(p, lagrange.nodes(p)), np.eye(p + 1))


@pytest.mark.parametrize("p", [1, 2, 3, 5])
@pytest.mark.parametrize("k", [1, 2])
def test_derivatives_traced_host_and_autodiff_agree(p, k):
    """``derivatives`` (traced), ``rows(k)`` (host) and ``jacfwd`` of the values."""
    host = lagrange.rows(p, T, k)
    traced = np.asarray(lagrange.derivatives(xp.asarray(T), p, k))
    f = lambda t: lagrange.values(t, p, "dot")  # noqa: E731
    for _ in range(k):
        f = scimba.jacfwd(f)
    auto = np.stack([np.asarray(f(xp.asarray(t))) for t in T])
    scale = max(1.0, np.abs(host).max())
    assert np.abs(traced - host).max() < 1e-12 * scale
    assert np.abs(auto - host).max() < 1e-10 * scale
    assert np.abs(host.sum(-1)).max() < 1e-10 * scale


@pytest.mark.parametrize("form", list(lagrange.FORMS))
def test_no_nan_gradient_at_zero_under_vmap(form):
    """Repeated products only: the gradient at ``t = 0`` is finite under ``vmap``."""
    values = lambda t: lagrange.values(t, 4, form)  # noqa: E731
    grad = scimba.vmap(scimba.jacfwd(values))(xp.zeros(3))
    assert np.all(np.isfinite(np.asarray(grad)))


@pytest.mark.parametrize("p, dim", [(1, 1), (2, 2), (3, 2), (2, 3)])
def test_tensor_table_rows_and_grids(p, dim):
    """Tensor order is ``itertools.product`` (first axis slowest) everywhere."""
    multi = lagrange.multi_indices(p, dim)
    assert np.array_equal(multi, list(itertools.product(range(p + 1), repeat=dim)))
    assert np.array_equal(lagrange.lattice(p, dim), lagrange.nodes(p)[multi])
    y = np.random.default_rng(0).random((7, dim))
    table = np.stack(
        [
            np.asarray(lagrange.tensor_table(xp.asarray(row), p, dim, 2, "dot"))
            for row in y
        ]
    )
    host = lagrange.tensor_rows(p, y)
    assert np.abs(table[..., 0] - host).max() < 1e-14
    assert np.array_equal(table[..., 0], table[..., 1])
    # the grid's own rows: identity
    assert np.array_equal(
        lagrange.tensor_rows(p, lagrange.lattice(p, dim)), np.eye(len(multi))
    )


def test_cached_tables_are_read_only():
    """The memoised grids cannot be edited in place by a caller."""
    with pytest.raises(ValueError):
        lagrange.nodes(2)[0] = 1.0
    with pytest.raises(ValueError):
        lagrange.multi_indices(2, 2)[0, 0] = 1


def test_unknown_form_is_refused():
    with pytest.raises(ValueError, match="unknown eval_form"):
        lagrange.values(xp.asarray(T), 2, "horner")
