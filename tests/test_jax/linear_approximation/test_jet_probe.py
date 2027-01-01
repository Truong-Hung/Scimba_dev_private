"""Jet probes: value and first derivative at one point, second derivative refused."""

import jax
import pytest

import scimba
from scimba_jax.linear_approximation.galerkin.jet_probe import (
    SecondDerivativeError,
    probe_param_function,
    probes_relaxed,
    relaxed_probes,
    space_kind,
    strict_probes,
)

jax.config.update("jax_enable_x64", True)

X_Q = scimba.xp.array([0.3, -0.7, 0.2])


def _jet(size, dim, seed):
    k1, k2 = scimba.random.split(scimba.random.key(seed))
    return scimba.random.normal(k1, (size,)), scimba.random.normal(k2, (size, dim))


def test_scalar_value_and_gradient():
    value, slope = _jet(1, 2, 0)
    u = probe_param_function(space_kind("scalar", 1), 2, value, slope)
    x = X_Q[:2]
    assert scimba.xp.allclose(u(None, x), value)
    assert scimba.xp.allclose(u.gradient("x")(None, x), slope[0])


@pytest.mark.parametrize("dim", [2, 3])
def test_field_operators_match_the_affine_reference(dim):
    """jacobian, divergence, curl, advection: as autodiff of the affine map."""
    value, slope = _jet(dim, dim, 1)
    x = X_Q[:dim]
    kind = space_kind("field", dim)
    probe = probe_param_function(kind, dim, value, slope)
    affine = probe_param_function(kind, dim, value, slope, x_q=x)
    for op in (
        lambda f: f.jacobian("x"),
        lambda f: f.divergence("x"),
        lambda f: f.curl("x"),
        lambda f: f.component(0).advection("x", f),
    ):
        assert scimba.xp.allclose(op(probe)(None, x), op(affine)(None, x), atol=1e-14)


def test_derivatives_with_respect_to_the_jet():
    """What the extraction differentiates: the integrand w.r.t. value and slope."""
    dim = 2
    value, slope = _jet(dim, dim, 2)
    x = X_Q[:dim]
    kind = space_kind("field", dim)

    def integrand(value, slope, x_q=None):
        u = probe_param_function(kind, dim, value, slope, x_q=x_q)
        return scimba.xp.sum(u.jacobian("x")(None, x) ** 2) * scimba.xp.sum(
            u(None, x) ** 3
        )

    got = scimba.jacfwd(scimba.grad(integrand, argnums=(0, 1)), argnums=(0, 1))(
        value, slope
    )
    ref = scimba.jacfwd(scimba.grad(integrand, argnums=(0, 1)), argnums=(0, 1))(
        value, slope, x
    )
    for a, b in zip(scimba.tree.leaves(got), scimba.tree.leaves(ref)):
        assert scimba.xp.allclose(a, b, atol=1e-13)


@pytest.mark.parametrize(
    "op",
    [
        lambda u: u.hessian("x"),
        lambda u: u.laplacian("x"),
        lambda u: u.gradient("x").divergence("x"),
    ],
)
def test_second_derivative_is_refused(op):
    value, slope = _jet(1, 2, 3)
    u = probe_param_function(space_kind("scalar", 1), 2, value, slope)
    with pytest.raises(SecondDerivativeError):
        op(u)(None, X_Q[:2])


def test_under_jit_and_vmap():
    dim, n = 2, 5
    values = scimba.random.normal(scimba.random.key(4), (n, 1))
    slopes = scimba.random.normal(scimba.random.key(5), (n, 1, dim))
    xs = scimba.random.normal(scimba.random.key(6), (n, dim))

    def grad_at(value, slope, x):
        u = probe_param_function(space_kind("scalar", 1), dim, value, slope)
        return u.gradient("x")(None, x)

    got = scimba.jit(scimba.vmap(grad_at))(values, slopes, xs)
    assert scimba.xp.allclose(got, slopes[:, 0])


def test_the_probe_taken_at_its_point_differentiates_as_the_strict_one():
    """What a relaxed assembly uses (``x_q`` = the point): same value, gradient
    and jet derivatives in plain autodiff; a second derivative is zero there,
    where the strict probe raises."""
    value, slope = _jet(1, 2, 5)
    x = X_Q[:2]

    def integrand(value, slope, x_q=None):
        u = probe_param_function(space_kind("scalar", 1), 2, value, slope, x_q=x_q)
        return scimba.xp.sum(u.gradient("x")(None, x) ** 2) * scimba.xp.sum(
            u(None, x) ** 3
        )

    def derivatives(*point):
        return scimba.jacfwd(scimba.grad(integrand, argnums=(0, 1)), argnums=(0, 1))(
            value, slope, *point
        )

    for a, b in zip(
        scimba.tree.leaves(derivatives()), scimba.tree.leaves(derivatives(x))
    ):
        assert scimba.xp.allclose(a, b, atol=1e-13)
    plain = probe_param_function(space_kind("scalar", 1), 2, value, slope, x_q=x)
    assert scimba.xp.allclose(plain.laplacian("x")(None, x), 0.0)
    strict = probe_param_function(space_kind("scalar", 1), 2, value, slope)
    with pytest.raises(SecondDerivativeError):
        strict.laplacian("x")(None, x)


def test_relaxed_probes_are_asked_for_inside_the_block_only():
    assert not probes_relaxed()
    with relaxed_probes():
        assert probes_relaxed()
        with strict_probes():  # a preparation inside an assembly
            assert not probes_relaxed()
        assert probes_relaxed()
    assert not probes_relaxed()
