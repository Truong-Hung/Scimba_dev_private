"""Gated coupling flows (plan P8 (a)): inverse, log-det, gates, periodicity, stack."""

import copy

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.gated_coupling import (  # noqa: E501
    GatedCouplingFlow,
)

xp = scimba.xp
P = 2 * np.pi
POINTS = xp.asarray([[0.3, -0.7], [2.0, 1.1], [-1.5, 0.4]])


def _flow(coupling="affine", continuous=True, periods=None):
    """A flow with its conditioners moved off the identity (zero last layers)."""
    flow = GatedCouplingFlow(
        2,
        int(continuous),
        continuous=continuous,
        coupling=coupling,
        hidden_sizes=(8,),
        periods=periods,
        key=scimba.random.key(3),
    )
    leaves, tree = scimba.tree_util.tree_flatten(flow.layers.net)
    keys = scimba.random.split(scimba.random.key(0), len(leaves))
    layers = copy.copy(flow.layers)
    layers.net = scimba.tree_util.tree_unflatten(
        tree, [a + 0.3 * scimba.random.normal(k, a.shape) for a, k in zip(leaves, keys)]
    )
    flow.layers = layers
    return flow


def _at(flow, x, t):
    return flow(xp.concatenate([x, xp.asarray([t])]))


def _gap(a, b):
    return float(xp.max(xp.abs(a - b)))


@pytest.mark.parametrize(
    "coupling, continuous", [("affine", True), ("additive", False)]
)
def test_inverse_and_log_det(coupling, continuous):
    flow = _flow(coupling, continuous, periods={0: P})
    c = xp.asarray([0.7]) if continuous else xp.zeros((0,))
    for x in POINTS:
        y, log_det = flow.forward_and_log_det(xp.concatenate([x, c]))
        assert _gap(y, x) > 1e-2  # not the identity
        assert _gap(flow.backward(xp.concatenate([y, c])), x) < 1e-13
        jac = scimba.jacfwd(lambda z: flow(xp.concatenate([z, c])))(x)
        assert abs(float(xp.linalg.slogdet(jac)[1] - log_det)) < 1e-12
        assert coupling == "affine" or abs(float(log_det)) < 1e-15


def test_with_gates():
    """Identity at t_on, with a = 0 and when new; a fixed map after t_off."""
    flow, x = _flow(), POINTS[1]
    assert _gap(_at(flow, x, 0.0), x) == 0
    assert _gap(_at(flow.with_gates(t_on=xp.full((4,), 0.5)), x, 0.4), x) == 0
    assert _gap(_at(flow.with_gates(active=xp.zeros((4,))), x, 0.9), x) == 0
    new = GatedCouplingFlow(2, 1, n_layers=3, key=scimba.random.key(1))
    y, log_det = new.forward_and_log_det(xp.concatenate([x, xp.asarray([0.9])]))
    assert _gap(y, x) == 0 and float(log_det) == 0
    clamped = flow.with_gates(t_off=xp.full((4,), 0.5))
    at = [_at(clamped, x, t) for t in (0.5, 0.8, 3.0, 0.3)]
    assert _gap(at[1], at[0]) == 0 == _gap(at[2], at[0])
    assert _gap(at[3], at[0]) > 1e-3


@pytest.mark.parametrize("coupling", ["additive"])
def test_periodic_equivariance(coupling):
    """``S(x + P e_0) = S(x) + P e_0`` on the periodic axis."""
    flow, shift = _flow(coupling, periods={0: P}), xp.asarray([P, 0.0])
    for x in POINTS:
        assert _gap(_at(flow, x + shift, 0.6), _at(flow, x, 0.6) + shift) < 1e-12


@pytest.mark.skipif(
    scimba.get_backend() != "jax",
    reason="JAX only: reads the jaxpr and counts compilations",
)
def test_layers_are_stacked_and_scanned():
    """The jaxpr of 2 and of 8 layers has the same size; new gates compile nothing."""
    x = xp.asarray([0.1, 0.2, 0.3])
    flows = [GatedCouplingFlow(2, 1, n_layers=n) for n in (2, 8)]
    sizes = [len(jax.make_jaxpr(f.forward_and_log_det)(x).jaxpr.eqns) for f in flows]
    assert sizes[0] == sizes[1]
    call, flow = scimba.jit(lambda f, x: f(x)), _flow()
    call(flow, x)
    call(flow.with_gates(active=xp.asarray([1.0, 0.0, 1.0, 0.0])), x)
    call(flow.with_gates(t_on=xp.full((4,), 0.1), t_off=xp.full((4,), 0.4)), x)
    assert call._cache_size() == 1
