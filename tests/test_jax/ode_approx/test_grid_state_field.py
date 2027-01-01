"""A grid operator (FNO) as the vector field of a flow; the baked-weights guard."""

import warnings

import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
    n_trainable,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import ExplicitEulerFlow, Rk4Flow
from scimba_jax.ode_approx.grid_state_field import GridStateField
from scimba_jax.utils.rollout import rollout

xp = scimba.xp
JAX = scimba.get_backend() == "jax"
if JAX:
    import jax

    jax.config.update("jax_enable_x64", True)
jax_only = pytest.mark.skipif(not JAX, reason="JAX only: jit, traces")

N = 8
MU = xp.zeros((0,))


def tiny_fno(seed=0):
    grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (N, N))
    return FNO(
        grid,
        1,
        1,
        scimba.random.key(seed),
        n_modes=2,
        hidden_channels=4,
        n_blocks=1,
        use_coordinates=False,
    )


def test_reshapes_and_mu_channels():
    field = GridStateField(lambda g: 2.0 * g, (N, N))
    u = xp.arange(N * N, dtype=float)
    assert field.dim == N * N
    np.testing.assert_array_equal(np.asarray(field.to_grid(u))[..., 0].ravel(), u)
    np.testing.assert_array_equal(np.asarray(field(u, MU)), 2.0 * np.asarray(u))
    np.testing.assert_array_equal(np.asarray(field(0.3, u, MU)), 2.0 * np.asarray(u))
    with_mu = GridStateField(lambda g: g[..., 1:], (N, N), mu_channels=True)
    np.testing.assert_array_equal(np.asarray(with_mu(u, xp.asarray([1.5]))), 1.5)


def test_the_fno_weights_are_the_flow_parameters():
    fno = tiny_fno()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the adapter must not warn
        flow = Rk4Flow(dim=N * N, vector_field=GridStateField(fno, (N, N)), dt=0.1)
    assert n_trainable(flow) == n_trainable(fno) > 0


@jax_only
def test_gradient_through_an_rk4_step_matches_finite_differences():
    fno = tiny_fno()
    flow = Rk4Flow(dim=N * N, vector_field=GridStateField(fno, (N, N)), dt=0.1)
    u0 = 0.5 * scimba.random.normal(scimba.random.key(1), (N * N,))
    params, frozen = auto_partition(flow)

    # Jitted: eager, the FNO step compiled every operation on its own, three
    # times over (8 s of the test for a 1e-6 finite-difference check).
    @scimba.jit
    def loss(p):
        fl = auto_combine(p, frozen)
        return xp.sum(fl.step(fl, u0, MU) ** 2)

    g = scimba.grad(loss)(params)
    leaves, treedef = scimba.tree_util.tree_flatten(params)
    keys = scimba.random.split(scimba.random.key(2), len(leaves))
    direction = [scimba.random.normal(k, leaf.shape) for k, leaf in zip(keys, leaves)]
    shift = lambda h: scimba.tree_util.tree_unflatten(  # noqa: E731
        treedef, [leaf + h * d for leaf, d in zip(leaves, direction)]
    )
    h = 1e-6
    fd = (loss(shift(h)) - loss(shift(-h))) / (2 * h)
    ad = sum(
        float(xp.sum(a * d)) for a, d in zip(scimba.tree_util.tree_leaves(g), direction)
    )
    assert abs(ad - float(fd)) <= 1e-6 * max(1.0, abs(ad)), (ad, float(fd))


TRACES = []


class Stepper(GridStateField):
    """Counts the traces of a rollout of an FNO flow."""

    def __call__(self, *args):
        TRACES.append(None)
        return super().__call__(*args)


@jax_only
def test_new_weights_do_not_recompile_the_rollout():
    def make(seed):
        return Rk4Flow(dim=N * N, vector_field=Stepper(tiny_fno(seed), (N, N)), dt=0.1)

    def step(t, u, flow):
        return flow.step(flow, u, MU)

    u0 = xp.ones(N * N)
    a = rollout(step, u0, n=3, mu=make(0), keep="all")
    traced = len(TRACES)
    b = rollout(step, u0, n=3, mu=make(1), keep="all")
    assert len(TRACES) == traced
    assert not np.allclose(np.asarray(a), np.asarray(b))


def test_a_closure_over_a_network_warns():
    fno = tiny_fno()

    def as_grid(u):
        return u.reshape(N, N, 1)

    with pytest.warns(UserWarning, match="trains nothing"):
        ExplicitEulerFlow(
            dim=N * N, vector_field=lambda u, mu: fno(as_grid(u)).reshape(-1), dt=0.1
        )
    with pytest.warns(UserWarning, match="trains nothing"):
        ExplicitEulerFlow(dim=N * N, vector_field=fno.__call__, dt=0.1)


def analytic(u, mu):
    return -u


def test_an_analytic_field_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ExplicitEulerFlow(dim=2, vector_field=analytic, dt=0.1)
        ExplicitEulerFlow(dim=2, vector_field=lambda u, mu: 2.0 * u, dt=0.1)
