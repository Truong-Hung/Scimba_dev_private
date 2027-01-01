"""The datum ``rho_0`` of a density flow receives the point only, in every dimension.

Regression (2026-11-12): ``compute_density_classic`` passed ``*args[dim:]``, the
state dimension used as an index into the tuple of inputs, so in 1D
``initial_density`` also received ``mu`` or ``t`` (a one-argument datum raised)
while from 2D on it received nothing, even with ``params_dim > 0`` (which the
existing tests and examples rely on: a one-argument datum).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.densityflow_approximation_spaces import (  # noqa: E501
    DensityFlowApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

jax.config.update("jax_enable_x64", True)
xp = scimba.xp


def _gaussian(x):
    return xp.exp(-0.5 * xp.sum(x * x, -1, keepdims=True))


def _space(dim, params_dim, datum, model_type="x_mu"):
    t = 1 if "t" in model_type.split("_") else 0
    net = MLP(
        in_size=dim + params_dim + t,
        out_size=dim,
        hidden_sizes=[4],
        key=scimba.random.key(0),
    )
    return DensityFlowApproximationSpace(
        dim=dim,
        params_dim=params_dim,
        models=[net],
        time_intervals=[(0.0, 1.0)],
        model_type=model_type,
        initial_density=datum,
        add_id=True,
        h=0.0,  # B = id: the density is the datum
    )


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("model_type", ["x_mu", "x_t"])
def test_a_one_argument_datum_works_in_1d_and_2d(dim, model_type):
    space = _space(dim, 0, _gaussian, model_type)
    x = xp.linspace(-1.0, 1.0, 5 * dim).reshape(5, dim)
    extra = xp.full((5, 1), 0.5) if model_type == "x_t" else xp.zeros((5, 0))
    inputs = [x, extra]
    rho = space.evaluate(*inputs)[:, -1]
    np.testing.assert_allclose(np.asarray(rho), np.asarray(_gaussian(x))[:, 0])


@pytest.mark.parametrize("dim", [1, 2])
def test_a_parametric_space_gives_the_point_only(dim):
    space = _space(dim, 1, _gaussian)
    x = xp.linspace(-1.0, 1.0, 5 * dim).reshape(5, dim)
    rho = space.evaluate(x, xp.full((5, 1), 0.3))[:, -1]
    np.testing.assert_allclose(np.asarray(rho), np.asarray(_gaussian(x))[:, 0])
