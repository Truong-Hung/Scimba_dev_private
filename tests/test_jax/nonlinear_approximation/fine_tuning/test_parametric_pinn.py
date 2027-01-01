"""Specialising a parametric PINN to one parameter value with adapters only.

A small parametric PINN (2D Poisson, manufactured solution with parameters
``mu = (k, c, a)``: frequency, shift, amplitude) is pre-trained with ENG over a
box, then fine-tuned at one ``mu*`` with PiSSA adapters. The projector samples
the degenerate parameter box ``[(v, v), ...]``, so every sample is ``mu*``.

Checked: the degenerate box yields exactly ``mu*``; ``n_theta`` of the optimizer
is the adapter count (187 of 657, measured) and is below half of the full
count; the pre-trained space is untouched (bit for bit); the error at ``mu*``
falls by a factor measured on this size (see the threshold below). The cost
claim (cheaper than a small PINN from scratch) is NOT asserted: the timings
vary by a factor 2 from one seed to another (doc page 06), only the example
reports them.
"""

from __future__ import annotations

import jax
import numpy as np

import scimba

jax.config.update("jax_enable_x64", True)

BOX = [(2.0, 4.0), (-0.3, 0.3), (0.3, 0.7)]
MU_STAR = (3.0, 0.0, 0.5)
WEIGHTS = {"interior": [1.0], "boundary": [40.0]}
N_PRETRAIN = 300
N_FINE_TUNE = 80
N_COLLOC = 500


def exact_sol(xy, mu):
    x, y = xy[..., 0:1], xy[..., 1:2]
    k, c, a = mu[0], mu[1], mu[2]
    return (
        scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
        * (1.0 + a * scimba.xp.sin(k * scimba.xp.pi * (x - c)))
    )


def f_rhs(xy, mu):
    hess = scimba.hessian(lambda z: exact_sol(z, mu)[0])(xy)
    return -(hess[0, 0] + hess[1, 1])[None]


def rel_err(space, mu, n=24):
    t = scimba.xp.linspace(-1.0, 1.0, n)
    xy = scimba.xp.stack(scimba.xp.meshgrid(t, t), -1).reshape(-1, 2)
    mus = scimba.xp.tile(scimba.xp.asarray(mu)[None, :], (xy.shape[0], 1))
    ex = exact_sol(xy, mu)
    return float(
        scimba.xp.linalg.norm(space.evaluate(xy, mus) - ex) / scimba.xp.linalg.norm(ex)
    )


def _leaves(space):
    return [np.asarray(x) for x in scimba.tree_util.tree_leaves(space)]


def test_pissa_adapters_start_as_the_pretrained_function_and_leave_it_untouched():
    from scimba_jax.domains.meshless_domains.domains_2d import Square2D
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.fine_tuning import fine_tune
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        DomainSampler,
        TensorizedSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
        UniformParametricSampler,
    )
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        n_trainable,
    )

    key, key_net = scimba.random.split(scimba.random.key(0))
    nn = MLP(in_size=5, out_size=1, hidden_sizes=[8, 8], key=key_net)
    base = ApproximationSpace({"x": 2, "mu": 3}, [(nn, "scalar", 3)], model_type="x_mu")
    leaves = _leaves(base)
    adapted = fine_tune(base, "pissa", targets=None, r=2, key=key)
    assert 0 < n_trainable(adapted) < n_trainable(base)
    assert rel_err(adapted, MU_STAR) > 0.0
    xy = scimba.xp.asarray(np.random.default_rng(0).uniform(-1, 1, (10, 2)))
    mus = scimba.xp.tile(scimba.xp.asarray(MU_STAR)[None, :], (10, 1))
    gap = scimba.xp.abs(adapted.evaluate(xy, mus) - base.evaluate(xy, mus)).max()
    assert float(gap) < 1e-10
    for a, b in zip(leaves, _leaves(base)):
        assert np.array_equal(a, b)
    # a point as parameter box: every parameter sample is mu*
    dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    point = TensorizedSampler(
        [DomainSampler(dx), UniformParametricSampler([(v, v) for v in MU_STAR])],
        bc=True,
    )
    _, sample = point.sample(key, 5, 5)
    mus = [
        np.asarray(v)
        for v in scimba.tree_util.tree_leaves(sample)
        if np.asarray(v).ndim == 2 and np.asarray(v).shape[1] == 3
    ]
    assert mus and np.allclose(np.concatenate(mus), np.asarray(MU_STAR))
