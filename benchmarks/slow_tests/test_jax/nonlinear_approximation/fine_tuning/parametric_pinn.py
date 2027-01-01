"""Slow runs moved from tests/test_jax/nonlinear_approximation/fine_tuning/test_parametric_pinn.py (each over 5 s); run by hand, not by pytest."""

import jax
import numpy as np
from test_jax.nonlinear_approximation.fine_tuning.test_parametric_pinn import (
    BOX,
    MU_STAR,
    N_COLLOC,
    N_FINE_TUNE,
    N_PRETRAIN,
    WEIGHTS,
    _leaves,
    f_rhs,
    rel_err,
)

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    fine_tune,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND


def bench_parametric_pinn_specialised_with_adapters():
    dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    model = LaplacianDirichletND(dx, f_rhs, bc="weak", model_type="x_mu")
    eng = second_order_options("ENG")
    key = scimba.random.key(0)
    key, key_net = scimba.random.split(key)
    nn = MLP(in_size=5, out_size=1, hidden_sizes=[16, 16, 16], key=key_net)
    space = ApproximationSpace(
        {"x": 2, "mu": 3}, [(nn, "scalar", 3)], model_type="x_mu"
    )
    sampler = TensorizedSampler(
        [DomainSampler(dx), UniformParametricSampler(BOX)], bc=True
    )
    pre = Projector(model, space, sampler, optimizer="ENG", weights=WEIGHTS, **eng)
    key, pre = pre.project(key, pre.space, N_PRETRAIN, N_COLLOC, N_COLLOC)
    base = pre.space
    before = rel_err(base, MU_STAR)
    base_leaves = _leaves(base)

    # a point as parameter domain: every parameter sample is mu*
    point = TensorizedSampler(
        [DomainSampler(dx), UniformParametricSampler([(v, v) for v in MU_STAR])],
        bc=True,
    )
    _, sample = point.sample(key, 50, 50)
    mus = np.concatenate(
        [
            np.asarray(v)
            for v in jax.tree_util.tree_leaves(sample)
            if np.asarray(v).ndim == 2 and np.asarray(v).shape[1] == 3
        ]
    )
    assert np.allclose(mus, np.asarray(MU_STAR))

    adapted = fine_tune(base, "pissa", targets=None, r=2, key=key)
    ft = Projector(model, adapted, point, optimizer="ENG", weights=WEIGHTS, **eng)
    assert ft.optimizer.n_theta == n_trainable(adapted)
    assert 0 < ft.optimizer.n_theta < n_trainable(base) / 2
    key, ft = ft.project(key, adapted, N_FINE_TUNE, N_COLLOC, N_COLLOC)
    after = rel_err(ft.space, MU_STAR)

    # the pre-trained space is untouched, bit for bit
    for a, b in zip(base_leaves, _leaves(base)):
        assert np.array_equal(a, b)
    # measured: 8.6e-2 -> 1.0e-2 (factor 8.2, deterministic for a fixed key);
    # asserted at a factor 4, a margin of 2 for other hardware or library versions.
    assert after < before / 4.0, (before, after)
