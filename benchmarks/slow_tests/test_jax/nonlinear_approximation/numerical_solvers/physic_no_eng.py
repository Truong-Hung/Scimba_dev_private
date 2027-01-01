"""Slow runs moved from tests/test_jax/nonlinear_approximation/numerical_solvers/test_physic_no_eng.py (each over 5 s); run by hand, not by pytest."""

import itertools

import jax
import jax.numpy as jnp
import pytest
from test_jax.nonlinear_approximation.numerical_solvers.test_physic_no_eng import (
    EPS,
    N_BC,
    N_COLLOC,
    N_DL,
    N_MODELS,
    _dense_system,
    _packed_with,
    _sample,
    _setup,
)

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
    pack_batched_pdes,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import scaled_system


def bench_subsampled_rows_are_unbiased():
    """Mean of |b|^2 over every draw = the full loss (exact enumeration).

    2 models, 4 interior points, 2 rows per model: the 6 x 6 pairs of subsets
    are enumerated. Measured gap ~1e-16 relative.
    """
    pdes, space, sampler = _setup()
    projector = ContinuousBatchedProjector(
        pdes, space, sampler, optimizer="ENG", points_per_model={"interior": 2}
    )
    key, batched_pdes, _ = projector.sample_physical_models(scimba.random.key(1), 2)
    _, sample_dict = projector.sample_physical_domain(key, batched_pdes, 4, 3, 0, 5)
    full = projector.losses_function(space, sample_dict, batched_pdes)["total"]
    optimizer = projector.optimizer
    subsets = list(itertools.combinations(range(4), 2))
    values = []
    for a in subsets:
        for b in subsets:
            indices = {"interior": jnp.array([a, b])}
            packed = _packed_with(projector, sample_dict, batched_pdes, indices)
            assert optimizer._n_rows(packed) == 2 * (2 + 3 + 5)
            rhs = scaled_system(optimizer, space, packed, with_jac=False)[1]
            values.append(rhs @ rhs)
    assert abs(float(jnp.mean(jnp.array(values)) - full) / float(full)) < 1e-12


@pytest.mark.parametrize("batchable_args", [False, True])
@pytest.mark.parametrize("side", ["params", "points"])
def bench_eng_direction_is_dense_gauss_newton(side, batchable_args):
    pdes, space, sampler = _setup(batchable_args)
    projector = ContinuousBatchedProjector(
        pdes, space, sampler, optimizer="ENG", gram_side=side,
        matrix_regularization=EPS,
    )  # fmt: skip
    sample_dict, batched_pdes = _sample(projector)
    packed = pack_batched_pdes(sample_dict, batched_pdes)
    optimizer = projector.optimizer

    theta, r, jac = _dense_system(projector, space, sample_dict, batched_pdes)
    loss = projector.losses_function(space, sample_dict, batched_pdes)["total"]
    assert float(abs(r @ r - loss) / loss) < 1e-12
    assert optimizer._n_rows(packed) == r.size == N_MODELS * (N_COLLOC + N_BC + N_DL)
    assert optimizer._on_points_side(packed) == (side == "points")

    grad, direction, _ = jax.jit(optimizer.grad_and_precond_grad)(space, packed)
    grad_ref = 2.0 * jac.T @ r
    gram = jac.T @ jac + EPS * jnp.eye(theta.size)
    direction_ref = jnp.linalg.solve(gram, grad_ref)
    assert jnp.linalg.norm(grad - grad_ref) / jnp.linalg.norm(grad_ref) < 1e-12
    err = jnp.linalg.norm(direction - direction_ref) / jnp.linalg.norm(direction_ref)
    assert err < 1e-9, err
