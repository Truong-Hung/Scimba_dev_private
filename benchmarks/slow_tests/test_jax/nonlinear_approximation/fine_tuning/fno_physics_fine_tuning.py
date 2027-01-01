"""Slow runs moved from tests/test_jax/nonlinear_approximation/fine_tuning/test_fno_physics_fine_tuning.py (each over 5 s); run by hand, not by pytest."""

import jax
import jax.numpy as jnp
import pytest
from test_jax.nonlinear_approximation.fine_tuning.test_fno_physics_fine_tuning import (
    ENG_MAX_ERROR,
    MIN_GAIN,
    N_COLLOC,
    N_EPOCHS,
    OOD_MODES,
    _Input,
    pretrained,
)

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning import (
    fine_tune,
    merge_adapters,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)


@pytest.mark.parametrize(
    "kwargs, optimizer",
    [
        ({"adapter": None, "spectral": "spectral_tucker"}, "SS-BFGS"),
        ({"adapter": "pissa", "r": 2}, "SS-BFGS"),
        ({"adapter": None, "spectral": "spectral_tucker"}, "ENG"),
    ],
    ids=["spectral_tucker", "pissa_r2", "spectral_tucker_eng"],
)
def bench_physics_fine_tuning(pretrained, kwargs, optimizer):
    base, sampler = pretrained
    new_input = _Input(OOD_MODES, 0)
    err_before = new_input.error(base)
    assert err_before > 0.5  # the pre-trained space does not solve this input
    leaves_before = [jnp.array(a) for a in jax.tree_util.tree_leaves(base)]

    ft = fine_tune(base, **kwargs)
    assert 0 < n_trainable(ft) < n_trainable(base) / 5
    projector = ContinuousBatchedProjector(
        [new_input.model], ft, sampler, optimizer=optimizer,
        **second_order_options(optimizer),
    )  # fmt: skip
    assert projector.optimizer.n_theta == n_trainable(ft)
    _, projector = projector.project(
        scimba.random.key(3), ft, N_EPOCHS, 1,
        n_colloc=N_COLLOC, n_bc_colloc=0, n_dl_colloc=0,
    )  # fmt: skip
    err_after = new_input.error(projector.space)
    assert err_after < err_before / MIN_GAIN, (err_before, err_after)
    if optimizer == "ENG":
        assert err_after < ENG_MAX_ERROR, err_after

    for a, b in zip(leaves_before, jax.tree_util.tree_leaves(base)):
        assert bool((a == b).all())  # the pre-trained space is untouched

    merged = merge_adapters(projector.space)
    assert n_trainable(merged) == n_trainable(base)
    assert abs(new_input.error(merged) - err_after) < 1e-8
