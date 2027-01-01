"""Slow runs moved from tests/test_jax/nonlinear_approximation/optimizers/test_anagram.py (each over 5 s); run by hand, not by pytest."""

import pytest
from test_jax.nonlinear_approximation.optimizers.test_anagram import (
    _projector,
    _relative_gap,
)

import scimba


@pytest.mark.parametrize("optimizer", ["ANaGRAM", "RATATAM-LM"])
def bench_one_step_is_the_same_with_either_solver(optimizer):
    steps = []
    for solver in ("svd", "gram"):
        projector, space, sample_dict = _projector(
            optimizer, solver=solver, svd_threshold=1e-4, relative_threshold=True
        )
        _, new_space, _ = projector.optimizer.update(space, sample_dict)
        partition = projector.optimizer.partition
        steps.append(
            scimba.ravel(partition(new_space)[0])[0]
            - scimba.ravel(partition(space)[0])[0]
        )
    assert float(scimba.xp.linalg.norm(steps[0])) > 0.0
    # measured 8e-9 (ANaGRAM), 3e-15 (RATATAM-LM)
    assert _relative_gap(steps[1], steps[0]) < 1e-6


def bench_rows_are_the_weighted_loss():
    projector, space, sample_dict = _projector("ANaGRAM")
    opt = projector.optimizer
    rows, residual = opt._system(space, sample_dict)

    active, frozen = opt.partition(space)
    theta, unravel = scimba.ravel(active)

    def loss(t):
        trial = opt.combine(unravel(t), frozen)
        return projector.losses_function(trial, sample_dict)["total"]

    assert float(scimba.xp.sum(residual**2)) == pytest.approx(
        float(loss(theta)), rel=1e-12
    )
    assert scimba.xp.allclose(
        2.0 * rows.T @ residual, scimba.grad(loss)(theta), rtol=1e-10
    )
