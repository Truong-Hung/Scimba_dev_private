"""The grid line search must never SELECT a step that is not finite.

``scimba.xp.argmin`` follows NumPy on NaN and returns ITS index, so one point of the
logarithmic grid landing on a singular system used to be picked over every good
point beside it: the parameters came back ``nan`` and every later epoch reported
``nan`` too. It reads as a diverging optimiser and is a line search choosing the
one trial it should have rejected.

Measured where it was found: a dynamic DG basis on a five-patch disk, ENG,
loss 5.8 falling normally and then ``nan`` from one epoch to the next, with the
error on the solution ending WORSE than the classical scheme it started from.
"""

from __future__ import annotations

import jax
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

jax.config.update("jax_enable_x64", True)

N_COLLOC = 16


def f_rhs(xy):
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * xy[0:1])
        * scimba.xp.sin(scimba.xp.pi * xy[1:2])
    )


@pytest.fixture(scope="module")
def pinn():
    """The smallest ENG projector that has a logarithmic-grid line search."""
    key = scimba.random.key(0)

    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    space = ApproximationSpace(
        {"x": 2},
        [(MLP(in_size=2, out_size=1, hidden_sizes=[4, 4], key=key), "scalar", None)],
        model_type="x",
    )
    model = LaplacianDirichletND(domain, f_rhs, bc="weak", model_type="x")
    return Projector(model, space, TensorizedSampler([DomainSampler(domain)], bc=True))


def _linesearch_with_grid(optimizer, values):
    """The real line search, fed a grid of losses chosen by the test.

    Only the EVALUATION of the grid is replaced -- the selection, which is what
    is under test, is the shipped one.
    """
    n_steps = len(values)
    optimizer.nb_max_steps = n_steps
    etas = scimba.xp.linspace(0.1, 1.0, n_steps)

    def stub(search_direction, theta, frozen_params, sample_dict):
        thetas = theta[None, :] - search_direction[None, :] * etas[:, None]
        return {"total": scimba.xp.asarray(values)}, thetas, etas

    optimizer._build_eval_losses_on_logarithmic_grid = lambda: stub
    return optimizer._build_logarithmic_grid_linesearch(), etas


def _run(pinn, values):
    key, sample_dict = pinn.sampler.sample(scimba.random.key(1), N_COLLOC)

    optimizer = pinn.optimizer
    linesearch, etas = _linesearch_with_grid(optimizer, values)
    direction = scimba.xp.ones(optimizer.n_theta)
    eta, losses, _ = linesearch(pinn.space, direction, sample_dict)
    return float(eta), float(losses["total"]), etas


def test_an_infinite_grid_point_is_not_chosen_either(pinn):
    eta, loss, etas = _run(pinn, [3.0, scimba.xp.inf, 0.5])
    assert eta == pytest.approx(float(etas[2]))
    assert loss == pytest.approx(0.5)


def test_an_all_non_finite_grid_falls_back_on_the_smallest_step(pinn):
    """Nothing is acceptable, so take the most conservative step of the grid.

    The parameters still come out non-finite -- there was no good step to be
    had -- but the CHOICE is the defensible one, and the grid is ordered
    increasingly, so index 0 is the shortest step.
    """
    eta, _, etas = _run(pinn, [scimba.xp.nan, scimba.xp.inf, scimba.xp.nan])
    assert eta == pytest.approx(float(etas[0]))
