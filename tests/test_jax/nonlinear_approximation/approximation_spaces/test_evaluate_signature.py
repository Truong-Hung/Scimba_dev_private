"""``AbstractApproxSpace.evaluate``: one signature for the classical spaces.

Checked on ``ApproximationSpace`` (networks) against the projector's
``Evaluator``. The flow spaces and the DG spaces (``"x_dofsl"``: the dofs are
an ARGUMENT there) do not share these input names yet; they are deliberately
not part of this contract for now.
"""

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel


class _Empty(AbstractPhysicalModel):
    def __init__(self):
        super().__init__(
            main_domain=Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
        )
        self.physical_residuals = {}


def test_mlp_space_matches_the_projector_evaluator():
    net = MLP(in_size=3, out_size=2, hidden_sizes=[4], key=scimba.random.key(0))
    space = ApproximationSpace({"x": 2, "mu": 1}, [(net, "vec", 2)], model_type="x_mu")
    x = scimba.xp.linspace(0.0, 1.0, 10).reshape(5, 2)
    mu = scimba.xp.ones((5, 1))
    out = space.evaluate(x, mu)
    assert out.shape == (5, 2)
    ref = Evaluator(_Empty(), space).evaluate_variables(space, x, mu)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref))
    np.testing.assert_allclose(
        np.asarray(out[3]), np.asarray(space.evaluate_pointwise(x[3], mu[3]))
    )
