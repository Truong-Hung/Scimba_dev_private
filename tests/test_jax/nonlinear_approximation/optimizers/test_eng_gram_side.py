"""ENG on the (n_rows, n_rows) side: the same natural direction as the Gram's.

``G = A^T A + eps I`` (P, P) or ``K = A A^T + eps I`` (n_rows, n_rows):

- the analytic MSE gradient is ``A^T u``, and the push-through identity gives
  the Gram's direction exactly, with more parameters than rows or fewer;
- any other gradient (autodiff, ``grad_from_jactheta=False``) goes through
  Woodbury, exact up to a cancellation of ``~eps_mach ||A||^2 / eps``;
- ``gram_side="auto"`` takes the smaller side.
"""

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
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND


def _f_rhs(xy):
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def _eng(hidden, n_points, **kwargs):
    domain = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    key = scimba.random.key(0)

    net = MLP(in_size=2, out_size=1, hidden_sizes=hidden, key=key)
    space = ApproximationSpace({"x": 2}, [(net, "scalar", None)], model_type="x")
    model = LaplacianDirichletND(
        domain, lambda *args: _f_rhs(*args), bc="weak", model_type="x"
    )
    weights = {
        label: [1.0 + 6.0 * i] for i, label in enumerate(model.physical_residuals)
    }
    projector = Projector(
        model,
        space,
        sampler,
        optimizer="ENG",
        weights=weights,
        matrix_regularization=1e-3,
        **kwargs,
    )
    _, sample_dict = sampler.sample(key, n_points, n_points)
    return projector.optimizer, space, sample_dict


def _gap(x, y):
    return float(scimba.xp.linalg.norm(x - y) / scimba.xp.linalg.norm(y))


# [8, 8]: 105 parameters, 40 rows; [4, 4]: 37 parameters, 120 rows.


def test_woodbury_for_an_arbitrary_gradient():
    # grad_from_jactheta=False: the autodiff gradient goes through
    # `preconditioned_grad`, and Woodbury on the kernel side.
    directions = {}
    for side in ("params", "points"):
        opt, space, sample_dict = _eng(
            [8, 8], 20, gram_side=side, grad_from_jactheta=False
        )
        grad = scimba.random.normal(scimba.random.key(3), (opt.n_theta,))

        directions[side], _ = opt.preconditioned_grad(space, grad, sample_dict)
    # measured ~1e-12 at eps = 1e-3
    assert _gap(directions["points"], directions["params"]) < 1e-8
