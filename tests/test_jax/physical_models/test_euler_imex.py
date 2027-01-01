"""The IMEX parts of the steady Euler residual sum to the full residual.

The 1D parts were unreachable: both multiscale models asserted ``d == 2``.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.temporal_pde.euler import (
    SteadyEuler,
    SteadyExplicitMultiscaleEuler,
    SteadyImplicitMultiscaleEuler,
)


def _state(dim):
    """A smooth positive state ``(rho, q_1..q_d, E)``."""

    def w(theta, x):
        s = scimba.xp.sum(scimba.xp.sin(x))
        return scimba.xp.concatenate(
            [
                scimba.xp.array([1.5 + 0.3 * s]),
                0.2 * scimba.xp.cos(x),
                scimba.xp.array([2.0 + s * s]),
            ]
        )

    return ParamVecFunction(dim + 2, {"x": dim}, w, "x")


@pytest.mark.parametrize("dim", [1, 2])
def test_explicit_plus_implicit_is_the_full_residual(dim):
    domain = (
        Segment1D((0.0, 1.0), is_main_domain=True)
        if dim == 1
        else Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    )
    kwargs = dict(M=0.3, gamma=1.4, bc=None)
    models = [
        cls(domain, (0.0, 1.0), **kwargs)
        for cls in (
            SteadyEuler,
            SteadyExplicitMultiscaleEuler,
            SteadyImplicitMultiscaleEuler,
        )
    ]
    label = domain.get_label()
    net = MLP(in_size=dim, out_size=1, hidden_sizes=[2], key=scimba.random.key(0))
    space = ApproximationSpace({"x": dim}, [(net, "scalar", None)], model_type="x")
    x = scimba.random.uniform(scimba.random.key(1), (5, dim))
    full, explicit, implicit = (
        scimba.vmap(
            m.physical_residuals[label].construct_residual(_state(dim)), (None, 0)
        )(space, x)
        for m in models
    )
    assert scimba.xp.allclose(explicit + implicit, full, atol=1e-10, rtol=1e-10)
    assert scimba.xp.abs(full).max() > 1e-2  # a non-trivial residual
