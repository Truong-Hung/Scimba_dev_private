import jax

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain
from scimba_jax.domains.meshless_domains.domains_2d import Circle2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.initial_residuals import (
    ProjectionResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)

CENTER = scimba.xp.array((0.0, 0.0))
RADIUS = 1.0


def test_projection_residual_construct_residual():
    """Test construct_residual of ProjectionResidual."""

    domain_xy = Circle2D(CENTER, RADIUS)
    boundaries: dict[str, SurfacicDomain] = {"circle": domain_xy}
    model_type = "t_x_mu"

    initial = ProjectionResidual(domain=boundaries, model_type=model_type)

    N_COLLOC = 10
    key = scimba.random.key(0)

    theta = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, N_COLLOC)
    xy = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T
    # n = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T - CENTER
    mu = scimba.xp.zeros((N_COLLOC, 0))
    t0 = scimba.xp.zeros((N_COLLOC, 1))

    nn = MLP(in_size=3, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace(
        {"x": 2, "t": 1}, [(nn, "scalar", None)], model_type="t_x_mu"
    )
    rho = space.create_variables()

    rho_batched = scimba.vmap(rho[0], in_axes=(None, 0, 0, 0))

    rho_initial = initial.pre_processed_construct_residual(*rho)

    assert rho_initial.f_type == "x_mu"

    rho_initial_batched = scimba.vmap(rho_initial, in_axes=(None, 0, 0))

    assert scimba.xp.all(
        rho_initial_batched(space, xy, mu) == rho_batched(space, t0, xy, mu)
    )


def test_initial_residual_default_time_domain_is_a_tuple():
    """The default initial time builds (``(0.0)`` was a float and raised)."""
    from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
    from scimba_jax.physical_models.abstract_residuals import InitialResidual

    class _Identity(InitialResidual):
        def construct_residual(self, *rho, precomputed=None):
            return rho[0]

    residual = _Identity(domain=Disk2D(CENTER, RADIUS, is_main_domain=True))
    assert residual.time_domain == (0.0,)
