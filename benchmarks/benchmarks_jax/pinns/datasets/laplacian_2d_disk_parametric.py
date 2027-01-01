r"""2D parametric Poisson problem on the unit disk, with Dirichlet BCs.

.. math::

    -\mu_1 \Delta u & = f \text{ in } \Omega \times M \\
    u & = g \text{ on } \partial \Omega \times M

with :math:`\Omega` the unit disk, :math:`u(x_1, x_2, \mu) =
\mu_1 \exp(-\mu_2 (x_1^2 + x_2^2))` and :math:`\mu \in [1, 2] \times
[0.1, 0.5]`. The boundary condition is enforced strongly by the
post-processing, so the only loss term is the interior residual.

Ported from ``examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/
laplacian_2d_disk_parametric.py``, with its constants unchanged.

The dataset itself carries the MLP of the example. The architecture
comparison of that example (MLP vs ResNet vs PirateNet) is obtained by
running the ``PINN-net`` solver on it: that solver rebuilds the space around
the architecture it is asked for, using this one as a template.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual

N_COLLOC = 1000

DOMAIN_CENTER = (0.0, 0.0)
DOMAIN_RADIUS = 1.0
DOMAIN_MU = [(1.0, 2.0), (0.1, 0.5)]
HIDDEN_LAYER_SIZES = [20, 20, 20]


def f_rhs(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """RHS such that u(x, mu) = mu_1 * exp(-mu_2 * |x|^2).

    Args:
        xy: The spatial coordinates.
        mu: The parameters.

    Returns:
        The right-hand side at (xy, mu).
    """
    x1, x2 = xy[0:1], xy[1:2]
    mu1, sigma = mu[0:1], mu[1:2]
    a = x1**2 + x2**2
    return -4 * mu1**2 * sigma * (-1.0 + sigma * a) * scimba.xp.exp(-sigma * a)


def exact_sol(xy: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Exact solution u(x, mu) = mu_1 * exp(-mu_2 * |x|^2).

    Args:
        xy: The spatial coordinates.
        mu: The parameters.

    Returns:
        The exact solution at (xy, mu).
    """
    x1, x2 = xy[..., 0:1], xy[..., 1:2]
    mu1, sigma = mu[..., 0:1], mu[..., 1:2]
    return mu1 * scimba.xp.exp(-sigma * (x1**2 + x2**2))


def post_processing(
    inputs: scimba.xp.ndarray, x: scimba.xp.ndarray, mu: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Enforce the Dirichlet BC strongly: multiply by |x|^2 - 1 and lift.

    Args:
        inputs: The raw network output.
        x: The spatial coordinates.
        mu: The parameters.

    Returns:
        The post-processed network output.
    """
    x1, x2 = x[0:1], x[1:2]
    mu1, sigma = mu[0:1], mu[1:2]
    phi = x1**2 + x2**2 - 1.0
    boundary_value = mu1 * scimba.xp.exp(-sigma)
    return inputs * phi + boundary_value


class Laplacian2DDirichletStrongForm2ParamsResidual(InteriorResidual):
    """``-mu_1 * laplacian(u) = f``: only the first parameter is a diffusivity.

    Args:
        domain: The interior volumetric domain.
        f_rhs: The source term.
    """

    def __init__(self, domain, f_rhs):
        super().__init__(domain=domain, size=1, model_type="x_mu", f_rhs=f_rhs)

    def construct_residual(self, *vars):
        """Return the residual -mu_1 * laplacian(u).

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The interior residual as a scalar function.
        """
        rho = vars[0]
        lap = rho.laplacian("x")
        return -lap * (lambda x, mu: mu[0:1])


class Laplacian2DDirichletStrongForm2Params(AbstractPhysicalModel):
    """Strong-form Dirichlet BC: no boundary residual, enforced by post_processing.

    Args:
        main_domain: The volumetric domain.
        f_rhs: The source term.
    """

    def __init__(self, main_domain, f_rhs):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            "interior": Laplacian2DDirichletStrongForm2ParamsResidual(
                main_domain, f_rhs
            ),
        }


class Dataset(BaseDataset):
    """The parametric Poisson-on-a-disk benchmark dataset."""

    name = "laplacian_2d_disk_parametric"

    def get_data(self):
        """Build the model, the approximation space and the sampler.

        Returns:
            The dictionary passed to the objective.
        """
        key = scimba.random.key(0)

        domain_x = Disk2D(DOMAIN_CENTER, DOMAIN_RADIUS, is_main_domain=True)
        sampler = TensorizedSampler(
            [DomainSampler(domain_x), UniformParametricSampler(DOMAIN_MU)], bc=False
        )
        model = Laplacian2DDirichletStrongForm2Params(domain_x, f_rhs)
        nn = MLP(
            in_size=4,
            out_size=1,
            hidden_sizes=HIDDEN_LAYER_SIZES,
            activation="tanh",
            key=key,
        )
        space = ApproximationSpace(
            {"x": 2, "mu": 2},
            [(nn, "scalar", 1)],
            model_type="x_mu",
            post_processing=post_processing,
        )
        args_for_init = {
            "ANaGRAM": {"svd_threshold": 1e-2},
            "ENG": {"matrix_regularization": 1e-6},
            "MFENG": {"matrix_regularization": 1e-6},
        }
        args_for_run = {"n_colloc": N_COLLOC}
        return dict(
            model=model,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )


if __name__ == "__main__":
    # The architectures live in the PINN-net solver, which is what the
    # benchmark exercises; this block reuses them so that running the dataset
    # by hand reproduces the figure of the original example. Running this file
    # as a script only puts `datasets/` on the path, hence the insert.
    import os
    import sys
    import timeit

    import matplotlib.pyplot as plt

    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from solvers.pinn_network import make_space

    N_EPOCHS = 500
    OPTIMIZER = "ENG"
    NETWORKS = ["MLP", "ResNet", "PirateNet"]

    data = Dataset().get_data()
    model, sampler = data["model"], data["sampler"]
    domain_x = model.main_domain

    key = scimba.random.key(0)

    pinns = []
    for network in NETWORKS:
        print("\n\n")
        print("@@@@@@@@@@@@@@@ train a %s @@@@@@@@@@@@@@@@@@@@@" % network)
        key, key_net = scimba.random.split(key)
        space = make_space(network, data["space"], key_net)
        pinn = Projector(
            model,
            space,
            sampler,
            optimizer=OPTIMIZER,
            **data["args_for_init"].get(OPTIMIZER, {}),
        )
        start = timeit.default_timer()
        key, pinn = pinn.project(key, space, N_EPOCHS, **data["args_for_run"])
        end = timeit.default_timer()
        print("best loss: ", pinn.best_loss)
        print("time for %d epochs: " % N_EPOCHS, end - start)
        pinns.append(pinn)

    plot_abstract_approx_spaces(
        tuple(p.space for p in pinns),
        (domain_x,),
        (DOMAIN_MU,),
        loss=tuple(p.losses for p in pinns),
        residual=tuple(p.model for p in pinns),
        error=exact_sol,
        draw_contours=True,
        n_drawn_contours=20,
        parameters_values="mean",
        title="Solving a parametric Poisson problem on the unit disk",
        titles=tuple(NETWORKS),
    )
    plt.show()
