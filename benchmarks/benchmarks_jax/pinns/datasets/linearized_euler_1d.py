r"""1D linearized Euler equations, with weak boundary and initial conditions.

.. math::

    \partial_t p + \partial_x u & = 0 \\
    \partial_t u + \partial_x p & = 0

on :math:`\Omega = (-1, 3)` and :math:`t \in (0, 0.5)`, with the exact solution
made of two counter-propagating Gaussians (the Riemann invariants
:math:`p \pm u`). Both the boundary and the initial conditions are enforced
weakly, so the loss carries three terms.

Ported from ``examples/examples_jax/pinns/time_dependent_pdes/
hyperbolic_systems/linearized_euler_1d_check_architectures.py``, with its
constants unchanged.

The dataset itself carries an MLP. The architecture comparison of that example
(MLP vs ResNet vs PirateNet) is obtained by running the ``PINN-net`` solver on
it: that solver rebuilds the space around the architecture it is asked for,
using this one as a template.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.temporal_pde.linearized_euler import LinearizedEuler

N_COLLOC = 1000
N_BC_COLLOC = 2000
N_IC_COLLOC = 2000

T_MIN, T_MAX = 0.0, 0.5
DOMAIN_T = (T_MIN, T_MAX)
DOMAIN_X = [(-1.0, 3.0)]

HIDDEN_LAYER_SIZES = [32, 32]


def exact_solution(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Two counter-propagating Gaussians, as Riemann invariants p +/- u.

    Args:
        t: The times at which the solution is evaluated.
        x: The positions at which the solution is evaluated.

    Returns:
        The exact solution (p, u) at (t, x).
    """
    d = 0.02
    coeff = 1 / (4 * scimba.xp.pi * d) ** 0.5
    p_plus_u = coeff * scimba.xp.exp(-((x - t - 1) ** 2) / (4 * d))
    p_minus_u = coeff * scimba.xp.exp(-((x + t - 1) ** 2) / (4 * d))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return scimba.xp.concatenate((p, u), axis=-1)


def initial_solution(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition, (p, u)(0, x) = exact_solution(0, x).

    Args:
        x: The positions at which the initial condition is evaluated.

    Returns:
        The initial condition at x.
    """
    return exact_solution(scimba.xp.zeros_like(x), x)


class Dataset(BaseDataset):
    """The 1D linearized Euler benchmark dataset."""

    name = "linearized_euler_1d"

    def get_data(self):
        """Build the model, the approximation space and the sampler.

        Returns:
            The dictionary passed to the objective.
        """
        key = scimba.random.key(0)

        dx = Segment1D(DOMAIN_X[0], is_main_domain=True)
        sampler = TensorizedSampler(
            [UniformTimeSampler(DOMAIN_T), DomainSampler(dx)],
            model_type="t_x",
        )
        model = LinearizedEuler(
            main_domain=dx,
            time_domain=DOMAIN_T,
            f_ic_rhs=lambda *args: initial_solution(*args),
        )
        nn = MLP(
            in_size=2,
            out_size=2,
            hidden_sizes=HIDDEN_LAYER_SIZES,
            activation="tanh",
            key=key,
        )
        space = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="t_x")
        args_for_init = {
            "ANaGRAM": {"svd_threshold": 1e-2},
            "ENG": {"matrix_regularization": 1e-6},
            "MFENG": {"matrix_regularization": 1e-6},
        }
        args_for_run = {
            "n_colloc": N_COLLOC,
            "n_bc_colloc": N_BC_COLLOC,
            "n_ic_colloc": N_IC_COLLOC,
        }
        return dict(
            model=model,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )


if __name__ == "__main__":
    import os
    import sys
    import timeit

    import matplotlib.pyplot as plt

    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces

    # The architectures live in the PINN-net solver, which is what the benchmark
    # exercises; this block reuses them so that running the dataset by hand
    # reproduces the figure of the original example. Running this file as a
    # script only puts `datasets/` on the path, hence the insert.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from solvers.pinn_network import make_space

    N_EPOCHS = 50
    OPTIMIZER = "ENG"
    NETWORKS = ["MLP", "ResNet", "PirateNet"]

    data = Dataset().get_data()
    model, sampler = data["model"], data["sampler"]
    dx = model.main_domain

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
        dx,
        components=[0, 1],
        time_domains=DOMAIN_T,
        time_values=[T_MAX],
        residual=tuple(p.model for p in pinns),
        solution=exact_solution,
        error=exact_solution,
        title="Solving LinearizedEuler with TemporalPinns",
        titles=tuple(NETWORKS),
    )
    plt.show()
