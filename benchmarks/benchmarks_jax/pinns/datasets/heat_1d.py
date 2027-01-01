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
from scimba_jax.physical_models.temporal_pde.heat_equations import HeatND

N_COLLOC = 900
N_BC_COLLOC = 2000
N_IC_COLLOC = 2000

DOMAIN_T = (0.0, 1.0)
DOMAIN_X = [(0.0, 1.0)]


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Exact solution u(t, x) = exp(-t * pi^2) * sin(pi * x)."""
    return scimba.xp.exp(-(t * scimba.xp.pi**2)) * scimba.xp.sin(scimba.xp.pi * x)


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition, u(0, x) = exact_sol(0, x)."""
    t = scimba.xp.zeros_like(x)
    return exact_sol(t, x)


class Dataset(BaseDataset):
    name = "heat_1d"

    def get_data(self):
        key = scimba.random.key(0)

        dx = Segment1D(DOMAIN_X[0], is_main_domain=True)
        sampler = TensorizedSampler(
            [UniformTimeSampler(DOMAIN_T), DomainSampler(dx)],
            model_type="t_x",
            bc=True,
            ic=True,
        )
        model = HeatND(
            main_domain=dx,
            time_domain=DOMAIN_T,
            bc="weak",
            ic="weak",
            f_ic_rhs=lambda *args: f_init(*args),
        )
        nn = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key)
        space = ApproximationSpace(
            {"x": 1, "t": 1}, [(nn, "scalar", None)], model_type="t_x"
        )
        args_for_init = {"ANaGRAM": {"svd_threshold": 5e-4}}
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
    import timeit

    import matplotlib.pyplot as plt

    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.plots.plots_nd import (
        plot_abstract_approx_space,
    )

    N_EPOCHS = 200

    dx = Segment1D(DOMAIN_X[0], is_main_domain=True)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(DOMAIN_T),
            DomainSampler(dx),
        ],
        model_type="t_x",
        bc=True,
        ic=True,
    )

    model = HeatND(
        main_domain=dx,
        time_domain=DOMAIN_T,
        bc="weak",
        ic="weak",
        f_ic_rhs=lambda *args: f_init(*args),
    )

    key = scimba.random.key(0)

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key)

    space = ApproximationSpace(
        {"x": 1, "t": 1},
        [(nn, "scalar", None)],
        model_type="t_x",
    )
    # create the pinn
    print("\n\n")
    print("@@@@@@@@@@@@@@@ train with ANaGRAM @@@@@@@@@@@@@@@@@@@@@@")

    # weights_dict = {"interior": [1.0], "boundary": [10.0], "ic interior": [100.0]}

    pinn = Projector(model, space, sampler, optimizer="ANaGRAM", svd_threshold=5e-4)

    key, sample_dict = sampler.sample(key, N_COLLOC)
    loss0 = pinn.evaluate_loss(space, sample_dict)

    print("initial loss: ", loss0)

    start = timeit.default_timer()
    key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC, N_BC_COLLOC, N_IC_COLLOC)
    end = timeit.default_timer()

    print("best loss: ", pinn.best_loss)
    print("time for %d epochs: " % N_EPOCHS, end - start)

    plot_abstract_approx_space(
        pinn.space,
        dx,
        time_domain=DOMAIN_T,
        time_values=[0.0, 1e-3, 0.1],
        loss=pinn.losses,
        residual=pinn.model,
        solution=exact_sol,
        error=exact_sol,
        derivatives=["ux", "ut", "utx"],
        title="learning sol of 1D heat equation with TemporalPinns",
    )

    plt.show()
