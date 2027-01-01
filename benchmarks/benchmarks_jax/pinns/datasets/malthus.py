r"""Malthus equation benchmark: u'(t) = u(t) on [t_0, t_1], u(t_0) = a.

Pure ODE dataset (``model_type="t"``, no spatial domain): the initial
condition is enforced weakly, so the two loss terms are the interior residual
u' - u and the initial residual u(t_0) - a.

Ported from ``examples/examples_jax/pinns/odes/malthus_equation.py``; the
constants (time domain, initial value, network sizes, collocation counts) are
kept identical to the example so both can be compared.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
    InitialResidual,
    InteriorResidual,
)

N_COLLOC = 150
N_IC_COLLOC = 1

DOMAIN_T = (0.0, 1.0)
IC_T = 0.0
IC_V = 1.0

HIDDEN_LAYER_SIZES = [8, 8]


def exact_sol(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Exact solution u(t) = a * exp(t - t_0).

    Args:
        t: The times at which the solution is evaluated.

    Returns:
        The exact solution at t.
    """
    return IC_V * scimba.xp.exp(t - IC_T)


class InitialValueResidual(InitialResidual):
    """Initial residual u(t_0) - a.

    Args:
        time_value: The initial time t_0.
        value: The prescribed value a at t_0.
    """

    def __init__(self, time_value: float = 0.0, value: float = 0.0):
        super().__init__(
            domain=None,
            time_domain=(time_value,),
            size=1,
            model_type="t",
            f_rhs=None,
        )
        self.value = value

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the residual u(t_0) - a.

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The initial residual as a scalar function.
        """
        rho = vars[0]
        assert isinstance(rho, ParamScalarFunction)
        return rho.set_t_0(self.time_domain[0]) - self.value


class MalthusResidual(InteriorResidual):
    """Interior residual u'(t) - u(t).

    Args:
        time_domain: The time interval.
        f_rhs: Optional source term.
    """

    def __init__(
        self,
        time_domain: tuple[float, ...],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
    ):
        super().__init__(
            domain=None,
            size=1,
            model_type="t",
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Return the residual u'(t) - u(t).

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The interior residual as a scalar function.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)
        return u.d_t() - u


class MalthusEquation(AbstractPhysicalModel):
    """Malthus equation u'(t) = u(t) with a weakly enforced initial condition.

    Args:
        time_domain: The time interval.
        f_rhs: Optional source term.
        ic: ``"weak"`` to add the initial residual, anything else to skip it.
        ic_t: The initial time t_0.
        ic_v: The prescribed value a at t_0.
    """

    def __init__(
        self,
        time_domain: tuple[float, float],
        f_rhs: NDARRAYS_FUNC_TYPE | None = None,
        ic: str = "weak",
        ic_t: float = 0.0,
        ic_v: float = 1.0,
    ):
        super().__init__(main_domain=None, time_domain=time_domain)
        self.physical_residuals = {
            "interior": MalthusResidual(time_domain=self.time_domain, f_rhs=f_rhs),
        }
        if ic == "weak":
            self.physical_residuals["ic interior"] = InitialValueResidual(
                time_value=ic_t, value=ic_v
            )


class Dataset(BaseDataset):
    """The Malthus equation benchmark dataset."""

    name = "malthus"

    def get_data(self):
        """Build the model, the approximation space and the sampler.

        Returns:
            The dictionary passed to the objective.
        """
        key = scimba.random.key(0)

        sampler = TensorizedSampler(
            [UniformTimeSampler(DOMAIN_T)],
            model_type="t",
            bc=False,
            ic=True,
        )
        nn = MLP(in_size=1, out_size=1, hidden_sizes=HIDDEN_LAYER_SIZES, key=key)
        space = ApproximationSpace({"t": 1}, [(nn, "scalar", None)], model_type="t")
        model = MalthusEquation(DOMAIN_T, ic_t=IC_T, ic_v=IC_V)
        # Values chosen by sweeping each one at the longest horizon the
        # Makefile runs (512 epochs) over 4 seeds: both are on the plateau of
        # their sweep, i.e. loosening them degrades the final loss (ANaGRAM
        # 1e-2 -> 2e-8, ENG 1e-4 -> 4e-9) while tightening them buys nothing.
        args_for_init = {
            "ANaGRAM": {"svd_threshold": 1e-5},
            "ENG": {"matrix_regularization": 1e-7},
            "MFENG": {"matrix_regularization": 1e-7},
        }
        args_for_run = {
            "n_colloc": N_COLLOC,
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

    N_EPOCHS = 150
    N_VISU = 128
    OPTIMIZER = "ENG"

    data = Dataset().get_data()
    model, space, sampler = data["model"], data["space"], data["sampler"]

    print("\n\n")
    print("@@@@@@@@@@@@@@@ train with %s @@@@@@@@@@@@@@@@@@@@@@" % OPTIMIZER)

    pinn = Projector(
        model,
        space,
        sampler,
        optimizer=OPTIMIZER,
        **data["args_for_init"].get(OPTIMIZER, {}),
    )

    key = scimba.random.key(0)

    key, sample_dict = sampler.sample(key, N_COLLOC, n_ic=N_IC_COLLOC)
    print("initial loss: ", pinn.evaluate_loss(space, sample_dict))

    start = timeit.default_timer()
    key, pinn = pinn.project(key, space, N_EPOCHS, **data["args_for_run"])
    end = timeit.default_timer()

    print("best loss: ", pinn.best_loss)
    print("time for %d epochs: " % N_EPOCHS, end - start)

    t = scimba.xp.linspace(DOMAIN_T[0], DOMAIN_T[1], N_VISU)[..., None]
    u_pred = pinn.evaluate(t)
    u_exact = exact_sol(t)
    abs_error = scimba.xp.abs(u_pred - u_exact)
    l2_error = scimba.xp.sqrt(scimba.xp.sum(abs_error**2)) / N_VISU

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    pinn.losses.plot(axes[0])
    axes[1].plot(t, u_pred, label="approximate sol.")
    axes[1].plot(t, u_exact, linestyle=":", label="exact sol.")
    axes[1].set_title("Exact and approximated solutions.")
    axes[1].legend()
    axes[2].plot(t, abs_error, label="absolute error")
    axes[2].set_title("L2 error: %.2e" % l2_error)
    axes[2].legend()
    plt.show()
