# %%
r"""Solves the heat equation in d dimensions using a PINN.

.. math::

    \partial_t u - \Delta u & = 0 in \Omega \times (0, T) \\
    u & = 0 on \partial \Omega \times (0, T) \\
    u & = u_0 on \Omega \times {0}

where :math:`u: \Omega \times (0, T) \to \mathbb{R}` is the unknown function,
:math:`\Omega = (-1, 1)^d` is the spatial domain (``DIMENSION = 2`` by default) and
:math:`(0, T)` is the time domain. Homogeneous Dirichlet boundary conditions are
prescribed, and the initial condition is a product of sines, so that
:math:`u(t, x) = e^{-d \pi^2 t} \prod_i \sin(\pi x_i)`; :math:`T` is chosen so that
the amplitude falls to 0.2.

Strong boundary and initial conditions are used, through the post-processing
:math:`u = u_0(x) + t \prod_i (1 - x_i^2)\, N_\theta(t, x)`. The PINN is trained with
the energy natural gradient optimizer, and the relative :math:`L^2` and
:math:`L^\infty` errors at the final time are printed.
"""

import timeit

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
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
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.temporal_pde.heat_equations import HeatND
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_space,
)

DIMENSION = 2

N_COLLOC = 1500 * (DIMENSION + 1)
N_EPOCHS = 50 * 5 + 250 + 50 * (DIMENSION + 1)

X_MIN, X_MAX = -1.0, 1.0
DOM_X = HypercubeND([(X_MIN, X_MAX)] * DIMENSION, is_main_domain=True)

FINAL_AMPLITUDE = 0.2
FINAL_TIME = (-scimba.xp.log(FINAL_AMPLITUDE) / (DIMENSION * scimba.xp.pi**2)).item()
DOM_T = (0.0, FINAL_TIME)

SAMPLER = TensorizedSampler(
    [UniformTimeSampler(DOM_T), DomainSampler(DOM_X)],
    model_type="t_x",
    bc=False,
    ic=False,
)


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    sines = scimba.xp.prod(scimba.xp.sin(scimba.xp.pi * x), axis=-1, keepdims=True)
    exp = scimba.xp.exp(-t * DIMENSION * scimba.xp.pi**2)
    return exp * sines


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return exact_sol(0, x)


def post_processing(
    approx: scimba.xp.ndarray, t: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    phi = scimba.xp.prod((x - X_MIN) * (X_MAX - x), axis=-1, keepdims=True)
    return f_init(x) + t * approx * phi


# %% create and train the PINN

# create the model
model = HeatND(
    main_domain=DOM_X,
    time_domain=DOM_T,
    bc="strong",
    ic="strong",
    f_ic_rhs=lambda *args: f_init(*args),
)

# create the approximation space
key = scimba.random.key(0)

nn = MLP(
    in_size=DIMENSION + 1, out_size=1, hidden_sizes=[12] * (DIMENSION + 1), key=key
)

space = ApproximationSpace(
    {"x": DIMENSION, "t": 1},
    [(nn, "scalar", None)],
    model_type="t_x",
    post_processing=post_processing,
)

pinn = Projector(model, space, SAMPLER)

start = timeit.default_timer()
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC)
end = timeit.default_timer()

# %% exploit the results


def get_t_eval(t, x):
    return scimba.xp.ones((x.shape[0], 1)) * t


def compute_relative_error(space, key, t=FINAL_TIME, n_error=150_000):
    key, subkey = scimba.random.split(key)

    key, sample = SAMPLER.sample(subkey, n_error)
    _, x = sample["interior"]
    t = get_t_eval(t, x)

    variables = space.create_variables()
    all_together = ParamVecFunction.cat(variables)
    batched_func = all_together.vmap_on_physical_variables()
    u_pred = scimba.device_get(batched_func(space, t, x))

    u_exact = exact_sol(t, x)
    error = scimba.xp.abs(u_pred - u_exact)

    relative_l2 = scimba.xp.sqrt(scimba.xp.mean(error**2)) / scimba.xp.sqrt(
        scimba.xp.mean(u_exact**2)
    )
    relative_linf = scimba.xp.max(error) / scimba.xp.max(scimba.xp.abs(u_exact))

    return relative_l2, relative_linf, key


l2, linf, key = compute_relative_error(pinn.space, key)
print(f"PINN: relative L2 error = {l2:.2e}, relative Linf error = {linf:.2e}")


if DIMENSION <= 2:
    plot_abstract_approx_space(
        pinn.space,
        DOM_X,
        time_domain=DOM_T,
        time_values=(DOM_T[0], DOM_T[1] / 2, DOM_T[1]),
        loss=pinn.losses,
        solution=exact_sol,
        error=exact_sol,
        title="learning sol of %uD heat equation with TemporalPinns" % DIMENSION,
    )
    plt.show()

# %%
