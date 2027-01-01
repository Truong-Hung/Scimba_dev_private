"""2D advection-diffusion-reaction for time-dependent kernel collocation.

Port of ``docs/examples/examples_jax/kernel/time_dependent/
advection_reaction_diffusion_2d_square_isotropic_diffusion.py``, with its
constants kept unchanged:

    du/dt - div(d*grad(u)) + b.grad(u) + c*u = f(x, y, t)   in [-1, 1]^2
    u = 0 on the boundary,   d = I,  b = (1, 0),  c = 1
    u(x, y, t) = exp(-alpha*t) * sin(pi*x) * sin(pi*y)

The sweeps are those of the convergence study ``examples/
comparative_studies_jax/kernel/
advection_reaction_diffusion_2d_square_isotropic_diffusion_convergence.py``
(the example itself now makes a single solve). The ``convergence`` parameter
splits the dataset in two, one per sweep (time or space), so that each plot
compares the Runge-Kutta schemes on a single sweep. The sweep of each scheme
is passed to the ``KernelTimeCollocation`` solver through ``args_for_init``,
and walked one value per benchopt iteration. The explicit Euler time sweep is
kept inside the narrow band of ``dt`` where its first order is visible (see
the study's docstring).
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.physical_models.elliptic_pde.general_elliptic import (
    GeneralEllipticResidual,
)

T_FINAL = 0.1
ALPHA = 1.0  # decay rate of the manufactured solution's time factor
BOUNDS = ((-1.0, 1.0), (-1.0, 1.0))

# Sweeps of the convergence study, values unchanged (each was checked there
# to be well conditioned). "time": fixed grid, the number of time steps is
# swept; "space": fixed number of time steps, the grid is swept.
TIME_CONVERGENCE = {
    "explicit_Euler": dict(n_points_per_dim=16, sigma_factor=3.0, nt=[20, 30, 50, 70]),
    "implicit_Euler": dict(n_points_per_dim=16, sigma_factor=3.0, nt=[2, 4, 8, 16, 32]),
    "Pareschi_Russo": dict(n_points_per_dim=16, sigma_factor=3.0, nt=[2, 3, 4, 6, 8]),
}
SPACE_CONVERGENCE = {
    "explicit_Euler": dict(
        n_points_per_dim=[6, 8, 10, 12, 14], sigma_factor=3.0, nt=2000
    ),
    "implicit_Euler": dict(
        n_points_per_dim=[6, 8, 10, 12, 14], sigma_factor=3.0, nt=2000
    ),
    "Pareschi_Russo": dict(
        n_points_per_dim=[6, 8, 10, 12, 14], sigma_factor=3.0, nt=32
    ),
}


def d_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Diffusion coefficient: d(x, y) = I (isotropic)."""
    return scimba.xp.eye(x.shape[0])


def b_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Advection velocity: b = (1, 0)."""
    return scimba.xp.array([1.0, 0.0])


def c_fn(x: scimba.xp.ndarray, mu=None) -> scimba.xp.ndarray:
    """Reaction coefficient: c = 1."""
    return 1.0


def u0(xy, mu=None):
    """Initial condition u(x, y, 0) = sin(pi*x) * sin(pi*y)."""
    x, y = xy[0:1], xy[1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


def u_exact(t, xy):
    """Exact solution u(x, y, t) = exp(-alpha*t) * sin(pi*x) * sin(pi*y)."""
    x, y = xy[0:1], xy[1:2]
    return (
        scimba.xp.exp(-ALPHA * t)
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    ).squeeze()


def f_source(xy: scimba.xp.ndarray, mu, t: float) -> scimba.xp.ndarray:
    """RHS of du/dt + A(u) = f, with A(u) = -div(d*grad(u)) + b.grad(u) + c*u."""
    x, y = xy[0:1], xy[1:2]
    decay = scimba.xp.exp(-ALPHA * t)
    u = decay * scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)
    du_dt = -ALPHA * u
    du_dx = (
        decay
        * scimba.xp.pi
        * scimba.xp.cos(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )
    diffusion_term = 2 * scimba.xp.pi**2 * u
    advection_term = du_dx
    reaction_term = u
    return du_dt + diffusion_term + advection_term + reaction_term


class Dataset(BaseDataset):
    name = "advection_reaction_diffusion_2d"
    parameters = {"convergence": ["time", "space"]}

    def get_data(self):
        domain = Square2D([BOUNDS[0], BOUNDS[1]], is_main_domain=True)
        spatial_residual_factory = lambda t: GeneralEllipticResidual(  # noqa: E731
            domain=domain,
            model_type="x_mu",
            f_rhs=lambda x, mu: f_source(x, mu, t),
            A=d_fn,
            b=b_fn,
            c=c_fn,
        )

        return dict(
            # The objective calls it ``pde``: for a time-discrete scheme the
            # physics is the spatial residual as a function of time.
            pde=spatial_residual_factory,
            u_exact_fn=u_exact,
            bounds=BOUNDS,
            args_for_init=dict(
                domain=domain,
                u0=u0,
                dirichlet_factory=lambda t: (lambda x, n, mu: scimba.xp.zeros(1)),
                t_final=T_FINAL,
                n_eval=60,
                convergence=self.convergence,
                sweeps=(
                    TIME_CONVERGENCE
                    if self.convergence == "time"
                    else SPACE_CONVERGENCE
                ),
            ),
            args_for_run={},
        )
