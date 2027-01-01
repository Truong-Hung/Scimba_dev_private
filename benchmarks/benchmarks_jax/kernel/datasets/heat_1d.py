"""1D heat equation for time-dependent kernel collocation.

Port of ``docs/examples/examples_jax/kernel/time_dependent/heat_1d_segment.py``,
with its constants kept unchanged:

    du/dt - u_xx = 0   on  [0, 1],     u = 0 on the boundary
    u(x, 0) = sin(pi x),   u(x, t) = exp(-pi^2 t) sin(pi x)

The sweeps are those of the convergence study
``examples/comparative_studies_jax/kernel/heat_1d_segment_convergence.py``
(the example itself now makes a single solve). The ``convergence``
parameter splits the dataset in two, one per sweep (time or space), so that
each plot compares the Runge-Kutta schemes on a single sweep. The sweep of
each scheme is passed to the
``KernelTimeCollocation`` solver through ``args_for_init``, and walked one
value per benchopt iteration.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianResidual

T_FINAL = 0.1
BOUNDS = ((0.0, 1.0),)

# Sweeps of the convergence study, values unchanged (each was checked there
# to be well conditioned). "time": fixed grid, the number of
# time steps is swept; "space": fixed number of time steps, the grid is swept.
TIME_CONVERGENCE = {
    "explicit_Euler": dict(
        n_points_per_dim=20, sigma_factor=3.0, nt=[128, 256, 512, 1024]
    ),
    "implicit_Euler": dict(n_points_per_dim=20, sigma_factor=3.0, nt=[2, 4, 8, 16]),
    "Pareschi_Russo": dict(n_points_per_dim=20, sigma_factor=3.0, nt=[2, 4, 8, 16]),
}
SPACE_CONVERGENCE = {
    "explicit_Euler": dict(n_points_per_dim=[4, 8, 12, 16], sigma_factor=3.0, nt=40000),
    "implicit_Euler": dict(n_points_per_dim=[4, 8, 12, 16], sigma_factor=3.0, nt=40000),
    "Pareschi_Russo": dict(n_points_per_dim=[8, 16, 24, 32], sigma_factor=3.0, nt=256),
}


def u0(x, mu=None):
    """Initial condition u(x, 0) = sin(pi x)."""
    return scimba.xp.sin(scimba.xp.pi * x)


def u_exact(t, x):
    """Exact solution u(x, t) = exp(-pi^2 t) sin(pi x)."""
    return scimba.xp.exp(-(scimba.xp.pi**2) * t) * scimba.xp.sin(scimba.xp.pi * x)


class Dataset(BaseDataset):
    name = "heat_1d"
    parameters = {"convergence": ["time", "space"]}

    def get_data(self):
        domain = Segment1D(scimba.xp.array([list(BOUNDS[0])]), is_main_domain=True)
        # Time-independent data (homogeneous heat equation, zero boundary): the
        # same residual is reused at every stage and every time step.
        spatial_residual_factory = lambda t: LaplacianResidual(  # noqa: E731
            domain=domain, f_rhs=lambda x, mu: scimba.xp.zeros(())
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
                n_eval=400,
                convergence=self.convergence,
                sweeps=(
                    TIME_CONVERGENCE
                    if self.convergence == "time"
                    else SPACE_CONVERGENCE
                ),
            ),
            args_for_run={},
        )
