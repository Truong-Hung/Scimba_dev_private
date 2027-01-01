"""Base class of the time-steppers that train a network.

Used by ``DiscretePINN``: fits the initial condition
and updates the space immutably.
"""

from __future__ import annotations

import copy
from typing import Callable

from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DEFAULT_N_BC_COLLOC,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    KEY_TYPE,
    Projector,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import ProjectorLosses
from scimba_jax.physical_models.function_approximator.function_approximator import (
    FunctionApproximator,
)
from scimba_jax.time_discrete.abstract_time_discrete_solver import (
    AbstractTimeDiscreteSolver,
)


class AbstractTimeDiscreteNonlinearSolver(AbstractTimeDiscreteSolver):
    """Common initial-condition-fitting skeleton for trained time-dependent solvers.

    A subclass must set ``main_domain``, ``sampler``, ``out_size`` and
    ``model_type`` before :meth:`initialize` is called.

    Attributes:
        space: The approximation space holding the current solution, ``None``
            until :meth:`initialize` runs.
        losses: The loss history of the fit, ``None`` until :meth:`initialize`
            runs.
    """

    space: AbstractApproxSpace | None = None
    losses: ProjectorLosses | None = None

    def _with_space(
        self, space: AbstractApproxSpace
    ) -> "AbstractTimeDiscreteNonlinearSolver":  # noqa: E501
        """Build a shallow copy of self carrying a new approximation space."""
        new_self = copy.copy(self)
        new_self.space = space
        return new_self

    def initialize(
        self,
        key: KEY_TYPE,
        space: AbstractApproxSpace,
        f_init: Callable,
        n_epochs: int,
        n_colloc: int,
        file_name: str | None = None,
        retrain: bool = True,
        n_bc_colloc: int | dict = DEFAULT_N_BC_COLLOC,
        **kwargs,
    ) -> tuple[KEY_TYPE, "AbstractTimeDiscreteNonlinearSolver"]:
        """Initialize the solver by fitting the initial condition.

        Args:
            key: the random key for initialization.
            space: the approximation space to be used for the initial condition.
            f_init: the function representing the initial condition.
            n_epochs: the number of epochs for training the initial condition.
            n_colloc: the number of collocation points for training the initial
                condition.
            file_name: Name of the file to save the initialized model.
            retrain: Whether to retrain the model.
            n_bc_colloc: the number of boundary collocation points for training the
                initial condition.
            **kwargs: passed to the Projector's constructor (optimiser settings).

        Returns:
            the random key generator state and a new instance whose `space`
                attribute holds the initialized approximation space, and whose
                `losses` attribute holds the loss history of the initial condition
                fit.
        """
        # Create initial model and projector
        model_init = FunctionApproximator(
            self.main_domain, self.out_size, self.model_type, f_init
        )
        proj_init = Projector(model_init, space, self.sampler, **kwargs)

        if (file_name is not None) and (not retrain):
            # Load if we should load
            n_epochs_load, proj_init = proj_init.load(file_name)
            # If the projector is loaded, return its space
            if n_epochs_load > 0:
                print(f"Loaded pre-trained model from {file_name}.")
                new_self = self._with_space(proj_init.space)
                new_self.losses = proj_init.losses
                return proj_init.key, new_self

        # Otherwise, train, and save if needed. `kwargs` went to the Projector.
        key, proj_init = proj_init.project(key, space, n_epochs, n_colloc, n_bc_colloc)

        if file_name is not None:
            proj_init.save(file_name)

        new_self = self._with_space(proj_init.space)
        new_self.losses = proj_init.losses

        return key, new_self
