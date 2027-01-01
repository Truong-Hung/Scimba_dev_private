"""Defines the Nonlinear Petrov-Galerkin projector and its components."""

from typing import Callable

from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.numerical_solvers.abstract_projector import (
    AbstractNonlinearProjector,
)


class NonlinearPetrovGalerkinProjector(AbstractNonlinearProjector):
    """Describe a numerical model with a transition between 2 times.

    We assume that the formulation between two time can be non explicit

    Args:
        trial_space: The trial approximation space.
        test_space: The test approximation space.
        rhs: Callable representing the right-hand side of the equation.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        trial_space: AbstractApproxSpace,
        test_space: AbstractApproxSpace,
        rhs: Callable,
        **kwargs,
    ):
        super().__init__(trial_space, rhs, **kwargs)
        self.test_space = test_space

    def assembly(self, **kwargs):  # noqa: D102
        # TODO
        raise NotImplementedError
