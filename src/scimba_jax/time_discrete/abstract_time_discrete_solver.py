"""Two-step interface (``initialize``, ``solve``) of the Runge-Kutta time-steppers.

Each stage is a stationary problem built by ``ButcherTableau.stage_terms``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from scimba_jax.time_discrete.butcher_tableau import (
    ButcherTableau,
)


class AbstractTimeDiscreteSolver(ABC):
    """Common two-step interface every Runge-Kutta time-stepper in scimba follows.

    Attributes:
        butcher_tableau: The Runge-Kutta method driving the time-stepping.
    """

    butcher_tableau: ButcherTableau | None = None

    @abstractmethod
    def initialize(self, *args: Any, **kwargs: Any) -> Any:
        """Build the initial condition ``u(., t0)`` on the approximation space.

        Args:
            *args: Subclass-specific, e.g. the initial-condition callable and,
                for a trained subclass, the PRNG key and training budget.
            **kwargs: Subclass-specific.

        Returns:
            Subclass-specific: the initial state (DOFs, or a ``(key,
            solver)`` pair), in whatever form :meth:`solve` expects back.

        Raises:
            NotImplementedError: Always; subclasses must override.
        """
        raise NotImplementedError

    @abstractmethod
    def solve(self, *args: Any, **kwargs: Any) -> Any:
        """Time-step the initial condition for the configured number of steps.

        Args:
            *args: Subclass-specific, e.g. the initial state from
                :meth:`initialize` and the number of steps to take.
            **kwargs: Subclass-specific.

        Returns:
            Subclass-specific: the final state, plus whatever per-step
            diagnostics the subclass keeps.

        Raises:
            NotImplementedError: Always; subclasses must override.
        """
        raise NotImplementedError
