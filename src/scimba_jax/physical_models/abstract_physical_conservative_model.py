"""Physical model container for a conservative finite-volume PDE."""

from __future__ import annotations

import warnings
from typing import Callable

from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryCondition,
    Dirichlet,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic


class AbstractPhysicalConservativeModel(ScimbaPytree):
    """One conservative PDE and physical boundary conditions.

    The finite-volume counterpart of :class:`AbstractPhysicalWeakModel`.

    Args:
        conservative_pde: Physical conservative operator.
    """

    conservative_pde = dynamic()
    boundary_conditions = dynamic()

    def __init__(self, conservative_pde: AbstractConservativePDE):
        self.conservative_pde = conservative_pde
        self.dim = conservative_pde.dim
        self.boundary_conditions: dict[str, AbstractBoundaryCondition] = {}

    @classmethod
    def from_pde(
        cls,
        conservative_pde: AbstractConservativePDE,
        dirichlet: Callable | None = None,
    ) -> AbstractPhysicalConservativeModel:
        """Build the common one-PDE, whole-boundary Dirichlet model.

        Args:
            conservative_pde: Physical conservative operator.
            dirichlet: Prescribed value ``x -> (out_dim,)`` for ``u`` on the
                boundary, or ``None`` for no boundary condition.

        Returns:
            The assembled conservative physical model.
        """
        model = cls(conservative_pde)
        if dirichlet is not None:
            model.add_boundary_condition("boundary", Dirichlet(dirichlet))
        return model

    def add_boundary_condition(self, label: str, condition: AbstractBoundaryCondition):
        """Register physical data on a named mesh boundary.

        Args:
            label: Name of the mesh boundary.
            condition: The boundary condition to register.
        """
        if label in self.boundary_conditions:
            warnings.warn(f"replacing boundary condition {label}", RuntimeWarning)
        self.boundary_conditions[label] = condition
