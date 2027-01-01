"""The field a model's pre-computation receives.

A model writes ``pre_computation_without_diff(self, field, samples=None)``
(frozen) and/or ``pre_computation(self, field, samples=None)``
(differentiated, Galerkin schemes only). ``field`` is the solution as the
method holds it: Galerkin, the variables holding the current DOFs
(:func:`with_dofs`; a list for a multi-space scheme, the container's variables
for a multi-patch one); residual methods (PINN, collocation), the
approximation space. ``samples`` are the residual method's collocation points
of the step, ``None`` for a Galerkin scheme (its quadrature is its mesh's).

Every field answers ``local_evaluate(x)``, ``evaluate(points)`` and
``critical_points(box, spacing, inside, seeds)``, so that a model is written
once.
"""

import copy
from typing import Any


def with_dofs(variables: Any, dofsl: Any) -> Any:
    """A copy of ``variables`` holding ``dofsl``: the field at those DOFs.

    Args:
        variables: The variables (possibly traced).
        dofsl: The DOFs (possibly traced).

    Returns:
        The copy; ``variables`` is unchanged.
    """
    field = copy.copy(variables)
    field.dofsl = dofsl
    return field
