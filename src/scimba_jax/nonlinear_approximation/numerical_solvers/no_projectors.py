"""Former home of ``NOProjector``, now ``DiscreteBatchedProjector``.

Kept so that existing imports work: ``NOProjector`` is the very same class (see
``discrete_batched_projectors``), and so are the helpers imported from here.
"""

from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DATA_LABEL,
    KEY_TYPE,
    DiscreteBatchedProjector,
    _memoised_losses_function,
    _one_step,
)

#: Backward-compatible name of :class:`DiscreteBatchedProjector`.
NOProjector = DiscreteBatchedProjector

__all__ = [
    "DATA_LABEL",
    "KEY_TYPE",
    "DiscreteBatchedProjector",
    "NOProjector",
    "_memoised_losses_function",
    "_one_step",
]
