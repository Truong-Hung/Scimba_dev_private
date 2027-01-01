"""Former home of ``PhysicNOProjector``, now ``ContinuousBatchedProjector``.

Kept so that existing imports work: ``PhysicNOProjector`` is the very same class
(see ``continuous_batched_projectors``), and so are the helpers imported from here.
"""

from scimba_jax.nonlinear_approximation.numerical_solvers import (
    continuous_batched_projectors as _impl,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (  # noqa: E501
    BATCHED_PDES_KEY,
    DEFAULT_N_MODELS,
    KEY_TYPE,
    NDARRAY_TYPE,
    NO_PHYSICS_OPTIMIZERS,
    PDE_TYPE,
    ROW_INDICES_KEY,
    ContinuousBatchedProjector,
    PhysicNOResidualRows,
    _one_step_jit,
    _ResidualLabels,
    pack_batched_pdes,
    unpack_batched_pdes,
)

#: Backward-compatible name of :class:`ContinuousBatchedProjector`.
PhysicNOProjector = ContinuousBatchedProjector

__all__ = [
    "BATCHED_PDES_KEY",
    "DEFAULT_N_MODELS",
    "KEY_TYPE",
    "NDARRAY_TYPE",
    "NO_PHYSICS_OPTIMIZERS",
    "PDE_TYPE",
    "ROW_INDICES_KEY",
    "ContinuousBatchedProjector",
    "PhysicNOProjector",
    "PhysicNOResidualRows",
    "_ResidualLabels",
    "_impl",
    "_one_step_jit",
    "pack_batched_pdes",
    "unpack_batched_pdes",
]
