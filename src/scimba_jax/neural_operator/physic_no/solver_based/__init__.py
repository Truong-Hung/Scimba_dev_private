"""Neural operators whose propagator is a real SOLVER.

See :mod:`.galerkin_operator` for what distinguishes them from the usual
data-driven architectures.
"""

from scimba_jax.neural_operator.physic_no.solver_based.closure_operator import (
    FEMClosureOperator,
)
from scimba_jax.neural_operator.physic_no.solver_based.conditioned_galerkin_operator import (  # noqa: E501
    ConditionedDGOperator,
    ConditionedFEMOperator,
    ConditionedGalerkinOperator,
    FieldConditionedDGOperator,
    FieldConditionedGalerkinOperator,
    with_latent,
)
from scimba_jax.neural_operator.physic_no.solver_based.galerkin_operator import (
    DGSolverOperator,
    FEMSolverOperator,
    GalerkinSolverOperator,
    substitute_network,
)
from scimba_jax.neural_operator.physic_no.solver_based.latent_nets import (
    AbstractLatentNet,
    FourierLatentNet,
)

__all__ = [
    "AbstractLatentNet",
    "ConditionedDGOperator",
    "ConditionedFEMOperator",
    "ConditionedGalerkinOperator",
    "DGSolverOperator",
    "FEMClosureOperator",
    "FEMSolverOperator",
    "FieldConditionedDGOperator",
    "FieldConditionedGalerkinOperator",
    "FourierLatentNet",
    "GalerkinSolverOperator",
    "substitute_network",
    "with_latent",
]
