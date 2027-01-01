"""Hyper-reduction: approximations of nonlinear terms independent of the full size.

The objects a reduced model takes as ``hyper_reduction`` (``base.py``):
:class:`OperatorEIM` (``operator_eim.py``), :class:`EmpiricalQuadrature`
(``quadrature.py``), :class:`ResidualDEIM` (``residual_deim.py``, nonlinear
models), and the learned :class:`LearnedCoefficients` (H1) and
:class:`LearnedQuadrature` (H2) (``learned.py``), and the collocated LSPG
:class:`CollocatedResidual` (``collocation.py``) with the point selectors of
``points.py``.
"""

from scimba_jax.rom.hyperreduction.base import HyperReduction, TrainingData
from scimba_jax.rom.hyperreduction.collocation import CollocatedResidual
from scimba_jax.rom.hyperreduction.learned import (
    LearnedCoefficients,
    LearnedQuadrature,
)
from scimba_jax.rom.hyperreduction.operator_eim import OperatorEIM
from scimba_jax.rom.hyperreduction.points import (
    CollocationSample,
    DEIMPoints,
    GappyPOD,
    GivenPoints,
    PointSelector,
    QDEIMPoints,
    SOPTPoints,
    sopt_indices,
)
from scimba_jax.rom.hyperreduction.quadrature import EmpiricalQuadrature
from scimba_jax.rom.hyperreduction.residual_deim import (
    NonlinearTermDEIM,
    ResidualDEIM,
)

__all__ = [
    "CollocatedResidual",
    "CollocationSample",
    "DEIMPoints",
    "EmpiricalQuadrature",
    "GappyPOD",
    "GivenPoints",
    "HyperReduction",
    "LearnedCoefficients",
    "LearnedQuadrature",
    "NonlinearTermDEIM",
    "OperatorEIM",
    "PointSelector",
    "QDEIMPoints",
    "ResidualDEIM",
    "SOPTPoints",
    "TrainingData",
    "sopt_indices",
]
