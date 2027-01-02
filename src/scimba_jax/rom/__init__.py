"""Reduced-order models: bases, parametric problems and reduced models.

The plan and the decisions are in notes/rom_plan.md.

The public entry points are re-exported here: the problem
(:class:`ParametricProblem`), the bases (:class:`POD`, :class:`StrongGreedy`,
:class:`WeakGreedy`, :class:`ReducedBasis`), the reduced models
(:class:`LinearROM`, :class:`NonlinearROM`) and the hyper-reductions
(:class:`OperatorEIM`, :class:`EmpiricalQuadrature`, :class:`ResidualDEIM`,
:class:`NonlinearTermDEIM`). The other classes are in their modules.
"""

from scimba_jax.rom.basis import POD, ReducedBasis, StrongGreedy, WeakGreedy
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    HyperReduction,
    NonlinearTermDEIM,
    OperatorEIM,
    ResidualDEIM,
)
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.manifold.continuous import (
    ContinuousDecoderManifold,
    CoordinateFeatures,
)
from scimba_jax.rom.manifold.continuous_io import load_model, save_model
from scimba_jax.rom.manifold.continuous_training import train_continuous_decoder
from scimba_jax.rom.nonlinear import NonlinearROM
from scimba_jax.rom.problem import ParametricProblem

__all__ = [
    "POD",
    "ContinuousDecoderManifold",
    "CoordinateFeatures",
    "EmpiricalQuadrature",
    "HyperReduction",
    "InnerProduct",
    "LinearROM",
    "NonlinearROM",
    "NonlinearTermDEIM",
    "OperatorEIM",
    "ParametricProblem",
    "ReducedBasis",
    "ResidualDEIM",
    "StrongGreedy",
    "WeakGreedy",
    "train_continuous_decoder",
    "save_model",
    "load_model",
]
