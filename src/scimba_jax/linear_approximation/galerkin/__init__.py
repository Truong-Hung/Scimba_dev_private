"""Galerkin schemes: a shared Newton core, with FEM and DG on top.

:mod:`.galerkin` holds what every stationary scheme shares (per-cell residual,
Jacobian, JVP and ``solve``); :mod:`.fem` and :mod:`.dg` add the local terms
and the gather/scatter of each method.
"""

from scimba_jax.linear_approximation.galerkin.galerkin import Galerkin
from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
    TimeDiscreteGalerkinScheme,
)

__all__ = ["Galerkin", "TimeDiscreteGalerkinScheme"]
