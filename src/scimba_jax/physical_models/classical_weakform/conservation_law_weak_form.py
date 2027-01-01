"""Weak form for a general 1D scalar conservation law u_t + f(u)_x = 0."""

from typing import Callable

from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.physical_models.classical_weakform.conservative_weak_form import (
    ConservativeWeakForm,
)


class ConservationLawWeakForm1D(ConservativeWeakForm):
    r"""Volume weak form for a general 1D scalar conservation law.

    ``a(u, v) = -integral f(u) v_x dx`` for :math:`\partial_t u + \partial_x f(u) = 0`;
    a numerical flux supplies the face term. :class:`ConservativeWeakForm` of
    ``ConservationLawPDE(flux_fn)``.

    Args:
        dim: Physical dimension.
        flux_fn: The flux ``f(u)``, elementwise.
    """

    def __init__(self, dim: int, flux_fn: Callable[..., PARAM_FUNC_TYPE]):
        super().__init__(ConservationLawPDE(flux_fn, dim=dim))
