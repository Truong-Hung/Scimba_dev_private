r"""Volume weak form of a conservative PDE, for DG.

For ``W_t + div F(W) - div(A grad W) + R(W) = f``, integrated by parts once per
component: ``a(u, v) = -F(u) : grad v + (A grad u) : grad v + R(u) . v`` and
``l(v) = f . v``; a numerical flux supplies the face terms.
"""

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
    diffusive_flux,
)
from scimba_jax.physical_models.abstract_residuals import PARAM_FUNC_TYPE
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm


def _row_dot(a: ParamFunction, b: ParamFunction) -> ParamFunction:
    """``sum_j a_ij b_ij``, one entry per row."""
    a, b = a.get_paramfunc_promoted(b)
    return ParamFunction(
        a.dims,
        lambda *args: scimba.xp.sum(a(*args) * b(*args), axis=-1),
        f_type=a.f_type,
    )


class ConservativeWeakForm(AbstractWeakForm):
    """Volume weak form of an ``AbstractConservativePDE``, in any dimension.

    Uses the terms of the PDE that are not ``None``. State and test functions
    on a ``basis_type="vec"`` space (or scalar for a scalar law).

    Args:
        conservative_pde: The conservation law.
    """

    jacobian_symmetric = False

    def __init__(self, conservative_pde: AbstractConservativePDE):
        super().__init__(dim=conservative_pde.dim)
        self.conservative_pde = conservative_pde

    def bilinear_form(self, u: PARAM_FUNC_TYPE, v: PARAM_FUNC_TYPE) -> Any:
        """``-F(u) : grad v + (A grad u) : grad v + R(u) . v``, one per component.

        Args:
            u: The trial function (the conserved state).
            v: The test function.

        Returns:
            The volume terms, one per conserved component.

        Raises:
            ValueError: If the PDE defines no state-dependent term.
        """
        pde = self.conservative_pde
        grad_v = v.jacobian("x", rev=True)
        terms = []
        flux = pde.construct_F(u)
        if flux is not None:
            terms.append(-_row_dot(flux, grad_v))
        a = pde.construct_A(u)
        if a is not None:
            a, grad_u = a.get_paramfunc_promoted(u.jacobian("x"))
            diffusive = ParamFunction(
                a.dims,
                lambda *args: diffusive_flux(a(*args), grad_u(*args)),
                f_type=a.f_type,
            )
            terms.append(_row_dot(diffusive, grad_v))
        reaction = pde.construct_R(u)
        if reaction is not None:
            terms.append(reaction * v)
        if not terms:
            raise ValueError(f"{type(pde).__name__} defines no state-dependent term")
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return v._like(total)

    def linear_form(self, v: PARAM_FUNC_TYPE) -> Any:
        """``f . v``, or zero without a source.

        Args:
            v: The test function.

        Returns:
            The linear form.
        """
        rhs = self.conservative_pde.construct_rhs()
        if rhs is None:
            return v * 0.0
        return v._like(rhs * v)
