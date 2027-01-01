"""Nonlinear diffusion-advection-reaction weak form, coefficients of ``(x, u)``.

``a(u, v) = ∫ (A(x,u) ∇u)·∇v + (b(x,u)·∇u) v + c(x,u) u v``, ``l(v) = ∫ f v``.
"""

from typing import Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_weak_form import (
    AbstractWeakForm,
)
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    zero_scalar,
)


class NLEllipticWeakForm(AbstractWeakForm):
    """Weak form for -div(A(x,u) ∇u) + b(x,u)·∇u + c(x,u)*u = f(x).

    ``A``, ``b``, ``c`` receive the point ``x`` (the ``"x"`` argument of the
    trial function, whatever else its signature holds, ``"x_mu"`` included)
    and the array value ``u_val`` of ``u``, ``(out_dim,)``. A coefficient left
    ``None`` is an absent term, as in ``EllipticWeakForm``: a Laplacian needs
    ``A=state_identity_matrix(dim)`` (``_constant_coefficients``).

    Args:
        dim: Spatial dimension.
        A:   ``(x, u_val) -> dim x dim matrix``.  None → no diffusion.
        b:   ``(x, u_val) -> dim vector``.         None → no advection.
        c:   ``(x, u_val) -> scalar``.             None → no reaction.
        f:   ``(x) -> scalar``.                    None → zero source.

    The Jacobian is declared non-symmetric (``jacobian_symmetric = False``): a
    diffusion ``A(x, u)`` adds ``A'(u) du grad u . grad v``, which treats the
    increment and the test function differently.
    """

    jacobian_symmetric = False

    def __init__(
        self,
        dim: int,
        A: Callable = None,  # noqa: N803
        b: Callable = None,
        c: Callable = None,
        f: Callable = None,
    ):
        super().__init__(dim=dim)
        # 2-argument callables: get_fields() wraps them as fn(pytree, x, u_val).
        self.A = A
        self.b = b
        self.c = c
        # 1-arg callable: static field, wrapped as fn(pytree, x, u_val=None).
        self.f = f if f is not None else zero_scalar

    def bilinear_form(
        self,
        u: ParamScalarFunction,
        v: ParamScalarFunction,
    ) -> ParamScalarFunction:
        """Diffusion, advection and reaction terms, each state-dependent.

        Args:
            u: The trial function.
            v: The test function.

        Returns:
            The nonlinear bilinear form evaluated at ``u`` and ``v``.
        """
        grad_u = u.gradient("x")
        grad_v = v.gradient("x")
        # The point, by name: args[-1] is the last symbol ("mu" for "x_mu").
        x_slot = u.argnums["x"]
        terms = []

        # ---- Diffusion: ∫ (A(x,u) ∇u) · ∇v ----------------------------
        if self.A is not None:
            A_eff = ParamFieldFunction(
                u.dims,
                lambda *args: self.A(args[x_slot], u(*args)),
                f_type=u.f_type,
            )
            terms.append((A_eff @ grad_u).dot(grad_v))

        # ---- Advection: ∫ (b(x,u) · ∇u) v ------------------------------
        if self.b is not None:
            b_eff = ParamFieldFunction(
                u.dims,
                lambda *args: self.b(args[x_slot], u(*args)),
                f_type=u.f_type,
            )
            terms.append(grad_u.dot(b_eff) * v)

        # ---- Reaction: ∫ c(x,u) * u * v ---------------------------------
        if self.c is not None:
            c_eff = ParamScalarFunction(
                u.dims,
                lambda *args: self.c(args[x_slot], u(*args)),
                f_type=u.f_type,
            )
            terms.append(c_eff * u * v)

        # A coefficient left None is an absent term (no default Laplacian).
        return sum(terms[1:], terms[0]) if terms else 0.0 * u * v

    def linear_form(self, v: ParamScalarFunction) -> ParamScalarFunction:
        """Source term of the linear form.

        Args:
            v: The test function.

        Returns:
            The linear form evaluated at ``v``.
        """
        return self.get_fields()["f"] * v
