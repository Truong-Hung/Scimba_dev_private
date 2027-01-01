"""Weak form for a coupled reaction-diffusion system with diagonal diffusion."""

from typing import Sequence

from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    constant_array,
)


class DiagonalReactionDiffusionWeakForm(AbstractWeakForm):
    r"""``a(u, v) = sum_i D_i grad(u_i).grad(v_i) + reaction_i(u, v)``.

    Each component diffuses at its own rate ``D_i`` (read by ``DiagonalSIPGFlux``).
    Subclasses override :meth:`reaction`, which may be nonlinear.

    Args:
        dim: Spatial dimension.
        D: Per-component diffusivity, ``(D_1, ..., D_n)``.
    """

    def __init__(self, dim: int, D: Sequence[float]):  # noqa: N803
        super().__init__(dim=dim)
        D = tuple(float(d) for d in D)
        self.n_components = len(D)
        self.D = constant_array(D)

    def reaction(
        self,
        u: list[ParamScalarFunction],
        v: list[ParamScalarFunction],
    ) -> list[ParamScalarFunction]:
        """Per-component reaction terms, already tested against ``v``.

        Default: no reaction (pure diagonal diffusion). Override to add one.

        Args:
            u: Trial functions, one per component (``u.components()``).
            v: Test functions, one per component (``v.components()``).

        Returns:
            ``n_components`` ParamFunctions, one per equation.
        """
        return [u_i * 0.0 for u_i in u]

    def bilinear_form(
        self, u: ParamVecFunction, v: ParamVecFunction
    ) -> ParamVecFunction:
        """Compute the diagonal-diffusion-plus-reaction bilinear form.

        Args:
            u: The trial vector field, one component per equation.
            v: The test vector field, one component per equation.

        Returns:
            The bilinear form ``a(u, v)``, one component per equation.
        """
        u_components = u.components()
        v_components = v.components()
        d_field = self.get_fields()["D"]

        diffusion = [
            d_field[i]
            * u_components[i].gradient("x").dot(v_components[i].gradient("x"))
            for i in range(self.n_components)
        ]
        reaction = self.reaction(u_components, v_components)
        return ParamVecFunction.cat([d + r for d, r in zip(diffusion, reaction)])

    def linear_form(self, v: ParamVecFunction) -> ParamVecFunction:
        """Return the (zero) linear form for this homogeneous system.

        Args:
            v: The test vector field, one component per equation.

        Returns:
            The zero linear form.
        """
        return ParamVecFunction.cat([v_i * 0.0 for v_i in v.components()])
