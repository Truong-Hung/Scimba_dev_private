"""Weak form of the Stokes system ``-nu Delta u + grad p = f``, ``div u = 0``."""

import functools
import operator
from typing import Any, Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
    scaled_identity_matrix,
)
from scimba_jax.utils.scimba_pytree import dynamic


class StokesWeakForm(AbstractWeakForm):
    """``a((u,p),(v,q)) = nu (grad u, grad v) - (p, div v) - (div u, q)``.

    Symmetric indefinite matrix ``[[A, B^T], [B, 0]]``, ``B = -div``. One
    argument per space: velocity (``"field"``) and pressure (``"scalar"``).

    Args:
        dim: Physical dimension.
        f: Body force, ``f(x) -> (dim,)``.
        viscosity: The constant ``nu``.
        vector_element: The velocity is a vector element (one coefficient per
            vector shape function, the spline H(div) member): one momentum
            row, the components summed.
    """

    #: A leaf: two problems of one batch may differ by their viscosity.
    viscosity = dynamic()

    def __init__(
        self,
        dim: int,
        f: Callable = None,
        viscosity: float = 1.0,
        vector_element: bool = False,
    ):
        super().__init__(dim=dim)
        self.f = f
        self.viscosity = viscosity
        self.vector_element = bool(vector_element)

    def _rows(self, momentum: list, continuity: Any) -> ParamVecFunction:
        """Momentum rows (one per component, or summed) then continuity."""
        if self.vector_element:
            momentum = [functools.reduce(operator.add, momentum)]
        return ParamVecFunction.cat([*momentum, continuity])

    def bilinear_form(self, u: Any, v: Any) -> ParamVecFunction:
        """Viscous, pressure-gradient and continuity terms, two-space form.

        Args:
            u: The trial ``(velocity, pressure)`` pair, one argument per space.
            v: The test ``(velocity, pressure)`` pair, one argument per space.

        Returns:
            The two-space Stokes bilinear form, momentum plus continuity.
        """
        velocity, pressure = u
        velocity_test, pressure_test = v

        # Velocity owns the first `dim` slots, pressure the last one.
        momentum = [
            self.viscosity
            * velocity.component(axis)
            .gradient("x")
            .dot(velocity_test.component(axis).gradient("x"))
            - pressure * velocity_test.component(axis).gradient("x").component(axis)
            for axis in range(self.dim)
        ]
        # -(div u, q): the sign that makes the system symmetric.
        continuity = -1.0 * (velocity.divergence("x") * pressure_test)
        return self._rows(momentum, continuity)

    def linear_form(self, v: Any) -> ParamVecFunction:
        """Body-force term on the momentum equations, two-space form.

        Args:
            v: The test ``(velocity, pressure)`` pair, one argument per space.

        Returns:
            Body force on the momentum equations, zero on continuity.
        """
        velocity_test, pressure_test = v
        if self.f is None:
            terms = [0.0 * velocity_test.component(axis) for axis in range(self.dim)]
        else:
            source = self.get_fields()["f"]
            terms = [
                source.component(axis) * velocity_test.component(axis)
                for axis in range(self.dim)
            ]
        return self._rows(terms, 0.0 * pressure_test)


class VectorLaplacianWeakForm(AbstractWeakForm):
    """``a(u, v) = nu sum_i (grad u_i, grad v_i)``, on a ``"field"`` space.

    The velocity block of Stokes, for a block preconditioner's multigrid.

    Args:
        dim: Physical dimension.
        viscosity: The constant ``nu``.
        f: Right-hand side, ``f(x) -> (dim,)``; zero when ``None``.
        vector_element: One coefficient per vector shape function (the spline
            H(div) member): one row, the components summed.
    """

    def __init__(
        self,
        dim: int,
        viscosity: float = 1.0,
        f: Callable = None,
        vector_element: bool = False,
    ):
        super().__init__(dim=dim)
        self.viscosity = viscosity
        self.f = f
        self.vector_element = bool(vector_element)
        # Read by ``SIPGFlux`` as ``fields["A"]``.
        self.A = scaled_identity_matrix(dim, viscosity)

    def bilinear_form(self, u: Any, v: Any) -> ParamVecFunction:
        """Component by component, as in the momentum equations of Stokes.

        Args:
            u: The trial velocity.
            v: The test velocity.

        Returns:
            One integrand per component.
        """
        return self._rows(
            [
                self.viscosity
                * u.component(axis).gradient("x").dot(v.component(axis).gradient("x"))
                for axis in range(self.dim)
            ]
        )

    def _rows(self, rows: list) -> ParamVecFunction:
        """One row per component, or one summed (a vector element)."""
        if self.vector_element:
            rows = [functools.reduce(operator.add, rows)]
        return ParamVecFunction.cat(rows)

    def linear_form(self, v: Any) -> ParamVecFunction:
        """``(f, v)``, or zero.

        Args:
            v: The test velocity.

        Returns:
            One integrand per component.
        """
        if self.f is None:
            return self._rows([0.0 * v.component(axis) for axis in range(self.dim)])
        source = self.get_fields()["f"]
        return self._rows(
            [source.component(axis) * v.component(axis) for axis in range(self.dim)]
        )


class StokesWeakFormSingleSpace(StokesWeakForm):
    """Stokes on one ``"vec"`` space carrying ``(u_x, ..., p)``, split by the form.

    Mostly for DG; in CG-FEM equal orders fail the inf-sup condition.
    """

    def _split(self, packed: ParamVecFunction) -> tuple[Any, Any]:
        """``(velocity components, pressure)`` from the single packed unknown."""
        parts = packed.components()
        return parts[: self.dim], parts[self.dim]

    def bilinear_form(
        self, u: ParamVecFunction, v: ParamVecFunction
    ) -> ParamVecFunction:
        """Viscous, pressure-gradient and continuity terms, single-space form.

        Args:
            u: The trial packed unknown ``(velocity components, pressure)``.
            v: The test packed unknown ``(velocity components, pressure)``.

        Returns:
            The single-space Stokes bilinear form, momentum plus continuity.
        """
        velocity, pressure = self._split(u)
        velocity_test, pressure_test = self._split(v)

        # div u by hand: a `vec` space has no divergence of its own.
        divergence_terms = [
            component.gradient("x").component(axis)
            for axis, component in enumerate(velocity)
        ]
        div_trial = divergence_terms[0]
        for term in divergence_terms[1:]:
            div_trial = div_trial + term

        momentum = [
            self.viscosity * ut.gradient("x").dot(vt.gradient("x"))
            - pressure * vt.gradient("x").component(axis)
            for axis, (ut, vt) in enumerate(zip(velocity, velocity_test))
        ]
        # -(div u, q), as in the two-space form: symmetric system.
        continuity = -1.0 * (div_trial * pressure_test)
        return ParamVecFunction.cat([*momentum, continuity])

    def linear_form(self, v: ParamVecFunction) -> ParamVecFunction:
        """Body-force term on the momentum equations, single-space form.

        Args:
            v: The test packed unknown ``(velocity components, pressure)``.

        Returns:
            Body force on the momentum equations, zero on continuity.
        """
        velocity_test, pressure_test = self._split(v)
        if self.f is None:
            terms = [0.0 * vt for vt in velocity_test]
        else:
            source = self.get_fields()["f"]
            terms = [
                source.component(axis) * vt for axis, vt in enumerate(velocity_test)
            ]
        terms.append(0.0 * pressure_test)
        return ParamVecFunction.cat(terms)
