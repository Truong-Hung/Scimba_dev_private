"""Weak forms of the stationary incompressible Navier-Stokes system.

``(u . grad) u - nu Delta u + grad p = f``, ``div u = 0``, and the pressure
convection-diffusion operator of the PCD preconditioner.
"""

from typing import Any, Callable

from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.utils.scimba_pytree import dynamic


class NavierStokesWeakForm(StokesWeakForm):
    """``((u.grad) u, v) + nu (grad u, grad v) - (p, div v) - (div u, q)``.

    Not skew-symmetrised and not symmetric: use FGMRES or BiCGStab.

    Args:
        dim: Physical dimension.
        f: Body force, ``f(x) -> (dim,)``; zero when ``None``.
        viscosity: The kinematic viscosity ``nu`` (``1 / Re`` in reference
            units).
    """

    def __init__(self, dim: int, f: Callable = None, viscosity: float = 1.0):
        super().__init__(dim=dim, f=f, viscosity=viscosity)

    def bilinear_form(self, u: Any, v: Any) -> ParamVecFunction:
        """Stokes plus the convection on the momentum equations.

        Args:
            u: The trial ``(velocity, pressure)`` pair.
            v: The test ``(velocity, pressure)`` pair.

        Returns:
            Momentum (one per component) and continuity.
        """
        velocity, pressure = u
        velocity_test, pressure_test = v
        momentum = [
            velocity.component(axis).advection("x", velocity)
            * velocity_test.component(axis)
            + self.viscosity
            * velocity.component(axis)
            .gradient("x")
            .dot(velocity_test.component(axis).gradient("x"))
            - pressure * velocity_test.component(axis).gradient("x").component(axis)
            for axis in range(self.dim)
        ]
        continuity = -1.0 * (velocity.divergence("x") * pressure_test)
        return ParamVecFunction.cat([*momentum, continuity])

    def linear_form(self, v: Any) -> ParamVecFunction:
        """``(f, v)``, or zero without a body force.

        Args:
            v: The test ``(velocity, pressure)`` pair.

        Returns:
            Momentum (one per component) and continuity.
        """
        if self.f is not None:
            return super().linear_form(v)
        velocity_test, pressure_test = v
        terms = [0.0 * velocity_test.component(axis) for axis in range(self.dim)]
        terms.append(0.0 * pressure_test)
        return ParamVecFunction.cat(terms)


class PressureConvectionDiffusionWeakForm(AbstractWeakForm):
    """``F_p(p, q) = nu (grad p, grad q) + (w . grad p, q) + delta (p, q)``.

    ``F_p`` of the PCD approximation ``S^-1 ~ -M_p^-1 F_p A_p^-1`` (Kay, Loghin &
    Wathen 2002), ``w`` the velocity at the linearisation point.

    Args:
        velocity_variables: The velocity space.
        velocity_dofs: The velocity at the linearisation point, or ``None``
            for ``w = 0``.
        viscosity: ``nu``.
        delta: Mass shift, making the pure-Neumann pressure Laplacian invertible;
            ``1 / (a_ii dt)`` for the operator of an implicit time stage.
    """

    #: Leaves: they change with Re, and with the time step (``delta``).
    viscosity = dynamic()
    delta = dynamic()

    def __init__(
        self,
        velocity_variables: Any,
        velocity_dofs: Any = None,
        viscosity: float = 1.0,
        delta: float = 0.0,
    ):
        super().__init__(dim=velocity_variables.mesh.dim)
        self.velocity_variables = velocity_variables
        self.velocity_dofs = velocity_dofs
        self.viscosity = float(viscosity)
        self.delta = float(delta)

    def bilinear_form(self, p: Any, q: Any) -> Any:
        """``nu grad p . grad q + (w . grad p) q + delta p q``.

        Args:
            p: The trial pressure.
            q: The test pressure.

        Returns:
            The integrand.
        """
        form = self.viscosity * p.gradient("x").dot(q.gradient("x"))
        if self.velocity_dofs is not None:
            w = self.known_field(self.velocity_variables, self.velocity_dofs)
            form = form + p.advection("x", w) * q
        return form + self.delta * (p * q)

    def linear_form(self, q: Any) -> Any:
        """Zero: the operator alone is used.

        Args:
            q: The test pressure.

        Returns:
            ``0``.
        """
        return 0.0 * q
