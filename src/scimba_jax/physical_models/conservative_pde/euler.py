r"""Euler as conservative PDEs: full (any dimension), radial, isentropic, linearized.

Full: ``W = (rho, rho v, E)``, ``F(W) = (rho v, rho v v + p I, v (E + p))``,
``p = (gamma - 1)(E - 1/2 rho |v|^2)``. The array helpers (primitives, flux
tensor, exact Riemann solver) are in
:mod:`scimba_jax.physical_models.classical_weakform.euler_weak_form`.
"""

from typing import Sequence

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
    euler_flux_tensor,
    euler_normal_flux,
    euler_primitives,
)


def radius(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The radius ``r = x``, as a callable composable with ParamFunctions.

    Args:
        x: The position, shape ``(1,)``.

    Returns:
        ``x[0]``.
    """
    return x[0]


class EulerPDE(ConservationLawPDE):
    """``W_t + div F(W) = 0`` in ``dim`` dimensions, ``W = (rho, rho v, E)``.

    ``construct_F`` returns the ``(dim + 2, dim)`` flux tensor, for any state
    signature: the finite-volume schemes, ``HyperbolicFluxDG`` and the PINN
    ``ConservationLawND`` use it. ``reflect`` gives the mirror state of a
    ``Wall`` condition; ``to_primitive`` / ``to_conserved`` the ``(rho, v, p)``
    a MUSCL reconstruction may limit, and ``admissible`` asks ``rho > 0`` and
    ``p > 0``.

    With ``gravity = g`` (an acceleration vector, ``(0, -g)`` for gravity
    pointing down in 2D), the system gets the state-dependent source
    ``S(W) = (0, rho g, rho v . g)``, written in the reaction slot of the
    conservative PDE: ``div F + R = 0`` with ``R = -S``.

    Args:
        dim: Physical dimension.
        gamma: Ratio of specific heats.
        gravity: The gravitational acceleration, ``dim`` floats, or None.

    Raises:
        ValueError: If ``gravity`` does not have ``dim`` components.
    """

    def __init__(
        self, dim: int, gamma: float = 1.4, gravity: Sequence[float] | None = None
    ):
        super().__init__(dim=dim)
        self.gamma = gamma
        if gravity is not None:
            gravity = tuple(float(g) for g in gravity)
            if len(gravity) != dim:
                raise ValueError(
                    f"gravity has {len(gravity)} components, the problem {dim}"
                )
        self.gravity = gravity

    def flux(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The flux tensor, ``(rho v, rho v v + p I, v (E + p))``.

        Args:
            w: Conserved state, shape ``(dim + 2,)``.

        Returns:
            The flux, shape ``(dim + 2, dim)``.
        """
        return euler_flux_tensor(w, self.gamma)

    def normal_flux(self, w: scimba.xp.ndarray, n: scimba.xp.ndarray):
        """``F(w) . n`` in closed form, without the flux tensor.

        Args:
            w: Conserved state, shape ``(dim + 2,)``.
            n: Unit normal, shape ``(dim,)``.

        Returns:
            The normal flux, shape ``(dim + 2,)``.
        """
        return euler_normal_flux(w, n, self.gamma)

    def reflect(
        self, w: scimba.xp.ndarray, normal: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Mirror state across a wall of unit normal ``n``: ``rho v - 2 (rho v . n) n``.

        Args:
            w: Conserved state, shape ``(dim + 2,)``.
            normal: Outward unit normal of the wall.

        Returns:
            The reflected conserved state.
        """
        momentum = w[1:-1]
        mirrored = momentum - 2.0 * scimba.xp.dot(momentum, normal) * normal
        return scimba.xp.concatenate([w[:1], mirrored, w[-1:]])

    def to_primitive(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(rho, v, p)`` from ``(rho, rho v, E)``.

        Args:
            w: Conserved state, shape ``(dim + 2,)``.

        Returns:
            The primitive state, shape ``(dim + 2,)``.
        """
        rho, velocity, pressure, _ = euler_primitives(w, self.gamma)
        return scimba.xp.concatenate(
            [scimba.xp.atleast_1d(rho), velocity, scimba.xp.atleast_1d(pressure)]
        )

    def to_conserved(self, q: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(rho, rho v, E)`` from ``(rho, v, p)``.

        Args:
            q: Primitive state, shape ``(dim + 2,)``.

        Returns:
            The conserved state, shape ``(dim + 2,)``.
        """
        return euler_conserved(q[0], q[1:-1], q[-1], self.gamma)

    def admissible(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``rho > 0`` and ``p > 0`` (False on a non-finite state).

        Args:
            w: Conserved state, shape ``(dim + 2,)``.

        Returns:
            A boolean scalar.
        """
        rho, _, pressure, _ = euler_primitives(w, self.gamma)
        return (rho > 0.0) & (pressure > 0.0)

    def gravity_source(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``S(W) = (0, rho g, rho v . g)``, the source of a uniform gravity.

        Args:
            w: Conserved state ``(rho, rho v, E)``.

        Returns:
            The source, shape ``(dim + 2,)``.
        """
        g = scimba.xp.asarray(self.gravity, dtype=w.dtype)
        return scimba.xp.concatenate(
            [
                scimba.xp.zeros((1,), dtype=w.dtype),
                w[0] * g,
                scimba.xp.atleast_1d(scimba.xp.dot(w[1:-1], g)),
            ]
        )

    def construct_R(self, u: ParamVecFunction) -> ParamVecFunction | None:  # noqa: N802
        """``R(u) = -S(u)`` with gravity, else no reaction.

        Args:
            u: The conserved state.

        Returns:
            ``-(gravity_source << u)``, or None without gravity.
        """
        if self.gravity is None:
            return None
        return -(self.gravity_source << u)


class RadialEulerPDE(EulerPDE):
    """1D Euler with the cylindrical geometric source, ``x = r``.

    ``div F + R = 0`` with ``R = (1/r) (rho u, rho u^2, u (E + p))``: the
    reaction slot of the conservative PDE, since it depends on the state.

    Args:
        gamma: Ratio of specific heats.
    """

    def __init__(self, gamma: float = 1.4):
        super().__init__(dim=1, gamma=gamma)

    def radial_flux(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(rho u, rho u^2, u (E + p))``, before the division by ``r``.

        Args:
            w: Conserved state ``(rho, rho u, E)``.

        Returns:
            The radial flux, shape ``(3,)``.
        """
        rho, velocity, pressure, _ = euler_primitives(w, self.gamma)
        u_r = velocity[0]
        return scimba.xp.array([rho * u_r, rho * u_r * u_r, u_r * (w[-1] + pressure)])

    def construct_R(self, u: ParamVecFunction) -> ParamVecFunction:  # noqa: N802
        """The geometric source ``R(u)``, of the same type as ``u``.

        Args:
            u: The conserved state.

        Returns:
            ``radial_flux(u) / r``.
        """
        return (self.radial_flux << u) / radius


class IsentropicEulerPDE(ConservationLawPDE):
    """1D isentropic Euler, ``W = (rho, q)``, ``p = rho^gamma``.

    Args:
        gamma: Adiabatic exponent (> 1).
    """

    def __init__(self, gamma: float = 1.4):
        super().__init__(dim=1)
        self.gamma = gamma

    def flux(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(q, q^2 / rho + rho^gamma)``.

        Args:
            w: Conserved state ``(rho, q)``.

        Returns:
            The flux, shape ``(2,)``.
        """
        rho, q = w[0], w[1]
        return scimba.xp.stack([q, q * q / rho + rho**self.gamma])

    def normal_flux(self, w: scimba.xp.ndarray, n: scimba.xp.ndarray):
        """``n_x (q, q^2 / rho + rho^gamma)``.

        Args:
            w: Conserved state ``(rho, q)``.
            n: Unit normal, shape ``(1,)``.

        Returns:
            The normal flux, shape ``(2,)``.
        """
        rho, q = w[0], w[1]
        return n[0] * scimba.xp.stack([q, q * q / rho + rho**self.gamma])


class LinearizedEulerPDE(ConservationLawPDE):
    """1D linearized Euler (acoustics), ``W = (rho, q)``, ``F(W) = (q, rho)``."""

    def __init__(self):
        super().__init__(dim=1)

    def flux(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(q, rho)``.

        Args:
            w: Conserved state ``(rho, q)``.

        Returns:
            The flux, shape ``(2,)``.
        """
        return scimba.xp.stack([w[1], w[0]])

    def normal_flux(self, w: scimba.xp.ndarray, n: scimba.xp.ndarray):
        """``n_x (q, rho)``.

        Args:
            w: Conserved state ``(rho, q)``.
            n: Unit normal, shape ``(1,)``.

        Returns:
            The normal flux, shape ``(2,)``.
        """
        return n[0] * scimba.xp.stack([w[1], w[0]])
