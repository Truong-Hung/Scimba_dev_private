r"""Shallow water (Saint-Venant) as a conservative PDE, 1D and 2D.

``W = (h, q)`` or ``(h, q_x, q_y)``, ``F(W) = (Q, Q Q / h + g h^2 / 2 I)``, and
the bathymetry source ``g h grad Z`` on the momentum, in the reaction slot since
it depends on ``h``.
"""

from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import ConservationLawPDE


def bathymetry_gradient(
    ref: ParamScalarFunction, bathymetry: Callable, args: tuple
) -> ParamFieldFunction:
    """Gradient of ``x -> bathymetry(x, *args)`` by autodiff, with ``ref``'s signature.

    Args:
        ref: A function whose dims and ``f_type`` the gradient takes.
        bathymetry: The bathymetry ``Z(x, *args)``.
        args: Extra arguments of ``bathymetry``.

    Returns:
        ``grad Z``.
    """

    def z_of_x(x):
        return bathymetry(x, *args)

    z_raw = ref._to_paramfunc(z_of_x)
    z = ParamScalarFunction(z_raw.dims, z_raw.fn, f_type=z_raw.f_type)
    return z.gradient("x")


class ShallowWaterPDE(ConservationLawPDE):
    """``W_t + div F(W) + R(W) = 0``, ``R = (0, g h grad Z)``, in 1D or 2D.

    Args:
        dim: Physical dimension, 1 or 2.
        gravity: Gravitational acceleration.
        bathymetry: The bathymetry ``Z(x, *args)``, or ``None`` for a flat
            bottom.
        args: Extra arguments of ``bathymetry``, as arrays (not in a closure).
    """

    def __init__(
        self,
        dim: int,
        gravity: float,
        bathymetry: Callable[..., scimba.xp.ndarray] | None = None,
        args: tuple = (),
    ):
        super().__init__(dim=dim)
        self.gravity = gravity
        # Leading underscores: get_fields() would register a public callable.
        self._bathymetry = bathymetry
        self._args = args

    def flux(self, w: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(q, q u + g h^2 / 2)`` in 1D, the ``(3, 2)`` tensor in 2D.

        Args:
            w: Conserved state ``(h, q)`` or ``(h, q_x, q_y)``.

        Returns:
            The flux.
        """
        head = 0.5 * self.gravity * (w[0] * w[0])
        if self.dim == 1:
            h, q = w[0], w[1]
            return scimba.xp.stack([q, q * (q / h) + head])
        h, qx, qy = w[0], w[1], w[2]
        u, v = qx / h, qy / h
        return scimba.xp.stack(
            [
                scimba.xp.stack([qx, qy]),
                scimba.xp.stack([qx * u + head, qx * v]),
                scimba.xp.stack([qx * v, qy * v + head]),
            ]
        )

    def normal_flux(self, w: scimba.xp.ndarray, n: scimba.xp.ndarray):
        """``F(w) . n``: ``(q.n, q (q.n) / h + g h^2 / 2 n)``, without the tensor.

        Args:
            w: Conserved state ``(h, q)`` or ``(h, q_x, q_y)``.
            n: Unit normal, shape ``(dim,)``.

        Returns:
            The normal flux.
        """
        head = 0.5 * self.gravity * (w[0] * w[0])
        h = w[0]
        if self.dim == 1:
            q = w[1]
            return scimba.xp.stack([q * n[0], (q * n[0]) * (q / h) + head * n[0]])
        qx, qy = w[1], w[2]
        qn = qx * n[0] + qy * n[1]
        un = qn / h
        return scimba.xp.stack([qn, qx * un + head * n[0], qy * un + head * n[1]])

    def construct_R(self, u: ParamVecFunction) -> ParamVecFunction | None:  # noqa: N802
        """The bathymetry source ``(0, g h grad Z)``, or ``None`` on a flat bottom.

        Args:
            u: The conserved state.

        Returns:
            The source, of the same size as ``u``.
        """
        if self._bathymetry is None:
            return None
        h = u.components()[0]
        grad_z = bathymetry_gradient(h, self._bathymetry, self._args)
        source = [(self.gravity * h) * grad_z[i] for i in range(self.dim)]
        return ParamVecFunction.cat([h * 0.0, *source])
