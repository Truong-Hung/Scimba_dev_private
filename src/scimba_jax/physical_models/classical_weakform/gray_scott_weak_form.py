"""Gray-Scott reaction-diffusion: weak form and finite-difference reference.

``d_t u = D_u Δu + b1 (1 - u) - c1 u v^2``, ``d_t v = D_v Δv - b2 v + c2 u v^2``.
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.classical_weakform.diagonal_reaction_diffusion_weak_form import (  # noqa: E501
    DiagonalReactionDiffusionWeakForm,
)


class GrayScottWeakForm(DiagonalReactionDiffusionWeakForm):
    r"""``a(u, v)`` for :math:`\partial_t U + a(U, v) = 0` (no ``linear_form``).

    The reaction depends on the trial functions, so it sits in ``a``; the
    diffusion comes from :class:`DiagonalReactionDiffusionWeakForm`.

    Args:
        dim: Spatial dimension.
        D_u: Diffusion coefficient of ``u``.
        D_v: Diffusion coefficient of ``v``.
        b1: Feed rate.
        b2: ``feed rate + kill rate``.
        c1: Reaction coefficient of ``u`` (``1`` in the textbook system).
        c2: Reaction coefficient of ``v`` (``1`` in the textbook system).
    """

    def __init__(
        self,
        dim: int,
        D_u: float,  # noqa: N803
        D_v: float,  # noqa: N803
        b1: float,
        b2: float,
        c1: float = 1.0,
        c2: float = 1.0,
    ):
        super().__init__(dim=dim, D=(D_u, D_v))
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.c1 = float(c1)
        self.c2 = float(c2)

    def reaction(
        self,
        u: list[ParamScalarFunction],
        v: list[ParamScalarFunction],
    ) -> list[ParamScalarFunction]:
        """Gray-Scott reaction terms, paired with the test functions ``v``.

        Args:
            u: The trial fields, ``[u, v]``.
            v: The test fields, ``[v_u, v_v]``.

        Returns:
            The reaction terms, one per equation.
        """
        u1, u2 = u
        v1, v2 = v
        # u1*u2*u2, never u2**2 under vmap (CLAUDE.md: exponent -> NaN via 0**0).
        reac1 = self.c1 * u1 * u2 * u2 * v1 - self.b1 * (1.0 - u1) * v1
        reac2 = -self.c2 * u1 * u2 * u2 * v2 + self.b2 * u2 * v2
        return [reac1, reac2]


# ── Independent RK4/finite-difference reference (validation only) ────────────


def gray_scott_fd_grid(bounds: tuple[float, float], n_fd: int):
    """Cell-centered ``n_fd x n_fd`` grid over the square domain ``bounds^2``.

    Args:
        bounds: ``(a_lo, a_hi)``.
        n_fd: Grid resolution per direction.

    Returns:
        ``(x, xy)``: 1-D coordinates ``(n_fd,)`` and flattened points
        ``(n_fd**2, 2)``, those of :func:`gray_scott_fd_reference`.
    """
    a_lo, a_hi = bounds
    dx = (a_hi - a_lo) / n_fd
    x = scimba.xp.linspace(a_lo + dx / 2, a_hi - dx / 2, n_fd)
    xx, yy = scimba.xp.meshgrid(x, x, indexing="ij")
    xy = scimba.xp.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)
    return x, xy


def _gray_scott_fd_rhs(u, v, D_u, D_v, b1, b2, c1, c2, dx):  # noqa: N803
    def lap_periodic(f):
        return (
            scimba.xp.roll(f, 1, 0)
            + scimba.xp.roll(f, -1, 0)
            + scimba.xp.roll(f, 1, 1)
            + scimba.xp.roll(f, -1, 1)
            - 4.0 * f
        ) / dx**2

    uv2 = u * v * v
    return (
        D_u * lap_periodic(u) + b1 * (1.0 - u) - c1 * uv2,
        D_v * lap_periodic(v) - b2 * v + c2 * uv2,
    )


@scimba.jit
def _gray_scott_fd_rk4_step(u, v, dt, D_u, D_v, b1, b2, c1, c2, dx):  # noqa: N803
    k1u, k1v = _gray_scott_fd_rhs(u, v, D_u, D_v, b1, b2, c1, c2, dx)
    k2u, k2v = _gray_scott_fd_rhs(
        u + 0.5 * dt * k1u, v + 0.5 * dt * k1v, D_u, D_v, b1, b2, c1, c2, dx
    )
    k3u, k3v = _gray_scott_fd_rhs(
        u + 0.5 * dt * k2u, v + 0.5 * dt * k2v, D_u, D_v, b1, b2, c1, c2, dx
    )
    k4u, k4v = _gray_scott_fd_rhs(
        u + dt * k3u, v + dt * k3v, D_u, D_v, b1, b2, c1, c2, dx
    )
    return (
        u + dt / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u),
        v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v),
    )


def gray_scott_fd_reference(
    u0v0: Any,
    bounds: tuple[float, float],
    D_u: float,  # noqa: N803
    D_v: float,  # noqa: N803
    b1: float,
    b2: float,
    c1: float,
    c2: float,
    t_final: float,
    n_fd: int = 160,
    dt_fd: float = 2e-5,
):
    """Independent RK4/finite-difference Gray-Scott solution, for validation.

    Periodic centered-difference Laplacian and classical RK4, on the
    :func:`gray_scott_fd_grid` grid.

    Args:
        u0v0: Initial condition, pointwise: ``(x, y) -> (u0, v0)``.
        bounds: ``(a_lo, a_hi)``, the square domain ``(a_lo, a_hi)^2``.
        D_u: Diffusion coefficient for u.
        D_v: Diffusion coefficient for v.
        b1: Feed rate.
        b2: ``feed rate + kill rate``.
        c1: Reaction coefficient for u.
        c2: Reaction coefficient for v.
        t_final: Time to solve to.
        n_fd: Grid resolution per direction.
        dt_fd: RK4 time step (explicit, so much smaller than a DG/FEM step).

    Returns:
        ``(u, v)``, each an ``(n_fd, n_fd)`` numpy array.
    """
    x, xy = gray_scott_fd_grid(bounds, n_fd)
    dx = x[1] - x[0]
    u0 = scimba.vmap(lambda p: u0v0(p)[0])(xy).reshape(n_fd, n_fd)
    v0 = scimba.vmap(lambda p: u0v0(p)[1])(xy).reshape(n_fd, n_fd)
    n_steps = int(round(t_final / dt_fd))
    u, v = u0, v0
    for _ in range(n_steps):
        u, v = _gray_scott_fd_rk4_step(u, v, dt_fd, D_u, D_v, b1, b2, c1, c2, dx)
    return np.array(u), np.array(v)
