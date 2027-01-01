"""Galerkin reduced solve of a FOM residual on a reduced basis.

``a`` solves ``Phi^T R(offset + Phi a) = 0`` by reduced Newton steps, the
Jacobian applied to the ``r`` modes through the residual's linearisation (no
assembled ``N x N`` matrix). The online cost still scales with ``N``: this is
the non-hyper-reduced reference the reduced models of phase B are measured
against, and the solve behind :class:`~scimba_jax.rom.basis.WeakGreedy`.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.rom.basis import ReducedBasis, StructuredReducedBasis
from scimba_jax.rom.field import ReducedField


def reduced_galerkin_coefficients(
    residual: Callable,
    modes: scimba.xp.ndarray,
    offset: scimba.xp.ndarray | None = None,
    n_newton: int = 1,
    a0: scimba.xp.ndarray | None = None,
    mask: scimba.xp.ndarray | None = None,
) -> scimba.xp.ndarray:
    """``n_newton`` Newton steps on ``Phi^T R(offset + Phi a) = 0``.

    One step from ``a = 0`` is exact for a residual affine in ``u``.

    Args:
        residual: ``(N,) -> (N,)``, the FOM residual.
        modes: ``(N, r)``, the trial and test basis ``Phi``.
        offset: ``(N,)``, the lifting; zero if None.
        n_newton: Number of Newton steps (static).
        a0: Starting coefficients; zero if None.
        mask: ``(r,)`` reduced mask of a basis built with ``tol`` and
            ``r_max`` (identity on the masked unknowns), or None.

    Returns:
        ``(r,)``.
    """
    n, r = modes.shape
    a = scimba.xp.zeros(r, dtype=modes.dtype) if a0 is None else a0
    base = scimba.xp.zeros(n, dtype=modes.dtype) if offset is None else offset
    for _ in range(n_newton):
        value, jvp = scimba.linearize(residual, base + modes @ a)
        j_phi = scimba.vmap(jvp, in_axes=1, out_axes=1)(modes)
        k, f = modes.T @ j_phi, modes.T @ value
        if mask is not None:
            k = k * (mask[:, None] * mask[None, :]) + scimba.xp.diag(1.0 - mask)
            f = f * mask
        a = a - scimba.xp.linalg.solve(k, f)
    return a


def scheme_residual(scheme: Any) -> Callable:
    """The scheme's FOM residual on flat DOFs, ``(N,) -> (N,)``.

    Args:
        scheme: A Galerkin scheme (FEM or DG, one space or several).

    Returns:
        The residual function.
    """
    assembly = type(scheme)._make_assembly_fn()
    shape = scheme._initial_dofs().shape

    def residual(u):
        return assembly(scheme, u.reshape(shape)).reshape(-1)

    return residual


def reduced_galerkin_solve(
    basis: ReducedBasis | StructuredReducedBasis,
    scheme: Any,
    lifting: scimba.xp.ndarray | None = None,
    n_newton: int = 1,
) -> ReducedField:
    """Galerkin reduced solution of a (not yet solved) scheme.

    Args:
        basis: The reduced basis of the homogeneous snapshots (one block or
            structured; the test space is the same block-diagonal one).
        scheme: The scheme for the new parameter.
        lifting: ``(N,)`` Dirichlet lifting for this parameter; zero if None.
        n_newton: Reduced Newton steps (1 is exact for a linear scheme).

    Returns:
        The reduced field ``Phi a + lifting``.
    """
    a = reduced_galerkin_coefficients(
        scheme_residual(scheme),
        basis.full_modes(),
        lifting,
        n_newton,
        mask=basis.reduced_mask(),
    )
    return ReducedField(basis, a, lifting)
