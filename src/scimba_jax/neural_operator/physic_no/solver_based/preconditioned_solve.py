"""A differentiable preconditioned Newton step whose preconditioner is an argument.

Forward: ``F(theta, u_0) + J (u - u_0) = 0`` by preconditioned Krylov. Backward
(implicit function theorem): ``J^T lam = g``, then ``-(dF/dtheta)^T lam``, with
the same preconditioner; the preconditioner gets a zero gradient.
"""

from __future__ import annotations

import functools
from typing import Any

import scimba
from scimba_jax.linear_approximation.solvers.krylov import linear_solve


@functools.partial(scimba.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4, 5))
def solve_preconditioned(
    assembly_fn: Any,
    jvp_fn: Any,
    shape: tuple,
    krylov: str,
    tol: float,
    max_iter_linear: int,
    scheme: Any,
    dofsl_init: scimba.xp.ndarray,
    preconditioner: Any,
) -> scimba.xp.ndarray:
    """One differentiable preconditioned Newton step.

    Args:
        assembly_fn: ``(scheme, dofsl) -> residual``, static (memoised per
            class).
        jvp_fn: ``(scheme, dofsl, v) -> J v``, static.
        shape: The scheme's DOF shape.
        krylov: ``"bicgstab"``, ``"gmres"`` or ``"lax"`` (CG), see
            :func:`~...solvers.krylov.linear_solve`.
        tol: Krylov tolerance.
        max_iter_linear: Krylov iteration cap (under ``vmap``, the whole batch
            runs until the last member converges).
        scheme: The scheme, carrying the learned parameters (differentiable).
        dofsl_init: Initial iterate, flat.
        preconditioner: An object with ``cycle(u, b)``, passed as a pytree.

    Returns:
        The DOFs, flat.
    """
    return _forward(
        assembly_fn,
        jvp_fn,
        shape,
        krylov,
        tol,
        max_iter_linear,
        scheme,
        dofsl_init,
        preconditioner,
    )[0]


def _forward(
    assembly_fn: Any,
    jvp_fn: Any,
    shape: tuple,
    krylov: str,
    tol: float,
    max_iter_linear: int,
    scheme: Any,
    dofsl_init: scimba.xp.ndarray,
    precond: Any,
) -> tuple:
    """The step itself, plus what the backward pass reads."""
    dofsl_shaped = dofsl_init.reshape(shape)
    residual = assembly_fn(scheme, dofsl_shaped).reshape(-1)
    n_dofs = scimba.xp.size(residual)

    def matvec(v):
        return jvp_fn(scheme, dofsl_shaped, v.reshape(shape)).reshape(-1)

    delta, _, _ = linear_solve(
        krylov,
        matvec,
        -residual,
        tol,
        lambda r: precond.cycle(scimba.xp.zeros(n_dofs), r),
        max_iter_linear,
    )
    dofsl = dofsl_init + delta
    return dofsl, (scheme, dofsl, precond)


def _fwd(
    assembly_fn: Any,
    jvp_fn: Any,
    shape: tuple,
    krylov: str,
    tol: float,
    max_iter_linear: int,
    scheme: Any,
    dofsl_init: scimba.xp.ndarray,
    precond: Any,
) -> tuple:
    """The ``custom_vjp`` forward pass: the step and its residuals."""
    dofsl, residuals = _forward(
        assembly_fn,
        jvp_fn,
        shape,
        krylov,
        tol,
        max_iter_linear,
        scheme,
        dofsl_init,
        precond,
    )
    return dofsl, residuals


def _bwd(
    assembly_fn: Any,
    jvp_fn: Any,
    shape: tuple,
    krylov: str,
    tol: float,
    max_iter_linear: int,
    residuals: tuple,
    cotangent: scimba.xp.ndarray,
) -> tuple:
    """The backward pass by the implicit function theorem."""
    scheme, dofsl, precond = residuals
    dofsl_shaped = dofsl.reshape(shape)
    n_dofs = scimba.xp.size(dofsl)

    def matvec(v):
        return jvp_fn(scheme, dofsl_shaped, v.reshape(shape)).reshape(-1)

    transpose = scimba.linear_transpose(matvec, scimba.xp.zeros(n_dofs))

    def matvec_transposed(w):
        return transpose(w)[0]

    lam, _, _ = linear_solve(
        krylov,
        matvec_transposed,
        cotangent.reshape(-1),
        tol,
        lambda r: precond.cycle(scimba.xp.zeros(n_dofs), r),
        max_iter_linear,
    )

    def residual_of(scheme_pytree):
        return assembly_fn(scheme_pytree, dofsl_shaped).reshape(-1)

    _, pull_back = scimba.vjp(residual_of, scheme)
    (grad_scheme,) = pull_back(-lam)

    # Zero for the preconditioner (it accelerates, it does not learn) and the
    # initial iterate (the solution does not depend on it).
    return (
        grad_scheme,
        scimba.xp.zeros_like(dofsl),
        scimba.tree_util.tree_map(scimba.xp.zeros_like, precond),
    )


solve_preconditioned.defvjp(_fwd, _bwd)


__all__ = ["solve_preconditioned"]
