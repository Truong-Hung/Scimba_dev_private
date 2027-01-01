"""Inverting a finite-element mass matrix: consistent solve or lumping.

``"cg"`` (default) solves ``M u = b`` matrix-free with a Jacobi-preconditioned
Krylov method. ``"row_sum"``, ``"hrz"`` and ``"lobatto"`` replace ``M`` by a
diagonal; only ``row_sum`` reproduces constants for every basis.
"""

from __future__ import annotations

from typing import Callable

import scimba

#: The rules that make a mass DIAGONAL, as opposed to the consistent solve.
LUMPING_RULES = ("row_sum", "hrz", "lobatto")

#: Everything ``VariablesFE(mass=...)`` accepts.
MASS_RULES = ("cg", *LUMPING_RULES)

#: Relative residual at which the consistent solve stops (float64).
CONSISTENT_RTOL = 1e-13


def lumped_diagonal(
    mass_locals: scimba.xp.ndarray,
    connectivity: scimba.xp.ndarray,
    n_dofs: int,
    rule: str,
) -> scimba.xp.ndarray:
    """The diagonal of a lumped mass, computed from the local masses.

    Args:
        mass_locals: ``(n_cells, nb_basis, nb_basis)``, the mass of each cell
            (assembled with the Lobatto rule for ``"lobatto"``).
        connectivity: ``(n_cells, nb_basis)``, the global dof of each local
            dof.
        n_dofs: Number of global dofs.
        rule: One of :data:`LUMPING_RULES`.

    Returns:
        ``(n_dofs,)``, strictly positive for ``"hrz"``.

    Raises:
        ValueError: If the rule is unknown.
    """
    if rule not in LUMPING_RULES:
        raise ValueError(f"unknown lumping rule {rule!r}; pick one of {LUMPING_RULES}")

    flat = connectivity.ravel()

    if rule == "row_sum":
        # d_a = sum_b M_ab = integral of phi_a.
        return scimba.at(scimba.xp.zeros(n_dofs))[flat].add(
            mass_locals.sum(axis=2).ravel()
        )

    # The two others start from the diagonal of the blocks.
    diagonal = assembled_diagonal(mass_locals, connectivity, n_dofs)
    if rule == "lobatto":
        # Assembled with the nodal quadrature, the mass is its diagonal.
        return diagonal

    # hrz: the diagonal rescaled to the total mass.
    total = mass_locals.sum()
    return diagonal * (total / diagonal.sum())


def assembled_diagonal(
    mass_locals: scimba.xp.ndarray,
    connectivity: scimba.xp.ndarray,
    n_dofs: int,
) -> scimba.xp.ndarray:
    """The diagonal of the assembled mass, ``M_aa``, without assembling it.

    Args:
        mass_locals: ``(n_cells, nb_basis, nb_basis)``.
        connectivity: ``(n_cells, nb_basis)``.
        n_dofs: Number of global dofs.

    Returns:
        ``(n_dofs,)``.
    """
    return scimba.at(scimba.xp.zeros(n_dofs, dtype=mass_locals.dtype))[
        connectivity.ravel()
    ].add(scimba.xp.diagonal(mass_locals, axis1=1, axis2=2).ravel())


def mass_matvec(
    mass_locals: scimba.xp.ndarray,
    connectivity: scimba.xp.ndarray,
    n_dofs: int,
) -> Callable[[scimba.xp.ndarray], scimba.xp.ndarray]:
    """``v -> M v`` on one variable, without forming ``M``.

    Takes a vector ``(n_dofs,)``; several variables go through ``vmap``.

    Args:
        mass_locals: ``(n_cells, nb_basis, nb_basis)``.
        connectivity: ``(n_cells, nb_basis)``.
        n_dofs: Number of global dofs.

    Returns:
        A function ``(n_dofs,) -> (n_dofs,)``.
    """
    flat = connectivity.ravel()

    def matvec(v):
        product = scimba.xp.einsum("kij,kj->ki", mass_locals, v[connectivity])
        return scimba.at(scimba.xp.zeros(n_dofs, dtype=product.dtype))[flat].add(
            product.ravel()
        )

    return matvec


def solve_consistent(
    mass_locals: scimba.xp.ndarray,
    connectivity: scimba.xp.ndarray,
    n_dofs: int,
    rhs: scimba.xp.ndarray,
    symmetric: bool = True,
    rtol: float = CONSISTENT_RTOL,
    max_iter: int | None = None,
) -> scimba.xp.ndarray:
    """``M u = b`` matrix-free, preconditioned by the assembled diagonal.

    Differentiable through ``lax.custom_linear_solve`` (the adjoint is one more
    solve); the Krylov loop is never differentiated.

    Args:
        mass_locals: ``(n_cells, nb_basis, nb_basis)``, rows indexed by the
            test basis, columns by the trial basis.
        connectivity: ``(n_cells, nb_basis)``.
        n_dofs: Number of global dofs.
        rhs: ``(n_dofs, out_dim)``.
        symmetric: True for a Galerkin mass (CG); False for a Petrov-Galerkin
            one (GMRES).
        rtol: Stop when ``||b - M u|| <= rtol ||b||``, raised to a hundred
            machine epsilons when the dtype cannot reach it (float32).
        max_iter: Iteration cap; ``None`` means four times the problem size
            for CG (see the NOTES: in floating point CG needs more than ``n``
            iterations on a mass whose scaled condition is in the thousands,
            the Hermite-Bezier one) and the Krylov method's default for GMRES.

    Returns:
        ``(n_dofs, out_dim)``.
    """
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax, fgmres_lax

    inverse = 1.0 / assembled_diagonal(mass_locals, connectivity, n_dofs)
    matvec = mass_matvec(mass_locals, connectivity, n_dofs)
    rtol = max(rtol, 100.0 * float(scimba.xp.finfo(rhs.dtype).eps))
    krylov = cg_lax if symmetric else fgmres_lax
    if max_iter is None and symmetric:
        max_iter = 4 * int(n_dofs)

    def solve(operator, b):
        x, _, _ = krylov(
            operator,
            b,
            tol=rtol * scimba.xp.linalg.norm(b),
            precond=lambda r: inverse * r,
            max_iter=max_iter,
        )
        return x

    def one_variable(b):
        # M^T has the same Jacobi preconditioner: `solve` serves both.
        return scimba.lax.custom_linear_solve(
            matvec,
            b,
            solve,
            transpose_solve=None if symmetric else solve,
            symmetric=symmetric,
        )

    return scimba.vmap(one_variable, in_axes=1, out_axes=1)(rhs)
