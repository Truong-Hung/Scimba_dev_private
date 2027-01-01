"""Test functions at scattered points: the right-hand side of a sample projection.

The one primitive the DG and FE ``sample_projector`` share: locate a batch of
points (one ``mesh.locate``) and evaluate the test basis of each point's cell
there. The L2 projection of the measure ``sum_p w_p g_p delta_{z_p}`` has the
right-hand side ``b_i = sum_p w_p g_p phi_i(z_p)``; each space sums these rows
into its own layout (per cell for DG, per global DOF for FE) and solves with
its own mass.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values


def located_test_values(variables: Any, points: Any) -> tuple[Any, Any]:
    """The cell of every point and the test functions of that cell there.

    Args:
        variables: A ``VariablesDG`` or ``VariablesFE``.
        points: ``(n, dim)`` physical points.

    Returns:
        ``(cells, values)``: ``(n,)`` and ``(n, nb_basis, out_dim)``.
    """
    cells, x_hat, _ = variables.mesh.locate(points)
    return cells, _basis_at(variables.test_basis, cells, points, x_hat)


def located_test_trial_values(variables: Any, points: Any) -> tuple[Any, Any, Any]:
    """The cell of every point, the test and the trial functions there.

    One ``mesh.locate``; the trial values are the test values (the same
    array) for a Galerkin space. What the sample mass
    ``sum_p w_p test_i(z_p) trial_j(z_p)`` reads.

    Args:
        variables: A ``VariablesDG`` or ``VariablesFE``.
        points: ``(n, dim)`` physical points.

    Returns:
        ``(cells, test, trial)``: ``(n,)`` and twice ``(n, nb_basis, out_dim)``.
    """
    cells, x_hat, _ = variables.mesh.locate(points)
    test = _basis_at(variables.test_basis, cells, points, x_hat)
    if variables.trial_basis is variables.test_basis:
        return cells, test, test
    return cells, test, _basis_at(variables.trial_basis, cells, points, x_hat)


def _basis_at(basis: Any, cells: Any, points: Any, x_hat: Any) -> Any:
    """The functions of ``basis`` on each point's cell, ``(n, nb_basis, out_dim)``."""
    # pass the preimage only to a basis that can use it (as `evaluate` does)
    if getattr(basis, "local_basis_by_logical", None) is None:
        values = scimba.vmap(lambda c, p: basis_values(basis, c, p, None)[0])(
            cells, points
        )
    else:
        values = scimba.vmap(lambda c, p, y: basis_values(basis, c, p, y)[0])(
            cells, points, x_hat
        )
    return values


def sample_masses(test: Any, trial: Any, weights: Any) -> Any:
    """``w_p test_iv(z_p) trial_jv(z_p)`` per point: the rows of a sample mass.

    Args:
        test: ``(n, nb_basis, out_dim)``.
        trial: ``(n, nb_basis, out_dim)``.
        weights: ``(n,)``, ``(n, 1)`` or None (all ones).

    Returns:
        ``(n, out_dim, nb_basis, nb_basis)``.
    """
    rows = scimba.xp.einsum("piv,pjv->pvij", test, trial)
    if weights is None:
        return rows
    return rows * scimba.xp.reshape(weights, (-1, 1, 1, 1))


def check_sample_mass(
    counts: Any, needed: int, what: str, regularisation: float
) -> None:
    """Refuse a sample mass that is singular for want of points (host check).

    Counted on the host when the points are concrete; under a trace nothing
    can be raised, and a singular cell shows as ``inf``/``nan`` DOFs (or a
    Krylov solve that stalls): give a ``regularisation`` then.

    Args:
        counts: ``(n_units,)``, the points each unit sees (a DG cell, the
            support of an FE DOF).
        needed: the fewest points a unit needs (``nb_basis`` for a DG cell,
            1 for an FE DOF).
        what: ``"cell"`` or ``"DOF"``, for the message.
        regularisation: the regularisation; no check when positive.

    Raises:
        ValueError: when a unit sees fewer than ``needed`` points.
    """
    from scimba_jax.utils.padded_batch import is_concrete

    if regularisation > 0.0 or not is_concrete(counts):
        return
    counts = np.asarray(counts)
    short = np.flatnonzero(counts < needed)
    if short.size:
        raise ValueError(
            f"mass='samples': {short.size} {what}(s) of {counts.size} see fewer "
            f"than {needed} sample point(s) (first {short[:5].tolist()}, counts "
            f"{counts[short[:5]].tolist()}), so the sample mass is singular there. "
            "Use more particles per cell, a lower degree, or a small "
            "regularisation (M_samples + eps M, e.g. regularisation=1e-8)"
        )


def reference_rule(rule: Any) -> tuple[Any, Any] | None:
    """``(points, weights)`` on the unit cell from a rule object or a pair.

    Args:
        rule: an object with ``volumic_points`` / ``volumic_weights``
            (``UnitSquareTensorized``), a pair ``(points, weights)``
            (``composite_rule``), or None.

    Returns:
        The pair as arrays, or None.
    """
    if rule is None:
        return None
    if hasattr(rule, "volumic_points"):
        points, weights = rule.volumic_points, rule.volumic_weights
    else:
        points, weights = rule
    return scimba.xp.asarray(points), scimba.xp.asarray(weights)


def rule_points(mesh: Any, ref_rule: tuple[Any, Any] | None) -> Any:
    """The physical points of a reference rule on every cell, ``(n_cells, n_q, dim)``.

    In the order ``mesh._local_weights_points(idx, ref_rule)`` gives them,
    which is what the right-hand side assemblies read: the mesh's own points
    (``evaluate_mesh_weights_points``) when ``ref_rule`` is None.

    Args:
        mesh: the mesh.
        ref_rule: ``(points, weights)`` on the unit cell, or None.

    Returns:
        The points.
    """
    if ref_rule is None:
        return mesh.evaluate_mesh_weights_points()[1]
    return scimba.vmap(lambda idx: mesh._local_weights_points(idx, ref_rule)[1])(
        scimba.xp.arange(mesh.n_cells_total)
    )


def shifted_values(phi: Callable, u: Callable, points: Any) -> Any:
    """``u(phi(x)) J(x)`` on a batch: the target of a shifted projection.

    ``phi`` sees the WHOLE batch at once (a non-local foot is allowed) and
    returns the mapped points, or ``(mapped, jacobian)`` with ``jacobian``
    ``(n,)`` or ``(n, 1)`` at the unshifted points (``J = 1`` otherwise).

    Args:
        phi: the batch map.
        u: ``(n, dim) -> (n, k)``, read at the mapped points.
        points: ``(n, dim)``.

    Returns:
        ``(n, k)``.
    """
    mapped = phi(points)
    if not isinstance(mapped, tuple):
        return u(mapped)
    mapped, jacobian = mapped
    values = u(mapped)
    return values * scimba.xp.reshape(jacobian, (values.shape[0], 1))


def weighted_values(values: Any, weights: Any) -> Any:
    """``w_p g_p``, ``(n, k)``: the values times the sample weights.

    Args:
        values: ``(n, k)`` or ``(n,)``.
        weights: ``(n,)``, ``(n, 1)`` or None (all ones).

    Returns:
        ``(n, k)``.
    """
    values = scimba.xp.reshape(values, (values.shape[0], -1))
    if weights is None:
        return values
    return values * scimba.xp.reshape(weights, (-1, 1))


__all__ = [
    "located_test_trial_values",
    "check_sample_mass",
    "located_test_values",
    "reference_rule",
    "rule_points",
    "sample_masses",
    "shifted_values",
    "weighted_values",
]
