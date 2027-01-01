"""Local manifolds: the change of coefficients between two manifolds with modes.

Romor, Stabile and Rozza (JCP 524, 2025) partition time or the parameters
into regions, one manifold per region, and switch from one to the next with a
map computed once on the POD coefficients. For manifolds whose decoders end
with fixed modes ``B1``, ``B2`` (a POD, a POD + network) it is the
``X``-orthogonal projection of ``span(B1)`` onto ``span(B2)``:
``T21 = (B2^T X B2)^{-1} B2^T X B1`` (``B2^T X B1`` when ``B2`` is
``X``-orthonormal). The container that holds the members and switches between
them in time is phase M4 of the plan.

Plan: ``notes/rom_hyperreduction_autoencoders_plan.md`` (2.7).
"""

from __future__ import annotations

from typing import Any

import scimba

__all__ = ["transition_map"]


def _modes(manifold: Any) -> Any:
    """``B`` of a reduced basis or of a manifold with stored modes."""
    if hasattr(manifold, "has_stored_modes"):
        if not manifold.has_stored_modes:
            raise ValueError(
                f"{type(manifold).__name__} stores no modes (B = Id): the "
                "transition between decoders without modes is their encoder "
                "applied to the decoded field"
            )
        return manifold.feature_modes()
    if hasattr(manifold, "full_modes"):
        return manifold.full_modes()
    raise ValueError(f"{type(manifold).__name__}: give a reduced basis or a manifold")


def transition_map(m1: Any, m2: Any) -> Any:
    """``T21`` (p2 x p1): the coefficients in ``B2`` of the fields of ``span(B1)``.

    ``B2 T21 c`` is the ``X``-projection of ``B1 c`` on ``span(B2)``, ``X`` the
    inner product of ``m2`` (with
    :meth:`~scimba_jax.rom.inner_product.InnerProduct.field_scaled`, the field
    scalings are inside ``X``).

    Args:
        m1: The manifold (or reduced basis) switched from.
        m2: The manifold (or reduced basis) switched to.

    Returns:
        ``(p2, p1)``.

    Raises:
        ValueError: When a manifold stores no modes, or the sizes differ.
    """
    b1, b2 = _modes(m1), _modes(m2)
    if b1.shape[0] != b2.shape[0]:
        raise ValueError(f"modes of {b1.shape[0]} and {b2.shape[0]} DOFs")
    x = m2.full_inner_product()
    xb2 = x.apply(b2)
    return scimba.xp.linalg.solve(xb2.T @ b2, xb2.T @ b1)
