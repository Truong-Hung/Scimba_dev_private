"""Second-order fine-tuning helpers: recommended options and the gauge choice.

See ``doc_math/04_second_order.html`` for the measurements behind the values.
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.api import _collect, _fresh
from scimba_jax.nonlinear_approximation.fine_tuning.low_rank import LowRankAdapter
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.scanned_mlp import ScannedMLP

#: Keyword arguments of ``Projector(..., optimizer=name)`` that suit an adapted
#: space (measured on the 2D Laplace PINN, see the doc page). The optimizers not
#: listed keep their defaults. The defaults for a non-adapted model are unchanged.
SECOND_ORDER_OPTIONS: dict[str, dict[str, Any]] = {
    # Levenberg-Marquardt type damping of the Gram: the bilinear adapter
    # parametrisation has curvature that the default 1e-6 does not control.
    "ENG": {"matrix_regularization": 1e-4},
    "MFENG": {"matrix_regularization": 1e-4},
    # Singular value cut of the pseudo inverse (absolute, scaled Jacobian).
    "ANaGRAM": {"svd_threshold": 1e-2},
}


def second_order_options(optimizer: str, **overrides: Any) -> dict[str, Any]:
    """Recommended ``Projector`` keyword arguments for an adapted space.

    Args:
        optimizer: Name of the optimizer ("ENG", "ANaGRAM", "SS-BFGS"...).
        **overrides: Replace or add options.

    Returns:
        A new dict, to be given as ``Projector(..., optimizer=name, **opts)``.
    """
    return {**SECOND_ORDER_OPTIONS.get(optimizer, {}), **overrides}


def _balance(a: Any, b: Any) -> tuple[Any, Any]:
    """Balanced factors of ``B A``: ``A A^T = B^T B`` (same product)."""
    q_b, r_b = scimba.xp.linalg.qr(b)
    q_a, r_a = scimba.xp.linalg.qr(a.T)
    u, s, vh = scimba.xp.linalg.svd(r_b @ r_a.T)
    root = scimba.xp.sqrt(s)
    return (root[:, None] * vh) @ q_a.T, q_b @ (u * root[None, :])


def balance_adapters(model: Any) -> Any:
    """Move every low-rank adapter to its balanced gauge, output unchanged.

    ``(A, B) -> (G A, B G^-1)`` leaves ``B A`` unchanged; this picks the ``G``
    with ``A A^T = B^T B`` (equal singular values on both sides). It is optional:
    measured neutral on convergence (doc page), useful to reset the factors
    between two fine-tuning stages. LoRA, PiSSA and DoRA adapters of Linear
    layers and of stacked layers are handled; other adapters are left alone.

    Args:
        model: An adapted model.

    Returns:
        A new model with balanced low-rank adapters.
    """
    new = _fresh(model)
    entries: list[tuple[str, Any]] = []
    _collect(new, "", entries)
    for _, node in entries:
        ad = getattr(node, "adapter", None)
        if not isinstance(ad, LowRankAdapter):
            continue
        if isinstance(node, Linear):
            ad.A, ad.B = _balance(ad.A, ad.B)
        elif isinstance(node, ScannedMLP):
            ad.A, ad.B = scimba.vmap(_balance)(ad.A, ad.B)
    return new


__all__ = ["SECOND_ORDER_OPTIONS", "balance_adapters", "second_order_options"]
