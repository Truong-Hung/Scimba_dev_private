# ruff: noqa: N803
"""Shared implementation of the low-rank adapters ``Delta W = scale * B A``."""

from __future__ import annotations

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


class LowRankAdapter(Adapter):
    """Low-rank correction ``Delta W = scale * B @ A`` (LoRA, PiSSA).

    ``A`` has shape ``(r, in)`` and ``B`` shape ``(out, r)``, so the layer
    stores ``W`` as ``(out, in)``. ``scale`` is a frozen scalar. The pair
    ``(A, B)`` has a gauge of dimension ``r^2``: ``(A, B) -> (G A, B G^-1)``
    leaves ``Delta W`` unchanged for any invertible ``G``.

    Args:
        A: Down-projection, shape ``(r, in)``.
        B: Up-projection, shape ``(out, r)``.
        scale: Scalar multiplying ``B A``.
    """

    A = trainable(True)
    B = trainable(True)

    def __init__(self, A: scimba.Array, B: scimba.Array, scale: float = 1.0):
        self.A = A
        self.B = B
        self.scale = scimba.xp.asarray(scale, dtype=A.dtype)

    @property
    def rank(self) -> int:
        """Rank ``r`` of the factorisation."""
        return self.A.shape[0]

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``scale * (x A^T) B^T``, computed without forming ``B A``.

        Args:
            x: Input, shape ``(..., in)``.
            weight: Unused (the correction is additive).

        Returns:
            Correction of shape ``(..., out)``.
        """
        return self.scale * ((x @ self.A.T) @ self.B.T)

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``scale * B A`` of shape ``(out, in)`` (``weight`` is unused)."""
        return self.scale * (self.B @ self.A)

    def n_params(self) -> int:
        """Number of trainable scalars, ``r (in + out)``."""
        return int(scimba.xp.size(self.A) + scimba.xp.size(self.B))
