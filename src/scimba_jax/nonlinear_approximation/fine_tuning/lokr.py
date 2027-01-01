# ruff: noqa: N803
"""LoKr adapter: Kronecker product of a small full matrix and a low-rank one."""

from __future__ import annotations

from math import isqrt, sqrt
from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


def _split(n: int) -> tuple[int, int]:
    """``(a, n // a)`` with ``a`` the largest divisor of ``n`` not above ``sqrt(n)``."""
    a = isqrt(n)
    while n % a:
        a -= 1
    return a, n // a


class LoKr(Adapter):
    """Low-rank Kronecker adaptation ``Delta W = scale * kron(W1, B2 A2)``.

    With ``out = o1 o2`` and ``in = i1 i2``: ``W1`` is ``(o1, i1)`` (full),
    ``B2 A2`` is ``(o2, i2)`` of rank ``r``. For a prime ``out`` or ``in`` the
    corresponding factor is 1 and the adapter reduces to a (scaled) low-rank
    one. The layer keeps the frozen residual ``W0 - Delta W(0)``, so the
    identity at initialisation is exact up to rounding.

    Args:
        W1: Full factor, shape ``(o1, i1)``.
        B2: Up-projection of the second factor, shape ``(o2, r)``.
        A2: Down-projection of the second factor, shape ``(r, i2)``.
        scale: Frozen scalar multiplying the Kronecker product.
    """

    W1 = trainable(True)
    B2 = trainable(True)
    A2 = trainable(True)

    def __init__(
        self, W1: scimba.Array, B2: scimba.Array, A2: scimba.Array, scale: float = 1.0
    ):
        self.W1 = W1
        self.B2 = B2
        self.A2 = A2
        self.scale = scimba.xp.asarray(scale, dtype=W1.dtype)

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array,
        r: int = 2,
        init_scale: float = 1e-2,
        **cfg: Any,
    ) -> tuple[LoKr, scimba.Array]:
        """Build a LoKr adapter and the frozen residual weight.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Random key.
            r: Rank of the second factor, clipped to ``min(o2, i2)``.
            init_scale: Standard deviation factor of ``B2``.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0 - Delta W(0))``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown LoKr options: {sorted(cfg)}")
        out_f, in_f = weight.shape
        (o1, o2), (i1, i2) = _split(out_f), _split(in_f)
        r = max(1, min(int(r), o2, i2))
        k1, k2, k3 = scimba.random.split(key, 3)
        W1 = scimba.random.normal(k1, (o1, i1), dtype=weight.dtype) / sqrt(i1)
        A2 = scimba.random.normal(k2, (r, i2), dtype=weight.dtype) / sqrt(i2)
        B2 = init_scale * scimba.random.normal(k3, (o2, r), dtype=weight.dtype)
        adapter = cls(W1, B2, A2, 1.0)
        return adapter, weight - adapter.delta_weight()

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Apply ``kron(W1, W2)`` as ``W1 X W2^T`` on the reshaped input."""
        o1, i1 = self.W1.shape
        o2, _ = self.B2.shape
        W2 = self.B2 @ self.A2
        X = x.reshape(*x.shape[:-1], i1, W2.shape[1])
        Y = scimba.xp.einsum("ab,...bd->...ad", self.W1, X)
        Y = scimba.xp.einsum("...ad,cd->...ac", Y, W2)
        return self.scale * Y.reshape(*x.shape[:-1], o1 * o2)

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``scale * kron(W1, B2 A2)``."""
        W2 = self.B2 @ self.A2
        o1, i1 = self.W1.shape
        o2, i2 = W2.shape
        full = scimba.xp.einsum("ab,cd->acbd", self.W1, W2)
        return self.scale * full.reshape(o1 * o2, i1 * i2)

    def n_params(self) -> int:
        """Number of trainable scalars, ``o1 i1 + r (o2 + i2)``."""
        return int(
            scimba.xp.size(self.W1) + scimba.xp.size(self.B2) + scimba.xp.size(self.A2)
        )
