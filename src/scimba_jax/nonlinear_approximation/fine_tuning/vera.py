# ruff: noqa: N803
"""VeRA adapter: frozen random matrices, trainable scaling vectors."""

from __future__ import annotations

from math import sqrt
from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


class VeRA(Adapter):
    """Vector-based random-matrix adaptation ``Delta W = diag(b) B diag(d) A``.

    ``A`` (``(r, in)``) and ``B`` (``(out, r)``) are random and frozen, only
    the vectors ``d`` (``r``) and ``b`` (``out``) are trained. Both start non
    zero (classic VeRA starts with ``b = 0``, which makes the Gram matrix
    singular), and the layer keeps the frozen residual ``W0 - Delta W(0)``, so
    the identity at initialisation is exact up to rounding. ``A`` and ``B`` are
    stored per layer (they are frozen leaves, regenerable from the key).

    Args:
        A: Frozen random matrix, shape ``(r, in)``.
        B: Frozen random matrix, shape ``(out, r)``.
        d: Trainable vector, shape ``(r,)``.
        b: Trainable vector, shape ``(out,)``.
    """

    d = trainable(True)
    b = trainable(True)
    A = trainable(False)
    B = trainable(False)

    def __init__(
        self, A: scimba.Array, B: scimba.Array, d: scimba.Array, b: scimba.Array
    ):
        self.A = A
        self.B = B
        self.d = d
        self.b = b

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array,
        r: int = 8,
        d_init: float = 0.1,
        b_init: float = 1e-2,
        **cfg: Any,
    ) -> tuple[VeRA, scimba.Array]:
        """Build a VeRA adapter and the frozen residual weight.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Random key of the frozen matrices.
            r: Rank of the frozen matrices.
            d_init: Initial value of every entry of ``d``.
            b_init: Initial value of every entry of ``b``.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0 - Delta W(0))``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown VeRA options: {sorted(cfg)}")
        out_f, in_f = weight.shape
        r = max(1, int(r))
        key_a, key_b = scimba.random.split(key)
        A = scimba.random.normal(key_a, (r, in_f), dtype=weight.dtype) / sqrt(in_f)
        B = scimba.random.normal(key_b, (out_f, r), dtype=weight.dtype) / sqrt(r)
        d = d_init * scimba.xp.ones((r,), dtype=weight.dtype)
        b = b_init * scimba.xp.ones((out_f,), dtype=weight.dtype)
        adapter = cls(A, B, d, b)
        return adapter, weight - adapter.delta_weight()

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``b * (((x A^T) * d) B^T)``."""
        return (((x @ self.A.T) * self.d) @ self.B.T) * self.b

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``diag(b) B diag(d) A``."""
        return self.b[:, None] * ((self.B * self.d[None, :]) @ self.A)

    def n_params(self) -> int:
        """Number of trainable scalars, ``r + out``."""
        return int(scimba.xp.size(self.d) + scimba.xp.size(self.b))
