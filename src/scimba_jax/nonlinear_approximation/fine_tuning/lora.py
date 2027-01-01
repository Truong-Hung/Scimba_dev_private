"""LoRA adapter with a frozen residual (exact identity at initialisation)."""

from __future__ import annotations

from math import sqrt
from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.low_rank import LowRankAdapter


class LoRA(LowRankAdapter):
    """Low-rank adaptation ``Delta W = scale * B A`` of a pre-trained weight.

    Unlike the classic LoRA (``B = 0``), both factors are initialised non zero
    (a Gram matrix with no structural zero block), and the layer keeps the
    frozen residual ``W0 - scale * B0 A0``, so that the adapted layer computes
    exactly ``W0`` at initialisation.
    """

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array,
        r: int = 4,
        alpha: float | None = None,
        rs: bool = False,
        init_scale: float = 1e-2,
        **cfg: Any,
    ) -> tuple[LoRA, scimba.Array]:
        """Build a LoRA adapter and the frozen residual weight.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Random key.
            r: Rank, clipped to ``min(out, in)``.
            alpha: Scaling numerator. Defaults to ``r`` (``scale = 1``, or
                ``sqrt(r)`` with ``rs``).
            rs: Rank-stabilised scaling ``alpha / sqrt(r)`` instead of
                ``alpha / r``.
            init_scale: Standard deviation factor of ``B0``.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0 - scale * B0 A0)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown LoRA options: {sorted(cfg)}")
        out_f, in_f = weight.shape
        r = max(1, min(int(r), out_f, in_f))
        alpha = float(r) if alpha is None else float(alpha)
        scale = alpha / (sqrt(r) if rs else r)
        key_a, key_b = scimba.random.split(key)
        A = scimba.random.normal(key_a, (r, in_f), dtype=weight.dtype) / sqrt(in_f)
        B = init_scale * scimba.random.normal(key_b, (out_f, r), dtype=weight.dtype)
        adapter = cls(A, B, scale)
        return adapter, weight - adapter.delta_weight()
