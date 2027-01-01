"""PiSSA adapter: the principal singular directions are the trainable part."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.low_rank import LowRankAdapter


class PiSSA(LowRankAdapter):
    """Principal singular values and vectors adaptation.

    With the truncated SVD ``W0 = U S V^T``, the adapter is
    ``B = U_r S_r^(1/2)``, ``A = S_r^(1/2) V_r^T`` (``scale = 1``) and the layer
    keeps the frozen residual ``W0 - B A``: the adapted layer computes exactly
    ``W0`` at initialisation, and the trainable part starts on the dominant
    subspace of the weight.
    """

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array | None = None,
        r: int = 4,
        **cfg: Any,
    ) -> tuple[PiSSA, scimba.Array]:
        """Build a PiSSA adapter and the frozen residual weight.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Unused (the construction is deterministic).
            r: Rank, clipped to ``min(out, in)``.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0 - B A)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown PiSSA options: {sorted(cfg)}")
        out_f, in_f = weight.shape
        r = max(1, min(int(r), out_f, in_f))
        U, S, Vh = scimba.xp.linalg.svd(weight, full_matrices=False)
        root = scimba.xp.sqrt(S[:r])
        B = U[:, :r] * root[None, :]
        A = root[:, None] * Vh[:r, :]
        adapter = cls(A, B, 1.0)
        return adapter, weight - adapter.delta_weight()
