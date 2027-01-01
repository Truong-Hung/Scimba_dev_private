"""Bias-only adapter (BitFit)."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


class BiasAdapter(Adapter):
    """Additive correction ``b' = b + db`` of the bias (BitFit).

    The weight and the bias of the layer are frozen; ``db`` starts at zero.
    The merge changes the bias only (a layer without bias gets one).

    Args:
        db: Bias correction, shape ``(out,)``.
    """

    db = trainable(True)

    def __init__(self, db: scimba.Array):
        self.db = db

    @classmethod
    def init(
        cls, weight: scimba.Array, *, key: scimba.Array | None = None, **cfg: Any
    ) -> tuple[BiasAdapter, scimba.Array]:
        """Build the adapter; the weight is returned unchanged.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Unused.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown BiasAdapter options: {sorted(cfg)}")
        return cls(scimba.xp.zeros((weight.shape[0],), dtype=weight.dtype)), weight

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``db`` (broadcast against the output by the layer)."""
        return self.db

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Zero matrix: the adapter does not change the weight."""
        return scimba.xp.zeros_like(weight)

    def merge_bias(self, bias: scimba.Array | None) -> scimba.Array:
        """Return ``bias + db`` (``db`` if the layer has no bias)."""
        return self.db if bias is None else bias + self.db

    def n_params(self) -> int:
        """Number of trainable scalars, ``out``."""
        return int(scimba.xp.size(self.db))
