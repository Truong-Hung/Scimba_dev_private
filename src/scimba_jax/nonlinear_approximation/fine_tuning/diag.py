"""Diagonal (per-channel) scaling adapter."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


class Diag(Adapter):
    """Multiplicative per-channel scaling ``W' = diag(1 + d) W`` (IA3 type).

    With ``side="out"`` the rows of ``W`` (output channels) are scaled, with
    ``side="in"`` the columns (input channels): ``W' = W diag(1 + d)``. The
    parameter ``d`` starts at zero, so the layer keeps ``W0`` untouched and the
    identity at initialisation is exact.

    Args:
        d: Relative scaling, shape ``(out,)`` or ``(in,)``.
        side: ``"out"`` or ``"in"``, stored as a frozen string.
    """

    d = trainable(True)

    def __init__(self, d: scimba.Array, side: str = "out"):
        self.d = d
        self.side = side

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array | None = None,
        side: str = "out",
        **cfg: Any,
    ) -> tuple[Diag, scimba.Array]:
        """Build the adapter; the weight is returned unchanged.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Unused.
            side: ``"out"`` or ``"in"``.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
            ValueError: if ``side`` is not ``"out"`` or ``"in"``.
        """
        if cfg:
            raise TypeError(f"unknown Diag options: {sorted(cfg)}")
        if side not in ("out", "in"):
            raise ValueError("side must be 'out' or 'in'")
        n = weight.shape[0] if side == "out" else weight.shape[1]
        return cls(scimba.xp.zeros((n,), dtype=weight.dtype), side), weight

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``(x W^T) * d`` (``side="out"``) or ``(x * d) W^T``.

        Args:
            x: Input, shape ``(..., in)``.
            weight: The frozen weight, shape ``(out, in)``.

        Returns:
            Correction of shape ``(..., out)``.
        """
        if self.side == "out":
            return (x @ weight.T) * self.d
        return (x * self.d) @ weight.T

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``diag(d) W`` or ``W diag(d)``."""
        if self.side == "out":
            return self.d[:, None] * weight
        return weight * self.d[None, :]

    def n_params(self) -> int:
        """Number of trainable scalars, ``out`` (or ``in``)."""
        return int(scimba.xp.size(self.d))
