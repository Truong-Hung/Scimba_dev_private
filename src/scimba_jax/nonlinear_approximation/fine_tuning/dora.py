# ruff: noqa: N803
"""DoRA adapter: weight decomposition into row magnitude and direction."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.lora import LoRA
from scimba_jax.nonlinear_approximation.fine_tuning.low_rank import LowRankAdapter
from scimba_jax.utils.scimba_pytree import trainable


class DoRA(LowRankAdapter):
    """Weight-decomposed low-rank adaptation.

    With ``V = W + scale B A`` (``W`` the frozen residual weight of the layer)
    the adapted weight is ``W' = diag(m) V / ||V||_row``: the direction of every
    row comes from the low-rank update and its norm from the trainable vector
    ``m``. At initialisation (LoRA type factors, ``m = ||W0||_row``,
    residual ``W0 - scale B0 A0``) ``V = W0`` and ``W' = W0``.

    Args:
        A: Down-projection, shape ``(r, in)``.
        B: Up-projection, shape ``(out, r)``.
        m: Row magnitudes, shape ``(out,)``.
        scale: Scalar multiplying ``B A``.
    """

    m = trainable(True)

    def __init__(
        self, A: scimba.Array, B: scimba.Array, m: scimba.Array, scale: float = 1.0
    ):
        super().__init__(A, B, scale)
        self.m = m

    @classmethod
    def init(
        cls, weight: scimba.Array, *, key: scimba.Array, **cfg: Any
    ) -> tuple[DoRA, scimba.Array]:
        """Build a DoRA adapter and the frozen residual weight.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Random key.
            **cfg: Options of :meth:`LoRA.init` (``r``, ``alpha``, ``rs``,
                ``init_scale``).

        Returns:
            ``(adapter, W0 - scale B0 A0)``.
        """
        lora, residual = LoRA.init(weight, key=key, **cfg)
        m = scimba.xp.sqrt(scimba.xp.sum(weight**2, axis=1))
        return cls(lora.A, lora.B, m, lora.scale), residual

    def _adapted(self, weight: scimba.Array) -> scimba.Array:
        V = weight + self.scale * (self.B @ self.A)
        norm = scimba.xp.sqrt(scimba.xp.sum(V**2, axis=1, keepdims=True))
        return (self.m[:, None] / norm) * V

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``x (W' - W)^T`` (the dense ``W'`` is formed: ``out x in``)."""
        return x @ (self._adapted(weight) - weight).T

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``W' - W``."""
        return self._adapted(weight) - weight

    def n_params(self) -> int:
        """Number of trainable scalars, ``r (in + out) + out``."""
        return int(
            scimba.xp.size(self.A) + scimba.xp.size(self.B) + scimba.xp.size(self.m)
        )
