"""OFT adapter: block-diagonal orthogonal rotation of the input space."""

from __future__ import annotations

from math import isqrt
from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.adapter import Adapter
from scimba_jax.utils.scimba_pytree import trainable


def _skew_basis(b: int) -> np.ndarray:
    """Constant tensor ``S`` of shape ``(b (b-1)/2, b, b)``, ``S_m = E_ij - E_ji``."""
    iu, ju = np.triu_indices(b, 1)
    S = np.zeros((len(iu), b, b))
    S[np.arange(len(iu)), iu, ju] = 1.0
    S[np.arange(len(iu)), ju, iu] = -1.0
    return S


def _block_size(m: int) -> int:
    """Block size ``b`` with ``b (b-1)/2 = m``."""
    return (1 + isqrt(1 + 8 * m)) // 2


class OFT(Adapter):
    """Orthogonal finetuning ``W' = W R^T`` with ``R`` block diagonal orthogonal.

    ``R`` has ``nb = in / b`` blocks of size ``b``, each the Cayley transform
    ``R_k = (I + Q_k)(I - Q_k)^-1`` of a skew-symmetric ``Q_k`` with
    ``b (b-1)/2`` free entries (the vector ``q[k]``). ``q = 0`` gives ``R = I``:
    the layer keeps ``W0`` untouched and the identity at initialisation is
    exact. The angles between the rows of ``W`` are preserved by every ``R``.

    Args:
        q: Skew parameters, shape ``(nb, b (b-1)/2)``.
    """

    q = trainable(True)

    def __init__(self, q: scimba.Array):
        self.q = q

    @classmethod
    def init(
        cls,
        weight: scimba.Array,
        *,
        key: scimba.Array | None = None,
        block_size: int = 4,
        **cfg: Any,
    ) -> tuple[OFT, scimba.Array]:
        """Build the adapter; the weight is returned unchanged.

        Args:
            weight: Pre-trained weight ``W0``, shape ``(out, in)``.
            key: Unused.
            block_size: Requested block size; the largest divisor of ``in`` not
                above it is used.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, W0)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
            ValueError: if the resulting block size is below 2.
        """
        if cfg:
            raise TypeError(f"unknown OFT options: {sorted(cfg)}")
        in_f = weight.shape[1]
        b = min(int(block_size), in_f)
        while in_f % b:
            b -= 1
        if b < 2:
            raise ValueError(f"no block size >= 2 divides in_features={in_f}")
        nb = in_f // b
        q = scimba.xp.zeros((nb, b * (b - 1) // 2), dtype=weight.dtype)
        return cls(q), weight

    def _blocks(self) -> scimba.Array:
        """Orthogonal blocks ``R_k``, shape ``(nb, b, b)``."""
        b = _block_size(self.q.shape[1])
        S = scimba.xp.asarray(_skew_basis(b), dtype=self.q.dtype)
        Q = scimba.xp.einsum("km,mbc->kbc", self.q, S)
        eye = scimba.xp.eye(b, dtype=self.q.dtype)
        return scimba.xp.linalg.solve(eye - Q, eye + Q)

    def __call__(
        self, x: scimba.Array, weight: scimba.Array | None = None
    ) -> scimba.Array:
        """Return ``(x R - x) W^T`` with the blocks applied to ``x``."""
        R = self._blocks()
        nb, b, _ = R.shape
        xb = x.reshape(*x.shape[:-1], nb, b)
        xr = scimba.xp.einsum("...kb,kbc->...kc", xb, R).reshape(x.shape)
        return (xr - x) @ weight.T

    def delta_weight(self, weight: scimba.Array | None = None) -> scimba.Array:
        """Dense ``W (R^T - I)``."""
        R = self._blocks()
        nb, b, _ = R.shape
        eye = scimba.xp.eye(nb, dtype=R.dtype)
        full = scimba.xp.einsum("kbc,kl->kblc", R, eye).reshape(nb * b, nb * b)
        return weight @ (full.T - scimba.xp.eye(nb * b, dtype=R.dtype))

    def n_params(self) -> int:
        """Number of trainable scalars, ``(in / b) b (b - 1) / 2``."""
        return int(scimba.xp.size(self.q))
