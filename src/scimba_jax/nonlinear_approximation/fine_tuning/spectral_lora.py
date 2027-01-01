# ruff: noqa: N803
"""Low-rank adapter across channels, shared over the modes."""

from __future__ import annotations

from math import sqrt
from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_adapter import (
    SpectralAdapter,
)
from scimba_jax.utils.scimba_pytree import trainable


class SpectralLoRA(SpectralAdapter):
    r"""``Delta W[k] = scale * U V`` with ``U (in, r)`` and ``V (r, X)``.

    By default the pair ``(U, V)`` is SHARED by all the modes: a low-rank
    channel mixing added identically at every frequency, ``P r (in + X)``
    parameters (``P`` = 2 for a Fourier spectrum: real and imaginary parts). With
    ``per_mode=True`` each mode has its own pair (``M`` times more parameters,
    ``M`` = number of modes), the exact per-mode analogue of LoRA.

    Both factors start non zero (as :class:`LoRA`); the layer keeps the frozen
    residual ``W0 - Delta W_0``, so the identity at initialisation is exact.

    Args:
        U: Down factor, ``(P, [*mode_shape,] in, r)``.
        V: Up factor, ``(P, [*mode_shape,] r, X)``.
        scale: Scalar multiplying ``U V``.
        n_mode_axes: Number of mode axes.
        is_complex: Fourier (two parts) or real spectrum.
        per_mode: Whether the factors carry the mode axes.
    """

    U = trainable(True)
    V = trainable(True)

    def __init__(
        self,
        U: scimba.Array,
        V: scimba.Array,
        scale: float,
        n_mode_axes: int,
        is_complex: bool,
        per_mode: bool = False,
    ):
        super().__init__(n_mode_axes, is_complex)
        self.U = U
        self.V = V
        self.scale = scimba.xp.asarray(scale, dtype=U.dtype)
        self.per_mode = bool(per_mode)

    @classmethod
    def init(
        cls,
        weight_real: scimba.Array,
        weight_imag: scimba.Array | None,
        *,
        key: scimba.Array,
        n_mode_axes: int,
        r: int = 2,
        alpha: float | None = None,
        per_mode: bool = False,
        init_scale: float = 1e-2,
        **cfg: Any,
    ):
        """Build a spectral LoRA adapter and the frozen residual weights.

        Args:
            weight_real: Real part of the pre-trained weight.
            weight_imag: Imaginary part, or ``None``.
            key: Random key.
            n_mode_axes: Number of mode axes.
            r: Rank, clipped to ``min(in, X)``.
            alpha: Scaling numerator, defaults to ``r`` (``scale = 1``).
            per_mode: One pair of factors per mode instead of one shared pair.
            init_scale: Standard deviation factor of ``V``.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, base_real, base_imag)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown spectral LoRA options: {sorted(cfg)}")
        is_complex = weight_imag is not None
        w = cls.pack(weight_real, weight_imag)
        w3 = cls.as3(w, n_mode_axes)
        modes = w3.shape[:n_mode_axes]
        c_in, x_dim = w3.shape[n_mode_axes:]
        r = max(1, min(int(r), c_in, x_dim))
        alpha = float(r) if alpha is None else float(alpha)
        lead = (cls.parts(is_complex), *(modes if per_mode else ()))
        key_u, key_v = scimba.random.split(key)
        dt = weight_real.dtype
        U = scimba.random.normal(key_u, (*lead, c_in, r), dtype=dt) / sqrt(c_in)
        V = init_scale * scimba.random.normal(key_v, (*lead, r, x_dim), dtype=dt)
        ad = cls(U, V, alpha / r, n_mode_axes, is_complex, per_mode)
        base = w - ad.delta(w)
        return (ad, *cls.unpack(base, is_complex))

    def delta3(self, w3: scimba.Array) -> scimba.Array:
        """``scale * U V``, broadcast over the modes when shared."""
        d = self.scale * (self.cplx(self.U) @ self.cplx(self.V))
        return scimba.xp.broadcast_to(d, w3.shape)

    def n_params(self) -> int:
        """Number of trainable scalars, ``P r (in + X)`` (times ``M`` per mode)."""
        return int(scimba.xp.size(self.U) + scimba.xp.size(self.V))
