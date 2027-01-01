"""Per-mode scaling of the spectral weights."""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_adapter import (
    SpectralAdapter,
)
from scimba_jax.utils.scimba_pytree import trainable


class SpectralModeScale(SpectralAdapter):
    r"""Multiplicative per-mode gain ``W'[k] = (1 + s[k]) W[k]``.

    ``s`` is complex for a Fourier spectrum (modulus and phase of each mode)
    and real for a DCT or DST. With ``per_channel=True`` the gain also depends
    on the output channel (``s[k, o]``). The parameter starts at zero, so the
    layer keeps ``W0`` untouched and the identity at initialisation is exact.

    Args:
        s: Gain, ``(P, *mode_shape)`` or ``(P, *mode_shape, X)``.
        n_mode_axes: Number of mode axes.
        is_complex: Fourier (two parts) or real spectrum.
        per_channel: Whether the gain carries the output axis.
    """

    s = trainable(True)

    def __init__(
        self,
        s: scimba.Array,
        n_mode_axes: int,
        is_complex: bool,
        per_channel: bool = False,
    ):
        super().__init__(n_mode_axes, is_complex)
        self.s = s
        self.per_channel = bool(per_channel)

    @classmethod
    def init(
        cls,
        weight_real: scimba.Array,
        weight_imag: scimba.Array | None,
        *,
        key: scimba.Array | None = None,
        n_mode_axes: int,
        per_channel: bool = False,
        **cfg: Any,
    ):
        """Build the adapter; the weights are returned unchanged.

        Args:
            weight_real: Real part of the pre-trained weight.
            weight_imag: Imaginary part, or ``None``.
            key: Unused.
            n_mode_axes: Number of mode axes.
            per_channel: A gain per mode and output channel.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, weight_real, weight_imag)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
        """
        if cfg:
            raise TypeError(f"unknown spectral mode-scale options: {sorted(cfg)}")
        is_complex = weight_imag is not None
        w3 = cls.as3(cls.pack(weight_real, weight_imag), n_mode_axes)
        shape = w3.shape[:n_mode_axes] + (w3.shape[-1:] if per_channel else ())
        s = scimba.xp.zeros((cls.parts(is_complex), *shape), dtype=weight_real.dtype)
        return cls(s, n_mode_axes, is_complex, per_channel), weight_real, weight_imag

    def delta3(self, w3: scimba.Array) -> scimba.Array:
        """``s[k] W[k]`` (``s`` broadcast over the channels)."""
        s = self.cplx(self.s)
        s = s[..., None, :] if self.per_channel else s[..., None, None]
        return s * w3

    def n_params(self) -> int:
        """Number of modes (times ``X`` per channel), times ``P``."""
        return int(scimba.xp.size(self.s))
