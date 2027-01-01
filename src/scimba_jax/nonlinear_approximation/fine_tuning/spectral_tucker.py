"""Tucker adapter: a low-rank core coupled to the modes and to the channels."""

from __future__ import annotations

from math import sqrt
from typing import Any, Sequence

import scimba
from scimba_jax.nonlinear_approximation.fine_tuning.spectral_adapter import (
    SpectralAdapter,
)
from scimba_jax.utils.scimba_pytree import trainable

_MODES = "abcdefg"
_RANKS = "ABCDEFG"


class SpectralTucker(SpectralAdapter):
    r"""Tucker decomposition of the correction tensor ``Delta W (*modes, in, X)``.

    ``Delta W = scale * G x_1 F_1 ... x_d F_d x_i F_in x_o F_out``: a small core
    ``G (r_1..r_d, r_in, r_out)`` and one factor per axis (``F_j (M_j, r_j)`` on
    the mode axis ``j``, ``F_in (in, r_in)``, ``F_out (X, r_out)``). The core is
    complex for a Fourier spectrum (two real parts); the factors are real and
    shared by the two parts. Unlike :class:`SpectralLoRA` the correction varies
    smoothly across the modes (it lives in the span of ``r_j`` mode profiles).

    The factors start orthonormal (random) and the core small; the layer keeps
    the frozen residual, so the identity at initialisation is exact.

    Args:
        core: Core, ``(P, r_1, .., r_d, r_in, r_out)``.
        factors: ``d + 2`` real factors, in the order modes, in, out.
        scale: Scalar multiplying the product.
        n_mode_axes: Number of mode axes ``d`` (at most 7).
        is_complex: Fourier (complex core) or real spectrum.
    """

    core = trainable(True)
    factors = trainable(True)

    def __init__(
        self,
        core: scimba.Array,
        factors: Sequence[scimba.Array],
        scale: float,
        n_mode_axes: int,
        is_complex: bool,
    ):
        super().__init__(n_mode_axes, is_complex)
        self.core = core
        self.factors = tuple(factors)
        self.scale = scimba.xp.asarray(scale, dtype=core.dtype)

    @classmethod
    def init(
        cls,
        weight_real: scimba.Array,
        weight_imag: scimba.Array | None,
        *,
        key: scimba.Array,
        n_mode_axes: int,
        rank_modes: int | Sequence[int] = 2,
        rank_in: int = 2,
        rank_out: int = 2,
        init_scale: float = 1e-2,
        **cfg: Any,
    ):
        """Build a Tucker adapter and the frozen residual weights.

        Args:
            weight_real: Real part of the pre-trained weight.
            weight_imag: Imaginary part, or ``None``.
            key: Random key.
            n_mode_axes: Number of mode axes (at most 7).
            rank_modes: Rank on each mode axis (one int or one per axis), clipped
                to the number of modes of the axis.
            rank_in: Rank on the input channels, clipped to ``in``.
            rank_out: Rank on the output axis, clipped to ``X``.
            init_scale: Standard deviation of the core.
            **cfg: Unknown options are rejected.

        Returns:
            ``(adapter, base_real, base_imag)``.

        Raises:
            TypeError: if ``cfg`` is not empty.
            ValueError: more than 7 mode axes.
        """
        if cfg:
            raise TypeError(f"unknown spectral Tucker options: {sorted(cfg)}")
        if n_mode_axes > len(_MODES):
            raise ValueError("at most 7 mode axes")
        is_complex = weight_imag is not None
        w = cls.pack(weight_real, weight_imag)
        w3 = cls.as3(w, n_mode_axes)
        dims = w3.shape  # (*modes, in, X)
        want = (
            [rank_modes] * n_mode_axes
            if isinstance(rank_modes, int)
            else list(rank_modes)
        ) + [rank_in, rank_out]
        if len(want) != n_mode_axes + 2:
            raise ValueError("rank_modes needs one entry per mode axis")
        ranks = [max(1, min(int(r), int(m))) for r, m in zip(want, dims)]
        keys = scimba.random.split(key, len(dims) + 1)
        dt = weight_real.dtype
        factors = []
        for k, m, r in zip(keys[:-1], dims, ranks):  # orthonormal columns
            q, _ = scimba.xp.linalg.qr(scimba.random.normal(k, (m, r), dtype=dt))
            factors.append(q * sqrt(m))
        P = cls.parts(is_complex)
        core = init_scale * scimba.random.normal(keys[-1], (P, *ranks), dtype=dt)
        ad = cls(core, factors, 1.0, n_mode_axes, is_complex)
        base = w - ad.delta(w)
        return (ad, *cls.unpack(base, is_complex))

    def delta3(self, w3: scimba.Array) -> scimba.Array:
        """The Tucker product, one ``einsum`` over all the factors."""
        n = self.n_mode_axes
        modes, ranks = _MODES[:n], _RANKS[:n]
        subs = ",".join(
            [ranks + "PQ"] + [m + r for m, r in zip(modes, ranks)] + ["iP", "xQ"]
        )
        expr = f"{subs}->{modes}ix"
        return self.scale * scimba.xp.einsum(expr, self.cplx(self.core), *self.factors)

    def n_params(self) -> int:
        """Core plus factors."""
        return int(
            scimba.xp.size(self.core) + sum(scimba.xp.size(f) for f in self.factors)
        )
