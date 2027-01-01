r"""The FNO layer: ``SpectralConvolution`` and ``FNOBlock`` (arXiv 2512.01421, 3.4).

.. math::

    x_{k+1/2} &= \sigma_k\Big( N_k[\mathcal F_k(x_k)] + S_k^{FNO}(x_k) \Big) \\
    x_{k+1}   &= \sigma_k\Big( N_k\big[W_k(x_{k+1/2}) + S_k^{MLP}(x_k)\big] \Big)

The second normalisation follows the MLP skip, as in the paper's pseudocode
(its equation (42) puts it before the skip).
"""

from typing import Any, Callable, Sequence

import scimba
from scimba_jax.neural_operator.layers.channel_mlp import (
    ChannelMLP,
    ModulatedChannelMLP,
)
from scimba_jax.neural_operator.layers.grid_based.spectral_linear import (
    ModulatedSpectralLinear,
    SpectralLinear,
)
from scimba_jax.neural_operator.layers.grid_based.spectral_transforms import (
    CosineTransform,
    FourierTransform,
    InverseCosineTransform,
    InverseFourierTransform,
    InverseSineTransform,
    SineTransform,
)
from scimba_jax.neural_operator.layers.skip_connections import SkipConnection
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


def truncated_mode_shape(
    dim: int,
    shape: Sequence[int],
    n_modes: int | Sequence[int],
    basis: str = "fourier",
) -> tuple[int, ...]:
    """The truncated spectrum's shape, as the transform returns it.

    Fourier: ``2k - 1`` per full axis and ``k`` on the last; DCT/DST: ``k``.

    Args:
        dim: number of spatial axes,
        shape: number of points per axis,
        n_modes: modes kept per axis,
        basis: the spectral basis; default ``"fourier"``.

    Returns:
        The truncated spectrum's shape, without the channel axis.

    Raises:
        ValueError: a mode count violates Nyquist.
    """
    modes = (n_modes,) * dim if isinstance(n_modes, int) else tuple(n_modes)
    for axis, (kept, size) in enumerate(zip(modes, shape)):
        if kept > size // 2:
            raise ValueError(
                f"axis {axis}: {kept} modes for {size} points violates Nyquist, "
                f"the maximum is {size // 2}"
            )
    if basis != "fourier":
        return modes
    return tuple(
        modes[axis] if axis == dim - 1 else 2 * modes[axis] - 1 for axis in range(dim)
    )


#: Basis name -> (forward transform, inverse transform, complex spectrum).
SPECTRAL_BASES = {
    "fourier": (FourierTransform, InverseFourierTransform, True),
    "cosine": (CosineTransform, InverseCosineTransform, False),
    "sine": (SineTransform, InverseSineTransform, False),
}


class SpectralConvolution(ScimbaPytree):
    """Transform, weight the modes, transform back.

    Args:
        dim: the number of spatial axes,
        shape: the number of points per axis,
        in_channels: the number of input channels,
        out_channels: the number of output channels,
        n_modes: the number of modes kept per axis,
        key: a random generator state,
        separable: one weight per channel and frequency (no channel mixing);
            defaults to False,
        basis: the spectral basis, one of ``SPECTRAL_BASES``; defaults to
            ``"fourier"``.

    Raises:
        ValueError: unknown basis.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        in_channels: int,
        out_channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        separable: bool = False,
        basis: str = "fourier",
    ):
        if basis not in SPECTRAL_BASES:
            raise ValueError(
                f"unknown spectral basis {basis!r}; "
                f"expected one of {sorted(SPECTRAL_BASES)}"
            )
        forward_cls, inverse_cls, complex_spectrum = SPECTRAL_BASES[basis]
        self.dim = dim
        self.shape = tuple(shape)
        self.n_modes = n_modes
        self.basis = basis
        self._inverse_cls = inverse_cls
        self.forward = forward_cls(dim, n_modes=n_modes)
        self.linear = SpectralLinear(
            truncated_mode_shape(dim, shape, n_modes, basis),
            in_channels,
            out_channels,
            key,
            # A DCT or DST has a real spectrum: real weights.
            complex_spectrum=complex_spectrum,
            separable=separable,
        )

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the spectral convolution to one sample, at the input's resolution."""
        resolution = u.shape[: self.dim]
        inverse = self._inverse_cls(self.dim, resolution, n_modes=self.n_modes)
        return inverse(self.linear(self.forward(u)))


class ModulatedSpectralConvolution(ScimbaPytree):
    """Spectral convolution whose mode weights are ``R(mu) = W . phi(mu)``.

    Args:
        dim: number of spatial axes,
        shape: number of points per axis,
        in_channels: number of input channels,
        out_channels: number of output channels,
        n_modes: modes kept per axis,
        param_size: dimension ``p`` of the parameter ``mu``,
        key: a PRNG state,
        basis: one of ``SPECTRAL_BASES``; default ``"fourier"``,
        **kwargs: passed to ``ModulatedSpectralLinear`` (``latent_size``,
            ``hidden_sizes``, ``activation``).

    Raises:
        ValueError: unknown basis.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        in_channels: int,
        out_channels: int,
        n_modes: int | Sequence[int],
        param_size: int,
        key: KEY_TYPE,
        basis: str = "fourier",
        **kwargs,
    ):
        if basis not in SPECTRAL_BASES:
            raise ValueError(
                f"unknown spectral basis {basis!r}; "
                f"expected one of {sorted(SPECTRAL_BASES)}"
            )
        forward_cls, inverse_cls, complex_spectrum = SPECTRAL_BASES[basis]
        self.dim = dim
        self.shape = tuple(shape)
        self.n_modes = n_modes
        self.basis = basis
        self._inverse_cls = inverse_cls
        self.forward = forward_cls(dim, n_modes=n_modes)
        self.linear = ModulatedSpectralLinear(
            truncated_mode_shape(dim, shape, n_modes, basis),
            in_channels,
            out_channels,
            param_size,
            key,
            # A DCT or DST has a real spectrum: real weights.
            complex_spectrum=complex_spectrum,
            **kwargs,
        )

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the modulated spectral convolution, at the input's resolution."""
        resolution = u.shape[: self.dim]
        inverse = self._inverse_cls(self.dim, resolution, n_modes=self.n_modes)
        return inverse(self.linear(self.forward(u), mu))


class _AbstractFNOBlock(ScimbaPytree):
    """Skeleton shared by the two FNO blocks; skip connections are never modulated.

    Args:
        dim: number of spatial axes,
        shape: number of points per axis,
        channels: number of channels, same in and out,
        n_modes: modes kept per axis,
        key: a PRNG state,
        activation: a ``scimba.nn`` name; default ``"gelu"``,
        fno_skip: skip path of the spectral branch, ``"identity"``,
            ``"linear"``, ``"soft-gating"`` or None; default ``"linear"``,
        channel_mlp_skip: skip path of the channel-mixing branch; default
            ``"soft-gating"``,
        use_channel_mlp: use the channel mixing; default True,
        channel_mlp_expansion: hidden width of the mixing as a multiple of the
            channels; default 0.5,
        channel_mlp_n_layers: number of mixing layers; default 2,
        separable: passed to the spectral convolution; default False,
        norm: a callable applied after each branch (``N_k``), or None,
        basis: one of ``SPECTRAL_BASES``, used by every layer; default
            ``"fourier"``,
        **kwargs: passed to the spectral convolution and the channel mixing.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        activation: str = "gelu",
        fno_skip: str | None = "linear",
        channel_mlp_skip: str | None = "soft-gating",
        use_channel_mlp: bool = True,
        channel_mlp_expansion: float = 0.5,
        channel_mlp_n_layers: int = 2,
        separable: bool = False,
        norm: Callable | None = None,
        basis: str = "fourier",
        **kwargs,
    ):
        key_conv, key_mlp, key_skip_fno, key_skip_mlp = scimba.random.split(key, 4)
        self.channels = channels
        self.activation = getattr(scimba.nn, activation)
        self.norm = norm

        self.convolution = self._new_spectral(
            dim,
            shape,
            channels,
            n_modes,
            key_conv,
            separable=separable,
            basis=basis,
            **kwargs,
        )
        self.channel_mlp = (
            self._new_channel_mlp(
                channels,
                key_mlp,
                expansion=channel_mlp_expansion,
                n_layers=channel_mlp_n_layers,
                activation=activation,
                **kwargs,
            )
            if use_channel_mlp
            else None
        )
        self.fno_skip = (
            None
            if fno_skip is None
            else SkipConnection(fno_skip, channels, key=key_skip_fno)
        )
        self.channel_mlp_skip = (
            None
            if channel_mlp_skip is None or not use_channel_mlp
            else SkipConnection(channel_mlp_skip, channels, key=key_skip_mlp)
        )

    def _new_spectral(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs: Any,
    ) -> Any:
        """Build the spectral convolution (subclass hook)."""
        raise NotImplementedError

    def _new_channel_mlp(
        self,
        channels: int,
        key: KEY_TYPE,
        **kwargs: Any,
    ) -> Any:
        """Build the channel mixing (subclass hook)."""
        raise NotImplementedError

    def _apply(
        self,
        layer: Any,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply a layer (subclass hook)."""
        raise NotImplementedError

    def _forward(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None) -> NDARRAY_TYPE:
        """The block body; the second norm follows the MLP skip (paper's pseudocode)."""
        # Both skip paths start from the block input.
        skip_fno = None if self.fno_skip is None else self.fno_skip(u)
        skip_mlp = None if self.channel_mlp_skip is None else self.channel_mlp_skip(u)

        spectral = self._apply(self.convolution, u, mu)
        if self.norm is not None:
            spectral = self.norm(spectral)
        u = spectral if skip_fno is None else spectral + skip_fno
        u = self.activation(u)

        if self.channel_mlp is not None:
            mixed = self._apply(self.channel_mlp, u, mu)
            u = mixed if skip_mlp is None else mixed + skip_mlp
            if self.norm is not None:
                u = self.norm(u)
            u = self.activation(u)
        return u


class FNOBlock(_AbstractFNOBlock):
    """An FNO layer with fixed weights.

    Args:
        *args: see :class:`_AbstractFNOBlock`,
        **kwargs: see :class:`_AbstractFNOBlock`.
    """

    def _new_spectral(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A plain spectral convolution."""
        # Kwargs forwarded one by one: a forgotten one silently keeps its default.
        return SpectralConvolution(
            dim,
            shape,
            channels,
            channels,
            n_modes,
            key,
            separable=kwargs.get("separable", False),
            basis=kwargs.get("basis", "fourier"),
        )

    def _new_channel_mlp(
        self,
        channels: int,
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A plain channel mixing."""
        return ChannelMLP(
            channels,
            channels,
            key,
            expansion=kwargs["expansion"],
            n_layers=kwargs["n_layers"],
            activation=kwargs["activation"],
        )

    def _apply(
        self,
        layer: Any,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply the layer; ``mu`` is unused."""
        del mu
        return layer(x)

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the layer to one sample."""
        return self._forward(u, None)


class ModulatedFNOBlock(_AbstractFNOBlock):
    """An FNO layer whose spectral branch and channel mixing depend on ``mu``.

    Args:
        *args: see :class:`_AbstractFNOBlock`,
        **kwargs: see :class:`_AbstractFNOBlock`; must contain ``param_size``.
    """

    def _new_spectral(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A modulated spectral convolution."""
        # Kwargs forwarded one by one: a forgotten one silently keeps its default.
        return ModulatedSpectralConvolution(
            dim,
            shape,
            channels,
            channels,
            n_modes,
            kwargs["param_size"],
            key,
            latent_size=kwargs.get("latent_size", 8),
            basis=kwargs.get("basis", "fourier"),
        )

    def _new_channel_mlp(
        self,
        channels: int,
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A modulated channel mixing."""
        return ModulatedChannelMLP(
            channels,
            channels,
            kwargs["param_size"],
            key,
            expansion=kwargs["expansion"],
            n_layers=kwargs["n_layers"],
            activation=kwargs["activation"],
            latent_size=kwargs.get("latent_size", 8),
        )

    def _apply(
        self,
        layer: Any,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply the layer, modulated by ``mu``."""
        return layer(x, mu)

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the layer to one sample, for a given parameter."""
        return self._forward(u, mu)
