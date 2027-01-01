r"""Linear layers in mode space: ``v[k, c] = sum_c' R[k, c, c'] u[k, c']``.

Mixes channels mode by mode, never modes together. Real and imaginary parts
are two real weight arrays.
"""

import math
from typing import Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class SpectralLinear(ScimbaPytree):
    """Channel mixing mode by mode, in spectral space.

    Args:
        mode_shape: modes per transformed axis, as the transform returns them
            (``2k - 1`` on a full FFT axis truncated to ``k``),
        in_channels: number of input channels,
        out_channels: number of output channels,
        key: a PRNG state,
        complex_spectrum: True for a Fourier spectrum, False for a DCT or DST;
            default True,
        separable: one weight per channel and frequency (no channel mixing)
            instead of a ``C x C`` matrix per mode; default False.

    Raises:
        ValueError: ``separable`` with different channel counts.
    """

    weight_real = trainable(True)
    weight_imag = trainable(True)
    # Optional fine-tuning adapter (see ``nonlinear_approximation/fine_tuning``).
    # A plain class attribute, NOT a declared field: a layer without adapter keeps
    # its treedef, its ``n_theta`` and its checkpoints.
    adapter = None

    def __init__(
        self,
        mode_shape: Sequence[int],
        in_channels: int,
        out_channels: int,
        key: KEY_TYPE,
        complex_spectrum: bool = True,
        separable: bool = False,
    ):
        if separable and in_channels != out_channels:
            raise ValueError(
                "separable does not mix channels, so "
                f"in_channels ({in_channels}) must equal out_channels "
                f"({out_channels})"
            )
        self.mode_shape = tuple(mode_shape)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.complex_spectrum = complex_spectrum
        self.separable = separable

        shape = (
            (*self.mode_shape, in_channels)
            if separable
            else (*self.mode_shape, in_channels, out_channels)
        )
        scale = 1.0 / math.sqrt(in_channels)
        key_real, key_imag = scimba.random.split(key)
        self.weight_real = scale * scimba.random.normal(key_real, shape)
        self.weight_imag = (
            scale * scimba.random.normal(key_imag, shape) if complex_spectrum else None
        )

    def matrix(self) -> NDARRAY_TYPE:
        """The weight tensor, recombined to complex if needed.

        Returns:
            The weight, ``(*mode_shape, in_channels, out_channels)``.
        """
        if self.adapter is not None:
            return self.adapter.apply(self.weight_real, self.weight_imag)
        if self.weight_imag is None:
            return self.weight_real
        return self.weight_real + 1j * self.weight_imag

    def __call__(self, spectrum: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the layer to a spectrum."""
        if self.separable:
            # One weight per channel and frequency: nothing is contracted.
            return spectrum * self.matrix()
        # Mode axes matched elementwise, channels contracted.
        return scimba.xp.einsum("...i,...io->...o", spectrum, self.matrix())


class ModulatedSpectralLinear(ScimbaPytree):
    r"""Mode-by-mode channel mixing with ``R(mu) = W . phi(mu)``.

    ``W`` is ``(*mode_shape, in_channels, out_channels, q)``, ``phi: R^p -> R^q``.

    Args:
        mode_shape: modes per transformed axis,
        in_channels: number of input channels,
        out_channels: number of output channels,
        param_size: dimension ``p`` of the parameter ``mu``,
        key: a PRNG state,
        latent_size: ``q``, the number of base tensors; default 8,
        hidden_sizes: hidden widths of ``phi``; default ``(16, 16)``,
        activation: activation of ``phi``; default ``"tanh"``,
        complex_spectrum: True for a Fourier spectrum; default True.
    """

    weight_real = trainable(True)
    weight_imag = trainable(True)
    # Optional fine-tuning adapter (see ``nonlinear_approximation/fine_tuning``).
    # A plain class attribute, NOT a declared field: a layer without adapter keeps
    # its treedef, its ``n_theta`` and its checkpoints.
    adapter = None

    def __init__(
        self,
        mode_shape: Sequence[int],
        in_channels: int,
        out_channels: int,
        param_size: int,
        key: KEY_TYPE,
        latent_size: int = 8,
        hidden_sizes: Sequence[int] = (16, 16),
        activation: str = "tanh",
        complex_spectrum: bool = True,
    ):
        self.mode_shape = tuple(mode_shape)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.complex_spectrum = complex_spectrum

        key_phi, key_real, key_imag = scimba.random.split(key, 3)
        self.phi = MLP(
            in_size=param_size,
            out_size=latent_size,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key_phi,
        )
        shape = (*self.mode_shape, in_channels, out_channels, latent_size)
        # Sum of q terms: scale by 1/sqrt(c_in * q).
        scale = 1.0 / math.sqrt(in_channels * latent_size)
        self.weight_real = scale * scimba.random.normal(key_real, shape)
        self.weight_imag = (
            scale * scimba.random.normal(key_imag, shape) if complex_spectrum else None
        )

    def matrix(self, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The effective tensor for this parameter.

        Args:
            mu: the parameter, ``(p,)``.

        Returns:
            ``W . phi(mu)``, ``(*mode_shape, in_channels, out_channels)``.
        """
        coefficients = self.phi(mu)
        if self.adapter is not None:
            weight = self.adapter.apply(self.weight_real, self.weight_imag)
            return scimba.xp.tensordot(weight, coefficients, axes=([-1], [0]))
        real = scimba.xp.tensordot(self.weight_real, coefficients, axes=([-1], [0]))
        if self.weight_imag is None:
            return real
        imaginary = scimba.xp.tensordot(
            self.weight_imag, coefficients, axes=([-1], [0])
        )
        return real + 1j * imaginary

    def __call__(self, spectrum: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the layer to a spectrum, for a given parameter."""
        return scimba.xp.einsum("...i,...io->...o", spectrum, self.matrix(mu))
