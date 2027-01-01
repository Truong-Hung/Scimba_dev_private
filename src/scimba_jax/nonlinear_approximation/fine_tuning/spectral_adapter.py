"""Interface of the adapters of the spectral weights of an FNO layer.

The weights of a :class:`SpectralLinear` are two real arrays ``weight_real`` and
``weight_imag`` (``None`` for a DCT or DST spectrum) of shape
``(*mode_shape, in, out)`` (``(*mode_shape, c)`` when separable; a
:class:`ModulatedSpectralLinear` has a trailing axis ``q``). The effective
weight is ``W = weight_real + 1j weight_imag``. A spectral adapter holds REAL
leaves only: every parameter array has a leading axis of size 2 (real and
imaginary part) for a Fourier spectrum and of size 1 for a real one, so the
optimisers never see a complex leaf.

The layer computes ``W + adapter.delta(W)``. Internally the tensor is viewed as
``(*mode_shape, in, X)`` with ``X`` the product of the trailing axes (``1`` input
channel and ``c`` columns when separable).
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule


class SpectralAdapter(ScimbaModule):
    """Base class of the spectral adapters.

    A subclass implements :meth:`init`, :meth:`delta3` and :meth:`n_params`.

    Args:
        n_mode_axes: number of mode axes of the weight tensor,
        is_complex: True for a Fourier spectrum (two real parts per parameter).
    """

    def __init__(self, n_mode_axes: int, is_complex: bool):
        self.n_mode_axes = int(n_mode_axes)
        self.is_complex = bool(is_complex)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def pack(weight_real: scimba.Array, weight_imag: scimba.Array | None):
        """The effective weight ``W`` (complex for a Fourier spectrum)."""
        if weight_imag is None:
            return weight_real
        return weight_real + 1j * weight_imag

    @staticmethod
    def unpack(weight: scimba.Array, is_complex: bool):
        """Split ``W`` into the two real leaves of the layer."""
        if not is_complex:
            return weight, None
        return weight.real, weight.imag

    def cplx(self, p: scimba.Array) -> scimba.Array:
        """Combine the leading axis of a parameter array into one tensor."""
        if self.is_complex:
            return p[0] + 1j * p[1]
        return p[0]

    @staticmethod
    def parts(is_complex: bool) -> int:
        """Size of the leading (real, imaginary) axis of a parameter array."""
        return 2 if is_complex else 1

    @staticmethod
    def as3(w: scimba.Array, n_mode_axes: int) -> scimba.Array:
        """View ``W`` as ``(*mode_shape, in, X)``."""
        if w.ndim == n_mode_axes + 1:  # separable: one weight per channel
            return w[..., None, :]
        return w.reshape(*w.shape[: n_mode_axes + 1], -1)

    # -- interface ---------------------------------------------------------
    @classmethod
    def init(
        cls,
        weight_real: scimba.Array,
        weight_imag: scimba.Array | None,
        *,
        key: scimba.Array,
        n_mode_axes: int,
        **cfg: Any,
    ) -> tuple[SpectralAdapter, scimba.Array, scimba.Array | None]:
        """Build the adapter of a spectral layer from its pre-trained weights.

        Args:
            weight_real: Real part of the pre-trained weight.
            weight_imag: Imaginary part, or ``None`` (real spectrum).
            key: Random key.
            n_mode_axes: Number of mode axes of the weight tensor.
            **cfg: Family specific options.

        Returns:
            ``(adapter, base_real, base_imag)``: the (frozen) weights the layer
            keeps, such that ``W_base + delta(W_base)`` equals the pre-trained
            weight up to rounding.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError

    def delta3(self, w3: scimba.Array) -> scimba.Array:
        """Correction of the 3-D view ``(*mode_shape, in, X)``.

        Args:
            w3: The frozen effective weight, viewed as ``(*mode_shape, in, X)``.

        Returns:
            The correction, same shape.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError

    def delta(self, w: scimba.Array) -> scimba.Array:
        """Dense correction of the weight tensor ``W`` (same shape as ``W``)."""
        return self.delta3(self.as3(w, self.n_mode_axes)).reshape(w.shape)

    def apply(
        self, weight_real: scimba.Array, weight_imag: scimba.Array | None
    ) -> scimba.Array:
        """Effective weight used by the layer: ``W + delta(W)``."""
        w = self.pack(weight_real, weight_imag)
        return w + self.delta(w)

    def merge(
        self, weight_real: scimba.Array, weight_imag: scimba.Array | None
    ) -> tuple[scimba.Array, scimba.Array | None]:
        """Weights of the equivalent classic layer (the two real leaves)."""
        return self.unpack(self.apply(weight_real, weight_imag), self.is_complex)

    def n_params(self) -> int:
        """Number of trainable scalars of the adapter.

        Returns:
            The count of scalars the optimiser may move.

        Raises:
            NotImplementedError: in the base class.
        """
        raise NotImplementedError

    def __call__(self, x: scimba.Array) -> scimba.Array:
        """Not callable on activations: the layer calls :meth:`apply`.

        Args:
            x: Unused.

        Returns:
            Nothing.

        Raises:
            TypeError: always.
        """
        raise TypeError("a spectral adapter acts on weights, call apply()")
