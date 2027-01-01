r"""Discrete spectral transforms on a cartesian grid, and their inverses.

Fourier (periodic), cosine DCT-II (Neumann), sine DST-I (homogeneous
Dirichlet). One sample, channels last; ``axes`` picks spatial axes and
``n_modes`` truncates to the lowest frequencies. No learned parameter.
"""

from typing import Sequence

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, ValueEquality
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


def _as_axes(dim: int, axes: Sequence[int] | None) -> tuple[int, ...]:
    """The spatial axes to transform, normalised."""
    if axes is None:
        return tuple(range(dim))
    if any(not -dim <= axis < dim for axis in axes):
        raise ValueError(f"axes {axes} outside the {dim} spatial axes")
    return tuple(axis % dim for axis in axes)


def _as_modes(
    n_modes: int | Sequence[int] | None, axes: tuple[int, ...]
) -> tuple[int, ...] | None:
    """The number of modes kept per transformed axis."""
    if n_modes is None:
        return None
    if isinstance(n_modes, int):
        return (n_modes,) * len(axes)
    modes = tuple(n_modes)
    if len(modes) != len(axes):
        raise ValueError(f"expected {len(axes)} mode values, got {len(modes)}")
    return modes


def _keep_lowest(values: NDARRAY_TYPE, axis: int, keep: int) -> NDARRAY_TYPE:
    # The `keep` lowest frequencies of a spectrum indexed from 0 upwards.
    return scimba.lax.slice_in_dim(values, 0, keep, axis=axis)


def _keep_lowest_signed(values: NDARRAY_TYPE, axis: int, keep: int) -> NDARRAY_TYPE:
    # Full FFT axis: keep 0..keep-1 and -(keep-1)..-1 (2*keep-1, symmetric).
    low = scimba.lax.slice_in_dim(values, 0, keep, axis=axis)
    high = scimba.lax.slice_in_dim(
        values, values.shape[axis] - keep + 1, None, axis=axis
    )
    return scimba.xp.concatenate([low, high], axis=axis)


def _pad_zeros(values: NDARRAY_TYPE, axis: int, total: int) -> NDARRAY_TYPE:
    # Zero-fill up to `total`: the inverse of `_keep_lowest`.
    shape = list(values.shape)
    shape[axis] = total - values.shape[axis]
    return scimba.xp.concatenate(
        [values, scimba.xp.zeros(shape, values.dtype)], axis=axis
    )


def _pad_zeros_signed(values: NDARRAY_TYPE, axis: int, total: int) -> NDARRAY_TYPE:
    # Inverse of `_keep_lowest_signed`: zeros in the middle (high frequencies).
    keep = (values.shape[axis] + 1) // 2
    low = scimba.lax.slice_in_dim(values, 0, keep, axis=axis)
    high = scimba.lax.slice_in_dim(values, keep, None, axis=axis)
    shape = list(values.shape)
    shape[axis] = total - values.shape[axis]
    return scimba.xp.concatenate(
        [low, scimba.xp.zeros(shape, values.dtype), high], axis=axis
    )


def discrete_sine_transform(values: NDARRAY_TYPE, axis: int) -> NDARRAY_TYPE:
    r"""Orthonormal DST-I along one axis (its own inverse).

    .. math::

        X_k = \sqrt{\tfrac{2}{n+1}} \sum_{j=1}^{n}
              x_j \sin\!\Big(\frac{\pi jk}{n+1}\Big)

    Args:
        values: the array,
        axis: the axis to transform.

    Returns:
        The transformed array, same shape.
    """
    moved = scimba.xp.moveaxis(values, axis, -1)
    n = moved.shape[-1]
    zeros = scimba.xp.zeros(moved.shape[:-1] + (1,), moved.dtype)
    odd_extension = scimba.xp.concatenate(
        [zeros, moved, zeros, -scimba.xp.flip(moved, axis=-1)], axis=-1
    )
    spectrum = scimba.xp.fft.fft(odd_extension, axis=-1)
    coefficients = -scimba.xp.imag(spectrum)[..., 1 : n + 1] / 2.0
    return scimba.xp.moveaxis(coefficients * scimba.xp.sqrt(2.0 / (n + 1)), -1, axis)


class _AbstractSpectralLayer(ValueEquality, ScimbaPytree):
    """The skeleton shared by the six layers (value equality, no array).

    Args:
        dim: the number of spatial axes,
        axes: the axes to transform, or None for all of them,
        n_modes: the number of modes kept per axis, or None.
    """

    def __init__(
        self,
        dim: int,
        axes: Sequence[int] | None = None,
        n_modes: int | Sequence[int] | None = None,
    ):
        self.dim = dim
        self.axes = _as_axes(dim, axes)
        self.n_modes = _as_modes(n_modes, self.axes)


class FourierTransform(_AbstractSpectralLayer):
    """Real FFT on the chosen spatial axes (periodic field).

    The last axis gives a half spectrum; the others a full one, negatives last.

    Args:
        dim: number of spatial axes,
        axes: the axes to transform, or None for all,
        n_modes: modes kept per axis, or None.
    """

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Transform one sample."""
        spectrum = scimba.xp.fft.rfftn(u, axes=self.axes)
        if self.n_modes is None:
            return spectrum
        for index, axis in enumerate(self.axes):
            keep = self.n_modes[index]
            if axis == self.axes[-1]:
                spectrum = _keep_lowest(spectrum, axis, keep)
            else:
                spectrum = _keep_lowest_signed(spectrum, axis, keep)
        return spectrum


class InverseFourierTransform(_AbstractSpectralLayer):
    """Back from mode space to the grid.

    Args:
        dim: number of spatial axes,
        shape: physical grid size per spatial axis,
        axes: the axes to transform, or None for all,
        n_modes: modes carried by the input, or None.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        n_modes: int | Sequence[int] | None = None,
    ):
        super().__init__(dim, axes, n_modes)
        self.shape = tuple(shape)

    def __call__(self, spectrum: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Rebuild one sample."""
        if self.n_modes is not None:
            for index, axis in enumerate(self.axes):
                full = self.shape[axis]
                if axis == self.axes[-1]:
                    spectrum = _pad_zeros(spectrum, axis, full // 2 + 1)
                else:
                    spectrum = _pad_zeros_signed(spectrum, axis, full)
        sizes = [self.shape[axis] for axis in self.axes]
        return scimba.xp.fft.irfftn(spectrum, s=sizes, axes=self.axes)


class CosineTransform(_AbstractSpectralLayer):
    """Orthonormal DCT-II on the chosen spatial axes (even extension).

    Args:
        dim: number of spatial axes,
        axes: the axes to transform, or None for all,
        n_modes: modes kept per axis, or None.
    """

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Transform one sample."""
        spectrum = scimba.scipy.fft.dctn(u, axes=self.axes, norm="ortho")
        if self.n_modes is None:
            return spectrum
        for index, axis in enumerate(self.axes):
            spectrum = _keep_lowest(spectrum, axis, self.n_modes[index])
        return spectrum


class InverseCosineTransform(_AbstractSpectralLayer):
    """DCT-III: the inverse of the orthonormal DCT-II.

    Args:
        dim: number of spatial axes,
        shape: physical grid size per spatial axis,
        axes: the axes to transform, or None for all,
        n_modes: modes carried by the input, or None.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        n_modes: int | Sequence[int] | None = None,
    ):
        super().__init__(dim, axes, n_modes)
        self.shape = tuple(shape)

    def __call__(self, spectrum: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Rebuild one sample."""
        if self.n_modes is not None:
            for axis in self.axes:
                spectrum = _pad_zeros(spectrum, axis, self.shape[axis])
        return scimba.scipy.fft.idctn(spectrum, axes=self.axes, norm="ortho")


class SineTransform(_AbstractSpectralLayer):
    """Orthonormal DST-I on the chosen spatial axes (odd extension).

    Args:
        dim: number of spatial axes,
        axes: the axes to transform, or None for all,
        n_modes: modes kept per axis, or None.
    """

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Transform one sample."""
        spectrum = u
        for axis in self.axes:
            spectrum = discrete_sine_transform(spectrum, axis)
        if self.n_modes is None:
            return spectrum
        for index, axis in enumerate(self.axes):
            spectrum = _keep_lowest(spectrum, axis, self.n_modes[index])
        return spectrum


class InverseSineTransform(_AbstractSpectralLayer):
    """The inverse of the DST-I: zero-fill, then the DST-I itself.

    Args:
        dim: number of spatial axes,
        shape: physical grid size per spatial axis,
        axes: the axes to transform, or None for all,
        n_modes: modes carried by the input, or None.
    """

    def __init__(
        self,
        dim: int,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        n_modes: int | Sequence[int] | None = None,
    ):
        super().__init__(dim, axes, n_modes)
        self.shape = tuple(shape)

    def __call__(self, spectrum: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Rebuild one sample."""
        if self.n_modes is not None:
            for axis in self.axes:
                spectrum = _pad_zeros(spectrum, axis, self.shape[axis])
        for axis in self.axes:
            spectrum = discrete_sine_transform(spectrum, axis)
        return spectrum
