"""Latent networks: a field sampled at fixed points becomes a short code ``z``."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree

NDARRAY_TYPE = scimba.xp.ndarray


class AbstractLatentNet(ScimbaPytree):
    """A discretised field becomes a latent code.

    Args:
        latent_size: Length of the code produced.
    """

    latent_size: int

    def __init__(self, latent_size: int):
        self.latent_size = latent_size

    @abstractmethod
    def __call__(self, code: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The latent code of one PDE."""


class FourierLatentNet(AbstractLatentNet):
    """``field -> rFFT / n_points -> first modes -> MLP -> z``.

    Args:
        net: The MLP mapping the spectral features to ``z``. Its input size
            must be :meth:`feature_size`, and its output size ``latent_size``.
        n_points: Number of sample points the field is given on.
        n_modes: Number of retained modes, from the lowest.
        n_fields: Number of components the field has at each point.
        latent_size: Length of ``z``.

    Raises:
        ValueError: If more modes are asked for than the grid carries.
    """

    def __init__(
        self,
        net: Any,
        n_points: int,
        n_modes: int,
        n_fields: int = 1,
        latent_size: int = 2,
    ):
        super().__init__(latent_size)
        available = n_points // 2 + 1
        if n_modes > available:
            raise ValueError(
                f"{n_modes} modes asked of a {n_points}-point grid, which "
                f"carries {available}. The extra ones would be zeros."
            )
        self.net = net
        self.n_points = n_points
        self.n_modes = n_modes
        self.n_fields = n_fields

    @staticmethod
    def feature_size(n_modes: int, n_fields: int = 1) -> int:
        """The MLP's input width for this configuration.

        Args:
            n_modes: Number of retained modes.
            n_fields: Number of field components.

        Returns:
            ``2 * n_modes * n_fields`` (real and imaginary parts).
        """
        return 2 * n_modes * n_fields

    def spectrum(self, code: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The truncated, sampling-independent spectral features.

        Args:
            code: The sampled field, flat, of length ``n_points * n_fields``.

        Returns:
            ``(2 * n_modes * n_fields,)``, real parts then imaginary parts.
        """
        values = code.reshape(self.n_points, self.n_fields)
        modes = scimba.xp.fft.rfft(values, axis=0)[: self.n_modes] / self.n_points
        return scimba.xp.concatenate(
            [scimba.xp.ravel(modes.real), scimba.xp.ravel(modes.imag)]
        )

    def __call__(self, code: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The latent code of one PDE."""
        return scimba.xp.ravel(self.net(self.spectrum(code)))


__all__ = ["AbstractLatentNet", "FourierLatentNet"]
