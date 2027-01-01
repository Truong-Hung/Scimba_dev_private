r"""Normalisations of a field, pointwise or over the domain, for any support.

- ``LayerNorm``: eq. (16) of Calvello, Kovachki, Levine and Stuart
  (arXiv 2406.06486), over the channels at each point.
- ``InstanceNorm``: over the domain, per channel,
  ``(v - m) / sqrt(s^2 + eps)`` with ``m = int v / int 1`` and
  ``s^2 = int (v - m)^2 / int 1``.

``measure`` turns a support's integration weights into the weights a layer
sums with: the weights themselves (``"no"``) or one per real point (``"nn"``).
"""

from __future__ import annotations

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

MODES = ("nn", "no")
NORMS = (None, "layer", "instance")


def measure(weights: NDARRAY_TYPE, mode: str) -> NDARRAY_TYPE:
    """The weights a layer integrates with.

    Args:
        weights: integration weights of the support, zero on padded points.
        mode: ``"no"`` keeps them, ``"nn"`` puts one on every real point.

    Returns:
        Weights of the same shape.

    Raises:
        ValueError: an unknown mode.
    """
    if mode == "no":
        return weights
    if mode == "nn":
        return (weights > 0).astype(weights.dtype)
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")


class LayerNorm(ScimbaPytree):
    """Normalise the channels at every point, then scale and shift them.

    Args:
        channels: the number of channels,
        eps: added to the variance.
    """

    gamma = trainable(True)
    beta = trainable(True)

    def __init__(self, channels: int, eps: float = 1e-5):
        self.channels = int(channels)
        self.eps = float(eps)
        self.gamma = scimba.xp.ones((channels,))
        self.beta = scimba.xp.zeros((channels,))

    def __call__(self, v: NDARRAY_TYPE, weights: NDARRAY_TYPE | None = None):
        """Apply the normalisation; ``weights`` is accepted and not used."""
        mean = scimba.xp.mean(v, axis=-1, keepdims=True)
        var = scimba.xp.mean((v - mean) ** 2, axis=-1, keepdims=True)
        return self.gamma * (v - mean) / scimba.xp.sqrt(var + self.eps) + self.beta

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            ``2 * channels``.
        """
        return 2 * self.channels


class InstanceNorm(ScimbaPytree):
    """Normalise each channel over the domain, with the support's weights.

    The field is ``(..., channels)`` and the weights have the field's shape
    without the channel axis.

    Args:
        channels: the number of channels,
        mode: ``"no"`` (quadrature weights) or ``"nn"`` (mean over the points),
        eps: added to the variance,
        affine: learn a scale and a shift per channel.

    Raises:
        ValueError: an unknown mode.
    """

    gamma = trainable(True)
    beta = trainable(True)

    def __init__(
        self, channels: int, mode: str = "no", eps: float = 1e-5, affine: bool = True
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        self.channels = int(channels)
        self.mode = mode
        self.eps = float(eps)
        self.affine = bool(affine)
        # No unused parameter: it would be a null direction of the Gram in ENG.
        self.gamma = scimba.xp.ones((channels,)) if affine else None
        self.beta = scimba.xp.zeros((channels,)) if affine else None

    def __call__(self, v: NDARRAY_TYPE, weights: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the normalisation."""
        w = measure(weights, self.mode)[..., None]
        axes = tuple(range(v.ndim - 1))
        total = scimba.xp.sum(w, axis=axes)
        mean = scimba.xp.sum(w * v, axis=axes) / total
        var = scimba.xp.sum(w * (v - mean) ** 2, axis=axes) / total
        out = (v - mean) / scimba.xp.sqrt(var + self.eps)
        if self.affine:
            out = self.gamma * out + self.beta
        return out

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            ``2 * channels`` if affine, else 0.
        """
        return 2 * self.channels if self.affine else 0


def build_norm(kind: str | None, channels: int, mode: str = "no"):
    """A normalisation by name.

    Args:
        kind: ``None``, ``"layer"`` or ``"instance"``.
        channels: the number of channels.
        mode: ``"nn"`` or ``"no"``, for ``"instance"``.

    Returns:
        The normalisation, or ``None``.

    Raises:
        ValueError: an unknown kind.
    """
    if kind is None:
        return None
    if kind == "layer":
        return LayerNorm(channels)
    if kind == "instance":
        return InstanceNorm(channels, mode)
    raise ValueError(f"norm must be one of {NORMS}, got {kind!r}.")


__all__ = ["InstanceNorm", "LayerNorm", "build_norm", "measure"]
