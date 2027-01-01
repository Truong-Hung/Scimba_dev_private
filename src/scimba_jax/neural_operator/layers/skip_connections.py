r"""Skip connections ``x_{k+1} = A_k(x_k) + S_k(x_k)``, NeuralOperator 2.0.0 variants.

``identity`` (``S(x) = x``), ``linear`` (``S(x) = W x``, 1x1 mixing) and
``soft-gating`` (``S(x) = w * x + b`` per channel). Channels last, one sample.
"""

import math

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

#: Accepted names (those of the paper).
SKIP_KINDS = ("identity", "linear", "soft-gating")


class SkipConnection(ScimbaPytree):
    """The skip path of a layer, in one of the three variants.

    Args:
        kind: ``"identity"``, ``"linear"`` or ``"soft-gating"``,
        in_channels: number of input channels,
        out_channels: number of output channels; must be ``in_channels``
            except for ``"linear"``,
        key: a PRNG state; unused for ``"identity"``.

    Raises:
        ValueError: unknown variant, or a channel change asked of a variant
            that cannot do it.
    """

    weight = trainable(True)
    bias = trainable(True)

    def __init__(
        self,
        kind: str,
        in_channels: int,
        out_channels: int | None = None,
        key: KEY_TYPE | None = None,
    ):
        if kind not in SKIP_KINDS:
            raise ValueError(f"unknown variant {kind!r}, expected one of {SKIP_KINDS}")
        out_channels = in_channels if out_channels is None else out_channels
        if kind != "linear" and out_channels != in_channels:
            raise ValueError(
                f"the {kind!r} variant keeps the number of channels "
                f"({in_channels} -> {out_channels}); use 'linear'"
            )
        self.kind = kind
        self.in_channels = in_channels
        self.out_channels = out_channels

        if kind == "linear":
            scale = 1.0 / math.sqrt(in_channels)
            self.weight = scale * scimba.random.normal(key, (in_channels, out_channels))
            self.bias = None
        elif kind == "soft-gating":
            # Initialised to the identity (gate fully open).
            self.weight = scimba.xp.ones((in_channels,))
            self.bias = scimba.xp.zeros((in_channels,))
        else:
            self.weight = None
            self.bias = None

    def __call__(self, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Apply the skip path."""
        if self.kind == "identity":
            return u
        if self.kind == "linear":
            return u @ self.weight
        return self.weight * u + self.bias
