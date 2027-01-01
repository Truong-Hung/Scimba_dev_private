r"""Update functions ``h'_i = gamma_theta(h_i, m_i)`` for the graph layers."""

from __future__ import annotations

from typing import Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.activations import activation_function
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class AbstractUpdate(ScimbaPytree):
    """What every update declares: the widths it maps between.

    Args:
        in_channels: Width of the node feature ``h``; ``0`` when the layer
            has no node input (geometry-only).
        message_channels: Width of the aggregated message ``m``.
        out_channels: Width of the updated feature ``h'``.
    """

    #: Whether ``gamma`` reads ``h`` (then a point query needs the feature there).
    reads_source: bool = False

    def __init__(self, in_channels: int, message_channels: int, out_channels: int):
        self.in_channels = int(in_channels)
        self.message_channels = int(message_channels)
        self.out_channels = int(out_channels)

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The update at every node."""
        raise NotImplementedError

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The parameter count.
        """
        flat, _ = scimba.tree_util.tree_flatten(self)
        return sum(scimba.xp.size(p) for p in flat if isinstance(p, scimba.xp.ndarray))


class IdentityUpdate(AbstractUpdate):
    """``h' = m``: the aggregation is the whole layer (GNO reading).

    Args:
        in_channels: Width of ``h`` (unused).
        message_channels: Width of ``m``, which is also the output's.
    """

    def __init__(self, in_channels: int, message_channels: int):
        super().__init__(in_channels, message_channels, message_channels)

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        return m


class ActivationUpdate(AbstractUpdate):
    """``h' = sigma(m)``: GCN (Kipf and Welling 2017) and MoNet.

    Args:
        in_channels: Width of ``h`` (unused).
        message_channels: Width of ``m``, which is also the output's.
        activation: The nonlinearity's name.
        key: A random state, for the activations that need one.
    """

    def __init__(
        self,
        in_channels: int,
        message_channels: int,
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
    ):
        super().__init__(in_channels, message_channels, message_channels)
        self.activation = activation_function(activation, key=key)

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        return self.activation(m)


class SAGEUpdate(AbstractUpdate):
    """``h' = sigma(W_self h + m)``: GraphSAGE (Hamilton et al. 2017).

    Args:
        in_channels: Width of ``h``; must be positive.
        message_channels: Width of ``m``, which is also the output's.
        activation: The nonlinearity's name.
        key: A random state.

    Raises:
        ValueError: ``in_channels`` is 0.
    """

    reads_source = True

    def __init__(
        self,
        in_channels: int,
        message_channels: int,
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
    ):
        if in_channels <= 0:
            raise ValueError("SAGEUpdate reads h, so in_channels must be positive.")
        super().__init__(in_channels, message_channels, message_channels)
        keys = scimba.random.split(key)
        self.linear = Linear(in_channels, message_channels, key=keys[0])
        self.activation = activation_function(activation, key=keys[1])

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        return self.activation(scimba.vmap(self.linear)(h) + m)


class GINUpdate(AbstractUpdate):
    """``h' = MLP((1 + eps) h + m)``: GIN (Xu et al. 2019), ``eps`` learned.

    Args:
        in_channels: Width of ``h`` and of ``m``, which must agree.
        message_channels: Width of ``m``.
        out_channels: Width of ``h'``; defaults to ``in_channels``.
        hidden_sizes: The MLP's hidden widths.
        activation: Its nonlinearity.
        key: A random state.
        **kwargs: Passed on to the MLP.

    Raises:
        ValueError: ``h`` and ``m`` do not have the same width.
    """

    reads_source = True
    epsilon = trainable(True)

    def __init__(
        self,
        in_channels: int,
        message_channels: int,
        out_channels: int | None = None,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        if in_channels != message_channels:
            raise ValueError(
                "GINUpdate adds h and m, so in_channels must equal message_channels."
            )
        out_channels = in_channels if out_channels is None else out_channels
        super().__init__(in_channels, message_channels, out_channels)
        self.epsilon = scimba.xp.zeros(())
        self.net = MLP(
            in_size=in_channels,
            out_size=out_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
            **kwargs,
        )

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        return scimba.vmap(self.net)((1.0 + self.epsilon) * h + m)


class GRUUpdate(AbstractUpdate):
    """``h' = GRU(h, m)``: the gated update of MPNNs and Gated Graph Networks.

    ``r = sigmoid(W_r [h, m])``, ``z = sigmoid(W_z [h, m])``,
    ``n = tanh(W_n [r * h, m])``, ``h' = (1 - z) h + z n``.

    Args:
        in_channels: Width of ``h``, which is also the output's.
        message_channels: Width of ``m``.
        key: A random state.
    """

    reads_source = True

    def __init__(
        self,
        in_channels: int,
        message_channels: int,
        key: KEY_TYPE = scimba.random.key(0),
    ):
        super().__init__(in_channels, message_channels, in_channels)
        keys = scimba.random.split(key, 3)
        both = in_channels + message_channels
        self.reset = Linear(both, in_channels, key=keys[0])
        self.gate = Linear(both, in_channels, key=keys[1])
        self.candidate = Linear(both, in_channels, key=keys[2])

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        joint = scimba.xp.concatenate([h, m], axis=-1)
        r = scimba.nn.sigmoid(scimba.vmap(self.reset)(joint))
        z = scimba.nn.sigmoid(scimba.vmap(self.gate)(joint))
        n = scimba.xp.tanh(
            scimba.vmap(self.candidate)(scimba.xp.concatenate([r * h, m], axis=-1))
        )
        return (1.0 - z) * h + z * n


class MLPUpdate(AbstractUpdate):
    """``h' = MLP([h, m])``: the generic message-passing update.

    Args:
        in_channels: Width of ``h``; ``0`` allowed, ``m`` is then the only input.
        message_channels: Width of ``m``.
        out_channels: Width of ``h'``.
        hidden_sizes: The MLP's hidden widths.
        activation: Its nonlinearity.
        key: A random state.
        **kwargs: Passed on to the MLP.
    """

    reads_source = True

    def __init__(
        self,
        in_channels: int,
        message_channels: int,
        out_channels: int,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        key: KEY_TYPE = scimba.random.key(0),
        **kwargs,
    ):
        super().__init__(in_channels, message_channels, out_channels)
        self.net = MLP(
            in_size=self.in_channels + self.message_channels,
            out_size=out_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
            **kwargs,
        )

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        inputs = m if h is None else scimba.xp.concatenate([h, m], axis=-1)
        return scimba.vmap(self.net)(inputs)


class ResidualUpdate(MLPUpdate):
    """``h' = h + MLP([h, m])``: MeshGraphNets' node block.

    Args:
        in_channels: Width of ``h``, which is also the output's.
        message_channels: Width of ``m``.
        **kwargs: Passed to :class:`MLPUpdate`.

    Raises:
        ValueError: ``in_channels`` is 0.
    """

    def __init__(self, in_channels: int, message_channels: int, **kwargs):
        if in_channels <= 0:
            raise ValueError(
                "ResidualUpdate adds to h, so in_channels must be positive."
            )
        super().__init__(in_channels, message_channels, in_channels, **kwargs)

    def __call__(self, h: NDARRAY_TYPE | None, m: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """See :meth:`AbstractUpdate.__call__`."""
        return h + super().__call__(h, m)


__all__ = [
    "AbstractUpdate",
    "IdentityUpdate",
    "ActivationUpdate",
    "SAGEUpdate",
    "GINUpdate",
    "GRUUpdate",
    "MLPUpdate",
    "ResidualUpdate",
]
