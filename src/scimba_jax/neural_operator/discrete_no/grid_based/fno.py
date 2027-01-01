r"""FNO on a cartesian grid, in dimension 1, 2 or 3.

``G = Q o B_L o ... o B_1 o P``: a local lifting MLP ``P``, ``FNOBlock``s at
``hidden_channels``, and a local projection MLP ``Q``. Weights are indexed by
mode, so a trained FNO can be evaluated on another grid.
"""

from typing import Any, Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.layers.channel_mlp import (
    ChannelMLP,
    ModulatedChannelMLP,
)
from scimba_jax.neural_operator.layers.grid_based.fno_block import (
    FNOBlock,
    ModulatedFNOBlock,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class _AbstractFNO(AbstractNeuralOperator):
    """Skeleton shared by the two FNOs; subclasses build and apply the layers.

    Args:
        grid_data: the grid carrying the data (checks Nyquist, gives the domain),
        in_channels: number of input functions; default 1,
        out_channels: number of output functions; default 1,
        key: PRNG state for the initialisation,
        n_modes: modes kept per axis; default 8,
        hidden_channels: latent width between lifting and projection; default 32,
        n_blocks: number of blocks; default 4,
        lifting_channels: hidden width of the lifting MLP; default
            ``hidden_channels``,
        projection_channels: hidden width of the projection MLP; default
            ``hidden_channels``,
        activation: a ``scimba.nn`` name; default ``"gelu"``,
        use_coordinates: append the domain coordinates, evaluated on the input
            grid, to the input channels; default True,
        **block_kwargs: passed to the blocks and MLPs (``separable``,
            ``fno_skip``, ``param_size``, ``latent_size``...).

    Raises:
        ValueError: ``n_blocks`` is below 1, or a mode count violates Nyquist
            on the declared grid.
    """

    def __init__(
        self,
        grid_data: GridData,
        in_channels: int = 1,
        out_channels: int = 1,
        key: KEY_TYPE = scimba.random.key(0),
        n_modes: int | Sequence[int] = 8,
        hidden_channels: int = 32,
        n_blocks: int = 4,
        lifting_channels: int | None = None,
        projection_channels: int | None = None,
        activation: str = "gelu",
        use_coordinates: bool = True,
        **block_kwargs,
    ):
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be at least 1, got {n_blocks}")

        dim = grid_data.dim
        shape = tuple(grid_data.grid_refinement)

        self.grid_data = grid_data
        self.dim = dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.use_coordinates = use_coordinates

        if lifting_channels is None:
            lifting_channels = hidden_channels
        if projection_channels is None:
            projection_channels = hidden_channels

        keys = scimba.random.split(key, n_blocks + 2)

        # Input functions plus the coordinates, if appended.
        first = in_channels + (dim if use_coordinates else 0)
        self.lifting = self._new_channel_mlp(
            first,
            hidden_channels,
            keys[0],
            hidden_sizes=[lifting_channels],
            activation=activation,
            **block_kwargs,
        )
        self.blocks = [
            self._new_block(
                dim,
                shape,
                hidden_channels,
                n_modes,
                keys[1 + i],
                activation=activation,
                **block_kwargs,
            )
            for i in range(n_blocks)
        ]
        self.projection = self._new_channel_mlp(
            hidden_channels,
            out_channels,
            keys[-1],
            hidden_sizes=[projection_channels],
            activation=activation,
            **block_kwargs,
        )

    def _coordinates(self, shape: Sequence[int]) -> NDARRAY_TYPE:
        """The domain coordinates, evaluated at the input's resolution."""
        bounds = self.grid_data.domain.bounds
        axes = [
            scimba.xp.linspace(bounds[axis, 0], bounds[axis, 1], n)
            for axis, n in enumerate(shape)
        ]
        return scimba.xp.stack(scimba.xp.meshgrid(*axes, indexing="ij"), axis=-1)

    def _new_channel_mlp(
        self,
        c_in: int,
        c_out: int,
        key: KEY_TYPE,
        **kwargs: Any,
    ) -> Any:
        """Build a local MLP (subclass hook)."""
        raise NotImplementedError

    def _new_block(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs: Any,
    ) -> Any:
        """Build a block (subclass hook)."""
        raise NotImplementedError

    def _apply(
        self,
        layer: Any,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply a layer (subclass hook)."""
        raise NotImplementedError

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Apply the FNO to one sample."""
        if u.shape[-1] != self.in_channels:
            raise ValueError(
                f"the input has {u.shape[-1]} channels, "
                f"the FNO declares {self.in_channels}"
            )
        if self.use_coordinates:
            u = scimba.xp.concatenate(
                [u, self._coordinates(u.shape[: self.dim])], axis=-1
            )

        u = self._apply(self.lifting, u, mu)
        for block in self.blocks:
            u = self._apply(block, u, mu)
        return self._apply(self.projection, u, mu)


class FNO(_AbstractFNO):
    """FNO with fixed weights.

    Args:
        *args: see :class:`_AbstractFNO`,
        **kwargs: see :class:`_AbstractFNO`.
    """

    def _new_channel_mlp(
        self,
        c_in: int,
        c_out: int,
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A plain local MLP."""
        return ChannelMLP(
            c_in,
            c_out,
            key,
            hidden_sizes=kwargs["hidden_sizes"],
            activation=kwargs["activation"],
        )

    def _new_block(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A plain FNO block."""
        kwargs = {k: v for k, v in kwargs.items() if k != "hidden_sizes"}
        return FNOBlock(dim, shape, channels, n_modes, key, **kwargs)

    def _apply(
        self,
        layer: Any,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply the layer; ``mu`` is unused."""
        del mu
        return layer(x)


class FNOModulated(_AbstractFNO):
    """FNO whose weights are all ``W . phi(mu)`` (lifting, blocks, projection).

    Args:
        *args: see :class:`_AbstractFNO`,
        **kwargs: see :class:`_AbstractFNO`; must contain ``param_size``.
    """

    def _new_channel_mlp(
        self,
        c_in: int,
        c_out: int,
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A modulated local MLP."""
        return ModulatedChannelMLP(
            c_in,
            c_out,
            kwargs["param_size"],
            key,
            hidden_sizes=kwargs["hidden_sizes"],
            activation=kwargs["activation"],
            latent_size=kwargs.get("latent_size", 8),
        )

    def _new_block(
        self,
        dim: int,
        shape: Sequence[int],
        channels: int,
        n_modes: int | Sequence[int],
        key: KEY_TYPE,
        **kwargs: Any,
    ):
        """A modulated FNO block."""
        kwargs = {k: v for k, v in kwargs.items() if k != "hidden_sizes"}
        return ModulatedFNOBlock(dim, shape, channels, n_modes, key, **kwargs)

    def _apply(
        self,
        layer: Any,
        x: NDARRAY_TYPE,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Apply the layer, modulated by ``mu``."""
        return layer(x, mu)
