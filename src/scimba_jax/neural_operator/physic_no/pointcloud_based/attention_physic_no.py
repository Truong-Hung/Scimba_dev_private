r"""A physics-informed neural operator with patched attention.

``encoder``: the PDE's interior right-hand sides read at the nodes of the
macro-cell patches, scaled and lifted with the position. ``propagator``: the
encoder layers of the patch transformer (continuum patched attention,
arXiv 2406.06486 sec. 4.3). ``decoder``: :class:`ContinuousPatchAttention` at
the point, a linear projection and an optional ``boundary(x, u)``. The
decoder is smooth in ``x``, so a strong residual is taken by autodiff.
"""

from __future__ import annotations

from typing import Callable, Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.macro_patch_data import MacroPatchData
from scimba_jax.neural_operator.discrete_no.pointcloud_based.attention_no import (
    PositionEncoding,
    _EncoderLayer,
)
from scimba_jax.neural_operator.layers.channel_mlp import ChannelMLP
from scimba_jax.neural_operator.layers.continuous.attention_decoder import (
    ContinuousPatchAttention,
)
from scimba_jax.neural_operator.layers.pointcloud_based.attention_layer import (
    PatchAttention,
)
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.neural_operator.physic_no.grid_based.field_encoding import (
    interior_rhs_callables,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class PatchAttentionPhysicNO(AbstractPhysicNO):
    """Patched attention on macro-cells, decoded at any point.

    Args:
        patches: the macro-cell patches where the PDE's fields are read
            (:class:`MacroPatchData`, with its reference nodes).
        in_channels: the number of fields read (interior right-hand sides).
        model_size: the size of the solution.
        key: a random state.
        d_model: the width.
        n_layers: the number of encoder layers.
        n_heads: the number of attention heads.
        mode: ``"no"`` or ``"nn"``, for every attention and normalisation.
        norm: ``"layer"``, ``"instance"`` or ``None``.
        ffn_hidden: hidden width of the feed-forward networks; default
            ``2 * d_model``.
        activation: their nonlinearity.
        decoder_hidden: hidden widths of the decoder's networks of ``x``.
        decoder_activation: their nonlinearity (smooth: it is differentiated).
        input_scale: the encoder divides the sampled fields by this.
        boundary: ``(x, u) -> u``, applied last (a strong boundary condition).
        n_fourier: Fourier features of the position (encoder and decoder).
        fourier_scale: the standard deviation of their frequencies.
        model_type: the variables, ``"x"``.
        type_model: ``"scalar"``, ``"vect"``...

    Raises:
        ValueError: the patches carry no reference nodes.
    """

    def __init__(
        self,
        patches: MacroPatchData,
        in_channels: int,
        model_size: int,
        key: KEY_TYPE,
        d_model: int = 32,
        n_layers: int = 3,
        n_heads: int = 4,
        mode: str = "no",
        norm: str | None = "layer",
        ffn_hidden: int | None = None,
        activation: str = "gelu",
        decoder_hidden: Sequence[int] = (64, 64),
        decoder_activation: str = "tanh",
        input_scale: float = 1.0,
        boundary: Callable | None = None,
        n_fourier: int = 0,
        fourier_scale: float = 1.0,
        model_type: str = "x",
        type_model: str = "scalar",
    ):
        super().__init__(
            model_type=model_type, model_size=model_size, type_model=type_model
        )
        if patches.reference_nodes is None:
            raise ValueError("the patches need their reference_nodes.")
        ffn_hidden = 2 * d_model if ffn_hidden is None else int(ffn_hidden)
        keys = scimba.random.split(key, 2 * n_layers + 4)
        self.patches = patches
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.mode = mode
        self.input_scale = float(input_scale)
        self.boundary = boundary
        self.position = PositionEncoding(
            patches.points, n_fourier, fourier_scale, keys[-1]
        )
        self.lift = ChannelMLP(
            in_channels + self.position.size, d_model, keys[0], n_layers=1
        )
        self.layers = tuple(
            _EncoderLayer(
                PatchAttention(d_model, n_heads, keys[1 + 2 * i], mode),
                d_model,
                keys[2 + 2 * i],
                norm,
                mode,
                ffn_hidden,
                activation,
                pre_norm=False,
            )
            for i in range(n_layers)
        )
        self.decoder_attention = ContinuousPatchAttention(
            self.position.size,
            d_model,
            d_model,
            n_heads,
            keys[-3],
            mode,
            hidden_sizes=decoder_hidden,
            activation=decoder_activation,
        )
        self.projection = Linear(d_model, model_size, key=keys[-2])

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """The PDE's fields at the patch nodes, lifted with the position.

        Args:
            physical_model: the physical model.

        Returns:
            ``(P, n, d_model)``.
        """
        points = self.patches.flat_points()
        fields = [
            scimba.vmap(f)(points) for f in interior_rhs_callables(physical_model)
        ]
        return self.encode_values(scimba.xp.concatenate(fields, axis=-1))

    def encode_values(self, values: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The same encoding, from values already read at the patch nodes.

        Args:
            values: ``(P * n, in_channels)``.

        Returns:
            ``(P, n, d_model)``.
        """
        # The PDE's data is an input: nothing flows back.
        values = scimba.lax.stop_gradient(values) / self.input_scale
        values = values.reshape(self.patches.n_patches, self.patches.n_nodes, -1)
        inputs = scimba.xp.concatenate(
            [values, self.position(self.patches.points)], axis=-1
        )
        return self.lift(inputs)

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The encoder layers on the patches.

        Args:
            alpha: ``(P, n, d_model)``.

        Returns:
            ``(P, n, d_model)``.
        """
        patches = self.patches
        v = alpha
        for layer in self.layers:
            v = layer(
                v,
                patches.weights,
                lambda h, layer=layer: layer.attention(
                    h, patches.reference_weights, patches.patch_mask
                ),
            )
        return v

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The solution at one point.

        Args:
            beta: what :meth:`propagator` returned (flattened or not).
            *args: the features; the first one is the point.

        Returns:
            ``(model_size,)``.
        """
        x = args[0]
        patches = self.patches
        latent = beta.reshape(patches.n_patches, patches.n_nodes, self.d_model)
        h = self.decoder_attention(
            latent,
            patches.reference_nodes,
            patches.reference_weights,
            self.position(x),
            patches.patch_mask,
        )
        value = self.projection(h)
        return value if self.boundary is None else self.boundary(x, value)

    def ndof(self) -> int:
        """The number of learned parameters.

        Returns:
            the parameter count.
        """
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_partition,
        )

        active, _ = auto_partition(self)
        return int(
            sum(
                scimba.xp.size(leaf)
                for obj in active
                for leaf in scimba.tree_util.tree_leaves(obj)
                if hasattr(leaf, "size")
            )
        )

    def alpha_shape(self) -> tuple[int, ...]:
        """The shape of the encoder's output.

        Returns:
            ``(P, n, d_model)``.
        """
        return (self.patches.n_patches, self.patches.n_nodes, self.d_model)

    def beta_shape(self) -> tuple[int, ...]:
        """The shape of the propagator's output.

        Returns:
            ``(P, n, d_model)``.
        """
        return self.alpha_shape()


__all__ = ["PatchAttentionPhysicNO"]
