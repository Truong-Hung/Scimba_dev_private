r"""GINO: a neural operator on an irregular geometry, through a latent grid.

``cloud -> GNO -> latent grid -> FNO([v, sdf]) -> GNO -> Q -> query points``.
After Li et al., *Geometry-Informed Neural Operator for Large-Scale 3D PDEs*
(arXiv 2309.00583).
"""

from __future__ import annotations

from typing import Any, Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO
from scimba_jax.neural_operator.layers.channel_mlp import ChannelMLP
from scimba_jax.neural_operator.layers.pointcloud_based.cloud_grid_kernel_layer import (
    TO_CLOUD,
    TO_GRID,
    CloudGridKernelLayer,
    VaryingCloudGridKernelLayer,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class _AbstractGINO(AbstractNeuralOperator):
    """The encoder / FNO / decoder chain, without saying where the cloud is.

    Args:
        grid_data: the latent grid (should cover the geometry, with a few
            nodes per ball),
        radius: the kernel's ball radius, in physical units,
        sdf_channels: channels of the grid input (the SDF and anything else),
        cloud_channels: features per cloud point; 0 (the paper's setting)
            reads positions only,
        out_channels: number of fields answered at the query points,
        hidden_channels: the FNO's internal width,
        gno_channels: width of the two kernel transfers; default
            ``hidden_channels`` (smaller is cheaper),
        key: a random state,
        n_modes: the FNO's retained modes per axis,
        n_blocks: number of FNO blocks,
        projection_channels: hidden width of the final pointwise MLP; default
            ``hidden_channels``,
        activation: the nonlinearity, a name in ``scimba.nn``,
        decoder_radius: the decoder's radius; default ``radius``,
        grid_input: the grid input shared by every sample (frozen leaf), or
            ``None``; a call can override it,
        kernel_kwargs: passed to both kernel layers (``hidden_sizes``,
            ``embedding="fourier"``...),
        **fno_kwargs: passed to the FNO in the middle.
    """

    def __init__(
        self,
        grid_data: GridData,
        radius: float,
        sdf_channels: int = 1,
        cloud_channels: int = 0,
        out_channels: int = 1,
        hidden_channels: int = 32,
        gno_channels: int | None = None,
        key: KEY_TYPE = scimba.random.key(0),
        n_modes: int | Sequence[int] = 8,
        n_blocks: int = 4,
        projection_channels: int | None = None,
        activation: str = "gelu",
        decoder_radius: float | None = None,
        grid_input: NDARRAY_TYPE | None = None,
        kernel_kwargs: dict | None = None,
        **fno_kwargs,
    ):
        keys = scimba.random.split(key, 4)
        kernel_kwargs = dict(kernel_kwargs or {})
        decoder_radius = radius if decoder_radius is None else decoder_radius
        projection_channels = projection_channels or hidden_channels

        self.grid_data = grid_data
        self.dim = int(grid_data.dim)
        self.shape = tuple(int(n) for n in grid_data.grid_refinement)
        self.sdf_channels = int(sdf_channels)
        self.cloud_channels = int(cloud_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.gno_channels = int(gno_channels or hidden_channels)
        self.grid_input = None if grid_input is None else scimba.xp.asarray(grid_input)

        self.encoder = self._new_encoder(
            grid_data,
            radius,
            cloud_channels,
            self.gno_channels,
            key=keys[0],
            **kernel_kwargs,
        )
        # The SDF joins the encoder's output as extra channels of the grid.
        self.fno = FNO(
            grid_data,
            in_channels=self.gno_channels + self.sdf_channels,
            out_channels=self.gno_channels,
            key=keys[1],
            n_modes=n_modes,
            hidden_channels=hidden_channels,
            n_blocks=n_blocks,
            activation=activation,
            **fno_kwargs,
        )
        self.decoder = self._new_decoder(
            grid_data,
            decoder_radius,
            self.gno_channels,
            self.gno_channels,
            key=keys[2],
            **kernel_kwargs,
        )
        # Pointwise Q at the query points, from the latent width.
        self.projection = ChannelMLP(
            self.gno_channels,
            out_channels,
            keys[3],
            hidden_sizes=[projection_channels],
            activation=activation,
        )

    def _new_encoder(self, *args: Any, **kwargs: Any) -> Any:
        """Build the cloud-to-grid transfer; the subclass says which kind."""
        raise NotImplementedError

    def _new_decoder(self, *args: Any, **kwargs: Any) -> Any:
        """Build the grid-to-cloud transfer; the subclass says which kind."""
        raise NotImplementedError

    def _middle(
        self,
        latent: NDARRAY_TYPE,
        grid_input: NDARRAY_TYPE | None,
        mu: NDARRAY_TYPE | None,
    ) -> NDARRAY_TYPE:
        """Concatenate the grid input to the encoded field and run the FNO."""
        grid_input = self.grid_input if grid_input is None else grid_input
        if grid_input is None:
            raise ValueError(
                "no grid input: give one at construction (fixed geometry) or "
                "pass grid_input=... to the call (one geometry per sample)."
            )
        expected = (*self.shape, self.sdf_channels)
        if grid_input.shape != expected:
            raise ValueError(
                f"the grid input has shape {grid_input.shape}, expected {expected}."
            )
        return self.fno(scimba.xp.concatenate([latent, grid_input], axis=-1), mu)


class GINO(_AbstractGINO):
    """GINO that owns its geometry: stencils precomputed, frozen ``scimba.xp`` leaves.

    Args:
        input_cloud: the points the encoder integrates over,
        grid_data: the latent grid,
        radius: the kernel's ball radius,
        output_cloud: where to answer; default ``input_cloud``,
        **kwargs: passed to :class:`_AbstractGINO`.
    """

    def __init__(
        self,
        input_cloud: PointCloudData,
        grid_data: GridData,
        radius: float,
        output_cloud: PointCloudData | None = None,
        **kwargs,
    ):
        self._input_cloud = input_cloud
        self._output_cloud = input_cloud if output_cloud is None else output_cloud
        super().__init__(grid_data, radius, **kwargs)
        # Clouds dropped once read: only fixed-shape positions and weights stay.
        self.n_input_points = int(self._input_cloud.cloud_size)
        self.n_output_points = int(self._output_cloud.cloud_size)
        del self._input_cloud, self._output_cloud

    def _new_encoder(
        self,
        grid_data: GridData,
        radius: float,
        in_channels: int,
        out_channels: int,
        **kwargs: Any,
    ):
        """The cloud-to-grid transfer, on the stored input cloud."""
        return CloudGridKernelLayer(
            self._input_cloud,
            grid_data,
            radius,
            in_channels,
            out_channels,
            TO_GRID,
            **kwargs,
        )

    def _new_decoder(
        self,
        grid_data: GridData,
        radius: float,
        in_channels: int,
        out_channels: int,
        **kwargs: Any,
    ):
        """The grid-to-cloud transfer, on the stored output cloud."""
        return CloudGridKernelLayer(
            self._output_cloud,
            grid_data,
            radius,
            in_channels,
            out_channels,
            TO_CLOUD,
            **kwargs,
        )

    def __call__(
        self,
        u: NDARRAY_TYPE | None = None,
        mu: NDARRAY_TYPE | None = None,
        grid_input: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Answer on the stored query cloud."""
        latent = self.encoder(u)
        latent = self._middle(latent, grid_input, mu)
        return scimba.vmap(self.projection)(self.decoder(latent))


class VaryingCloudGINO(_AbstractGINO):
    """GINO whose geometry comes with the call; stencils rebuilt at every pass.

    Reads only ``cloud_point`` and ``integration_weights``, so clouds batch.

    Args:
        grid_data: the latent grid, fixed for the whole class,
        radius: the kernel's ball radius,
        **kwargs: passed to :class:`_AbstractGINO`.
    """

    def _new_encoder(
        self,
        grid_data: GridData,
        radius: float,
        in_channels: int,
        out_channels: int,
        **kwargs: Any,
    ):
        """The cloud-to-grid transfer, reading a cloud given per call."""
        return VaryingCloudGridKernelLayer(
            grid_data, radius, in_channels, out_channels, TO_GRID, **kwargs
        )

    def _new_decoder(
        self,
        grid_data: GridData,
        radius: float,
        in_channels: int,
        out_channels: int,
        **kwargs: Any,
    ):
        """The grid-to-cloud transfer, reading a cloud given per call."""
        return VaryingCloudGridKernelLayer(
            grid_data, radius, in_channels, out_channels, TO_CLOUD, **kwargs
        )

    def __call__(
        self,
        u: NDARRAY_TYPE | None = None,
        mu: NDARRAY_TYPE | None = None,
        cloud: PointCloudData | NDARRAY_TYPE | None = None,
        output_cloud: PointCloudData | NDARRAY_TYPE | None = None,
        grid_input: NDARRAY_TYPE | None = None,
        cloud_weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Answer on a geometry given here rather than stored."""
        if cloud is None:
            raise ValueError(
                "VaryingCloudGINO stores no geometry: pass cloud=... to the call "
                "(GINO is the class that owns its clouds)."
            )
        query = cloud if output_cloud is None else output_cloud

        latent = self.encoder(u, cloud, weights=cloud_weights)
        latent = self._middle(latent, grid_input, mu)
        return scimba.vmap(self.projection)(self.decoder(latent, query))


__all__ = ["GINO", "VaryingCloudGINO"]
