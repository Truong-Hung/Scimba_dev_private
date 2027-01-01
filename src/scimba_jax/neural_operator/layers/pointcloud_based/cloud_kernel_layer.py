r"""The kernel integral of a point cloud with itself, over radius neighbourhoods.

``v(x_i) ~= sum_{j in N(i)} kappa(x_i - x_j) v(x_j) mu(x_j)``, the graph neural
operator (arXiv 2003.03485), read from the cloud's padded neighbour table.
"""

from __future__ import annotations

from typing import Sequence

import scimba
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class _AbstractCloudKernel(ScimbaPytree):
    """The neighbourhood integral, without saying where the cloud comes from.

    Args:
        in_channels: how many features each point carries,
        out_channels: how many come out,
        dim: the ambient dimension,
        key: a random state for the kernel network,
        radius: use only neighbours closer than this (at most the cloud's
            largest radius); ``None`` means all of them,
        hidden_sizes: the kernel MLP's hidden widths,
        activation: its internal nonlinearity,
        embedding: input embedding of the kernel MLP (``"fourier"`` needs
            ``n_fourier_features``),
        pointwise: add the ``W v(x)`` term of the block ``sigma(W v(x) + C(v))``;
            default off,
        block_activation: the ``sigma`` applied to the sum, a name in
            ``scimba.nn``; ``None`` for none,
        use_absolute_coordinates: also give the kernel the query point; default
            off (translation invariant),
        **kernel_kwargs: passed on to the kernel MLP.

    Raises:
        ValueError: the radius is not positive.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int,
        key: KEY_TYPE = scimba.random.key(0),
        radius: float | None = None,
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        embedding: str | None = None,
        pointwise: bool = False,
        block_activation: str | None = None,
        use_absolute_coordinates: bool = False,
        **kernel_kwargs,
    ):
        if radius is not None and radius <= 0.0:
            raise ValueError(f"radius must be positive, got {radius}.")
        keys = scimba.random.split(key, 2)

        self.dim = int(dim)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.radius = None if radius is None else float(radius)
        self.use_absolute_coordinates = bool(use_absolute_coordinates)
        self.block_activation = block_activation

        self.kernel_net = MLP(
            in_size=dim * (2 if use_absolute_coordinates else 1),
            out_size=out_channels * in_channels,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=keys[0],
            embedding=embedding,
            **kernel_kwargs,
        )
        self.pointwise_net = (
            MLP(
                in_size=in_channels,
                out_size=out_channels,
                hidden_sizes=[],
                activation="id",
                key=keys[1],
            )
            if pointwise
            else None
        )

    def _integrate(
        self,
        features: NDARRAY_TYPE,
        points: NDARRAY_TYPE,
        neighbors: NDARRAY_TYPE,
        distances: NDARRAY_TYPE,
        weights: NDARRAY_TYPE,
    ) -> NDARRAY_TYPE:
        """``sum_j kappa(x_i - x_j) v(x_j) mu(x_j)`` at every point."""
        n_points, width = neighbors.shape
        # `-1` slots are clipped to a valid index, then weighed zero (masked).
        valid = neighbors >= 0
        if self.radius is not None:
            valid = valid & (distances <= self.radius)
        safe = scimba.xp.where(valid, neighbors, 0)

        delta = points[:, None, :] - points[safe]
        inputs = delta.reshape(-1, self.dim)
        if self.use_absolute_coordinates:
            base = scimba.xp.broadcast_to(points[:, None, :], delta.shape)
            inputs = scimba.xp.concatenate(
                [inputs, base.reshape(-1, self.dim)], axis=-1
            )
        kernel = scimba.vmap(self.kernel_net)(inputs).reshape(
            n_points, width, self.out_channels, self.in_channels
        )

        gathered = features[safe]
        contribution = scimba.xp.einsum("nkoi,nki->nko", kernel, gathered)
        # The padded POINTS need no mask of their own: their weight is zero.
        scale = scimba.xp.where(valid, weights[safe], 0.0)
        result = scimba.xp.sum(contribution * scale[..., None], axis=1)

        if self.pointwise_net is not None:
            result = result + scimba.vmap(self.pointwise_net)(features)
        if self.block_activation is not None:
            result = getattr(scimba.nn, self.block_activation)(result)
        return result

    def ndof(self) -> int:
        """The number of trainable degrees of freedom.

        Returns:
            The kernel network's weights, plus the pointwise term's if present.
        """
        total = self.kernel_net.ndof()
        return total + (0 if self.pointwise_net is None else self.pointwise_net.ndof())


class CloudKernelLayer(_AbstractCloudKernel):
    """Kernel layer that owns its cloud; the tables are frozen ``scimba.xp`` leaves.

    Args:
        cloud: the point cloud, with its padded neighbour table,
        in_channels: how many features each point carries,
        out_channels: how many come out,
        **kwargs: passed to :class:`_AbstractCloudKernel`.

    Raises:
        ValueError: the radius exceeds the one the table was built with.
    """

    def __init__(
        self,
        cloud: PointCloudData,
        in_channels: int,
        out_channels: int,
        **kwargs,
    ):
        super().__init__(in_channels, out_channels, int(cloud.dim), **kwargs)
        if self.radius is not None and self.radius > cloud.radii[-1]:
            raise ValueError(
                f"radius={self.radius} exceeds the cloud's largest radius "
                f"{cloud.radii[-1]}: those neighbours are not in its table."
            )
        self.cloud = cloud
        self.cloud_point = cloud.cloud_point
        self.cloud_weight = cloud.integration_weights
        self.neighbors = cloud.neighbors
        self.neighbor_distances = cloud.neighbor_distances

    def __call__(self, features: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Integrate a field against the stored neighbourhoods."""
        return self._integrate(
            features,
            self.cloud_point,
            self.neighbors,
            self.neighbor_distances,
            self.cloud_weight,
        )


class VaryingCloudKernelLayer(_AbstractCloudKernel):
    """Kernel layer whose cloud comes with the call.

    Batching clouds needs ``max_neighbors`` and ``capacity`` declared on them.

    Args:
        in_channels: how many features each point carries,
        out_channels: how many come out,
        dim: the ambient dimension,
        **kwargs: passed to :class:`_AbstractCloudKernel`.
    """

    def __call__(self, features: NDARRAY_TYPE, cloud: PointCloudData) -> NDARRAY_TYPE:
        """Integrate a field against the neighbourhoods of a given cloud."""
        return self._integrate(
            features,
            cloud.cloud_point,
            cloud.neighbors,
            cloud.neighbor_distances,
            cloud.integration_weights,
        )


__all__ = ["CloudKernelLayer", "VaryingCloudKernelLayer"]
