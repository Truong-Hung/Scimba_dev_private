r"""Kernel-integral layers between an irregular point cloud and a regular grid.

``v(x) ~= sum_i kappa(x, y_i) v(y_i) mu(y_i)`` over a ball (GINO, arXiv
2309.00583, eq. 7), cloud to grid (encoder) or grid to cloud (decoder), with a
fixed-size stencil read from the grid.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

import scimba
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

#: The encoder's direction: the cloud is the support, the grid is the query.
TO_GRID = "to_grid"
#: The decoder's direction: the grid is the support, the cloud is the query.
TO_CLOUD = "to_cloud"


class _AbstractCloudGridKernel(ScimbaPytree):
    """The kernel integral itself; subclasses say where the cloud comes from.

    Args:
        grid_data: the latent grid, fixed for the life of the layer,
        radius: the ball's radius ``r``, in physical units,
        in_channels: input features per support point; ``0`` means geometry
            only (no ``v(y)``),
        out_channels: how many features come out at each query point,
        direction: :data:`TO_GRID` (encoder) or :data:`TO_CLOUD` (decoder),
        key: a random state for the kernel network's initialisation,
        hidden_sizes: the kernel MLP's hidden widths,
        activation: its nonlinearity,
        embedding: input embedding of the kernel MLP (``"fourier"`` needs
            ``n_fourier_features`` in ``kernel_kwargs``),
        use_absolute_coordinates: also give the kernel the query point; default
            off (translation invariant),
        **kernel_kwargs: passed on to the kernel MLP.

    Raises:
        ValueError: the radius is not positive, the direction is not one of the
            two, or the grid's dimension does not match.
    """

    def __init__(
        self,
        grid_data: GridData,
        radius: float,
        in_channels: int,
        out_channels: int,
        direction: str = TO_GRID,
        key: KEY_TYPE = scimba.random.key(0),
        hidden_sizes: Sequence[int] = (32,),
        activation: str = "gelu",
        embedding: str | None = None,
        use_absolute_coordinates: bool = False,
        **kernel_kwargs,
    ):
        if radius <= 0.0:
            raise ValueError(f"radius must be positive, got {radius}.")
        if direction not in (TO_GRID, TO_CLOUD):
            raise ValueError(
                f"direction must be {TO_GRID!r} or {TO_CLOUD!r}, got {direction!r}."
            )

        dim = int(grid_data.dim)
        shape = tuple(int(n) for n in grid_data.grid_refinement)

        self.grid_data = grid_data
        self.dim = dim
        self.shape = shape
        self.n_nodes = int(np.prod(shape))
        self.radius = float(radius)
        self.direction = direction
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.use_absolute_coordinates = bool(use_absolute_coordinates)

        # ── The stencil: 2 ceil(r / dx) + 1 nodes per axis, fixed by the grid ──
        bounds = np.asarray(grid_data.domain.bounds, dtype=float)
        step = np.array([(b - a) / (n - 1) for n, (a, b) in zip(shape, bounds)])
        half = np.maximum(np.ceil(radius / step).astype(int), 0)
        axes = [np.arange(-h, h + 1) for h in half]
        offsets = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)
        self.n_neighbors = int(offsets.shape[0])
        # scimba.xp: read by traced arithmetic (numpy would be HLO constants).
        self.offsets = scimba.xp.asarray(offsets, dtype=scimba.xp.int32)
        strides = np.ones(dim, dtype=np.int64)
        for axis in range(dim - 2, -1, -1):
            strides[axis] = strides[axis + 1] * shape[axis + 1]
        self.strides = scimba.xp.asarray(strides, dtype=scimba.xp.int32)

        # ── The kernel ───────────────────────────────────────────────────────
        # An (out, in) matrix per pair; a vector when in_channels = 0.
        kernel_in = dim * (2 if use_absolute_coordinates else 1)
        kernel_out = out_channels * max(self.in_channels, 1)
        self.kernel_net = MLP(
            in_size=kernel_in,
            out_size=kernel_out,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            key=key,
            embedding=embedding,
            **kernel_kwargs,
        )

    # ── Geometry ─────────────────────────────────────────────────────────────

    def _stencil(
        self, points: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
        """Which grid nodes each cloud point interacts with, at fixed size."""
        origin = scimba.xp.asarray(self.grid_data.domain.bounds)[:, 0]
        step = self.grid_data.grid_size
        counts = scimba.xp.asarray(self.shape, dtype=scimba.xp.int32)

        home = scimba.xp.round((points - origin) / step).astype(scimba.xp.int32)
        index = home[:, None, :] + self.offsets[None, :, :]
        on_grid = scimba.xp.all((index >= 0) & (index < counts), axis=-1)

        safe = scimba.xp.clip(index, 0, counts - 1)
        nodes = origin + safe * step
        delta = nodes - points[:, None, :]
        in_ball = scimba.xp.sum(delta * delta, axis=-1) <= self.radius**2

        weight = (on_grid & in_ball).astype(points.dtype)
        return scimba.xp.sum(safe * self.strides, axis=-1), delta, weight

    def _kernel_values(self, delta: NDARRAY_TYPE, points: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``kappa`` on every (cloud point, stencil slot) pair, on one flat axis."""
        n_cloud = delta.shape[0]
        inputs = delta.reshape(-1, self.dim)
        if self.use_absolute_coordinates:
            base = scimba.xp.broadcast_to(points[:, None, :], delta.shape)
            inputs = scimba.xp.concatenate(
                [inputs, base.reshape(-1, self.dim)], axis=-1
            )
        values = scimba.vmap(self.kernel_net)(inputs)
        return values.reshape(
            n_cloud, self.n_neighbors, self.out_channels, max(self.in_channels, 1)
        )

    # ── The integral ─────────────────────────────────────────────────────────

    def _combine(
        self,
        features: NDARRAY_TYPE | None,
        index: NDARRAY_TYPE,
        delta: NDARRAY_TYPE,
        weight: NDARRAY_TYPE,
        points: NDARRAY_TYPE,
        cloud_weight: NDARRAY_TYPE,
    ) -> NDARRAY_TYPE:
        """The Riemann sum of equation (7), in whichever direction was asked."""
        if (features is None) != (self.in_channels == 0):
            raise ValueError(
                f"in_channels is {self.in_channels}, so features must "
                f"{'not ' if self.in_channels == 0 else ''}be given."
            )

        kernel = self._kernel_values(delta, points)

        if self.direction == TO_GRID:
            # mu is the cloud's quadrature weight.
            if features is None:
                contribution = kernel[..., 0]
            else:
                contribution = scimba.xp.einsum("psoi,pi->pso", kernel, features)
            scaled = contribution * (weight * cloud_weight[:, None])[..., None]
            # Scatter-add from the cloud (fixed size).
            grid = scimba.xp.zeros(
                (self.n_nodes, self.out_channels), dtype=scaled.dtype
            )
            grid = scimba.at(grid)[index.reshape(-1)].add(
                scaled.reshape(-1, self.out_channels)
            )
            return grid.reshape(*self.shape, self.out_channels)

        # TO_CLOUD: mu is the grid's cell volume.
        cell_volume = scimba.xp.prod(self.grid_data.grid_size)
        if features is None:
            contribution = kernel[..., 0]
        else:
            values = features.reshape(self.n_nodes, self.in_channels)[index]
            contribution = scimba.xp.einsum("psoi,psi->pso", kernel, values)
        return scimba.xp.sum(contribution * weight[..., None], axis=1) * cell_volume

    def ndof(self) -> int:
        """The number of trainable degrees of freedom (the kernel's weights).

        Returns:
            The kernel network's parameter count.
        """
        return self.kernel_net.ndof()


class CloudGridKernelLayer(_AbstractCloudGridKernel):
    """Cloud-grid layer that owns its cloud; the stencil is precomputed and frozen.

    Args:
        cloud: the point cloud (positions and weights ``mu``; its neighbour
            graph is unused),
        grid_data: the latent grid,
        radius: the ball's radius,
        in_channels: how many features the support carries; ``0`` for the
            paper's geometry-only encoder,
        out_channels: how many features come out,
        direction: :data:`TO_GRID` or :data:`TO_CLOUD`,
        **kwargs: passed to :class:`_AbstractCloudGridKernel` (``key``,
            ``hidden_sizes``, ``embedding``...).

    Raises:
        ValueError: the cloud's dimension is not the grid's.
    """

    def __init__(
        self,
        cloud: PointCloudData,
        grid_data: GridData,
        radius: float,
        in_channels: int,
        out_channels: int,
        direction: str = TO_GRID,
        **kwargs,
    ):
        super().__init__(
            grid_data, radius, in_channels, out_channels, direction, **kwargs
        )
        if int(cloud.dim) != self.dim:
            raise ValueError(
                f"the cloud is {cloud.dim}-dimensional, the grid {self.dim}."
            )
        # Kept for callers; one executable across clouds needs `max_neighbors`.
        self.cloud = cloud
        self.cloud_point = cloud.cloud_point
        self.cloud_weight = cloud.integration_weights
        index, delta, weight = self._stencil(self.cloud_point)
        self.neighbor_index = index
        self.relative_position = delta
        self.neighbor_weight = weight

    def __call__(self, features: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Carry a field between the stored cloud and the grid."""
        return self._combine(
            features,
            self.neighbor_index,
            self.relative_position,
            self.neighbor_weight,
            self.cloud_point,
            self.cloud_weight,
        )


class VaryingCloudGridKernelLayer(_AbstractCloudGridKernel):
    """Cloud-grid layer whose cloud comes with the call; the stencil is rebuilt.

    To batch geometries, pass bare positions (and ``weights=``).

    Args:
        grid_data: the latent grid, fixed for the whole class,
        radius: the ball's radius,
        in_channels: how many features the support carries; ``0`` for the
            geometry-only encoder,
        out_channels: how many features come out,
        direction: :data:`TO_GRID` or :data:`TO_CLOUD`,
        **kwargs: passed to :class:`_AbstractCloudGridKernel`.
    """

    def __call__(
        self,
        features: NDARRAY_TYPE | None,
        cloud: PointCloudData | NDARRAY_TYPE,
        weights: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Carry a field between the given cloud and the grid."""
        if isinstance(cloud, PointCloudData):
            points = cloud.cloud_point
            weights = cloud.integration_weights if weights is None else weights
        else:
            points = scimba.xp.asarray(cloud)
            if weights is None:
                weights = scimba.xp.full(points.shape[0], 1.0 / points.shape[0])

        index, delta, weight = self._stencil(points)
        return self._combine(features, index, delta, weight, points, weights)


__all__ = [
    "TO_GRID",
    "TO_CLOUD",
    "CloudGridKernelLayer",
    "VaryingCloudGridKernelLayer",
]
