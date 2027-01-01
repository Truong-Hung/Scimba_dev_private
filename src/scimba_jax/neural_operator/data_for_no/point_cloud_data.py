"""Compact radius-neighbour data for meshless neural operators."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

import scimba
from scimba_jax.nonlinear_approximation.integration.monte_carlo import DomainSampler
from scimba_jax.utils.scimba_pytree import ScimbaPytree, dynamic


class PointCloudData(ScimbaPytree):
    r"""A sampled point cloud plus a multi-radius neighbour graph of fixed shape.

    ``neighbors`` is ``(cloud_size, max_neighbors)``, padded with ``-1`` (and
    ``inf`` in ``neighbor_distances``); ``counts[i, r]`` counts neighbours
    within ``radii[r]``. ``capacity`` pads the points with zero-weight rows.
    """

    dim: int = 1
    sampler: DomainSampler
    cloud_size: int = 0
    radii: tuple[float, ...] = ()
    max_neighbors: int | None = None

    cloud_point: scimba.xp.ndarray = dynamic(scimba.xp.empty((0, 0)))
    valid_point: scimba.xp.ndarray = scimba.xp.empty((0,), dtype=bool)
    density: scimba.xp.ndarray = scimba.xp.empty((0,))
    integration_weights: scimba.xp.ndarray = scimba.xp.empty((0,))
    neighbors: scimba.xp.ndarray = scimba.xp.empty((0, 0), dtype=scimba.xp.int32)
    neighbor_distances: scimba.xp.ndarray = scimba.xp.empty((0, 0))
    counts: scimba.xp.ndarray = scimba.xp.empty((0, 0), dtype=scimba.xp.int32)

    def __init__(
        self,
        dim: int,
        sampler: DomainSampler,
        cloud_size: int,
        radii: scimba.xp.ndarray | np.ndarray | list[float] | tuple[float, ...],
        key=None,
        density=None,
        integration_weights: scimba.xp.ndarray | np.ndarray | None = None,
        max_neighbors: int | None = None,
        capacity: int | None = None,
    ):
        radii = np.asarray(radii, dtype=float).reshape(-1)
        if cloud_size < 1:
            raise ValueError(f"cloud_size must be positive, got {cloud_size}.")
        if not len(radii) or np.any(radii <= 0) or np.any(np.diff(radii) < 0):
            raise ValueError(
                "radii must be a non-empty, sorted array of positive values."
            )
        self.dim = int(dim)
        self.sampler = sampler
        self.cloud_size = int(cloud_size)
        self.radii = tuple(float(r) for r in radii)
        self.max_neighbors = None if max_neighbors is None else int(max_neighbors)

        key = scimba.random.key(0) if key is None else key

        _, sampled = sampler.sample(key, self.cloud_size)
        if sampled.shape != (self.cloud_size, self.dim):
            raise ValueError(
                "sampler returned points with shape "
                f"{sampled.shape}, expected ({self.cloud_size}, {self.dim})."
            )
        self._store_points(sampled, capacity)
        self.density = self._evaluate_density(density)
        self.integration_weights = self._integration_weights(integration_weights)
        self.refresh_neighbors()

    def _store_points(self, points: scimba.xp.ndarray, capacity: int | None) -> None:
        """Keep the points, padded to ``capacity`` when one is declared."""
        count = int(points.shape[0])
        size = count if capacity is None else int(capacity)
        if size < count:
            raise ValueError(
                f"capacity={size} is too small for a cloud of {count} points."
            )
        self.cloud_size = size
        if size == count:
            self.cloud_point = points
            self.valid_point = scimba.xp.ones((size,), dtype=bool)
            return
        # Padded rows sit on an existing point; their zero weight removes them.
        filler = scimba.xp.broadcast_to(points[:1], (size - count, self.dim))
        self.cloud_point = scimba.xp.concatenate([points, filler], axis=0)
        self.valid_point = scimba.xp.arange(size) < count

    @classmethod
    def from_points(
        cls,
        points: scimba.xp.ndarray | np.ndarray,
        radii: scimba.xp.ndarray | np.ndarray | list[float] | tuple[float, ...],
        density=None,
        integration_weights: scimba.xp.ndarray | np.ndarray | None = None,
        max_neighbors: int | None = None,
        capacity: int | None = None,
    ) -> "PointCloudData":
        """Build neighbour data from supplied points, without sampling.

        Args:
            points: Coordinates with shape ``(n_points, dim)``.
            radii: Sorted positive physical radii for the neighbour graphs.
            density: Sampling density ``rho`` (array or callable); default
                weights are ``1 / (n_points * rho)``.
            integration_weights: Direct quadrature weights.
            max_neighbors: The neighbour table's width; ``None`` fits this cloud.
            capacity: The stored number of points; ``None`` keeps them all.

        Returns:
            The point cloud data.

        Raises:
            ValueError: the points are not a non-empty ``(n, dim)`` array, or
                the radii are not sorted and positive.
        """
        array = scimba.xp.asarray(points)
        if array.ndim != 2 or not array.shape[0]:
            raise ValueError("points must have shape (n_points > 0, dim).")
        radii_array = np.asarray(radii, dtype=float).reshape(-1)
        if (
            not len(radii_array)
            or np.any(radii_array <= 0)
            or np.any(np.diff(radii_array) < 0)
        ):
            raise ValueError(
                "radii must be a non-empty, sorted array of positive values."
            )

        result = cls.__new__(cls)
        result.dim = int(array.shape[1])
        result.sampler = None
        result.cloud_size = int(array.shape[0])
        result.radii = tuple(float(radius) for radius in radii_array)
        result.max_neighbors = None if max_neighbors is None else int(max_neighbors)
        result._store_points(array, capacity)
        result.density = result._evaluate_density(density)
        result.integration_weights = result._integration_weights(integration_weights)
        result.refresh_neighbors()
        return result

    def _evaluate_density(self, density) -> scimba.xp.ndarray:
        """Evaluate and validate a positive sampling density at cloud points."""
        if density is None:
            values = scimba.xp.ones((self.cloud_size,), dtype=self.cloud_point.dtype)
        elif callable(density):
            values = scimba.xp.asarray(density(self.cloud_point))
        else:
            values = scimba.xp.asarray(density)
        if values.shape == (self.cloud_size, 1):
            values = values[:, 0]
        n_valid = int(scimba.xp.sum(self.valid_point))
        if values.shape == (n_valid,) and n_valid < self.cloud_size:
            # Padded rows take the first point's (unused) positive value.
            values = scimba.xp.concatenate(
                [values, scimba.xp.full((self.cloud_size - n_valid,), values[0])]
            )
        if values.shape != (self.cloud_size,):
            raise ValueError(
                "density must evaluate to shape "
                f"({self.cloud_size},), got {values.shape}."
            )
        if np.any(np.asarray(values) <= 0):
            raise ValueError("density must be strictly positive at every point.")
        return values.astype(self.cloud_point.dtype)

    def _integration_weights(self, integration_weights) -> scimba.xp.ndarray:
        """Direct quadrature weights, or importance weights from the density."""
        n_valid = int(scimba.xp.sum(self.valid_point))
        if integration_weights is None:
            return scimba.xp.where(
                self.valid_point, 1.0 / (n_valid * self.density), 0.0
            )
        weights = scimba.xp.asarray(integration_weights, dtype=self.cloud_point.dtype)
        if weights.shape == (n_valid,) and n_valid < self.cloud_size:
            weights = scimba.xp.concatenate(
                [weights, scimba.xp.zeros((self.cloud_size - n_valid,), weights.dtype)]
            )
        if weights.shape != (self.cloud_size,):
            raise ValueError(
                "integration_weights must have shape "
                f"({self.cloud_size},), got {weights.shape}."
            )
        weights = scimba.xp.where(self.valid_point, weights, 0.0)
        if np.any(np.asarray(weights) < 0) or not float(scimba.xp.sum(weights)) > 0:
            raise ValueError(
                "integration_weights must be non-negative with positive sum."
            )
        return weights

    def integrate(self, values: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Integrate point values with the stored importance/quadrature weights."""
        if values.shape[0] != self.cloud_size:
            raise ValueError(
                f"values has {values.shape[0]} points, expected {self.cloud_size}."
            )
        weights = self.integration_weights.reshape(
            (self.cloud_size,) + (1,) * (values.ndim - 1)
        )
        return scimba.xp.sum(weights * values, axis=0)

    def sampling_density(self) -> scimba.xp.ndarray:
        """Return the supplied/evaluated sampling density at cloud points."""
        return self.density

    def _build_neighbors(self, radii=None):
        """Neighbours within ``radii[-1]``, laid out as a padded rectangle."""
        radii = np.asarray(self.radii if radii is None else radii, dtype=float)
        points = np.asarray(scimba.device_get(self.cloud_point))
        # Search the real points only (padded rows would be neighbours at 0).
        real = np.nonzero(np.asarray(scimba.device_get(self.valid_point)))[0]
        pairs = cKDTree(points[real]).query_pairs(
            float(radii[-1]), output_type="ndarray"
        )
        if len(pairs):
            pairs = real[pairs]
            directed = np.concatenate((pairs, pairs[:, ::-1]), axis=0)
            delta = points[directed[:, 0]] - points[directed[:, 1]]
            distances = np.linalg.norm(delta, axis=1)
            order = np.lexsort((distances, directed[:, 1], directed[:, 0]))
            senders, receivers, distances = (
                directed[order, 0],
                directed[order, 1],
                distances[order],
            )
        else:
            senders = receivers = np.empty((0,), dtype=np.int32)
            distances = np.empty((0,), dtype=points.dtype)

        degree = np.bincount(senders, minlength=self.cloud_size)
        needed = int(degree.max()) if self.cloud_size else 0
        width = needed if self.max_neighbors is None else int(self.max_neighbors)
        if needed > width:
            raise ValueError(
                f"max_neighbors={width} is too small: a point of this cloud has "
                f"{needed} neighbours within radius {float(radii[-1])}."
            )

        # `senders` is sorted: an edge's slot is its rank minus its row start.
        row_start = np.repeat(np.cumsum(degree) - degree, degree)
        slot = np.arange(len(senders)) - row_start
        neighbors = np.full((self.cloud_size, width), -1, dtype=np.int32)
        neighbor_distances = np.full((self.cloud_size, width), np.inf, points.dtype)
        neighbors[senders, slot] = receivers
        neighbor_distances[senders, slot] = distances

        counts = np.empty((self.cloud_size, len(radii)), dtype=np.int32)
        for index, radius in enumerate(radii):
            counts[:, index] = np.bincount(
                senders[distances <= radius], minlength=self.cloud_size
            )
        return (
            scimba.xp.asarray(neighbors, dtype=scimba.xp.int32),
            scimba.xp.asarray(neighbor_distances, dtype=self.cloud_point.dtype),
            scimba.xp.asarray(counts, dtype=scimba.xp.int32),
        )

    def refresh_neighbors(self):
        """Rebuild the topology (eager, not differentiable) after moving points.

        Returns:
            ``self``, so the call can be chained.
        """
        (
            self.neighbors,
            self.neighbor_distances,
            self.counts,
        ) = self._build_neighbors()
        return self

    # ── The packed (CSR) view, rebuilt on demand (properties, never leaves) ──

    @property
    def valid_neighbors(self) -> scimba.xp.ndarray:
        """Which slots of :attr:`neighbors` hold a real neighbour.

        Returns:
            ``(cloud_size, max_neighbors)`` of booleans.
        """
        return self.neighbors >= 0

    @property
    def degree(self) -> scimba.xp.ndarray:
        """How many neighbours each point actually has.

        Returns:
            ``(cloud_size,)``.
        """
        return scimba.xp.sum(self.valid_neighbors, axis=1).astype(scimba.xp.int32)

    @property
    def neighbor_offsets(self) -> scimba.xp.ndarray:
        """Where each point's neighbours begin in the packed view.

        Returns:
            ``(cloud_size + 1,)``.
        """
        degree = np.asarray(scimba.device_get(self.degree))
        return scimba.xp.asarray(
            np.concatenate(([0], np.cumsum(degree))).astype(np.int32),
            dtype=scimba.xp.int32,
        )

    @property
    def senders(self) -> scimba.xp.ndarray:
        """The packed edge list's sender for every edge.

        Returns:
            ``(n_edges,)``.
        """
        valid = np.asarray(scimba.device_get(self.valid_neighbors))
        return scimba.xp.asarray(
            np.nonzero(valid)[0].astype(np.int32), dtype=scimba.xp.int32
        )

    @property
    def receivers(self) -> scimba.xp.ndarray:
        """The packed edge list's receiver for every edge.

        Returns:
            ``(n_edges,)``.
        """
        neighbors = np.asarray(scimba.device_get(self.neighbors))
        return scimba.xp.asarray(
            neighbors[neighbors >= 0].astype(np.int32), dtype=scimba.xp.int32
        )

    @property
    def distances(self) -> scimba.xp.ndarray:
        """The distance carried by every edge of the packed view.

        Returns:
            ``(n_edges,)``.
        """
        valid = np.asarray(scimba.device_get(self.valid_neighbors))
        packed = np.asarray(scimba.device_get(self.neighbor_distances))[valid]
        return scimba.xp.asarray(packed, dtype=self.cloud_point.dtype)

    @property
    def n_edges(self) -> int:
        """Number of directed radius-neighbour edges.

        Returns:
            The edge count, padding excluded.
        """
        return int(scimba.xp.sum(self.valid_neighbors))
