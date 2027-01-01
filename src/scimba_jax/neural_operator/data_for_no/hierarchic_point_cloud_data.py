"""Spatial point-cloud hierarchies for multilevel neural operators."""

from __future__ import annotations

from typing import Sequence

import numpy as np

import scimba
from scimba_jax.neural_operator.data_for_no.hierarchic_mesh_data import (
    LevelHierarchy,
)
from scimba_jax.neural_operator.data_for_no.point_cloud_data import PointCloudData
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def _cluster_once(points: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Bisect a cloud into about ``n / 2**dim`` clusters (widest-axis medians)."""
    n_points = len(points)
    target = max(1, (n_points + 2**dim - 1) // (2**dim))
    groups = [np.arange(n_points, dtype=np.int32)]
    while len(groups) < target:
        splittable = [index for index, group in enumerate(groups) if len(group) > 1]
        if not splittable:
            break
        group_index = max(
            splittable,
            key=lambda index: (
                len(groups[index]),
                float(np.ptp(points[groups[index]], axis=0).max()),
                -index,
            ),
        )
        group = groups[group_index]
        axis = int(np.argmax(np.ptp(points[group], axis=0)))
        ordered = group[np.argsort(points[group, axis], kind="stable")]
        midpoint = len(ordered) // 2
        groups[group_index] = ordered[:midpoint]
        groups.append(ordered[midpoint:])

    parent = np.empty(n_points, dtype=np.int32)
    centroids = np.empty((len(groups), dim), dtype=points.dtype)
    for cluster, members in enumerate(groups):
        parent[members] = cluster
        centroids[cluster] = points[members].mean(axis=0)
    return centroids, parent


class HierarchicPointCloudData(LevelHierarchy, ScimbaPytree):
    """Point clouds clustered from fine to coarse, stored coarse to fine.

    Each level is a full :class:`PointCloudData` with about ``N / 2**d`` points.

    Args:
        levels: Point-cloud levels ordered coarsest to finest.
        parents: Fine-to-coarse point maps between consecutive levels.
    """

    _ITEM = "point"
    _ITEMS = "points"

    dim: int = 1
    levels: tuple[PointCloudData, ...] = ()
    parents: tuple[scimba.xp.ndarray, ...] = ()
    children: tuple[scimba.xp.ndarray, ...] = ()
    child_offsets: tuple[scimba.xp.ndarray, ...] = ()

    def __init__(
        self,
        levels: Sequence[PointCloudData],
        parents: Sequence[scimba.xp.ndarray | np.ndarray],
    ):
        if not levels:
            raise ValueError("A point-cloud hierarchy needs at least one level.")
        if len(parents) != len(levels) - 1:
            raise ValueError(
                f"{len(levels)} levels need {len(levels) - 1} parent maps, "
                f"got {len(parents)}."
            )
        dim = levels[0].dim
        if any(level.dim != dim for level in levels):
            raise ValueError("All point-cloud levels must have the same dimension.")

        checked, child_lists, offsets = [], [], []
        for transition, (parent, coarse, fine) in enumerate(
            zip(parents, levels[:-1], levels[1:], strict=True)
        ):
            indices = np.asarray(parent, dtype=np.int32)
            if indices.ndim != 1 or len(indices) != fine.cloud_size:
                raise ValueError(
                    f"parents[{transition}] must have shape ({fine.cloud_size},), "
                    f"got {indices.shape}."
                )
            if np.any(indices < 0) or np.any(indices >= coarse.cloud_size):
                raise ValueError(
                    f"parents[{transition}] contains an index outside "
                    f"[0, {coarse.cloud_size})."
                )
            if len(np.unique(indices)) != coarse.cloud_size:
                raise ValueError(
                    f"parents[{transition}] leaves at least one coarse point unmapped."
                )
            checked.append(scimba.xp.asarray(indices, dtype=scimba.xp.int32))
            child_lists.append(
                scimba.xp.asarray(
                    np.argsort(indices, kind="stable"), dtype=scimba.xp.int32
                )
            )
            offsets.append(
                scimba.xp.asarray(
                    np.concatenate(
                        (
                            [0],
                            np.cumsum(
                                np.bincount(indices, minlength=coarse.cloud_size)
                            ),
                        )
                    ),
                    dtype=scimba.xp.int32,
                )
            )

        self.dim = dim
        self.levels = tuple(levels)
        self.parents = tuple(checked)
        self.children = tuple(child_lists)
        self.child_offsets = tuple(offsets)

    @classmethod
    def from_fine(
        cls,
        fine: PointCloudData,
        n_levels: int | None = None,
        min_points: int = 1,
    ) -> "HierarchicPointCloudData":
        """Cluster a fine cloud repeatedly and return the resulting hierarchy.

        Args:
            fine: Finest cloud, including its neighbour radii and metadata.
            n_levels: Total number of levels; ``None`` stops at ``min_points``.
            min_points: Stop once a level has at most this many points
                (ignored when ``n_levels`` is given).
        """
        if n_levels is not None and n_levels < 1:
            raise ValueError(f"n_levels must be >= 1, got {n_levels}.")
        if min_points < 1:
            raise ValueError(f"min_points must be >= 1, got {min_points}.")

        levels_fine_first = [fine]
        fine_to_coarse = []
        while n_levels is None or len(levels_fine_first) < n_levels:
            current = levels_fine_first[-1]
            if n_levels is None and current.cloud_size <= min_points:
                break
            if current.cloud_size <= 1:
                if n_levels is not None:
                    raise ValueError(
                        "Cannot create another coarser level from one point."
                    )
                break
            points = np.asarray(current.cloud_point)
            coarse_points, parent = _cluster_once(points, current.dim)
            coarse_weights = np.zeros(len(coarse_points), dtype=points.dtype)
            np.add.at(coarse_weights, parent, np.asarray(current.integration_weights))
            cluster_counts = np.bincount(parent, minlength=len(coarse_points))
            coarse_density = np.zeros(len(coarse_points), dtype=points.dtype)
            np.add.at(coarse_density, parent, np.asarray(current.density))
            coarse_density /= cluster_counts
            coarse = PointCloudData.from_points(
                coarse_points,
                current.radii,
                density=coarse_density,
                integration_weights=coarse_weights,
            )
            levels_fine_first.append(coarse)
            fine_to_coarse.append(parent)

        return cls(
            levels=tuple(reversed(levels_fine_first)),
            parents=tuple(reversed(fine_to_coarse)),
        )

    @staticmethod
    def _size(level: PointCloudData) -> int:
        return level.cloud_size
