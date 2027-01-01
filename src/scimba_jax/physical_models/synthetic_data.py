"""Synthetic measurements of a field: points on planes, noise and subsampling.

What an imaging device gives, built from a reference solution: values on a
few planes cutting the domain (MRI slices), at a regular in-plane density,
with noise, and only a part of them. The output is numpy, ready for
``CollocDataResidual(size, "x", data=(points, values))``: observations shared
by every member of a batch stay in the ``aux_data``
(:class:`~scimba_jax.physical_models.abstract_residuals.DataResidual`).

Host-side helpers: the field is evaluated once, outside any trace.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

import scimba


def plane_points(
    domain: Any,
    positions: Sequence[float],
    spacing: float,
    axis: int = 2,
    margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Regular grids on the planes ``x_axis = position``, kept inside a domain.

    Each plane carries the square grid of step ``spacing`` over the domain's
    bounds in the other two coordinates, aligned on the lower bounds; the
    points with ``sdf < -margin`` are kept.

    Args:
        domain: A 3D volumetric domain (``bounds``, ``sdf``), unmapped.
        positions: The plane coordinates along ``axis``.
        spacing: The in-plane grid step.
        axis: The axis normal to the planes.
        margin: Keep the points at least this deep inside (signed distance).

    Returns:
        ``(points, plane)``: the points ``(n, 3)`` and the index of the plane
        of each one ``(n,)``.

    Raises:
        ValueError: If the domain is not 3D or ``spacing`` is not positive.
    """
    if domain.dim != 3:
        raise ValueError(f"plane_points needs a 3D domain, got dim {domain.dim}")
    if spacing <= 0.0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    bounds = np.asarray(domain.bounds, dtype=float)
    others = [a for a in range(3) if a != axis]
    axes = [
        np.arange(bounds[a, 0], bounds[a, 1] + 0.5 * spacing, spacing) for a in others
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    points, plane = [], []
    for k, position in enumerate(positions):
        x = np.empty((grid.shape[0], 3))
        x[:, others] = grid
        x[:, axis] = float(position)
        points.append(x)
        plane.append(np.full(grid.shape[0], k, dtype=np.int64))
    points, plane = np.concatenate(points), np.concatenate(plane)
    keep = np.asarray(domain.sdf(scimba.xp.asarray(points))).reshape(-1) < -margin
    return points[keep], plane[keep]


def noisy_subset(
    points: np.ndarray,
    values: np.ndarray,
    noise: float = 0.0,
    fraction: float = 1.0,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A random part of the measurements, with Gaussian noise.

    The noise is ``noise * scale * N(0, 1)`` on every component, ``scale``
    the largest Euclidean norm of a value row (for a velocity, the peak
    speed): one level for all components, like the velocity encoding of a
    phase-contrast MRI. ``fraction`` of the points is kept, drawn without
    replacement, in each group (each plane) when ``groups`` is given.

    Args:
        points: Measurement points ``(n, d)``.
        values: Clean values ``(n, k)``.
        noise: Relative noise level (0.05 for 5 %).
        fraction: Share of the points kept, in ``(0, 1]``.
        seed: Seed of the draw (numpy).
        groups: Group of each point ``(n,)`` (``plane_points``' plane), or None.

    Returns:
        ``(points, values)`` kept, the values noisy; numpy, float64.

    Raises:
        ValueError: If ``fraction`` is not in ``(0, 1]`` or ``noise < 0``.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if noise < 0.0:
        raise ValueError(f"noise must be non-negative, got {noise}")
    points, values = np.asarray(points, float), np.asarray(values, float)
    values = values.reshape(values.shape[0], -1)
    rng = np.random.default_rng(seed)
    groups = np.zeros(points.shape[0], np.int64) if groups is None else groups
    kept = []
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        count = max(1, int(round(fraction * members.size)))
        kept.append(np.sort(rng.choice(members, size=count, replace=False)))
    kept = np.concatenate(kept)
    scale = float(np.linalg.norm(values, axis=1).max())
    noisy = values[kept] + noise * scale * rng.standard_normal(values[kept].shape)
    return points[kept], noisy
