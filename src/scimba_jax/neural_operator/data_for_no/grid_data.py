"""Structured-grid data for neural operators."""

from __future__ import annotations

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class _BoundsKeyed:
    """A domain in the ``aux_data``, equal to another of the same type and bounds.

    A domain compares by identity: two grids built alike had two treedefs.

    Args:
        domain: The domain.
    """

    __slots__ = ("domain", "_key")

    def __init__(self, domain: HypercubeND):
        self.domain = domain
        bounds = np.asarray(domain.bounds, dtype=float)
        self._key = (type(domain), bounds.shape, bounds.tobytes())

    def __eq__(self, other: object) -> bool:
        """Same domain type and bounds."""
        return isinstance(other, _BoundsKeyed) and self._key == other._key

    def __hash__(self) -> int:
        """Hash of the type and the bounds."""
        return hash(self._key)


class GridData(ScimbaPytree):
    """Coordinates and spacings of a tensor-product grid.

    Two grids built alike (same domain type and bounds, same refinement) share
    one treedef, hence one compiled program.
    """

    dim: int = 1
    grid_refinement: tuple[int, ...] = ()

    grid_size: scimba.xp.ndarray = scimba.xp.empty((0,))
    grid: scimba.xp.ndarray = scimba.xp.empty((0, 0))

    def __init__(self, dim: int, domain: HypercubeND, grid_refinement):
        refinement = tuple(int(n) for n in grid_refinement)
        bounds = np.asarray(domain.bounds, dtype=float)
        if len(refinement) != dim or bounds.shape != (dim, 2):
            raise ValueError(
                f"grid_refinement and domain bounds must describe {dim} dimensions."
            )
        if any(n < 2 for n in refinement):
            raise ValueError("Every grid direction needs at least two points.")
        self.dim = int(dim)
        self._domain = _BoundsKeyed(domain)
        self.grid_refinement = refinement
        axes = [scimba.xp.linspace(a, b, n) for n, (a, b) in zip(refinement, bounds)]
        self.grid_size = scimba.xp.asarray(
            [(b - a) / (n - 1) for n, (a, b) in zip(refinement, bounds)]
        )
        self.grid = scimba.xp.stack(scimba.xp.meshgrid(*axes, indexing="ij"), axis=-1)

    @property
    def domain(self) -> HypercubeND:
        """The grid's domain."""
        return self._domain.domain
