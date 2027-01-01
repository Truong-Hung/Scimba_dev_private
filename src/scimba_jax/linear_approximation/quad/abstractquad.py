"""Abstract base class for volumic and surfacic quadrature rules on ``[0, 1]^d``."""

from abc import ABC, abstractmethod

import numpy as np

import scimba


def constant_table(table: np.ndarray) -> scimba.xp.ndarray:
    """``table`` as a concrete backend array, even when built inside a trace.

    Args:
        table: A numpy table, a pure function of the rule's parameters.

    Returns:
        The same values as a concrete array of the active backend.
    """
    with scimba.ensure_compile_time_eval():
        return scimba.xp.asarray(table)


class UnitSquareQuad(ABC):
    """Abstract class for quadrature over the d-dimensional unit hypercube [0, 1]^d.

    Attributes:
        dim: The spatial dimension of the unit hypercube.
        n_points: The number of quadrature points.
        volumic_points: Coordinates of the volumic quadrature points in [0, 1]^d.
        volumic_weights: Weights of the volumic quadrature points.
        surfacic_points: Quadrature points for the faces of the hypercube.
        surfacic_weights: Quadrature weights for the faces of the hypercube.

    Args:
        dim: The spatial dimension of the unit hypercube.
        n_points: The number of quadrature points.
    """

    dim: int
    n_points: int
    volumic_points: scimba.xp.ndarray
    volumic_weights: scimba.xp.ndarray
    surfacic_points: list[scimba.xp.ndarray] | list
    surfacic_weights: list[scimba.xp.ndarray] | list

    def __init__(self, dim: int, n_points: int):
        self.dim = dim
        self.n_points = n_points
        self.volumic_points = constant_table(np.zeros((n_points, dim)))
        self.volumic_weights = constant_table(np.zeros((n_points,)))
        self.surfacic_points = []
        self.surfacic_weights = []

    @abstractmethod
    def _make_ref_volumic_quad(
        self,
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        """Generate quadrature points and weights on the unit hypercube [0, 1]^d."""
        pass

    @abstractmethod
    def _make_ref_surfacic_quad(
        self,
    ) -> tuple[list[scimba.xp.ndarray], list[scimba.xp.ndarray]]:
        """Generate quadrature points and weights for the faces of [0, 1]^d."""
        pass
