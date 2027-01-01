"""Post-processing operations applied to variables (pytrees for JAX).

Defines the abstract :class:`GeneralPostProcessing` base and the local,
per-cell :class:`LocalPostProcessing` pytree.
"""

from abc import abstractmethod
from typing import Callable, Union

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class GeneralPostProcessing(ScimbaPytree):
    """Base class for post-processing operations applied to variables."""

    linear: bool
    local: bool
    input_dim: int
    output_dim: int

    @abstractmethod
    def apply_(self, w: scimba.xp.array, x: scimba.xp.array) -> scimba.xp.array:
        """Apply the post-processing operation.

        Args:
            w: Quadrature weights.
            x: Variable values.

        Returns:
            The post-processed values.
        """
        pass


class LocalPostProcessing(GeneralPostProcessing):
    """Local post-processing applied independently on each cell.

    Args:
        input_dim: Dimension of the input values.
        output_dim: Dimension of the post-processed values.
        op: Mapping applied to the values, either a callable or a pytree
            model.
        linear: Whether the mapping is linear.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        op: Union[Callable, ScimbaPytree],
        linear: bool = True,
    ):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = linear
        self.local = True
        self.op = op

    def apply_(self, w: scimba.xp.array, x: scimba.xp.array) -> scimba.xp.array:
        """Apply the local post-processing operation.

        Args:
            w: Quadrature weights.
            x: Variable values.

        Returns:
            The post-processed values.
        """
        return self.op(x, w)
