"""Abstract class for ScimBa modules."""

from abc import abstractmethod

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class ScimbaModule(ScimbaPytree):
    """Abstract class for ScimBa modules."""

    def ndof(self) -> int:
        """Get the number of degrees of freedom: the size of every array leaf.

        Returns:
            The number of degrees of freedom.
        """
        leaves = scimba.tree_util.tree_leaves(self)
        return sum(
            scimba.xp.size(leaf)
            for leaf in leaves
            if isinstance(leaf, scimba.xp.ndarray)
        )

    @abstractmethod
    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the model at input features."""
