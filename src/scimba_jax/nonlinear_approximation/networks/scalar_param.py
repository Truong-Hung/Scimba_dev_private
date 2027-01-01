"""A single dynamic scalar parameter, usable as a network in ApproximationSpace."""

import scimba
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class ScalarParam(ScimbaModule):
    """Single trainable scalar that ignores its input.

    An extra variable of an ``ApproximationSpace`` for a physical parameter to
    identify from data (inverse problem): ``vars[1]`` in the residual.

    Args:
        init: the initial value.
    """

    value = trainable(True)

    def __init__(self, init: float = 1.0):
        self.value = scimba.xp.array([init])

    def __call__(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the model at input features."""
        return self.value

    def ndof(self) -> int:
        """Get the number of degrees of freedom.

        Returns:
            The number of degrees of freedom.
        """
        return 1
