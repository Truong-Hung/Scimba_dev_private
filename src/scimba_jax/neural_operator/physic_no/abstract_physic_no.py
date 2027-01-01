"""Scimba generic neural operators."""

from abc import ABC, abstractmethod

from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class AbstractPhysicNO(ScimbaPytree, ABC):
    """A class for neural operators.

    Args:
        model_type: The variables involved, e.g. "x".
        model_size: The output size.
        type_model: "scalar", "vect", "field" or "matrix".
    """

    model_type: str  # "x"
    model_size: int
    type_model: str  # "scalar", or "field" or "vect"

    def __init__(self, model_type: str, model_size: int, type_model: str):
        self.model_type = model_type
        self.model_size = model_size
        self.type_model = type_model

    @abstractmethod
    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """Encode a data for a given physical model.

        Args:
            physical_model: the physical model.

        Returns:
            the encoded solution alpha.
        """

    @abstractmethod
    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Propagate an encoded solution.

        Args:
            alpha: the encoded solution,

        Returns:
            the propagated solution beta.
        """

    @abstractmethod
    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Decode an encoded solution at given argument.

        Args:
            beta: the encoded solution,
            *args: the input features.

        Returns:
            the solution evaluated at args.
        """

    def __call__(
        self, physical_model: AbstractPhysicalModel, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluation for a given physical model."""
        alpha = self.encoder(physical_model)
        beta = self.propagator(alpha)
        return self.decoder(beta, *args)

    @abstractmethod
    def ndof(self) -> int:
        """Get number of degrees of freedom, i.e. parameters of self.

        Returns:
            the nb of parameters of the NO.
        """

    @abstractmethod
    def alpha_shape(self) -> tuple[int, ...]:
        """Get size of output of encoder.

        Returns:
            the shape of the output of the encoder.
        """

    @abstractmethod
    def beta_shape(self) -> tuple[int, ...]:
        """Get size of output of propagator.

        Returns:
            the shape of the output of the propagator.
        """
