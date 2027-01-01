"""DeepONet (Lu et al., arXiv 1910.03193)."""

from abc import ABC, abstractmethod

import scimba
from scimba_jax.neural_operator.physic_no.abstract_physic_no import (
    AbstractPhysicNO,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import NDARRAY_TYPE
from scimba_jax.utils.scimba_pytree import dynamic


class AbstractDeepONet(AbstractPhysicNO, ABC):
    """DeepONet: MLP encoder of the pre-encoded model, MLP decoder of ``(beta, x)``.

    Args:
        in_size: The input size.
        model_size: The output size.
        encoder_size: The output size of the encoder.
        encoder_hidden_sizes: The hidden sizes of the encoder.
        decoder_hidden_sizes: The hidden sizes of the decoder.
        model_type: The variables involved, e.g. "x".
        type_model: "scalar", "vect", "field" or "matrix".
        activation: The activation function.
    """

    encoder_size: int
    encoder_mlp: MLP = dynamic()
    decoder_mlp: MLP = dynamic()

    def __init__(
        self,
        in_size: int = 1,
        model_size: int = 1,
        encoder_size: int = 5,
        encoder_hidden_sizes: list[int] = [40, 40, 40],
        decoder_hidden_sizes: list[int] = [40, 40],
        model_type: str = "x",
        type_model: str = "scalar",
        activation: str = "tanh",
    ):
        super().__init__(
            model_type=model_type, model_size=model_size, type_model=type_model
        )
        self.encoder_size = encoder_size
        self.encoder_mlp = MLP(
            in_size=self.pre_encoder_size(),
            out_size=self.encoder_size,
            hidden_sizes=encoder_hidden_sizes,
            activation=activation,
        )
        self.decoder_mlp = MLP(
            in_size=self.encoder_size + in_size,
            out_size=model_size,
            hidden_sizes=decoder_hidden_sizes,
            activation=activation,
        )

    @abstractmethod
    def pre_encoder_size(self) -> int:
        """Size of pre-encoded physical model.

        Returns:
            the size of pre-encoded physical model.
        """

    @abstractmethod
    def pre_encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """Pre-encode a given physical model.

        Args:
            physical_model: the physical model.

        Returns:
            the pre-encoded physical model.
        """

    def ndof(self) -> int:
        """Get number of degrees of freedom, i.e. parameters of self.

        Returns:
            the nb of parameters of the NO.
        """
        return self.encoder_mlp.ndof() + self.decoder_mlp.ndof()

    def alpha_shape(self) -> tuple[int, ...]:
        """Get size of output of encoder.

        Returns:
            the shape of the output of the encoder.
        """
        return (self.encoder_size,)

    def beta_shape(self) -> tuple[int, ...]:
        """Get size of output of propagator.

        Returns:
            the shape of the output of the propagator.
        """
        return self.alpha_shape()

    def encoder(self, physical_model: AbstractPhysicalModel) -> NDARRAY_TYPE:
        """Encode a data for a given physical model.

        Args:
            physical_model: the physical model.

        Returns:
            the encoded solution.
        """
        vals = self.pre_encoder(physical_model)
        return self.encoder_mlp(vals)

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Propagate an encoded solution.

        Args:
            alpha: the encoded solution,

        Returns:
            the propagated solution beta.
        """
        return alpha

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Decode an encoded solution at given argument.

        Args:
            beta: the encoded solution,
            *args: the input features.

        Returns:
            the solution evaluated at args.
        """
        x = args[0]
        return self.decoder_mlp(scimba.xp.concatenate((beta, x), axis=0))
