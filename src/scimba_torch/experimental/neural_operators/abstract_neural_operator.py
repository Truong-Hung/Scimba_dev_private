"""Define a neural operator."""

from abc import abstractmethod

import torch
import torch.nn as nn
from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.utils.scimba_tensors import LabelTensor


class AbstractNeuralOperator(nn.Module):
    """Abstract class for a neural operator.

    Args:
        input_space: The input approximation space.
        output_space: The output approximation space.
        conditional_input_space: The conditional input approximation space.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        input_space: AbstractApproxSpace,
        output_space: AbstractApproxSpace,
        conditional_input_space: AbstractApproxSpace,
        **kwargs,
    ):
        super(AbstractNeuralOperator, self).__init__()
        self.input_space = input_space
        self.output_space = output_space
        self.conditional_input_space = conditional_input_space
        self.input_dim = (self.input_space.nb_unknown(), self.input_space.ndof())
        self.output_dim = (self.output_space.nb_unknown(), self.output_space.ndof())
        self.conditional_input_dim = (
            self.conditional_input_space.nb_unknown(),
            self.conditional_input_space.ndof(),
        )

        self.output_space_trainable = self.kwargs.get("space_trainable", False)

    @abstractmethod
    def output_to_dofs(self, output: torch.Tensor) -> torch.Tensor:
        """Convert network output to degrees of freedom in the output space.

        Args:
            output: The output tensor from the neural operator.

        Returns:
            The degrees of freedom tensor for the output space.
        """

    def forward(
        self,
        inputs_function: torch.Tensor,
        inputs_conditional: torch.Tensor,
        mu: LabelTensor,
    ) -> torch.Tensor:
        """Forward pass of the neural operator.

        Args:
            inputs_function: Input tensor for the function space.
            inputs_conditional: Input tensor for the conditional space.
            mu: Parameter tensor.

        Returns:
            The output tensor from the neural operator.

        Raises:
            NotImplementedError: If the method is not implemented in a subclass.
        """
        raise NotImplementedError("Forward pass not implemented.")

    def evaluate(
        self,
        inputs_function: torch.Tensor,
        inputs_conditional: torch.Tensor,
        x: LabelTensor,
        mu: LabelTensor,
    ) -> torch.Tensor:
        """Evaluate the neural operator at given points.

        Args:
            inputs_function: Input tensor for the function space.
            inputs_conditional: Input tensor for the conditional space.
            x: Points at which to evaluate the operator.
            mu: Parameter tensor.

        Returns:
            The evaluated tensor at points x.
        """
        outputs_function = self.forward(inputs_function, inputs_conditional)
        dofs = self.output_to_dofs(outputs_function)
        self.output_space.set_dof(dofs)
        return self.output_space.evaluate(x, mu)
