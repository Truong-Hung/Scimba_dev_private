import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from scimba_torch.neural_nets.coordinates_based_nets.scimba_module import ScimbaModule
from torch.func import functional_call, jacrev, vmap


class AbstractFKbasedModel_FiniteDimension(ScimbaModule, ABC):
    def __init__(
        self,
        data_size: int,
        conditional_data_size: int,
        net_type: nn.Module,
        initial_distribution=None,  # achange
        **kwargs,
    ):
        super().__init__(data_size + conditional_data_size, data_size)
        self.data_size = data_size
        self.conditional_data_size = conditional_data_size
        self.initial_distribution = initial_distribution
        self.network = net_type(data_size + conditional_data_size, data_size, **kwargs)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, with_last_layer: bool = True
    ) -> torch.Tensor:
        inputs = torch.cat([x, c], dim=-1)
        return self.network(inputs, with_last_layer=with_last_layer)

    @abstractmethod
    def sample(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Sample data solving the corresponding Fokker-Planck equation.n depend of the model."""

    def set_dof(self, theta: torch.Tensor, flag_scope: str = "all") -> None:
        """Sets the degrees of freedom (DoF) for the neural network.

        Parameters
        ----------
        theta : torch.Tensor
            A vector containing the network parameters.
        """
        self.network.set_parameters(theta, flag_scope)

    def get_dof(
        self, flag_scope: str = "all", flag_format: str = "list"
    ) -> torch.Tensor:
        """Retrieves the degrees of freedom (DoF) of the neural network.

        Parameters
        ----------
        format : str, optional
            The format for returning the parameters. Options are "list" (default) or "vector".

        Returns:
        -------
        list | torch.Tensor
            The network parameters in the specified format.
        """
        return self.network.parameters(flag_scope, flag_format)

    def jacobian(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Compute the Jacobian of the network with respect to its parameters.

        Parameters
        ----------
        x : LabelTensor
            Input tensor from the spatial domain.
        mu : LabelTensor
            Input tensor from the parameter domain.

        Returns:
        -------
        torch.Tensor
            Jacobian matrix of shape `(num_samples, out_size, num_params)`.
        """
        params = {k: v.detach() for k, v in self.named_parameters()}

        def fnet(theta, x, c):
            return functional_call(
                self.forward, theta, (x.unsqueeze(0), c.unsqueeze(0))
            ).squeeze(0)

        jac = vmap(jacrev(fnet), (None, 0, 0))(params, x, c).values()
        jac_m = torch.cat(
            [j.reshape((x.shape[0], self.out_size, -1)) for j in jac],
            dim=-1,
        )
        jac_mt = jac_m.transpose(1, 2)
        return jac_mt


class StochasticInterpolant_FiniteDimension(AbstractFKbasedModel_FiniteDimension):
    pass


class FlowMatching_FiniteDimension(AbstractFKbasedModel_FiniteDimension):
    pass


class DiffusionModel_FiniteDimension(AbstractFKbasedModel_FiniteDimension):
    pass


class AbstractFKbasedModel_InifiniteDimension(ScimbaModule, ABC):
    pass
