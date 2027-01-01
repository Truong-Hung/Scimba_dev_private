from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ClassicODE(ABC):
    def __init__(self, flux: nn.Module, nb_unknowns, nb_parameters):
        super().__init__()
        self.flux = flux
        self.nb_unknowns = nb_unknowns
        self.nb_parameters = nb_parameters

    ## TOO DOO how well compute this
    def apply_flux(self, t, state, mu):
        return self.flux.forward(t, state, mu)

    @abstractmethod
    def random_init_data(self):
        pass

    @abstractmethod
    def random_params(self):
        pass

    def generate_initial_conditions(self, nb_samples):
        if self.nb_unknowns == 1:
            return torch.tensor([[self.random_init_data()] for _ in range(nb_samples)])
        else:
            return torch.tensor([self.random_init_data() for _ in range(nb_samples)])

    def generate_parameters(self, nb_samples):
        if self.nb_parameters == 1:
            return torch.tensor([[self.random_params()] for _ in range(nb_samples)])
        else:
            return torch.tensor([self.random_params() for _ in range(nb_samples)])


### TOO DOO: ExplicitSingleStepODE is a sub class of AbstractTimeModel and
### compute one explicit step of the ODE

### TOO DOO: ImplicitSingleStepODE is a sub class of AbstractTimeModel and
### compute one implicit step of the ODE with newton or picard
