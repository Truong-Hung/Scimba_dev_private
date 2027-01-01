from abc import ABC, abstractmethod

import torch


### Describe a numerical model with where we gives a transition between 2 times
### We assume that the formulation between two time can be non explicit
class AbstractTimeModel(ABC):
    def __init__(
        self,
        n_variables: int,
        n_simu: int,
    ):
        super().__init__()
        self.n_variables = n_variables
        self.simu = n_simu

    ### solve a single step of the ODE problem
    @abstractmethod
    def SingleStep(self, dt: int):
        pass

    ### push the unknowns of the model in theta
    @abstractmethod
    def get_unknowns(self, dt: int):
        pass

    ### push the unknowns from theta in the model
    @abstractmethod
    def set_unknowns(self, dt: int):
        pass

    ### compute the time observable and push in the list
    @abstractmethod
    def compute_observables(self):
        pass


class AbstractTimeIntegrator(ABC):
    def __init__(self, n_variables: int, n_simu: int, model: AbstractTimeModel):
        super().__init__()
        self.model = model
        self.theta = torch.zeros(n_simu, n_variables)
        self.time_observables = []
        self.times = []

    ## Solve one time step, store the time and compute the observables
    @abstractmethod
    def SolveTimeStep(self, dt):
        pass
