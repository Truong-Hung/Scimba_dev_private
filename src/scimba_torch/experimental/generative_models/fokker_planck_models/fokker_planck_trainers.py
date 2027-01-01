from scimba_torch.numerical_solvers.abstract_projector import (
    AbstractNonlinearProjector,
)
from .abstract_fokker_planck_based_models import (
    FlowMatching_FiniteDimension,
    DiffusionModel_FiniteDimension,
)


class FlowMatching_FiniteDimension_Trainer(AbstractNonlinearProjector):
    def __init__(
        self,
        model: FlowMatching_FiniteDimension,
        full_data: tuple,
        **kwargs,
    ):
        """Initializes the nonlinear projector with the approximation space, rhs function, and options.

        Args:
            space (AbstractApproxSpace): The approximation space where the projection will take place.
            rhs (Callable): The function representing the right-hand side of the problem.
            **kwargs: Additional parameters, such as the type of projection, losses, and optimizers.
        """
        super().__init__(space=model, rhs=None, **kwargs)
        self.full_data = full_data

        ### loss assembly as for pinns with name etc

    def get_dof(self, flag_scope: str = "all", flag_format: str = "list"):
        return self.space.get_dof(flag_scope, flag_format)

    def sample_all_vars(self, **kwargs) -> tuple:
        """TDOOO probaly batch of daata."""

    def assembly_post_sampling(self, data: tuple, **kwargs):
        """TO DOO assembly of left and right part."""

    def assembly(self, **kwargs):
        data = self.sample_all_vars(**kwargs)
        return self.assembly_post_sampling(data, **kwargs)


class StochasticInterpolant_FiniteDimension_Trainer(AbstractNonlinearProjector):
    def __init__(
        self,
        model: FlowMatching_FiniteDimension,
        full_data: tuple,
        **kwargs,
    ):
        """Initializes the nonlinear projector with the approximation space, rhs function, and options.

        Args:
            space (AbstractApproxSpace): The approximation space where the projection will take place.
            rhs (Callable): The function representing the right-hand side of the problem.
            **kwargs: Additional parameters, such as the type of projection, losses, and optimizers.
        """
        super().__init__(space=model, rhs=None, **kwargs)
        self.full_data = full_data

    def get_dof(self, flag_scope: str = "all", flag_format: str = "list"):
        return self.space.get_dof(flag_scope, flag_format)

    def sample_all_vars(self, **kwargs) -> tuple:
        """TDOOO."""

    def assembly_post_sampling(self, data: tuple, **kwargs):
        """TO DOO."""

    def assembly(self, **kwargs):
        data = self.sample_all_vars(**kwargs)
        return self.assembly_post_sampling(data, **kwargs)


class DiffusionModel_FiniteDimension_Trainer(AbstractNonlinearProjector):
    def __init__(
        self,
        model: DiffusionModel_FiniteDimension,
        full_data: tuple,
        **kwargs,
    ):
        """Initializes the nonlinear projector with the approximation space, rhs function, and options.

        Args:
            space (AbstractApproxSpace): The approximation space where the projection will take place.
            rhs (Callable): The function representing the right-hand side of the problem.
            **kwargs: Additional parameters, such as the type of projection, losses, and optimizers.
        """
        super().__init__(space=model, rhs=None, **kwargs)
        self.full_data = full_data

    def get_dof(self, flag_scope: str = "all", flag_format: str = "list"):
        return self.space.get_dof(flag_scope, flag_format)

    def sample_all_vars(self, **kwargs) -> tuple:
        """TDOOO."""

    def assembly_post_sampling(self, data: tuple, **kwargs):
        """TO DOO."""

    def assembly(self, **kwargs):
        data = self.sample_all_vars(**kwargs)
        return self.assembly_post_sampling(data, **kwargs)
