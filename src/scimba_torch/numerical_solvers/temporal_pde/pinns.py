"""Define the TemporalPinns class, which is a subclass of CollocationProjector.

It is designed to solve time-dependent partial differential equations (PDEs)
using physics-informed neural networks (PINNs).
"""

import warnings
from abc import ABC
from typing import Any

import torch
import torch.nn as nn

from scimba_torch.numerical_solvers.abstract_projector import AbstractNonlinearProjector
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
)
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    ANA_VALUES,
    ENG_VALUES,
    NG_ALGO_NAME,
    NNG_VALUES,
    SNG_VALUES,
    _check_and_format_weight_argument,
)
from scimba_torch.numerical_solvers.pinn_preconditioners import (
    AnagramPreconditioner,
    EnergyNaturalGradientPreconditioner,
    NystromNaturalGradientPreconditioner,
    SketchyNaturalGradientPreconditioner,
)
from scimba_torch.numerical_solvers.preconditioner_pinns import (
    MatrixPreconditionerPinn,
)
from scimba_torch.optimizers.losses import DataLoss, GenericLosses
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import TemporalPDE
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


class TemporalPinns(CollocationProjector):
    """A class to solve time-dependent PDEs using Physics-Informed Neural Networks.

    Args:
        pde: The time-dependent PDE to be solved
        bc_type: The type of boundary condition to be applied ("strong" or "weak").
            (default: "strong")
        ic_type: The type of initial condition to be applied ("strong" or "weak").
            (default: "strong")
        **kwargs: Additional keyword arguments for customization.

    Raises:
        ValueError: when the lengths of in_weights or bc_weights of ic_weights
            does not match residual_size or bc_residual_size or ic_residual_size
    """

    def __init__(
        self,
        pde: TemporalPDE,
        bc_type: str = "strong",
        ic_type: str = "strong",
        **kwargs,
    ):
        super().__init__(pde.space, pde.rhs, **kwargs)
        self.pde = pde
        self.bc_type = bc_type
        self.ic_type = ic_type
        self.space = pde.space

        self.one_loss_by_equation = kwargs.get("one_loss_by_equation", False)

        # in/bc balance
        self.in_weight = kwargs.get("in_weight", 1.0)
        self.bc_weight = kwargs.get("bc_weight", 10.0)
        self.ic_weight = kwargs.get("ic_weight", 10.0)

        # in case of several equations/labels, balance between equations of residual
        in_weights = kwargs.get("in_weights", 1.0)
        self.in_weights = _check_and_format_weight_argument(in_weights)
        # in case of several equations/labels, balance between equations of bc
        bc_weights = kwargs.get("bc_weights", 1.0)
        self.bc_weights = _check_and_format_weight_argument(bc_weights)
        # in case of several equations/labels, balance between equations of ic
        ic_weights = kwargs.get("ic_weights", 1.0)
        self.ic_weights = _check_and_format_weight_argument(ic_weights)

        if self.one_loss_by_equation:
            if len(self.in_weights) == 1:
                self.in_weights = self.in_weights * self.pde.residual_size
            if not (len(self.in_weights) == self.pde.residual_size):
                raise ValueError("the length of in_weights must match residual_size")

            if self.bc_type == "weak":
                if len(self.bc_weights) == 1:
                    self.bc_weights = self.bc_weights * self.pde.bc_residual_size
                if not (len(self.bc_weights) == self.pde.bc_residual_size):
                    raise ValueError(
                        "the length of bc_weights must match bc_residual_size"
                    )

            if self.ic_type == "weak":
                if len(self.ic_weights) == 1:
                    self.ic_weights = self.ic_weights * self.pde.ic_residual_size
                if not (len(self.ic_weights) == self.pde.ic_residual_size):
                    raise ValueError(
                        "the length of ic_weights must match ic_residual_size"
                    )

        self.in_weights = [self.in_weight * w for w in self.in_weights]
        self.bc_weights = [self.bc_weight * w for w in self.bc_weights]
        self.ic_weights = [self.ic_weight * w for w in self.ic_weights]

        if not self.one_loss_by_equation:
            default_list_losses = [("residual", torch.nn.MSELoss(), self.in_weights[0])]
        else:
            default_list_losses = [
                ("res " + str(i), torch.nn.MSELoss(), self.in_weights[i])
                for i in range(0, self.pde.residual_size)
            ]

        if self.bc_type == "weak":
            if not self.one_loss_by_equation:
                default_list_losses += [("bc", torch.nn.MSELoss(), self.bc_weights[0])]
            else:
                default_list_losses += [
                    ("bc " + str(i), torch.nn.MSELoss(), self.bc_weights[i])
                    for i in range(0, self.pde.bc_residual_size)
                ]

        if self.ic_type == "weak":
            if not self.one_loss_by_equation:
                default_list_losses += [("ic", torch.nn.MSELoss(), self.ic_weights[0])]
            else:
                default_list_losses += [
                    ("ic " + str(i), torch.nn.MSELoss(), self.ic_weights[i])
                    for i in range(0, self.pde.ic_residual_size)
                ]

        self.data_losses = kwargs.get("data_losses", [])

        if not (
            isinstance(self.data_losses, list)
            and all(isinstance(dl, DataLoss) for dl in self.data_losses)
        ):
            raise ValueError("data_loss argument must be a list of DataLoss instances")

        self.dl_weights = kwargs.get("dl_weights", [1.0] * len(self.data_losses))

        if not (
            isinstance(self.dl_weights, list)
            and all(isinstance(dw, float) for dw in self.dl_weights)
            and len(self.dl_weights) == len(self.data_losses)
        ):
            raise ValueError(
                "self.dl_weights argument must be a list as many floats as data losses"
            )

        for i, dl in enumerate(self.data_losses):
            default_list_losses += [
                ("data " + str(i), dl.loss_function, self.dl_weights[i])
            ]

        default_losses = GenericLosses(default_list_losses)

        self.losses = kwargs.get("losses", default_losses)

    def get_dof(
        self, flag_scope: str = "all", flag_format: str = "list"
    ) -> torch.Tensor | list:
        """Gets the parameters of the approximation space in use.

        Args:
            flag_scope: Scope of the degrees of freedom to retrieve.
            flag_format: Format of the output, either "list" or "tensor".

        Returns:
            Degrees of freedom in the specified format.
        """
        iterator_params = self.pde.space.get_dof(flag_scope, flag_format)

        if isinstance(self.pde, nn.Module):
            dict_param_withoutspace = {
                name: param
                for name, param in self.pde.named_parameters()
                if not name.startswith("space.")
            }
            if flag_format == "list":
                iterator_params = iterator_params + list(
                    dict_param_withoutspace.values()
                )
            if flag_format == "tensor":
                iterator_params2 = torch.nn.utils.parameters_to_vector(
                    list(dict_param_withoutspace.values())
                )
                iterator_params = torch.cat((iterator_params, iterator_params2))

        return iterator_params

    def evaluate(
        self, t: torch.Tensor, x: torch.Tensor, mu: torch.Tensor
    ) -> MultiLabelTensor:
        """Evaluates the approximation at given points.

        Args:
            t: Input tensor for time coordinates.
            x: Input tensor for spatial coordinates.
            mu: Input tensor for parameters.

        Returns:
            The evaluated solution.
        """
        return self.space.evaluate(t, x, mu)

    def sample_all_vars(self, **kwargs: Any) -> dict[str, tuple[LabelTensor, ...]]:
        """Samples collocation points for the PDE, BCs, and initial conditions.

        Args:
            **kwargs: Additional keyword arguments for sampling.

        Returns:
            Dictionary of sampled tensors.
        """
        # initialize dictionary of sampled points
        txmu = {}

        # sample inner points
        n_collocation = kwargs.get("n_collocation", 1000)
        t, x, mu = self.space.integrator.sample(n_collocation)
        txmu["inner"] = (t, x, mu)

        # sample boundary points, if weak BC
        if self.bc_type == "weak":
            n_bc_collocation = kwargs.get("n_bc_collocation", 1000)
            tbc, xnbc, mubc = self.space.integrator.bc_sample(
                n_bc_collocation, index_bc=1
            )
            xbc, nbc = xnbc[0], xnbc[1]
            txmu["bc"] = (tbc, xbc, nbc, mubc)

        # sample initial points, if weak IC
        if self.ic_type == "weak":
            n_ic_collocation = kwargs.get("n_ic_collocation", 1000)
            _, xic, muic = self.space.integrator.sample(n_ic_collocation)
            txmu["ic"] = (xic, muic)

        # return all sampled points
        return txmu

    def assembly_post_sampling(self, txmu: dict, **kwargs) -> tuple:
        """Assembles the system of equations post-sampling.

        Args:
            txmu: dictionary of sampled tensors.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple containing the assembled operator and right-hand side.
        """
        # inner points: pde residual and rhs
        t, x, mu = txmu["inner"]
        w = self.space.evaluate(t, x, mu)
        L_space = self.pde.space_operator(w, t, x, mu)  # tuple
        L_time = self.pde.time_operator(w, t, x, mu)  # tuple

        if isinstance(L_space, tuple):
            assert isinstance(L_time, tuple) and len(L_space) == len(L_time), (
                "space operator and time operator must retrieve tuple of tensors of "
                "the same length"
            )
            L = tuple(L_s + L_t for L_s, L_t in zip(L_space, L_time))
        else:
            assert (
                isinstance(L_space, torch.Tensor)
                and isinstance(L_time, torch.Tensor)
                and (L_space.shape == L_time.shape)
            ), (
                "space operator and time operator must retrieve tensors of the same "
                "shape"
            )
            L = L_space + L_time

        f = self.pde.rhs(w, t, x, mu)  # tuple

        Lo = self.make_tuple(L)
        f = self.make_tuple(f)

        if self.bc_type == "weak":
            # bc points: pde bc residual and rhs
            tbc, xbc, nbc, mubc = txmu["bc"]
            w = self.space.evaluate(tbc, xbc, mubc)
            Lbc = self.pde.bc_operator(w, tbc, xbc, nbc, mubc)  # tuple
            fbc = self.pde.bc_rhs(w, tbc, xbc, nbc, mubc)  # tuple

            Lbc = self.make_tuple(Lbc)
            fbc = self.make_tuple(fbc)

            Lo = Lo + Lbc
            f = f + fbc

        if self.ic_type == "weak":
            # ic points: initial condition
            xic, muic = txmu["ic"]
            n_ic_collocation = xic.shape[0]
            tic = LabelTensor(torch.zeros((n_ic_collocation, 1)))
            w = self.space.evaluate(tic, xic, muic)
            fic = self.pde.init(xic, muic)  # tuple

            Lic = self.make_tuple(w.w)
            fic = self.make_tuple(fic)

            Lo = Lo + Lic
            f = f + fic

        for dl in self.data_losses:
            Lo += (self.space.evaluate(*(dl.args)).w,)
            f += (dl.vals,)

        return Lo, f

    def assembly(self, **kwargs: Any) -> tuple:
        """Assembles the system of equations for the PDE.

        Assembles also weak boundary conditions if needed.

        Args:
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple containing the assembled operator and right-hand side.
        """
        xmu = self.sample_all_vars(**kwargs)
        return self.assembly_post_sampling(xmu, **kwargs)


class PreconditionedTemporalPinns(ABC):
    """A class extending TemporalPinns with preconditioning.

    Args:
        **kwargs: Additional keyword arguments for customization.

    Keyword Args:
        `default_lr` (:code:`float`): The default learning rate used when
            linesearch fails. Default : 1e-2.
        `type_linesearch` (:code:`str`): The linesearch algorithm:
            either "armijo" or "logarithmic_grid". Default: "armijo"
        `data_linesearch` (:code:`dict`): optional parameters for the linesearch.
            For logarithmic grid: "m" (nb nodes in the grid),
            "interval" (min max values of the grid),
            "log_basis" the logarithmic basis.
            For armijo: "n_step_max" (the max number of steps),
            "alpha" and "beta" (the alpha and beta parameters).
    """

    def __init__(self, **kwargs: Any):
        self.default_lr: float = kwargs.get("default_lr", 1e-2)
        opt_1 = {
            "name": "sgd",
            "optimizer_args": {"lr": self.default_lr},
        }
        self.optimizer = OptimizerData(opt_1)

        self.bool_linesearch = True
        self.type_linesearch = kwargs.get("type_linesearch", "armijo")
        self.data_linesearch = kwargs.get("data_linesearch", {})
        self.data_linesearch.setdefault("M", 10)
        self.data_linesearch.setdefault("interval", [0.0, 2.0])
        self.data_linesearch.setdefault("log_basis", 2.0)
        self.data_linesearch.setdefault("n_step_max", 10)
        self.data_linesearch.setdefault("alpha", 0.01)
        self.data_linesearch.setdefault("beta", 0.5)

        self.bool_preconditioner = True
        self.nb_epoch_preconditioner_computing = 1
        self.projection_data = {"nonlinear": True, "linear": False, "nb_step": 1}


class NaturalGradientTemporalPinns(TemporalPinns, PreconditionedTemporalPinns):
    """A class extending TemporalPinns with natural gradient preconditioning.

    Args:
        pde: The time-dependent PDE to be solved.
        bc_type: Type of boundary condition ("strong" or "weak").
            Defaults to "strong".
        ic_type: Type of initial condition ("strong" or "weak").
            Defaults to "strong".
        **kwargs: Additional keyword arguments for customization.

    Keyword Args:
        `ng_algo` (:code:`str`): The algorithm for computing the natural gradient
            preconditioning matrix. Default : "ENG".

    Raises:
        ValueError: value for ng_algo keyword argument is not correct.
    """

    def __init__(
        self,
        pde: TemporalPDE,
        bc_type: str = "strong",
        ic_type: str = "strong",
        **kwargs,
    ):
        # first initialize the TemporalPinns part
        super().__init__(pde, bc_type, ic_type, **kwargs)

        # then initialize the PreconditionedTemporalPinns part
        super(AbstractNonlinearProjector, self).__init__(**kwargs)

        default_algo = "ENG"
        algo = kwargs.get(NG_ALGO_NAME, default_algo)

        # finally initialize the preconditioner
        def preconditioner_factory(classname: type):
            return classname(
                pde.space,
                pde,
                has_bc=(bc_type == "weak"),
                has_ic=(ic_type == "weak"),
                args_for_dl=[dl.args for dl in self.data_losses],
                **kwargs,
            )

        if algo in ENG_VALUES:
            self.preconditioner: MatrixPreconditionerPinn = preconditioner_factory(
                EnergyNaturalGradientPreconditioner
            )
        elif algo in ANA_VALUES:
            self.preconditioner = preconditioner_factory(AnagramPreconditioner)
        elif algo in SNG_VALUES:
            self.preconditioner = preconditioner_factory(
                SketchyNaturalGradientPreconditioner
            )
        elif algo in NNG_VALUES:
            self.preconditioner = preconditioner_factory(
                NystromNaturalGradientPreconditioner
            )
        else:
            raise ValueError(
                'value "%s" for optional argument "%s" is not accepted; '
                "possible values are: "
                '"ENG" or "EnergyNaturalGradient", '
                '"ANaGRAM", '
                '"NNG" or "NyströmNaturalGradient", '
                '"SNG" or "SketchyNaturalGradient".' % (algo, NG_ALGO_NAME)
            )


class AnagramTemporalPinns(TemporalPinns, PreconditionedTemporalPinns):
    """A class extending TemporalPinns with Anagram preconditioning.

    Args:
        pde: The time-dependent PDE to be solved.
        bc_type: Type of boundary condition ("strong" or "weak").
            Defaults to "strong".
        ic_type: Type of initial condition ("strong" or "weak").
            Defaults to "strong".
        **kwargs: Additional keyword arguments for customization.
    """

    def __init__(
        self,
        pde: TemporalPDE,
        bc_type: str = "strong",
        ic_type: str = "strong",
        **kwargs,
    ):
        warnings.warn(
            "class %s will be deprecated in future versions; "
            "please use class NaturalGradientTemporalPinns"
            'with keyword argument %s = "ANaGRAM" '
            "instead" % (self.__class__.__name__, NG_ALGO_NAME),
            FutureWarning,
        )

        # first initialize the TemporalPinns part
        super().__init__(pde, bc_type, ic_type, **kwargs)

        # then initialize the PreconditionedTemporalPinns part
        super(AbstractNonlinearProjector, self).__init__(**kwargs)

        # finally initialize the preconditioner
        self.preconditioner = AnagramPreconditioner(
            pde.space,
            pde,
            has_bc=(bc_type == "weak"),
            has_ic=(ic_type == "weak"),
            args_for_dl=[dl.args for dl in self.data_losses],
            **kwargs,
        )


class SketchyNaturalGradientTemporalPinns(TemporalPinns, PreconditionedTemporalPinns):
    """A class extending TemporalPinns with sketchy natural gradient preconditioning.

    Args:
        pde: The elliptic PDE to be solved, represented as an instance of
            StrongFormEllipticPDE or LinearOrder2PDE.
        bc_type: The type of boundary condition to be applied ("strong" or "weak").
            (default: "strong")
        ic_type: The type of initial condition to be applied ("strong" or "weak").
            (default: "strong")
        **kwargs: Additional keyword arguments for customization.
    """

    def __init__(
        self,
        pde: TemporalPDE,
        bc_type: str = "strong",
        ic_type: str = "strong",
        **kwargs,
    ):
        warnings.warn(
            "class %s will be deprecated in future versions; "
            "please use class NaturalGradientTemporalPinns"
            'with keyword argument %s = "SketchyNaturalGradient" '
            "instead" % (self.__class__.__name__, NG_ALGO_NAME),
            FutureWarning,
        )

        # first initialize the TemporalPinns part
        super().__init__(pde, bc_type, ic_type, **kwargs)

        # then initialize the PreconditionedTemporalPinns part
        super(AbstractNonlinearProjector, self).__init__(**kwargs)

        # finally initialize the preconditioner
        self.preconditioner = SketchyNaturalGradientPreconditioner(
            pde.space,
            pde,
            has_bc=(bc_type == "weak"),
            has_ic=(ic_type == "weak"),
            args_for_dl=[dl.args for dl in self.data_losses],
            **kwargs,
        )


class NystromNaturalGradientTemporalPinns(TemporalPinns, PreconditionedTemporalPinns):
    """A class extending TemporalPinns with sketchy natural gradient preconditioning.

    Args:
        pde: The elliptic PDE to be solved, represented as an instance of
            StrongFormEllipticPDE or LinearOrder2PDE.
        bc_type: The type of boundary condition to be applied ("strong" or "weak").
            (default: "strong")
        ic_type: The type of initial condition to be applied ("strong" or "weak").
            (default: "strong")
        **kwargs: Additional keyword arguments for customization.
    """

    def __init__(
        self,
        pde: TemporalPDE,
        bc_type: str = "strong",
        ic_type: str = "strong",
        **kwargs,
    ):
        warnings.warn(
            "class %s will be deprecated in future versions; "
            "please use class NaturalGradientTemporalPinns"
            'with keyword argument %s = "NyströmNaturalGradient" '
            "instead" % (self.__class__.__name__, NG_ALGO_NAME),
            FutureWarning,
        )

        # first initialize the TemporalPinns part
        super().__init__(pde, bc_type, ic_type, **kwargs)

        # then initialize the PreconditionedTemporalPinns part
        super(AbstractNonlinearProjector, self).__init__(**kwargs)

        # finally initialize the preconditioner
        self.preconditioner = NystromNaturalGradientPreconditioner(
            pde.space,
            pde,
            has_bc=(bc_type == "weak"),
            has_ic=(ic_type == "weak"),
            args_for_dl=[dl.args for dl in self.data_losses],
            **kwargs,
        )
