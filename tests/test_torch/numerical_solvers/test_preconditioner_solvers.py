from collections import OrderedDict

import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxtSpace, NNxvSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
)
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.abstract_preconditioner import IdPreconditioner
from scimba_torch.numerical_solvers.elliptic_pde.pinns import PinnsElliptic
from scimba_torch.numerical_solvers.functional_operator import FunctionalOperator
from scimba_torch.numerical_solvers.preconditioner_solvers import (
    MatrixPreconditionerSolver,
    functional_operator_id,
)
from scimba_torch.numerical_solvers.temporal_pde.discrete_pinn import DiscretePINN
from scimba_torch.numerical_solvers.temporal_pde.pinns import TemporalPinns
from scimba_torch.numerical_solvers.temporal_pde.time_discrete import (
    TimeDiscreteNaturalGradientProjector,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian1DDirichletStrongForm,
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.physical_models.kinetic_pde.radiative_transfer import (
    RadiativeTransfer,
)
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import (
    FirstOrderTemporalPDE,
    TemporalPDE,
)
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def f_rhs_x_mu(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return 2 * mu1 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def f_bc_x_mu(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def domain_x_square():
    return Square2D([(0.0, 1), (0.0, 1)], is_main_domain=True)


def domain_mu_1(a: float, b: float):
    return [(a, b)]


def sampler_x_mu(domain_x, domain_mu):
    return TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )


def space_x_mu(
    domain_x,
    domain_mu,
    post_processing=None,
    pre_processing=None,
    hidden_layer_sizes=[8],
):
    sampler = sampler_x_mu(domain_x, domain_mu)
    kwargs = {}
    if post_processing is not None:
        kwargs["post_processing"] = post_processing
    if pre_processing is not None:
        kwargs["pre_processing"] = pre_processing

    return NNxSpace(
        1, 1, GenericMLP, domain_x, sampler, layer_sizes=hidden_layer_sizes, **kwargs
    )


def pde_x_mu(a: float, b: float, post_processing=None):
    domain_x = domain_x_square()
    domain_mu = domain_mu_1(a, b)
    space = space_x_mu(domain_x, domain_mu, post_processing)
    pde = Laplacian2DDirichletStrongForm(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    return space, pde


def pinn_x_mu_week_no_precond(pde_x_mu, bc_weight=10.0):
    return PinnsElliptic(pde_x_mu, bc_type="weak", bc_weight=bc_weight)


def test_functional_operator_id():
    def mfunc(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return (
            2
            * mu[:, 0]
            * torch.pi**2
            * torch.sin(torch.pi * x[:, 0])
            * torch.sin(torch.pi * x[:, 1])
        )

    args = [torch.rand(10, 2), torch.rand(10, 1)]

    nmfunc = functional_operator_id(mfunc, *args)

    assert torch.all(nmfunc == mfunc(*args))


def exact_t_x_mu(t, x, mu):
    x1 = x.get_components()
    t1 = t.get_components()

    return torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def f_rhs_t_x_mu(w, t, x, mu):
    mu1 = mu.get_components()
    return 0 * mu1


def f_bc_t_x_mu(w, t, x, n, mu):
    x1 = x.get_components()
    return 0 * x1


def f_ini_t_x_mu(x, mu):
    t = LabelTensor(torch.zeros_like(x.x))
    return exact_t_x_mu(t, x, mu)


def domain_x_segment():
    return Segment1D((0, 1), is_main_domain=True)


def domain_t_(a: float, b: float):
    return (a, b)


def sampler_t_x_mu(domain_t, domain_x, domain_mu):
    return TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )


def space_t_x_mu(
    domain_t,
    domain_x,
    domain_mu,
    post_processing=None,
    pre_processing=None,
    hidden_layer_sizes=[8],
):
    sampler = sampler_t_x_mu(domain_t, domain_x, domain_mu)

    kwargs = {}
    if post_processing is not None:
        kwargs["post_processing"] = post_processing
    if pre_processing is not None:
        kwargs["pre_processing"] = pre_processing

    return NNxtSpace(
        1, 1, GenericMLP, domain_x, sampler, layer_sizes=hidden_layer_sizes, **kwargs
    )


def pde_t_x_mu(a: float, b: float, t_0: float, t_1: float, post_processing=None):
    domain_t = domain_t_(t_0, t_1)
    domain_x = domain_x_segment()
    domain_mu = domain_mu_1(a, b)
    space = space_t_x_mu(domain_t, domain_x, domain_mu, post_processing)
    pde = HeatEquation1DDirichletStrongForm(
        space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu
    )
    return space, pde


def pinn_t_x_mu_week_no_precond(pde_t_x_mu, bc_weight=10.0, ic_weight=10.0):
    return TemporalPinns(
        pde_t_x_mu,
        bc_type="weak",
        ic_type="weak",
        bc_weight=bc_weight,
        ic_weight=ic_weight,
    )


class DummyPrecond(MatrixPreconditionerSolver, IdPreconditioner):
    def __init__(self, space, pde, **kwargs):
        super().__init__(space, pde, **kwargs)

        in_lhs_name = kwargs.get("in_lhs_name", "functional_operator")

        self.operator = FunctionalOperator(self.pde, in_lhs_name)

        self.operator_bc: None | FunctionalOperator = None
        if self.has_bc:
            self.operator_bc = FunctionalOperator(self.pde, "functional_operator_bc")

        self.operator_ic: None | FunctionalOperator = None
        if self.has_ic:
            self.operator_ic = FunctionalOperator(self.pde, "functional_operator_ic")

    def compute_preconditioning_matrix(self, labels, *args, **kwargs):
        return torch.cat([*args], dim=-1)

    def compute_preconditioning_matrix_bc(self, labels, *args, **kwargs):
        return self.compute_preconditioning_matrix(labels, *args)

    def compute_preconditioning_matrix_ic(self, labels, *args, **kwargs):
        return self.compute_preconditioning_matrix(labels, *args)

    def compute_preconditioning_matrix_dl(self, *args, **kwargs):
        return self.compute_preconditioning_matrix(None, *args)


def test_MatrixPreconditionerSolver():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    DPrec = DummyPrecond(space, pde, has_bc=True)

    pinn = pinn_x_mu_week_no_precond(pde)
    data = pinn.sample_all_vars(n_collocation=20, n_bc_collocation=20)

    theta = DPrec.get_formatted_current_theta()
    evalFunc = torch.cat(
        [
            DPrec.eval_func(data[0].x[i], data[1].x[i], theta)[None, :]
            for i in range(20)
        ],
        dim=0,
    )
    evalSpac = space.evaluate(data[0], data[1])
    # print("evalFunc.shape: ", evalFunc.shape)
    # print("evalSpac.w.shape: ", evalSpac.w.shape)
    assert torch.allclose(evalFunc, evalSpac.w)
    evalFunc_dict = OrderedDict([(0, DPrec.eval_func)])
    # evalFunc_dict = DPrec.operator.apply_to_func(DPrec.component(0, DPrec.eval_func))
    evalFunc_vect = DPrec.vectorize_along_physical_variables(evalFunc_dict)
    evalFunc = DPrec.operator.apply_dict_of_vmap_to_label_tensors(
        evalFunc_vect, theta, data[0].labels, data[0].x, data[1].x
    )
    assert torch.allclose(evalFunc, evalSpac.w)

    res = DPrec.compute_preconditioning_matrix(data[0].labels, data[0].x, data[1].x)
    res_bc = DPrec.compute_preconditioning_matrix_bc(
        data[2].labels, data[2].x, data[3].x, data[4].x
    )
    res_2 = DPrec.get_preconditioning_matrix(data)
    assert torch.all(res == res_2)
    res_bc_2 = DPrec.get_preconditioning_matrix_bc(data)
    assert torch.all(res_bc == res_bc_2)

    with pytest.raises(ValueError):
        DPrec.get_args_for_operator_ic(data)

    def mfunc1(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return torch.sin(torch.pi * x[:, 0])

    mdict = OrderedDict()
    mdict["0"] = mfunc1
    with pytest.raises(ValueError):
        DPrec.vectorize_along_physical_variables_ic(mdict)

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    # t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    DPrec = DummyPrecond(
        space, pde, has_bc=True, dl_weights=dl_weights, args_for_dl=args
    )
    assert DPrec.dl_weights == dl_weights
    assert DPrec.nb_dl == 2
    assert all(
        all(torch.equal(marg1, margs2) for marg1, margs2 in zip(margs1, margs2))
        for margs1, margs2 in zip(args, DPrec.args_for_dl)
    )
    res_dl0 = DPrec.get_preconditioning_matrix_dl((DPrec.args_for_dl)[0])
    print(res_dl0.shape)
    print(DPrec.compute_preconditioning_matrix("test", *(DPrec.args_for_dl[0])).shape)
    assert torch.equal(
        res_dl0, DPrec.compute_preconditioning_matrix(None, *(DPrec.args_for_dl[0]))
    )

    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    DPrec = DummyPrecond(space, pde, has_bc=True, has_ic=True)

    pinn = pinn_t_x_mu_week_no_precond(pde)
    data2 = pinn.sample_all_vars(
        n_collocation=30, n_bc_collocation=60, n_ic_collocation=60
    )

    res = DPrec.compute_preconditioning_matrix(
        data2["inner"][1].labels,
        data2["inner"][0].x,
        data2["inner"][1].x,
        data2["inner"][2].x,
    )
    res_bc = DPrec.compute_preconditioning_matrix_bc(
        data2["bc"][1].labels,
        data2["bc"][0].x,
        data2["bc"][1].x,
        data2["bc"][2].x,
        data2["bc"][3].x,
    )
    res_ic = DPrec.compute_preconditioning_matrix_ic(
        data2["ic"][0].labels, data2["ic"][0].x, data2["ic"][1].x
    )
    res_2 = DPrec.get_preconditioning_matrix(data2)
    assert torch.all(res == res_2)
    res_bc_2 = DPrec.get_preconditioning_matrix_bc(data2)
    assert torch.all(res_bc == res_bc_2)
    res_ic_2 = DPrec.get_preconditioning_matrix_ic(data2)
    assert torch.all(res_ic == res_ic_2)

    class HeatEquation1D(FirstOrderTemporalPDE):
        def __init__(self, space, init, f, g, **kwargs):
            super().__init__(space, linear=True, **kwargs)
            self.space_component = Laplacian1DDirichletStrongForm(space, f, g)
            self.f = f
            self.g = g
            self.init = init

        def space_operator(self, w, t, x, mu):
            return self.space_component.operator(w, x, mu)

        def time_operator(self, w, t, x, mu):
            return self.grad(w.get_components(), t)

        def bc_operator(self, w, t, x, n, mu):
            return self.space_component.bc_operator(w, x, n, mu)

        def rhs(self, w, t, x, mu: LabelTensor):
            return self.f(w, t, x, mu)

        def bc_rhs(self, w, t, x, n, mu: LabelTensor):
            return self.g(w, t, x, n, mu)

        def initial_condition(self, x, mu):
            return self.init(x, mu)

    pde = HeatEquation1D(space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu)
    with pytest.raises(AttributeError, match="input PDE must have an attribute"):
        DPrec = DummyPrecond(space, pde, has_bc=True, has_ic=True)

    class HeatEquation1D2(HeatEquation1D):
        def __init__(self, space, init, f, g, **kwargs):
            super().__init__(space, init, f, g, **kwargs)

        def component(self, i, func):
            return lambda *args: func(*args)[..., i]

        def functional_operator(self, func, t, x, mu, theta):
            # space operator
            grad_func = torch.func.jacrev(func, 1)
            space_op = -mu[0] * torch.func.jacrev(grad_func, 1)(t, x, mu, theta)
            # time operator
            time_op = torch.func.jacrev(func, 0)(t, x, mu, theta)
            return (time_op + space_op)[0, 0]

    pde = HeatEquation1D2(space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu)
    with pytest.raises(AttributeError, match="input PDE must have an attribute"):
        DPrec = DummyPrecond(space, pde, has_bc=True, has_ic=True)

    class HeatEquation1D3(HeatEquation1D2):
        def __init__(self, space, init, f, g, **kwargs):
            super().__init__(space, init, f, g, **kwargs)

        def functional_operator_bc(self, func, t, x, n, mu, theta):
            grad_u = torch.func.jacrev(func, 1)(t, x, mu, theta)
            # print("grad_u.shape: ", grad_u.shape)
            return (grad_u * n)[0]

    pde = HeatEquation1D3(space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu)
    # assert hasattr(HeatEquation1D3, "functional_operator_ic")
    # delattr(HeatEquation1D3, "functional_operator_ic")
    assert hasattr(FirstOrderTemporalPDE, "functional_operator_ic")
    functional_ic_save = getattr(FirstOrderTemporalPDE, "functional_operator_ic")
    delattr(FirstOrderTemporalPDE, "functional_operator_ic")

    with pytest.raises(AttributeError, match="input PDE must have an attribute"):
        DPrec = DummyPrecond(space, pde, has_bc=True, has_ic=True)

    setattr(FirstOrderTemporalPDE, "functional_operator_ic", functional_ic_save)

    class HeatEquation1D4(HeatEquation1D3):
        def __init__(self, space, init, f, g, **kwargs):
            super().__init__(space, init, f, g, **kwargs)

        def functional_operator_ic(self, func, x, mu, theta):
            t = torch.zeros_like(x)
            return func(t, x, mu, theta)

    space.type_space = "phase_space"
    pde = HeatEquation1D4(space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu)
    DPrec = DummyPrecond(space, pde, has_bc=True, has_ic=True)

    with pytest.raises(NotImplementedError, match="phase space"):
        DPrec.get_preconditioning_matrix_bc(data2)

    with pytest.raises(NotImplementedError, match="phase space"):
        DPrec.get_preconditioning_matrix_ic(data2)

    def mfunc(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return (
            2
            * mu[:, 0]
            * torch.pi**2
            * torch.sin(torch.pi * x[:, 0])
            * torch.sin(torch.pi * x[:, 1])
        )

    with pytest.raises(NotImplementedError, match="phase space"):
        DPrec.vectorize_along_physical_variables_bc(mfunc)

    with pytest.raises(NotImplementedError, match="phase space"):
        DPrec.vectorize_along_physical_variables_ic(mfunc)

    space.type_space = "space"
    pde = HeatEquation1D4(space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu)
    DPrec = DummyPrecond(space, pde, has_bc=True, has_ic=True)
    with pytest.raises(
        ValueError,
        match="not possible to get arguments for initial condition operator "
        "for non time_space",
    ):
        DPrec.get_preconditioning_matrix_ic(data2)


def pinn_x_mu_strong_no_precond(ic_weight=10.0):
    domain_x = domain_x_square()
    domain_mu = domain_mu_1(1.0, 2.0)

    def pre_processing(x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        return torch.cat([torch.sin(x1), torch.cos(x2), mu.x], dim=-1)

    def functional_pre_processing(x, mu) -> torch.Tensor:
        return torch.stack([torch.sin(x[0]), torch.cos(x[1]), mu[0]], dim=-1)

    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        return inputs * x1 * (1.0 - x1) * x2 * (1.0 - x2)

    def functional_post_processing(func, x, mu, theta) -> torch.Tensor:
        return func(x, mu, theta) * x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])

    space = space_x_mu(domain_x, domain_mu, post_processing, pre_processing)

    pde = Laplacian2DDirichletStrongForm(space, f=f_rhs_x_mu, g=f_bc_x_mu)

    pinn = PinnsElliptic(pde, bc_type="strong", ic_type="weak", ic_weight=ic_weight)

    return pde, functional_post_processing, functional_pre_processing, pinn


def pinn_t_x_mu_strong_no_precond(ic_weight=10.0):
    domain_t = domain_t_(0.0, 1.0)
    domain_x = domain_x_segment()
    domain_mu = domain_mu_1(1.0, 2.0)

    def pre_processing(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
        x1 = x.get_components()
        return torch.cat([t.x, torch.sin(x1), mu.x], dim=-1)

    def functional_pre_processing(t, x, mu) -> torch.Tensor:
        return torch.stack([t[0], torch.sin(x[0]), mu[0]], dim=-1)

    def post_processing(
        inputs: torch.Tensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ):
        x1 = x.get_components()
        return inputs * x1 * (1.0 - x1)

    def functional_post_processing(func, t, x, mu, theta) -> torch.Tensor:
        return func(t, x, mu, theta) * x[0] * (1.0 - x[0])

    space = space_t_x_mu(domain_t, domain_x, domain_mu, post_processing, pre_processing)

    pde = HeatEquation1DDirichletStrongForm(
        space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu
    )

    pinn = TemporalPinns(pde, bc_type="strong", ic_type="weak", ic_weight=ic_weight)

    return pde, functional_post_processing, functional_pre_processing, pinn


def test_pre_post_processing():
    pde, functional_post_processing, functional_pre_processing, pinn = (
        pinn_x_mu_strong_no_precond()
    )

    DPrec = DummyPrecond(
        pde.space,
        pde,
        functional_pre_processing=functional_pre_processing,
        functional_post_processing=functional_post_processing,
    )

    assert DPrec.pre_processing is functional_pre_processing
    assert DPrec.post_processing is functional_post_processing

    data = pinn.sample_all_vars(n_collocation=30)

    theta = DPrec.get_formatted_current_theta()
    evalFunc = torch.cat(
        [
            DPrec.eval_func(data[0].x[i], data[1].x[i], theta)[None, :]
            for i in range(30)
        ],
        dim=0,
    )
    evalSpac = pde.space.evaluate(data[0], data[1])
    assert torch.allclose(evalFunc, evalSpac.w)

    evalFunc_dict = OrderedDict([(0, DPrec.eval_func)])
    evalFunc_vect = DPrec.vectorize_along_physical_variables(evalFunc_dict)
    evalFunc = DPrec.operator.apply_dict_of_vmap_to_label_tensors(
        evalFunc_vect, theta, data[0].labels, data[0].x, data[1].x
    )
    assert torch.allclose(evalFunc, evalSpac.w)

    pde, functional_post_processing, functional_pre_processing, pinn = (
        pinn_t_x_mu_strong_no_precond()
    )

    DPrec = DummyPrecond(
        pde.space,
        pde,
        functional_pre_processing=functional_pre_processing,
        functional_post_processing=functional_post_processing,
    )

    assert DPrec.pre_processing is functional_pre_processing
    assert DPrec.post_processing is functional_post_processing

    data = pinn.sample_all_vars(n_collocation=30)["inner"]
    print(data)

    theta = DPrec.get_formatted_current_theta()
    evalFunc = torch.cat(
        [
            DPrec.eval_func(data[0].x[i], data[1].x[i], data[2].x[i], theta)[None, :]
            for i in range(30)
        ],
        dim=0,
    )
    evalSpac = pde.space.evaluate(data[0], data[1], data[2])
    assert torch.allclose(evalFunc, evalSpac.w)

    evalFunc_dict = OrderedDict([(0, DPrec.eval_func)])
    evalFunc_vect = DPrec.vectorize_along_physical_variables(evalFunc_dict)
    evalFunc = DPrec.operator.apply_dict_of_vmap_to_label_tensors(
        evalFunc_vect, theta, data[0].labels, data[0].x, data[1].x, data[2].x
    )
    assert torch.allclose(evalFunc, evalSpac.w)


def test_x_v_mu():
    def f_rhs(w, t, x, v, mu):
        x_x, x_y = x.get_components()
        return 0 * x_x

    def f_bc(w, x, v, n, mu):
        x1 = x.get_components()
        return 0 * x1

    def exact(x, v, t):
        x_x, x_y = x.get_components()
        v_x, v_y = v.get_components()
        t_1, t_2 = t.get_components()
        return torch.exp(-((x_x - v_x * t_1 + 0.7) ** 2 * 10)) * torch.exp(
            -((x_y - v_y * t_1) ** 2 * 10)
        ) * torch.exp(-((v_x - 1.0) ** 2 * 0.1)) * torch.exp(
            -((v_y) ** 2 * 0.1)
        ) + torch.exp(-((x_x - v_x * t_1) ** 2 * 10)) * torch.exp(
            -((x_y - v_y * t_2 + 0.7) ** 2 * 10)
        ) * torch.exp(-((v_x) ** 2 * 0.1)) * torch.exp(-((v_y - 1.0) ** 2 * 0.1))

    def f_ini(x, v, mu):
        return exact(x, v, LabelTensor(torch.zeros_like(x.x)))

    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([]),
        ]
    )
    space = NNxvSpace(1, 0, GenericMLP, domain_x, domain_v, sampler, layer_sizes=[3, 3])

    pde = RadiativeTransfer(space, TemporalPDE, init=f_ini, f=f_rhs, g=f_bc)

    projector = TimeDiscreteNaturalGradientProjector(pde, rhs=f_ini)

    scheme = DiscretePINN(pde, projector, scheme="rk2")
    scheme.initialization(
        epochs=2,
        verbose=False,
        n_collocation=20,
        type_linesearch="armijo",
        data_linesearch={"n_step_max": 10, "alpha": 0.01},
    )
