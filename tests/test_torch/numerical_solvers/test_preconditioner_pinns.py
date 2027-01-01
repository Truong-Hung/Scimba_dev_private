from collections import OrderedDict

import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import ArcCircle2D, Disk2D, Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import PinnsElliptic
from scimba_torch.numerical_solvers.functional_operator import FunctionalOperator
from scimba_torch.numerical_solvers.pinn_preconditioners.energy_ng import (
    EnergyNaturalGradientPreconditioner,
)
from scimba_torch.numerical_solvers.preconditioner_pinns import (
    _check_and_format_weight_argument,
    _is_type_dict_of_weight,
    _is_type_list_float_or_int,
    _is_type_value,
)
from scimba_torch.numerical_solvers.temporal_pde.pinns import TemporalPinns

# from scimba_torch.optimizers.losses import DataLoss
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


def test__is_type_list_float_or_int():
    assert not _is_type_list_float_or_int(1.0)
    assert not _is_type_list_float_or_int(1)
    assert _is_type_list_float_or_int([])
    assert _is_type_list_float_or_int([1])
    assert _is_type_list_float_or_int([1.0])
    assert _is_type_list_float_or_int([1, 1.0])


def test__is_type_value():
    assert _is_type_value(1)
    assert _is_type_value(1.0)
    assert _is_type_value([])
    assert _is_type_value([1])
    assert _is_type_value([1.0])
    assert _is_type_value([1, 1.0])
    assert not _is_type_value("test")


def test__is_type_dict_of_weight():
    assert _is_type_dict_of_weight(OrderedDict([]))
    assert _is_type_dict_of_weight(OrderedDict([(1, 1.0), (2, 1), (3, [1.0, 1])]))
    assert not _is_type_dict_of_weight([])
    assert not _is_type_dict_of_weight(
        [
            (
                (
                    3,
                    4,
                ),
                1.0,
            )
        ]
    )
    assert not _is_type_dict_of_weight(OrderedDict([("test", 1.0)]))
    assert not _is_type_dict_of_weight(OrderedDict([(1.0, 1.0)]))
    assert not _is_type_dict_of_weight(OrderedDict([(1, "test")]))


def test__check_and_format_weight_argument():
    keys = [0, 1]
    with pytest.raises(AssertionError):
        _check_and_format_weight_argument(3.0, keys, 3)

    keys = [0, 1, 2]
    res = _check_and_format_weight_argument(3.0, keys, 3)
    assert isinstance(res, OrderedDict)
    assert all(isinstance(key, int) for key in res)
    assert all(isinstance(res[key], torch.Tensor) for key in res)
    keys_res = [key for key in res]
    assert keys_res == keys
    assert all(torch.allclose(res[key] ** 2, torch.tensor([3.0])) for key in res)

    args = [3.0, 4]
    with pytest.raises(ValueError):
        _check_and_format_weight_argument(args, keys, 3)

    res = _check_and_format_weight_argument(args, keys, 6)

    assert isinstance(res, OrderedDict)
    assert all(isinstance(key, int) for key in res)
    assert all(isinstance(res[key], torch.Tensor) for key in res)
    keys_res = [key for key in res]
    assert keys_res == keys
    assert all(torch.allclose(res[key] ** 2, torch.tensor(args)) for key in res)

    args = [3.0, 4]
    args_dict = OrderedDict([(0, args), (1, args), (2, args)])
    with pytest.raises(ValueError):
        _check_and_format_weight_argument(args_dict, keys, 3)

    res = _check_and_format_weight_argument(args_dict, keys, 6)
    assert isinstance(res, OrderedDict)
    assert all(isinstance(key, int) for key in res)
    assert all(isinstance(res[key], torch.Tensor) for key in res)
    keys_res = [key for key in res]
    assert keys_res == keys
    assert all(torch.allclose(res[key] ** 2, torch.tensor(args)) for key in res)

    args = [3.0, 4]
    args_dict = OrderedDict(
        [
            (0, args),
            (
                (
                    1,
                    2,
                ),
                args,
            ),
        ]
    )
    with pytest.raises(TypeError):
        res = _check_and_format_weight_argument(args_dict, keys, 6)
        # assert isinstance(res, OrderedDict)
        # assert all(isinstance(key, int) for key in res)
        # assert all(isinstance(res[key], torch.Tensor) for key in res)
        # keys_res = [key for key in res]
        # assert keys_res == keys
        # assert all(torch.allclose(res[key] ** 2, torch.tensor(args)) for key in res)

    args_dict = OrderedDict([(0, args)])
    with pytest.raises(KeyError):
        res = _check_and_format_weight_argument(args_dict, keys, 3)

    args_dict = OrderedDict(
        [
            (0, args),
            (
                (
                    1,
                    2.0,
                ),
                args,
            ),
        ]
    )
    with pytest.raises(TypeError):
        _check_and_format_weight_argument(args_dict, keys, 6)

    with pytest.raises(TypeError):
        _check_and_format_weight_argument("test", keys, 6)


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


def space_x_mu(domain_x, domain_mu, post_processing=None, hidden_layer_sizes=[4, 4]):
    sampler = sampler_x_mu(domain_x, domain_mu)
    if post_processing is None:
        return NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=hidden_layer_sizes,
        )
    else:
        return NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=hidden_layer_sizes,
            post_processing=post_processing,
        )


def pde_x_mu(a: float, b: float, post_processing=None):
    domain_x = domain_x_square()
    domain_mu = domain_mu_1(a, b)
    space = space_x_mu(domain_x, domain_mu, post_processing)
    pde = Laplacian2DDirichletStrongForm(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    return space, pde


def pinn_x_mu_week_no_precond(pde_x_mu, bc_weight=10.0, data_losses=[], dl_weights=[]):
    return PinnsElliptic(
        pde_x_mu,
        bc_type="weak",
        bc_weight=bc_weight,
        data_losses=data_losses,
        dl_weights=dl_weights,
    )


class Laplacian2DMixedBCStrongForm(StrongFormEllipticPDE):
    def __init__(self, space, f, g, **kwargs):
        super().__init__(space, residual_size=1, bc_residual_size=2, **kwargs)
        self.f = f
        self.g = g
        self.linear = True

    def rhs(self, w, x, mu):
        return self.f(x, mu)

    def operator(self, w, x, mu):
        u = w.get_components()
        alpha = mu.get_components()
        u_x, u_y = self.grad(u, x)
        u_xx, _ = self.grad(u_x, x)
        _, u_yy = self.grad(u_y, x)
        return -alpha * (u_xx + u_yy)

    def bc_rhs(self, w, x, n, mu):
        return self.g(x, mu)

    def bc_operator(
        self, w: MultiLabelTensor, x: LabelTensor, n: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Dirichlet Condition on top
        u_up = w.restrict_to_labels(labels=[0])
        # Neumann Condition on bottom
        u = w.get_components()
        u_x, u_y = self.grad(u, x)
        u_x_do = w.restrict_to_labels(u_x, labels=[1])
        u_y_do = w.restrict_to_labels(u_y, labels=[1])
        nx, ny = n.get_components(label=1)
        # return a tuple
        return u_up, u_x_do * nx + u_y_do * ny

    def functional_operator(
        self,
        func,
        x: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        grad_u = torch.func.jacrev(func, 0)
        hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
        return -mu[0] * (hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator_bc_0(
        self,
        func,
        x: torch.Tensor,
        n: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        return func(x, mu, theta)

    def functional_operator_bc_1(
        self,
        func,
        x: torch.Tensor,
        n: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u_dot_n = grad_u @ n
        return grad_u_dot_n

    def functional_operator_bc(self) -> OrderedDict:
        return OrderedDict(
            [(0, self.functional_operator_bc_0), (1, self.functional_operator_bc_0)]
        )


def f_rhs_mixed(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return torch.ones_like(x1)


def f_bc_mixed(x: LabelTensor, mu: LabelTensor):
    x1_up, _ = x.get_components(label=0)
    x1_do, _ = x.get_components(label=1)
    return x1_up * 0.0, x1_do * 0.0


def pde_x_mu_mixed(a: float, b: float, post_processing=None):
    domain_x = Disk2D((0.0, 0.0), 1, is_main_domain=True)
    disk_up = ArcCircle2D((0.0, 0.0), 1, 0.0, torch.pi)
    disk_do = ArcCircle2D((0.0, 0.0), 1, torch.pi, 2 * torch.pi)
    domain_x.add_bc_domain(disk_up)
    domain_x.add_bc_domain(disk_do)
    domain_mu = domain_mu_1(a, b)
    space = space_x_mu(domain_x, domain_mu, post_processing)
    pde = Laplacian2DMixedBCStrongForm(space, f=f_rhs_mixed, g=f_bc_mixed)
    return space, pde


def pinn_x_mu_mixed_week_no_precond(pde_x_mu_mixed, bc_weight=10.0):
    return PinnsElliptic(
        pde_x_mu_mixed, bc_type="weak", bc_weight=bc_weight, one_loss_by_equation=True
    )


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
    domain_t, domain_x, domain_mu, post_processing=None, hidden_layer_sizes=[8]
):
    sampler = sampler_t_x_mu(domain_t, domain_x, domain_mu)
    if post_processing is None:
        return NNxtSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=hidden_layer_sizes,
        )
    else:
        return NNxtSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=hidden_layer_sizes,
            post_processing=post_processing,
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


class LinearizedEuler:
    def __init__(self, space, init, f, g, **kwargs):
        self.space = space
        self.init = init
        self.f = f
        self.g = g

        self.residual_size = 2
        self.bc_residual_size = 2
        self.ic_residual_size = 2

        self.linear = True

    def grad(self, w, y):
        return self.space.grad(w, y)

    def rhs(self, w, t, x, mu):
        return self.f(t, x, mu)

    def bc_rhs(self, w, t, x, n, mu):
        return self.g(t, x, mu)

    def time_operator(self, w, t, x, mu):
        u, v = w.get_components()
        u_t = self.grad(u, t)
        v_t = self.grad(v, t)
        return u_t, v_t

    def space_operator(self, w, t, x, mu):
        u, v = w.get_components()
        u_x = self.grad(u, x)
        v_x = self.grad(v, x)
        return v_x, u_x

    def functional_operator(self, func, t, x, mu, theta):
        # space operator
        u_space = torch.func.jacrev(func, 1)(t, x, mu, theta)
        u_space = torch.flip(u_space, (-1,))
        # time operator
        u_time = torch.func.jacrev(func, 0)(t, x, mu, theta)
        res = (u_space + u_time).squeeze()
        # print("res.shape: ", res.shape)
        return res

    # Dirichlet conditions
    def bc_operator(self, w, t, x, n, mu):
        u, v = w.get_components()
        return u, v

    def functional_operator_bc(self, func, t, x, n, mu, theta):
        return func(t, x, mu, theta)

    def initial_condition(self, x, mu):
        return self.init(x, mu)

    def functional_operator_ic(self, func, x, mu, theta):
        t = torch.zeros_like(x)
        return func(t, x, mu, theta)


def exact_solution_le(t, x, mu):
    x = x.get_components()
    D = 0.02
    coeff = 1 / (4 * torch.pi * D) ** 0.5
    p_plus_u = coeff * torch.exp(-((x - t.x - 1) ** 2) / (4 * D))
    p_minus_u = coeff * torch.exp(-((x + t.x - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return torch.cat((p, u), dim=-1)


def initial_solution_le(x, mu):
    sol = exact_solution_le(LabelTensor(torch.zeros_like(x.x)), x, mu)
    return sol[..., 0:1], sol[..., 1:2]


def f_rhs_le(t, x, mu):
    x = x.get_components()
    # mu1 = mu.get_components()
    return torch.zeros_like(x), torch.zeros_like(x)


def f_bc_le(t, x, mu):
    x = x.get_components()
    return torch.zeros_like(x), torch.zeros_like(x)


def pde_t_x_mu_system():
    domain_mu = []
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    t_min, t_max = 0.0, 0.5
    domain_t = (t_min, t_max)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )
    space = NNxtSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[8])
    pde = LinearizedEuler(space, initial_solution_le, f_rhs_le, f_bc_le)
    return space, pde


def pinn_t_x_mu_system(
    pde, bc_weight=30.0, ic_weight=300.0, data_losses=[], dl_weights=[]
):
    return TemporalPinns(
        pde,
        bc_type="weak",
        ic_type="weak",
        bc_weight=bc_weight,
        ic_weight=ic_weight,
        one_loss_by_equation=True,
        data_losses=data_losses,
        dl_weights=dl_weights,
    )


class LinearizedEulerWithLabelsWithoutSizes:
    def __init__(self, space, init, f, g):
        self.space = space
        self.init = init
        self.f = f
        self.g = g

        self.linear = True

    def grad(self, w, y):
        return self.space.grad(w, y)

    def rhs(self, w, t, x, mu):
        return self.f(t, x, mu)

    def bc_rhs(self, w, t, x, n, mu):
        return self.g(t, x, mu)

    def time_operator(self, w, t, x, mu):
        p, u = w.get_components()
        p_t = self.grad(p, t)
        u_t = self.grad(u, t)

        p_t_0 = w.restrict_to_labels(p_t, labels=[0])
        p_t_1 = w.restrict_to_labels(p_t, labels=[1])
        u_t_0 = w.restrict_to_labels(u_t, labels=[0])
        u_t_1 = w.restrict_to_labels(u_t, labels=[1])

        return p_t_0, u_t_0, p_t_1, u_t_1

    def space_operator(self, w, t, x, mu):
        p, u = w.get_components()
        p_x = self.grad(p, x)
        u_x = self.grad(u, x)

        p_x_0 = w.restrict_to_labels(p_x, labels=[0])
        p_x_1 = w.restrict_to_labels(p_x, labels=[1])
        u_x_0 = w.restrict_to_labels(u_x, labels=[0])
        u_x_1 = w.restrict_to_labels(u_x, labels=[1])

        return u_x_0, p_x_0, u_x_1, p_x_1

    def functional_operator_01(self, func, t, x, mu, theta):
        # space operator
        pu_space = torch.func.jacrev(func, 1)(t, x, mu, theta)
        pu_space = torch.flip(pu_space, (-1,))
        # time operator
        pu_time = torch.func.jacrev(func, 0)(t, x, mu, theta)
        # sum both contributions
        return (pu_space + pu_time).squeeze()

    def functional_operator(self):
        return OrderedDict(
            [(0, self.functional_operator_01), (1, self.functional_operator_01)]
        )

    # Dirichlet conditions
    def bc_operator(self, w, t, x, n, mu):
        p, u = w.get_components()
        p_0 = w.restrict_to_labels(p, labels=[0])
        p_1 = w.restrict_to_labels(p, labels=[1])
        p_100 = w.restrict_to_labels(p, labels=[100])
        p_101 = w.restrict_to_labels(p, labels=[101])
        u_0 = w.restrict_to_labels(u, labels=[0])
        u_1 = w.restrict_to_labels(u, labels=[1])
        u_100 = w.restrict_to_labels(u, labels=[100])
        u_101 = w.restrict_to_labels(u, labels=[101])
        return p_0, u_0, p_1, u_1, p_100, u_100, p_101, u_101

    def functional_operator_bc_all(self, func, t, x, n, mu, theta):
        return func(t, x, mu, theta)

    def functional_operator_bc(self):
        return OrderedDict([((0, 1, 100, 101), self.functional_operator_bc_all)])

    def initial_condition(self, x, mu):
        return self.init(x, mu)

    def functional_operator_ic(self, func, x, mu, theta):
        t = torch.zeros_like(x)
        return func(t, x, mu, theta)


class LinearizedEulerWithLabels(LinearizedEulerWithLabelsWithoutSizes):
    def __init__(self, space, init, f, g):
        super().__init__(space, init, f, g)
        self.residual_size = 4
        self.bc_residual_size = 8
        self.ic_residual_size = 2


def f_rhs_lewl(t, x, mu):
    x_0 = x.get_components(label=0)
    x_1 = x.get_components(label=1)
    return (
        torch.zeros_like(x_0),
        torch.zeros_like(x_0),
        torch.zeros_like(x_1),
        torch.zeros_like(x_1),
    )


def f_bc_lewl(t, x, mu):
    x_0 = x.get_components(label=0)
    x_1 = x.get_components(label=1)
    x_100 = x.get_components(label=100)
    x_101 = x.get_components(label=101)
    x_mid = torch.ones_like(x_101)
    t_101 = LabelTensor(t.x[x.labels == 101], t.labels[x.labels == 101])
    mu_101 = LabelTensor(mu.x[x.labels == 101], mu.labels[x.labels == 101])
    y = exact_solution_le(t_101, LabelTensor(x_mid), mu_101)
    return (
        torch.zeros_like(x_0),
        torch.zeros_like(x_0),
        torch.zeros_like(x_1),
        torch.zeros_like(x_1),
        torch.zeros_like(x_100),
        torch.zeros_like(x_100),
        y[..., 0:1],
        y[..., 1:2],
    )


def get_pde_t_x_mu_system_labels():
    domain_mu = []
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    domain_x.add_subdomain(Segment1D((-1.0, 1.0), is_main_domain=False))

    t_min, t_max = 0.0, 0.5
    domain_t = (t_min, t_max)

    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )

    space = NNxtSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[64])
    pde = LinearizedEulerWithLabels(space, initial_solution_le, f_rhs_lewl, f_bc_lewl)

    return space, pde


def test_MatrixPreconditionerPinn():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    # pinn = pinn_x_mu_week_no_precond(pde)
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True)

    assert isinstance(ENGPrec.operator, FunctionalOperator)
    assert ENGPrec.Phi is not None
    assert ENGPrec.vectorized_Phi is not None

    assert isinstance(ENGPrec.operator_bc, FunctionalOperator)
    assert ENGPrec.Phi_bc is not None
    assert ENGPrec.vectorized_Phi_bc is not None

    class Laplacian2DMixedBCStrongForm2(Laplacian2DMixedBCStrongForm):
        def functional_operator_0(self, func, x, mu, theta):
            grad_u = torch.func.jacrev(func, 0)
            hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
            return -mu[0] * (hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

        def functional_operator_1(self, func, x, mu, theta):
            grad_u = torch.func.jacrev(func, 0)
            hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
            return -mu[0] * 2 * (hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

        def functional_operator(self) -> OrderedDict:
            return OrderedDict(
                [(0, self.functional_operator_0), (1, self.functional_operator_0)]
            )

    pde = Laplacian2DMixedBCStrongForm2(space, f=f_rhs_x_mu, g=f_bc_x_mu)

    with pytest.raises(ValueError):
        EnergyNaturalGradientPreconditioner(space, pde, has_bc=True)

    space, pde = get_pde_t_x_mu_system_labels()
    EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, dl_weights=dl_weights, args_for_dl=args
    )

    pde = LinearizedEulerWithLabelsWithoutSizes(
        space, initial_solution_le, f_rhs_lewl, f_bc_lewl
    )

    with pytest.raises(ValueError):
        EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    pde.residual_size = 4

    with pytest.raises(ValueError):
        EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)
