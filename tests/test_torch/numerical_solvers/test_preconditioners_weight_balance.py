from collections import OrderedDict

import torch

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    # AnagramPinnsElliptic,
    NaturalGradientPinnsElliptic,
    # PinnsElliptic,
)
from scimba_torch.numerical_solvers.temporal_pde.pinns import (
    # AnagramPinnsElliptic,
    NaturalGradientTemporalPinns,
    # PinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


class BimaterialElectrostaticBalanced(StrongFormEllipticPDE):
    def __init__(self, space, f, g, **kwargs):
        super().__init__(
            space, linear=True, residual_size=2, bc_residual_size=16, **kwargs
        )
        self.f = f
        self.g = g
        self.e_r = 3.3

    def rhs(self, w, x, mu):
        return self.f(x, mu)

    def operator(self, w, x, mu):
        u_0, u_1 = w.get_components()
        u_x_0, u_y_0 = self.grad(u_0, x)
        u_xx_0, _ = self.grad(u_x_0, x)
        _, u_yy_0 = self.grad(u_y_0, x)

        u_x_1, u_y_1 = self.grad(u_1, x)
        u_xx_1, _ = self.grad(u_x_1, x)
        _, u_yy_1 = self.grad(u_y_1, x)

        u_xx_0 = w.restrict_to_labels(u_xx_0, labels=[0])
        u_yy_0 = w.restrict_to_labels(u_yy_0, labels=[0])
        u_xx_1 = w.restrict_to_labels(u_xx_1, labels=[1])
        u_yy_1 = w.restrict_to_labels(u_yy_1, labels=[1])

        return -(u_xx_0 + u_yy_0), -5 * (u_xx_1 + u_yy_1)

    def restrict_to_component(self, i: int, func):
        return lambda *args: func(*args)[i : i + 1, ...]

    def functional_operator_0(self, func, x, mu, theta):
        grad_u = self.restrict_to_component(0, torch.func.jacrev(func, 0))
        hessian_u = torch.func.jacrev(grad_u, 0)(x, mu, theta)
        return -(hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator_1(self, func, x, mu, theta):
        grad_u = self.restrict_to_component(1, torch.func.jacrev(func, 0))
        hessian_u = torch.func.jacrev(grad_u, 0)(x, mu, theta)
        return -5.0 * (hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator(self) -> OrderedDict:
        return OrderedDict(
            [(0, self.functional_operator_0), (1, self.functional_operator_1)]
        )

    def bc_rhs(self, w, x, n, mu):
        return self.g(x, mu)

    def bc_operator(
        self, w: MultiLabelTensor, x: LabelTensor, n: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_o, u_i = w.get_components()
        u_o_x, u_o_y = self.grad(u_o, x)
        u_i_x, u_i_y = self.grad(u_i, x)

        u_o_y_S = w.restrict_to_labels(u_o_y, labels=[0])
        u_o_E = w.restrict_to_labels(u_o, labels=[1])
        u_o_y_N = w.restrict_to_labels(u_o_y, labels=[2])
        u_o_W = w.restrict_to_labels(u_o, labels=[3])

        u_o_i_S = w.restrict_to_labels(u_o, labels=[100])
        u_i_S = w.restrict_to_labels(u_i, labels=[100])
        u_o_i_E = w.restrict_to_labels(u_o, labels=[101])
        u_i_E = w.restrict_to_labels(u_i, labels=[101])
        u_o_i_N = w.restrict_to_labels(u_o, labels=[102])
        u_i_N = w.restrict_to_labels(u_i, labels=[102])
        u_o_i_W = w.restrict_to_labels(u_o, labels=[103])
        u_i_W = w.restrict_to_labels(u_i, labels=[103])

        u_o_i_y_S = w.restrict_to_labels(u_o_y, labels=[100])
        u_i_y_S = w.restrict_to_labels(u_i_y, labels=[100])

        u_o_i_x_E = w.restrict_to_labels(u_o_x, labels=[101])
        u_i_x_E = w.restrict_to_labels(u_i_x, labels=[101])

        u_o_i_y_N = w.restrict_to_labels(u_o_y, labels=[102])
        u_i_y_N = w.restrict_to_labels(u_i_y, labels=[102])

        u_o_i_x_W = w.restrict_to_labels(u_o_x, labels=[103])
        u_i_x_W = w.restrict_to_labels(u_i_x, labels=[103])

        return (
            2 * u_o_y_S,
            0 * u_o_y_S,
            3 * (u_o_E + 1),
            0 * u_o_E,
            2 * u_o_y_N,
            0 * u_o_y_N,
            3 * (u_o_W - 1),
            0 * u_o_W,
            5 * (u_o_i_S - u_i_S),
            1 * (u_o_i_y_S - self.e_r * u_i_y_S),
            4 * (u_o_i_E - u_i_E),
            1 * (u_o_i_x_E - self.e_r * u_i_x_E),
            5 * (u_o_i_N - u_i_N),
            1 * (u_o_i_y_N - self.e_r * u_i_y_N),
            4 * (u_o_i_W - u_i_W),
            1 * (u_o_i_x_W - self.e_r * u_i_x_W),
        )

    def functional_operator_bc_0(self, func, x, n, mu, theta):
        res = 2 * torch.func.jacrev(func, 0)(x, mu, theta)[..., 1]
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_1(self, func, x, n, mu, theta):
        res = 3 * (func(x, mu, theta) + 1.0)
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_2(self, func, x, n, mu, theta):
        res = 2 * torch.func.jacrev(func, 0)(x, mu, theta)[..., 1]
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_3(self, func, x, n, mu, theta):
        res = 3 * (func(x, mu, theta) - 1.0)
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_100(self, func, x, n, mu, theta):
        u = func(x, mu, theta)
        u0_m_u1 = u[0:1, ...] - u[1:2, ...]
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u0_m_grad_u1 = grad_u[0:1, 1] - self.e_r * grad_u[1:2, 1]

        res = torch.cat((5 * u0_m_u1, 1 * grad_u0_m_grad_u1), dim=0)
        return res

    def functional_operator_bc_101(self, func, x, n, mu, theta):
        u = func(x, mu, theta)
        u0_m_u1 = u[0:1, ...] - u[1:2, ...]
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u0_m_grad_u1 = grad_u[0:1, 0] - self.e_r * grad_u[1:2, 0]

        res = torch.cat((4 * u0_m_u1, 1 * grad_u0_m_grad_u1), dim=0)
        return res

    def functional_operator_bc_102(self, func, x, n, mu, theta):
        return self.functional_operator_bc_100(func, x, n, mu, theta)

    def functional_operator_bc_103(self, func, x, n, mu, theta):
        u = func(x, mu, theta)
        u0_m_u1 = u[0:1, ...] - u[1:2, ...]
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u0_m_grad_u1 = grad_u[0:1, 0] - self.e_r * grad_u[1:2, 0]

        res = torch.cat((4 * u0_m_u1, 1 * grad_u0_m_grad_u1), dim=0)
        return res

    def functional_operator_bc(self) -> OrderedDict:
        return OrderedDict(
            [
                (0, self.functional_operator_bc_0),
                (1, self.functional_operator_bc_1),
                (2, self.functional_operator_bc_2),
                (3, self.functional_operator_bc_3),
                (100, self.functional_operator_bc_100),
                (101, self.functional_operator_bc_101),
                (102, self.functional_operator_bc_102),
                (103, self.functional_operator_bc_103),
            ]
        )


class BimaterialElectrostaticUnbalanced(StrongFormEllipticPDE):
    def __init__(self, space, f, g, **kwargs):
        super().__init__(
            space, linear=True, residual_size=2, bc_residual_size=16, **kwargs
        )
        self.f = f
        self.g = g
        self.e_r = 3.3

    def rhs(self, w, x, mu):
        return self.f(x, mu)

    def operator(self, w, x, mu):
        u_0, u_1 = w.get_components()
        u_x_0, u_y_0 = self.grad(u_0, x)
        u_xx_0, _ = self.grad(u_x_0, x)
        _, u_yy_0 = self.grad(u_y_0, x)

        u_x_1, u_y_1 = self.grad(u_1, x)
        u_xx_1, _ = self.grad(u_x_1, x)
        _, u_yy_1 = self.grad(u_y_1, x)

        u_xx_0 = w.restrict_to_labels(u_xx_0, labels=[0])
        u_yy_0 = w.restrict_to_labels(u_yy_0, labels=[0])
        u_xx_1 = w.restrict_to_labels(u_xx_1, labels=[1])
        u_yy_1 = w.restrict_to_labels(u_yy_1, labels=[1])

        return -(u_xx_0 + u_yy_0), -(u_xx_1 + u_yy_1)

    def restrict_to_component(self, i: int, func):
        return lambda *args: func(*args)[i : i + 1, ...]

    def functional_operator_0(self, func, x, mu, theta):
        grad_u = self.restrict_to_component(0, torch.func.jacrev(func, 0))
        hessian_u = torch.func.jacrev(grad_u, 0)(x, mu, theta)
        return -(hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator_1(self, func, x, mu, theta):
        grad_u = self.restrict_to_component(1, torch.func.jacrev(func, 0))
        hessian_u = torch.func.jacrev(grad_u, 0)(x, mu, theta)
        return -(hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator(self) -> OrderedDict:
        return OrderedDict(
            [(0, self.functional_operator_0), (1, self.functional_operator_1)]
        )

    def bc_rhs(self, w, x, n, mu):
        return self.g(x, mu)

    def bc_operator(
        self, w: MultiLabelTensor, x: LabelTensor, n: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_o, u_i = w.get_components()
        u_o_x, u_o_y = self.grad(u_o, x)
        u_i_x, u_i_y = self.grad(u_i, x)

        u_o_y_S = w.restrict_to_labels(u_o_y, labels=[0])
        u_o_E = w.restrict_to_labels(u_o, labels=[1])
        u_o_y_N = w.restrict_to_labels(u_o_y, labels=[2])
        u_o_W = w.restrict_to_labels(u_o, labels=[3])

        u_o_i_S = w.restrict_to_labels(u_o, labels=[100])
        u_i_S = w.restrict_to_labels(u_i, labels=[100])
        u_o_i_E = w.restrict_to_labels(u_o, labels=[101])
        u_i_E = w.restrict_to_labels(u_i, labels=[101])
        u_o_i_N = w.restrict_to_labels(u_o, labels=[102])
        u_i_N = w.restrict_to_labels(u_i, labels=[102])
        u_o_i_W = w.restrict_to_labels(u_o, labels=[103])
        u_i_W = w.restrict_to_labels(u_i, labels=[103])

        u_o_i_y_S = w.restrict_to_labels(u_o_y, labels=[100])
        u_i_y_S = w.restrict_to_labels(u_i_y, labels=[100])

        u_o_i_x_E = w.restrict_to_labels(u_o_x, labels=[101])
        u_i_x_E = w.restrict_to_labels(u_i_x, labels=[101])

        u_o_i_y_N = w.restrict_to_labels(u_o_y, labels=[102])
        u_i_y_N = w.restrict_to_labels(u_i_y, labels=[102])

        u_o_i_x_W = w.restrict_to_labels(u_o_x, labels=[103])
        u_i_x_W = w.restrict_to_labels(u_i_x, labels=[103])

        return (
            u_o_y_S,
            0 * u_o_y_S,
            (u_o_E + 1),
            0 * u_o_E,
            u_o_y_N,
            0 * u_o_y_N,
            (u_o_W - 1),
            0 * u_o_W,
            (u_o_i_S - u_i_S),
            (u_o_i_y_S - self.e_r * u_i_y_S),
            (u_o_i_E - u_i_E),
            (u_o_i_x_E - self.e_r * u_i_x_E),
            (u_o_i_N - u_i_N),
            (u_o_i_y_N - self.e_r * u_i_y_N),
            (u_o_i_W - u_i_W),
            (u_o_i_x_W - self.e_r * u_i_x_W),
        )

    def functional_operator_bc_0(self, func, x, n, mu, theta):
        res = 1.0 * torch.func.jacrev(func, 0)(x, mu, theta)[..., 1]
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_1(self, func, x, n, mu, theta):
        res = func(x, mu, theta) + 1.0
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_2(self, func, x, n, mu, theta):
        res = 1.0 * torch.func.jacrev(func, 0)(x, mu, theta)[..., 1]
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_3(self, func, x, n, mu, theta):
        res = func(x, mu, theta) - 1.0
        res[1, ...] *= 0.0
        return res

    def functional_operator_bc_100(self, func, x, n, mu, theta):
        u = func(x, mu, theta)
        u0_m_u1 = u[0:1, ...] - u[1:2, ...]
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u0_m_grad_u1 = grad_u[0:1, 1] - self.e_r * grad_u[1:2, 1]

        res = torch.cat((u0_m_u1, grad_u0_m_grad_u1), dim=0)
        return res

    def functional_operator_bc_101(self, func, x, n, mu, theta):
        u = func(x, mu, theta)
        u0_m_u1 = u[0:1, ...] - u[1:2, ...]
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u0_m_grad_u1 = grad_u[0:1, 0] - self.e_r * grad_u[1:2, 0]

        res = torch.cat((u0_m_u1, grad_u0_m_grad_u1), dim=0)
        return res

    def functional_operator_bc_102(self, func, x, n, mu, theta):
        return self.functional_operator_bc_100(func, x, n, mu, theta)

    def functional_operator_bc_103(self, func, x, n, mu, theta):
        u = func(x, mu, theta)
        u0_m_u1 = u[0:1, ...] - u[1:2, ...]
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u0_m_grad_u1 = grad_u[0:1, 0] - self.e_r * grad_u[1:2, 0]

        res = torch.cat((u0_m_u1, grad_u0_m_grad_u1), dim=0)
        return res

    def functional_operator_bc(self) -> OrderedDict:
        return OrderedDict(
            [
                (0, self.functional_operator_bc_0),
                (1, self.functional_operator_bc_1),
                (2, self.functional_operator_bc_2),
                (3, self.functional_operator_bc_3),
                (100, self.functional_operator_bc_100),
                (101, self.functional_operator_bc_101),
                (102, self.functional_operator_bc_102),
                (103, self.functional_operator_bc_103),
            ]
        )


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x_0, _ = x.get_components(label=0)
    x_1, _ = x.get_components(label=1)
    return torch.zeros_like(x_0), torch.zeros_like(x_1)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x_0, _ = x.get_components(label=0)
    x_1, _ = x.get_components(label=1)
    x_2, _ = x.get_components(label=2)
    x_3, _ = x.get_components(label=3)
    x_4, _ = x.get_components(label=100)
    x_5, _ = x.get_components(label=101)
    x_6, _ = x.get_components(label=102)
    x_7, _ = x.get_components(label=103)
    return (
        torch.zeros_like(x_0),
        torch.zeros_like(x_0),
        torch.zeros_like(x_1),
        torch.zeros_like(x_1),
        torch.zeros_like(x_2),
        torch.zeros_like(x_2),
        torch.zeros_like(x_3),
        torch.zeros_like(x_3),
        torch.zeros_like(x_4),
        torch.zeros_like(x_4),
        torch.zeros_like(x_5),
        torch.zeros_like(x_5),
        torch.zeros_like(x_6),
        torch.zeros_like(x_6),
        torch.zeros_like(x_7),
        torch.zeros_like(x_7),
    )


N = 123
NBC = 345
NIC = 456


def test_preconditioning_matrix_system_xmu():
    torch.manual_seed(0)

    domain_mu = []
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_x_in = Square2D([(-0.5, 0.5), (-0.25, 0.25)], is_main_domain=False)
    domain_x.add_subdomain(domain_x_in)

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    space = NNxSpace(
        2,
        0,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=[16, 16, 16],
    )

    # define an ENG precond pinn for balanced model

    pde_balan = BimaterialElectrostaticBalanced(space, f=f_rhs, g=f_bc)

    pinn_balan = NaturalGradientPinnsElliptic(
        pde_balan,
        bc_type="weak",
        bc_weight=30.0,
        one_loss_by_equation=True,
        matrix_regularization=5e-4,
    )

    assert pinn_balan.in_weight == 1.0
    assert pinn_balan.bc_weight == 30.0

    assert pinn_balan.in_weights == [1.0, 1.0]
    assert pinn_balan.bc_weights == [30.0] * 16

    # define an ENG precond pinn for unbalanced model
    in_weights = OrderedDict([(0, 1.0), (1, 25.0)])
    bc_weights = OrderedDict(
        [
            (0, [4.0, 0.0]),
            (1, [9.0, 0.0]),
            (2, [4.0, 0.0]),
            (3, [9.0, 0.0]),
            (100, [25.0, 1.0]),
            (101, [16.0, 1.0]),
            (102, [25.0, 1.0]),
            (103, [16.0, 1.0]),
        ]
    )

    pde_unbal = BimaterialElectrostaticUnbalanced(space, f=f_rhs, g=f_bc)

    pinn_unbal = NaturalGradientPinnsElliptic(
        pde_unbal,
        in_weights=in_weights,
        bc_type="weak",
        bc_weight=30.0,
        bc_weights=bc_weights,
        one_loss_by_equation=True,
        matrix_regularization=5e-4,
    )

    assert pinn_unbal.in_weight == 1.0
    assert pinn_unbal.bc_weight == 30.0

    assert pinn_unbal.in_weights == [1.0, 25.0]
    assert pinn_unbal.bc_weights == [
        30.0 * 4.0,
        30.0 * 0.0,
        30.0 * 9.0,
        30.0 * 0.0,
        30.0 * 4.0,
        30.0 * 0.0,
        30.0 * 9.0,
        30.0 * 0.0,
        30.0 * 25.0,
        30.0 * 1.0,
        30.0 * 16.0,
        30.0 * 1.0,
        30.0 * 25.0,
        30.0 * 1.0,
        30.0 * 16.0,
        30.0 * 1.0,
    ]

    # sample values
    xmu = pinn_balan.sample_all_vars(n_collocation=N, n_bc_collocation=NBC)
    args = pinn_balan.preconditioner.get_args_for_operator(xmu)

    M0 = pinn_balan.preconditioner.compute_preconditioning_matrix(*args)

    M1 = pinn_unbal.preconditioner.compute_preconditioning_matrix(*args)

    assert torch.allclose(M0, M1)

    args_bc = pinn_balan.preconditioner.get_args_for_operator_bc(xmu)

    M0 = pinn_balan.preconditioner.compute_preconditioning_matrix_bc(*args_bc)

    M1 = pinn_unbal.preconditioner.compute_preconditioning_matrix_bc(*args_bc)

    assert torch.allclose(M0, M1)


class LinearizedEulerUnbalanced:
    def __init__(self, space, init, f, g):
        self.space = space
        self.init = init
        self.f = f
        self.g = g

        self.linear = True
        self.residual_size = 2
        self.bc_residual_size = 2
        self.ic_residual_size = 2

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

        return p_t, u_t

    def space_operator(self, w, t, x, mu):
        p, u = w.get_components()
        p_x = self.grad(p, x)
        u_x = self.grad(u, x)

        return u_x, p_x

    def functional_operator(self, func, t, x, mu, theta):
        # space operator
        pu_space = torch.func.jacrev(func, 1)(t, x, mu, theta)
        pu_space = torch.flip(pu_space, (-1,))
        # time operator
        pu_time = torch.func.jacrev(func, 0)(t, x, mu, theta)
        # sum both contributions
        return (pu_space + pu_time).squeeze()

    # Dirichlet conditions
    def bc_operator(self, w, t, x, n, mu):
        p, u = w.get_components()
        return p, u

    def functional_operator_bc(self, func, t, x, n, mu, theta):
        return func(t, x, mu, theta)

    def initial_condition(self, x, mu):
        return self.init(x, mu)

    def functional_operator_ic(self, func, x, mu, theta):
        t = torch.zeros_like(x)
        return func(t, x, mu, theta)


class LinearizedEulerBalanced:
    def __init__(self, space, init, f, g):
        self.space = space
        self.init = init
        self.f = f
        self.g = g

        self.linear = True
        self.residual_size = 2
        self.bc_residual_size = 2
        self.ic_residual_size = 2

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

        return 5.0 * p_t, u_t

    def space_operator(self, w, t, x, mu):
        p, u = w.get_components()
        p_x = self.grad(p, x)
        u_x = self.grad(u, x)

        return 5.0 * u_x, p_x

    def functional_operator(self, func, t, x, mu, theta):
        # space operator
        pu_space = torch.func.jacrev(func, 1)(t, x, mu, theta)
        pu_space = torch.flip(pu_space, (-1,))
        pu_space[0, ...] *= 5.0
        # time operator
        pu_time = 1.0 * torch.func.jacrev(func, 0)(t, x, mu, theta)
        pu_time[0, ...] *= 5.0
        # sum both contributions
        return (pu_space + pu_time).squeeze()

    # Dirichlet conditions
    def bc_operator(self, w, t, x, n, mu):
        p, u = w.get_components()
        return p, 5.0 * u

    def functional_operator_bc(self, func, t, x, n, mu, theta):
        res = 1.0 * func(t, x, mu, theta)
        res[1, ...] *= 5.0
        return res

    def initial_condition(self, x, mu):
        res = self.init(x, mu)
        return res

    def functional_operator_ic(self, func, x, mu, theta):
        t = torch.zeros_like(x)
        res = func(t, x, mu, theta)
        res[1, ...] *= 5.0
        return res


def exact_solution(t, x, mu):
    x = x.get_components()
    D = 0.02
    coeff = 1 / (4 * torch.pi * D) ** 0.5
    p_plus_u = coeff * torch.exp(-((x - t.x - 1) ** 2) / (4 * D))
    p_minus_u = coeff * torch.exp(-((x + t.x - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return torch.cat((p, u), dim=-1)


def initial_solution(x, mu):
    sol = exact_solution(LabelTensor(torch.zeros_like(x.x)), x, mu)
    return sol[..., 0:1], sol[..., 1:2]


def f_rhs_txmu(t, x, mu):
    x = x.get_components()
    return torch.zeros_like(x), torch.zeros_like(x)


def f_bc_txmu(t, x, mu):
    x = x.get_components()
    return torch.zeros_like(x), torch.zeros_like(x)


def test_preconditioning_matrix_system_txmu():
    torch.manual_seed(0)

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

    space = NNxtSpace(
        2,
        0,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=[16, 16, 16],
    )

    # define an ENG precond pinn for balanced model

    pde_balan = LinearizedEulerBalanced(
        space, initial_solution, f=f_rhs_txmu, g=f_bc_txmu
    )

    pinn_balan = NaturalGradientTemporalPinns(
        pde_balan,
        bc_type="weak",
        bc_weight=30.0,
        ic_type="weak",
        ic_weight=300.0,
        one_loss_by_equation=True,
        matrix_regularization=5e-4,
    )

    assert pinn_balan.in_weight == 1.0
    assert pinn_balan.bc_weight == 30.0
    assert pinn_balan.ic_weight == 300.0

    assert pinn_balan.in_weights == [1.0, 1.0]
    assert pinn_balan.bc_weights == [30.0] * 2
    assert pinn_balan.ic_weights == [300.0] * 2

    # define an ENG precond pinn for unbalanced model
    in_weights = [25.0, 1.0]
    bc_weights = [1.0, 25.0]
    ic_weights = [1.0, 25.0]

    pde_unbal = LinearizedEulerUnbalanced(
        space, initial_solution, f=f_rhs_txmu, g=f_bc_txmu
    )

    pinn_unbal = NaturalGradientTemporalPinns(
        pde_unbal,
        in_weights=in_weights,
        bc_type="weak",
        bc_weight=30.0,
        bc_weights=bc_weights,
        ic_type="weak",
        ic_weight=300.0,
        ic_weights=ic_weights,
        one_loss_by_equation=True,
        matrix_regularization=5e-4,
    )

    assert pinn_unbal.in_weight == 1.0
    assert pinn_unbal.bc_weight == 30.0
    assert pinn_unbal.ic_weight == 300.0

    assert pinn_unbal.in_weights == [25.0, 1.0]
    assert pinn_unbal.bc_weights == [30.0, 30.0 * 25]
    assert pinn_unbal.ic_weights == [300.0, 300.0 * 25]

    # sample values
    txmu = pinn_balan.sample_all_vars(
        n_collocation=N, n_bc_collocation=NBC, n_ic_collocation=NIC
    )
    args = pinn_balan.preconditioner.get_args_for_operator(txmu)

    M0 = pinn_balan.preconditioner.compute_preconditioning_matrix(*args)

    M1 = pinn_unbal.preconditioner.compute_preconditioning_matrix(*args)

    assert torch.allclose(M0, M1)

    args_bc = pinn_balan.preconditioner.get_args_for_operator_bc(txmu)

    M0 = pinn_balan.preconditioner.compute_preconditioning_matrix_bc(*args_bc)

    M1 = pinn_unbal.preconditioner.compute_preconditioning_matrix_bc(*args_bc)

    assert torch.allclose(M0, M1)

    args_ic = pinn_balan.preconditioner.get_args_for_operator_ic(txmu)

    M0 = pinn_balan.preconditioner.compute_preconditioning_matrix_ic(*args_ic)

    M1 = pinn_unbal.preconditioner.compute_preconditioning_matrix_ic(*args_ic)

    assert torch.allclose(M0, M1)
