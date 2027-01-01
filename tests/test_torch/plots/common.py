from typing import OrderedDict

import torch

from scimba_common.plots.plots_nd import get_parameters_values, get_time_values
from scimba_torch.approximation_space.nn_space import (
    NNxSpace,
    NNxtSpace,
    NNxvSpace,
)
from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.domain.meshless_domain.domain_3d import Cube3D

# from scimba_torch.utils.mapping import Mapping
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySampler,
    UniformVelocitySamplerOnCuboid,
)
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


def domain_x_interval():
    return Segment1D((-1.0, 1.0), is_main_domain=True)


def domain_x_square():
    return Square2D([(0, 1), (0, 1)], is_main_domain=True)


def domain_x_cube():
    return Cube3D([(0, 1), (0, 1), (0, 1)], is_main_domain=True)


def domain_x_cuboid1D():
    return Cuboid([(-1.0, 1.0)], is_main_domain=True)


def domain_x_cuboid2D():
    return Cuboid([(0, 1), (0, 1)], is_main_domain=True)


def domain_v_interval():
    return Segment1D((-1.0, 1.0))


def domain_v_circle():
    return Circle2D([0, 0], 1.0)


def domain_mu_0_params():
    return []


def domain_mu_1_params():
    return [(1.0, 2.0)]


def domain_mu_2_params():
    return [(1.0, 2.0), (1.0, 2.0)]


def get_mu_values(nb_values, domain_mu):
    if (len(domain_mu) == 0) or (nb_values <= 0):
        return []
    res = get_parameters_values("random", domain_mu)
    for _ in range(1, nb_values):
        res.append(get_parameters_values("random", domain_mu)[0])
    return res


def get_domain_mu(nb_params: int):
    if nb_params == 0:
        return domain_mu_0_params()
    if nb_params == 1:
        return domain_mu_1_params()
    if nb_params == 2:
        return domain_mu_2_params()
    return NotImplemented


def get_domain_t(has_time: bool):
    if has_time:
        return (0.0, 1.0)
    else:
        return tuple()


def get_t_values(nb_values, domain_t):
    if nb_values <= 0:
        return []
    return get_time_values(nb_values, domain_t)


def get_domain_v(dim_v: int):
    if dim_v == 0:
        return None
    if dim_v == 1:
        return domain_v_interval()
    if dim_v == 2:
        return domain_v_circle()
    return NotImplemented


def get_v_values(nb_values, domain_v):
    if (nb_values <= 0) or (domain_v is None):
        return []
    sampler = UniformVelocitySampler(domain_v)
    vals = list((sampler.sample(nb_values)).x.detach().cpu().numpy())
    return vals


def sampler_domains(domain_t, domain_x, domain_mu):
    if len(domain_t) == 0:
        return TensorizedSampler(
            [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
        )
    return TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )


def sampler_domains_velocity(domain_t, domain_x, domain_v, domain_mu):
    domain_v_sampler = (
        UniformVelocitySampler(domain_v)
        if isinstance(domain_v, Circle2D)
        else UniformVelocitySamplerOnCuboid(domain_v)
    )
    if len(domain_t) == 0:
        return TensorizedSampler(
            [
                DomainSampler(domain_x),
                domain_v_sampler,
                UniformParametricSampler(domain_mu),
            ]
        )
    return TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            domain_v_sampler,
            UniformParametricSampler(domain_mu),
        ]
    )


def nnxspace(nb_comp: int, domain_x, domain_mu):
    nb_params = len(domain_mu)
    return NNxSpace(
        nb_comp,
        nb_params,
        GenericMLP,
        domain_x,
        sampler_domains(tuple(), domain_x, domain_mu),
        layer_sizes=[20],
    )


def nnxtspace(nb_comp: int, domain_t, domain_x, domain_mu):
    nb_params = len(domain_mu)
    return NNxtSpace(
        nb_comp,
        nb_params,
        GenericMLP,
        domain_x,
        sampler_domains(domain_t, domain_x, domain_mu),
        layer_sizes=[20],
    )


def nnxvspace(nb_comp: int, domain_x, domain_v, domain_mu):
    nb_params = len(domain_mu)
    domain_t = get_domain_t(False)
    return NNxvSpace(
        nb_comp,
        nb_params,
        GenericMLP,
        domain_x,
        domain_v,
        sampler_domains_velocity(domain_t, domain_x, domain_v, domain_mu),
        layer_sizes=[20],
    )


def f_rhs_2d_0params(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    # _ = mu.get_components()
    return (
        8.0
        * torch.pi
        * torch.pi
        * torch.sin(2.0 * torch.pi * x1)
        * torch.sin(2.0 * torch.pi * x2)
    )


def exact_sol_0params(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    # mu1 = mu.get_components()
    return torch.sin(2.0 * torch.pi * x1) * torch.sin(2.0 * torch.pi * x2)


def f_rhs_2d_1params(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return (
        mu1
        * 8.0
        * torch.pi
        * torch.pi
        * torch.sin(2.0 * torch.pi * x1)
        * torch.sin(2.0 * torch.pi * x2)
    )


def exact_sol_1params(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(2.0 * torch.pi * x1) * torch.sin(2.0 * torch.pi * x2)


def f_rhs_2d_2params(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1, mu2 = mu.get_components()
    return (
        mu1
        * mu2
        * 8.0
        * torch.pi
        * torch.pi
        * torch.sin(2.0 * torch.pi * x1)
        * torch.sin(2.0 * torch.pi * x2)
    )


def exact_sol_2params(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1, mu2 = mu.get_components()
    return mu1 * mu2 * torch.sin(2.0 * torch.pi * x1) * torch.sin(2.0 * torch.pi * x2)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def pde_Laplacian2DDirichlet_StrongForm(nbparams=1):
    domain_x = domain_x_square()
    domain_mu = get_domain_mu(nbparams)
    space = nnxspace(1, domain_x, domain_mu)
    if nbparams == 0:
        pde = Laplacian2DDirichletStrongForm(space, f=f_rhs_2d_0params, g=f_bc)
        exact_sol = exact_sol_0params
    elif nbparams == 1:
        pde = Laplacian2DDirichletStrongForm(space, f=f_rhs_2d_1params, g=f_bc)
        exact_sol = exact_sol_1params
    elif nbparams == 2:
        pde = Laplacian2DDirichletStrongForm(space, f=f_rhs_2d_2params, g=f_bc)
        exact_sol = exact_sol_2params
    else:
        return NotImplemented

    return domain_x, domain_mu, exact_sol, pde


def exact_heat1d_1params(t, x, mu):
    x1 = x.get_components()
    t1 = t.get_components()

    return torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def f_rhs_heat1d(w, t, x, mu):
    x1 = x.get_components()
    return 0 * x1


def f_bc_heat1d(w, t, x, n, mu):
    x1 = x.get_components()
    return 0 * x1


def f_ini_heat1d(x, mu):
    t = LabelTensor(0.0 * torch.ones_like(x.x))
    return exact_heat1d_1params(t, x, mu)


def pde_HeatEquation1D_StrongForm():
    domain_x = domain_x_interval()
    domain_mu = get_domain_mu(1)
    domain_t = (0.0, 1.0)
    space = nnxtspace(1, domain_t, domain_x, domain_mu)
    pde = HeatEquation1DStrongForm(
        space, init=f_ini_heat1d, f=f_rhs_heat1d, g=f_bc_heat1d
    )
    exact_sol = exact_heat1d_1params

    return domain_t, domain_x, domain_mu, exact_sol, pde


def exact_rt(t, x, v, mu):
    x_x, x_y = x.get_components()
    v_x, v_y = v.get_components()
    # t_1, = t.get_components()
    return (
        torch.exp(-((x_x - v_x * t) ** 2 * 10))
        * torch.exp(-((x_y - v_y * t) ** 2 * 10))
        * torch.exp(-((v_x - 1.0) ** 2 * 0.01))
        * torch.exp(-((v_y) ** 2 * 0.01))
    )


t_0 = 0.0


def exact_rt_t0(x, v, mu):
    return exact_rt(t_0, x, v, mu)


class BimaterialElectrostatic(StrongFormEllipticPDE):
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


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x_0, _ = x.get_components(label=0)
    x_1, _ = x.get_components(label=1)
    return torch.zeros_like(x_0), torch.zeros_like(x_1)


def f_bc_b(x: LabelTensor, mu: LabelTensor):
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


def pde_BimaterialElectrostatic():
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
    pde = BimaterialElectrostatic(space, f=f_rhs, g=f_bc_b)
    return domain_x, domain_mu, pde
