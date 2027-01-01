from collections import OrderedDict

import matplotlib.pyplot as plt
import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace, NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    PinnsElliptic,
)
from scimba_torch.numerical_solvers.temporal_pde.pinns import (
    TemporalPinns,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.plots.plots_nd import (
    plot_abstract_approx_space,
    plot_abstract_approx_spaces,
)
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


#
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


def get_space_pde_pinn_bimaterial_electrostatic():
    domain_mu = []
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_x_in = Square2D([(-0.5, 0.5), (-0.25, 0.25)], is_main_domain=False)
    domain_x.add_subdomain(domain_x_in)

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    bc_weight = 30.0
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

    space = NNxSpace(
        2,
        0,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=[40, 40],
    )

    pde = BimaterialElectrostatic(space, f=f_rhs, g=f_bc)

    opt = {
        "name": "ssbfgs",
    }

    pinns = PinnsElliptic(
        pde,
        bc_type="weak",
        bc_weight=bc_weight,
        bc_weights=bc_weights,
        optimizers=OptimizerData(opt),
        one_loss_by_equation=True,
    )

    return domain_x, domain_mu, space, pde, pinns


def test_plot_subdomains():
    domain_x, domain_mu, space, pde, pinn = (
        get_space_pde_pinn_bimaterial_electrostatic()
    )

    pinn.solve(epochs=2)

    with pytest.warns():
        plot_abstract_approx_space(
            pinn.space,
            domain_x,
            domain_mu,
            loss=pinn.losses,
            residual=pinn.pde,
            derivatives=["ux", "uy"],
            assemble_labels=[0, 1],
            draw_contours=True,
            n_drawn_contours=20,
            title="Solving Bimaterial Electrostatic",
            loss_groups=["bc"],
            n_visu=20,
        )
        plt.close()

        with pytest.raises(ValueError):
            plot_abstract_approx_space(
                pinn.space,
                domain_x,
                domain_mu,
                loss=pinn.losses,
                residual=pinn.pde,
                derivatives=["ux", "uy"],
                assemble_labels=[0, 1, "test"],
                draw_contours=True,
                n_drawn_contours=20,
                title="Solving Bimaterial Electrostatic",
                loss_groups=["bc"],
                n_visu=20,
            )

    plot_abstract_approx_space(
        pinn.space,
        domain_x,
        domain_mu,
        loss=pinn.losses,
        residual=pinn.pde,
        derivatives=["ux", "uy"],
        components=[{0: 0, 1: 1}],
        draw_contours=True,
        n_drawn_contours=20,
        title="Solving Bimaterial Electrostatic",
        loss_groups=["bc"],
        n_visu=20,
    )
    plt.close()

    plot_abstract_approx_space(
        pinn.space,
        domain_x,
        domain_mu,
        loss=pinn.losses,
        residual=pinn.pde,
        derivatives=["ux", "uy"],
        components=[{0: 0, 1: 1}, 0],
        draw_contours=True,
        n_drawn_contours=20,
        title="Solving Bimaterial Electrostatic",
        loss_groups=["bc"],
        n_visu=20,
    )
    plt.close()

    with pytest.raises(ValueError):
        plot_abstract_approx_space(
            pinn.space,
            domain_x,
            domain_mu,
            loss=pinn.losses,
            residual=pinn.pde,
            derivatives=["ux", "uy"],
            components=["test"],
            draw_contours=True,
            n_drawn_contours=20,
            title="Solving Bimaterial Electrostatic",
            loss_groups=["bc"],
            n_visu=20,
        )


def test_plots_subdomains():
    domain_x, domain_mu, space, pde, pinn = (
        get_space_pde_pinn_bimaterial_electrostatic()
    )

    pinn.solve(epochs=2)

    with pytest.warns():
        plot_abstract_approx_spaces(
            pinn.space,
            domain_x,
            domain_mu,
            loss=pinn.losses,
            residual=pinn.pde,
            derivatives=["ux", "uy"],
            assemble_labels=([0, 1],),
            draw_contours=True,
            n_drawn_contours=20,
            title="Solving Bimaterial Electrostatic",
            loss_groups=["bc"],
            n_visu=20,
        )
        plt.close()

        plot_abstract_approx_spaces(
            pinn.space,
            domain_x,
            domain_mu,
            loss=pinn.losses,
            residual=pinn.pde,
            derivatives=["ux", "uy"],
            assemble_labels=[0, 1],
            draw_contours=True,
            n_drawn_contours=20,
            title="Solving Bimaterial Electrostatic",
            loss_groups=["bc"],
            n_visu=20,
        )
        plt.close()

        with pytest.raises(ValueError):
            plot_abstract_approx_spaces(
                pinn.space,
                domain_x,
                domain_mu,
                loss=pinn.losses,
                residual=pinn.pde,
                derivatives=["ux", "uy"],
                assemble_labels=([0, 1, "test"],),
                draw_contours=True,
                n_drawn_contours=20,
                title="Solving Bimaterial Electrostatic",
                loss_groups=["bc"],
                n_visu=20,
            )

    plot_abstract_approx_spaces(
        pinn.space,
        domain_x,
        domain_mu,
        loss=pinn.losses,
        residual=pinn.pde,
        derivatives=["ux", "uy"],
        components=[{0: 0, 1: 1}],
        draw_contours=True,
        n_drawn_contours=20,
        title="Solving Bimaterial Electrostatic",
        loss_groups=["bc"],
        n_visu=20,
    )
    plt.close()

    plot_abstract_approx_spaces(
        pinn.space,
        domain_x,
        domain_mu,
        loss=pinn.losses,
        residual=pinn.pde,
        derivatives=["ux", "uy"],
        components=([{0: 0, 1: 1}],),
        draw_contours=True,
        n_drawn_contours=20,
        title="Solving Bimaterial Electrostatic",
        loss_groups=["bc"],
        n_visu=20,
    )
    plt.close()

    with pytest.raises(ValueError):
        plot_abstract_approx_spaces(
            pinn.space,
            domain_x,
            domain_mu,
            loss=pinn.losses,
            residual=pinn.pde,
            derivatives=["ux", "uy"],
            components=([{0: 0, 1: 1}], [0]),
            draw_contours=True,
            n_drawn_contours=20,
            title="Solving Bimaterial Electrostatic",
            loss_groups=["bc"],
            n_visu=20,
        )
        plt.close()


class LinearizedEuler:
    def __init__(self, space, init, f, g, **kwargs):
        self.space = space
        self.init = init
        self.f = f
        self.g = g

        self.linear = True
        self.residual_size = 4
        self.bc_residual_size = 8
        self.ic_residual_size = 2

    def grad(self, w, y):
        return self.space.grad(w, y)

    def rhs(
        self, w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor]:
        return self.f(t, x, mu)

    def bc_rhs(
        self,
        w: MultiLabelTensor,
        t: LabelTensor,
        x: LabelTensor,
        n: LabelTensor,
        mu: LabelTensor,
    ) -> tuple[torch.Tensor]:
        return self.g(t, x, mu)

    def time_operator(
        self, w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor]:
        p, u = w.get_components()
        p_t = self.grad(p, t)
        u_t = self.grad(u, t)

        p_t_0 = w.restrict_to_labels(p_t, labels=[0])
        p_t_1 = w.restrict_to_labels(p_t, labels=[1])
        u_t_0 = w.restrict_to_labels(u_t, labels=[0])
        u_t_1 = w.restrict_to_labels(u_t, labels=[1])

        return p_t_0, u_t_0, p_t_1, u_t_1

    def space_operator(
        self, w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor]:
        p, u = w.get_components()
        p_x = self.grad(p, x)
        u_x = self.grad(u, x)

        p_x_0 = w.restrict_to_labels(p_x, labels=[0])
        p_x_1 = w.restrict_to_labels(p_x, labels=[1])
        u_x_0 = w.restrict_to_labels(u_x, labels=[0])
        u_x_1 = w.restrict_to_labels(u_x, labels=[1])

        return u_x_0, p_x_0, u_x_1, p_x_1

    # Dirichlet conditions
    def bc_operator(
        self,
        w: MultiLabelTensor,
        t: LabelTensor,
        x: LabelTensor,
        n: LabelTensor,
        mu: LabelTensor,
    ) -> tuple[torch.Tensor]:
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

    def initial_condition(self, x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
        return self.init(x, mu)


def exact_solution_le(t: LabelTensor, x: LabelTensor, mu: LabelTensor) -> torch.Tensor:
    x = x.get_components()
    D = 0.02
    coeff = 1 / (4 * torch.pi * D) ** 0.5
    p_plus_u = coeff * torch.exp(-((x - t.x - 1) ** 2) / (4 * D))
    p_minus_u = coeff * torch.exp(-((x + t.x - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return torch.cat((p, u), dim=-1)


def initial_solution_le(x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
    sol = exact_solution_le(LabelTensor(torch.zeros_like(x.x)), x, mu)
    return sol[..., 0:1], sol[..., 1:2]


def f_rhs_le(t: LabelTensor, x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
    x_0 = x.get_components(label=0)
    x_1 = x.get_components(label=1)
    return (
        torch.zeros_like(x_0),
        torch.zeros_like(x_0),
        torch.zeros_like(x_1),
        torch.zeros_like(x_1),
    )


def f_bc_le(t: LabelTensor, x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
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


def get_space_pde_pinn_linearized_euler(assembly=False):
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

    bc_weight = 30.0
    ic_weight = 300.0

    space = NNxtSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[64])
    pde = LinearizedEuler(space, initial_solution_le, f_rhs_le, f_bc_le)
    if assembly:
        space = NNxtSpace(4, 0, GenericMLP, domain_x, sampler, layer_sizes=[64])
        pde = LinearizedEulerAssembly(space, initial_solution_lea, f_rhs_lea, f_bc_lea)

    opt_1 = {
        "name": "ssbfgs",
    }

    pinns = TemporalPinns(
        pde,
        bc_type="weak",
        ic_type="weak",
        optimizers=OptimizerData(opt_1),
        bc_weight=bc_weight,
        ic_weight=ic_weight,
        one_loss_by_equation=True,
    )

    return domain_t, domain_x, domain_mu, space, pde, pinns


def test_plots_subdomains_system_no_assembly():
    domain_t, domain_x, domain_mu, space, pde, pinn = (
        get_space_pde_pinn_linearized_euler(False)
    )

    pinn.solve(epochs=2)

    plot_abstract_approx_space(
        pinn.space,
        domain_x,
        domain_mu,
        domain_t,
        loss=pinn.losses,
        residual=pde,
        solution=exact_solution_le,
        error=exact_solution_le,
        # derivatives=["ux", "ut"],
        title="solving LinearizedEuler with TemporalPinns",
        n_visu=20,
    )
    plt.close()

    plot_abstract_approx_spaces(
        pinn.space,
        domain_x,
        domain_mu,
        domain_t,
        loss=pinn.losses,
        residual=pde,
        solution=exact_solution_le,
        error=exact_solution_le,
        # derivatives=["ux", "ut"],
        title="solving LinearizedEuler with TemporalPinns",
        n_visu=20,
    )
    plt.close()


class LinearizedEulerAssembly:
    def __init__(self, space, init, f, g, **kwargs):
        self.space = space
        self.init = init
        self.f = f
        self.g = g

        self.linear = True
        self.residual_size = 4
        self.bc_residual_size = 8
        self.ic_residual_size = 4

    def grad(self, w, y):
        return self.space.grad(w, y)

    def rhs(
        self, w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor]:
        return self.f(t, x, mu)

    def bc_rhs(
        self,
        w: MultiLabelTensor,
        t: LabelTensor,
        x: LabelTensor,
        n: LabelTensor,
        mu: LabelTensor,
    ) -> tuple[torch.Tensor]:
        return self.g(t, x, mu)

    def time_operator(
        self, w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor]:
        p0, u0, p1, u1 = w.get_components()
        p0_t = self.grad(p0, t)
        u0_t = self.grad(u0, t)
        p1_t = self.grad(p1, t)
        u1_t = self.grad(u1, t)

        p_t_0 = w.restrict_to_labels(p0_t, labels=[0])
        p_t_1 = w.restrict_to_labels(p1_t, labels=[1])
        u_t_0 = w.restrict_to_labels(u0_t, labels=[0])
        u_t_1 = w.restrict_to_labels(u1_t, labels=[1])

        return p_t_0, u_t_0, p_t_1, u_t_1

    def space_operator(
        self, w: MultiLabelTensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor]:
        p0, u0, p1, u1 = w.get_components()
        p0_x = self.grad(p0, x)
        u0_x = self.grad(u0, x)
        p1_x = self.grad(p1, x)
        u1_x = self.grad(u1, x)

        p_x_0 = w.restrict_to_labels(p0_x, labels=[0])
        p_x_1 = w.restrict_to_labels(p1_x, labels=[1])
        u_x_0 = w.restrict_to_labels(u0_x, labels=[0])
        u_x_1 = w.restrict_to_labels(u1_x, labels=[1])

        return u_x_0, p_x_0, u_x_1, p_x_1

    # Dirichlet conditions
    def bc_operator(
        self,
        w: MultiLabelTensor,
        t: LabelTensor,
        x: LabelTensor,
        n: LabelTensor,
        mu: LabelTensor,
    ) -> tuple[torch.Tensor]:
        p0, u0, p1, u1 = w.get_components()
        p_0 = w.restrict_to_labels(p1, labels=[0])
        p_1 = w.restrict_to_labels(p0, labels=[1])
        p0_101 = w.restrict_to_labels(p0, labels=[101])
        p1_101 = w.restrict_to_labels(p1, labels=[101])
        u_0 = w.restrict_to_labels(u1, labels=[0])
        u_1 = w.restrict_to_labels(u0, labels=[1])
        u0_101 = w.restrict_to_labels(u0, labels=[101])
        u1_101 = w.restrict_to_labels(u1, labels=[101])
        return p_0, u_0, p_1, u_1, p0_101, u0_101, p1_101, u1_101

    def initial_condition(self, x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
        return self.init(x, mu)


def exact_solution_lea(t: LabelTensor, x: LabelTensor, mu: LabelTensor) -> torch.Tensor:
    sol_0 = exact_solution_le(t, x, mu)
    sol_1 = exact_solution_le(t, x, mu)
    return torch.cat((sol_0, sol_1), dim=-1)


def initial_solution_lea(x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
    t = LabelTensor(torch.zeros_like(x.x), x.labels)

    return exact_solution_lea(t, x, mu)


def f_rhs_lea(t: LabelTensor, x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
    x_0 = x.get_components(label=0)
    x_1 = x.get_components(label=1)
    return (
        torch.zeros_like(x_0),
        torch.zeros_like(x_0),
        torch.zeros_like(x_1),
        torch.zeros_like(x_1),
    )


def f_bc_lea(t: LabelTensor, x: LabelTensor, mu: LabelTensor) -> tuple[torch.Tensor]:
    x_0 = x.get_components(label=0)
    x_1 = x.get_components(label=1)
    # x_100 = x.get_components(label=100)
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
        y[..., 0:1],
        y[..., 1:2],
        y[..., 0:1],
        y[..., 1:2],
    )


def test_plots_subdomains_system_assembly():
    domain_t, domain_x, domain_mu, space, pde, pinn = (
        get_space_pde_pinn_linearized_euler(True)
    )

    pinn.solve(epochs=2)

    plot_abstract_approx_space(
        pinn.space,
        domain_x,
        domain_mu,
        domain_t,
        loss=pinn.losses,
        components=[{0: 0, 1: 2}, {0: 1, 1: 3}],
        residual=pde,
        solution=exact_solution_lea,
        error=exact_solution_lea,
        # derivatives=["ux", "ut"],
        title="solving LinearizedEuler with TemporalPinns",
        n_visu=20,
    )
    plt.close()

    plot_abstract_approx_spaces(
        pinn.space,
        domain_x,
        domain_mu,
        domain_t,
        loss=pinn.losses,
        components=[{0: 0, 1: 2}, {0: 1, 1: 3}],
        residual=pde,
        solution=exact_solution_lea,
        error=exact_solution_lea,
        # derivatives=["ux", "ut"],
        title="solving LinearizedEuler with TemporalPinns",
        n_visu=20,
    )
    plt.close()
