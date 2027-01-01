from collections import OrderedDict
from typing import Callable

import pytest
import torch
import torch.nn as nn

from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.neural_nets.coordinates_based_nets.res_net import GenericResNet
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    PinnsElliptic,
    _check_and_format_weight_argument,
)
from scimba_torch.optimizers.losses import DataLoss, GenericLosses
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

net_types = [GenericMLP, GenericResNet]
activation_types = ["tanh", "adaptative_tanh", "sine", "heaviside", "rational"]


def test__check_and_format_weight_argument():
    res = _check_and_format_weight_argument(3.0)
    assert isinstance(res, list)
    assert all(isinstance(re, float) for re in res)
    assert res == [3.0]

    res = _check_and_format_weight_argument(3)
    assert isinstance(res, list)
    assert all(isinstance(re, float) for re in res)
    assert res == [3.0]

    res = _check_and_format_weight_argument([3.0])
    assert isinstance(res, list)
    assert all(isinstance(re, float) for re in res)
    assert res == [3.0]

    res = _check_and_format_weight_argument([3.0, 3])
    assert isinstance(res, list)
    assert all(isinstance(re, float) for re in res)
    assert res == [3.0, 3.0]

    arg = OrderedDict([(1, [3.0, 5]), (2, 2.0)])
    res = _check_and_format_weight_argument(arg)
    assert isinstance(res, list)
    assert all(isinstance(re, float) for re in res)
    assert res == [3.0, 5.0, 2.0]

    with pytest.raises(TypeError):
        _check_and_format_weight_argument("test")

    with pytest.raises(TypeError):
        arg = OrderedDict([(1, [3.0, 5]), ((2, 3), 2.0)])
        _check_and_format_weight_argument(arg)


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return 2 * mu1 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def domain_x_square():
    return Square2D([(0.0, 1), (0.0, 1)], is_main_domain=True)


def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    return inputs * x1 * (1.0 - x1) * x2 * (1.0 - x2)


def domain_mu_1(a: float, b: float):
    return [(a, b)]


def sampler_x_mu(domain_x, domain_mu):
    return TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )


def space_x_mu(
    net,
    domain_x,
    domain_mu,
    post_processing=None,
    last_layer_has_bias=True,
    activation_type="tanh",
):
    sampler = sampler_x_mu(domain_x, domain_mu)
    if post_processing is None:
        return NNxSpace(
            1,
            1,
            net,
            domain_x,
            sampler,
            layer_sizes=[32],
            last_layer_has_bias=last_layer_has_bias,
            activation_type=activation_type,
        )
    else:
        return NNxSpace(
            1,
            1,
            net,
            domain_x,
            sampler,
            layer_sizes=[32],
            last_layer_has_bias=last_layer_has_bias,
            post_processing=post_processing,
            activation_type=activation_type,
        )


def pde_x_mu(
    net,
    a: float,
    b: float,
    post_processing: Callable | None = None,
    last_layer_has_bias: bool = True,
    activation_type: str = "tanh",
):
    domain_x = domain_x_square()
    domain_mu = domain_mu_1(a, b)
    space = space_x_mu(
        net, domain_x, domain_mu, post_processing, last_layer_has_bias, activation_type
    )
    pde = Laplacian2DDirichletStrongForm(space, f=f_rhs, g=f_bc)
    return space, pde


N_COLLOC = 16
N_BC_COLLOC = 21
N_EPOCHS = 15


def test_alloc_pinns_errors():
    space, pde = pde_x_mu(GenericMLP, 1.0, 2.0)
    pde.residual_size = 1

    with pytest.raises(ValueError):
        PinnsElliptic(pde, in_weights=[1.0, 10], one_loss_by_equation=True)

    pde.residual_size = 2
    with pytest.raises(ValueError):
        PinnsElliptic(pde, in_weights=[1.0, 0.2, 0.3], one_loss_by_equation=True)

    pde.residual_size = 1
    pde.bc_residual_size = 1

    with pytest.raises(ValueError):
        PinnsElliptic(
            pde, bc_type="weak", bc_weights=[1.0, 10], one_loss_by_equation=True
        )

    pde.bc_residual_size = 2
    with pytest.raises(ValueError):
        PinnsElliptic(
            pde, bc_type="weak", bc_weights=[1.0, 10, 200.0], one_loss_by_equation=True
        )

    with pytest.raises(ValueError):
        PinnsElliptic(pde, data_losses=["test", None])

    x1, mu1 = torch.rand((11, 2)), torch.rand((11, 1))
    vals1 = torch.rand((11, 1))
    dl1 = DataLoss((x1, mu1), vals1)
    x2, mu2 = torch.rand((11, 2)), torch.rand((11, 1))
    vals2 = torch.rand((11, 1))
    dl2 = DataLoss((x2, mu2), vals2)
    with pytest.raises(ValueError):
        PinnsElliptic(pde, data_losses=[dl1, dl2], dl_weights=[])

    with pytest.raises(ValueError):
        PinnsElliptic(pde, data_losses=[dl1, dl2], dl_weights=[1.0, 2.0, 3.0])

    space, pde = pde_x_mu(GenericMLP, 1.0, 2.0)

    with pytest.raises(KeyError):
        PinnsElliptic(pde, optimizers="dummy")


@pytest.mark.parametrize("net", net_types)
def test_alloc_pinns(net):
    space, pde = pde_x_mu(net, 1.0, 2.0)
    pinns = PinnsElliptic(pde)

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "strong"
    assert not pinns.one_loss_by_equation

    assert pinns.in_weight == 1.0
    assert pinns.bc_weight == 10.0

    assert pinns.in_weights == [1.0]
    assert pinns.bc_weights == [10.0]

    assert isinstance(pinns.losses, GenericLosses)
    assert len(pinns.losses.losses_names) == 1
    assert pinns.losses.losses_names[0] == "residual"

    assert isinstance(pinns.optimizer, OptimizerData)

    assert isinstance(pinns.data_losses, list) and len(pinns.data_losses) == 0
    assert isinstance(pinns.dl_weights, list) and len(pinns.dl_weights) == 0

    losses = GenericLosses(
        [
            ("residual", torch.nn.MSELoss(), 1.0),
        ],
    )
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 3.5e-2, "betas": (0.9, 0.999)},
    }
    opt = OptimizerData(opt_1)
    pinns = PinnsElliptic(pde, optimizers=opt, losses=losses)
    assert pinns.losses is losses
    assert pinns.optimizer is opt

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinns = PinnsElliptic(pde, data_losses=[dloss0, dloss1], dl_weights=dl_weights)
    assert isinstance(pinns.dl_weights, list) and (len(pinns.dl_weights) == 2)
    assert pinns.dl_weights == dl_weights
    assert isinstance(pinns.data_losses, list) and (len(pinns.data_losses) == 2)
    assert (pinns.data_losses[0] is dloss0) and (pinns.data_losses[1] is dloss1)

    pinns = PinnsElliptic(pde, optimizers="adam")
    assert pinns.optimizer.optimizers[0]["name"] == "adam"

    pinns = PinnsElliptic(pde, optimizers="ssbroyden")
    assert pinns.optimizer.optimizers[0]["name"] == "ssbroyden"


@pytest.mark.parametrize("net", net_types)
def test_alloc_pinns_bc_weak(net):
    space, pde = pde_x_mu(net, 1.0, 2.0)
    pinns = PinnsElliptic(pde, bc_type="weak")

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "weak"
    assert not pinns.one_loss_by_equation

    assert isinstance(pinns.losses, GenericLosses)
    assert len(pinns.losses.losses_names) == 2
    assert pinns.losses.losses_names[0] == "residual"
    assert pinns.losses.losses_names[1] == "bc"

    assert isinstance(pinns.optimizer, OptimizerData)

    theta = pinns.get_dof(flag_scope="all", flag_format="list")
    assert isinstance(theta, list)
    theta = pinns.get_dof(flag_scope="all", flag_format="tensor")
    assert isinstance(theta, torch.Tensor)

    samples = pinns.sample_all_vars(
        n_collocation=N_COLLOC, n_bc_collocation=N_BC_COLLOC
    )
    assert isinstance(samples, tuple)
    assert all(isinstance(sample, LabelTensor) for sample in samples)
    assert len(samples) == 5

    x, mu, xbc, nbc, mubc = pinns.sample_all_vars(
        n_collocation=N_COLLOC, n_bc_collocation=N_BC_COLLOC
    )
    assert torch.equal(pinns.evaluate(x, mu).w, pinns.space.evaluate(x, mu).w)

    L, f = pinns.assembly_post_sampling(samples)
    assert (
        isinstance(L, tuple)
        and all(isinstance(LL, torch.Tensor) for LL in L)
        and len(L) == 2
    )
    assert (
        isinstance(f, tuple)
        and all(isinstance(ff, torch.Tensor) for ff in f)
        and len(f) == 2
    )
    assert (L[0].shape == (N_COLLOC, 1)) and (f[0].shape == (N_COLLOC, 1))
    assert (L[1].shape == (N_BC_COLLOC, 1)) and (f[1].shape == (N_BC_COLLOC, 1))

    L, f = pinns.assembly(n_collocation=N_COLLOC, n_bc_collocation=N_BC_COLLOC)
    assert (
        isinstance(L, tuple)
        and all(isinstance(LL, torch.Tensor) for LL in L)
        and len(L) == 2
    )
    assert (
        isinstance(f, tuple)
        and all(isinstance(ff, torch.Tensor) for ff in f)
        and len(f) == 2
    )
    assert (L[0].shape == (N_COLLOC, 1)) and (f[0].shape == (N_COLLOC, 1))
    assert (L[1].shape == (N_BC_COLLOC, 1)) and (f[1].shape == (N_BC_COLLOC, 1))


@pytest.mark.parametrize("net", net_types)
def test_alloc_pinns_bc_strong(
    net,
):
    space, pde = pde_x_mu(net, 1.0, 2.0, post_processing=post_processing)
    pinns = PinnsElliptic(pde, bc_type="strong")

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "strong"
    assert not pinns.one_loss_by_equation

    assert isinstance(pinns.losses, GenericLosses)
    assert len(pinns.losses.losses_names) == 1
    assert pinns.losses.losses_names[0] == "residual"

    assert isinstance(pinns.optimizer, OptimizerData)

    theta = pinns.get_dof(flag_scope="all", flag_format="list")
    assert isinstance(theta, list)
    theta = pinns.get_dof(flag_scope="all", flag_format="tensor")
    assert isinstance(theta, torch.Tensor)

    samples = pinns.sample_all_vars(n_collocation=N_COLLOC)
    assert isinstance(samples, tuple)
    assert all(isinstance(sample, LabelTensor) for sample in samples)
    assert len(samples) == 2

    x, mu = pinns.sample_all_vars(n_collocation=N_COLLOC)
    assert torch.equal(pinns.evaluate(x, mu).w, pinns.space.evaluate(x, mu).w)

    L, f = pinns.assembly_post_sampling(samples)
    assert (
        isinstance(L, tuple)
        and all(isinstance(LL, torch.Tensor) for LL in L)
        and len(L) == 1
    )
    assert (
        isinstance(f, tuple)
        and all(isinstance(ff, torch.Tensor) for ff in f)
        and len(f) == 1
    )
    assert (L[0].shape == (N_COLLOC, 1)) and (f[0].shape == (N_COLLOC, 1))

    L, f = pinns.assembly(n_collocation=N_COLLOC)
    assert (
        isinstance(L, tuple)
        and all(isinstance(LL, torch.Tensor) for LL in L)
        and len(L) == 1
    )
    assert (
        isinstance(f, tuple)
        and all(isinstance(ff, torch.Tensor) for ff in f)
        and len(f) == 1
    )
    assert (L[0].shape == (N_COLLOC, 1)) and (f[0].shape == (N_COLLOC, 1))


@pytest.mark.parametrize("bc_type", ["weak", "strong"])
@pytest.mark.parametrize("net", net_types)
def test_get_L_GradL(net, bc_type):
    if bc_type == "strong":
        space, pde = pde_x_mu(net, 1.0, 2.0, post_processing=post_processing)
    else:
        space, pde = pde_x_mu(net, 1.0, 2.0)

    pinns = PinnsElliptic(pde, bc_type=bc_type)

    n_collocation = N_COLLOC
    n_bc_collocation = N_BC_COLLOC

    pinns.optimizer.activate_first_optimizer(
        pinns.get_dof(flag_scope="all", flag_format="list")
    )

    data = pinns.sample_all_vars(
        n_collocation=n_collocation, n_bc_collocation=n_bc_collocation
    )

    def closure():
        pinns.optimizer.zero_grad()
        left, right = pinns.assembly_post_sampling(data)
        pinns.losses.compute_all_losses(left, right)
        pinns.losses.loss = pinns.losses.compute_full_loss(pinns.optimizer, 1)
        pinns.losses.loss.backward(retain_graph=True)
        if pinns.bool_preconditioner:
            pinns.compute_preconditioned_gradient(pinns.get_gradient(), 1, data)

        return pinns.losses.loss

    loss = closure()
    gradient = pinns.get_gradient()

    # get current parameters of the nn
    params_vect = pinns.space.get_dof(flag_scope="all", flag_format="tensor")
    # generate a sampling and get func and derivative for that sampling
    Lpinn, GradLpinn = pinns.get_loss_grad_loss(data)
    loss1 = Lpinn(params_vect)
    assert loss1.shape == torch.Size([])
    loss2 = Lpinn(params_vect)
    assert torch.all(loss1 == loss2)
    gradLtheta1 = GradLpinn(params_vect)
    assert gradLtheta1.shape == params_vect.shape
    gradLtheta2 = GradLpinn(params_vect)
    assert torch.all(gradLtheta1 == gradLtheta2)

    loss2 = closure()
    assert torch.allclose(loss, loss2)
    gradient2 = pinns.get_gradient()
    assert torch.allclose(gradient, gradient2)

    # test batch evaluation
    theta = torch.stack(
        (params_vect, torch.zeros_like(params_vect), torch.ones_like(params_vect))
    )
    loss = Lpinn(theta)
    assert loss.shape == torch.Size([theta.shape[0]])
    gradLtheta = GradLpinn(theta)
    assert gradLtheta.shape == theta.shape

    # generate a new sampling and get func and derivative for that sampling
    Lpinn, GradLpinn = pinns.get_loss_grad_loss(
        n_collocation=n_collocation, n_bc_collocation=n_bc_collocation
    )
    loss3 = Lpinn(params_vect)
    assert not torch.all(loss1 == loss3)
    loss4 = Lpinn(params_vect)
    assert torch.all(loss3 == loss4)
    gradLtheta3 = GradLpinn(params_vect)
    assert not torch.all(gradLtheta1 == gradLtheta3)
    gradLtheta4 = GradLpinn(params_vect)
    assert torch.all(gradLtheta3 == gradLtheta4)

    gradient2 = pinns.get_gradient()
    assert torch.allclose(gradient, gradient2)


@pytest.mark.parametrize("bc_type", ["weak", "strong"])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
@pytest.mark.parametrize("net", net_types)
def test_training_pinns(net, bc_type, last_layer_has_bias):
    if bc_type == "strong":
        space, pde = pde_x_mu(
            net,
            1.0,
            2.0,
            post_processing=post_processing,
            last_layer_has_bias=last_layer_has_bias,
        )
    else:
        space, pde = pde_x_mu(net, 1.0, 2.0, last_layer_has_bias=last_layer_has_bias)

    pinns = PinnsElliptic(pde, bc_type=bc_type)

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=True,
    )
    assert len(pinns.losses.loss_history) == N_EPOCHS
    assert not torch.equal(
        torch.tensor(pinns.losses.loss_history[-1]),
        torch.tensor(pinns.losses.loss_history[1]),
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinns = PinnsElliptic(pde, data_losses=[dloss0, dloss1], dl_weights=dl_weights)

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=True,
    )


@pytest.mark.parametrize("activation_type", activation_types)
def test_training_pinns_with_activation(activation_type):
    space, pde = pde_x_mu(
        GenericMLP, 1.0, 2.0, last_layer_has_bias=False, activation_type=activation_type
    )
    pinns = PinnsElliptic(pde, bc_type="weak")

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=True,
    )
    assert len(pinns.losses.loss_history) == N_EPOCHS
    assert not torch.equal(
        torch.tensor(pinns.losses.loss_history[-1]),
        torch.tensor(pinns.losses.loss_history[1]),
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinns = PinnsElliptic(pde, data_losses=[dloss0, dloss1], dl_weights=dl_weights)

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=True,
    )


@pytest.mark.parametrize("bc_type", ["weak", "strong"])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
@pytest.mark.parametrize("net", [GenericMLP])
def test_training_pinns_with_loss_target(net, bc_type, last_layer_has_bias):
    if bc_type == "strong":
        space, pde = pde_x_mu(
            net,
            1.0,
            2.0,
            post_processing=post_processing,
            last_layer_has_bias=last_layer_has_bias,
        )
    else:
        space, pde = pde_x_mu(net, 1.0, 2.0, last_layer_has_bias=last_layer_has_bias)
    pinns = PinnsElliptic(pde, bc_type=bc_type)

    loss_target = 50

    pinns.solve(
        max_epochs=N_EPOCHS,
        loss_target=loss_target,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=False,
    )
    assert len(pinns.losses.loss_history) <= N_EPOCHS
    # assert not torch.equal(
    #     torch.tensor(pinns.losses.loss_history[-1]),
    #     torch.tensor(pinns.losses.loss_history[1]),
    # )
    # assert (
    #     torch.abs(
    #         torch.tensor(pinns.losses.loss_history[-1] - pinns.losses.loss_history[1])
    #     )
    #     > 0.0001
    # )


@pytest.mark.parametrize("net", net_types)
def test_inverseproblem_lap(net):
    torch.manual_seed(0)

    class Inverseproblem(Laplacian2DDirichletStrongForm, nn.Module):
        def __init__(self, space: AbstractApproxSpace, **kwargs):
            super().__init__(space, f=f_rhs, g=f_bc)
            self.beta = nn.Parameter(torch.tensor([0.8]))

        def rhs(self, w, x, mu):
            return (
                self.beta * self.f(x, mu),
                1.2 / (8.0 * torch.pi**2.0) * self.f(x, mu),
            )

        def operator(self, w, x, mu):
            u = w.get_components()
            alpha = mu.get_components()
            u_x, u_y = self.grad(u, x)
            u_xx, _ = self.grad(u_x, x)
            _, u_yy = self.grad(u_y, x)
            return (-alpha * (u_xx + u_yy), u)

    domain_x = Square2D([(0.0, 1), (0.0, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.00001)])]
    )
    space = NNxSpace(1, 1, net, domain_x, sampler, layer_sizes=[10] * 2)
    pde = Inverseproblem(space, f=f_rhs, g=f_bc)

    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 2.5e-2, "betas": (0.9, 0.999)},
    }
    opt = OptimizerData(opt_1)
    losses = GenericLosses(
        [
            ("residual", torch.nn.MSELoss(), 1.0),
            ("data", torch.nn.MSELoss(), 100.0),
            ("bc", torch.nn.MSELoss(), 10.0),
        ],
    )
    pinns = PinnsElliptic(pde, bc_type="weak", optimizers=opt, losses=losses)
    beta0 = pde.beta.clone()
    pinns.solve(epochs=10, n_collocation=20, n_bc_collocation=16, verbose=False)
    assert not torch.allclose(pde.beta, beta0)


if __name__ == "__main__":
    test_alloc_pinns()
    test_alloc_pinns_bc_weak()
    test_alloc_pinns_bc_strong()
    test_inverseproblem_lap()
    print("all tests passed!!!")
