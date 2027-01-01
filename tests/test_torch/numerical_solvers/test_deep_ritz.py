import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Disk2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.deep_ritz import DeepRitzElliptic
from scimba_torch.optimizers.losses import GenericLosses
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletRitzForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    # mu1 = mu.get_components()
    return torch.ones_like(x1)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def test_alloc_deep_ritz_bc_weak():
    domain_x = Disk2D(torch.tensor([0.0, 0.0]), radius=1, is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.00001)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs, g=f_bc)
    ritz = DeepRitzElliptic(pde, bc_type="weak")
    L, f = ritz.assembly(n_collocation=16, n_bc_collocation=16)
    assert len(L) == 2 and len(f) == 2
    assert L[0].shape == (16, 1) and f[0].shape == (16, 1)
    assert "energy" in ritz.losses.losses_dict
    assert "bc" in ritz.losses.losses_dict
    assert len(ritz.losses.losses_dict) == 2


def test_get_L_GradL_weak():
    torch.manual_seed(0)
    domain_x = Disk2D(torch.tensor([0.0, 0.0]), radius=1, is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.0001)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5] * 2)
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs, g=f_bc)
    losses = GenericLosses(
        [
            ("residual", torch.nn.MSELoss(), 1.0),
            ("bc", torch.nn.MSELoss(), 40.0),
        ],
    )
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 3.5e-2, "betas": (0.9, 0.999)},
    }
    opt = OptimizerData(opt_1)
    ritz = DeepRitzElliptic(pde, bc_type="weak", optimizers=opt, losses=losses)
    n_collocation = 20
    n_bc_collocation = 15

    ritz.optimizer.activate_first_optimizer(
        ritz.get_dof(flag_scope="all", flag_format="list")
    )

    data = ritz.sample_all_vars(
        n_collocation=n_collocation, n_bc_collocation=n_bc_collocation
    )

    def closure():
        ritz.optimizer.zero_grad()
        left, right = ritz.assembly_post_sampling(data)

        for i in range(0, len(ritz.losses.losses_names)):
            key = ritz.losses.losses_names[i]
            ritz.losses.call_and_update(key, left[i], right[i])

        ritz.losses.loss = ritz.losses.compute_full_loss(ritz.optimizer, 1)
        ritz.losses.loss.backward(retain_graph=True)
        if ritz.bool_preconditioner:
            ritz.compute_preconditioned_gradient(ritz.get_gradient(), 1, data)

        return ritz.losses.loss

    loss = closure()
    gradient = ritz.get_gradient()

    # get current parameters of the nn
    params_vect = 2 * ritz.space.get_dof(flag_scope="all", flag_format="tensor")
    # generate a sampling and get func and derivative for that sampling
    Lritz, GradLritz = ritz.get_loss_grad_loss(
        n_collocation=n_collocation, n_bc_collocation=n_bc_collocation
    )
    loss1 = Lritz(params_vect)
    assert loss1.shape == torch.Size([])
    loss2 = Lritz(params_vect)
    assert torch.all(loss1 == loss2)
    gradLtheta1 = GradLritz(params_vect)
    assert gradLtheta1.shape == params_vect.shape
    gradLtheta2 = GradLritz(params_vect)
    assert torch.all(gradLtheta1 == gradLtheta2)

    loss2 = closure()
    assert torch.allclose(loss, loss2)
    gradient2 = ritz.get_gradient()
    assert torch.allclose(gradient, gradient2)

    # test batch evaluation
    theta = torch.stack(
        (params_vect, torch.zeros_like(params_vect), torch.ones_like(params_vect))
    )
    loss = Lritz(theta)
    assert loss.shape == torch.Size([theta.shape[0]])
    gradLtheta = GradLritz(theta)
    assert gradLtheta.shape == theta.shape

    # generate a new sampling and get func and derivative for that sampling
    Lritz, GradLritz = ritz.get_loss_grad_loss(
        n_collocation=n_collocation, n_bc_collocation=n_bc_collocation
    )
    loss3 = Lritz(params_vect)
    assert not torch.all(loss1 == loss3)
    loss4 = Lritz(params_vect)
    assert torch.all(loss3 == loss4)
    gradLtheta3 = GradLritz(params_vect)
    assert not torch.all(gradLtheta1 == gradLtheta3)
    gradLtheta4 = GradLritz(params_vect)
    assert torch.all(gradLtheta3 == gradLtheta4)

    gradient2 = ritz.get_gradient()
    assert torch.allclose(gradient, gradient2)


def test_get_L_GradL_strong():
    torch.manual_seed(0)
    domain_x = Disk2D(torch.tensor([0.0, 0.0]), radius=1, is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.0001)])]
    )

    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        r2 = x1**2 + x2**2
        return inputs * (1 - r2)

    space = NNxSpace(
        1,
        1,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=[5] * 2,
        post_processing=post_processing,
    )
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs, g=f_bc)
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
    ritz = DeepRitzElliptic(pde, bc_type="strong", optimizers=opt, losses=losses)
    n_collocation = 20

    ritz.optimizer.activate_first_optimizer(
        ritz.get_dof(flag_scope="all", flag_format="list")
    )

    data = ritz.sample_all_vars(n_collocation=n_collocation)

    def closure():
        ritz.optimizer.zero_grad()
        left, right = ritz.assembly_post_sampling(data)

        for i in range(0, len(ritz.losses.losses_names)):
            key = ritz.losses.losses_names[i]
            ritz.losses.call_and_update(key, left[i], right[i])

        ritz.losses.loss = ritz.losses.compute_full_loss(ritz.optimizer, 1)
        ritz.losses.loss.backward(retain_graph=True)
        if ritz.bool_preconditioner:
            ritz.compute_preconditioned_gradient(ritz.get_gradient(), 1, data)

        return ritz.losses.loss

    loss = closure()
    gradient = ritz.get_gradient()

    # get current parameters of the nn
    params_vect = 2 * ritz.space.get_dof(flag_scope="all", flag_format="tensor")
    # generate a sampling and get func and derivative for that sampling
    Lritz, GradLritz = ritz.get_loss_grad_loss(n_collocation=n_collocation)
    loss1 = Lritz(params_vect)
    assert loss1.shape == torch.Size([])
    loss2 = Lritz(params_vect)
    assert torch.all(loss1 == loss2)
    gradLtheta1 = GradLritz(params_vect)
    assert gradLtheta1.shape == params_vect.shape
    gradLtheta2 = GradLritz(params_vect)
    assert torch.all(gradLtheta1 == gradLtheta2)

    loss2 = closure()
    assert torch.allclose(loss, loss2)
    gradient2 = ritz.get_gradient()
    assert torch.allclose(gradient, gradient2)

    # test batch evaluation
    theta = torch.stack(
        (params_vect, torch.zeros_like(params_vect), torch.ones_like(params_vect))
    )
    loss = Lritz(theta)
    assert loss.shape == torch.Size([theta.shape[0]])
    gradLtheta = GradLritz(theta)
    assert gradLtheta.shape == theta.shape

    # generate a new sampling and get func and derivative for that sampling
    Lritz, GradLritz = ritz.get_loss_grad_loss(n_collocation=n_collocation)
    loss3 = Lritz(params_vect)
    assert not torch.all(loss1 == loss3)
    loss4 = Lritz(params_vect)
    assert torch.all(loss3 == loss4)
    gradLtheta3 = GradLritz(params_vect)
    assert not torch.all(gradLtheta1 == gradLtheta3)
    gradLtheta4 = GradLritz(params_vect)
    assert torch.all(gradLtheta3 == gradLtheta4)

    gradient2 = ritz.get_gradient()
    assert torch.allclose(gradient, gradient2)


def test_training_deep_ritz_weak():
    torch.manual_seed(2)  # Remi: need to re set manual seed to 0
    domain_x = Disk2D(torch.tensor([0.0, 0.0]), radius=1, is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.0001)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[10] * 2)
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs, g=f_bc)

    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 3.5e-2, "betas": (0.9, 0.999)},
    }
    opt = OptimizerData(opt_1)
    ritz = DeepRitzElliptic(pde, bc_type="weak", optimizers=opt)
    ritz.solve(epochs=10, n_collocation=20, n_bc_collocation=12, verbose=False)
    assert (
        torch.abs(
            torch.tensor(ritz.losses.loss_history[-1] - ritz.losses.loss_history[1])
        )
        > 0.0001
    )


def test_training_deep_ritz_strong():
    torch.manual_seed(0)  # Remi: need to re set manual seed to 0
    domain_x = Disk2D(torch.tensor([0.0, 0.0]), radius=1, is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.0001)])]
    )

    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        r2 = x1**2 + x2**2
        return inputs * (1 - r2)

    space = NNxSpace(
        1,
        1,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=[10] * 2,
        post_processing=post_processing,
    )
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs, g=f_bc)

    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 3.5e-2, "betas": (0.9, 0.999)},
    }
    opt = OptimizerData(opt_1)
    ritz = DeepRitzElliptic(pde, bc_type="strong", optimizers=opt)
    ritz.solve(epochs=10, n_collocation=20, verbose=False)
    assert (
        torch.abs(
            torch.tensor(ritz.losses.loss_history[-1] - ritz.losses.loss_history[1])
        )
        > 0.0001
    )


if __name__ == "__main__":
    test_alloc_deep_ritz_bc_weak()
    test_get_L_GradL_weak()
    test_get_L_GradL_strong()
    test_training_deep_ritz_strong()
    test_training_deep_ritz_weak()
    print("all the tests are ok !!")
