import math
from typing import Callable

import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
)
from scimba_torch.numerical_solvers.preconditioner_projector import (
    EnergyNaturalGradientPreconditionerProjector,
)
from scimba_torch.optimizers.losses import GenericLosses
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.utils.paths import get_filepath_for_save
from scimba_torch.utils.scimba_tensors import LabelTensor


def func_xmu(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2


# def func_txmu(t: LabelTensor, x: LabelTensor, mu: LabelTensor, J=1000):
#     x1 = x.get_components()
#     t1 = t.get_components()
#
#     u_J = 5 / 4
#     jpi = torch.pi * torch.arange(1, J + 1)[:, None, None]
#     c_j = 2 * (torch.sin(5 * jpi / 8) - torch.sin(3 * jpi / 8)) / jpi
#
#     u_J += torch.sum(
#         c_j * torch.exp(-(jpi**2) * t1[None, ...]) * torch.cos(jpi * x1[None, ...]),
#         axis=0,
#     )
#
#     return u_J
#
def func_system(x: LabelTensor, mu: LabelTensor):
    x = x.get_components()
    D = 0.02
    coeff = 1 / (4 * torch.pi * D) ** 0.5
    p_m1 = coeff * torch.exp(-((x - 1) ** 2) / (4 * D))
    p = p_m1
    u = -p_m1 / 2
    return torch.cat((p, u), dim=-1)


def get_domain_sampler_space_xmu(layer_sizes=[20, 60]):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


# def get_domain_sampler_space_txmu(layer_sizes=[20, 40, 20]):
#     domain_x = Segment1D((0, 1), is_main_domain=True)
#     t_min, t_max = 1e-3, 1.0
#     sampler = TensorizedSampler(
#         [
#             UniformTimeSampler((t_min, t_max)),
#             DomainSampler(domain_x),
#             UniformParametricSampler([]),
#         ]
#     )
#     space = NNxtSpace(1, 0, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
#     return domain_x, sampler, space
#
#
def get_domain_sampler_space_system(layer_sizes=[32]):
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    domain_mu = []
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    space = NNxSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


def test_AbstractNonlinearProjector_init_errors():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    with pytest.raises(KeyError):
        CollocationProjector(space, func_xmu, optimizers="dummy")

    with pytest.raises(KeyError):
        CollocationProjector(space, func_xmu, optimizers={"dummy": "dummy"})

    with pytest.raises(TypeError):
        CollocationProjector(space, func_xmu, optimizers=1.0)

    with pytest.raises(TypeError):
        CollocationProjector(space, func_xmu, optimizers=[1.0, {"name": "adam"}])


def test_AbstractNonlinearProjector_init():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu)

    assert proj.space is space
    assert proj.type_projection == "L2"
    assert proj.nb_components == 1
    assert isinstance(proj.losses, GenericLosses)
    assert len(proj.losses.losses_dict) == 1

    assert proj.optimizer.optimizers[0]["name"] == "adam"

    proj = CollocationProjector(space, func_xmu, optimizers="adam")
    assert proj.optimizer.optimizers[0]["name"] == "adam"

    proj = CollocationProjector(space, func_xmu, optimizers="ssbfgs")
    assert proj.optimizer.optimizers[0]["name"] == "ssbfgs"

    proj = CollocationProjector(space, func_xmu, optimizers={"name": "ssbfgs"})
    assert proj.optimizer.optimizers[0]["name"] == "ssbfgs"

    proj = CollocationProjector(
        space, func_xmu, optimizers=[{"name": "adam"}, {"name": "ssbfgs"}]
    )
    assert len(proj.optimizer.optimizers) == 2
    assert proj.optimizer.optimizers[0]["name"] == "adam"
    assert proj.optimizer.optimizers[1]["name"] == "ssbfgs"

    proj = CollocationProjector(
        space, func_xmu, optimizers=OptimizerData({"name": "adam"}, {"name": "ssbfgs"})
    )
    assert len(proj.optimizer.optimizers) == 2
    assert proj.optimizer.optimizers[0]["name"] == "adam"
    assert proj.optimizer.optimizers[1]["name"] == "ssbfgs"

    assert isinstance(proj.training_time, float)
    assert proj.training_time == 0.0
    assert isinstance(proj.training_times, list) and (len(proj.training_times) == 0)

    proj = CollocationProjector(space, func_xmu, type_projection="L1")

    assert proj.space is space
    assert proj.type_projection == "L1"
    assert proj.nb_components == 1
    assert isinstance(proj.losses, GenericLosses)
    assert len(proj.losses.losses_dict) == 1

    proj = CollocationProjector(space, func_xmu, type_projection="H1")

    assert proj.space is space
    assert proj.type_projection == "H1"
    assert proj.nb_components == 1
    assert isinstance(proj.losses, GenericLosses)
    assert len(proj.losses.losses_dict) == 2

    # test with system
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(space, func_system, nb_components=2)

    assert proj.space is space
    assert proj.type_projection == "L2"
    assert proj.nb_components == 2
    assert isinstance(proj.losses, GenericLosses)
    assert len(proj.losses.losses_dict) == 2


def test_AbstractNonlinearProjector_get_gradient():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu)

    with pytest.raises(RuntimeError):
        proj.get_gradient()

    proj.solve(epochs=1, n_collocation=10, verbose=False)

    grads = proj.get_gradient()
    assert isinstance(grads, torch.Tensor)
    assert grads.shape[0] == proj.space.ndof

    # test with system
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(space, func_system, nb_components=2)
    proj.solve(epochs=1, n_collocation=10, verbose=False)

    grads = proj.get_gradient()
    assert isinstance(grads, torch.Tensor)
    assert grads.shape[0] == proj.space.ndof


def test_AbstractNonlinearProjector_set_gradient():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu)

    proj.solve(epochs=3, n_collocation=10, verbose=False)

    grads = proj.get_gradient()

    domain_x, sampler, space2 = get_domain_sampler_space_xmu()
    proj2 = CollocationProjector(space2, func_xmu)
    with pytest.raises(RuntimeError):
        grads2 = proj2.get_gradient()
    with pytest.raises(RuntimeError):
        proj2.set_gradient(grads)

    proj2.solve(epochs=2, n_collocation=10, verbose=False)
    grads2 = proj2.get_gradient()
    assert not torch.all(grads == grads2)

    proj2.set_gradient(grads)
    grads2 = proj2.get_gradient()

    assert torch.all(grads == grads2)


def test_AbstractNonlinearProjector_get_L_GradL():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu)

    res = proj.get_loss_grad_loss()
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert all(isinstance(re, Callable) for re in res)
    L, GradL = res[0], res[1]

    theta = proj.get_dof(flag_scope="all", flag_format="tensor")

    loss1 = L(theta)
    gloss1 = GradL(theta)

    # check shapes
    assert isinstance(loss1, torch.Tensor)
    assert loss1.shape == tuple()
    assert isinstance(gloss1, torch.Tensor)
    assert gloss1.shape == theta.shape

    # check shapes for batched theta
    n = 3
    batched_theta = torch.stack(tuple(theta * i for i in [1.0, 2.0, 3.0]))
    loss2 = L(batched_theta)
    gloss2 = GradL(batched_theta)

    assert isinstance(loss2, torch.Tensor)
    assert loss2.shape == (n,)
    assert isinstance(gloss2, torch.Tensor)
    assert gloss2.shape == (n, theta.shape[0])

    # check that L, GradL are functions, i.e several call with the same arguments
    # give the same result
    loss3 = L(theta)
    gloss3 = GradL(theta)
    assert torch.equal(loss3, loss1)
    assert torch.equal(gloss3, gloss1)

    # check that new sampling is used when re-generating samples
    L, GradL = proj.get_loss_grad_loss()
    loss3 = L(theta)
    gloss3 = GradL(theta)
    assert not torch.equal(loss3, loss1)
    assert not torch.equal(gloss3, gloss1)

    # check that inputs data fixes the sampling
    data = proj.sample_all_vars()
    L, GradL = proj.get_loss_grad_loss(data)
    loss3 = L(theta)
    gloss3 = GradL(theta)
    assert not torch.equal(loss3, loss1)
    assert not torch.equal(gloss3, gloss1)

    L, GradL = proj.get_loss_grad_loss(data)
    loss4 = L(theta)
    gloss4 = GradL(theta)
    assert torch.equal(loss3, loss4)
    assert torch.equal(gloss3, gloss4)

    # test with system
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(space, func_system, nb_components=2)
    L, GradL = proj.get_loss_grad_loss()

    theta = proj.get_dof(flag_scope="all", flag_format="tensor")

    loss1 = L(theta)
    gloss1 = GradL(theta)
    # check shapes
    assert isinstance(loss1, torch.Tensor)
    assert loss1.shape == tuple()
    assert isinstance(gloss1, torch.Tensor)
    assert gloss1.shape == theta.shape


type_projections = ["L2", "L1", "H1"]


@pytest.mark.parametrize("t_p", type_projections)
def test_AbstractNonlinearProjector_solve_nnstep(t_p):
    # no preconditioner, no linesearch
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu, type_projection=t_p)

    with pytest.warns(RuntimeWarning):
        proj.solve_nnstep(epochs=0, n_collocation=10, verbose=False)
        assert proj.best_loss == float("+Inf")
        assert isinstance(proj.losses.loss, torch.Tensor)
        assert proj.losses.loss.item() == proj.best_loss

    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss

    assert proj.training_time > 0.0
    assert len(proj.training_times) == 0

    saved_training_time = proj.training_time
    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False, bool_time=True)
    assert proj.training_time > saved_training_time
    assert len(proj.training_times) == 1 and proj.training_times[0] < proj.training_time

    proj.solve_nnstep(
        first_call=False, epochs=1, n_collocation=10, verbose=False, bool_time=True
    )
    assert (
        len(proj.training_times) == 2 and proj.training_times[-1] < proj.training_time
    )

    # no preconditioner, armijo linesearch
    domain_x, sampler, space = get_domain_sampler_space_xmu()
    proj = CollocationProjector(space, func_xmu, type_projection=t_p)

    opt_1 = {"name": "sgd", "optimizer_args": {"lr": 1e-2}}
    opt_2 = {"name": "sgd", "optimizer_args": {"lr": 1e-2}, "switch_at_epoch": 10}
    proj.optimizer = OptimizerData(opt_1, opt_2)
    proj.bool_linesearch = True
    proj.type_linesearch = "armijo"

    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss

    # no preconditioner, logarithmic_grid linesearch
    proj.type_linesearch = "logarithmic_grid"

    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss

    proj.data_linesearch["M"] = 2
    proj.default_lr = float("+Inf")
    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)

    proj.solve_nnstep(epochs=1, n_collocation=10, first_call=False, verbose=False)

    assert not math.isinf(proj.losses.loss.item())
    assert not math.isnan(proj.losses.loss.item())

    proj.solve_nnstep(epochs=10, n_collocation=10, first_call=True, verbose=False)

    # Id preconditioner, no linesearch
    domain_x, sampler, space = get_domain_sampler_space_xmu()
    proj = CollocationProjector(space, func_xmu, type_projection=t_p)

    opt_1 = {"name": "sgd", "optimizer_args": {"lr": 1e-2}}
    proj.optimizer = OptimizerData(opt_1)
    proj.bool_linesearch = False
    proj.bool_preconditioner = True

    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss

    # preconditioner, armijo linesearch
    domain_x, sampler, space = get_domain_sampler_space_xmu()
    proj = CollocationProjector(space, func_xmu, type_projection=t_p)

    opt_1 = {"name": "sgd", "optimizer_args": {"lr": 1e-2}}
    proj.optimizer = OptimizerData(opt_1)
    proj.bool_linesearch = True
    proj.type_linesearch = "armijo"
    proj.bool_preconditioner = True
    proj.preconditioner = EnergyNaturalGradientPreconditionerProjector(
        space, has_bc=False
    )

    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss

    # test with system
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(
        space, func_system, nb_components=2, type_projection=t_p
    )
    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss

    # system, preconditioner, armijo linesearch
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(
        space, func_system, nb_components=2, type_projection=t_p
    )

    opt_1 = {"name": "sgd", "optimizer_args": {"lr": 1e-2}}
    proj.optimizer = OptimizerData(opt_1)
    proj.bool_linesearch = True
    proj.type_linesearch = "armijo"
    proj.bool_preconditioner = True
    proj.preconditioner = EnergyNaturalGradientPreconditionerProjector(
        space, has_bc=False
    )

    proj.solve_nnstep(epochs=1, n_collocation=10, verbose=False)
    assert proj.best_loss < float("+Inf")
    assert isinstance(proj.losses.loss, torch.Tensor)
    assert proj.losses.loss.item() == proj.best_loss


type_projections = ["L2", "L1", "H1"]


@pytest.mark.parametrize("t_p", type_projections)
def test_AbstractNonlinearProjector_solve_linearstep(t_p):
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu, type_projection=t_p)

    proj.solve_linearstep()

    # test with system
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(
        space, func_system, nb_components=2, type_projection=t_p
    )

    with pytest.raises(NotImplementedError):
        proj.solve_linearstep()


type_projections = ["L2", "L1", "H1"]


@pytest.mark.parametrize("t_p", type_projections)
def test_AbstractNonlinearProjector_solve(t_p):
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    NB_STEPS = 10
    NB_EPOCHS = 5
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 2.5e-3},
    }
    default_opt = OptimizerData(opt_1)
    projection_data = {
        "nonlinear": True,
        "linear": True,
        "nb_step": NB_STEPS,
    }
    ridge_for_linear = 1e-6

    proj = CollocationProjector(
        space,
        func_xmu,
        optimizers=default_opt,
        bool_preconditioner=False,
        projection_data=projection_data,
        ridge_for_linear=ridge_for_linear,
        type_projection=t_p,
    )

    proj.solve(epochs=NB_EPOCHS, n_collocation=100, verbose=False, bool_time=True)

    loss0 = proj.losses.loss_history[1]
    min_loss = min(proj.losses.loss_history)
    assert loss0 > min_loss
    assert len(proj.losses.loss_history) == NB_EPOCHS * NB_STEPS

    assert proj.training_time > 0.0
    assert len(proj.training_times) == NB_EPOCHS * NB_STEPS

    # test with system and no linear step
    domain_x, sampler, space = get_domain_sampler_space_system()

    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 2.5e-3},
    }
    default_opt = OptimizerData(opt_1)
    projection_data = {"nonlinear": True, "linear": False, "nb_step": 1}

    proj = CollocationProjector(
        space,
        func_system,
        nb_components=2,
        optimizers=default_opt,
        bool_preconditioner=False,
        projection_data=projection_data,
        type_projection=t_p,
    )

    proj.solve(epochs=5, n_collocation=10, verbose=True)


def test_AbstractNonlinearProjector_make_tuple():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu)

    data = proj.sample_all_vars(n_collocation=10)
    args = [data[0], data[1]]
    u = proj.space.evaluate(*args, True)
    left = proj.make_tuple(u.get_components())
    assert isinstance(left, tuple)
    assert len(left) == 1

    # test with system
    domain_x, sampler, space = get_domain_sampler_space_system()
    proj = CollocationProjector(space, func_system, nb_components=2)
    data = proj.sample_all_vars(n_collocation=10)
    args = [data[0], data[1]]
    u = proj.space.evaluate(*args, True)
    left = proj.make_tuple(u.get_components())
    assert isinstance(left, tuple)
    assert len(left) == 2


def get_collocation_projector_xmu():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    proj = CollocationProjector(space, func_xmu)

    return space, sampler, proj


def test_AbstractNonlinearProjector_dict_for_save():
    _, _, proj = get_collocation_projector_xmu()
    proj.solve(epochs=2, n_collocation=10, bool_time=True)
    state_dict = proj.dict_for_save()
    assert "space" in state_dict
    assert "losses" in state_dict
    assert "best_loss" in state_dict
    assert state_dict["best_loss"] == proj.best_loss
    assert "optimizer" in state_dict
    assert "training_time" in state_dict
    assert state_dict["training_time"] > 0.0
    assert "training_times" in state_dict
    assert len(state_dict["training_times"]) == 2


def test_AbstractNonlinearProjector_load_from_dict():
    _, _, proj = get_collocation_projector_xmu()
    proj.solve(epochs=2, n_collocation=10, bool_time=True)
    state_dict = proj.dict_for_save()

    _, _, proj2 = get_collocation_projector_xmu()
    assert proj2.best_loss == float("+Inf")

    proj2.load_from_dict(state_dict)
    assert proj2.best_loss == proj.best_loss
    assert proj2.training_time > 0.0

    state_dict = {}
    with pytest.warns(RuntimeWarning):
        proj2.load_from_dict(state_dict)


def test_AbstractNonlinearProjector_save_load():
    _, _, proj = get_collocation_projector_xmu()
    proj.solve(epochs=2, n_collocation=10, verbose=True)
    proj.save(__file__)
    params = proj.space.get_dof(flag_format="tensor")
    params_best = proj.space.get_dof(flag_format="tensor")

    expected_location = get_filepath_for_save(__file__)
    assert expected_location.is_file()

    _, _, proj2 = get_collocation_projector_xmu()
    res = proj2.load(__file__)
    assert res
    params2 = proj2.space.get_dof(flag_format="tensor")

    assert torch.all(params == params2)

    params2_best = proj2.space.get_dof(flag_format="tensor")

    assert torch.all(params_best == params2_best)

    # test load on cpu a projector trained on GPU
    device_save = torch.get_default_device()
    torch.set_default_device("cpu")
    print("default torch device: ", torch.get_default_device())
    _, _, proj3 = get_collocation_projector_xmu()
    res = proj3.load(__file__)
    assert res
    assert proj3.losses.get_full_loss().device == torch.get_default_device()
    proj3.solve(epochs=2, n_collocation=10, verbose=True)
    # save it on cpu
    proj3.save(__file__)
    torch.set_default_device(device_save)
    print("default torch device: ", torch.get_default_device())
    # load it on GPU
    _, _, proj4 = get_collocation_projector_xmu()
    res = proj4.load(__file__)
    assert res
    assert proj4.losses.get_full_loss().device == torch.get_default_device()
    proj4.solve(epochs=2, n_collocation=10, verbose=True)

    expected_location.unlink()

    with pytest.warns(RuntimeWarning):
        res = proj2.load(__file__)
        assert not res


#
# if __name__ == "__main__":
#     test_AbstractNonlinearProjector_solve()
