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
from scimba_torch.numerical_solvers.collocation_projector import (
    ANA_VALUES,
    ENG_VALUES,
    AnagramProjector,
    CollocationProjector,
    LinearProjector,
    NaturalGradientProjector,
)
from scimba_torch.numerical_solvers.preconditioner_projector import (
    AnagramPreconditionerProjector,
    EnergyNaturalGradientPreconditionerProjector,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 10
NB_EPOCHS = 10
NB_EPOCHS_PRECOND = 5

DOMAIN_MU = [(1.0, 2.0)]

PROJECTION_TYPES = ["L2", "L1", "H1"]
NG_ALGOS = ["ENG", "ANaGRAM"]


def func_xmu(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2


def func_txmu(t: LabelTensor, x: LabelTensor, mu: LabelTensor, J=100):
    x1 = x.get_components()
    t1 = t.get_components()

    u_J = 5 / 4
    jpi = torch.pi * torch.arange(1, J + 1)[:, None, None]
    c_j = 2 * (torch.sin(5 * jpi / 8) - torch.sin(3 * jpi / 8)) / jpi

    u_J += torch.sum(
        c_j * torch.exp(-(jpi**2) * t1[None, ...]) * torch.cos(jpi * x1[None, ...]),
        axis=0,
    )

    return u_J


def func_xvmu(x: LabelTensor, v: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    v1, v2 = v.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2 * v1 * v2


def func_system(x: LabelTensor, mu: LabelTensor):
    x = x.get_components()
    D = 0.02
    coeff = 1 / (4 * torch.pi * D) ** 0.5
    p_m1 = coeff * torch.exp(-((x - 1) ** 2) / (4 * D))
    p = p_m1
    u = -p_m1 / 2
    return torch.cat((p, u), dim=-1)


def get_domain_sampler_space_xmu(layer_sizes=[5, 5]):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(DOMAIN_MU)]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


def get_domain_sampler_space_txmu(layer_sizes=[3, 5, 3]):
    domain_x = Segment1D((0, 1), is_main_domain=True)
    t_min, t_max = 1e-3, 1.0
    sampler = TensorizedSampler(
        [
            UniformTimeSampler((t_min, t_max)),
            DomainSampler(domain_x),
            UniformParametricSampler([]),
        ]
    )
    space = NNxtSpace(1, 0, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


def get_domain_sampler_space_xvmu(layer_sizes=[20, 60]):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler(DOMAIN_MU),
        ]
    )
    space = NNxvSpace(
        1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=layer_sizes
    )
    return domain_x, domain_v, sampler, space


def get_domain_sampler_space_system(layer_sizes=[32], last_layer_has_bias=True):
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space = NNxSpace(
        2,
        0,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=layer_sizes,
        last_layer_has_bias=last_layer_has_bias,
    )
    return domain_x, sampler, space


@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_CollocationProjector_xmu(t_p):
    domain_x, sampler, space = get_domain_sampler_space_xmu()
    opt = {
        "name": "adam",
        "optimizer_args": {"lr": 4.5e-3},
    }
    projection_data = {
        "nonlinear": True,
        "linear": False,
        "nb_step": 1,
    }

    proj = CollocationProjector(
        space,
        func_xmu,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        projection_data=projection_data,
        type_projection=t_p,
    )

    proj.set_rhs(func_xmu)
    assert proj.rhs is func_xmu

    assert torch.equal(
        proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
    )
    ndof = proj.get_dof(flag_format="tensor").shape[0]

    x, mu = proj.space.integrator.sample(N_COLLOC)
    assert proj.metric_matrix(x, mu).shape == (ndof, ndof)

    n = N_COLLOC
    data = proj.sample_all_vars(n_collocation=n)
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert all(isinstance(ten, LabelTensor) for ten in data)
    x, mu = data[0], data[1]
    assert x.shape == (n, domain_x.dim)
    assert mu.shape == (n, 1)

    left, right = proj.assembly_post_sampling(data, flag_scope="all")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    assert left[0].shape == (n, 1)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert left[0].shape == (n, dof_last_layer)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly(flag_scope="all", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    assert left[0].shape == (n, 1)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert left[0].shape == (n, dof_last_layer)
    assert right[0].shape == (n, 1)

    nb_epochs = NB_EPOCHS
    proj.solve(epochs=nb_epochs, n_collocation=N_COLLOC, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 1)

    proj = CollocationProjector(
        space,
        func_xmu,
        optimizers="adam",
        bool_preconditioner=False,
        projection_data=projection_data,
        type_projection=t_p,
    )

    assert proj.optimizer.optimizers[0]["name"] == "adam"

    proj = CollocationProjector(
        space,
        func_xmu,
        optimizers="ssbroyden",
        bool_preconditioner=False,
        projection_data=projection_data,
        type_projection=t_p,
    )

    assert proj.optimizer.optimizers[0]["name"] == "ssbroyden"

    with pytest.raises(KeyError):
        proj = CollocationProjector(
            space,
            func_xmu,
            optimizers="dummy",
            bool_preconditioner=False,
            projection_data=projection_data,
            type_projection=t_p,
        )

    with pytest.raises(KeyError):
        proj = CollocationProjector(
            space,
            func_xmu,
            optimizers={"dummy": "dummy"},
            bool_preconditioner=False,
            projection_data=projection_data,
            type_projection=t_p,
        )

    proj.update_parameter_bounds([(0.5, 1.5)])

    with pytest.raises(AssertionError):
        proj.update_parameter_bounds([(0.5, 1.5), (2.0, 3.0)])

    with pytest.raises(AssertionError):
        # try switching the x and mu samplers:
        # should raise an error because the last sampler must be a ParametricSampler
        domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
        sampler = TensorizedSampler(
            [UniformParametricSampler(DOMAIN_MU), DomainSampler(domain_x)]
        )
        space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5, 5])
        proj = CollocationProjector(
            space,
            func_xmu,
            optimizers=OptimizerData(opt),
            bool_preconditioner=False,
            projection_data=projection_data,
            type_projection=t_p,
        )
        proj.update_parameter_bounds([(0.5, 1.5)])


@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_CollocationProjector_txmu(t_p):
    domain_x, sampler, space = get_domain_sampler_space_txmu()
    opt = {
        "name": "sgd",
        "optimizer_args": {"lr": 1.5e-2},
    }
    proj = CollocationProjector(
        space,
        func_txmu,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        type_projection=t_p,
    )

    proj.set_rhs(func_txmu)
    assert proj.rhs is func_txmu

    assert torch.equal(
        proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
    )
    # ndof = proj.get_dof(flag_format = "tensor").shape[0]

    t, x, mu = proj.space.integrator.sample(N_COLLOC)
    with pytest.raises(NotImplementedError):
        proj.metric_matrix(x, mu, t=t)

    n = N_COLLOC
    data = proj.sample_all_vars(n_collocation=n)
    assert isinstance(data, tuple)
    assert len(data) == 3
    assert all(isinstance(ten, LabelTensor) for ten in data)
    t, x, mu = data[0], data[1], data[2]
    assert t.shape == (n, 1)
    assert x.shape == (n, domain_x.dim)
    assert mu.shape == (n, 0)

    left, right = proj.assembly_post_sampling(data, flag_scope="all")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    assert left[0].shape == (n, 1)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert left[0].shape == (n, dof_last_layer)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly(flag_scope="all", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    assert left[0].shape == (n, 1)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert left[0].shape == (n, dof_last_layer)
    assert right[0].shape == (n, 1)

    nb_epochs = NB_EPOCHS
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    assert w.shape == (N_COLLOC, 1)

    proj.update_parameter_bounds([])

    with pytest.raises(AssertionError):
        proj.update_parameter_bounds([(0.5, 1.5), (2.0, 3.0)])


@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_CollocationProjector_xvmu(t_p):
    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()
    opt = {
        "name": "adam",
        "optimizer_args": {"lr": 4.5e-3},
    }
    projection_data = {
        "nonlinear": True,
        "linear": False,
        "nb_step": 1,
    }
    proj = CollocationProjector(
        space,
        func_xvmu,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        projection_data=projection_data,
        type_projection=t_p,
    )

    proj.set_rhs(func_xvmu)
    assert proj.rhs is func_xvmu

    assert torch.equal(
        proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
    )
    ndof = proj.get_dof(flag_format="tensor").shape[0]

    x, v, mu = proj.space.integrator.sample(N_COLLOC)
    assert proj.metric_matrix(x, mu, v=v).shape == (ndof, ndof)

    n = N_COLLOC
    data = proj.sample_all_vars(n_collocation=n)
    assert isinstance(data, tuple)
    assert len(data) == 3
    assert all(isinstance(ten, LabelTensor) for ten in data)
    x, v, mu = data[0], data[1], data[2]
    assert x.shape == (n, domain_x.dim)
    assert v.shape == (n, domain_v.dim)
    assert mu.shape == (n, 1)

    left, right = proj.assembly_post_sampling(data, flag_scope="all")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    assert left[0].shape == (n, 1)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert left[0].shape == (n, dof_last_layer)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly(flag_scope="all", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    assert left[0].shape == (n, 1)
    assert right[0].shape == (n, 1)

    left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 1
    assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert left[0].shape == (n, dof_last_layer)
    assert right[0].shape == (n, 1)

    nb_epochs = NB_EPOCHS
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    x, v, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, v, mu)
    assert w.shape == (N_COLLOC, 1)

    proj.update_parameter_bounds([(0.5, 1.5)])

    with pytest.raises(AssertionError):
        proj.update_parameter_bounds([(0.5, 1.5), (2.0, 3.0)])


@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
@pytest.mark.parametrize("use_loss_target", [True, False])
@pytest.mark.parametrize("last_layer_has_bias", [True, False])
def test_CollocationProjector_system(t_p, use_loss_target, last_layer_has_bias):
    domain_x, sampler, space = get_domain_sampler_space_system(
        last_layer_has_bias=last_layer_has_bias
    )
    opt = {
        "name": "sgd",
        "optimizer_args": {"lr": 1.5e-2},
    }
    proj = CollocationProjector(
        space,
        func_system,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        nb_components=2,
        type_projection=t_p,
    )

    proj.set_rhs(func_system)
    assert proj.rhs is func_system

    assert torch.equal(
        proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
    )
    ndof = proj.get_dof(flag_format="tensor").shape[0]

    x, mu = proj.space.integrator.sample(N_COLLOC)
    assert proj.metric_matrix(x, mu).shape == (ndof, ndof)

    n = N_COLLOC
    data = proj.sample_all_vars(n_collocation=n)
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert all(isinstance(ten, LabelTensor) for ten in data)
    x, mu = data[0], data[1]
    assert x.shape == (n, domain_x.dim)
    assert mu.shape == (n, 0)

    left, right = proj.assembly_post_sampling(data, flag_scope="all")
    assert isinstance(left, tuple) and len(left) == 2
    assert isinstance(right, tuple) and len(right) == 2
    assert all(
        isinstance(le, torch.Tensor)
        and isinstance(ri, torch.Tensor)
        and le.shape == (n, 1)
        and ri.shape == (n, 1)
        for le, ri in zip(left, right)
    )

    left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 2
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert isinstance(left[0], torch.Tensor) and (left[0].shape == (n, dof_last_layer))
    assert all(isinstance(ri, torch.Tensor) and ri.shape == (n, 1) for ri in right)

    left, right = proj.assembly(flag_scope="all", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 2
    assert isinstance(right, tuple) and len(right) == 2
    assert all(
        isinstance(le, torch.Tensor)
        and isinstance(ri, torch.Tensor)
        and le.shape == (n, 1)
        and ri.shape == (n, 1)
        for le, ri in zip(left, right)
    )

    left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
    assert isinstance(left, tuple) and len(left) == 1
    assert isinstance(right, tuple) and len(right) == 2
    dof_last_layer = proj.space.evaluate(*data, False).shape[1]
    assert isinstance(left[0], torch.Tensor) and (left[0].shape == (n, dof_last_layer))
    assert all(isinstance(ri, torch.Tensor) and ri.shape == (n, 1) for ri in right)

    nb_epochs = NB_EPOCHS
    if use_loss_target:
        proj.solve(
            max_epochs=nb_epochs, loss_target=0.2, n_collocation=25, verbose=False
        )
        assert len(proj.losses.loss_history) <= nb_epochs
    else:
        proj.solve(epochs=nb_epochs, n_collocation=25, verbose=False)
        # loss0 = proj.losses.loss_history[1]
        # lossend = proj.losses.loss_history[-1]
        # assert loss0 > lossend
        assert len(proj.losses.loss_history) == nb_epochs

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 2)


@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_LinearProjector_xmu(t_p):
    domain_x, sampler, space = get_domain_sampler_space_xmu()
    opt = {
        "name": "adam",
        "optimizer_args": {"lr": 4.5e-3},
    }
    projection_data = {
        "nonlinear": True,
        "linear": False,
        "nb_step": 1,
    }
    proj = LinearProjector(
        space,
        func_xmu,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        projection_data=projection_data,
        type_projection=t_p,
    )
    proj.solve(epochs=10, n_collocation=100, verbose=True)
    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 1)


def test_LinearProjector_txmu():
    domain_x, sampler, space = get_domain_sampler_space_txmu()
    opt = {
        "name": "sgd",
        "optimizer_args": {"lr": 1.5e-2},
    }
    proj = LinearProjector(
        space,
        func_txmu,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
    )
    proj.solve(epochs=10, n_collocation=100, verbose=True)
    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    assert w.shape == (N_COLLOC, 1)


def test_LinearProjector_xvmu():
    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()
    opt = {
        "name": "adam",
        "optimizer_args": {"lr": 4.5e-3},
    }
    projection_data = {
        "nonlinear": True,
        "linear": False,
        "nb_step": 1,
    }
    proj = LinearProjector(
        space,
        func_xvmu,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        projection_data=projection_data,
    )
    proj.solve(epochs=10, n_collocation=100, verbose=True)
    x, v, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, v, mu)
    assert w.shape == (N_COLLOC, 1)


@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_LinearProjector_system(t_p):
    domain_x, sampler, space = get_domain_sampler_space_system()
    opt = {
        "name": "sgd",
        "optimizer_args": {"lr": 1.5e-2},
    }
    proj = LinearProjector(
        space,
        func_system,
        optimizers=OptimizerData(opt),
        bool_preconditioner=False,
        nb_components=2,
        type_projection=t_p,
    )

    with pytest.raises(NotImplementedError):
        proj.solve(epochs=10, n_collocation=100, verbose=True)


def test_NaturalGradientProjector_init_errors():
    domain_x, sampler, space = get_domain_sampler_space_xmu([10, 10])
    with pytest.raises(ValueError):
        NaturalGradientProjector(space, func_xmu, ng_algo="test")


def _check_preconditioner_type(precond, ng_algo):
    if ng_algo in ENG_VALUES:
        assert isinstance(precond, EnergyNaturalGradientPreconditionerProjector)
    if ng_algo in ANA_VALUES:
        assert isinstance(precond, AnagramPreconditionerProjector)


def test_NaturalGradientProjector_init():
    domain_x, sampler, space = get_domain_sampler_space_xmu([10, 10])
    proj = NaturalGradientProjector(space, func_xmu)
    assert isinstance(proj.preconditioner, EnergyNaturalGradientPreconditionerProjector)

    allvals = ENG_VALUES + ANA_VALUES

    for val in allvals:
        proj = NaturalGradientProjector(
            space,
            func_xmu,
            ng_algo=val,
        )
        _check_preconditioner_type(proj.preconditioner, val)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_NaturalGradientProjector_xmu(ng_algo, t_p):
    domain_x, sampler, space = get_domain_sampler_space_xmu([10, 10])
    proj = NaturalGradientProjector(
        space, func_xmu, type_projection=t_p, ng_algo=ng_algo
    )

    _check_preconditioner_type(proj.preconditioner, ng_algo)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    loss0 = proj.losses.loss_history[1]
    loss_min = min(proj.losses.loss_history)
    assert loss0 >= loss_min
    assert len(proj.losses.loss_history) == nb_epochs

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 1)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
def test_NaturalGradientProjector_txmu(ng_algo):
    domain_x, sampler, space = get_domain_sampler_space_txmu([10, 10])
    proj = NaturalGradientProjector(space, func_txmu, ng_algo=ng_algo)

    _check_preconditioner_type(proj.preconditioner, ng_algo)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    assert w.shape == (N_COLLOC, 1)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
def test_NaturalGradientProjector_xvmu(ng_algo):
    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu([10, 10])
    proj = NaturalGradientProjector(space, func_xvmu, ng_algo=ng_algo)

    _check_preconditioner_type(proj.preconditioner, ng_algo)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    x, v, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, v, mu)
    assert w.shape == (N_COLLOC, 1)


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
@pytest.mark.parametrize("t_p", PROJECTION_TYPES)
def test_NaturalGradientProjector_system(ng_algo, t_p):
    domain_x, sampler, space = get_domain_sampler_space_system([32])
    proj = NaturalGradientProjector(
        space, func_system, nb_components=2, ng_algo=ng_algo, type_projection=t_p
    )

    _check_preconditioner_type(proj.preconditioner, ng_algo)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    loss0 = proj.losses.loss_history[1]
    min_loss = min(proj.losses.loss_history)
    assert loss0 >= min_loss
    assert len(proj.losses.loss_history) == nb_epochs

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 2)


def test_AnagramProjector_xmu():
    domain_x, sampler, space = get_domain_sampler_space_xmu()
    with pytest.warns(FutureWarning):
        proj = AnagramProjector(space, func_xmu, svd_threshold=0.5e-4)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 1)


def test_AnagramProjector_txmu():
    domain_x, sampler, space = get_domain_sampler_space_txmu()
    with pytest.warns(FutureWarning):
        proj = AnagramProjector(space, func_txmu, svd_threshold=1e-4)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    loss0 = proj.losses.loss_history[1]
    loss_min = min(proj.losses.loss_history)
    assert loss0 >= loss_min
    assert len(proj.losses.loss_history) == nb_epochs

    t, x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(t, x, mu)
    assert w.shape == (N_COLLOC, 1)


def test_AnagramProjector_xvmu():
    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()
    with pytest.warns(FutureWarning):
        proj = AnagramProjector(space, func_xvmu, svd_threshold=0.5e-4)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    x, v, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, v, mu)
    assert w.shape == (N_COLLOC, 1)


def test_AnagramProjector_system():
    domain_x, sampler, space = get_domain_sampler_space_system()
    with pytest.warns(FutureWarning):
        proj = AnagramProjector(space, func_system, svd_threshold=1e-4, nb_components=2)

    nb_epochs = NB_EPOCHS_PRECOND
    proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
    # loss0 = proj.losses.loss_history[1]
    # lossend = proj.losses.loss_history[-1]
    # assert loss0 > lossend
    assert len(proj.losses.loss_history) == nb_epochs

    x, mu = sampler.sample(N_COLLOC)
    w = space.evaluate(x, mu)
    assert w.shape == (N_COLLOC, 2)
