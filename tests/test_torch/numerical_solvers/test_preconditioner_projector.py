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
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
)
from scimba_torch.numerical_solvers.preconditioner_projector import (
    AnagramPreconditionerProjector,
    EnergyNaturalGradientPreconditionerProjector,
    MatrixPreconditionerProjector,
)
from scimba_torch.optimizers.losses import GenericLosses
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 10
N_BC_COLLOC = 11
NB_EPOCHS = 10
NB_EPOCHS_PRECOND = 40


def func_xmu(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return torch.sin(x1) * mu1 * x2


def func_txmu(t: LabelTensor, x: LabelTensor, mu: LabelTensor, j=1000):
    x1 = x.get_components()
    t1 = t.get_components()

    u_J = 5 / 4
    jpi = torch.pi * torch.arange(1, j + 1)[:, None, None]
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


def get_domain_sampler_space_xmu(layer_sizes=[8, 9]):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


def get_domain_sampler_space_txmu(layer_sizes=[8, 9, 8]):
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


def get_domain_sampler_space_xvmu(layer_sizes=[8, 9]):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_v = Circle2D(torch.tensor([0, 0]), 1.0)
    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySampler(domain_v),
            UniformParametricSampler([(1.0, 2.0)]),
        ]
    )
    space = NNxvSpace(
        1, 1, GenericMLP, domain_x, domain_v, sampler, layer_sizes=layer_sizes
    )
    return domain_x, domain_v, sampler, space


def get_domain_sampler_space_system(layer_sizes=[8]):
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)
    domain_mu = []
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    space = NNxSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=layer_sizes)
    return domain_x, sampler, space


class DummyPreconditionerM(MatrixPreconditionerProjector, IdPreconditioner):
    def __init__(self, space, **kwargs):
        super().__init__(space, **kwargs)

    def compute_preconditioning_matrix(self, *args, **kwargs):
        return torch.cat(tuple(arg.x for arg in args), dim=-1)


@pytest.mark.parametrize("has_bc", [True, False])
def test_MatrixPreconditionerProjector(has_bc):
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    DPrec = DummyPreconditionerM(space, has_bc=has_bc)
    proj = CollocationProjector(space, func_xmu)

    data = proj.sample_all_vars(n_collocation=N_COLLOC)
    res = DPrec.compute_preconditioning_matrix(data[0], data[1])
    res_2 = DPrec.get_preconditioning_matrix(data)
    assert torch.all(res == res_2)

    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)

        res = DPrec.compute_preconditioning_matrix(data[2], data[4])
        res_2 = DPrec.get_preconditioning_matrix_bc(data)
        assert torch.all(res == res_2)

    domain_x, sampler, space = get_domain_sampler_space_txmu()

    DPrec = DummyPreconditionerM(space, has_bc=has_bc)
    proj = CollocationProjector(space, func_txmu)

    data = proj.sample_all_vars(n_collocation=N_COLLOC)
    res = DPrec.compute_preconditioning_matrix(data[0], data[1], data[2])
    res_2 = DPrec.get_preconditioning_matrix(data)
    assert torch.all(res == res_2)

    if has_bc:
        tbc, xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=1)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (tbc, xbc, nbc, mubc)

        res = DPrec.compute_preconditioning_matrix(data[3], data[4], data[6])
        res_2 = DPrec.get_preconditioning_matrix_bc(data)
        assert torch.all(res == res_2)

    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()

    DPrec = DummyPreconditionerM(space, has_bc=has_bc)
    proj = CollocationProjector(space, func_xvmu)

    data = proj.sample_all_vars(n_collocation=N_COLLOC)
    res = DPrec.compute_preconditioning_matrix(data[0], data[1], data[2])
    res_2 = DPrec.get_preconditioning_matrix(data)
    assert torch.all(res == res_2)

    if has_bc:
        xnbc, vbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, vbc, nbc, mubc)

        res = DPrec.compute_preconditioning_matrix(data[3], data[4], data[6])
        res_2 = DPrec.get_preconditioning_matrix_bc(data)
        assert torch.all(res == res_2)

    domain_x, sampler, space = get_domain_sampler_space_system()

    DPrec = DummyPreconditionerM(space)
    proj = CollocationProjector(space, func_system)

    data = proj.sample_all_vars(n_collocation=N_COLLOC)
    res = DPrec.compute_preconditioning_matrix(data[0], data[1])
    res_2 = DPrec.get_preconditioning_matrix(data)
    assert torch.all(res == res_2)


@pytest.mark.parametrize("has_bc", [True, False])
@pytest.mark.parametrize("adaptive_matrix_regularization", [False, True])
def test_EnergyNaturalGradientPreconditionerProjector(
    has_bc, adaptive_matrix_regularization
):
    # xmu
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(
        space,
        matrix_regularization=1.0,
        adaptive_matrix_regularization=adaptive_matrix_regularization,
    )
    assert ENGPrec.matrix_regularization == 1.0
    assert ENGPrec.adaptive_matrix_regularization == adaptive_matrix_regularization

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(space, has_bc=has_bc)
    assert isinstance(ENGPrec.matrix_regularization, float)
    assert not ENGPrec.adaptive_matrix_regularization

    proj = CollocationProjector(space, func_xmu)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)

    res_2 = ENGPrec.get_preconditioning_matrix(data)

    if has_bc:
        res_2_bc = ENGPrec.get_preconditioning_matrix_bc(data)
        res_2 += ENGPrec.bc_weight * res_2_bc

    assert isinstance(res_2, torch.Tensor)
    assert res_2.shape == (space.ndof, space.ndof)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.shape == grads.shape
    assert not torch.allclose(preconditioned_grads, grads)

    invSol = torch.linalg.solve(res_2, grads)
    assert torch.allclose(invSol, preconditioned_grads)

    # txmu
    domain_x, sampler, space = get_domain_sampler_space_txmu()

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(space)
    proj = CollocationProjector(space, func_txmu)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    res = ENGPrec.compute_preconditioning_matrix(data[0], data[1], data[2])
    assert isinstance(res, torch.Tensor)
    assert res.shape == (space.ndof, space.ndof)
    res_2 = ENGPrec.get_preconditioning_matrix(data)
    assert isinstance(res_2, torch.Tensor)
    assert res_2.shape == (space.ndof, space.ndof)
    assert torch.all(res == res_2)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.shape == grads.shape
    assert not torch.allclose(preconditioned_grads, grads)

    invSol = torch.linalg.solve(res_2, grads)
    assert torch.allclose(invSol, preconditioned_grads)

    # xvmu
    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(space)
    proj = CollocationProjector(space, func_xvmu)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    res = ENGPrec.compute_preconditioning_matrix(data[0], data[1], data[2])
    assert isinstance(res, torch.Tensor)
    assert res.shape == (space.ndof, space.ndof)
    res_2 = ENGPrec.get_preconditioning_matrix(data)
    assert isinstance(res_2, torch.Tensor)
    assert res_2.shape == (space.ndof, space.ndof)
    assert torch.all(res == res_2)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.shape == grads.shape
    assert not torch.allclose(preconditioned_grads, grads)

    invSol = torch.linalg.solve(res_2, grads)
    assert torch.allclose(invSol, preconditioned_grads)

    # systems
    domain_x, sampler, space = get_domain_sampler_space_system()

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(
        space, nb_components=2, has_bc=has_bc
    )
    proj = CollocationProjector(space, func_system, nb_components=2)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)

    res_2 = ENGPrec.get_preconditioning_matrix(data)
    if has_bc:
        res_2_bc = ENGPrec.get_preconditioning_matrix_bc(data)
        res_2 += ENGPrec.bc_weight * res_2_bc
    assert isinstance(res_2, torch.Tensor)
    assert res_2.shape == (space.ndof, space.ndof)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.shape == grads.shape
    assert not torch.allclose(preconditioned_grads, grads)

    invSol = torch.linalg.solve(res_2, grads)
    assert torch.allclose(invSol, preconditioned_grads)

    # test with only one collocation point
    data = proj.sample_all_vars(n_collocation=1)
    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(1, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)
    left, right = proj.assembly_post_sampling(data)
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.shape == grads.shape
    assert not torch.allclose(preconditioned_grads, grads)


@pytest.mark.parametrize("has_bc", [True, False])
def test_AnagramPreconditionerProjector(has_bc):
    # xmu
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    AnagramPrec = AnagramPreconditionerProjector(
        space, svd_threshold=1.0, nb_components=2
    )
    assert AnagramPrec.svd_threshold == 1.0
    assert AnagramPrec.nb_components == 2

    AnagramPrec = AnagramPreconditionerProjector(space, has_bc=has_bc)
    assert isinstance(AnagramPrec.svd_threshold, float)
    assert isinstance(AnagramPrec.nb_components, int)
    assert AnagramPrec.nb_components == 1

    kwargs = {}
    if has_bc:
        kwargs["losses"] = GenericLosses(
            [("L2 0", torch.nn.MSELoss(), 1.0), ("L2 bc 0", torch.nn.MSELoss(), 10.0)]
        )

    proj = CollocationProjector(space, func_xmu, **kwargs)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)

    if not has_bc:
        res = AnagramPrec.compute_preconditioning_matrix(data[0], data[1])
        assert isinstance(res, torch.Tensor)
        assert res.shape == (N_COLLOC, space.ndof)
        res_2 = AnagramPrec.get_preconditioning_matrix(data)
        assert isinstance(res_2, torch.Tensor)
        assert res_2.shape == (N_COLLOC, space.ndof)
        assert torch.all(res == res_2)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)
    if has_bc:
        right = right + (torch.zeros((N_BC_COLLOC, 1)),)
        left = left + (proj.space.evaluate(data[2], data[4]).w,)

    test = AnagramPrec.assemble_right_member(
        data, left[0 : AnagramPrec.nb_components], right[0 : AnagramPrec.nb_components]
    )
    assert isinstance(test, torch.Tensor)
    shape = sum(left[i].shape[0] for i in range(0, AnagramPrec.nb_components))
    assert test.shape[0] == shape

    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = AnagramPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.squeeze(-1).shape == grads.shape
    assert not torch.allclose(preconditioned_grads.squeeze(-1), grads)

    # txmu
    domain_x, sampler, space = get_domain_sampler_space_txmu()

    AnagramPrec = AnagramPreconditionerProjector(space)
    proj = CollocationProjector(space, func_txmu)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    res = AnagramPrec.compute_preconditioning_matrix(data[0], data[1], data[2])
    assert isinstance(res, torch.Tensor)
    assert res.shape == (N_COLLOC, space.ndof)
    res_2 = AnagramPrec.get_preconditioning_matrix(data)
    assert isinstance(res_2, torch.Tensor)
    assert res_2.shape == (N_COLLOC, space.ndof)
    assert torch.all(res == res_2)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)

    test = AnagramPrec.assemble_right_member(
        data, left[0 : AnagramPrec.nb_components], right[0 : AnagramPrec.nb_components]
    )
    assert isinstance(test, torch.Tensor)
    shape = sum(le.shape[0] for le in left)
    assert test.shape[0] == shape

    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = AnagramPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.squeeze(-1).shape == grads.shape
    assert not torch.allclose(preconditioned_grads.squeeze(-1), grads)

    # xvmu
    domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()

    AnagramPrec = AnagramPreconditionerProjector(space)
    proj = CollocationProjector(space, func_xvmu)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    res = AnagramPrec.compute_preconditioning_matrix(data[0], data[1], data[2])
    assert isinstance(res, torch.Tensor)
    assert res.shape == (N_COLLOC, space.ndof)
    res_2 = AnagramPrec.get_preconditioning_matrix(data)
    assert isinstance(res_2, torch.Tensor)
    assert res_2.shape == (N_COLLOC, space.ndof)
    assert torch.all(res == res_2)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)

    test = AnagramPrec.assemble_right_member(
        data, left[0 : AnagramPrec.nb_components], right[0 : AnagramPrec.nb_components]
    )
    assert isinstance(test, torch.Tensor)
    shape = sum(le.shape[0] for le in left)
    assert test.shape[0] == shape

    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = AnagramPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.squeeze(-1).shape == grads.shape
    assert not torch.allclose(preconditioned_grads.squeeze(-1), grads)

    # system
    domain_x, sampler, space = get_domain_sampler_space_system()

    kwargs = {}
    if has_bc:
        kwargs["losses"] = GenericLosses(
            [
                ("L2 0", torch.nn.MSELoss(), 1.0),
                ("L2 1", torch.nn.MSELoss(), 1.0),
                ("L2 bc 0", torch.nn.MSELoss(), 10.0),
                ("L2 bc 1", torch.nn.MSELoss(), 10.0),
            ]
        )

    AnagramPrec = AnagramPreconditionerProjector(space, nb_components=2, has_bc=has_bc)
    proj = CollocationProjector(space, func_system, nb_components=2, **kwargs)
    data = proj.sample_all_vars(n_collocation=N_COLLOC)

    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)

    if not has_bc:
        res = AnagramPrec.compute_preconditioning_matrix(data[0], data[1])
        assert isinstance(res, torch.Tensor)
        assert res.shape == (N_COLLOC, space.ndof, AnagramPrec.nb_components)
        res_2 = AnagramPrec.get_preconditioning_matrix(data)
        assert isinstance(res_2, torch.Tensor)
        assert res_2.shape == (N_COLLOC, space.ndof, AnagramPrec.nb_components)
        assert torch.all(res == res_2)

    epoch = 0
    left, right = proj.assembly_post_sampling(data)

    if has_bc:
        right = right + (torch.zeros((N_BC_COLLOC, 1)), torch.zeros((N_BC_COLLOC, 1)))
        left = left + proj.space.evaluate(data[2], data[4]).get_components()

    test = AnagramPrec.assemble_right_member(
        data, left[0 : AnagramPrec.nb_components], right[0 : AnagramPrec.nb_components]
    )
    assert isinstance(test, torch.Tensor)
    shape = sum(left[i].shape[0] for i in range(0, AnagramPrec.nb_components))
    assert test.shape[0] == shape

    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = AnagramPrec(epoch, data, grads, left, right)
    assert isinstance(preconditioned_grads, torch.Tensor)
    assert preconditioned_grads.squeeze(-1).shape == grads.shape
    assert not torch.allclose(preconditioned_grads.squeeze(-1), grads)

    # test with only one collocation point
    data = proj.sample_all_vars(n_collocation=1)
    if has_bc:
        xnbc, mubc = proj.space.integrator.bc_sample(N_BC_COLLOC, index_bc=0)
        xbc, nbc = xnbc[0], xnbc[1]
        data = data + (xbc, nbc, mubc)
    left, right = proj.assembly_post_sampling(data)
    if has_bc:
        right = right + (torch.zeros((N_BC_COLLOC, 1)), torch.zeros((N_BC_COLLOC, 1)))
        left = left + proj.space.evaluate(data[2], data[4]).get_components()
    proj.losses.compute_all_losses(left, right)
    proj.losses.loss = proj.losses.compute_full_loss(proj.optimizer, epoch)
    proj.losses.loss.backward(retain_graph=True)
    grads = proj.get_gradient()
    preconditioned_grads = AnagramPrec(epoch, data, grads, left, right)
    assert preconditioned_grads.squeeze(-1).shape == grads.shape
    assert not torch.allclose(preconditioned_grads.squeeze(-1), grads)


def test_EnergyNaturalGradientPreconditioner_matrix_regularization():
    domain_x, sampler, space = get_domain_sampler_space_xmu()

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(
        space, has_bc=True, adaptive_matrix_regularization=False
    )
    assert not ENGPrec.adaptive_matrix_regularization

    assert ENGPrec.matrix_regularization == 1e-6
    ENGPrec.matrix_regularization = 1e-8
    assert ENGPrec.matrix_regularization == 1e-8
    ENGPrec.reset_matrix_regularization()
    assert ENGPrec.matrix_regularization == 1e-6

    assert ENGPrec.adaptive_matrix_regularization_decrease == 0.5
    assert ENGPrec.adaptive_matrix_regularization_increase == 10
    assert ENGPrec.adaptive_matrix_regularization_min == 1e-12

    ENGPrec = EnergyNaturalGradientPreconditionerProjector(
        space,
        has_bc=True,
        adaptive_matrix_regularization=True,
        matrix_regularization=1e-4,
        adaptive_matrix_regularization_decrease=0.1,
        adaptive_matrix_regularization_increase=100,
        adaptive_matrix_regularization_min=5e-6,
    )
    assert ENGPrec.adaptive_matrix_regularization

    assert ENGPrec.matrix_regularization == 1e-4
    ENGPrec.matrix_regularization = 1e-8
    assert ENGPrec.matrix_regularization == 1e-8
    ENGPrec.reset_matrix_regularization()
    assert ENGPrec.matrix_regularization == 1e-4

    assert ENGPrec.adaptive_matrix_regularization_decrease == 0.1
    assert ENGPrec.adaptive_matrix_regularization_increase == 100
    assert ENGPrec.adaptive_matrix_regularization_min == 5e-6

    n_steps, loss_has_decreased = 1, True
    ENGPrec.update_matrix_regularization(n_steps, loss_has_decreased)
    assert ENGPrec.matrix_regularization == 1e-5

    n_steps, loss_has_decreased = 1, True
    ENGPrec.update_matrix_regularization(n_steps, loss_has_decreased)
    assert ENGPrec.matrix_regularization == 5e-6

    n_steps, loss_has_decreased = 2, True
    ENGPrec.update_matrix_regularization(n_steps, loss_has_decreased)
    assert ENGPrec.matrix_regularization == 5e-6

    n_steps, loss_has_decreased = 2, False
    ENGPrec.update_matrix_regularization(n_steps, loss_has_decreased)
    assert ENGPrec.matrix_regularization == 5e-4

    ENGPrec.reset_matrix_regularization()
    assert ENGPrec.matrix_regularization == 1e-4


# @pytest.mark.parametrize("t_p", type_projections)
# def test_CollocationProjector_xmu(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_xmu()
#     opt = {
#         "name": "adam",
#         "optimizer_args": {"lr": 4.5e-3},
#     }
#     projection_data = {
#         "nonlinear": True,
#         "linear": False,
#         "nb_step": 1,
#     }
#     proj = CollocationProjector(
#         space,
#         func_xmu,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         projection_data=projection_data,
#         type_projection=t_p,
#     )
#
#     proj.set_rhs(func_xmu)
#     assert proj.rhs is func_xmu
#
#     assert torch.equal(
#         proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
#     )
#     ndof = proj.get_dof(flag_format="tensor").shape[0]
#
#     x, mu = proj.space.integrator.sample(N_COLLOC)
#     assert proj.metric_matrix(x, mu).shape == (ndof, ndof)
#
#     n = N_COLLOC
#     data = proj.sample_all_vars(n_collocation=n)
#     assert isinstance(data, tuple)
#     assert len(data) == 2
#     assert all(isinstance(ten, LabelTensor) for ten in data)
#     x, mu = data[0], data[1]
#     assert x.shape == (n, domain_x.dim)
#     assert mu.shape == (n, 1)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="all")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     assert left[0].shape == (n, 1)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert left[0].shape == (n, dof_last_layer)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly(flag_scope="all", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     assert left[0].shape == (n, 1)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert left[0].shape == (n, dof_last_layer)
#     assert right[0].shape == (n, 1)
#
#     nb_epochs = NB_EPOCHS
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     # loss0 = proj.losses.loss_history[1]
#     # lossend = proj.losses.loss_history[-1]
#     # assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_CollocationProjector_txmu(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_txmu()
#     opt = {
#         "name": "sgd",
#         "optimizer_args": {"lr": 1.5e-2},
#     }
#     proj = CollocationProjector(
#         space,
#         func_txmu,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         type_projection=t_p,
#     )
#
#     proj.set_rhs(func_txmu)
#     assert proj.rhs is func_txmu
#
#     assert torch.equal(
#         proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
#     )
#     # ndof = proj.get_dof(flag_format = "tensor").shape[0]
#
#     t, x, mu = proj.space.integrator.sample(N_COLLOC)
#     with pytest.raises(NotImplementedError):
#         proj.metric_matrix(x, mu, t=t)
#
#     n = N_COLLOC
#     data = proj.sample_all_vars(n_collocation=n)
#     assert isinstance(data, tuple)
#     assert len(data) == 3
#     assert all(isinstance(ten, LabelTensor) for ten in data)
#     t, x, mu = data[0], data[1], data[2]
#     assert t.shape == (n, 1)
#     assert x.shape == (n, domain_x.dim)
#     assert mu.shape == (n, 0)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="all")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     assert left[0].shape == (n, 1)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert left[0].shape == (n, dof_last_layer)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly(flag_scope="all", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     assert left[0].shape == (n, 1)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert left[0].shape == (n, dof_last_layer)
#     assert right[0].shape == (n, 1)
#
#     nb_epochs = NB_EPOCHS
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     # loss0 = proj.losses.loss_history[1]
#     # lossend = proj.losses.loss_history[-1]
#     # assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     t, x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(t, x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_CollocationProjector_xvmu(t_p):
#     domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()
#     opt = {
#         "name": "adam",
#         "optimizer_args": {"lr": 4.5e-3},
#     }
#     projection_data = {
#         "nonlinear": True,
#         "linear": False,
#         "nb_step": 1,
#     }
#     proj = CollocationProjector(
#         space,
#         func_xvmu,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         projection_data=projection_data,
#         type_projection=t_p,
#     )
#
#     proj.set_rhs(func_xvmu)
#     assert proj.rhs is func_xvmu
#
#     assert torch.equal(
#         proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
#     )
#     ndof = proj.get_dof(flag_format="tensor").shape[0]
#
#     x, v, mu = proj.space.integrator.sample(N_COLLOC)
#     assert proj.metric_matrix(x, mu, v=v).shape == (ndof, ndof)
#
#     n = N_COLLOC
#     data = proj.sample_all_vars(n_collocation=n)
#     assert isinstance(data, tuple)
#     assert len(data) == 3
#     assert all(isinstance(ten, LabelTensor) for ten in data)
#     x, v, mu = data[0], data[1], data[2]
#     assert x.shape == (n, domain_x.dim)
#     assert v.shape == (n, domain_v.dim)
#     assert mu.shape == (n, 1)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="all")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     assert left[0].shape == (n, 1)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert left[0].shape == (n, dof_last_layer)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly(flag_scope="all", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     assert left[0].shape == (n, 1)
#     assert right[0].shape == (n, 1)
#
#     left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 1
#     assert isinstance(left[0], torch.Tensor) and isinstance(right[0], torch.Tensor)
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert left[0].shape == (n, dof_last_layer)
#     assert right[0].shape == (n, 1)
#
#     nb_epochs = NB_EPOCHS
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     # loss0 = proj.losses.loss_history[1]
#     # lossend = proj.losses.loss_history[-1]
#     # assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, v, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, v, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_CollocationProjector_system(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_system()
#     opt = {
#         "name": "sgd",
#         "optimizer_args": {"lr": 1.5e-2},
#     }
#     proj = CollocationProjector(
#         space,
#         func_system,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         nb_components=2,
#         type_projection=t_p,
#     )
#
#     proj.set_rhs(func_system)
#     assert proj.rhs is func_system
#
#     assert torch.equal(
#         proj.get_dof(flag_format="tensor"), proj.space.get_dof(flag_format="tensor")
#     )
#     ndof = proj.get_dof(flag_format="tensor").shape[0]
#
#     x, mu = proj.space.integrator.sample(N_COLLOC)
#     assert proj.metric_matrix(x, mu).shape == (ndof, ndof)
#
#     n = N_COLLOC
#     data = proj.sample_all_vars(n_collocation=n)
#     assert isinstance(data, tuple)
#     assert len(data) == 2
#     assert all(isinstance(ten, LabelTensor) for ten in data)
#     x, mu = data[0], data[1]
#     assert x.shape == (n, domain_x.dim)
#     assert mu.shape == (n, 0)
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="all")
#     assert isinstance(left, tuple) and len(left) == 2
#     assert isinstance(right, tuple) and len(right) == 2
#     assert all(
#         isinstance(le, torch.Tensor)
#         and isinstance(ri, torch.Tensor)
#         and le.shape == (n, 1)
#         and ri.shape == (n, 1)
#         for le, ri in zip(left, right)
#     )
#
#     left, right = proj.assembly_post_sampling(data, flag_scope="except_last_layer")
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 2
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert (isinstance(left[0], torch.Tensor) and
#             (left[0].shape == (n, dof_last_layer)))
#     assert all(isinstance(ri, torch.Tensor) and ri.shape == (n, 1) for ri in right)
#
#     left, right = proj.assembly(flag_scope="all", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 2
#     assert isinstance(right, tuple) and len(right) == 2
#     assert all(
#         isinstance(le, torch.Tensor)
#         and isinstance(ri, torch.Tensor)
#         and le.shape == (n, 1)
#         and ri.shape == (n, 1)
#         for le, ri in zip(left, right)
#     )
#
#     left, right = proj.assembly(flag_scope="except_last_layer", n_collocation=n)
#     assert isinstance(left, tuple) and len(left) == 1
#     assert isinstance(right, tuple) and len(right) == 2
#     dof_last_layer = proj.space.evaluate(*data, False).shape[1]
#     assert (isinstance(left[0], torch.Tensor) and
#             (left[0].shape == (n, dof_last_layer)))
#     assert all(isinstance(ri, torch.Tensor) and ri.shape == (n, 1) for ri in right)
#
#     nb_epochs = NB_EPOCHS
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     # loss0 = proj.losses.loss_history[1]
#     # lossend = proj.losses.loss_history[-1]
#     # assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 2)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_LinearProjector_xmu(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_xmu()
#     opt = {
#         "name": "adam",
#         "optimizer_args": {"lr": 4.5e-3},
#     }
#     projection_data = {
#         "nonlinear": True,
#         "linear": False,
#         "nb_step": 1,
#     }
#     proj = LinearProjector(
#         space,
#         func_xmu,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         projection_data=projection_data,
#         type_projection=t_p,
#     )
#     proj.solve(epochs=10, n_collocation=100, verbose=True)
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_LinearProjector_txmu():
#     domain_x, sampler, space = get_domain_sampler_space_txmu()
#     opt = {
#         "name": "sgd",
#         "optimizer_args": {"lr": 1.5e-2},
#     }
#     proj = LinearProjector(
#         space,
#         func_txmu,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#     )
#     proj.solve(epochs=10, n_collocation=100, verbose=True)
#     t, x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(t, x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_LinearProjector_xvmu():
#     domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()
#     opt = {
#         "name": "adam",
#         "optimizer_args": {"lr": 4.5e-3},
#     }
#     projection_data = {
#         "nonlinear": True,
#         "linear": False,
#         "nb_step": 1,
#     }
#     proj = LinearProjector(
#         space,
#         func_xvmu,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         projection_data=projection_data,
#     )
#     proj.solve(epochs=10, n_collocation=100, verbose=True)
#     x, v, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, v, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_LinearProjector_system(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_system()
#     opt = {
#         "name": "sgd",
#         "optimizer_args": {"lr": 1.5e-2},
#     }
#     proj = LinearProjector(
#         space,
#         func_system,
#         optimizers=OptimizerData(opt),
#         bool_preconditioner=False,
#         nb_components=2,
#         type_projection=t_p,
#     )
#
#     with pytest.raises(NotImplementedError):
#         proj.solve(epochs=10, n_collocation=100, verbose=True)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_NaturalGradientProjector_xmu(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_xmu([10, 10])
#     proj = NaturalGradientProjector(space, func_xmu, type_projection=t_p)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_NaturalGradientProjector_txmu():
#     domain_x, sampler, space = get_domain_sampler_space_txmu([10, 10])
#     proj = NaturalGradientProjector(space, func_txmu)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     t, x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(t, x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_NaturalGradientProjector_xvmu():
#     domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu([10, 10])
#     proj = NaturalGradientProjector(space, func_xvmu)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, v, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, v, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# type_projections = ["L2", "L1", "H1"]
#
#
# @pytest.mark.parametrize("t_p", type_projections)
# def test_NaturalGradientProjector_system(t_p):
#     domain_x, sampler, space = get_domain_sampler_space_system([32])
#     proj = NaturalGradientProjector(
#         space, func_system, nb_components=2, type_projection=t_p
#     )
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 2)
#
#
# def test_AnagramProjector_xmu():
#     domain_x, sampler, space = get_domain_sampler_space_xmu()
#     proj = AnagramProjector(space, func_xmu, svd_threshold=0.5e-4)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_AnagramProjector_txmu():
#     domain_x, sampler, space = get_domain_sampler_space_txmu()
#     proj = AnagramProjector(space, func_txmu, svd_threshold=1e-4)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     t, x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(t, x, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_AnagramProjector_xvmu():
#     domain_x, domain_v, sampler, space = get_domain_sampler_space_xvmu()
#     proj = AnagramProjector(space, func_xvmu, svd_threshold=0.5e-4)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, v, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, v, mu)
#     assert w.shape == (N_COLLOC, 1)
#
#
# def test_AnagramProjector_system():
#     domain_x, sampler, space = get_domain_sampler_space_system()
#     proj = AnagramProjector(space, func_system, svd_threshold=1e-4, nb_components=2)
#
#     nb_epochs = NB_EPOCHS_PRECOND
#     proj.solve(epochs=nb_epochs, n_collocation=100, verbose=False)
#     loss0 = proj.losses.loss_history[1]
#     lossend = proj.losses.loss_history[-1]
#     assert loss0 > lossend
#     assert len(proj.losses.loss_history) == nb_epochs
#
#     x, mu = sampler.sample(N_COLLOC)
#     w = space.evaluate(x, mu)
#     assert w.shape == (N_COLLOC, 2)
