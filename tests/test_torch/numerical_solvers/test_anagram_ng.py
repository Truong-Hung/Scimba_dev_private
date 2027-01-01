# from collections import OrderedDict

# import pytest
import torch

from scimba_torch.numerical_solvers.pinn_preconditioners.anagram_ng import (
    AnagramPreconditioner,
)
from scimba_torch.optimizers.losses import DataLoss

from .test_preconditioner_pinns import (
    get_pde_t_x_mu_system_labels,
    pde_t_x_mu,
    pde_t_x_mu_system,
    pde_x_mu,
    pde_x_mu_mixed,
    pinn_t_x_mu_system,
    pinn_t_x_mu_week_no_precond,
    pinn_x_mu_mixed_week_no_precond,
    pinn_x_mu_week_no_precond,
)


def test_AnagramPreconditioner_pde_x_mu():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    pinn = pinn_x_mu_week_no_precond(pde)

    AnaPrec = AnagramPreconditioner(space, pde, has_bc=True)
    assert AnaPrec.svd_threshold == 1e-6

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    data = pinn.sample_all_vars(n_collocation=n_colloc, n_bc_collocation=n_bc_colloc)

    res = AnaPrec.get_preconditioning_matrix(data)
    assert res.shape == (n_colloc, AnaPrec.ndof)
    res = AnaPrec.get_preconditioning_matrix_bc(data)
    assert res.shape == (n_bc_colloc, AnaPrec.ndof)

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())

    pinn = pinn_x_mu_week_no_precond(
        pde,
        data_losses=[dloss0, dloss1],
        dl_weights=[1.0, 2.0],
    )

    AnaPrec = AnagramPreconditioner(
        space,
        pde,
        has_bc=True,
        dl_weights=dl_weights,
        args_for_dl=[dl.args for dl in pinn.data_losses],
    )

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_AnagramPreconditioner_pde_t_x_mu():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    pde.ic_residual_size = 1

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60

    AnaPrec = AnagramPreconditioner(space, pde, has_bc=True, has_ic=True)
    n_ic_colloc = 60

    pinn = pinn_t_x_mu_week_no_precond(pde)
    data2 = pinn.sample_all_vars(
        n_collocation=n_colloc,
        n_bc_collocation=n_bc_colloc,
        n_ic_collocation=n_ic_colloc,
    )

    res = AnaPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, AnaPrec.ndof)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_AnagramPreconditioner_pde_x_mu_mixed_bc():
    space, pde = pde_x_mu_mixed(0.0, 1.0)
    AnaPrec = AnagramPreconditioner(space, pde, has_bc=True, has_ic=False)

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60

    pinn = pinn_x_mu_mixed_week_no_precond(pde)
    data2 = pinn.sample_all_vars(n_collocation=n_colloc, n_bc_collocation=n_bc_colloc)

    res = AnaPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, AnaPrec.ndof)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_AnagramPreconditioner_pde_t_x_mu_system():
    space, pde = pde_t_x_mu_system()
    pinn = pinn_t_x_mu_system(pde)

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    n_ic_colloc = 60

    AnaPrec = AnagramPreconditioner(space, pde, has_bc=True, has_ic=True)

    data2 = pinn.sample_all_vars(
        n_collocation=n_colloc,
        n_bc_collocation=n_bc_colloc,
        n_ic_collocation=n_ic_colloc,
    )

    res = AnaPrec.get_preconditioning_matrix(data2)
    assert res.shape == (n_colloc, AnaPrec.ndof, 2)
    res = AnaPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, AnaPrec.ndof, 2)
    res = AnaPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, AnaPrec.ndof, 2)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    x = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 0), device=torch.get_default_device())
    u = torch.ones((nd, 2), device=torch.get_default_device())
    args = [[t, x, mu], [2 * t, 2 * x, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())

    pinn = pinn_t_x_mu_system(
        pde,
        data_losses=[dloss0, dloss1],
        dl_weights=[1.0, 2.0],
    )

    AnaPrec = AnagramPreconditioner(
        space,
        pde,
        has_bc=True,
        has_ic=True,
        dl_weights=dl_weights,
        args_for_dl=[dl.args for dl in pinn.data_losses],
    )

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_AnagramPreconditioner_pde_t_x_mu_system_labels():
    space, pde = get_pde_t_x_mu_system_labels()
    pinn = pinn_t_x_mu_system(pde)

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    n_ic_colloc = 60

    AnaPrec = AnagramPreconditioner(space, pde, has_bc=True, has_ic=True)

    data2 = pinn.sample_all_vars(
        n_collocation=n_colloc,
        n_bc_collocation=n_bc_colloc,
        n_ic_collocation=n_ic_colloc,
    )

    res = AnaPrec.get_preconditioning_matrix(data2)
    assert res.shape == (n_colloc, AnaPrec.ndof, 2)
    res = AnaPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, AnaPrec.ndof, 2)
    res = AnaPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, AnaPrec.ndof, 2)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = AnaPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape
