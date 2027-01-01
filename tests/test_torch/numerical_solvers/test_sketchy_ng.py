# from collections import OrderedDict

# import pytest
import torch

from scimba_torch.numerical_solvers.pinn_preconditioners.sketchy_ng import (
    SketchyNaturalGradientPreconditioner,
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


def test_SNGPreconditioner_pde_x_mu():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    pinn = pinn_x_mu_week_no_precond(pde)

    SNGPrec = SketchyNaturalGradientPreconditioner(space, pde, has_bc=True)
    assert SNGPrec.tol == 1e-13
    assert isinstance(SNGPrec.t, int) and (SNGPrec.t >= 0) and (SNGPrec.t <= space.ndof)
    assert isinstance(SNGPrec.p, int) and (SNGPrec.p >= 0) and (SNGPrec.p <= space.ndof)
    assert isinstance(SNGPrec.r, int) and (SNGPrec.r >= 0) and (SNGPrec.r <= space.ndof)
    assert not SNGPrec.single_pass

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    data = pinn.sample_all_vars(n_collocation=n_colloc, n_bc_collocation=n_bc_colloc)

    res = SNGPrec.get_preconditioning_matrix(data)
    assert res.shape == (n_colloc, SNGPrec.ndof, 1)
    res = SNGPrec.get_preconditioning_matrix_bc(data)
    assert res.shape == (n_bc_colloc, SNGPrec.ndof, 1)

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = SNGPrec(epoch, data, grads, left, right)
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

    SNGPrec = SketchyNaturalGradientPreconditioner(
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
    preconditioned_grads = SNGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_SNGPreconditioner_pde_t_x_mu():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    pde.ic_residual_size = 1

    SNGPrec = SketchyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    n_ic_colloc = 60

    pinn = pinn_t_x_mu_week_no_precond(pde)
    data2 = pinn.sample_all_vars(
        n_collocation=n_colloc,
        n_bc_collocation=n_bc_colloc,
        n_ic_collocation=n_ic_colloc,
    )

    res = SNGPrec.get_preconditioning_matrix(data2)
    assert res.shape == (n_colloc, SNGPrec.ndof, 1)
    res = SNGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, SNGPrec.ndof, 1)
    res = SNGPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, SNGPrec.ndof, 1)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = SNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_SNGPreconditioner_pde_t_x_mu_mixed_bc():
    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60

    space, pde = pde_x_mu_mixed(0.0, 1.0)
    SNGPrec = SketchyNaturalGradientPreconditioner(
        space, pde, has_bc=True, has_ic=False
    )

    pinn = pinn_x_mu_mixed_week_no_precond(pde)
    data2 = pinn.sample_all_vars(n_collocation=n_colloc, n_bc_collocation=n_bc_colloc)

    res = SNGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, SNGPrec.ndof, 1)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = SNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_SNGPreconditioner_pde_t_x_mu_system():
    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    n_ic_colloc = 60

    space, pde = pde_t_x_mu_system()
    pinn = pinn_t_x_mu_system(pde)
    SNGPrec = SketchyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    data2 = pinn.sample_all_vars(
        n_collocation=30, n_bc_collocation=60, n_ic_collocation=60
    )

    res = SNGPrec.get_preconditioning_matrix(data2)
    assert res.shape == (n_colloc, SNGPrec.ndof, 2)
    res = SNGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, SNGPrec.ndof, 2)
    res = SNGPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, SNGPrec.ndof, 2)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = SNGPrec(epoch, data2, grads, left, right)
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

    SNGPrec = SketchyNaturalGradientPreconditioner(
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
    preconditioned_grads = SNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_EnergyNaturalGradientPreconditioner_pde_t_x_mu_system_labels():
    epoch = 0
    n_colloc = 10
    n_bc_colloc = 10
    n_ic_colloc = 10
    space, pde = get_pde_t_x_mu_system_labels()
    pinn = pinn_t_x_mu_system(pde)

    data2 = pinn.sample_all_vars(
        n_collocation=n_colloc,
        n_bc_collocation=n_bc_colloc,
        n_ic_collocation=n_ic_colloc,
    )

    SNGPrec = SketchyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    nres = SNGPrec.get_preconditioning_matrix(data2)
    assert nres.shape == (n_colloc, SNGPrec.ndof, 2)
    nres_bc = SNGPrec.get_preconditioning_matrix_bc(data2)
    assert nres_bc.shape == (n_bc_colloc, SNGPrec.ndof, 2)
    nres_ic = SNGPrec.get_preconditioning_matrix_ic(data2)
    assert nres_ic.shape == (n_ic_colloc, SNGPrec.ndof, 2)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = SNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.shape
