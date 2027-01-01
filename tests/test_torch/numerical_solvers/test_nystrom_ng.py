# from collections import OrderedDict

# import warnings
import pytest
import torch

from scimba_torch.numerical_solvers.pinn_preconditioners.nystrom_ng import (
    NystromNaturalGradientPreconditioner,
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


def test_NNGPreconditioner_unflatten():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    NNGPrec = NystromNaturalGradientPreconditioner(space, pde, has_bc=True)

    theta = NNGPrec.get_formatted_current_theta()
    theta_vec = NNGPrec.space.get_dof(flag_scope="all", flag_format="tensor")
    res = NNGPrec._unflatten(theta_vec)

    assert isinstance(res, dict)
    assert all((key in res) for key in theta)
    assert all((key in theta) for key in res)
    assert all(torch.all(res[key] == theta[key]) for key in theta)


def test_NNGPreconditioner_init():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    NNGPrec = NystromNaturalGradientPreconditioner(space, pde, has_bc=True)
    assert NNGPrec.eps == torch.finfo(torch.get_default_dtype()).eps
    assert NNGPrec.p == space.ndof
    assert (
        isinstance(NNGPrec.ell, int)
        and (NNGPrec.ell >= 0)
        and (NNGPrec.ell <= space.ndof)
    )
    assert not NNGPrec.matrix_free
    assert not NNGPrec.debug
    assert isinstance(NNGPrec.F, dict)
    assert isinstance(NNGPrec.vectorized_F, dict)
    assert NNGPrec.has_bc
    assert isinstance(NNGPrec.F_bc, dict)
    assert isinstance(NNGPrec.vectorized_F_bc, dict)

    assert not NNGPrec.has_ic

    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)

    NNGPrec = NystromNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)
    assert NNGPrec.has_ic
    assert isinstance(NNGPrec.F_ic, dict)
    assert isinstance(NNGPrec.vectorized_F_ic, dict)

    with pytest.warns(UserWarning):
        NNGPrec = NystromNaturalGradientPreconditioner(
            space, pde, has_bc=True, has_ic=True, matrix_free=True, debug=True
        )
        assert NNGPrec.matrix_free
        assert NNGPrec.debug

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    xy = torch.ones((nd, 2), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[xy, mu], [2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    data_losses = [dloss0, dloss1]

    with pytest.raises(NotImplementedError):
        NystromNaturalGradientPreconditioner(
            space,
            pde,
            has_bc=True,
            dl_weights=dl_weights,
            args_for_dl=[dl.args for dl in data_losses],
            matrix_free=True,
        )


def test_NNGPreconditioner_pde_x_mu():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    pinn = pinn_x_mu_week_no_precond(pde)

    with pytest.warns(UserWarning):
        NNGPrec = NystromNaturalGradientPreconditioner(
            space, pde, has_bc=True, debug=True
        )

    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    data = pinn.sample_all_vars(n_collocation=n_colloc, n_bc_collocation=n_bc_colloc)

    res = NNGPrec.get_preconditioning_matrix(data)
    assert res.shape == (n_colloc, NNGPrec.ndof, 1)
    res = NNGPrec.get_preconditioning_matrix_bc(data)
    assert res.shape == (n_bc_colloc, NNGPrec.ndof, 1)

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape

    with pytest.warns(UserWarning):
        NNGPrec_mf = NystromNaturalGradientPreconditioner(
            space, pde, has_bc=True, matrix_free=True, debug=True
        )
    preconditioned_grads = NNGPrec_mf(epoch, data, grads, left, right)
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

    with pytest.warns(UserWarning):
        NNGPrec = NystromNaturalGradientPreconditioner(
            space,
            pde,
            has_bc=True,
            dl_weights=dl_weights,
            args_for_dl=[dl.args for dl in pinn.data_losses],
            debug=True,
        )

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_NNGPreconditioner_pde_t_x_mu():
    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    pde.ic_residual_size = 1

    NNGPrec = NystromNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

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

    res = NNGPrec.get_preconditioning_matrix(data2)
    assert res.shape == (n_colloc, NNGPrec.ndof, 1)
    res = NNGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, NNGPrec.ndof, 1)
    res = NNGPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, NNGPrec.ndof, 1)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape

    NNGPrec_mf = NystromNaturalGradientPreconditioner(
        space, pde, has_bc=True, matrix_free=True, debug_mf=True
    )
    preconditioned_grads = NNGPrec_mf(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_NNGPreconditioner_pde_t_x_mu_mixed_bc():
    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60

    space, pde = pde_x_mu_mixed(0.0, 1.0)
    NNGPrec = NystromNaturalGradientPreconditioner(
        space, pde, has_bc=True, has_ic=False
    )

    pinn = pinn_x_mu_mixed_week_no_precond(pde)
    data2 = pinn.sample_all_vars(n_collocation=n_colloc, n_bc_collocation=n_bc_colloc)

    res = NNGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, NNGPrec.ndof, 1)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape

    NNGPrec_mf = NystromNaturalGradientPreconditioner(
        space, pde, has_bc=True, matrix_free=True, debug_mf=True
    )
    preconditioned_grads = NNGPrec_mf(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_NNGPreconditioner_pde_t_x_mu_system():
    epoch = 0
    n_colloc = 30
    n_bc_colloc = 60
    n_ic_colloc = 60

    space, pde = pde_t_x_mu_system()
    pinn = pinn_t_x_mu_system(pde)
    NNGPrec = NystromNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    data2 = pinn.sample_all_vars(
        n_collocation=30, n_bc_collocation=60, n_ic_collocation=60
    )

    res = NNGPrec.get_preconditioning_matrix(data2)
    assert res.shape == (n_colloc, NNGPrec.ndof, 2)
    res = NNGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (n_bc_colloc, NNGPrec.ndof, 2)
    res = NNGPrec.get_preconditioning_matrix_ic(data2)
    assert res.shape == (n_ic_colloc, NNGPrec.ndof, 2)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape

    NNGPrec_mf = NystromNaturalGradientPreconditioner(
        space, pde, has_bc=True, matrix_free=True, debug_mf=True
    )
    preconditioned_grads = NNGPrec_mf(epoch, data2, grads, left, right)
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

    with pytest.warns(UserWarning):
        NNGPrec = NystromNaturalGradientPreconditioner(
            space,
            pde,
            has_bc=True,
            has_ic=True,
            dl_weights=dl_weights,
            args_for_dl=[dl.args for dl in pinn.data_losses],
            debug=True,
        )

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_NystromNaturalGradientPreconditioner_pde_t_x_mu_system_labels():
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

    NNGPrec = NystromNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    nres = NNGPrec.get_preconditioning_matrix(data2)
    assert nres.shape == (n_colloc, NNGPrec.ndof, 2)
    nres_bc = NNGPrec.get_preconditioning_matrix_bc(data2)
    assert nres_bc.shape == (n_colloc, NNGPrec.ndof, 2)
    nres_ic = NNGPrec.get_preconditioning_matrix_ic(data2)
    assert nres_ic.shape == (n_colloc, NNGPrec.ndof, 2)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = NNGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.shape
