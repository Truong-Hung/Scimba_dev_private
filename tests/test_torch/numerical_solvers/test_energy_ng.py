import pytest
import torch

from scimba_torch.numerical_solvers.pinn_preconditioners.energy_ng import (
    EnergyNaturalGradientPreconditioner,
    _solve_cholesky,
    _solve_lu,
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


@pytest.mark.parametrize("adaptive_matrix_regularization", [False, True])
def test_EnergyNaturalGradientPreconditioner_pde_x_mu(
    adaptive_matrix_regularization: bool,
):
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    pinn = pinn_x_mu_week_no_precond(pde)
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True)
    assert ENGPrec.matrix_regularization == 1e-6
    assert not ENGPrec.adaptive_matrix_regularization

    epoch = 0
    data = pinn.sample_all_vars(n_collocation=10, n_bc_collocation=10)

    res = ENGPrec.get_preconditioning_matrix(data)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)
    res = ENGPrec.get_preconditioning_matrix_bc(data)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.shape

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

    ENGPrec = EnergyNaturalGradientPreconditioner(
        space,
        pde,
        has_bc=True,
        dl_weights=dl_weights,
        args_for_dl=[dl.args for dl in pinn.data_losses],
        adaptive_matrix_regularization=adaptive_matrix_regularization,
    )
    assert ENGPrec.adaptive_matrix_regularization == adaptive_matrix_regularization

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_EnergyNaturalGradientPreconditioner_pde_t_x_mu():
    epoch = 0

    space, pde = pde_t_x_mu(1.0, 1 + 1e-5, 0.0, 1.0)
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    pinn = pinn_t_x_mu_week_no_precond(pde)
    data2 = pinn.sample_all_vars(
        n_collocation=10, n_bc_collocation=10, n_ic_collocation=10
    )

    res = ENGPrec.get_preconditioning_matrix(data2)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)
    res_bc = ENGPrec.get_preconditioning_matrix_bc(data2)
    assert res_bc.shape == (ENGPrec.ndof, ENGPrec.ndof)
    res_ic = ENGPrec.get_preconditioning_matrix_ic(data2)
    assert res_ic.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_EnergyNaturalGradientPreconditioner_pde_x_mu_mixed_bc():
    epoch = 0

    space, pde = pde_x_mu_mixed(0.0, 1.0)
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=False)

    pinn = pinn_x_mu_mixed_week_no_precond(pde)
    data2 = pinn.sample_all_vars(
        n_collocation=10, n_bc_collocation=10, n_ic_collocation=10
    )

    res = ENGPrec.get_preconditioning_matrix_bc(data2)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_EnergyNaturalGradientPreconditioner_pde_t_x_mu_system():
    epoch = 0
    space, pde = pde_t_x_mu_system()
    pinn = pinn_t_x_mu_system(pde)

    data2 = pinn.sample_all_vars(
        n_collocation=10, n_bc_collocation=10, n_ic_collocation=10
    )

    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    nres = ENGPrec.get_preconditioning_matrix(data2)
    assert nres.shape == (ENGPrec.ndof, ENGPrec.ndof)
    nres_bc = ENGPrec.get_preconditioning_matrix_bc(data2)
    assert nres_bc.shape == (ENGPrec.ndof, ENGPrec.ndof)
    nres_ic = ENGPrec.get_preconditioning_matrix_ic(data2)
    assert nres_ic.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.shape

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

    ENGPrec = EnergyNaturalGradientPreconditioner(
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
    preconditioned_grads = ENGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.squeeze().shape


def test_EnergyNaturalGradientPreconditioner_pde_t_x_mu_system_labels():
    epoch = 0
    space, pde = get_pde_t_x_mu_system_labels()
    pinn = pinn_t_x_mu_system(pde)

    data2 = pinn.sample_all_vars(
        n_collocation=10, n_bc_collocation=10, n_ic_collocation=10
    )

    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True, has_ic=True)

    nres = ENGPrec.get_preconditioning_matrix(data2)
    assert nres.shape == (ENGPrec.ndof, ENGPrec.ndof)
    nres_bc = ENGPrec.get_preconditioning_matrix_bc(data2)
    assert nres_bc.shape == (ENGPrec.ndof, ENGPrec.ndof)
    nres_ic = ENGPrec.get_preconditioning_matrix_ic(data2)
    assert nres_ic.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = pinn.assembly_post_sampling(data2)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data2, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_EnergyNaturalGradientPreconditioner_matrix_regularization():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    ENGPrec = EnergyNaturalGradientPreconditioner(
        space,
        pde,
        has_bc=True,
        adaptive_matrix_regularization=False,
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

    ENGPrec = EnergyNaturalGradientPreconditioner(
        space,
        pde,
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


def test_EnergyNaturalGradientPreconditioner_gram_solver_default_and_alias():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    # default is cholesky
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True)
    assert ENGPrec.gram_solver == "cholesky"

    # explicit gram_solver
    ENGPrec = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, gram_solver="lu"
    )
    assert ENGPrec.gram_solver == "lu"

    # deprecated use_lstsq alias, still supported for backward compatibility
    ENGPrec = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, use_lstsq=True
    )
    assert ENGPrec.gram_solver == "lstsq"

    ENGPrec = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, use_lstsq=False
    )
    assert ENGPrec.gram_solver == "lu"

    # gram_solver takes precedence over the deprecated use_lstsq alias
    ENGPrec = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, use_lstsq=True, gram_solver="cholesky"
    )
    assert ENGPrec.gram_solver == "cholesky"

    with pytest.raises(AssertionError):
        EnergyNaturalGradientPreconditioner(
            space, pde, has_bc=True, gram_solver="not_a_solver"
        )

    with pytest.raises(AssertionError):
        EnergyNaturalGradientPreconditioner(
            space, pde, has_bc=True, gram_assembly="not_an_assembly"
        )


@pytest.mark.parametrize("gram_solver", ["cholesky", "lu", "lstsq"])
@pytest.mark.parametrize("gram_assembly", ["gemm", "vmap"])
def test_EnergyNaturalGradientPreconditioner_gram_solver_and_assembly_consistency(
    gram_solver: str, gram_assembly: str
):
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    pinn = pinn_x_mu_week_no_precond(pde)
    ENGPrec = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, gram_solver=gram_solver, gram_assembly=gram_assembly
    )
    assert ENGPrec.gram_solver == gram_solver
    assert ENGPrec.gram_assembly == gram_assembly

    epoch = 0
    data = pinn.sample_all_vars(n_collocation=10, n_bc_collocation=10)

    res = ENGPrec.get_preconditioning_matrix(data)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = pinn.assembly_post_sampling(data)
    pinn.losses.compute_all_losses(left, right)
    pinn.losses.loss = pinn.losses.compute_full_loss(pinn.optimizer, epoch)
    pinn.losses.loss.backward(retain_graph=True)
    grads = pinn.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.shape


def test_EnergyNaturalGradientPreconditioner_gram_assembly_gemm_matches_vmap():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    pinn = pinn_x_mu_week_no_precond(pde)
    data = pinn.sample_all_vars(n_collocation=10, n_bc_collocation=10)

    ENGPrec_gemm = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, gram_assembly="gemm"
    )
    ENGPrec_vmap = EnergyNaturalGradientPreconditioner(
        space, pde, has_bc=True, gram_assembly="vmap"
    )

    M_gemm = ENGPrec_gemm.compute_full_preconditioning_matrix(data)
    M_vmap = ENGPrec_vmap.compute_full_preconditioning_matrix(data)
    assert torch.allclose(M_gemm, M_vmap, atol=1e-6)


def test_EnergyNaturalGradientPreconditioner_cholesky_falls_back_on_failure():
    # symmetric, invertible, but indefinite (one negative eigenvalue): cholesky
    # must not raise, and must fall back to an LU solve giving the same answer
    non_pd = torch.diag(torch.tensor([1.0, -1.0, 2.0]))
    grad = torch.tensor([1.0, 0.5, -0.3])

    sol = _solve_cholesky(non_pd, grad)
    expected = _solve_lu(non_pd, grad)
    assert torch.allclose(sol, expected)


def test_EnergyNaturalGradientPreconditioner_matrix_does_not_require_grad():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    pinn = pinn_x_mu_week_no_precond(pde)
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True)
    data = pinn.sample_all_vars(n_collocation=10, n_bc_collocation=10)

    M = ENGPrec.get_preconditioning_matrix(data)
    assert not M.requires_grad
    M_bc = ENGPrec.get_preconditioning_matrix_bc(data)
    assert not M_bc.requires_grad
    M_full = ENGPrec.compute_full_preconditioning_matrix(data)
    assert not M_full.requires_grad
