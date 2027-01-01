import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.abstract_preconditioner import IdPreconditioner
from scimba_torch.numerical_solvers.elliptic_pde.deep_ritz import DeepRitzElliptic
from scimba_torch.numerical_solvers.preconditioner_deep_ritz import (
    EnergyNaturalGradientPreconditioner,
    MatrixPreconditionerDeepRitz,
)
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    RitzFormEllipticPDE,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletRitzForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def f_rhs_x_mu(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return 2 * mu1 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def f_bc_x_mu(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def domain_x_square():
    return Square2D([(0.0, 1), (0.0, 1)], is_main_domain=True)


def domain_mu_1(a: float, b: float):
    return [(a, b)]


def sampler_x_mu(domain_x, domain_mu):
    return TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )


def space_x_mu(domain_x, domain_mu, post_processing=None):
    sampler = sampler_x_mu(domain_x, domain_mu)
    if post_processing is None:
        return NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=[32],
        )
    else:
        return NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=[32],
            post_processing=post_processing,
        )


def pde_x_mu(a: float, b: float, post_processing=None):
    domain_x = domain_x_square()
    domain_mu = domain_mu_1(a, b)
    space = space_x_mu(domain_x, domain_mu, post_processing)
    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    return space, pde


def ritz_x_mu_week_no_precond(pde_x_mu, bc_weight=10.0):
    return DeepRitzElliptic(pde_x_mu, bc_type="weak", bc_weight=bc_weight)


# def test_IdPreconditioner():
#     space, pde = pde_x_mu(1.0, 1 + 1e-5)
#     ritz = ritz_x_mu_week_no_precond(pde)
#     IdPrec = IdPreconditioner(space, pde)
#     assert not IdPrec.has_bc
#     assert not IdPrec.has_ic
#     assert IdPrec.bc_weight == 10.0
#     assert IdPrec.ic_weight == 10.0
#
#     epoch = 0
#     data = ritz.sample_all_vars(n_collocation=30, n_bc_collocation=60)
#     left, right = ritz.assembly_post_sampling(data)
#     ritz.losses.compute_all_losses(left, right)
#     ritz.losses.loss = ritz.losses.compute_full_loss(ritz.optimizer, epoch)
#     ritz.losses.loss.backward(retain_graph=True)
#     grads = ritz.get_gradient()
#     preconditioned_grads = IdPrec(epoch, data, grads, left, right)
#     assert torch.all(grads == preconditioned_grads)
#
#     IdPrec = IdPreconditioner(
#         space, pde, has_bc=True, bc_weight=40.0, has_ic=True, ic_weight=40.0
#     )
#     assert IdPrec.has_bc
#     assert IdPrec.has_ic
#     assert IdPrec.bc_weight == 40.0
#     assert IdPrec.ic_weight == 40.0


class DummyPrecond(MatrixPreconditionerDeepRitz, IdPreconditioner):
    def __init__(self, space, pde, **kwargs):
        super().__init__(space, pde, **kwargs)

    def compute_preconditioning_matrix(self, labels, *args, **kwargs):
        return torch.cat([*args], dim=-1)

    def compute_preconditioning_matrix_bc(self, labels, *args, **kwargs):
        return self.compute_preconditioning_matrix(*args)

    def compute_preconditioning_matrix_ic(self, labels, *args, **kwargs):
        return self.compute_preconditioning_matrix(*args)

    def compute_preconditioning_matrix_dl(self, *args, **kwargs):
        return NotImplementedError


def test_MatrixPreconditionerDeepRitz():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)
    DPrec = DummyPrecond(space, pde, has_bc=True)

    ritz = ritz_x_mu_week_no_precond(pde)
    data = ritz.sample_all_vars(n_collocation=20, n_bc_collocation=20)

    theta = DPrec.get_formatted_current_theta()
    evalFunc = torch.cat(
        [
            DPrec.eval_func(data[0].x[i], data[1].x[i], theta)[None, :]
            for i in range(20)
        ],
        dim=0,
    )
    evalSpac = space.evaluate(data[0], data[1])
    # print("evalFunc.shape: ", evalFunc.shape)
    # print("evalSpac.w.shape: ", evalSpac.w.shape)
    assert torch.allclose(evalFunc, evalSpac.w)
    evalFunc_vect = DPrec.vectorize_along_physical_variables(DPrec.eval_func)
    evalFunc = evalFunc_vect(data[0].x, data[1].x, theta)
    assert torch.allclose(evalFunc, evalSpac.w)

    res = DPrec.compute_preconditioning_matrix(data[0].labels, data[0].x, data[1].x)
    res_bc = DPrec.compute_preconditioning_matrix_bc(
        data[2].labels, data[2].x, data[3].x, data[4].x
    )
    res_2 = DPrec.get_preconditioning_matrix(data)
    assert torch.all(res == res_2)
    res_bc_2 = DPrec.get_preconditioning_matrix_bc(data)
    assert torch.all(res_bc == res_bc_2)

    class Laplacian2DDirichletTest(RitzFormEllipticPDE):
        def __init__(self, space, f, g, **kwargs):
            super().__init__(space, residual_size=1, bc_residual_size=1, **kwargs)
            self.f = f
            self.g = g

        def linearform(self, w, x, mu):
            u = w.get_components()
            return self.f(x, mu) * u

        def quadraticform(self, w, x, mu):
            u = w.get_components()
            alpha = mu.get_components()
            u_x, u_y = self.grad(u, x)
            return 0.5 * alpha * (u_x**2.0 + u_y**2.0)

        def bc_rhs(self, w, x, n, mu):
            return self.g(x, mu)

        def bc_operator(self, w, x, n, mu) -> torch.Tensor:
            u = w.get_components()
            return u

    domain_x = domain_x_square()
    domain_mu = domain_mu_1(0.5, 1.0)
    space = space_x_mu(domain_x, domain_mu, None)
    pde = Laplacian2DDirichletTest(space, f=f_rhs_x_mu, g=f_bc_x_mu)

    with pytest.raises(AttributeError, match="input PDE must have an attribute"):
        DPrec = DummyPrecond(space, pde, has_bc=False)

    class Laplacian2DDirichletTest2(Laplacian2DDirichletTest):
        def __init__(self, space, f, g, **kwargs):
            super().__init__(space, f, g, **kwargs)
            self.energy_matrix = 1.0

    pde = Laplacian2DDirichletTest2(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    with pytest.raises(
        AttributeError, match="attribute energy_matrix of input PDE must be a method"
    ):
        DPrec = DummyPrecond(space, pde, has_bc=False)

    class Laplacian2DDirichletTest3(Laplacian2DDirichletTest):
        def __init__(self, space, f, g, **kwargs):
            super().__init__(space, f, g, **kwargs)

        def energy_matrix(self, vals, x, mu):
            N = x.shape[0]
            Phi = vals["eval_and_gradx_and_gradtheta"]
            Phi2 = Phi * mu.view(-1, 1, 1)
            return torch.einsum("ijl,ikl->jk", Phi2, Phi) / N

    pde = Laplacian2DDirichletTest3(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    DPrec = DummyPrecond(space, pde, has_bc=False)

    with pytest.raises(AttributeError, match="input PDE must have an attribute"):
        DPrec = DummyPrecond(space, pde, has_bc=True)

    class Laplacian2DDirichletTest4(Laplacian2DDirichletTest3):
        def __init__(self, space, f, g, **kwargs):
            super().__init__(space, f, g, **kwargs)

        def functional_operator_bc(self, func, x, n, mu, theta):
            return func(x, mu, theta)[None]

    pde = Laplacian2DDirichletTest4(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    DPrec = DummyPrecond(space, pde, has_bc=True)

    # space.type_space = "time_space"
    # pde = Laplacian2DDirichlet_Test4(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    # DPrec = DummyPrecond(space, pde, has_bc=True)
    #
    # # with pytest.raises(NotImplementedError, match="time_space"):
    # #     DPrec.get_preconditioning_matrix(data)
    # #
    # # with pytest.raises(NotImplementedError, match="time_space"):
    # #     DPrec.get_preconditioning_matrix_bc(data)
    #
    # def mfunc(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    #     return (
    #         2
    #         * mu[:, 0]
    #         * torch.pi**2
    #         * torch.sin(torch.pi * x[:, 0])
    #         * torch.sin(torch.pi * x[:, 1])
    #     )
    #
    # odict = OrderedDict([(0, mfunc)])

    # with pytest.raises(NotImplementedError, match="time_space"):
    #     DPrec.vectorize_along_physical_variables(mfunc)
    #
    # with pytest.raises(NotImplementedError, match="time_space"):
    #     DPrec.vectorize_along_physical_variables_bc(odict)

    # space.type_space = "phase_space"
    # pde = Laplacian2DDirichlet_Test4(space, f=f_rhs_x_mu, g=f_bc_x_mu)
    # DPrec = DummyPrecond(space, pde, has_bc=True)
    #
    # with pytest.raises(NotImplementedError, match="phase_space"):
    #     DPrec.vectorize_along_physical_variables(mfunc)
    #
    # with pytest.raises(NotImplementedError, match="phase_space"):
    #     DPrec.get_preconditioning_matrix(data)
    #
    # with pytest.raises(NotImplementedError, match="phase_space"):
    #     DPrec.get_preconditioning_matrix_bc(data)
    #
    # with pytest.raises(NotImplementedError, match="phase_space"):
    #     DPrec.vectorize_along_physical_variables_bc(odict)


def ritz_x_mu_strong_no_precond(ic_weight=10.0):
    domain_x = domain_x_square()
    domain_mu = domain_mu_1(1.0, 2.0)

    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        x1, x2 = x.get_components()
        return inputs * x1 * (1.0 - x1) * x2 * (1.0 - x2)

    def functional_post_processing(func, x, mu, theta) -> torch.Tensor:
        return func(x, mu, theta) * x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])

    space = space_x_mu(domain_x, domain_mu, post_processing)

    pde = Laplacian2DDirichletRitzForm(space, f=f_rhs_x_mu, g=f_bc_x_mu)

    ritz = DeepRitzElliptic(pde, bc_type="strong")

    return pde, functional_post_processing, ritz


def test_pre_post_processing():
    pde, functional_post_processing, ritz = ritz_x_mu_strong_no_precond()

    DPrec = DummyPrecond(
        pde.space, pde, functional_post_processing=functional_post_processing
    )

    data = ritz.sample_all_vars(n_collocation=30)

    theta = DPrec.get_formatted_current_theta()
    evalFunc = torch.cat(
        [
            DPrec.eval_func(data[0].x[i], data[1].x[i], theta)[None, :]
            for i in range(30)
        ],
        dim=0,
    )
    evalSpac = pde.space.evaluate(data[0], data[1])
    # print("evalFunc.shape: ", evalFunc.shape)
    # print("evalSpac.w.shape: ", evalSpac.w.shape)
    assert torch.allclose(evalFunc, evalSpac.w)

    evalFunc_vect = DPrec.vectorize_along_physical_variables(DPrec.eval_func)
    evalFunc = evalFunc_vect(data[0].x, data[1].x, theta)
    assert torch.allclose(evalFunc, evalSpac.w)


def space_x_mu_2(domain_x, domain_mu):
    sampler = sampler_x_mu(domain_x, domain_mu)
    return NNxSpace(
        2,
        1,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=[32],
    )


def test_EnergyNaturalGradientPreconditioner():
    space, pde = pde_x_mu(1.0, 1 + 1e-5)

    space2 = space_x_mu_2(domain_x_square(), domain_mu_1(1.0, 1.1))
    with pytest.raises(
        ValueError, match="preconditioner is only implemented for scalar problems"
    ):
        EnergyNaturalGradientPreconditioner(space2, pde)

    ritz = ritz_x_mu_week_no_precond(pde)
    ENGPrec = EnergyNaturalGradientPreconditioner(space, pde, has_bc=True)
    assert ENGPrec.matrix_regularization == 1e-6

    epoch = 0
    data = ritz.sample_all_vars(n_collocation=30, n_bc_collocation=60)

    res = ENGPrec.get_preconditioning_matrix(data)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)
    res = ENGPrec.get_preconditioning_matrix_bc(data)
    assert res.shape == (ENGPrec.ndof, ENGPrec.ndof)

    left, right = ritz.assembly_post_sampling(data)
    ritz.losses.compute_all_losses(left, right)
    ritz.losses.loss = ritz.losses.compute_full_loss(ritz.optimizer, epoch)
    ritz.losses.loss.backward(retain_graph=True)
    grads = ritz.get_gradient()
    preconditioned_grads = ENGPrec(epoch, data, grads, left, right)
    assert grads.shape == preconditioned_grads.shape
