import pytest
import torch

# import torch.nn as nn
# from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.temporal_pde.pinns import (
    AnagramTemporalPinns,
    NaturalGradientTemporalPinns,
    TemporalPinns,
)
from scimba_torch.optimizers.losses import DataLoss, GenericLosses
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def exact_t_x_mu(t, x, mu):
    x1 = x.get_components()
    t1 = t.get_components()

    return torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def functional_exact_t_x_mu(t, x, mu):
    return torch.exp(-(t * torch.pi**2) / 4.0) * torch.sin(torch.pi * x)


def f_rhs_t_x_mu(w, t, x, mu):
    mu1 = mu.get_components()
    return 0 * mu1


def f_bc_t_x_mu(w, t, x, n, mu):
    x1 = x.get_components()
    return 0 * x1


def f_ini_t_x_mu(x, mu):
    t = LabelTensor(torch.zeros_like(x.x))
    return exact_t_x_mu(t, x, mu)


def domain_x_segment():
    return Segment1D((0, 1), is_main_domain=True)


def domain_mu_1(a: float = 1.0, b: float = 2.0):
    return [(a, b)]


def domain_t_(a: float = 0.0, b: float = 1.0):
    return (a, b)


def sampler_t_x_mu(domain_t, domain_x, domain_mu):
    return TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )


def space_t_x_mu(domain_t, domain_x, domain_mu, post_processing=None):
    sampler = sampler_t_x_mu(domain_t, domain_x, domain_mu)
    if post_processing is None:
        return NNxtSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=[32],
        )
    else:
        return NNxtSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=[32],
            post_processing=post_processing,
        )


def pde_t_x_mu(
    a: float = 1.0,
    b: float = 2.0,
    t_0: float = 0.0,
    t_1: float = 1.0,
    post_processing=None,
):
    domain_t = domain_t_(t_0, t_1)
    domain_x = domain_x_segment()
    domain_mu = domain_mu_1(a, b)
    space = space_t_x_mu(domain_t, domain_x, domain_mu, post_processing)
    pde = HeatEquation1DDirichletStrongForm(
        space, init=f_ini_t_x_mu, f=f_rhs_t_x_mu, g=f_bc_t_x_mu
    )
    return space, pde


def post_processing_strong_bc(
    inputs: torch.Tensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
):
    x1 = x.get_components()
    return inputs * x1 * (1.0 - x1)


def functional_post_processing_strong_bc(func, t, x, mu, theta):
    return func(t, x, mu, theta) * x[0] * (1.0 - x[0])


def post_processing_strong_ic(
    inputs: torch.Tensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
):
    # x1 = x.get_components()
    t1 = t.get_components()
    return f_ini_t_x_mu(x, mu) + inputs * t1


def functional_post_processing_strong_ic(func, t, x, mu, theta):
    tz = torch.zeros_like(x)
    ini = functional_exact_t_x_mu(tz, x, mu)
    return ini + func(t, x, mu, theta) * t[0]


def post_processing(
    inputs: torch.Tensor, t: LabelTensor, x: LabelTensor, mu: LabelTensor
) -> torch.Tensor:
    x1 = x.get_components()
    t1 = t.get_components()
    return f_ini_t_x_mu(x, mu) + inputs * t1 * x1 * (1.0 - x1)


def functional_post_processing(func, t, x, mu, theta):
    tz = torch.zeros_like(x)
    ini = functional_exact_t_x_mu(tz, x, mu)
    return ini + func(t, x, mu, theta) * t[0] * x[0] * (1.0 - x[0])


N_COLLOC = 16
N_BC_COLLOC = 21
N_IC_COLLOC = 19
N_EPOCHS = 15


def test_alloc_pinns_errors():
    space, pde = pde_t_x_mu()
    pde.residual_size = 1

    with pytest.raises(ValueError):
        TemporalPinns(pde, in_weights=[1.0, 10], one_loss_by_equation=True)

    pde.residual_size = 2
    with pytest.raises(ValueError):
        TemporalPinns(pde, in_weights=[1.0, 0.2, 0.3], one_loss_by_equation=True)

    pde.residual_size = 1
    pde.bc_residual_size = 1

    with pytest.raises(ValueError):
        TemporalPinns(
            pde, bc_type="weak", bc_weights=[1.0, 10], one_loss_by_equation=True
        )

    pde.bc_residual_size = 2
    with pytest.raises(ValueError):
        TemporalPinns(
            pde, bc_type="weak", bc_weights=[1.0, 10, 200.0], one_loss_by_equation=True
        )

    pde.bc_residual_size = 1
    pde.ic_residual_size = 1

    with pytest.raises(ValueError):
        TemporalPinns(
            pde, ic_type="weak", ic_weights=[1.0, 10], one_loss_by_equation=True
        )

    pde.ic_residual_size = 2
    with pytest.raises(ValueError):
        TemporalPinns(
            pde, ic_type="weak", ic_weights=[1.0, 10, 200.0], one_loss_by_equation=True
        )

    with pytest.raises(ValueError):
        TemporalPinns(pde, data_losses=["test", None])

    x1, mu1 = torch.rand((11, 2)), torch.rand((11, 1))
    vals1 = torch.rand((11, 1))
    dl1 = DataLoss((x1, mu1), vals1)
    x2, mu2 = torch.rand((11, 2)), torch.rand((11, 1))
    vals2 = torch.rand((11, 1))
    dl2 = DataLoss((x2, mu2), vals2)
    with pytest.raises(ValueError):
        TemporalPinns(pde, data_losses=[dl1, dl2], dl_weights=[])

    with pytest.raises(ValueError):
        TemporalPinns(pde, data_losses=[dl1, dl2], dl_weights=[1.0, 2.0, 3.0])

    space, pde = pde_t_x_mu()

    with pytest.raises(KeyError):
        TemporalPinns(pde, optimizers="dummy")


def test_alloc_pinns():
    space, pde = pde_t_x_mu()
    pinns = TemporalPinns(pde)

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "strong"
    assert pinns.ic_type == "strong"
    assert not pinns.one_loss_by_equation

    assert pinns.in_weight == 1.0
    assert pinns.bc_weight == 10.0
    assert pinns.ic_weight == 10.0

    assert pinns.in_weights == [1.0]
    assert pinns.bc_weights == [10.0]
    assert pinns.ic_weights == [10.0]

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
    pinns = TemporalPinns(pde, optimizers=opt, losses=losses)
    assert pinns.losses is losses
    assert pinns.optimizer is opt

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinns = TemporalPinns(pde, data_losses=[dloss0, dloss1], dl_weights=dl_weights)
    assert isinstance(pinns.dl_weights, list) and (len(pinns.dl_weights) == 2)
    assert pinns.dl_weights == dl_weights
    assert isinstance(pinns.data_losses, list) and (len(pinns.data_losses) == 2)
    assert (pinns.data_losses[0] is dloss0) and (pinns.data_losses[1] is dloss1)

    pinns = TemporalPinns(pde, optimizers="adam")
    assert pinns.optimizer.optimizers[0]["name"] == "adam"

    pinns = TemporalPinns(pde, optimizers="ssbroyden")
    assert pinns.optimizer.optimizers[0]["name"] == "ssbroyden"


def test_alloc_pinns_bc_weak_ic_weak():
    space, pde = pde_t_x_mu()
    pinns = TemporalPinns(pde, ic_type="weak", bc_type="weak")

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "weak"
    assert pinns.ic_type == "weak"
    assert not pinns.one_loss_by_equation

    assert isinstance(pinns.losses, GenericLosses)
    assert len(pinns.losses.losses_names) == 3
    assert pinns.losses.losses_names[0] == "residual"
    assert pinns.losses.losses_names[1] == "bc"
    assert pinns.losses.losses_names[2] == "ic"

    assert isinstance(pinns.optimizer, OptimizerData)

    theta = pinns.get_dof(flag_scope="all", flag_format="list")
    assert isinstance(theta, list)
    theta = pinns.get_dof(flag_scope="all", flag_format="tensor")
    assert isinstance(theta, torch.Tensor)

    samples = pinns.sample_all_vars(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
    assert isinstance(samples, dict)
    assert all(isinstance(samples[key], tuple) for key in samples)
    assert all(
        (all(isinstance(sample, LabelTensor)) for sample in samples[key])
        for key in samples
    )
    assert len(samples) == 3
    assert all(key in samples for key in ["inner", "bc", "ic"])

    t, x, mu = samples["inner"]
    tbc, xbc, nbc, mubc = samples["bc"]
    xic, muic = samples["ic"]

    assert torch.equal(pinns.evaluate(t, x, mu).w, pinns.space.evaluate(t, x, mu).w)

    L, f = pinns.assembly_post_sampling(samples)
    assert (
        isinstance(L, tuple)
        and all(isinstance(LL, torch.Tensor) for LL in L)
        and len(L) == 3
    )
    assert (
        isinstance(f, tuple)
        and all(isinstance(ff, torch.Tensor) for ff in f)
        and len(f) == 3
    )
    assert (L[0].shape == (N_COLLOC, 1)) and (f[0].shape == (N_COLLOC, 1))
    assert (L[1].shape == (N_BC_COLLOC, 1)) and (f[1].shape == (N_BC_COLLOC, 1))
    assert (L[2].shape == (N_IC_COLLOC, 1)) and (f[2].shape == (N_IC_COLLOC, 1))

    L, f = pinns.assembly(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
    assert (
        isinstance(L, tuple)
        and all(isinstance(LL, torch.Tensor) for LL in L)
        and len(L) == 3
    )
    assert (
        isinstance(f, tuple)
        and all(isinstance(ff, torch.Tensor) for ff in f)
        and len(f) == 3
    )
    assert (L[0].shape == (N_COLLOC, 1)) and (f[0].shape == (N_COLLOC, 1))
    assert (L[1].shape == (N_BC_COLLOC, 1)) and (f[1].shape == (N_BC_COLLOC, 1))
    assert (L[2].shape == (N_IC_COLLOC, 1)) and (f[2].shape == (N_IC_COLLOC, 1))


def test_alloc_pinns_bc_weak_ic_strong():
    space, pde = pde_t_x_mu(post_processing=post_processing_strong_ic)
    pinns = TemporalPinns(
        pde,
        bc_type="weak",
        ic_type="strong",
    )

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "weak"
    assert pinns.ic_type == "strong"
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
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
    assert isinstance(samples, dict)
    assert all(isinstance(samples[key], tuple) for key in samples)
    assert all(
        (all(isinstance(sample, LabelTensor)) for sample in samples[key])
        for key in samples
    )
    assert len(samples) == 2
    assert all(key in samples for key in ["inner", "bc"])

    t, x, mu = samples["inner"]
    tbc, xbc, nbc, mubc = samples["bc"]

    assert torch.equal(pinns.evaluate(t, x, mu).w, pinns.space.evaluate(t, x, mu).w)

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

    L, f = pinns.assembly(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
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


def test_alloc_pinns_bc_strong_ic_weak():
    space, pde = pde_t_x_mu()
    pinns = TemporalPinns(pde, ic_type="weak", bc_type="strong")

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "strong"
    assert pinns.ic_type == "weak"
    assert not pinns.one_loss_by_equation

    assert isinstance(pinns.losses, GenericLosses)
    assert len(pinns.losses.losses_names) == 2
    assert pinns.losses.losses_names[0] == "residual"
    assert pinns.losses.losses_names[1] == "ic"

    assert isinstance(pinns.optimizer, OptimizerData)

    theta = pinns.get_dof(flag_scope="all", flag_format="list")
    assert isinstance(theta, list)
    theta = pinns.get_dof(flag_scope="all", flag_format="tensor")
    assert isinstance(theta, torch.Tensor)

    samples = pinns.sample_all_vars(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
    assert isinstance(samples, dict)
    assert all(isinstance(samples[key], tuple) for key in samples)
    assert all(
        (all(isinstance(sample, LabelTensor)) for sample in samples[key])
        for key in samples
    )
    assert len(samples) == 2
    assert all(key in samples for key in ["inner", "ic"])

    t, x, mu = samples["inner"]
    xic, muic = samples["ic"]

    assert torch.equal(pinns.evaluate(t, x, mu).w, pinns.space.evaluate(t, x, mu).w)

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
    assert (L[1].shape == (N_IC_COLLOC, 1)) and (f[1].shape == (N_IC_COLLOC, 1))

    L, f = pinns.assembly(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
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
    assert (L[1].shape == (N_IC_COLLOC, 1)) and (f[1].shape == (N_IC_COLLOC, 1))


def test_alloc_pinns_bc_strong_ic_strong():
    space, pde = pde_t_x_mu()
    pinns = TemporalPinns(pde, ic_type="strong", bc_type="strong")

    assert pinns.pde is pde
    assert pinns.space is space
    assert pinns.bc_type == "strong"
    assert pinns.ic_type == "strong"
    assert not pinns.one_loss_by_equation

    assert isinstance(pinns.losses, GenericLosses)
    assert len(pinns.losses.losses_names) == 1
    assert pinns.losses.losses_names[0] == "residual"

    assert isinstance(pinns.optimizer, OptimizerData)

    theta = pinns.get_dof(flag_scope="all", flag_format="list")
    assert isinstance(theta, list)
    theta = pinns.get_dof(flag_scope="all", flag_format="tensor")
    assert isinstance(theta, torch.Tensor)

    samples = pinns.sample_all_vars(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
    assert isinstance(samples, dict)
    assert all(isinstance(samples[key], tuple) for key in samples)
    assert all(
        (all(isinstance(sample, LabelTensor)) for sample in samples[key])
        for key in samples
    )
    assert len(samples) == 1
    assert all(key in samples for key in ["inner"])

    t, x, mu = samples["inner"]

    assert torch.equal(pinns.evaluate(t, x, mu).w, pinns.space.evaluate(t, x, mu).w)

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

    L, f = pinns.assembly(
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
    )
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
@pytest.mark.parametrize("ic_type", ["weak", "strong"])
def test_get_L_GradL(bc_type, ic_type):
    space, pde = pde_t_x_mu()
    if bc_type == "strong" and ic_type == "strong":
        space, pde = pde_t_x_mu(post_processing=post_processing)
    if bc_type == "strong" and ic_type == "weak":
        space, pde = pde_t_x_mu(post_processing=post_processing_strong_bc)
    if bc_type == "weak" and ic_type == "strong":
        space, pde = pde_t_x_mu(post_processing=post_processing_strong_ic)
    pinns = TemporalPinns(pde, ic_type=ic_type, bc_type=bc_type)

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
    assert torch.allclose(loss1, loss2)
    gradLtheta1 = GradLpinn(params_vect)
    assert gradLtheta1.shape == params_vect.shape
    gradLtheta2 = GradLpinn(params_vect)
    assert torch.allclose(gradLtheta1, gradLtheta2)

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
    assert torch.allclose(loss3, loss4)
    gradLtheta3 = GradLpinn(params_vect)
    assert not torch.all(gradLtheta1 == gradLtheta3)
    gradLtheta4 = GradLpinn(params_vect)
    assert torch.allclose(gradLtheta3, gradLtheta4)

    gradient2 = pinns.get_gradient()
    assert torch.allclose(gradient, gradient2)


@pytest.mark.parametrize("bc_type", ["weak", "strong"])
@pytest.mark.parametrize("ic_type", ["weak", "strong"])
def test_training_pinns(bc_type, ic_type):
    space, pde = pde_t_x_mu()
    if bc_type == "strong" and ic_type == "strong":
        space, pde = pde_t_x_mu(post_processing=post_processing)
    if bc_type == "strong" and ic_type == "weak":
        space, pde = pde_t_x_mu(post_processing=post_processing_strong_bc)
    if bc_type == "weak" and ic_type == "strong":
        space, pde = pde_t_x_mu(post_processing=post_processing_strong_ic)
    pinns = TemporalPinns(pde, ic_type=ic_type, bc_type=bc_type)

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=False,
    )
    assert len(pinns.losses.loss_history) == N_EPOCHS
    assert not torch.equal(
        torch.tensor(pinns.losses.loss_history[-1]),
        torch.tensor(pinns.losses.loss_history[1]),
    )

    # test with data losses
    dl_weights = [1.0, 3.0]
    nd = 11
    t = torch.ones((nd, 1), device=torch.get_default_device())
    xy = torch.ones((nd, 1), device=torch.get_default_device())
    mu = torch.ones((nd, 1), device=torch.get_default_device())
    u = torch.ones((nd, 1), device=torch.get_default_device())
    args = [[t, xy, mu], [2 * t, 2 * xy, 2 * mu]]
    dloss0 = DataLoss(args[0], u, torch.nn.MSELoss())
    dloss1 = DataLoss(args[1], 2 * u, torch.nn.MSELoss())
    pinns = TemporalPinns(pde, data_losses=[dloss0, dloss1], dl_weights=dl_weights)

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        verbose=True,
    )


NG_ALGOS = ["ENG", "ANaGRAM", "SNG", "NNG"]


@pytest.mark.parametrize("ng_algo", NG_ALGOS)
@pytest.mark.parametrize("bc_type", ["weak", "strong"])
@pytest.mark.parametrize("ic_type", ["weak", "strong"])
def test_NaturalGradientTemporalPinns(ng_algo, bc_type, ic_type):
    space, pde = pde_t_x_mu()
    pinns = NaturalGradientTemporalPinns(
        pde, ic_type=ic_type, bc_type=bc_type, ng_algo=ng_algo
    )
    if bc_type == "strong" and ic_type == "strong":
        space, pde = pde_t_x_mu(post_processing=post_processing)
        pinns = NaturalGradientTemporalPinns(
            pde,
            ic_type=ic_type,
            bc_type=bc_type,
            ng_algo=ng_algo,
            functional_post_processing=functional_post_processing,
        )
    if bc_type == "strong" and ic_type == "weak":
        space, pde = pde_t_x_mu(post_processing=post_processing_strong_bc)
        pinns = NaturalGradientTemporalPinns(
            pde,
            ic_type=ic_type,
            bc_type=bc_type,
            ng_algo=ng_algo,
            functional_post_processing=functional_post_processing_strong_bc,
        )
    if bc_type == "weak" and ic_type == "strong":
        space, pde = pde_t_x_mu(post_processing=post_processing_strong_ic)
        pinns = NaturalGradientTemporalPinns(
            pde,
            ic_type=ic_type,
            bc_type=bc_type,
            ng_algo=ng_algo,
            functional_post_processing=functional_post_processing_strong_ic,
        )

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
        verbose=False,
    )
    assert len(pinns.losses.loss_history) == N_EPOCHS
    assert not torch.equal(
        torch.tensor(pinns.losses.loss_history[-1]),
        torch.tensor(pinns.losses.loss_history[1]),
    )


@pytest.mark.parametrize("bc_type", ["weak", "strong"])
@pytest.mark.parametrize("ic_type", ["weak", "strong"])
def test_AnagramTemporalPinns(bc_type, ic_type):
    with pytest.warns(FutureWarning):
        if bc_type == "strong" and ic_type == "strong":
            space, pde = pde_t_x_mu(post_processing=post_processing)
            pinns = AnagramTemporalPinns(
                pde,
                ic_type=ic_type,
                bc_type=bc_type,
                functional_post_processing=functional_post_processing,
            )
        elif bc_type == "strong" and ic_type == "weak":
            space, pde = pde_t_x_mu(post_processing=post_processing_strong_bc)
            pinns = AnagramTemporalPinns(
                pde,
                ic_type=ic_type,
                bc_type=bc_type,
                functional_post_processing=functional_post_processing_strong_bc,
            )
        elif bc_type == "weak" and ic_type == "strong":
            space, pde = pde_t_x_mu(post_processing=post_processing_strong_ic)
            pinns = AnagramTemporalPinns(
                pde,
                ic_type=ic_type,
                bc_type=bc_type,
                functional_post_processing=functional_post_processing_strong_ic,
            )
        else:
            space, pde = pde_t_x_mu()
            pinns = AnagramTemporalPinns(pde, ic_type=ic_type, bc_type=bc_type)

    pinns.solve(
        epochs=N_EPOCHS,
        n_collocation=N_COLLOC,
        n_bc_collocation=N_BC_COLLOC,
        n_ic_collocation=N_IC_COLLOC,
        verbose=False,
    )
    assert len(pinns.losses.loss_history) == N_EPOCHS
    assert not torch.equal(
        torch.tensor(pinns.losses.loss_history[-1]),
        torch.tensor(pinns.losses.loss_history[1]),
    )
