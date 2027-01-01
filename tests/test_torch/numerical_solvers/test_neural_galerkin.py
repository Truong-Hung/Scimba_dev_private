import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.temporal_pde.neural_galerkin import NeuralGalerkin
from scimba_torch.numerical_solvers.temporal_pde.time_discrete import (
    TimeDiscreteCollocationProjector,
    TimeDiscreteNaturalGradientProjector,
)
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation2DStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor


def f_ini(x: LabelTensor, mu):
    x1, x2 = x.get_components()
    f = torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)
    return f


def f_rhs(w, t, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    return 0 * x1


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def f_exact(t, x: LabelTensor, mu):
    x1, x2 = x.get_components()
    D = torch.tensor(0.02)
    f = (
        torch.exp(-D * torch.pi**2 * t)
        * torch.sin(torch.pi * x1)
        * torch.sin(torch.pi * x2)
    )
    return f


def get_neuralGalerkin_scheme(
    proj: TimeDiscreteCollocationProjector, scheme: str, **kwargs
):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[5] * 2)
    pde = HeatEquation2DStrongForm(space, init=f_ini, f=f_rhs, g=f_bc)
    projector = proj(pde)
    scheme = NeuralGalerkin(pde, projector, scheme=scheme, **kwargs)

    return scheme


projector_types = [
    # TimeDiscreteCollocationProjector,
    TimeDiscreteNaturalGradientProjector,
    # TimeDiscreteAnagramProjector,
]
schemes = ["euler_exp", "rk2", "rk4"]
lss = [True, False]
subsamples = [True, False]


@pytest.mark.parametrize("proj", projector_types)
@pytest.mark.parametrize("scheme_str", schemes)
@pytest.mark.parametrize("ls", lss)
@pytest.mark.parametrize("subsample", subsamples)
def test_neural_galerkin_initialization(proj, scheme_str, ls, subsample):
    kwargs = {"ls_bool": ls, "subsample": subsample}
    scheme = get_neuralGalerkin_scheme(proj, scheme_str, **kwargs)

    assert scheme.ls_bool is ls
    assert scheme.scheme in ["euler_exp", "rk2", "rk4"]
    assert isinstance(scheme.nb_params, int) and scheme.nb_params > 0
    assert 0 < scheme.subsample_ratio <= 1


@pytest.mark.parametrize("proj", projector_types)
def test_neural_galerkin_sampling(proj):
    scheme = get_neuralGalerkin_scheme(proj, "euler_exp")

    scheme.sampling()

    assert scheme.x is not None and scheme.mu is not None
    assert scheme.x_no_grad is not None and scheme.mu_no_grad is not None
    assert scheme.x.shape[0] == scheme.N
    assert scheme.mu.shape[0] == scheme.N
    assert scheme.x_no_grad.shape[0] == scheme.N
    assert scheme.mu_no_grad.shape[0] == scheme.N


@pytest.mark.parametrize("proj", projector_types)
@pytest.mark.parametrize("ls", lss)
def test_neural_galerkin_compute_model(proj, ls):
    N_COLLOC = 10
    kwargs = {"ls_bool": ls, "n_collocation": N_COLLOC}
    scheme = get_neuralGalerkin_scheme(proj, "euler_exp", **kwargs)

    scheme.sampling()
    scheme.compute_model(0.0)

    if not ls:
        assert scheme.M is not None
        assert scheme.f is not None
        assert scheme.f.shape[0] == scheme.nb_params
        assert scheme.M.shape[0] == scheme.nb_params
        assert scheme.M.shape[1] == scheme.nb_params

    else:
        assert scheme.M is None
        assert scheme.f is not None
        # print(scheme.f.shape)
        assert scheme.f.shape == (N_COLLOC, 1)


def test_neural_galerkin_residual():
    N_COLLOC = 10
    kwargs = {"n_collocation": N_COLLOC}
    scheme = get_neuralGalerkin_scheme(
        TimeDiscreteNaturalGradientProjector, "euler_exp", **kwargs
    )

    scheme.sampling()
    res = scheme.residual(0.0, scheme.x, scheme.mu)

    assert isinstance(res, torch.Tensor)
    assert res.shape[0] == scheme.x.shape[0]


def test_neural_galerkin_inner_update_lstsq():
    N_COLLOC = 10
    kwargs = {"ls_bool": True, "n_collocation": N_COLLOC}

    scheme = get_neuralGalerkin_scheme(
        TimeDiscreteNaturalGradientProjector, scheme="euler_exp", **kwargs
    )

    scheme.sampling()
    update_lstsq = scheme.inner_update_lstsq(0.0)

    assert isinstance(update_lstsq, torch.Tensor)
    assert update_lstsq.shape[0] == scheme.nb_params


def test_neural_galerkin_inner_update_matrix():
    N_COLLOC = 10
    kwargs = {"ls_bool": False, "n_collocation": N_COLLOC}

    scheme = get_neuralGalerkin_scheme(
        TimeDiscreteNaturalGradientProjector, scheme="euler_exp", **kwargs
    )

    scheme.sampling()
    update_matrix = scheme.inner_update_matrix(0.0)

    assert isinstance(update_matrix, torch.Tensor)
    assert update_matrix.shape[0] == scheme.nb_params


@pytest.mark.parametrize("ls", lss)
def test_neural_galerkin_inner_rk_step(ls):
    N_COLLOC = 10
    kwargs = {"ls_bool": ls, "n_collocation": N_COLLOC}
    scheme = get_neuralGalerkin_scheme(
        TimeDiscreteNaturalGradientProjector, scheme="euler_exp", **kwargs
    )

    scheme.sampling()
    k1 = scheme.inner_rk_step(0.0, 0)

    assert isinstance(k1, torch.Tensor)
    assert k1.shape[0] == scheme.nb_params


@pytest.mark.parametrize("ls", lss)
@pytest.mark.parametrize("scheme_str", schemes)
def test_neural_galerkin_update(scheme_str, ls):
    N_COLLOC = 10
    kwargs = {"ls_bool": ls, "n_collocation": N_COLLOC}
    scheme = get_neuralGalerkin_scheme(
        TimeDiscreteNaturalGradientProjector, scheme=scheme_str, **kwargs
    )

    scheme.update(0.0, 0.1)

    assert len(scheme.list_theta) > 0 and len(scheme.list_theta[0]) == scheme.nb_params

    scheme.update(0.1, 0.2)

    assert len(scheme.list_theta) > 0 and len(scheme.list_theta[0]) == scheme.nb_params
