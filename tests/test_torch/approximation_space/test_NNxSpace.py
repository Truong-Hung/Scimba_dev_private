import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.discontinuous_mlp import (
    DiscontinuousMLP,
)
from scimba_torch.neural_nets.coordinates_based_nets.features import (
    FlippedMLP,
    FourierMLP,
    FourierResNet,
    MultiScaleFourierMLP,
    MultiScaleFourierResNet,
    PeriodicMLP,
    PeriodicResNet,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP, GenericMMLP
from scimba_torch.neural_nets.coordinates_based_nets.pirate_net import PirateNet
from scimba_torch.neural_nets.coordinates_based_nets.res_net import GenericResNet
from scimba_torch.neural_nets.coordinates_based_nets.siren import SirenNet
from scimba_torch.utils.scimba_tensors import LabelTensor


@pytest.mark.parametrize("nbOutput", [1, 2])
def test_NNxSpace_init(nbOutput):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = [(1.0, 2.0)]

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    kwargs = {"parameters_bounds": domain_mu}
    space = NNxSpace(nbOutput, len(domain_mu), PeriodicMLP, domain_x, sampler, **kwargs)

    assert space.in_size == 3
    assert space.out_size == nbOutput
    assert space.spatial_domain is domain_x
    assert space.integrator is sampler
    assert space.type_space == "space"
    assert callable(space.pre_processing)
    # check space.pre_processing
    x, mu = LabelTensor(torch.rand((10, 2))), LabelTensor(torch.rand((10, 1)))
    assert torch.all(space.pre_processing(x, mu) == torch.cat([x.x, mu.x], dim=-1))
    # check space.post_processing
    assert torch.all(space.post_processing(x.x, x, mu) == x.x)

    assert space.pre_processing_out_size == 3
    assert space.post_processing_in_size == nbOutput

    assert space.network.in_size == space.pre_processing_out_size
    assert space.network.out_size == space.post_processing_in_size

    periods = torch.tensor(domain_x.bounds.tolist() + domain_mu)
    lower, upper = periods.T
    periods = upper - lower
    assert torch.all(space.network.features.layer.periods == periods)

    assert space.ndof == space.network.parameters(flag_format="tensor").shape[0]

    def pre_processing(x, mu):
        return torch.cat([x.x, x.x, mu.x], dim=1) + 1

    def post_processing(inputs, x, mu):
        x1, x2 = x.get_components()
        return inputs[:nbOutput] * (x1 + 1.0) * (x1 - 1.0) * (x2 + 1.0) * (x2 - 1.0)

    kwargs = {
        "pre_processing": pre_processing,
        "post_processing": post_processing,
        "pre_processing_out_size": 5,
        "post_processing_in_size": nbOutput + 1,
    }

    space = NNxSpace(nbOutput, len(domain_mu), GenericMLP, domain_x, sampler, **kwargs)
    assert space.pre_processing is pre_processing
    assert space.post_processing is post_processing

    assert space.pre_processing_out_size == 5
    assert space.post_processing_in_size == nbOutput + 1

    assert space.network.in_size == space.pre_processing_out_size
    assert space.network.out_size == space.post_processing_in_size


net_types = [
    GenericMLP,
    GenericMMLP,
    FourierMLP,
    FourierResNet,
    MultiScaleFourierMLP,
    MultiScaleFourierResNet,
    FlippedMLP,
    PeriodicMLP,
    DiscontinuousMLP,
    PirateNet,
    SirenNet,
    GenericResNet,
    PeriodicResNet,
]


net_types_small = [GenericMLP, DiscontinuousMLP, PirateNet]


def domain_sampler_space(nbOutput, net, ppp=False):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = [(1.0, 2.0)]

    if net is FlippedMLP:
        domain_mu = []

    def pre_processing(x, mu):
        return torch.cat([x.x, mu.x], dim=1) + 1

    def post_processing(inputs, x, mu):
        x1, x2 = x.get_components()
        return inputs * (x1 + 1.0) * (x1 - 1.0) * (x2 + 1.0) * (x2 - 1.0)

    kwargs = {}
    kwargs["parameters_bounds"] = domain_mu

    if ppp:
        kwargs["pre_processing"] = pre_processing
        kwargs["post_processing"] = post_processing

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    space = NNxSpace(nbOutput, len(domain_mu), net, domain_x, sampler, **kwargs)
    return domain_x, sampler, space


def domain_sampler_space_subdomain(nbOutput, net):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    subdomain_1 = Square2D([(-0.6, -0.1), (-0.6, -0.1)], is_main_domain=False)
    subdomain_2 = Square2D([(0.2, 0.8), (0.2, 0.8)], is_main_domain=False)
    domain_x.add_subdomain(subdomain_1)
    domain_x.add_subdomain(subdomain_2)
    domain_mu = [(1.0, 2.0)]

    if net is FlippedMLP:
        domain_mu = []

    kwargs = {}
    kwargs["parameters_bounds"] = domain_mu

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    space = NNxSpace(3, len(domain_mu), net, domain_x, sampler, **kwargs)
    return domain_x, sampler, space


def test_init_error_PeriodicMLP():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = []
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    NNxSpace(3, len(domain_mu), PeriodicMLP, domain_x, sampler)

    domain_mu = [(1.0, 2.0)]
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    with pytest.raises(KeyError):
        NNxSpace(3, len(domain_mu), PeriodicMLP, domain_x, sampler)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types)
@pytest.mark.parametrize("ppp", [False, True])
def test_init_evaluate(nbOutput, net, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, net, ppp)
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    # print(type(w))

    ws = w.get_components()
    if nbOutput == 1:
        assert isinstance(ws, torch.Tensor)
        ws = tuple((ws,))
    assert isinstance(ws, tuple)
    assert len(ws) == nbOutput
    assert all(ww.shape == (10, 1) for ww in ws)

    assert w.w.shape == (10, nbOutput)

    if ppp:
        x, mu = sampler.sample(10)
        x = LabelTensor(
            torch.cat(
                (x.x[:, 0:1], torch.ones_like(x.x[:, 0:1], requires_grad=True)), dim=-1
            )
        )
        w = space.evaluate(x, mu)
        ws = w.get_components()
        if nbOutput == 1:
            ws = tuple((ws,))
        assert all(torch.all(ww == 0.0) for ww in ws)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types_small)
def test_get_set_dof(nbOutput, net):
    _, sampler, space = domain_sampler_space(nbOutput, net)
    x, mu = sampler.sample(4)
    w = space.evaluate(x, mu)
    theta = space.get_dof(flag_format="tensor")
    space.set_dof(theta * 2.0)
    w2 = space.evaluate(x, mu)
    assert not torch.allclose(w.w, w2.w)

    theta0 = space.get_dof(flag_format="tensor")

    theta = space.get_dof(flag_format="list")
    assert isinstance(theta, list)

    theta = space.get_dof(flag_format="tensor", flag_scope="all")
    theta2 = space.get_dof(flag_format="tensor", flag_scope="last_layer")
    theta3 = space.get_dof(flag_format="tensor", flag_scope="except_last_layer")

    assert (len(theta2) < len(theta)) and (len(theta3) < len(theta))

    space.set_dof(theta0)
    w = space.evaluate(x, mu)
    space.set_dof(theta0 * 2.0)
    w2 = space.evaluate(x, mu)

    space.set_dof(theta0)
    theta0_last = space.get_dof(flag_format="tensor", flag_scope="last_layer")
    space.set_dof(theta0_last * 2.0, flag_scope="last_layer")
    w3 = space.evaluate(x, mu)
    assert not torch.allclose(w2.w, w3.w)

    space.set_dof(theta0)
    theta0_except = space.get_dof(flag_format="tensor", flag_scope="except_last_layer")
    space.set_dof(theta0_except * 2.0, flag_scope="except_last_layer")
    w4 = space.evaluate(x, mu)
    assert not torch.allclose(w2.w, w4.w)
    assert not torch.allclose(w3.w, w4.w)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types_small)
def test_grad_subdomain(nbOutput, net):
    _, sampler, space = domain_sampler_space_subdomain(nbOutput, net)
    x, mu = sampler.sample(100)

    x1_0, x2_0 = x.get_components(label=0)
    x1_1, x2_1 = x.get_components(label=1)
    w = space.evaluate(x, mu)

    for i in range(0, nbOutput):
        wi = w.get_components(index=i)
        wi_x1, wi_x2 = space.grad(wi, x)
        wi_x1_0 = w.restrict_to_labels(wi_x1, labels=[0])
        wi_x2_0 = w.restrict_to_labels(wi_x2, labels=[0])
        wi_x1_1 = w.restrict_to_labels(wi_x1, labels=[1])
        wi_x2_1 = w.restrict_to_labels(wi_x2, labels=[1])
        assert x1_0.shape == wi_x1_0.shape
        assert x1_1.shape == wi_x1_1.shape
        assert x2_0.shape == wi_x2_0.shape
        assert x2_1.shape == wi_x2_1.shape


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types_small)
@pytest.mark.parametrize("ppp", [False, True])
def test_jacobian(nbOutput, net, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, net, ppp)
    n_samples = 2
    x, mu = sampler.sample(n_samples)
    J = space.jacobian(x, mu)
    assert J.shape == (n_samples, space.ndof, nbOutput)
