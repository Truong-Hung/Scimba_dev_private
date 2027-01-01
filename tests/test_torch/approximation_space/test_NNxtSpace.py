import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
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
    kwargs = {}
    space = NNxtSpace(nbOutput, len(domain_mu), GenericMLP, domain_x, sampler, **kwargs)

    assert space.in_size == 4
    assert space.out_size == nbOutput
    assert space.spatial_domain is domain_x
    assert space.integrator is sampler
    assert space.type_space == "time_space"
    assert callable(space.pre_processing)
    # check space.pre_processing
    t, x, mu = (
        LabelTensor(torch.rand((10, 1))),
        LabelTensor(torch.rand((10, 2))),
        LabelTensor(torch.rand((10, 1))),
    )
    assert torch.all(
        space.pre_processing(t, x, mu) == torch.cat([t.x, x.x, mu.x], dim=-1)
    )
    # check space.post_processing
    assert torch.all(space.post_processing(x.x, t, x, mu) == x.x)

    assert space.pre_processing_out_size == 4
    assert space.post_processing_in_size == nbOutput

    assert space.network.in_size == space.pre_processing_out_size
    assert space.network.out_size == space.post_processing_in_size

    assert space.ndof == space.network.parameters(flag_format="tensor").shape[0]

    def pre_processing(t, x, mu):
        return torch.cat([t.x, x.x, x.x, mu.x], dim=1) + 1

    def post_processing(inputs, t, x, mu):
        x1, x2 = x.get_components()
        return inputs[:nbOutput] * (x1 + 1.0) * (x1 - 1.0) * (x2 + 1.0) * (x2 - 1.0)

    kwargs = {
        "pre_processing": pre_processing,
        "post_processing": post_processing,
        "pre_processing_out_size": 6,
        "post_processing_in_size": nbOutput + 1,
    }

    space = NNxtSpace(nbOutput, len(domain_mu), GenericMLP, domain_x, sampler, **kwargs)
    assert space.pre_processing is pre_processing
    assert space.post_processing is post_processing

    assert space.pre_processing_out_size == 6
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
    DiscontinuousMLP,
    PirateNet,
    SirenNet,
    GenericResNet,
]


net_types_small = [GenericMLP, DiscontinuousMLP, PirateNet]


def domain_sampler_space(nbOutput, net, ppp=False):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_t = (0.0, 1.0)
    domain_mu = [(1.0, 2.0)]

    if net is FlippedMLP:
        domain_mu = []

    def pre_processing(t, x, mu):
        return torch.cat([t.x, x.x, mu.x], dim=1) + 1

    def post_processing(inputs, t, x, mu):
        x1, x2 = x.get_components()
        t1 = t.get_components()
        return inputs * t1 * (x1 + 1.0) * (x1 - 1.0) * (x2 + 1.0) * (x2 - 1.0)

    kwargs = {}
    kwargs["parameters_bounds"] = domain_mu

    if ppp:
        kwargs["pre_processing"] = pre_processing
        kwargs["post_processing"] = post_processing

    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )
    space = NNxtSpace(nbOutput, len(domain_mu), net, domain_x, sampler, **kwargs)
    return domain_x, sampler, space


def test_init_error():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = []
    domain_t = (0.0, 1.0)
    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
            UniformParametricSampler(domain_mu),
        ]
    )
    with pytest.raises(ValueError):
        NNxtSpace(3, len(domain_mu), PeriodicMLP, domain_x, sampler)

    with pytest.raises(ValueError):
        NNxtSpace(3, len(domain_mu), FlippedMLP, domain_x, sampler)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types)
@pytest.mark.parametrize("ppp", [False, True])
def test_init_evaluate(nbOutput, net, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, net, ppp)
    t, x, mu = sampler.sample(10)
    w = space.evaluate(t, x, mu)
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
        t, x, mu = sampler.sample(10)
        x = LabelTensor(
            torch.cat(
                (x.x[:, 0:1], torch.ones_like(x.x[:, 0:1], requires_grad=True)), dim=-1
            )
        )
        w = space.evaluate(t, x, mu)
        ws = w.get_components()
        if nbOutput == 1:
            ws = tuple((ws,))
        assert all(torch.all(ww == 0.0) for ww in ws)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types_small)
@pytest.mark.parametrize("ppp", [False, True])
def test_get_set_dof(nbOutput, net, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, net, ppp)
    t, x, mu = sampler.sample(4)
    w = space.evaluate(t, x, mu)
    theta = space.get_dof(flag_format="tensor")
    space.set_dof(theta * 2.0)
    w2 = space.evaluate(t, x, mu)
    assert not torch.allclose(w.w, w2.w)

    theta0 = space.get_dof(flag_format="tensor")

    theta = space.get_dof(flag_format="list")
    assert isinstance(theta, list)

    theta = space.get_dof(flag_format="tensor", flag_scope="all")
    theta2 = space.get_dof(flag_format="tensor", flag_scope="last_layer")
    theta3 = space.get_dof(flag_format="tensor", flag_scope="except_last_layer")

    assert (len(theta2) < len(theta)) and (len(theta3) < len(theta))

    space.set_dof(theta0)
    w = space.evaluate(t, x, mu)
    space.set_dof(theta0 * 2.0)
    w2 = space.evaluate(t, x, mu)

    space.set_dof(theta0)
    theta0_last = space.get_dof(flag_format="tensor", flag_scope="last_layer")
    space.set_dof(theta0_last * 2.0, flag_scope="last_layer")
    w3 = space.evaluate(t, x, mu)
    assert not torch.allclose(w2.w, w3.w)

    space.set_dof(theta0)
    theta0_except = space.get_dof(flag_format="tensor", flag_scope="except_last_layer")
    space.set_dof(theta0_except * 2.0, flag_scope="except_last_layer")
    w4 = space.evaluate(t, x, mu)
    assert not torch.allclose(w2.w, w4.w)
    assert not torch.allclose(w3.w, w4.w)


#
@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types_small)
@pytest.mark.parametrize("ppp", [False, True])
def test_jacobian(nbOutput, net, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, net, ppp)
    t, x, mu = sampler.sample(10)
    J = space.jacobian(t, x, mu)
    assert J.shape == (10, space.ndof, nbOutput)
