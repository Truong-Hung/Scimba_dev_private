import pytest
import torch

from scimba_torch.approximation_space.nn_space import SeparatedNNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.discontinuous_mlp import (
    DiscontinuousMLP,
)
from scimba_torch.neural_nets.coordinates_based_nets.features import (
    FlippedMLP,
    FourierMLP,
    MultiScaleFourierMLP,
    PeriodicMLP,
    PeriodicResNet,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP, GenericMMLP
from scimba_torch.neural_nets.coordinates_based_nets.pirate_net import PirateNet
from scimba_torch.neural_nets.coordinates_based_nets.res_net import GenericResNet
from scimba_torch.neural_nets.coordinates_based_nets.siren import SirenNet
from scimba_torch.utils.scimba_tensors import LabelTensor

net_types = [
    GenericMLP,
    GenericMMLP,
    FourierMLP,
    MultiScaleFourierMLP,
    PirateNet,
    SirenNet,
    GenericResNet,
]

# one net per construction branch (plain, Fourier features, residual gated)
net_types_small = [GenericMLP, FourierMLP, PirateNet]

# NB_UNKNOWNS = 2
# NB_PARAMETERS = 1
# RANK = 4
# TODO: generate RANK permutations of the first four structures below
tensor_structures = [
    [[3]],
    [[1, 2]],
    # [[2, 1]],
    [[1, 1, 1]],
    [[3], [1, 2], [2, 1], [1, 1, 1]],
]


def domain_sampler_space(nbOutput, rank, net, tensor_structure, ppp=False):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = [(1.0, 2.0), (3.0, 4.0)]

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    def pre_processing(x, mu):
        return torch.cat([x.x, mu.x], dim=1) + 1

    def post_processing(inputs, x, mu):
        x1, x2 = x.get_components()
        return inputs * (x1 + 1.0) * (x1 - 1.0) * (x2 + 1.0) * (x2 - 1.0)

    kwargs = {}
    kwargs["layer_sizes"] = [10, 10]
    kwargs["tensor_structure"] = (
        (tensor_structure * rank) if len(tensor_structure) == 1 else tensor_structure
    )
    if ppp:
        kwargs["pre_processing"] = pre_processing
        kwargs["post_processing"] = post_processing

    space = SeparatedNNxSpace(
        nbOutput,
        len(domain_mu),
        rank,
        net,
        domain_x,
        sampler,
        **kwargs,
    )
    return domain_x, sampler, space


def test_init_error():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = []

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    with pytest.raises(ValueError):
        SeparatedNNxSpace(2, len(domain_mu), 4, PeriodicMLP, domain_x, sampler)

    with pytest.raises(ValueError):
        SeparatedNNxSpace(2, len(domain_mu), 4, FlippedMLP, domain_x, sampler)

    with pytest.raises(ValueError):
        SeparatedNNxSpace(2, len(domain_mu), 4, DiscontinuousMLP, domain_x, sampler)

    with pytest.raises(ValueError):
        SeparatedNNxSpace(2, len(domain_mu), 4, PeriodicResNet, domain_x, sampler)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("rank", [1, 4])
@pytest.mark.parametrize("net", net_types_small)
@pytest.mark.parametrize("tensor_structure", tensor_structures)
@pytest.mark.parametrize("ppp", [False, True])
def test_alloc_evaluate(nbOutput, rank, net, tensor_structure, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, rank, net, tensor_structure, ppp)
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

    with pytest.raises(ValueError):
        space.evaluate(x, mu, with_last_layer=False)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("rank", [1, 4])
@pytest.mark.parametrize("net", net_types_small)
@pytest.mark.parametrize("tensor_structure", tensor_structures)
@pytest.mark.parametrize("ppp", [False, True])
def test_jacobian(nbOutput, rank, net, tensor_structure, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, rank, net, tensor_structure, ppp)
    x, mu = sampler.sample(10)
    space.evaluate(x, mu)
    J = space.jacobian(x, mu)
    assert J.shape == (10, space.ndof, nbOutput)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("rank", [1, 4])
@pytest.mark.parametrize("net", net_types_small)
@pytest.mark.parametrize("tensor_structure", tensor_structures)
@pytest.mark.parametrize("ppp", [False, True])
def test_get_set_dof(nbOutput, rank, net, tensor_structure, ppp):
    _, sampler, space = domain_sampler_space(nbOutput, rank, net, tensor_structure, ppp)
    x, mu = sampler.sample(4)
    w = space.evaluate(x, mu)

    theta = space.get_dof(flag_format="tensor")
    space.set_dof(theta * 2.0)
    w2 = space.evaluate(x, mu)
    assert not torch.allclose(w.w, w2.w)

    theta = space.get_dof(flag_format="list")
    assert isinstance(theta, list)

    with pytest.raises(ValueError):
        space.get_dof(flag_format="tensor", flag_scope="last_layer")

    with pytest.raises(ValueError):
        space.get_dof(flag_format="test", flag_scope="all")

    with pytest.raises(ValueError):
        space.set_dof(theta, flag_scope="last_layer")
