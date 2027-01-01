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

net_types_small = [GenericMLP, DiscontinuousMLP, PirateNet]


def domain_sampler_space(nbOutput, net):
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    domain_mu = [(1.0, 2.0)]

    if net is FlippedMLP:
        domain_mu = []

    kwargs = {}
    kwargs["parameters_bounds"] = domain_mu

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )
    space = NNxSpace(nbOutput, len(domain_mu), net, domain_x, sampler, **kwargs)
    return domain_x, sampler, space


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


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types)
def test_init(nbOutput, net):
    _, sampler, space = domain_sampler_space(nbOutput, net)
    assert space.nb_unknowns == nbOutput
    assert len(space.best_approx) == 0


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types)
def test_evaluate(nbOutput, net):
    _, sampler, space = domain_sampler_space(nbOutput, net)
    x, mu = sampler.sample(10)
    w = (space.evaluate(x, mu)).w
    assert w.shape == (10, nbOutput)


@pytest.mark.parametrize("nbOutput", [1, 3])
@pytest.mark.parametrize("net", net_types_small)
def test_grad(nbOutput, net):
    _, sampler, space = domain_sampler_space(nbOutput, net)
    x, mu = sampler.sample(10)

    w = space.evaluate(x, mu)

    if nbOutput == 1:
        wx1, wx2 = space.grad(w, x)
        assert isinstance(wx1, torch.Tensor)
        assert isinstance(wx2, torch.Tensor)
        assert (wx1.shape == (10, 1)) and (wx2.shape == (10, 1))

        with pytest.raises(ValueError):
            space.grad(w, x.x)

        wx1, wx2 = space.grad(w.w, x)
        assert isinstance(wx1, torch.Tensor)
        assert isinstance(wx2, torch.Tensor)
        assert (wx1.shape == (10, 1)) and (wx2.shape == (10, 1))

        if net not in [FlippedMLP]:
            wmu = space.grad(w, mu)
            assert isinstance(wmu, torch.Tensor)
            assert wmu.shape == (10, 1)

    if nbOutput > 1:
        with pytest.raises(ValueError):
            space.grad(w, x)

        with pytest.raises(ValueError):
            space.grad(w.w, x)

        w = w.w
        for i in range(0, nbOutput):
            wx1, wx2 = space.grad(w[..., i : i + 1], x)
            assert isinstance(wx1, torch.Tensor)
            assert isinstance(wx2, torch.Tensor)
            assert (wx1.shape == (10, 1)) and (wx2.shape == (10, 1))

            if net not in [FlippedMLP]:
                wmu = space.grad(w[..., i : i + 1], mu)
                assert isinstance(wmu, torch.Tensor)
                assert wmu.shape == (10, 1)


@pytest.mark.parametrize("nbOutput", [1, 2])
@pytest.mark.parametrize("net", net_types_small)
def test_dict_save_load(nbOutput, net):
    _, sampler, space = domain_sampler_space(nbOutput, net)
    x, mu = sampler.sample(4)
    w = space.evaluate(x, mu)
    d = space.dict_for_save()

    theta = space.get_dof(flag_format="tensor")
    space.set_dof(theta * 2.0)
    w2 = space.evaluate(x, mu)
    assert not torch.allclose(w.w, w2.w)

    space.load_from_dict(d)
    w3 = space.evaluate(x, mu)
    assert torch.allclose(w.w, w3.w)

    space.update_best_approx()
    d = space.dict_for_save()
    assert "best_state_dict" in d

    space.load_from_dict(d)
    assert len(space.best_approx) > 0


@pytest.mark.parametrize("nbOutput", [1, 2])
@pytest.mark.parametrize("net", net_types_small)
def test_update_load_best_approx(nbOutput, net):
    _, sampler, space = domain_sampler_space(nbOutput, net)
    x, mu = sampler.sample(4)

    w = space.evaluate(x, mu)
    space.update_best_approx()

    theta = space.get_dof(flag_format="tensor")
    space.set_dof(theta * 2.0)
    w2 = space.evaluate(x, mu)
    assert not torch.allclose(w.w, w2.w)

    space.load_from_best_approx()
    w3 = space.evaluate(x, mu)
    assert torch.allclose(w.w, w3.w)

    with pytest.warns(RuntimeWarning):
        _, sampler, space = domain_sampler_space(nbOutput, net)
        space.load_from_best_approx()
