import pytest
import torch

from scimba_torch.approximation_space.nn_space import (
    NNxSpace,
    NNxSpaceSplit,
    SeparatedNNxSpace,
)
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.utils.scimba_tensors import LabelTensor


def test_alloc_nnspace():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    print(type(w))
    w1 = w.get_components(index=0)
    _, _, w31 = w.get_components()
    assert w.shape == (10, 3)
    assert w1.shape == (10, 1)
    assert w31.shape == (10, 1)


def test_best_approx():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler, layer_sizes=[3, 3])
    assert len(space.best_approx) == 0
    with pytest.warns(RuntimeWarning):
        space.load_from_best_approx()
    space.update_best_approx()
    a = space.state_dict()
    b = space.best_approx["model_state_dict"]
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    all_best_params = torch.cat([b[v].flatten() for v in b], axis=-1)
    assert torch.all(all_current_params == all_best_params)
    theta = space.get_dof(flag_format="tensor")
    theta2 = torch.zeros_like(theta)
    space.set_dof(theta2)
    a = space.state_dict()
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    assert not torch.all(all_current_params == all_best_params)


def test_dict_for_save():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler, layer_sizes=[3, 3])
    # check equality between current params and saved params
    state_dict = space.dict_for_save()
    a = space.state_dict()
    b = state_dict["current_state_dict"]
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    all_saved_params = torch.cat([b[v].flatten() for v in b], axis=-1)
    assert torch.all(all_current_params == all_saved_params)
    assert "best_state_dict" not in state_dict

    # check that changing current params does not change saved params
    theta = space.get_dof(flag_format="tensor")
    theta2 = torch.zeros_like(theta)
    space.set_dof(theta2)
    a = space.state_dict()
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    assert not torch.all(all_current_params == all_saved_params)

    # check saving best approx
    space.update_best_approx()
    theta2 = torch.ones_like(theta)
    space.set_dof(theta2)
    state_dict = space.dict_for_save()
    assert "best_state_dict" in state_dict
    c = state_dict["best_state_dict"]
    all_best_params = torch.cat([c[v].flatten() for v in c], axis=-1)
    assert torch.all(all_best_params == torch.zeros_like(all_best_params))


def test_load_from_dict():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler, layer_sizes=[3, 3])

    # test with no best approx
    state_dict = space.dict_for_save()
    assert "best_state_dict" not in state_dict
    space.update_best_approx()
    theta = space.get_dof(flag_format="tensor")
    space.set_dof(torch.zeros_like(theta))
    a = space.state_dict()
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    assert torch.all(all_current_params == torch.zeros_like(all_current_params))
    space.load_from_dict(state_dict)
    assert len(space.best_approx) == 0
    a = space.state_dict()
    b = state_dict["current_state_dict"]
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    all_saved_params = torch.cat([b[v].flatten() for v in b], axis=-1)
    assert torch.all(all_current_params == all_saved_params)

    # test with best approx
    space.set_dof(torch.zeros_like(theta))
    space.update_best_approx()
    space.set_dof(torch.ones_like(theta))
    state_dict = space.dict_for_save()
    space.set_dof(torch.zeros_like(theta))
    space.load_from_dict(state_dict)
    a = space.state_dict()
    b = space.best_approx["model_state_dict"]
    all_current_params = torch.cat([a[v].flatten() for v in a], axis=-1)
    all_best_params = torch.cat([b[v].flatten() for v in b], axis=-1)
    assert torch.all(all_current_params == torch.ones_like(all_current_params))
    assert torch.all(all_best_params == torch.zeros_like(all_best_params))


def test_grad_nnspace():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    x1, x2 = x.get_components()
    w1 = w.get_components(index=0)
    _, _, w31 = w.get_components()
    dw1_dx1, _ = space.grad(w1, x)
    _, dw1w3_dx2 = space.grad(w1 * w31, x)
    assert x1.shape == (10, 1)
    assert dw1_dx1.shape == (10, 1)
    assert dw1w3_dx2.shape == (10, 1)


def test_get_set_dof():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(4)
    w = space.evaluate(x, mu)
    theta = space.get_dof(flag_format="tensor")
    space.set_dof(theta * 2.0)
    w2 = space.evaluate(x, mu)
    assert not torch.allclose(w.w, w2.w)


# Subdomain 1 covers 1/16 of the square, so 100 uniform points miss it with
# probability (15/16)^100 ~ 0.16%. The draws are therefore seeded: with
# SEED_WITH_LABEL_1, 7 points fall in subdomain 1; with SEED_WITHOUT_LABEL_1,
# none does (found by search, 10 such seeds in 0..4999). Both hold for the
# double precision CPU generator only, hence the `cpu_double` fixture:
# scimba_torch selects CUDA when it is available.
SEED_WITH_LABEL_1 = 0
SEED_WITHOUT_LABEL_1 = 394

SEED_HINT = (
    "The seeded draw no longer gives what this test expects (torch's random "
    "generator may have changed). Run `python "
    "tests/test_torch/approximation_space/test_nn_space.py` to list seeds with "
    "and without points of label 1, and update SEED_WITH_LABEL_1 or "
    "SEED_WITHOUT_LABEL_1 accordingly."
)


@pytest.fixture
def cpu_double():
    """Default dtype double and default device cpu, for a reproducible draw."""
    device = torch.get_default_device()
    torch.set_default_dtype(torch.double)
    torch.set_default_device("cpu")
    yield
    torch.set_default_dtype(torch.double)
    torch.set_default_device(device)


def _two_subdomain_square():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    subdomain_1 = Square2D([(-0.6, -0.1), (-0.6, -0.1)], is_main_domain=False)
    subdomain_2 = Square2D([(0.2, 0.8), (0.2, 0.8)], is_main_domain=False)
    domain_x.add_subdomain(subdomain_1)
    domain_x.add_subdomain(subdomain_2)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    return domain_x, sampler


def _n_label_1(seed, out_size=None):
    """Points of label 1 in the draw of a test seeded with ``seed``.

    Replays the test: the space (``out_size`` outputs) is built before the
    draw, as in the tests that build one.
    """
    torch.manual_seed(seed)
    domain_x, sampler = _two_subdomain_square()
    if out_size is not None:
        NNxSpace(out_size, 1, GenericMLP, domain_x, sampler)
    x, _ = sampler.sample(100)
    return int((x.labels == 1).sum())


def test_get_components_missing_label(cpu_double):
    torch.manual_seed(SEED_WITHOUT_LABEL_1)
    _, sampler = _two_subdomain_square()
    x, _ = sampler.sample(100)
    assert not (x.labels == 1).any(), (
        f"seed {SEED_WITHOUT_LABEL_1} now gives points of label 1. {SEED_HINT}"
    )
    with pytest.raises(ValueError, match="No coordinates with label 1"):
        x.get_components(label=1)


def test_grad_subdomain(cpu_double):
    torch.manual_seed(SEED_WITH_LABEL_1)
    domain_x, sampler = _two_subdomain_square()
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(100)
    assert (x.labels == 1).any(), (
        f"seed {SEED_WITH_LABEL_1} now gives no point of label 1. {SEED_HINT}"
    )
    x1_1, x2_1 = x.get_components(label=1)
    w = space.evaluate(x, mu)
    w1, w2, w3 = w.get_components()
    w1_x1, w1_x2 = space.grad(w1, x)
    w1_x1_1 = w.restrict_to_labels(w1_x1, labels=[1])
    assert x1_1.shape == w1_x1_1.shape


def test_grad_subdomain_scalar(cpu_double):
    torch.manual_seed(SEED_WITH_LABEL_1)
    domain_x, sampler = _two_subdomain_square()
    space = NNxSpace(1, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(100)
    assert (x.labels == 1).any(), (
        f"seed {SEED_WITH_LABEL_1} now gives no point of label 1. {SEED_HINT}"
    )
    x1_1, x2_1 = x.get_components(label=1)
    w = space.evaluate(x, mu)
    w_x1, w_x2 = space.grad(w, x)
    w_x1_1 = w.restrict_to_labels(w_x1, labels=[1])
    assert x1_1.shape == w_x1_1.shape


def test_jacobian():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpace(3, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(10)
    J = space.jacobian(x, mu)
    assert J.shape == (10, space.ndof, 3)


def test_alloc_splitnnspace():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )

    def pre_processing_x(x: LabelTensor):
        return torch.cos(x.x)

    def pre_processing_mu(mu: LabelTensor):
        return torch.sin(mu.x)

    def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
        return torch.tanh(inputs)

    space = NNxSpaceSplit(
        3,
        1,
        GenericMLP,
        domain_x,
        sampler,
        pre_processing_x=pre_processing_x,
        pre_processing_mu=pre_processing_mu,
        post_processing=post_processing,
    )
    x, mu = sampler.sample(10)
    w = space.evaluate(x, mu)
    w1 = w.get_components(index=0)
    _, _, w31 = w.get_components()
    assert w.shape == (10, 3)
    assert w1.shape == (10, 1)
    assert w31.shape == (10, 1)


def test_split_jacobian():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = NNxSpaceSplit(3, 1, GenericMLP, domain_x, sampler)
    x, mu = sampler.sample(10)
    J = space.jacobian(x, mu)
    assert J.shape == (10, space.ndof, 3)


def test_separated_jacobian():
    domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 2.0)])]
    )
    space = SeparatedNNxSpace(
        2, 1, 4, GenericMLP, domain_x, sampler, layer_sizes=[10, 10]
    )  # rank =4
    x, mu = sampler.sample(10)
    space.evaluate(x, mu)
    J = space.jacobian(x, mu)
    assert J.shape == (10, space.ndof, 2)


if __name__ == "__main__":
    # The seeds of the label-1 tests first, in the conditions of `cpu_double`,
    # so that they are listed even when those tests fail.
    torch.set_default_dtype(torch.double)
    torch.set_default_device("cpu")
    seeds = range(5000)
    with_label_1 = [s for s in seeds if all(_n_label_1(s, o) > 0 for o in (3, 1))]
    without_label_1 = [s for s in seeds if _n_label_1(s) == 0]
    print("seeds with points of label 1 (SEED_WITH_LABEL_1):", with_label_1[:10])
    print("seeds without (SEED_WITHOUT_LABEL_1):", without_label_1[:10])

    test_alloc_nnspace()
    test_grad_nnspace()
    test_get_set_dof()
    test_jacobian()
    test_get_components_missing_label(None)
    test_grad_subdomain(None)
    test_grad_subdomain_scalar(None)
    test_alloc_splitnnspace()
    test_split_jacobian()
    test_separated_jacobian()

    print("all tests passed!!!")
