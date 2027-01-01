import torch

from scimba_torch.approximation_space.kernelx_space import (
    GaussianKernel,
    KernelxSpace,
)
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
    LinearProjector,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.utils.scimba_tensors import LabelTensor


# test function for tests
def func_test(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    sigma = 0.4
    return torch.sin(torch.cos(x1) * torch.sin(x2) / (2 * sigma**2))


def test_kernel_space_alloc():
    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space1 = KernelxSpace(
        1,
        0,
        kernel_type=GaussianKernel,
        nb_centers=10,
        spatial_domain=domain_x,
        beta=2.5,
        integrator=sampler,
    )
    x, mu = sampler.sample(100)
    centers = space1.centers
    assert centers.shape == (10, 2)
    assert x.shape == (100, 2)


def test_kernel_eval_alloc():
    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.0 + 1e-5)])]
    )
    space1 = KernelxSpace(
        1,
        1,
        kernel_type=GaussianKernel,
        nb_centers=10,
        spatial_domain=domain_x,
        beta=2.5,
        integrator=sampler,
    )
    x, mu = sampler.sample(100)
    w = space1.evaluate(x, mu, with_last_layer=True)
    res = w.get_components(index=0)
    assert res.shape == (100, 1)  # nb_samples, 1


def test_kernel_get_dof():
    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space1 = KernelxSpace(
        1,
        0,
        kernel_type=GaussianKernel,
        nb_centers=10,
        spatial_domain=domain_x,
        beta=2.5,
        integrator=sampler,
    )
    ndof = space1.ndof
    print("fd,kfdf,", ndof)
    assert (
        ndof == 10 * 2 + 10 + 10 + 1
    )  # 10 centers (2 coordinates each) + 10 sampled 1D parameters  + 10 eps+ 1 bias


def test_LinearProjector_spectral():
    torch.manual_seed(0)

    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space1 = KernelxSpace(
        1,
        0,
        kernel_type=GaussianKernel,
        nb_centers=500,
        spatial_domain=domain_x,
        beta=2.5,
        integrator=sampler,
        anisotropic=True,
    )
    p = LinearProjector(space1, func_test)
    p.solve(n_collocation=500, verbose=True)

    tol = 1e-4
    assert p.losses.loss.item() < tol


def test_CollocationProjector_spectral():
    torch.manual_seed(0)

    domain_x = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])
    space1 = KernelxSpace(
        1,
        0,
        kernel_type=GaussianKernel,
        nb_centers=100,
        spatial_domain=domain_x,
        beta=2.5,
        integrator=sampler,
        anisotropic=True,
    )
    opt_1 = {
        "name": "adam",
        "optimizer_args": {"lr": 4.0e-2},
    }
    default_opt = OptimizerData(opt_1)
    p1 = CollocationProjector(space1, func_test, optimizers=default_opt)
    p1.solve(
        epochs=100, n_collocation=100, verbose=False
    )  # verbose=False to avoid too many prints
    tol = 5e-2
    lossend = p1.losses.loss_history[-1]
    assert lossend < tol


if __name__ == "__main__":
    test_kernel_space_alloc()
    test_kernel_eval_alloc()
    test_kernel_get_dof()
    test_LinearProjector_spectral()
    test_CollocationProjector_spectral()
    print("all the tests are ok !!")
