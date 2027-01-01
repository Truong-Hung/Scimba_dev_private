import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from scimba_common.plots._utils.plots_1d import (
    __plot_1x_abstract_approx_space,
    _get_mesh_and_mask_and_labels_for_1d_plot,
)
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.numerical_solvers.collocation_projector import (
    NaturalGradientProjector,
)
from scimba_torch.plots._utils.eval_utilities import (
    eval_on_np_tensors,
    eval_scalar_func_on_np_tensors,
)
from scimba_torch.utils.mapping import Mapping
from scimba_torch.utils.scimba_tensors import LabelTensor
from test_torch.plots.common import (
    domain_x_interval,
    get_domain_mu,
    get_domain_t,
    get_domain_v,
    get_mu_values,
    get_t_values,
    get_v_values,
    nnxspace,
    nnxtspace,
    nnxvspace,
)


def test_get_mesh_and_mask_for_1d_plot():
    n_visu = 110

    def check_get_mesh_and_mask_and_labels_for_1d_plot(
        domain_x, domain_x_expected, n_visu
    ):
        mesh_and_mask_and_labels = _get_mesh_and_mask_and_labels_for_1d_plot(
            domain_x, n_visu
        )
        assert isinstance(mesh_and_mask_and_labels[0], tuple)
        assert isinstance(mesh_and_mask_and_labels[0][0], np.ndarray)
        assert mesh_and_mask_and_labels[0][0].shape == (n_visu,)
        assert isinstance(mesh_and_mask_and_labels[1], np.ndarray)
        assert mesh_and_mask_and_labels[1].squeeze().shape == (n_visu,)
        assert isinstance(mesh_and_mask_and_labels[2], np.ndarray)
        assert (
            mesh_and_mask_and_labels[2].shape
            == mesh_and_mask_and_labels[1].squeeze().shape
        )
        assert mesh_and_mask_and_labels[2].dtype == bool
        assert isinstance(mesh_and_mask_and_labels[3], np.ndarray)
        assert (
            mesh_and_mask_and_labels[3].shape
            == mesh_and_mask_and_labels[3].squeeze().shape
        )
        assert mesh_and_mask_and_labels[3].dtype == np.int32
        # print(np.ma.array(mesh_and_mask_and_labels[1],
        #                   mask=mesh_and_mask_and_labels[2]))
        x = torch.tensor(
            np.ma.array(
                mesh_and_mask_and_labels[1], mask=mesh_and_mask_and_labels[2]
            ).compressed()[:, None],
            dtype=torch.get_default_dtype(),
        )
        # print(x)
        y = domain_x_expected.is_inside(x) | domain_x_expected.is_on_boundary(
            x, tol=0.1
        )
        # print(y)
        assert torch.all(y)

    # test on non mapped domain
    domain_x = domain_x_interval()
    domain_x.add_hole(Segment1D((-0.2, 0.2)))
    check_get_mesh_and_mask_and_labels_for_1d_plot(domain_x, domain_x, n_visu)
    # test on mapped domain with invertible mapping
    domain_x = domain_x_interval()
    domain_x.add_hole(Segment1D((-0.2, 0.2)))
    domain_x.set_mapping(
        Mapping.identity(1),
        torch.tensor([[-1.0, 1.0]]),
    )
    check_get_mesh_and_mask_and_labels_for_1d_plot(domain_x, domain_x, n_visu)
    # test on mapped domain with non invertible mapping
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)
    domain_x.add_hole(Segment1D((0.4, 0.5)))
    domain_x.set_mapping(
        Mapping.segment(torch.tensor([2.0]), torch.tensor([3.0])),
        torch.tensor([[2.0, 3.0]]),
    )
    domain_x_expected = Segment1D((2.0, 3.0), is_main_domain=True)
    domain_x_expected.add_hole(Segment1D((2.4, 2.5)))
    check_get_mesh_and_mask_and_labels_for_1d_plot(domain_x, domain_x_expected, n_visu)


def func_x_mu_test_0_param(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    # mu1 = mu.get_components()
    return torch.sin(x1 * 2 * torch.pi)


def func_x_mu_test_1_param(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(x1 * 2 * torch.pi)


def func_x_mu_test_2_param(x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    mu1, mu2 = mu.get_components()
    return mu1 * mu2 * torch.sin(x1 * 2 * torch.pi)


def func_t_x_mu_test_0_param(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    t1 = t.get_components()
    # mu1 = mu.get_components()
    return torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def func_t_x_mu_test_1_param(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    t1 = t.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def func_t_x_mu_test_2_param(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    t1 = t.get_components()
    mu1, mu2 = mu.get_components()
    return mu1 * mu2 * torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def get_func_t_x_mu_test(has_time: bool, nb_params: int):
    if has_time:
        if nb_params == 0:
            return func_t_x_mu_test_0_param
        if nb_params == 1:
            return func_t_x_mu_test_1_param
        if nb_params == 2:
            return func_t_x_mu_test_2_param
    else:
        if nb_params == 0:
            return func_x_mu_test_0_param
        if nb_params == 1:
            return func_x_mu_test_1_param
        if nb_params == 2:
            return func_x_mu_test_2_param
    return NotImplemented


def minus_ux(space, x, mu):
    x.x.requires_grad_()
    w = space.evaluate(x, mu)
    if space.nb_unknowns == 1:
        u = w.get_components()
    else:
        u, _ = w.get_components()
    ux = space.grad(u, x)
    return -ux


def minus_ux_with_time(space, t, x, mu):
    x.x.requires_grad_()
    w = space.evaluate(t, x, mu)
    if space.nb_unknowns == 1:
        u = w.get_components()
    else:
        u, _ = w.get_components()
    ux = space.grad(u, x)
    return -ux


# at most one of: several components, several parameter values, several times
_TXMU_CASES = [
    (comp, npar, nbpv, nbt)
    for comp in ([0], [0, 1])
    for npar in [0, 1, 2]
    for nbpv in [1, 2]
    for nbt in [0, 1, 2]
    if (len(comp) > 1) + (nbpv > 1) + (nbt > 1) <= 1
]


@pytest.mark.parametrize(
    "components,nb_params,nbparam_values,nbtime_values", _TXMU_CASES
)
def test___plot_1x_AbstractApproxSpace_t_x_mu(
    components, nb_params, nbparam_values, nbtime_values
):
    nb_comp = len(components)
    has_time = nbtime_values >= 1
    domain_x = domain_x_interval()
    domain_mu = get_domain_mu(nb_params)
    domain_v = get_domain_v(0)

    domain_t = get_domain_t(has_time)
    mu_values = get_mu_values(nbparam_values, domain_mu)
    t_values = get_t_values(nbtime_values, domain_t)
    v_values = get_v_values(0, domain_v)
    if not has_time:
        space = nnxspace(nb_comp, domain_x, domain_mu)
    else:
        space = nnxtspace(nb_comp, domain_t, domain_x, domain_mu)

    func = get_func_t_x_mu_test(has_time, nb_params)
    if nb_comp > 1:

        def sol_func(*args):
            return torch.concatenate((func(*args), func(*args)), -1)
    else:
        sol_func = func
    proj = NaturalGradientProjector(space, sol_func, nb_components=nb_comp)

    sizeoffig = (
        4 * 4,
        4 * 3,
    )
    oneLine = (nbparam_values > 1) or (nbtime_values > 1) or (nb_comp > 1)

    nvisu = 32

    proj.solve(epochs=1, n_collocation=2, verbose=False)

    derivatives = ["ux", "ut", "utx"] if has_time else ["ux", "uxx"]

    additional_scalar_functions = (
        {"test": minus_ux_with_time} if has_time else {"test": minus_ux}
    )

    kwargs = {
        "loss": proj.losses,
        "derivatives": derivatives,
        "solution": sol_func,
        "error": sol_func,
        "additional_scalar_functions": additional_scalar_functions,
        "n_visu": nvisu,
    }
    fig = plt.figure(
        figsize=sizeoffig,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        __plot_1x_abstract_approx_space(
            fig,
            lambda *args, **kwargs: eval_on_np_tensors(space, *args, **kwargs),
            lambda func, *args: eval_scalar_func_on_np_tensors(func, space, *args),
            domain_x,
            mu_values,
            t_values,
            v_values,
            components,
            oneLine,
            **kwargs,
        )
        plt.close()


@pytest.mark.parametrize("nbphase_values", [1, 2])
@pytest.mark.parametrize("dim_v", [2])
def test___plot_1x_AbstractApproxSpace_x_v_mu(nbphase_values, dim_v):
    nb_comp = 1
    has_time = False
    nb_params = 1
    nbparam_values = 1
    domain_x = domain_x_interval()
    domain_mu = get_domain_mu(nb_params)
    domain_v = get_domain_v(dim_v)
    domain_t = get_domain_t(has_time)
    mu_values = get_mu_values(nbparam_values, domain_mu)
    t_values = get_t_values(0, domain_t)
    v_values = get_v_values(nbphase_values, domain_v)

    space = nnxvspace(nb_comp, domain_x, domain_v, domain_mu)

    sizeoffig = (
        4 * 4,
        4 * 3,
    )
    oneLine = nbphase_values > 1
    nvisu = 32
    kwargs = {
        "n_visu": nvisu,
    }

    fig = plt.figure(
        figsize=sizeoffig,
    )
    __plot_1x_abstract_approx_space(
        fig,
        lambda *args, **kwargs: eval_on_np_tensors(space, *args, **kwargs),
        lambda func, *args: eval_scalar_func_on_np_tensors(func, space, *args),
        domain_x,
        mu_values,
        t_values,
        v_values,
        [0],
        oneLine,
        **kwargs,
    )
    plt.close()
