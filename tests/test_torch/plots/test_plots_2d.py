from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from scimba_common.plots._utils.plots_2d import (
    __plot_2x_abstract_approx_space,
    _get_cut_object_linestyle_dict,
    _get_mesh_and_mask_and_labels_for_2d_plot,
    _get_meshes_and_masks_for_2d_cuts,
)
from scimba_common.plots._utils.plots_utilities import (
    LINESTYLE_LIST,
)
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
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
    domain_x_square,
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


def test_get_mesh_and_mask_and_labels_for_2d_plot():
    n_visu = 40

    torch.manual_seed(0)

    def check_get_mesh_and_mask_and_labels_for_2d_plot(
        domain_x, domain_x_expected, n_visu
    ):
        mesh_and_mask_and_labels = _get_mesh_and_mask_and_labels_for_2d_plot(
            domain_x, n_visu
        )
        assert isinstance(mesh_and_mask_and_labels[0], tuple)
        assert isinstance(mesh_and_mask_and_labels[0][0], np.ndarray)
        assert mesh_and_mask_and_labels[0][0].shape == (n_visu, n_visu)
        assert isinstance(mesh_and_mask_and_labels[1], np.ndarray)
        assert mesh_and_mask_and_labels[1].shape == (n_visu**2, 2)
        assert isinstance(mesh_and_mask_and_labels[2], np.ndarray)
        assert mesh_and_mask_and_labels[2].shape == (n_visu**2,)
        assert mesh_and_mask_and_labels[2].dtype == bool
        assert isinstance(mesh_and_mask_and_labels[3], np.ndarray)
        assert mesh_and_mask_and_labels[3].shape == (n_visu**2,)
        assert (mesh_and_mask_and_labels[3].dtype == np.int32) or (
            mesh_and_mask_and_labels[3].dtype == np.int64
        )

        # print(np.ma.array(mesh_and_mask[1], mask=mesh_and_mask[2]))
        nmask = np.stack(
            (mesh_and_mask_and_labels[2], mesh_and_mask_and_labels[2]), axis=-1
        )
        # print(nmask)
        x = torch.tensor(
            np.ma.array(mesh_and_mask_and_labels[1], mask=nmask).compressed()[:, None],
            dtype=torch.get_default_dtype(),
        ).reshape(-1, 2)
        # print(x)
        y = domain_x_expected.is_inside(x) | domain_x_expected.is_on_boundary(
            x, tol=0.01
        )
        assert torch.all(y)
        # y = domain_x_expected.is_outside(x)
        # assert not torch.any(y)

        x = torch.tensor(mesh_and_mask_and_labels[1])
        for i, subdomain in enumerate(domain_x_expected.list_subdomains):
            # condition = subdomain.is_inside(x) | subdomain.is_on_boundary(x, tol=0.1)
            condition = (
                subdomain.is_inside(x).detach().cpu().numpy()
            )  # only check that the x inside subdomain are correctly labeled
            # condition = subdomain.is_outside(x)
            # print("i: %d, condition: "%i, condition)
            # print("i: %d, condition: "%i, mesh_and_mask_and_labels[-1][condition])
            assert np.all(mesh_and_mask_and_labels[-1][condition] == i + 1)

    # test on non mapped domain
    domain_x = domain_x_square()
    domain_x.add_hole(Square2D([(0.4, 0.6), (0.4, 0.6)]))

    domain_x_in = Square2D([(0.0, 0.4), (0.0, 1.0)], is_main_domain=False)
    domain_x.add_subdomain(domain_x_in)

    check_get_mesh_and_mask_and_labels_for_2d_plot(domain_x, domain_x, n_visu)
    # test on mapped domain with invertible mapping
    domain_x = domain_x_square()
    domain_x.add_hole(Square2D([(0.4, 0.6), (0.4, 0.6)]))
    domain_x.add_subdomain(domain_x_in)
    domain_x.set_mapping(
        Mapping.identity(1),
        torch.tensor(
            [[0.0, 1.0], [0.0, 1.0]],
        ),
    )
    check_get_mesh_and_mask_and_labels_for_2d_plot(domain_x, domain_x, n_visu)
    # test on mapped domain with non invertible mapping
    domain_x = domain_x_square()
    domain_x.add_hole(Square2D([(0.4, 0.6), (0.4, 0.6)]))
    domain_x.add_subdomain(domain_x_in)
    # map to the axis aligned square of SW corner (2.0, 0.0) and NE corner (3.0, 1.0)
    domain_x.set_mapping(
        Mapping.square(
            torch.tensor([2.0, 0.0]), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
        ),
        torch.tensor([[2.0, 3.0], [0.0, 1.0]]),
    )
    domain_x_expected = Square2D([(2.0, 3.0), (0, 1)], is_main_domain=True)
    domain_x_expected.add_hole(Square2D([(2.4, 2.6), (0.4, 0.6)]))
    check_get_mesh_and_mask_and_labels_for_2d_plot(domain_x, domain_x_expected, n_visu)


def test_get_meshes_and_masks_for_2d_cuts():
    n_visu = 11

    def check_get_meshes_and_masks_for_2d_cuts(domain_x, cuts, domain_x_mapped, n_visu):
        meshes_and_masks = _get_meshes_and_masks_for_2d_cuts(domain_x, cuts, n_visu)
        assert isinstance(meshes_and_masks, Sequence)
        assert len(meshes_and_masks) == cuts.shape[0]
        for mm in meshes_and_masks:
            assert isinstance(mm, tuple) and len(mm) == 2
            assert isinstance(mm[0], np.ndarray)
            assert mm[0].shape == (n_visu, 2)
            assert isinstance(mm[1], np.ndarray)
            assert mm[1].shape == (n_visu,)
            assert mm[1].dtype == bool
            nmask = np.stack((mm[1], mm[1]), axis=-1)
            x = torch.tensor(
                np.ma.array(mm[0], mask=nmask).compressed()[:, None],
                dtype=torch.get_default_dtype(),
            ).reshape(-1, 2)
            # print(x)
            y = domain_x_mapped.is_inside(x) | domain_x_mapped.is_on_boundary(
                x, tol=0.1
            )
            assert torch.all(y)

    # test raise error
    domain_x = domain_x_square()
    cuts = np.array([[[0.0, 0.0], [0.0, 0.0]]])
    with pytest.raises(
        ValueError,
        match="2 norm of normal vector must be not close to 0",
    ):
        _get_meshes_and_masks_for_2d_cuts(domain_x, cuts, n_visu)
    # test on non mapped domain
    domain_x = domain_x_square()
    domain_x.add_hole(Square2D([(0.4, 0.6), (0.4, 0.6)]))
    cuts = np.array([[[0.0, 0.0], [-0.5, 0.5]], [[0.0, 1.0], [0.5, 0.5]]])
    check_get_meshes_and_masks_for_2d_cuts(domain_x, cuts, domain_x, n_visu)
    # test on mapped domain with invertible mapping
    domain_x = domain_x_square()
    domain_x.add_hole(Square2D([(0.4, 0.6), (0.4, 0.6)]))
    cuts = np.array([[[0.0, 0.0], [-0.5, 0.5]], [[0.0, 1.0], [0.5, 0.5]]])
    domain_x.set_mapping(
        Mapping.identity(1),
        torch.tensor(
            [[0.0, 1.0], [0.0, 1.0]],
        ),
    )
    check_get_meshes_and_masks_for_2d_cuts(domain_x, cuts, domain_x, n_visu)
    # test on mapped domain with non invertible mapping
    domain_x = domain_x_square()
    domain_x.add_hole(Square2D([(0.4, 0.6), (0.4, 0.6)]))
    # map to the axis aligned square of SW corner (2.0, 0.0) and NE corner (3.0, 1.0)
    domain_x.set_mapping(
        Mapping.square(
            torch.tensor([2.0, 0.0]), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
        ),
        torch.tensor([[2.0, 3.0], [0.0, 1.0]]),
    )
    domain_x_mapped = Square2D([(2.0, 3.0), (0, 1)], is_main_domain=True)
    domain_x_mapped.add_hole(Square2D([(2.4, 2.6), (0.4, 0.6)]))
    cuts = np.array([[[2.0, 0.0], [-0.5, 0.5]], [[2.0, 1.0], [0.5, 0.5]]])
    check_get_meshes_and_masks_for_2d_cuts(domain_x, cuts, domain_x_mapped, n_visu)


def func_x_mu_test_0_param(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    # mu1 = mu.get_components()
    return torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def func_x_mu_test_1_param(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def func_x_mu_test_2_param(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    mu1, mu2 = mu.get_components()
    return mu1 * mu2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def func_t_x_mu_test_0_param(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    t1 = t.get_components()
    # mu1 = mu.get_components()
    return (
        torch.exp(-(t1 * torch.pi**2) / 4.0)
        * torch.sin(torch.pi * x1)
        * torch.sin(torch.pi * x2)
    )


def func_t_x_mu_test_1_param(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    t1 = t.get_components()
    mu1 = mu.get_components()
    return (
        mu1
        * torch.exp(-(t1 * torch.pi**2) / 4.0)
        * torch.sin(torch.pi * x1)
        * torch.sin(torch.pi * x2)
    )


def func_t_x_mu_test_2_param(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    t1 = t.get_components()
    mu1, mu2 = mu.get_components()
    return (
        mu1
        * mu2
        * torch.exp(-(t1 * torch.pi**2) / 4.0)
        * torch.sin(torch.pi * x1)
        * torch.sin(torch.pi * x2)
    )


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


def test_get_cut_object_linestyle_dict():
    objects = ["1", "2", "3"]
    dres = _get_cut_object_linestyle_dict(objects)
    assert "approximation" in dres
    for key in objects:
        assert key in dres

    objects = ["approximation", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]
    with pytest.warns(UserWarning):
        dres = _get_cut_object_linestyle_dict(objects)
        for i, key in enumerate(objects):
            assert (i >= len(LINESTYLE_LIST)) or key in dres


def minus_ux(space, xy, mu):
    xy.x.requires_grad_()
    w = space.evaluate(xy, mu)
    if space.nb_unknowns == 1:
        u = w.get_components()
    else:
        u, _ = w.get_components()
    ux, _ = space.grad(u, xy)
    return -ux


def minus_ux_with_time(space, t, xy, mu):
    xy.x.requires_grad_()
    w = space.evaluate(t, xy, mu)
    if space.nb_unknowns == 1:
        u = w.get_components()
    else:
        u, _ = w.get_components()
    ux, _ = space.grad(u, xy)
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
def test___plot_2x_AbstractApproxSpace_t_x_mu(
    components, nb_params, nbparam_values, nbtime_values
):
    nb_comp = len(components)
    has_time = nbtime_values >= 1
    domain_x = domain_x_square()
    domain_mu = get_domain_mu(nb_params)
    domain_v = get_domain_v(0)

    domain_t = get_domain_t(has_time)
    mu_values = get_mu_values(nbparam_values, domain_mu)
    t_values = get_t_values(nbtime_values, domain_t)
    v_values = get_v_values(0, domain_v)
    # print("t_values: ", t_values)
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

    nvisu = 10

    proj.solve(epochs=1, n_collocation=2, verbose=False)

    additional_scalar_functions = (
        {"test": minus_ux_with_time} if has_time else {"test": minus_ux}
    )

    cuts = [
        ([0.0, 0.0], [-0.5, 0.5]),
        ([0.0, 0.2], [0.0, 1.0]),
    ]

    if oneLine:
        kwargs = {
            "loss": proj.losses,
            "solution": sol_func,
            "error": sol_func,
            "additional_scalar_functions": additional_scalar_functions,
            "cuts": cuts,
            "n_visu": nvisu,
        }
        fig = plt.figure(
            figsize=sizeoffig,
        )
        __plot_2x_abstract_approx_space(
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

    else:
        derivatives = ["ux", "ut", "uty"] if has_time else ["ux", "uxy", "uxx"]

        kwargs = {
            "loss": proj.losses,
            "solution": sol_func,
            "error": sol_func,
            "derivatives": derivatives,
            "additional_scalar_functions": additional_scalar_functions,
            "cuts": cuts,
            "n_visu": nvisu,
            "draw_contours": True,
            "n_drawn_contours": 20,
        }
        fig = plt.figure(
            figsize=sizeoffig,
        )
        __plot_2x_abstract_approx_space(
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

        kwargs = {
            "loss": proj.losses,
            "solution": sol_func,
            "error": sol_func,
            "derivatives": derivatives,
            "cuts": cuts[0],
            "n_visu": nvisu,
            "draw_contours": True,
            "n_drawn_contours": 20,
        }
        fig = plt.figure(
            figsize=sizeoffig,
        )
        __plot_2x_abstract_approx_space(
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
def test___plot_2x_AbstractApproxSpace_x_v_mu(nbphase_values, dim_v):
    nb_comp = 1
    has_time = False
    nb_params = 1
    nbparam_values = 1
    domain_x = domain_x_square()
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
    nvisu = 10
    kwargs = {
        "n_visu": nvisu,
    }

    fig = plt.figure(
        figsize=sizeoffig,
    )
    __plot_2x_abstract_approx_space(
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
