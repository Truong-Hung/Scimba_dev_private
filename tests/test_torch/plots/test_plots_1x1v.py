import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from scimba_common.plots._utils.plots_1x1v import (
    __plot_1x1v_abstract_approx_space,
    _get_cut_object_linestyle_dict,
    _get_mesh_and_mask_and_labels_for_1x1v_plot,
    _get_meshes_and_masks_for_1x1v_cuts,
)
from scimba_common.plots._utils.plots_utilities import (
    LINESTYLE_LIST,
)
from scimba_torch.approximation_space.nn_space import NNxvSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D

# from scimba_torch.utils.mapping import Mapping
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import (
    UniformParametricSampler,
    UniformVelocitySamplerOnCuboid,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    NaturalGradientProjector,
)
from scimba_torch.plots._utils.eval_utilities import (
    eval_on_np_tensors,
    eval_scalar_func_on_np_tensors,
)
from scimba_torch.utils.scimba_tensors import LabelTensor
from test_torch.plots.common import (
    get_domain_mu,
    get_domain_t,
    get_mu_values,
    get_t_values,
)


def test_get_mesh_and_mask_and_labels_for_1x1v_plot():
    n_visu = 40

    torch.manual_seed(0)

    def check_get_mesh_and_mask_and_labels_for_1x1v_plot(domain_x, domain_v, n_visu):
        mesh_and_mask_and_labels = _get_mesh_and_mask_and_labels_for_1x1v_plot(
            domain_x, domain_v, n_visu
        )
        assert isinstance(mesh_and_mask_and_labels, tuple)
        assert len(mesh_and_mask_and_labels) == 4

        assert isinstance(mesh_and_mask_and_labels[0], tuple)
        assert all(
            isinstance(mesh_and_mask_and_labels[0][i], np.ndarray) for i in [0, 1]
        )
        assert all(
            mesh_and_mask_and_labels[0][i].shape == (n_visu, n_visu) for i in [0, 1]
        )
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

        nmask = np.stack(
            (mesh_and_mask_and_labels[2], mesh_and_mask_and_labels[2]), axis=-1
        )
        x = torch.tensor(
            np.ma.array(mesh_and_mask_and_labels[1], mask=nmask).compressed()[:, None],
            dtype=torch.get_default_dtype(),
        ).reshape(-1, 2)
        yx = domain_x.is_inside(x[:, 0:1]) | domain_x.is_on_boundary(
            x[:, 0:1], tol=0.01
        )
        assert torch.all(yx)
        yv = domain_v.is_inside(x[:, 1:2]) | domain_v.is_on_boundary(
            x[:, 1:2], tol=0.01
        )
        assert torch.all(yv)

        x = torch.tensor(mesh_and_mask_and_labels[1])
        for i, subdomain in enumerate(domain_x.list_subdomains):
            # condition = subdomain.is_inside(x) | subdomain.is_on_boundary(x, tol=0.1)
            condition = (
                subdomain.is_inside(x[:, 0:1]).detach().cpu().numpy()
            )  # only check that the x inside subdomain are correctly labeled
            assert np.all(mesh_and_mask_and_labels[-1][condition] == i + 1)

    domain_x = Segment1D((0, 2 * torch.pi), is_main_domain=True)
    domain_x.add_hole(Segment1D((0.1, 0.5), is_main_domain=False))
    domain_x.add_subdomain(Segment1D((0.6, 1.0), is_main_domain=False))
    domain_v = Segment1D((-6, 6))
    # domain_mu = []

    check_get_mesh_and_mask_and_labels_for_1x1v_plot(domain_x, domain_v, n_visu)

    domain_x.is_mapped = True
    with pytest.raises(NotImplementedError):
        _get_mesh_and_mask_and_labels_for_1x1v_plot(domain_x, domain_v, n_visu)

    domain_x.is_mapped = False
    domain_v.is_mapped = True
    with pytest.raises(NotImplementedError):
        _get_mesh_and_mask_and_labels_for_1x1v_plot(domain_x, domain_v, n_visu)


def test_get_meshes_and_masks_for_1x1v_cuts():
    n_visu = 11

    def check_get_meshes_and_masks_for_1x1v_cuts(domain_x, domain_v, cuts, n_visu):
        meshes_and_masks = _get_meshes_and_masks_for_1x1v_cuts(
            domain_x, domain_v, cuts, n_visu
        )
        assert isinstance(meshes_and_masks, list)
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
            yx = domain_x.is_inside(x[:, 0:1]) | domain_x.is_on_boundary(
                x[:, 0:1], tol=0.1
            )
            assert torch.all(yx)
            yv = domain_v.is_inside(x[:, 1:2]) | domain_v.is_on_boundary(
                x[:, 1:2], tol=0.1
            )
            assert torch.all(yv)

    domain_x = Segment1D((0, 2 * torch.pi), is_main_domain=True)
    domain_x.add_hole(Segment1D((0.1, 0.5), is_main_domain=False))
    # domain_x.add_subdomain( Segment1D((0.6, 1.), is_main_domain=False) )
    domain_v = Segment1D((-6, 6))

    cuts = np.array([[[0.0, 0.0], [0.0, 0.0]]])
    with pytest.raises(ValueError):
        check_get_meshes_and_masks_for_1x1v_cuts(domain_x, domain_v, cuts, n_visu)

    cuts = np.array([[[0.0, 0.0], [-0.5, 0.5]], [[0.0, 1.0], [0.5, 0.5]]])
    check_get_meshes_and_masks_for_1x1v_cuts(domain_x, domain_v, cuts, n_visu)

    domain_x.is_mapped = True
    with pytest.raises(NotImplementedError):
        check_get_meshes_and_masks_for_1x1v_cuts(domain_x, domain_v, cuts, n_visu)

    domain_x.is_mapped = False
    domain_v.is_mapped = True
    with pytest.raises(NotImplementedError):
        check_get_meshes_and_masks_for_1x1v_cuts(domain_x, domain_v, cuts, n_visu)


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


def func_x_v_mu_test_0_param(x: LabelTensor, v: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    v1 = v.get_components()
    # mu1 = mu.get_components()
    return torch.sin(torch.pi * x1) * torch.sin(v1)


def func_x_v_mu_test_1_param(x: LabelTensor, v: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    v1 = v.get_components()
    mu1 = mu.get_components()
    return mu1 * torch.sin(torch.pi * x1) * torch.sin(v1)


def func_x_v_mu_test_2_param(x: LabelTensor, v: LabelTensor, mu: LabelTensor):
    x1 = x.get_components()
    v1 = v.get_components()
    mu1, mu2 = mu.get_components()
    return mu1 * mu2 * torch.sin(torch.pi * x1) * torch.sin(v1)


def get_func_x_v_mu_test(has_time: bool, nb_params: int):
    if has_time:
        return NotImplemented
    else:
        if nb_params == 0:
            return func_x_v_mu_test_0_param
        if nb_params == 1:
            return func_x_v_mu_test_1_param
        if nb_params == 2:
            return func_x_v_mu_test_2_param
    return NotImplemented


def minus_ux(space, x, v, mu):
    x.x.requires_grad_()
    w = space.evaluate(x, v, mu)
    if space.nb_unknowns == 1:
        u = w.get_components()
    else:
        u, _ = w.get_components()
    ux = space.grad(u, x)
    return -ux


@pytest.mark.parametrize("nbtime_values", [0])
@pytest.mark.parametrize(
    "components,nb_params,nbparam_values",
    [
        (comp, npar, nbpv)
        for comp in ([0], [0, 1])
        for npar in [0, 1, 2]
        for nbpv in [1, 2]
        if len(comp) == 1 or nbpv == 1
    ],
)
def test___plot_2x_AbstractApproxSpace_x_v_mu(
    components, nb_params, nbparam_values, nbtime_values
):
    nb_comp = len(components)
    domain_x = Segment1D((0, 2 * torch.pi), is_main_domain=True)
    domain_x.add_hole(Segment1D((0.1, 0.5), is_main_domain=False))
    domain_x.add_subdomain(Segment1D((0.6, 1.0), is_main_domain=False))
    domain_v = Segment1D((-6, 6))
    domain_mu = get_domain_mu(nb_params)

    mu_values = get_mu_values(nbparam_values, domain_mu)

    has_time = nbtime_values >= 1
    domain_t = get_domain_t(has_time)
    t_values = get_t_values(nbtime_values, domain_t)

    sampler = TensorizedSampler(
        [
            DomainSampler(domain_x),
            UniformVelocitySamplerOnCuboid(domain_v),
            UniformParametricSampler(domain_mu),
        ]
    )
    if not has_time:
        space = NNxvSpace(
            nb_comp,
            nb_params,
            GenericMLP,
            domain_x,
            domain_v,
            sampler,
            layer_sizes=[20, 20, 20],
            activation_type="tanh",
        )
    else:
        return NotImplemented

    func = get_func_x_v_mu_test(has_time, nb_params)
    if nb_comp > 1:

        def sol_func(*args):
            return torch.concatenate((func(*args), func(*args)), -1)
    else:
        sol_func = func
    proj = NaturalGradientProjector(space, sol_func)

    sizeoffig = (
        4 * 4,
        4 * 3,
    )
    oneLine = (nbparam_values > 1) or (nb_comp > 1)
    nvisu = 10

    additional_scalar_functions = None if has_time else {"test": minus_ux}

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
        __plot_1x1v_abstract_approx_space(
            fig,
            lambda *args, **kwargs: eval_on_np_tensors(space, *args, **kwargs),
            lambda func, *args: eval_scalar_func_on_np_tensors(func, space, *args),
            domain_x,
            domain_v,
            mu_values,
            t_values,
            components,
            oneLine,
            **kwargs,
        )
        plt.close()

    else:
        derivatives = ["ux", "ut", "utv"] if has_time else ["ux", "uv", "uvx"]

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
        __plot_1x1v_abstract_approx_space(
            fig,
            lambda *args, **kwargs: eval_on_np_tensors(space, *args, **kwargs),
            lambda func, *args: eval_scalar_func_on_np_tensors(func, space, *args),
            domain_x,
            domain_v,
            mu_values,
            t_values,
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
            "additional_scalar_functions": additional_scalar_functions,
            "cuts": cuts[0],
            "n_visu": nvisu,
            "draw_contours": True,
            "n_drawn_contours": 20,
        }
        fig = plt.figure(
            figsize=sizeoffig,
        )
        __plot_1x1v_abstract_approx_space(
            fig,
            lambda *args, **kwargs: eval_on_np_tensors(space, *args, **kwargs),
            lambda func, *args: eval_scalar_func_on_np_tensors(func, space, *args),
            domain_x,
            domain_v,
            mu_values,
            t_values,
            components,
            oneLine,
            **kwargs,
        )
        plt.close()
