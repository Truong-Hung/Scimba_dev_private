"""Plot functions for 2D (geometric dim) spaces."""

import warnings
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

from scimba_common.plots._utils.parameters_utilities import get_mu_mu_str
from scimba_common.plots._utils.plots_2d_utilities import (
    _get_np_vect_from_cut_2d,
    _plot_2d_contourf,
    _plot_2d_cut_values,
)
from scimba_common.plots._utils.plots_utilities import (
    COLORS_LIST,
    LINESTYLE_LIST,
    get_objects_nblines_nbcols,
    get_regular_mesh_as_np_array,
    get_regular_mesh_as_np_meshgrid,
)
from scimba_common.plots._utils.time_utilities import get_t_t_str
from scimba_common.plots._utils.velocity_utilities import get_v_v_str

# from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
try:
    from scimba_torch.domain.meshless_domain.base import (
        VolumetricDomain as T_VolumetricDomain,
    )
    from scimba_torch.integration.monte_carlo import DomainSampler as T_DomainSampler
except ImportError:
    # torch is not installed: no torch domain can exist, so the torch aliases
    # are bound to sentinel classes that never match in isinstance checks.
    class T_VolumetricDomain:  # noqa: N801
        """Sentinel for the torch class (matches nothing in isinstance)."""

    class T_DomainSampler:  # noqa: N801
        """Sentinel for the torch sampler (matches nothing in isinstance)."""


try:
    import scimba
    from scimba_jax.domains.meshless_domains.base import (
        VolumetricDomain as J_VolumetricDomain,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        DomainSampler as J_DomainSampler,
    )

except ImportError:
    try:
        from scimba_torch.domain.meshless_domain.base import (
            VolumetricDomain as J_VolumetricDomain,
        )
        from scimba_torch.integration.monte_carlo import (
            DomainSampler as J_DomainSampler,
        )
    except ImportError as e:
        raise ImportError(
            "scimba_common.plots requires a deep-learning backend: install "
            "scimba with the torch or jax extra, e.g. `pip install 'scimba[jax]'`."
        ) from e


C_VOLUMETRIC_DOMAIN = T_VolumetricDomain | J_VolumetricDomain


def _get_mesh_and_mask_and_labels_for_2d_plot(
    spatial_domain: C_VOLUMETRIC_DOMAIN,
    n_visu: int,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    ebb = spatial_domain.get_extended_bounds_postmap(0.05)
    x_mesh, y_mesh = get_regular_mesh_as_np_meshgrid(ebb, n_visu)
    # get xy vector and mask
    xy = get_regular_mesh_as_np_array(ebb, n_visu)

    if isinstance(spatial_domain, T_VolumetricDomain):
        labels = np.zeros(n_visu**2, dtype=np.int32)
    else:
        labels = np.array([spatial_domain.get_label()] * (n_visu**2), dtype=str)

    if spatial_domain.is_mapped:
        assert spatial_domain.mapping is not None  # for type checking
        if not spatial_domain.mapping.is_invertible:
            tol = 1e-2
            m_is_empty = np.vectorize(lambda lis: len(lis) == 0)
            # construct a KDTree from a point cloud sampled on the domain
            if isinstance(spatial_domain, T_VolumetricDomain):
                sampler = T_DomainSampler(spatial_domain)
                sample = sampler.sample(n_visu * n_visu)
                p_cloud = sample.x.detach().cpu().numpy()
                labels = sample.labels.detach().cpu().numpy()
            else:
                sampler = J_DomainSampler(spatial_domain, bc=False)
                key = scimba.random.key(0)

                key, sample_dict = sampler.sample(key, n_visu * n_visu)
                p_cloud_j = scimba.xp.concatenate(
                    [sd[0] for sd in sample_dict.values()], axis=0
                )
                p_cloud = np.asarray(scimba.device_get(p_cloud_j))
                labels = np.concatenate(
                    [
                        np.array([label] * len(sample_dict[label][0]), dtype=str)
                        for label in sample_dict
                    ]
                )
            KDT = KDTree(p_cloud)
            indexes = KDT.query_ball_point(xy, tol)
            mask = m_is_empty(indexes)
            # print("mask.shape: ", mask.shape)
        else:
            mask = spatial_domain.is_outside_postmap_np(xy)
            for i, subdomain in enumerate(spatial_domain.list_subdomains):
                condition = subdomain.is_inside_postmap_np(xy)
                if isinstance(subdomain, T_VolumetricDomain):
                    labels[condition] = i + 1
                else:
                    labels[condition.squeeze()] = subdomain.get_label()

    # alternative: construct a mesh of the not mapped domain, get mask,
    # then map the mesh
    # ebb = spatial_domain.get_extended_bounds(0.05)
    # xy = get_regular_mesh_as_np_array(ebb, n_visu)
    # mask = spatial_domain.is_outside_np(xy)
    # xy = (
    #    spatial_domain.mapping(torch.tensor(xy, dtype=torch.get_default_dtype()))
    #    .detach()
    #    .cpu()
    #    .numpy()
    # )
    # xyr = xy.reshape((n_visu, n_visu, 2), copy=True)
    # x_mesh = xyr[:, :, 0]
    # y_mesh = xyr[:, :, 1]

    else:
        mask = spatial_domain.is_outside_postmap_np(xy)
        for i, subdomain in enumerate(spatial_domain.list_subdomains):
            condition = subdomain.is_inside_postmap_np(xy)
            if isinstance(subdomain, T_VolumetricDomain):
                labels[condition] = i + 1
            else:
                labels[condition.squeeze()] = subdomain.get_label()

    return ((x_mesh, y_mesh), xy, mask, labels)


def _get_meshes_and_masks_for_2d_cuts(
    spatial_domain: C_VOLUMETRIC_DOMAIN,
    # parameters_values: list[float],
    cuts: np.ndarray,
    n_visu: int,
):
    points, normals = cuts[:, 0, :], cuts[:, 1, :]
    norms = np.linalg.norm(normals, axis=-1)
    if np.any(np.isclose(norms, 0.0)):
        raise ValueError(
            "in get_meshes_and_masks_for_2d_cuts: 2 norm of normal vector must be not "
            "close to 0"
        )
    normals /= norms[:, None]

    tol = 5e-2
    KDT_l: list[Any] = []
    m_is_empty = np.vectorize(lambda lis: len(lis) == 0)
    if spatial_domain.is_mapped:
        assert spatial_domain.mapping is not None  # for type checking
        if not spatial_domain.mapping.is_invertible:
            # construct a KDTree from a point cloud sampled on the domain
            if isinstance(spatial_domain, T_VolumetricDomain):
                sampler = T_DomainSampler(spatial_domain)
                p_cloud = (sampler.sample(n_visu * n_visu)).x.detach().cpu().numpy()
            else:
                sampler = J_DomainSampler(spatial_domain, bc=False)
                key = scimba.random.key(0)

                key, sample_dict = sampler.sample(key, n_visu * n_visu)
                p_cloud_j = scimba.xp.concatenate(
                    [sd[0] for sd in sample_dict.values()], axis=0
                )
                p_cloud = np.asarray(scimba.device_get(p_cloud_j))

            KDT_l.append(KDTree(p_cloud))

    ebb = spatial_domain.get_extended_bounds_postmap(0.05)
    meshes_and_masks = []
    for i in range(len(cuts)):
        mesh = _get_np_vect_from_cut_2d(ebb, points[i, ...], normals[i, ...], n_visu)
        if spatial_domain.is_mapped:
            assert spatial_domain.mapping is not None  # for type checking
            if not spatial_domain.mapping.is_invertible:
                # create the mask from the KDTree
                indexes = KDT_l[0].query_ball_point(mesh, tol)
                mask = m_is_empty(indexes)
                # print("mask.shape: ", mask.shape)
            else:
                mask = spatial_domain.is_outside_postmap_np(mesh)
        else:
            mask = spatial_domain.is_outside_postmap_np(mesh)
        meshes_and_masks.append((mesh, mask))

    return meshes_and_masks


def _get_cut_object_linestyle_dict(objects: list[str]) -> dict:
    res = {"approximation": LINESTYLE_LIST[0]}
    if len(objects) > len(LINESTYLE_LIST):
        warnings.warn(
            f"in plots_2d.py: no more than {len(LINESTYLE_LIST)} objects can be plot "
            f"on cuts ({len(objects)} asked); only the first {len(LINESTYLE_LIST)} "
            f"will be plotted on cuts",
            UserWarning,
        )
    for i, object in enumerate(objects):
        if i < len(LINESTYLE_LIST):
            res[object] = LINESTYLE_LIST[i]
    return res


def __plot_2x_abstract_approx_space(
    fig,
    eval_approx_space_function: Callable,
    eval_scalar_func_of_space_function: Callable,
    spatial_domain: C_VOLUMETRIC_DOMAIN,
    parameters_values: Sequence[np.ndarray],
    time_values: Sequence[np.ndarray],
    velocity_values: Sequence[np.ndarray],
    components: Sequence[int | dict[int, int]],
    oneline: bool,
    **kwargs,
):
    objects, nblines, nbcols, loss_only_on_first_line = get_objects_nblines_nbcols(
        spatial_domain.dim,
        0,
        oneline,
        parameters_values,
        time_values,
        velocity_values,
        components,
        **kwargs,
    )

    # print("oneline: ", oneline)
    # print("parameters_values: ", parameters_values)
    # print("velocity_values: ", velocity_values)
    # print("loss_only_on_first_line: ", loss_only_on_first_line)
    # print("nblines: %d, nbcols: %d" % (nblines, nbcols))
    # print("objects: ", objects)
    # print("input kwargs: ", kwargs)
    # print("components: ", components)

    # dictionary of symbols for eval and derivatives
    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
    }
    if len(time_values) > 0:
        symb_dict["time_variable"] = ["t"]
    if len(velocity_values) > 0:
        nbvelocity_variables = velocity_values[0].shape[-1]
        velocity_variables = ["v" + str(i) for i in range(nbvelocity_variables)]
        symb_dict["phase_variables"] = velocity_variables
    # print("symb_dict: ", symb_dict)

    if len(parameters_values) == 0:
        parameters_values = [np.array([])]
    if len(time_values) == 0:
        time_values = [np.array([])]
    if len(velocity_values) == 0:
        velocity_values = [np.array([])]

    default_velocity_strs = ["" for _ in velocity_values]
    velocity_strs = kwargs.get("velocity_strs", default_velocity_strs)

    additional_scalar_functions = kwargs.get("additional_scalar_functions", {})
    # Optional reference for some additional functions, with the same signature
    # (a function of the space's variables); drawn in the solution and error
    # columns of that function's row.
    additional_scalar_solutions = kwargs.get("additional_scalar_solutions", {})
    for key in additional_scalar_solutions:
        if key not in additional_scalar_functions:
            raise ValueError(
                "additional_scalar_solutions: %s is not a key of "
                "additional_scalar_functions" % key
            )

    # assert not (
    #     ((len(parameters_values) > 1) and (len(time_values) > 1))
    #     or ((len(parameters_values) > 1) and (len(velocity_values) > 1))
    #     or ((len(time_values) > 1) and (len(velocity_values) > 1))
    # )

    list_to_explore = parameters_values
    if len(time_values) > 1:
        list_to_explore = time_values
    if len(velocity_values) > 1:
        list_to_explore = velocity_values
    if len(components) > 1:
        list_to_explore = components

    n_visu = kwargs.get("n_visu", 512)
    mesh_and_mask_and_labels = _get_mesh_and_mask_and_labels_for_2d_plot(
        spatial_domain, n_visu
    )

    mus_mu_strs = [
        get_mu_mu_str(parameters_values[i], n_visu**2)
        for i in range(len(parameters_values))
    ]
    # print(mus_mu_strs)
    ts_t_strs = [
        get_t_t_str(time_values[i], n_visu**2) for i in range(len(time_values))
    ]
    vs_v_strs = [
        get_v_v_str(velocity_values[i], n_visu**2, velocity_strs[i])
        for i in range(len(velocity_values))
    ]
    # p_index = (lambda i: 0) if len(parameters_values) == 1 else (lambda i: i)
    m_index = (lambda i: 0) if len(mus_mu_strs) == 1 else (lambda i: i)
    t_index = (lambda i: 0) if len(ts_t_strs) == 1 else (lambda i: i)
    v_index = (lambda i: 0) if len(vs_v_strs) == 1 else (lambda i: i)
    c_index = (lambda i: 0) if len(components) == 1 else (lambda i: i)

    kwargs_for_eval = {}
    for key in ["solution", "error", "residual"]:
        if key in kwargs and kwargs[key] is not None:
            kwargs_for_eval[key] = kwargs[key]
    for key in ["derivatives"]:
        if key in kwargs and kwargs[key] is not None:
            kwargs_for_eval[key] = []
            for der in kwargs[key]:
                if der is not None:
                    kwargs_for_eval[key].append(der)
    if "time_discrete" in kwargs:
        kwargs_for_eval["time_discrete"] = True

    evals = [
        # eval_on_np_tensors(
        #     space,
        #     ts_t_strs[t_index(i)][0],
        #     mesh_and_mask_and_labels[1],
        #     vs_v_strs[v_index(i)][0],
        #     mus_mu_strs[m_index(i)][0],
        #     symb_dict,
        #     components[c_index(i)],
        #     labelsx=mesh_and_mask_and_labels[-1],
        #     **kwargs_for_eval,
        # )
        eval_approx_space_function(
            ts_t_strs[t_index(i)][0],
            mesh_and_mask_and_labels[1],
            vs_v_strs[v_index(i)][0],
            mus_mu_strs[m_index(i)][0],
            symb_dict,
            components[c_index(i)],
            labelsx=mesh_and_mask_and_labels[-1],
            **kwargs_for_eval,
        )
        for i in range(len(list_to_explore))
    ]

    list_of_indices_funcs = [0] if (len(components) > 1) else list_to_explore
    evals_funcs = [
        {
            # key: eval_scalar_func_on_np_tensors(
            #     additional_scalar_functions[key],
            #     space,
            #     ts_t_strs[t_index(i)][0],
            #     mesh_and_mask_and_labels[1],
            #     vs_v_strs[v_index(i)][0],
            #     mus_mu_strs[m_index(i)][0],
            # )
            key: eval_scalar_func_of_space_function(
                additional_scalar_functions[key],
                ts_t_strs[t_index(i)][0],
                mesh_and_mask_and_labels[1],
                vs_v_strs[v_index(i)][0],
                mus_mu_strs[m_index(i)][0],
            )
            for key in additional_scalar_functions
        }
        for i in range(len(list_of_indices_funcs))
    ]
    evals_solutions_funcs = {
        key: eval_scalar_func_of_space_function(
            additional_scalar_solutions[key],
            ts_t_strs[0][0],
            mesh_and_mask_and_labels[1],
            vs_v_strs[0][0],
            mus_mu_strs[0][0],
        )
        for key in additional_scalar_solutions
    }

    cuts_data_for_plots: Sequence[Any] = [[] for _ in range(len(list_to_explore))]
    cuts_data_for_plots_funcs: Sequence[Any] = [
        [] for _ in range(len(list_of_indices_funcs))
    ]
    cut_object_linestyle_dict = _get_cut_object_linestyle_dict(objects)
    if "cuts" in kwargs:
        cuts = np.array(kwargs["cuts"])
        if cuts.ndim == 2:
            cuts = cuts[None, :, :]
        cuts_meshes_and_masks = _get_meshes_and_masks_for_2d_cuts(
            spatial_domain, cuts, n_visu
        )
        mu_cuts = [
            get_mu_mu_str(parameters_values[i], n_visu)[0]
            for i in range(len(parameters_values))
        ]
        t_cuts = [
            get_t_t_str(time_values[i], n_visu)[0] for i in range(len(time_values))
        ]
        v_cuts = [
            get_v_v_str(velocity_values[i], n_visu)[0]
            for i in range(len(velocity_values))
        ]
        # if len(t_cuts) == 0:
        #     t_cuts.append(np.array([]))
        for i in range(len(list_to_explore)):
            for j in range(len(cuts_meshes_and_masks)):
                # eval = eval_on_np_tensors(
                #     space,
                #     t_cuts[t_index(i)],
                #     cuts_meshes_and_masks[j][0],
                #     v_cuts[v_index(i)],
                #     mu_cuts[m_index(i)],
                #     symb_dict,
                #     components[c_index(i)],
                #     **kwargs_for_eval,
                # )
                eval = eval_approx_space_function(
                    t_cuts[t_index(i)],
                    cuts_meshes_and_masks[j][0],
                    v_cuts[v_index(i)],
                    mu_cuts[m_index(i)],
                    symb_dict,
                    components[c_index(i)],
                    **kwargs_for_eval,
                )
                data = (
                    cuts_meshes_and_masks[j][0],
                    eval,
                    cuts_meshes_and_masks[j][1],
                )
                cuts_data_for_plots[i].append(data)

        for i in range(len(list_of_indices_funcs)):
            for j in range(len(cuts_meshes_and_masks)):
                ndict = {}
                for key in additional_scalar_functions:
                    # eval = eval_scalar_func_on_np_tensors(
                    #     additional_scalar_functions[key],
                    #     space,
                    #     t_cuts[t_index(i)],
                    #     cuts_meshes_and_masks[j][0],
                    #     v_cuts[v_index(i)],
                    #     mu_cuts[m_index(i)],
                    # )
                    eval = eval_scalar_func_of_space_function(
                        additional_scalar_functions[key],
                        t_cuts[t_index(i)],
                        cuts_meshes_and_masks[j][0],
                        v_cuts[v_index(i)],
                        mu_cuts[m_index(i)],
                    )
                    ndict[key] = eval
                data = (
                    cuts_meshes_and_masks[j][0],
                    ndict,
                    cuts_meshes_and_masks[j][1],
                )
                cuts_data_for_plots_funcs[i].append(data)

    axe_index = 1
    for i in range(len(list_to_explore)):
        if "loss" in kwargs:
            if (i == 0) or (not loss_only_on_first_line):
                if kwargs["loss"] is not None:
                    axe_losses = fig.add_subplot(nblines, nbcols, axe_index)
                    losses = kwargs["loss"]
                    losses.plot(axe_losses, **kwargs)
            axe_index += 1

        for key in objects:
            if key in evals[i]:
                # print("axe_index: ", axe_index)
                n_axe = fig.add_subplot(nblines, nbcols, axe_index)
                _plot_2d_contourf(
                    fig,
                    n_axe,
                    mesh_and_mask_and_labels[0],
                    evals[i][key],
                    mesh_and_mask_and_labels[2],
                    key,
                    ts_t_strs[t_index(i)][1],
                    vs_v_strs[v_index(i)][1],
                    mus_mu_strs[m_index(i)][1],
                    cuts_data=cuts_data_for_plots[i],
                    linestyle_dict=cut_object_linestyle_dict,
                    **kwargs,
                )
            if (len(components) == 0) or key not in additional_scalar_functions:
                axe_index += 1

        if len(components) == 1:
            for key in additional_scalar_functions:
                n_axe = fig.add_subplot(nblines, nbcols, axe_index)
                _plot_2d_contourf(
                    fig,
                    n_axe,
                    mesh_and_mask_and_labels[0],
                    (evals_funcs[i])[key],
                    mesh_and_mask_and_labels[2],
                    key,
                    ts_t_strs[t_index(i)][1],
                    vs_v_strs[v_index(i)][1],
                    mus_mu_strs[m_index(i)][1],
                    cuts_data=cuts_data_for_plots[i],
                    linestyle_dict=cut_object_linestyle_dict,
                    **kwargs,
                )
                axe_index += 1

        for j in range(len(cuts_data_for_plots[i])):
            axe_cut = fig.add_subplot(nblines, nbcols, axe_index)
            _plot_2d_cut_values(
                fig,
                axe_cut,
                cuts_data_for_plots[i][j],
                COLORS_LIST[j],
                j,
                cut_object_linestyle_dict,
            )

            if len(components) == 1:
                _plot_2d_cut_values(
                    fig,
                    axe_cut,
                    cuts_data_for_plots_funcs[0][j],
                    COLORS_LIST[j],
                    j,
                    cut_object_linestyle_dict,
                )

            axe_index += 1

    if len(components) > 1:
        for key in additional_scalar_functions:
            if "loss" in kwargs:
                axe_index += 1

            n_axe = fig.add_subplot(nblines, nbcols, axe_index)
            _plot_2d_contourf(
                fig,
                n_axe,
                mesh_and_mask_and_labels[0],
                (evals_funcs[0])[key],
                mesh_and_mask_and_labels[2],
                key,
                ts_t_strs[0][1],
                vs_v_strs[0][1],
                mus_mu_strs[0][1],
                cuts_data=cuts_data_for_plots[0],
                linestyle_dict=cut_object_linestyle_dict,
                **kwargs,
            )
            axe_index += 1

            # The other columns of the row: the reference and the error when a
            # reference is given for this function, empty otherwise.
            for column in objects[1:]:
                if column in additional_scalar_functions:
                    continue
                if key in evals_solutions_funcs and column in ["solution", "error"]:
                    vals = evals_solutions_funcs[key]
                    if column == "error":
                        vals = vals - (evals_funcs[0])[key]
                    n_axe = fig.add_subplot(nblines, nbcols, axe_index)
                    _plot_2d_contourf(
                        fig,
                        n_axe,
                        mesh_and_mask_and_labels[0],
                        vals,
                        mesh_and_mask_and_labels[2],
                        column,
                        ts_t_strs[0][1],
                        vs_v_strs[0][1],
                        mus_mu_strs[0][1],
                        cuts_data=cuts_data_for_plots[0],
                        linestyle_dict=cut_object_linestyle_dict,
                        **kwargs,
                    )
                axe_index += 1

            for j in range(len(cuts_data_for_plots_funcs[0])):
                axe_cut = fig.add_subplot(nblines, nbcols, axe_index)
                data0, data1, data2 = cuts_data_for_plots_funcs[0][j]
                data1 = {key: data1[key]}
                _plot_2d_cut_values(
                    fig,
                    axe_cut,
                    (data0, data1, data2),
                    COLORS_LIST[j],
                    j,
                    cut_object_linestyle_dict,
                )
                axe_index += 1

    plt.gca().set_rasterization_zorder(-1)
