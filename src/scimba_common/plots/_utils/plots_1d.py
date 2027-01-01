"""Plot functions for 1D (geometric dim) spaces."""

from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

from scimba_common.plots._utils.parameters_utilities import get_mu_mu_str

# from scimba_torch.optimizers.losses import GenericLosses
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


def _get_mesh_and_mask_and_labels_for_1d_plot(
    spatial_domain: C_VOLUMETRIC_DOMAIN,
    n_visu: int,
) -> tuple[
    tuple[np.ndarray[tuple[int, ...], np.dtype[Any]], ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    ebb = spatial_domain.get_extended_bounds_postmap(0.05)
    (x_mesh,) = get_regular_mesh_as_np_meshgrid(ebb, n_visu)
    # get x vector and mask
    x = get_regular_mesh_as_np_array(ebb, n_visu)

    if isinstance(spatial_domain, T_VolumetricDomain):
        labels = np.zeros(n_visu, dtype=np.int32)
    else:
        labels = np.array([spatial_domain.get_label()] * n_visu, dtype=str)

    if spatial_domain.is_mapped:
        assert spatial_domain.mapping is not None  # for type checking
        if not spatial_domain.mapping.is_invertible:
            tol = 1e-2
            m_is_empty = np.vectorize(lambda lis: len(lis) == 0)
            # construct a KDTree from a point cloud sampled on the domain
            if isinstance(spatial_domain, T_VolumetricDomain):
                sampler = T_DomainSampler(spatial_domain)
                sample = sampler.sample(n_visu)
                p_cloud = sample.x.detach().cpu().numpy()
                labels = sample.labels.detach().cpu().numpy()
            else:
                sampler = J_DomainSampler(spatial_domain, bc=False)
                key = scimba.random.key(0)

                key, sample_dict = sampler.sample(key, n_visu)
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
            # print("p_cloud: ", p_cloud)
            KDT = KDTree(p_cloud)
            indexes = KDT.query_ball_point(x, tol)
            mask = m_is_empty(indexes)
            # print("mask.shape: ", mask.shape)
        else:
            mask = spatial_domain.is_outside_postmap_np(x)
            for i, subdomain in enumerate(spatial_domain.list_subdomains):
                condition = subdomain.is_inside_postmap_np(x)
                if isinstance(subdomain, T_VolumetricDomain):
                    labels[condition] = i + 1
                else:
                    labels[condition.squeeze()] = subdomain.get_label()

    else:
        mask = spatial_domain.is_outside_postmap_np(x)
        for i, subdomain in enumerate(spatial_domain.list_subdomains):
            condition = subdomain.is_inside_postmap_np(x)
            if isinstance(subdomain, T_VolumetricDomain):
                labels[condition] = i + 1
            else:
                labels[condition.squeeze()] = subdomain.get_label()

    return ((x_mesh,), x, mask, labels)


def _plot_1d_curve(
    fig,
    axe,
    mesh: tuple[np.ndarray[tuple[int, ...], np.dtype[Any]], ...],
    vals: dict[str, np.ndarray],
    mask: np.ndarray,
    objects: list[str],
    t_str: str,
    v_str: str,
    mu_str: str,
    color_dict: dict[str, str],
    linestyle_dict: dict[str, Any],
    **kwargs,
):
    title = ""
    if len(t_str) > 0:
        title += r", $t$=" + t_str if len(title) > 0 else r"$t$=" + t_str
    if len(v_str) > 0:
        title += r", $v$=" + v_str if len(title) > 0 else r"$v$=" + v_str
    if len(mu_str) > 0:
        title += r", $\mu$=" + mu_str if len(title) > 0 else r"$\mu$=" + mu_str

    vmin = np.inf
    vmax = -np.inf
    for object in objects:
        values = np.ma.array(vals[object], mask=mask)
        vmin = min(vmin, values.min())
        vmax = max(vmax, values.max())
        linewidth = 1
        if object == "solution":
            linewidth = 2
        label = object
        if object in ["error", "residual"]:
            norm = (values**2).mean() ** 0.5
            label += ", $L^2$ norm: %.2e" % norm

        axe.plot(
            mesh[0],
            values,
            color=color_dict[object],
            label=label,
            linestyle=linestyle_dict[object],
            linewidth=linewidth,
        )

    if "error" in objects or "residual" in objects:
        axe.set_yscale("log", base=10)
        axe.set_ylim(ymax=vmax)
    axe.set_title(f"{title}")
    axe.set_aspect("auto")
    axe.legend(loc="best")
    axe.set_xlabel("x")


default_color_dict = {
    "approximation": COLORS_LIST[0],
    "solution": COLORS_LIST[1],
    "residual": COLORS_LIST[4],
    "error": COLORS_LIST[3],
}
default_linestyle_dict = {
    "approximation": LINESTYLE_LIST[0],
    "solution": LINESTYLE_LIST[1],
    "residual": LINESTYLE_LIST[0],
    "error": LINESTYLE_LIST[0],
}


def __plot_1x_abstract_approx_space(
    fig,
    # space: AbstractApproxSpace,
    eval_approx_space_function: Callable,
    eval_scalar_func_of_space_function: Callable,
    spatial_domain: C_VOLUMETRIC_DOMAIN,
    parameters_values: Sequence[np.ndarray],
    time_values: Sequence[np.ndarray],
    velocity_values: Sequence[np.ndarray],
    components: Sequence[int],
    oneline: bool,
    **kwargs,
):
    # if len(components) == 0:
    #     components = list(range(space.nb_unknowns))
    # print("components: ", components)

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
    # print("components: ", components)
    # print("parameters_values: ", parameters_values)
    # print("time_values: ", time_values)
    # print("loss_only_on_first_line: ", loss_only_on_first_line)
    # print("nblines: %d, nbcols: %d" % (nblines, nbcols))
    # print("objects: ", objects)
    # print("input kwargs: ", kwargs)

    # dictionary of symbols for eval and derivatives
    symb_dict = {
        "components": ["u"],
        "space_variables": ["x"],
    }
    if len(time_values) > 0:
        symb_dict["time_variable"] = ["t"]
    if len(velocity_values) > 0:
        nbvelocity_variables = velocity_values[0].shape[-1]
        velocity_variables = ["v" + str(i) for i in range(nbvelocity_variables)]
        symb_dict["phase_variables"] = velocity_variables
    # print("symb_dict: ", symb_dict)
    # print("symb_dict: ", symb_dict)

    i = 0
    if "derivatives" in kwargs:
        for der in kwargs[
            "derivatives"
        ]:  # append it even if its None to preserve color scheme
            default_color_dict[der] = COLORS_LIST[i]
            default_linestyle_dict[der] = LINESTYLE_LIST[0]
            i += 1

    if "additional_scalar_functions" in kwargs:
        for func_key in kwargs["additional_scalar_functions"]:
            default_color_dict[func_key] = COLORS_LIST[i]
            default_linestyle_dict[func_key] = LINESTYLE_LIST[0]
            i += 1

    if len(parameters_values) == 0:
        parameters_values = [np.array([])]
    if len(time_values) == 0:
        time_values = [np.array([])]
    if len(velocity_values) == 0:
        velocity_values = [np.array([])]

    default_velocity_strs = ["" for _ in velocity_values]
    velocity_strs = kwargs.get("velocity_strs", default_velocity_strs)

    additional_scalar_functions = kwargs.get("additional_scalar_functions", {})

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
    mesh_and_mask_and_labels = _get_mesh_and_mask_and_labels_for_1d_plot(
        spatial_domain, n_visu
    )

    mus_mu_strs = [
        get_mu_mu_str(parameters_values[i], n_visu)
        for i in range(len(parameters_values))
    ]
    ts_t_strs = [get_t_t_str(time_values[i], n_visu) for i in range(len(time_values))]
    vs_v_strs = [
        get_v_v_str(velocity_values[i], n_visu, velocity_strs[i])
        for i in range(len(velocity_values))
    ]
    m_index = (lambda i: 0) if len(mus_mu_strs) == 1 else (lambda i: i)
    t_index = (lambda i: 0) if len(ts_t_strs) == 1 else (lambda i: i)
    v_index = (lambda i: 0) if len(vs_v_strs) == 1 else (lambda i: i)
    c_index = (lambda i: 0) if len(components) == 1 else (lambda i: i)

    kwargs_for_eval = {}
    for key in ["solution", "error", "residual", "assemble_labels"]:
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

    # print("kwargs_for_eval: ", kwargs_for_eval)

    evals = [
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
    if len(components) == 1:
        evals = [{**eval, **eval_func} for eval, eval_func in zip(evals, evals_funcs)]
        # print(evals)

    group_dict = {"approximation": 0, "solution": 0, "residual": 1, "error": 1}
    if "derivatives" in kwargs:
        for derivative in kwargs["derivatives"]:
            if derivative is not None:
                group_dict[derivative] = 2
    for func_key in additional_scalar_functions:
        group_dict[func_key] = 2

    groups: Sequence[Any] = [[], [], []]
    for key in objects:
        groups[group_dict[key]].append(key)

    axe_index = 1
    for i in range(len(list_to_explore)):
        if "loss" in kwargs:
            if (i == 0) or (not loss_only_on_first_line):
                if kwargs["loss"] is not None:
                    axe_losses = fig.add_subplot(nblines, nbcols, axe_index)
                    losses = kwargs["loss"]
                    losses.plot(axe_losses, **kwargs)
            axe_index += 1

        # form groups
        groups_i: Sequence[Any] = [[], [], []]
        for key in evals[i]:
            groups_i[group_dict[key]].append(key)

        for j, group in enumerate(groups):
            if len(groups_i[j]) > 0:
                n_axe = fig.add_subplot(nblines, nbcols, axe_index)
                _plot_1d_curve(
                    fig,
                    n_axe,
                    mesh_and_mask_and_labels[0],
                    evals[i],
                    mesh_and_mask_and_labels[2],
                    groups_i[j],
                    ts_t_strs[t_index(i)][1],
                    vs_v_strs[v_index(i)][1],
                    mus_mu_strs[m_index(i)][1],
                    default_color_dict,
                    default_linestyle_dict,
                    **kwargs,
                )
                axe_index += 1
            # if len(group) > 0:
            # print("here")
            # axe_index += 1

    if len(components) > 1:
        if "loss" in kwargs:
            axe_index += 1

        if len(additional_scalar_functions):
            n_axe = fig.add_subplot(nblines, nbcols, axe_index)
            _plot_1d_curve(
                fig,
                n_axe,
                mesh_and_mask_and_labels[0],
                evals_funcs[0],
                mesh_and_mask_and_labels[2],
                [key for key in evals_funcs[0]],
                ts_t_strs[0][1],
                vs_v_strs[0][1],
                mus_mu_strs[0][1],
                default_color_dict,
                default_linestyle_dict,
                **kwargs,
            )

    plt.gca().set_rasterization_zorder(-1)
