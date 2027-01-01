"""Utility functions to evaluate an AbstractApproxSpace and its derivatives."""

from typing import Callable, Sequence, cast

import numpy as np

import scimba
from scimba_common.plots._utils.symbol_str_utilities import (
    _first_variable_symbol,
    _get_key_with_longest_common_prefix,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)

# from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import (
#     VMAP_AXES_TYPE_DICT,
# )
from scimba_jax.utils.model_type import get_vmap_axes_rhs


def _compute_derivatives_from_str_dict(
    derstr: str,
    d: dict[str, ParamFunction],
    symb_dict: dict[str, list[str]],
    time_discrete=False,
) -> None:
    # get key in d with longest common prefix with derstr:
    le, key = _get_key_with_longest_common_prefix(derstr, d)
    # assume le>=1, in worst case, key is one of component symbols
    # compute derivatives while storing intermediate results in d
    # print("derstr: ", derstr)
    # print("d.keys(): ", d.keys())
    # print("symb_dict: ", symb_dict)
    # print("key: ", key)
    # print("le: ", le)
    while le < len(derstr):
        func = d[key]
        # parse derstr[le:] to get next variable symbol
        symbol, var_type = _first_variable_symbol(derstr[le:], symb_dict)
        # print("symbol: ", symbol)
        # print("var_type: ", var_type)
        if var_type == "time_variable":
            if time_discrete:
                raise ValueError(
                    "can not evaluate derivative with respect to time for a "
                    "time-discrete scheme"
                )
            # print("symbol: ", symbol)
            d[key + symbol] = func.d_t()
        if var_type == "space_variables":
            for sym in symb_dict["space_variables"]:
                func_sym = func.partial_derivative(
                    "x", component_index=symb_dict["space_variables"].index(sym)
                )
                d[key + sym] = func_sym
        if var_type == "phase_variables":
            for sym in symb_dict["phase_variables"]:
                func_sym = func.partial_derivative_wrt_arg(
                    arg_index=func.argnums["v"],
                    component_index=symb_dict["phase_variables"].index(sym),
                )
                d[key + sym] = func_sym

        le += len(symbol)
        key = derstr[0:le]


def _compute_derivatives_from_list_of_str(
    space: AbstractApproxSpace,
    funcs: ParamFunction,
    eval_args: Sequence[scimba.xp.ndarray],
    derstrs: Sequence[str],
    symb_dict: dict[str, list[str]],
    time_discrete=False,
) -> dict[str, scimba.xp.ndarray]:
    # initialize derdict
    derdict: dict[str, ParamFunction] = {}
    for i, comp in enumerate(symb_dict["components"]):
        derdict[comp] = funcs

    for s in derstrs:
        _compute_derivatives_from_str_dict(s, derdict, symb_dict, time_discrete)
    # remove spirious entries
    tobedeleted = []
    for key in derdict:
        if key not in derstrs:
            tobedeleted.append(key)
    for key in tobedeleted:
        del derdict[key]
    # evaluate derivatives
    valderdict: dict[str, scimba.xp.ndarray] = {}
    for key in derdict:
        batched_func = derdict[key].vmap_on_physical_variables()
        valderdict[key] = scimba.device_get(batched_func(space, *eval_args)).copy()
    return valderdict


def eval_scalar_func_on_np_tensors(
    func: Callable,
    space: AbstractApproxSpace,
    t: np.ndarray,
    x: np.ndarray,
    v: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Evaluates a function at np args.

    Args:
        func: the func to evaluate
        space: the space used in func
        t: the time values, possibly empty array when space is not a time space
        x: the x values of shape (batch, geometric dim)
        v: the velocity values, possibly empty array when space is not a phase space
        mu: the parameters values, possibly empty array when space no parameters

    Returns:
        the value of the function at arguments
    """
    variables = space.create_variables()
    function = func(*variables)
    batched_func = function.vmap_on_physical_variables()

    args_for_eval = []
    if t.shape[1]:
        args_for_eval.append(scimba.xp.array(t))
    args_for_eval.append(scimba.xp.array(x))
    if v.shape[1]:
        args_for_eval.append(scimba.xp.array(v))
    if mu.shape[1]:
        args_for_eval.append(scimba.xp.array(mu))

    return scimba.device_get(batched_func(space, *args_for_eval)).copy()


def _minus_rhs(
    residual: scimba.xp.ndarray, rhs: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``residual - rhs`` point by point, one ``rhs`` value per point or per component.

    A right-hand side of one value per point comes back ``(n,)`` from the vmap
    while the residual is ``(n, size)``: subtracted as is, they broadcast to an
    ``(n, n)`` array (see NOTES.md).

    Args:
        residual: The batched residual, ``(n, size)`` or ``(n,)``.
        rhs: The batched right-hand side, ``(n,)``, ``(n, 1)`` or ``(n, size)``.

    Returns:
        The difference, shaped as the residual.
    """
    rhs = scimba.xp.asarray(rhs)
    if rhs.ndim < residual.ndim:
        rhs = rhs.reshape(rhs.shape + (1,) * (residual.ndim - rhs.ndim))
    elif rhs.ndim > residual.ndim:
        rhs = rhs.reshape(residual.shape)
    return residual - rhs


def _residual_component(
    residual: scimba.xp.ndarray, label: str, k: int
) -> scimba.xp.ndarray:
    """Component ``k`` of a batched residual; a scalar residual has only 0.

    The component index is the solution's; a residual of one component is
    read at 0 whatever it is. Out of range otherwise is an error: jnp would
    clamp it and plot another component, torch raises an ``IndexError``.

    Args:
        residual: The residual, components on the last axis.
        label: The residual's label, for the message.
        k: The solution component asked for.

    Returns:
        The residual's component.

    Raises:
        IndexError: If ``k`` is out of range of a multi-component residual.
    """
    n = residual.shape[-1]
    if n == 1:
        return residual[..., 0]
    if not 0 <= k < n:
        raise IndexError(
            f"residual {label!r} has {n} components, component {k} was asked for"
        )
    return residual[..., k]


def eval_on_np_tensors(
    space: AbstractApproxSpace,
    t: np.ndarray,
    x: np.ndarray,
    v: np.ndarray,
    mu: np.ndarray,
    symb_dict: dict[str, list[str]],
    component: int | dict[str, int] = 0,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Evaluates an AbstractApproxSpace and its derivatives at np args.

    Args:
        space: the space to evaluate
        t: the time values, possibly empty array when space is not a time space
        x: the x values of shape (batch, geometric dim)
        v: the velocity values, possibly empty array when space is not a phase space
        mu: the parameters values, possibly empty array when space no parameters
        symb_dict: a dictionary of symbols (for parsing derivatives strings)
        component: if space takes values in R^n, the component to be evaluated
            default value 0
        **kwargs: a dictionary of arguments

    Returns:
        a dictionary {"approximation":space(t,x,v,mu)}
            with more keys if asked in input kwargs

    Raises:
        ValueError: "can not evaluate residual for a time-discrete scheme"

    can also raise ValueError if derivative w.r.t.
    time is asked for a time-discrete scheme
    """
    # print("component: ", component)

    default_label_vector = np.array(["interior"] * x.shape[0], dtype=str)
    labelsx = kwargs.get("labelsx", default_label_vector)

    # get functions for evaluation
    variables = space.create_variables()
    variables = cast(
        tuple[ParamVecFunction | ParamScalarFunction | ParamFieldFunction, ...],
        variables,
    )
    all_together = ParamVecFunction.cat(variables)

    batched_func = all_together.vmap_on_physical_variables()

    # physical variables

    tt = scimba.xp.array(t)
    xt = scimba.xp.array(x)
    vt = scimba.xp.array(v)
    mut = scimba.xp.array(mu)

    time_discrete = kwargs.get("time_discrete", False)

    args_for_eval = []
    args_for_eval_with_t = []
    if tt.shape[1] > 0:
        if not time_discrete:
            args_for_eval.append(tt)
        args_for_eval_with_t.append(tt)
    args_for_eval.append(xt)
    args_for_eval_with_t.append(xt)
    if vt.shape[1] > 0:
        args_for_eval.append(vt)
        args_for_eval_with_t.append(vt)
    if "mu" in all_together.f_type.split("_"):
        args_for_eval.append(mut)
        args_for_eval_with_t.append(mut)

    w_pred = scimba.device_get(batched_func(space, *args_for_eval)).copy()
    # assemble with respect to labels: #TODO
    listOflabels = (
        np.unique(labelsx)
        if isinstance(component, int)
        else [label for label in component]
    )
    ncomponent = component if isinstance(component, int) else component[listOflabels[0]]
    approx = w_pred[:, ncomponent]
    if isinstance(component, dict):
        for label in component:
            condition = labelsx == label
            approxi = w_pred[:, component[label]]
            approx[condition] = approxi[condition]

    evals = {"approximation": approx}

    if "solution" in kwargs:
        solution = kwargs["solution"]
        s_evals = scimba.device_get(solution(*args_for_eval_with_t)).copy()
        s = s_evals[:, ncomponent]
        if isinstance(component, dict):
            for label in component:
                condition = labelsx == label
                si = s_evals[:, component[label]]
                s[condition] = si[condition]

        evals["solution"] = s

    if "error" in kwargs:
        solution = kwargs["error"]
        s_evals = scimba.device_get(solution(*args_for_eval_with_t)).copy()
        s = s_evals[:, ncomponent]
        if isinstance(component, dict):
            for label in component:
                condition = labelsx == label
                si = s_evals[:, component[label]]
                s[condition] = si[condition]

        evals["error"] = s - evals["approximation"]

    if "residual" in kwargs:
        if time_discrete:
            raise ValueError("can not evaluate residual for a time-discrete scheme")
        model = kwargs["residual"]

        physical_residuals = {
            label: model.physical_residuals[label].pre_processed_construct_residual(
                *variables
            )
            for label in listOflabels
        }
        batched_physical_residuals = {
            label: physical_residuals[label].vmap_on_physical_variables()
            for label in physical_residuals
        }
        batched_rhs_physical_residuals = {
            label: scimba.vmap(
                model.physical_residuals[label].f_rhs,
                in_axes=get_vmap_axes_rhs(model.physical_residuals[label].model_type),
            )
            for label in physical_residuals
        }
        resi = np.ones_like(approx) * np.inf
        if isinstance(component, dict):
            for label in component:
                condition = labelsx == label
                n_comp = component[label]
                resi_label = np.array(
                    scimba.device_get(
                        _residual_component(
                            _minus_rhs(
                                batched_physical_residuals[label](
                                    space, *args_for_eval_with_t
                                ),
                                batched_rhs_physical_residuals[label](
                                    *args_for_eval_with_t
                                ),
                            ),
                            label,
                            n_comp,
                        )
                    )
                )
                resi[condition] = resi_label[condition]

        else:
            for label in listOflabels:
                condition = labelsx == label
                resi_label = np.array(
                    scimba.device_get(
                        _residual_component(
                            _minus_rhs(
                                batched_physical_residuals[label](
                                    space, *args_for_eval_with_t
                                ),
                                batched_rhs_physical_residuals[label](
                                    *args_for_eval_with_t
                                ),
                            ),
                            label,
                            component,
                        )
                    )
                )
                resi[condition] = resi_label[condition]

        evals["residual"] = resi

    if "derivatives" in kwargs:
        derivatives = kwargs["derivatives"]

        if isinstance(component, dict):
            i = ncomponent
            derdict = _compute_derivatives_from_list_of_str(
                space,
                all_together.component(i),
                args_for_eval,
                derivatives,
                symb_dict,
                time_discrete,
            )
            for label in component:
                i = component[label]
                condition = labelsx == label
                derdicti = _compute_derivatives_from_list_of_str(
                    space,
                    all_together.component(i),
                    args_for_eval,
                    derivatives,
                    symb_dict,
                    time_discrete,
                )
                for key in derdict:
                    derdict[key][condition] = derdicti[key][condition]

        else:
            i = component
            derdict = _compute_derivatives_from_list_of_str(
                space,
                all_together.component(i),
                args_for_eval,
                derivatives,
                symb_dict,
                time_discrete,
            )

        # print("keys in derdict: ")
        for key in derdict:
            # print(key)
            evals[key] = derdict[key]

    return evals
