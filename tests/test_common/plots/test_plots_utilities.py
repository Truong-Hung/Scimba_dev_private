import numpy as np
import pytest

from scimba_common.plots._utils.plots_utilities import (
    get_np_meshgrid_from_np_array,
    get_objects_nblines_nbcols,
    get_regular_mesh_as_np_array,
    get_regular_mesh_as_np_meshgrid,
)

nvisu = [0, 1, 2]
box = [
    np.array([[0.0, 1.0]]),
    np.array([[0.0, 1.0], [1.0, 2.0]]),
    np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]),
]
indexing = ["xy", "ij"]


def get_ith_component_of_meshgrid(
    i: int, box: np.ndarray, n_visu: int, indexing: str = "xy"
):
    ndim = len(box)
    s0 = (1,) * ndim
    reshape_arg = s0[:i] + (-1,) + s0[i + 1 :]
    # print("reshape_arg: ", reshape_arg)
    if indexing not in ["xy", "ij"]:
        raise ValueError("Valid values for `indexing` are 'xy' and 'ij'.")
    if ndim > 1 and indexing == "xy":
        reshape_arg_l = list(reshape_arg)
        reshape_arg_l[0], reshape_arg_l[1] = reshape_arg_l[1], reshape_arg_l[0]
        reshape_arg = tuple(reshape_arg_l)
    return np.ones((n_visu,) * ndim) * np.linspace(
        box[i, 0], box[i, 1], n_visu
    ).reshape(reshape_arg)


@pytest.mark.parametrize("nvisu", nvisu)
@pytest.mark.parametrize("box", box)
@pytest.mark.parametrize("indexing", indexing)
def test_get_regular_mesh_as_np_meshgrid(box, nvisu, indexing):
    res = get_regular_mesh_as_np_meshgrid(box, nvisu, indexing)
    assert isinstance(res, tuple)
    assert len(res) == len(box)
    for i in range(len(res)):
        assert isinstance(res[i], type(box))
        assert res[i].dtype == box.dtype
        assert res[i].shape == (nvisu,) * len(box)
        tabi = get_ith_component_of_meshgrid(i, box, nvisu, indexing)
        # print(res[i])
        assert np.all(res[i] == tabi)


@pytest.mark.parametrize("nvisu", nvisu)
@pytest.mark.parametrize("box", box)
@pytest.mark.parametrize("indexing", indexing)
def test_get_regular_mesh_as_np_array(box, nvisu, indexing):
    x = get_regular_mesh_as_np_array(box, nvisu, indexing)
    assert isinstance(x, np.ndarray)
    assert len(x.shape) == 2
    assert x.shape[0] == nvisu ** len(box)
    assert x.shape[1] == len(box)
    y = get_np_meshgrid_from_np_array(x, nvisu)
    z = get_regular_mesh_as_np_meshgrid(box, nvisu, indexing)
    for i in range(len(box)):
        assert np.all(y[i] == z[i])


def test_get_objects_nblines_nbcols_error():
    dv = 0
    nbm = 4
    kwargs = {
        "loss": dv,
        "residual": dv,
        "solution": dv,
        "error": dv,
        "cuts": [dv, dv],
        "derivatives": ["dv1", "dv2"],
        "additional_scalar_functions": {"dv1": 1, "test2": 2},
        "nb_max_cols": nbm,
    }

    with pytest.raises(ValueError):
        get_objects_nblines_nbcols(1, 0, False, [], [], [], [0], **kwargs)


@pytest.mark.parametrize("xdim", [1, 2])
@pytest.mark.parametrize("vdim", [0, 1, 2])
@pytest.mark.parametrize("oneline", [False, True])
@pytest.mark.parametrize("nbparam_values", [1, 2])
@pytest.mark.parametrize("nbtime_values", [1, 2])
@pytest.mark.parametrize("nbphase_values", [1, 2])
@pytest.mark.parametrize("components", [[0], [0, 1]])
# @pytest.mark.parametrize("xdim", [1])
# @pytest.mark.parametrize("oneline", [False])
# @pytest.mark.parametrize("nbparam_values", [1])
# @pytest.mark.parametrize("nbtime_values", [1])
def test_get_objects_nblines_nbcols(
    xdim, vdim, oneline, nbparam_values, nbtime_values, nbphase_values, components
):
    # filter valid entries
    if (
        ((nbparam_values > 1) and (nbtime_values > 1))
        or ((nbparam_values > 1) and (nbphase_values > 1))
        or ((nbparam_values > 1) and (len(components) > 1))
        or ((nbtime_values > 1) and (nbphase_values > 1))
        or ((nbtime_values > 1) and (len(components) > 1))
        or ((nbphase_values > 1) and (len(components) > 1))
    ):
        return

    parameters_values = [np.ndarray([]) for _ in range(nbparam_values)]
    time_values = [np.ndarray([]) for _ in range(nbtime_values)]
    phase_values = [np.ndarray([]) for _ in range(nbphase_values)]
    kwargs = {}
    obj, nbl, nbc, boofl = get_objects_nblines_nbcols(
        xdim,
        vdim,
        oneline,
        parameters_values,
        time_values,
        phase_values,
        components,
        **kwargs,
    )

    assert boofl == (
        (nbparam_values > 1)
        or (nbtime_values > 1)
        or (nbphase_values > 1)
        or (len(components) > 1)
    )
    assert obj == ["approximation"]
    if oneline:
        assert (nbc == 1) and (
            nbl == max(nbparam_values, nbtime_values, nbphase_values, len(components))
        )
    else:
        assert (nbc == 1) and (nbl == 1)

    dv = 0
    nbm = 4
    kwargs = {
        "loss": dv,
        "residual": dv,
        "solution": dv,
        "error": dv,
        "cuts": [dv, dv],
        "derivatives": ["dv1", "dv2"],
        "additional_scalar_functions": {"test1": 1, "test2": 2},
        "nb_max_cols": nbm,
    }
    obj, nbl, nbc, boofl = get_objects_nblines_nbcols(
        xdim,
        vdim,
        oneline,
        parameters_values,
        time_values,
        phase_values,
        components,
        **kwargs,
    )
    assert boofl == (
        (nbparam_values > 1)
        or (nbtime_values > 1)
        or (nbphase_values > 1)
        or (len(components) > 1)
    )
    assert obj == [
        "approximation",
        "residual",
        "solution",
        "error",
        "dv1",
        "dv2",
        "test1",
        "test2",
    ]
    if oneline:
        if (xdim == 1) and not (vdim == 1):
            cor_nbl = max(
                nbparam_values, nbtime_values, nbphase_values, len(components)
            )
            if len(components) > 1:
                cor_nbl += 2
            assert (nbc == 4) and (nbl == cor_nbl)
        else:
            cor_nbc = 11 if (len(components) == 1) else 9
            cor_nbl = max(
                nbparam_values, nbtime_values, nbphase_values, len(components)
            )
            if len(components) > 1:
                cor_nbl += 2
            assert (nbc == cor_nbc) and (nbl == cor_nbl)
    else:
        if (xdim == 1) and not (vdim == 1):
            assert (nbc == nbm) and (nbl == 1)
        else:
            assert (nbc == nbm) and (nbl == 3)
