from typing import Sequence

import numpy as np
import pytest

from scimba_common.plots.plots_nd import (
    _is_sequence_of_one_or_n_derivatives,
    _is_sequence_of_one_or_n_none_or_velocity_domain,
    _is_sequence_of_one_or_n_volumetric_domain_or_cuboid,
    _process_velocity_domain_s,
    _process_velocity_values_s,
)
from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D, Square2D
from scimba_torch.domain.meshless_domain.domain_3d import Cube3D


def domain_x_interval():
    return Segment1D((-1.0, 1.0), is_main_domain=True)


def domain_x_square():
    return Square2D([(0, 1), (0, 1)], is_main_domain=True)


def domain_x_cube():
    return Cube3D([(0, 1), (0, 1), (0, 1)], is_main_domain=True)


def domain_x_cuboid1D():
    return Cuboid([(-1.0, 1.0)], is_main_domain=True)


def domain_x_cuboid2D():
    return Cuboid([(0, 1), (0, 1)], is_main_domain=True)


def domain_v_interval():
    return Segment1D((-1.0, 1.0))


def domain_v_circle():
    return Circle2D((0, 0), 1.0)


def get_domain_v(dim_v: int):
    if dim_v == 0:
        return None
    if dim_v == 1:
        return domain_v_interval()
    if dim_v == 2:
        return domain_v_circle()
    return NotImplemented


def test__is_Sequence_of_one_or_n_VolumetricDomain_or_Cuboid():
    domain_x1 = domain_x_interval()
    domain_x2 = domain_x_square()
    domain_x3 = domain_x_cuboid2D()

    assert not _is_sequence_of_one_or_n_volumetric_domain_or_cuboid(1.0, 1)
    assert not _is_sequence_of_one_or_n_volumetric_domain_or_cuboid(domain_x1, 1)
    assert _is_sequence_of_one_or_n_volumetric_domain_or_cuboid((domain_x1,), 1)
    assert _is_sequence_of_one_or_n_volumetric_domain_or_cuboid((domain_x3,), 1)
    assert _is_sequence_of_one_or_n_volumetric_domain_or_cuboid((domain_x1,), 2)
    assert not _is_sequence_of_one_or_n_volumetric_domain_or_cuboid(
        (
            domain_x1,
            domain_x2,
        ),
        1,
    )
    assert _is_sequence_of_one_or_n_volumetric_domain_or_cuboid(
        (
            domain_x1,
            domain_x2,
            domain_x3,
        ),
        3,
    )
    assert not _is_sequence_of_one_or_n_volumetric_domain_or_cuboid(
        (
            domain_x1,
            domain_x2,
        ),
        3,
    )


def test__is_Sequence_of_one_or_n_None_or_velocity_Domain():
    domain_v1 = get_domain_v(2)
    domain_v2 = get_domain_v(2)

    assert not _is_sequence_of_one_or_n_none_or_velocity_domain(1.0, 1)
    assert not _is_sequence_of_one_or_n_none_or_velocity_domain(domain_v1, 1)
    assert not _is_sequence_of_one_or_n_none_or_velocity_domain(None, 1)
    assert _is_sequence_of_one_or_n_none_or_velocity_domain((None,), 1)
    assert _is_sequence_of_one_or_n_none_or_velocity_domain((None,), 3)
    assert _is_sequence_of_one_or_n_none_or_velocity_domain((domain_v1,), 3)

    assert not _is_sequence_of_one_or_n_none_or_velocity_domain((None, domain_v1), 3)
    assert _is_sequence_of_one_or_n_none_or_velocity_domain(
        (None, domain_v1, domain_v2), 3
    )


def test__is_Sequence_of_one_or_n_derivatives():
    assert not _is_sequence_of_one_or_n_derivatives(["ux", "utx"], 2)
    assert _is_sequence_of_one_or_n_derivatives([["ux", "utx"]], 2)
    assert _is_sequence_of_one_or_n_derivatives([["ux", "utx"], ["ux", None]], 2)
    assert not _is_sequence_of_one_or_n_derivatives(
        [["ux", "utx"], ["ux", None], ["ux", None]], 2
    )


def test__process_velocity_domain_s():
    domain_v = get_domain_v(2)

    res = _process_velocity_domain_s(None, 2)
    assert isinstance(res, Sequence) and len(res) == 2 and all(r is None for r in res)

    res = _process_velocity_domain_s((None, domain_v), 2)
    assert (
        isinstance(res, Sequence)
        and len(res) == 2
        and (res[0] is None)
        and (res[1] is domain_v)
    )

    with pytest.raises(ValueError):
        _process_velocity_domain_s((None, domain_v), 3)


def test__process_velocity_values_s():
    domain_v = get_domain_v(2)
    kwargs = {}

    res = _process_velocity_values_s((domain_v,), 1, kwargs)
    assert res == [0.0]

    res = _process_velocity_values_s((domain_v,), 2, kwargs)
    assert (
        isinstance(res, Sequence)
        and len(res) == 2
        and all((isinstance(re, Sequence) and len(re) == 1) for re in res)
        and all(all(isinstance(r, np.ndarray) for r in re) for re in res)
    )

    kwargs["velocity_values"] = [np.pi]
    res = _process_velocity_values_s((domain_v,), 1, kwargs)
    assert res == np.pi and len(kwargs) == 0

    kwargs["velocity_values"] = ([np.pi],)
    res = _process_velocity_values_s((domain_v,), 2, kwargs)
    assert (
        isinstance(res, Sequence)
        and len(res) == 2
        and all((isinstance(re, Sequence) and len(re) == 1) for re in res)
        and all(all(isinstance(r, np.ndarray) for r in re) for re in res)
    )
    assert len(kwargs) == 0

    with pytest.raises(
        ValueError,
        match="velocity_values",
    ):
        kwargs["velocity_values"] = [[np.pi], [np.pi]]
        _process_velocity_values_s((domain_v,), 3, kwargs)
