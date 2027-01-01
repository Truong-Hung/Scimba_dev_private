from typing import Sequence

import numpy as np
import pytest

from scimba_common.plots._utils.velocity_utilities import (
    get_v_v_str,
    get_velocity_value,
    get_velocity_values,
    is_sequence_of_one_or_n_velocity_values,
    is_velocity_value,
    is_velocity_values,
)

# from test_torch.plots.common import get_domain_v
from scimba_torch.domain.meshless_domain.domain_1d import Point1D, Segment1D
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D


def domain_v_Point1D():
    return Point1D(1.0, False)  # -> 1


def domain_v_Segment1D():
    return Segment1D((-1.0, 1.0))


def domain_v_Circle2D():
    return Circle2D((0, 0), 1.0)


def test_is_velocity_value():
    domain_v = domain_v_Point1D()

    with pytest.raises(ValueError):
        is_velocity_value("a", domain_v)

    assert is_velocity_value([], domain_v)
    assert is_velocity_value(1.0, domain_v)
    assert not is_velocity_value(-1.0, domain_v)

    domain_v = domain_v_Segment1D()
    assert is_velocity_value(1.0, domain_v)
    assert is_velocity_value([1.0], domain_v)

    domain_v = domain_v_Circle2D()
    assert is_velocity_value(0.0, domain_v)
    assert is_velocity_value(np.pi / 2.0, domain_v)
    assert not is_velocity_value(3 * np.pi, domain_v)


def test_is_velocity_values():
    domain_v = domain_v_Segment1D()
    assert is_velocity_values([1.0], domain_v)
    assert is_velocity_values([[1.0]], domain_v)

    domain_v = domain_v_Circle2D()
    assert not is_velocity_values([], domain_v)
    assert is_velocity_values([1.0], domain_v)
    assert is_velocity_values([[1.0]], domain_v)
    assert is_velocity_values([[1.0], [1.0]], domain_v)
    assert not is_velocity_values(np.array([1.0]), domain_v)
    assert not is_velocity_values(np.array(1.0), domain_v)
    assert is_velocity_values([1.0, 2.0, 3.0], domain_v)


def test_get_velocity_value():
    domain_v = domain_v_Segment1D()
    assert np.all(get_velocity_value(1.0, domain_v) == np.array([1.0]))

    domain_v = domain_v_Circle2D()
    assert np.all(get_velocity_value(0.0, domain_v) == np.array([1.0, 0.0]))
    assert np.allclose(get_velocity_value(np.pi / 2.0, domain_v), np.array([0.0, 1.0]))


def test_get_velocity_values():
    res = get_velocity_values([], None)
    assert res == []

    res = get_velocity_values("a", None)
    assert res == []

    domain_v = domain_v_Circle2D()

    res = get_velocity_values([0.0], domain_v)
    assert (
        isinstance(res, Sequence)
        and (len(res) == 1)
        and all(isinstance(re, np.ndarray) for re in res)
        and re.shape == (2,)
        for re in res
    )
    assert np.allclose(res[0], np.array([1.0, 0.0]))


def test_is_Sequence_of_one_or_n_velocity_values():
    domains = []

    with pytest.raises(ValueError):
        is_sequence_of_one_or_n_velocity_values([[0.0]], domains, 1)

    domains = [domain_v_Circle2D()]

    assert is_sequence_of_one_or_n_velocity_values([[0.0, np.pi]], domains, 1)
    assert is_sequence_of_one_or_n_velocity_values([[0.0, np.pi]], domains, 2)
    assert is_sequence_of_one_or_n_velocity_values(
        [[0.0, np.pi], [0.0, np.pi]], domains, 2
    )
    assert is_sequence_of_one_or_n_velocity_values([[0.0, np.pi]], domains, 3)
    assert not is_sequence_of_one_or_n_velocity_values(
        [[0.0, np.pi], [0.0, np.pi]], domains, 3
    )


@pytest.mark.parametrize("dim_v", [0, 1, 2])
@pytest.mark.parametrize("length", [0, 1, 2])
def test_get_v_v_str(dim_v, length):
    vval = np.ones(dim_v)
    v_v_str = get_v_v_str(vval, length)
    assert isinstance(v_v_str, tuple)
    assert len(v_v_str) == 2
    assert isinstance(v_v_str[0], np.ndarray)
    assert isinstance(v_v_str[1], str)
    assert v_v_str[0].shape == (length, dim_v)
    assert np.all(v_v_str[0] == np.ones((length, dim_v), dtype=np.float64) * vval)

    test_str = "$\\frac{\\pi}{2}"
    v_v_str = get_v_v_str(vval, length, test_str)
    assert isinstance(v_v_str, tuple)
    assert len(v_v_str) == 2
    assert isinstance(v_v_str[0], np.ndarray)
    assert isinstance(v_v_str[1], str)
    assert v_v_str[1] == test_str
    assert v_v_str[0].shape == (length, dim_v)
    assert np.all(v_v_str[0] == np.ones((length, dim_v), dtype=np.float64) * vval)
