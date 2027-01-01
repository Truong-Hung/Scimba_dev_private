import numpy as np
import pytest

from scimba_common.plots._utils.time_utilities import (
    get_t_t_str,
    get_time_values,
    is_one_time_values,
    is_sequence_of_one_or_n_time_domain,
    is_sequence_of_one_or_n_time_values,
    is_time_domain,
    is_time_domain_empty,
    is_time_values,
)
from scimba_common.plots._utils.utilities import _is_sequence_nparray


def test_is_time_domain():
    assert is_time_domain([])
    assert is_time_domain([1.0, 2.0])
    assert not is_time_domain(None)
    assert not is_time_domain("string")
    assert not is_time_domain([1.0])
    assert not is_time_domain([1.0, 2.0, 3.0])
    assert not is_time_domain([2.0, 1.0])


def test_is_time_domain_empty():
    assert (
        is_time_domain_empty([])
        and is_time_domain_empty(tuple())
        and not is_time_domain_empty((1.0, 2.0))
    )


def test_is_time_values():
    time_domain = []
    assert (
        is_time_values([], time_domain)
        and is_time_values("final", time_domain)
        and not is_time_values("any", time_domain)
    )
    time_domain = (0.0, 1.0)
    assert is_time_values(3, time_domain) and not is_time_values(-1, time_domain)
    assert (
        is_time_values("initial", time_domain)
        and is_time_values("final", time_domain)
        and is_time_values(["initial", "final"], time_domain)
    )
    assert not is_time_values("string", time_domain)
    assert is_time_values(0.1, time_domain) and is_time_values(1.1, time_domain)
    assert is_time_values([0.1], time_domain) and is_time_values(
        [0.1, 0.2, 1.1], time_domain
    )


def test_get_time_values():
    def check_time_values_result(time_values, time_domain, expected):
        res = get_time_values(time_values, time_domain)
        assert _is_sequence_nparray(res)
        assert len(res) == len(expected)
        for i in range(len(res)):
            assert np.allclose(res[i], expected[i])

    time_domain = []
    check_time_values_result([], time_domain, [])
    check_time_values_result("final", time_domain, [])

    time_domain = (0.0, 1.0)
    check_time_values_result(
        3,
        time_domain,
        [
            np.array(tv)
            for tv in np.linspace(time_domain[0], time_domain[1], 3).tolist()
        ],
    )
    check_time_values_result("final", time_domain, [np.array(time_domain[1])])
    check_time_values_result("initial", time_domain, [np.array(time_domain[0])])
    check_time_values_result(
        ["initial", "final"],
        time_domain,
        [np.array(time_domain[0]), np.array(time_domain[1])],
    )
    check_time_values_result(0.5, time_domain, [np.array(0.5)])
    check_time_values_result([0.5, 0.6], time_domain, [np.array(0.5), np.array(0.6)])


def test_is_Sequence_of_one_or_n_time_domain():
    assert not is_sequence_of_one_or_n_time_domain([], 1)
    assert is_sequence_of_one_or_n_time_domain([[]], 1)
    assert not is_sequence_of_one_or_n_time_domain([1.0], 1)
    assert is_sequence_of_one_or_n_time_domain([[]], 3)
    assert is_sequence_of_one_or_n_time_domain([[1.0, 2.0]], 3)
    assert not is_sequence_of_one_or_n_time_domain([[1.0, 2.0], [1.0, 2.0]], 3)
    assert is_sequence_of_one_or_n_time_domain([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], 3)


def test_is_one_time_values():
    time_domain = []
    assert is_one_time_values([], time_domain)
    assert is_one_time_values(tuple(), time_domain)
    assert is_one_time_values("final", time_domain)
    assert not is_one_time_values("test", time_domain)
    assert not is_one_time_values(1.0, time_domain)

    time_domain = [1.0, 2.0]
    assert not is_one_time_values([], time_domain)
    assert is_one_time_values("final", time_domain)
    assert is_one_time_values("initial", time_domain)
    assert not is_one_time_values("test", time_domain)
    assert is_one_time_values(1.0, time_domain)
    assert is_one_time_values([1.0], time_domain)
    assert not is_one_time_values([1.0, 2.0], time_domain)


def test_is_Sequence_of_one_or_n_time_values():
    time_domain0 = []
    time_domain1 = [1.0, 2.0]
    domains = [time_domain0, time_domain1]

    assert not is_sequence_of_one_or_n_time_values(1.0, (time_domain0,), 2)
    assert not is_sequence_of_one_or_n_time_values([1.0], (time_domain0,), 2)
    assert is_sequence_of_one_or_n_time_values([[]], (time_domain0,), 2)
    assert is_sequence_of_one_or_n_time_values(["final"], (time_domain0,), 2)
    assert not is_sequence_of_one_or_n_time_values([[], []], (time_domain0,), 3)

    assert not is_sequence_of_one_or_n_time_values(1.0, domains, 2)
    assert not is_sequence_of_one_or_n_time_values([1.0], domains, 2)
    assert is_sequence_of_one_or_n_time_values([[], 1.0], domains, 2)
    assert is_sequence_of_one_or_n_time_values(["final"], domains, 2)


@pytest.mark.parametrize("has_time", [False, True])
@pytest.mark.parametrize("length", [0, 1, 2])
def test_get_mu_mu_str(has_time, length):
    if has_time:
        domain_t = [1.0, 2.0]
        tv = get_time_values("final", domain_t)
    else:
        domain_t = []
        tv = get_time_values("final", domain_t)
    tv = list(get_time_values("final", domain_t))
    if len(tv) == 0:
        tv.append(np.array([]))
    # print("pv: ", pv)
    t_t_str = get_t_t_str(tv[0], length)
    assert isinstance(t_t_str, tuple)
    assert len(t_t_str) == 2
    assert isinstance(t_t_str[0], np.ndarray)
    assert isinstance(t_t_str[1], str)
    assert t_t_str[0].shape == (length, int(has_time))
    assert np.all(
        t_t_str[0] == np.ones((length, int(has_time)), dtype=np.float64) * tv[0]
    )
