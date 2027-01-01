from typing import Any, Sequence

import numpy as np
import pytest

from scimba_common.plots._utils.parameters_utilities import (
    _is_real_compact_interval,
    format_parameters_domain,
    get_mu_mu_str,
    get_parameters_values,
    is_one_parameters_values,
    is_parameters_domain,
    is_parameters_domain_empty,
    is_parameters_values,
    is_sequence_of_one_or_n_parameters_domain,
    is_sequence_of_one_or_n_parameters_values,
)
from scimba_common.plots._utils.utilities import _is_sequence_nparray


def domain_mu_0_params():
    return []


def domain_mu_1_params():
    return [(1.0, 2.0)]


def domain_mu_2_params():
    return [(1.0, 2.0), (1.0, 2.0)]


def get_domain_mu(nb_params: int):
    if nb_params == 0:
        return domain_mu_0_params()
    if nb_params == 1:
        return domain_mu_1_params()
    if nb_params == 2:
        return domain_mu_2_params()
    return NotImplemented


def test_is_real_compact_interval():
    assert _is_real_compact_interval((0.0, 1.0))
    assert _is_real_compact_interval([0.0, 1.0])
    assert not _is_real_compact_interval([[0.0, 1.0]])
    assert not _is_real_compact_interval([0.0, 1.0, 2.0])
    assert not _is_real_compact_interval([[0.0, 1.0], [0.0, 1.0]])
    assert _is_real_compact_interval([0, 1.0])
    assert _is_real_compact_interval([0.0, 1])
    assert _is_real_compact_interval(["0.", 1])
    assert not _is_real_compact_interval(["NaN", 1])
    assert not _is_real_compact_interval([0, -1])


def _is_sequence_sequence_float(can: Any) -> bool:
    return isinstance(can, Sequence) and all(
        isinstance(interval, Sequence) and all(isinstance(a, float) for a in interval)
        for interval in can
    )


def test_format_parameters_domain():
    dom = format_parameters_domain([(0.0, 1.0)])
    assert _is_sequence_sequence_float(dom)
    dom = format_parameters_domain([(0.0, 1.0), (0, "1.")])
    assert _is_sequence_sequence_float(dom)


def test_is_parameters_domain():
    assert is_parameters_domain([])
    assert is_parameters_domain([(1.0, 1.0)])
    assert is_parameters_domain([(1.0, 2.0)])
    assert is_parameters_domain([(1.0, 2.0), (3.0, 4.0)])
    assert not is_parameters_domain(1.0)
    assert not is_parameters_domain("string")
    assert not is_parameters_domain(None)
    assert not is_parameters_domain([1.0, 2.0])
    assert not is_parameters_domain([(2.0, 1.0)])
    assert not is_parameters_domain([1.0, 2.0, 3.0])
    assert not is_parameters_domain([(1.0, 2.0, 3.0)])


def test_is_parameters_domain_empty():
    assert (
        is_parameters_domain_empty([])
        and is_parameters_domain_empty(tuple())
        and not is_parameters_domain_empty(([1.0, 2.0]))
    )


def test_is_parameters_values():
    parameters_domain = []
    assert (
        is_parameters_values([], parameters_domain)
        and is_parameters_values("mean", parameters_domain)
        and is_parameters_values("random", parameters_domain)
        and not is_parameters_values("any", parameters_domain)
    )

    parameters_domain = [(0.0, 1.0)]
    # assert is_parameters_values(3, parameters_domain) and not is_parameters_values(
    #     -1, parameters_domain
    # )
    assert (
        is_parameters_values("mean", parameters_domain)
        and is_parameters_values("random", parameters_domain)
        and not is_parameters_values("string", parameters_domain)
    )
    assert not is_parameters_values(0.1, parameters_domain)

    assert is_parameters_values([0.1], parameters_domain) and not is_parameters_values(
        [0.1, 0.2], parameters_domain
    )
    assert (
        is_parameters_values([[0.1]], parameters_domain)
        and is_parameters_values([[0.1], [0.2]], parameters_domain)
        and not is_parameters_values([[0.1], [0.1, 0.2]], parameters_domain)
    )
    parameters_domain = [(0.0, 1.0), (0.0, 1.0)]
    assert not is_parameters_values([0.1], parameters_domain) and is_parameters_values(
        [0.1, 0.2], parameters_domain
    )
    assert (
        not is_parameters_values([[0.1]], parameters_domain)
        and is_parameters_values([[0.1, 0.2], [0.2, 0.3]], parameters_domain)
        and not is_parameters_values([[0.1], [0.1, 0.2]], parameters_domain)
    )


def test_get_parameters_values():
    def check_parameters_values_result(parameters_values, parameters_domain, expected):
        res = get_parameters_values(parameters_values, parameters_domain)
        parameters_domain_np = np.array(parameters_domain)
        assert _is_sequence_nparray(res)
        assert len(res) == len(expected)
        for i in range(len(res)):
            assert res[i].shape == expected[i].shape
            if parameters_values == "random":
                assert np.all(res[i] >= parameters_domain_np[..., 0]) and np.all(
                    res[i] <= parameters_domain_np[..., 1]
                )
            else:
                assert np.allclose(res[i], expected[i])

    parameters_domain = []
    check_parameters_values_result([], parameters_domain, [])
    check_parameters_values_result("mean", parameters_domain, [])

    parameters_domain = [(0.0, 1.0)]
    check_parameters_values_result("mean", parameters_domain, [np.array([0.5])])
    check_parameters_values_result("random", parameters_domain, [np.array([0.5])])
    check_parameters_values_result([0.5], parameters_domain, [np.array([0.5])])
    check_parameters_values_result(
        ([0.5], [0.6]), parameters_domain, [np.array([0.5]), np.array([0.6])]
    )

    parameters_domain = [(0.0, 1.0), (1.0, 2.0)]
    check_parameters_values_result("mean", parameters_domain, [np.array([0.5, 1.5])])
    check_parameters_values_result("random", parameters_domain, [np.array([0.5, 1.5])])
    check_parameters_values_result(
        [0.5, 1.5], parameters_domain, [np.array([0.5, 1.5])]
    )
    check_parameters_values_result(
        ([0.5, 1.5], [0.6, 1.6]),
        parameters_domain,
        [np.array([0.5, 1.5]), np.array([0.6, 1.6])],
    )


def test_is_Sequence_of_one_or_n_parameters_domain():
    assert not is_sequence_of_one_or_n_parameters_domain([], 1)
    assert is_sequence_of_one_or_n_parameters_domain(([],), 1)
    assert not is_sequence_of_one_or_n_parameters_domain(
        (
            [],
            [],
            [],
        ),
        2,
    )
    assert not is_sequence_of_one_or_n_parameters_domain([(1.0, 2.0)], 1)
    assert not is_sequence_of_one_or_n_parameters_domain([(1.0, 2.0), (3.0, 4.0)], 1)
    assert is_sequence_of_one_or_n_parameters_domain(([(1.0, 2.0)],), 1)
    assert is_sequence_of_one_or_n_parameters_domain(([(1.0, 2.0), (3.0, 4.0)],), 1)
    assert not is_sequence_of_one_or_n_parameters_domain(1.0, 1)
    assert not is_sequence_of_one_or_n_parameters_domain("string", 1)
    assert not is_sequence_of_one_or_n_parameters_domain(None, 1)


def test_is_one_parameters_values():
    nbparams = 0
    domain_mu = get_domain_mu(nbparams)
    assert is_one_parameters_values([], domain_mu)
    assert is_one_parameters_values(tuple(), domain_mu)
    assert is_one_parameters_values("mean", domain_mu)
    assert is_one_parameters_values("random", domain_mu)
    assert not is_one_parameters_values("test", domain_mu)

    nbparams = 1
    domain_mu = get_domain_mu(nbparams)
    assert is_one_parameters_values("random", domain_mu)
    assert is_one_parameters_values("mean", domain_mu)
    assert is_one_parameters_values([1.0], domain_mu)
    assert not is_one_parameters_values("test", domain_mu)
    assert not is_one_parameters_values(1.0, domain_mu)
    assert not is_one_parameters_values([1.0, 2.0], domain_mu)

    nbparams = 2
    domain_mu = get_domain_mu(nbparams)
    assert is_one_parameters_values("random", domain_mu)
    assert is_one_parameters_values("mean", domain_mu)
    assert is_one_parameters_values([1.0, 2.0], domain_mu)
    assert not is_one_parameters_values("test", domain_mu)
    assert not is_one_parameters_values(1.0, domain_mu)
    assert is_one_parameters_values([1.0, 2.0], domain_mu)


def test_is_Sequence_of_one_or_n_parameters_values():
    domain_mu0 = get_domain_mu(0)
    domain_mu1 = get_domain_mu(1)
    domain_mu2 = get_domain_mu(2)
    domains = (
        domain_mu0,
        domain_mu1,
        domain_mu2,
    )

    assert not is_sequence_of_one_or_n_parameters_values(1.0, (domain_mu1,), 2)
    assert not is_sequence_of_one_or_n_parameters_values(["test"], (domain_mu1,), 2)
    assert is_sequence_of_one_or_n_parameters_values(["mean"], (domain_mu1,), 2)
    assert is_sequence_of_one_or_n_parameters_values(["random"], (domain_mu1,), 2)
    assert is_sequence_of_one_or_n_parameters_values(
        ["mean", "random"], (domain_mu1,), 2
    )
    assert is_sequence_of_one_or_n_parameters_values([[1.0], [2.0]], (domain_mu1,), 2)

    assert not is_sequence_of_one_or_n_parameters_values(1.0, domains, 3)
    assert not is_sequence_of_one_or_n_parameters_values(["test"], domains, 3)
    assert is_sequence_of_one_or_n_parameters_values(["mean"], domains, 3)
    assert is_sequence_of_one_or_n_parameters_values(["random"], domains, 3)
    assert not is_sequence_of_one_or_n_parameters_values(["mean", "random"], domains, 3)
    assert is_sequence_of_one_or_n_parameters_values(
        ["mean", "random", [1.0, 2.0]], domains, 3
    )


@pytest.mark.parametrize("nb_params", [0, 1, 2])
@pytest.mark.parametrize("length", [0, 1, 2])
def test_get_mu_mu_str(nb_params, length):
    domain_mu = get_domain_mu(nb_params)
    pv = list(get_parameters_values("mean", domain_mu))
    if len(pv) == 0:
        pv.append(np.array([]))
    # print("pv: ", pv)
    mu_mu_str = get_mu_mu_str(pv[0], length)
    assert isinstance(mu_mu_str, tuple)
    assert len(mu_mu_str) == 2
    assert isinstance(mu_mu_str[0], np.ndarray)
    assert isinstance(mu_mu_str[1], str)
    assert mu_mu_str[0].shape == (length, nb_params)
    assert np.all(
        mu_mu_str[0] == np.ones((length, nb_params), dtype=np.float64) * pv[0]
    )
