import numpy as np

from scimba_common.plots._utils.parameters_utilities import get_local_mu_str
from scimba_common.plots._utils.time_utilities import get_local_t_str


def test_get_local_t_str_zero_and_rounding():
    assert get_local_t_str(np.array([0.0])) == "0"
    assert get_local_t_str(np.array([0.1234])) == "0.123"
    assert get_local_t_str(np.array([1.0])) == "1"
    assert get_local_t_str(np.array([10])) == "10"
    assert get_local_t_str(np.array([10.0])) == "10"
    assert get_local_t_str(np.array([10.0001])) == "10"


def test_get_local_t_str_scientific_small():
    assert get_local_t_str(np.array([1e-4])) == "1e-4"


def test_get_local_mu_str_zero_and_rounding():
    assert get_local_mu_str(np.array([0.0]), 0) == "0"
    assert get_local_mu_str(np.array([0.1234]), 0) == "0.123"
    assert get_local_mu_str(np.array([10.0]), 0) == "10"
    assert get_local_mu_str(np.array([10.0001]), 0) == "10"


def test_get_local_mu_str_scientific_small():
    assert get_local_mu_str(np.array([1e-4]), 0) == "1e-4"


def test_non_scientific_range_and_truncation_t():
    # values in [0.01, 1000) should be non-scientific and show up to 3 sig figs
    assert get_local_t_str(np.array([0.01])) == "0.01"
    assert get_local_t_str(np.array([0.5])) == "0.5"
    assert get_local_t_str(np.array([12.3456])) == "12.3"
    assert get_local_t_str(np.array([999.2])) == "999"
    assert get_local_t_str(np.array([999.999])) == "1e+3"


def test_scientific_range_and_truncation_t():
    # values <0.01 or >=1000 should be scientific with up to 3 sig figs
    assert get_local_t_str(np.array([0.001234])) == "1.23e-3"
    assert get_local_t_str(np.array([1234.5678])) == "1.23e+3"
    assert get_local_t_str(np.array([-0.0009876])) == "-9.88e-4"


def test_non_scientific_range_and_truncation_mu():
    assert get_local_mu_str(np.array([0.01]), 0) == "0.01"
    assert get_local_mu_str(np.array([0.5]), 0) == "0.5"
    assert get_local_mu_str(np.array([12.3456]), 0) == "12.3"
    assert get_local_mu_str(np.array([999.2]), 0) == "999"
    assert get_local_mu_str(np.array([999.999]), 0) == "1e+3"


def test_scientific_range_and_truncation_mu():
    assert get_local_mu_str(np.array([0.001234]), 0) == "1.23e-3"
    assert get_local_mu_str(np.array([1234.5678]), 0) == "1.23e+3"
    assert get_local_mu_str(np.array([-0.0009876]), 0) == "-9.88e-4"


def test_get_local_mu_str_indexing():
    pv = np.array([0.001234, 10.0, 12345.6])
    # first element -> scientific
    assert get_local_mu_str(pv, 0) == "1.23e-3"
    # second element -> integer-like
    assert get_local_mu_str(pv, 1) == "10"
    # third element -> large, scientific
    assert get_local_mu_str(pv, 2) == "1.23e+4"
    # negative index should work (last element)
    assert get_local_mu_str(pv, -1) == "1.23e+4"
