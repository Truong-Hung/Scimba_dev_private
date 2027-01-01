import numpy as np
import pytest

from scimba_common.plots._utils.plots_2d_utilities import (
    _get_np_vect_from_cut_2d,
)


def test_normal_vector_not_unit():
    box = np.array([[0, 1], [0, 1]])
    point = np.array([0.5, 0.5])
    normal = np.array([1, 1])  # Not a unit vector
    n_visu = 10
    with pytest.raises(ValueError, match="normal vector must be a unit vector"):
        _get_np_vect_from_cut_2d(box, point, normal, n_visu)


def test_parameterize_by_x():
    box = np.array([[0, 1], [0, 1]])
    point = np.array([0.5, 0.5])
    normal = np.array([0, 1])  # Unit vector, parameterize by x
    n_visu = 10
    result = _get_np_vect_from_cut_2d(box, point, normal, n_visu)
    assert result.shape == (10, 2)
    assert np.allclose(result[:, 0], np.linspace(0, 1, 10))
    assert np.allclose(result[:, 1], 0.5)


def test_parameterize_by_y():
    box = np.array([[0, 1], [0, 1]])
    point = np.array([0.5, 0.5])
    normal = np.array([1, 0])  # Unit vector, parameterize by y
    n_visu = 10
    result = _get_np_vect_from_cut_2d(box, point, normal, n_visu)
    assert result.shape == (10, 2)
    assert np.allclose(result[:, 0], 0.5)
    assert np.allclose(result[:, 1], np.linspace(0, 1, 10))


def test_flip_coordinates():
    box = np.array([[0, 1], [0, 1]])
    point = np.array([0.5, 0.0])
    normal = np.array([0.999, 0.001])  # Unit vector, parameterize by y
    normal /= np.linalg.norm(normal)
    n_visu = 10
    result = _get_np_vect_from_cut_2d(box, point, normal, n_visu)
    assert result.shape == (10, 2)
    assert np.allclose(result[0], [0.498999, 1])
    assert np.allclose(result[-1], [0.5, 0])


def test_edge_case_single_point():
    box = np.array([[0, 1], [0, 1]])
    point = np.array([0.5, 0.5])
    normal = np.array([1, 0])  # Unit vector, parameterize by y
    n_visu = 1
    result = _get_np_vect_from_cut_2d(box, point, normal, n_visu)
    assert result.shape == (1, 2)
    assert np.allclose(result, np.array([[0.5, 0.0]]))
