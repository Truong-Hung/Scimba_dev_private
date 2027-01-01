import pytest

import scimba
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized


@pytest.mark.parametrize(
    "dim,order",
    [
        (1, 1),
        (1, 3),
        (2, 2),
        (2, 5),
        (3, 2),
    ],
)
def test_unit_hypercube_volumic_quadrature_structure(dim: int, order: int):
    quad = UnitSquareTensorized(dim=dim, order=order)

    expected_n_points = order**dim
    assert quad.volumic_points.shape == (expected_n_points, dim)
    assert quad.volumic_weights.shape == (expected_n_points,)

    assert scimba.xp.all(quad.volumic_points >= 0.0)
    assert scimba.xp.all(quad.volumic_points <= 1.0)


@pytest.mark.parametrize(
    "dim,order,tol",
    [
        (1, 1, 1e-6),
        (1, 3, 1e-6),
        (2, 2, 1e-6),
        (2, 5, 1e-6),
        (3, 2, 1e-6),
    ],
)
def test_unit_hypercube_volumic_weights_sum_to_one(dim: int, order: int, tol: float):
    quad = UnitSquareTensorized(dim=dim, order=order)

    sum_weights = scimba.xp.sum(quad.volumic_weights)
    assert scimba.xp.abs(sum_weights - 1.0) < tol


@pytest.mark.parametrize("dim,order", [(1, 3), (2, 2), (3, 2)])
def test_unit_hypercube_surfacic_quadrature_structure(dim: int, order: int):
    quad = UnitSquareTensorized(dim=dim, order=order)

    assert len(quad.surfacic_points) == 2 * dim
    assert len(quad.surfacic_weights) == 2 * dim

    expected_face_n_points = order ** (dim - 1)

    for face_points, face_weights in zip(quad.surfacic_points, quad.surfacic_weights):
        assert face_points.shape == (expected_face_n_points, dim)
        assert face_weights.shape == (expected_face_n_points,)
        assert scimba.xp.all(face_points >= 0.0)
        assert scimba.xp.all(face_points <= 1.0)


@pytest.mark.parametrize(
    "dim,order,tol",
    [
        (1, 3, 1e-6),
        (2, 2, 1e-6),
        (3, 2, 1e-6),
    ],
)
def test_unit_hypercube_surfacic_weights_sum_to_face_measure(
    dim: int, order: int, tol: float
):
    quad = UnitSquareTensorized(dim=dim, order=order)

    # Every face of [0, 1]^dim has measure 1 in (dim-1) dimensions.
    for face_weights in quad.surfacic_weights:
        assert scimba.xp.abs(scimba.xp.sum(face_weights) - 1.0) < tol
