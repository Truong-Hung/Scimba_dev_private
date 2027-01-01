"""A per-axis product rule: Gauss on the section, uniform on a periodic angle."""

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import (
    ProductQuad,
    UnitSquareTensorized,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

jax.config.update("jax_enable_x64", True)

TWO_PI = 2.0 * np.pi


def test_two_equal_gauss_rules_give_the_isotropic_rule():
    """Same points, weights and faces as ``UnitSquareTensorized(3)``."""
    product = ProductQuad(
        UnitSquareTensorized(dim=2, order=3), UnitSquareTensorized(dim=1, order=3)
    )
    reference = UnitSquareTensorized(dim=3, order=3)
    for name in (
        "volumic_points",
        "volumic_weights",
        "surfacic_points",
        "surfacic_weights",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(product, name)), np.asarray(getattr(reference, name))
        )


def test_a_uniform_factor_integrates_its_modes_exactly():
    """``x^4 (1 + cos(6 pi phi))``: Gauss 3 on x (degree 5), 4 uniform points."""
    quad = ProductQuad(
        UnitSquareTensorized(dim=1, order=3),
        UnitSquareTensorized(dim=1, order=4, rule="uniform"),
    )
    p = np.asarray(quad.volumic_points)
    w = np.asarray(quad.volumic_weights)
    value = np.sum(w * p[:, 0] ** 4 * (1.0 + np.cos(TWO_PI * 3 * p[:, 1])))
    assert np.isclose(value, 0.2, atol=1e-14)


def test_faces_have_unit_area_and_are_padded_with_zero_weights():
    quad = ProductQuad(
        UnitSquareTensorized(dim=2, order=2),
        UnitSquareTensorized(dim=1, order=5, rule="uniform"),
    )
    weights = np.asarray(quad.surfacic_weights)
    points = np.asarray(quad.surfacic_points)
    assert weights.shape[0] == 6 and points.shape[:2] == weights.shape
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    # section faces: 2 x 5 points; phi faces: 2 x 2 = 4 points, padded to 10
    assert np.count_nonzero(weights[0]) == 10
    assert np.count_nonzero(weights[4]) == 4
    # each face sits at its fixed coordinate
    for axis in range(3):
        live = weights[2 * axis] > 0
        assert np.allclose(points[2 * axis][live, axis], 0.0)
        assert np.allclose(points[2 * axis + 1][weights[2 * axis + 1] > 0, axis], 1.0)


def test_a_section_times_a_periodic_cell():
    """Volume ``2 pi`` and ``int R cos(phi)^2 = pi * 1.5`` on ``[1, 2] x [0, 1]``."""
    section = Mesh(
        dim=2,
        n_cells=(3, 2),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping(
            [
                InvertibleFunction(
                    lambda y: y + scimba.xp.asarray([1.0, 0.0]),
                    lambda z: z - scimba.xp.asarray([1.0, 0.0]),
                )
            ]
        ),
    )
    angle = Mesh(
        dim=1,
        n_cells=(1,),
        ref_quad=UnitSquareTensorized(dim=1, order=5, rule="uniform"),
        mapping=Mapping(
            [InvertibleFunction(lambda y: TWO_PI * y, lambda z: z / TWO_PI)]
        ),
    )
    mesh = tensor_mesh(section, angle)
    assert isinstance(mesh.ref_quad, ProductQuad)
    volume, moment = 0.0, 0.0
    for cell in range(6):
        weights, points = mesh._local_weights_points(cell)
        weights, points = np.asarray(weights), np.asarray(points)
        volume += weights.sum()
        moment += np.sum(weights * points[:, 0] * np.cos(points[:, 2]) ** 2)
    assert np.isclose(volume, TWO_PI)
    assert np.isclose(moment, np.pi * 1.5)
