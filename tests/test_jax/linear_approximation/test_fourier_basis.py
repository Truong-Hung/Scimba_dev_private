"""Real Fourier modes of a periodic direction, and the uniform rule they need.

The toroidal factor of a (R, Z) x phi space: one cell spans the period, the
basis is global, the quadrature uniform (see notes/fourier_toroidal_plan.md).
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    fourier_mode_count,
    local_fourier_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

jax.config.update("jax_enable_x64", True)

TWO_PI = 2.0 * np.pi


def _phi_mesh(n_points: int) -> Mesh:
    """One cell over [0, 2 pi), the uniform rule of ``n_points`` points."""
    return Mesh(
        dim=1,
        n_cells=(1,),
        ref_quad=UnitSquareTensorized(dim=1, order=n_points, rule="uniform"),
        mapping=Mapping(
            [InvertibleFunction(lambda y: TWO_PI * y, lambda z: z / TWO_PI)]
        ),
    )


@pytest.mark.parametrize("m", [5, 8])
def test_the_uniform_rule_is_exact_below_its_point_count(m):
    """Every trigonometric polynomial of degree < M; degree M aliases."""
    rule = UnitSquareTensorized(dim=1, order=m, rule="uniform")
    y = np.asarray(rule.volumic_points)[:, 0]
    w = np.asarray(rule.volumic_weights)
    assert np.isclose(w.sum(), 1.0)
    for k in range(1, m):
        assert abs(np.sum(w * np.cos(TWO_PI * k * y))) < 1e-14
        assert abs(np.sum(w * np.sin(TWO_PI * k * y))) < 1e-14
    # midpoints: cos(2 pi M y_j) = cos(pi (2j + 1)) = -1, the alias of degree M
    assert np.isclose(np.sum(w * np.cos(TWO_PI * m * y)), -1.0)


def test_the_mode_count_follows_any_list():
    assert fourier_mode_count((0,)) == 1
    assert fourier_mode_count((0, 1, 2)) == 5
    assert fourier_mode_count((0, 2, 4)) == 5
    assert fourier_mode_count((1, 3)) == 4


@pytest.mark.parametrize("modes", [(0, 1, 2, 3), (0, 2, 4), (1, 3)])
def test_the_modes_are_orthogonal_under_the_mesh_rule(modes):
    """Gram matrix ``diag(2 pi, pi, pi, ...)`` with M > 2 max(n) points."""
    m = 2 * max(modes) + 1
    mesh = _phi_mesh(m)
    weights, points = mesh._local_weights_points(0)
    basis = AnalyticBasis(
        nb_basis=fourier_mode_count(modes),
        out_dim=1,
        mesh=mesh,
        local_basis=LocalBasis(local_fourier_basis, modes=modes, out_dim=1),
        basis_type="scalar",
    )
    values = scimba.vmap(lambda x: basis.local_basis(x, 0, mesh)[:, 0])(points)
    gram = np.asarray((values * weights[:, None]).T @ values)
    expected = np.diag(
        [TWO_PI if n == 0 else np.pi for n in modes for _ in range(1 if n == 0 else 2)]
    )
    np.testing.assert_allclose(gram, expected, atol=1e-12)


def test_the_derivatives_are_the_analytic_ones():
    """``d/dphi`` through the autodiff: ``-n sin``, ``n cos``."""
    modes = (0, 1, 3)
    phi = 0.7

    def values(x):
        return local_fourier_basis(x, 0, None, modes=modes, out_dim=1)[:, 0]

    jac = np.asarray(scimba.jacfwd(values)(scimba.xp.asarray([phi])))[:, 0]
    expected = [
        0.0,
        -np.sin(phi),
        np.cos(phi),
        -3 * np.sin(3 * phi),
        3 * np.cos(3 * phi),
    ]
    np.testing.assert_allclose(jac, expected, atol=1e-14)


def test_the_values_are_repeated_per_unknown():
    out = local_fourier_basis(
        scimba.xp.asarray([0.3]), 0, None, modes=(0, 2), out_dim=3
    )
    assert out.shape == (3, 3)
    np.testing.assert_allclose(np.asarray(out[:, 0]), np.asarray(out[:, 2]))
