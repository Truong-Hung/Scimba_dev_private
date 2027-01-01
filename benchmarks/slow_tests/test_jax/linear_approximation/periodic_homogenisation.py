"""Slow runs moved from tests/test_jax/linear_approximation/test_periodic_homogenisation.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_jax.linear_approximation.test_periodic_homogenisation import (
    POISSON,
    YOUNG,
    _grid,
    homogenise,
)

from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    isotropic_mandel_stiffness,
)

try:
    import gmsh  # noqa: F401

    from scimba_jax.linear_approximation.meshes import gmsh_shapes

    HAVE_GMSH = True
except ImportError:
    HAVE_GMSH = False


@pytest.mark.parametrize("warp", [0.0, 0.03])
def bench_homogeneous_cell_returns_the_material(warp):
    """No void: the fluctuation vanishes and ``C_hom = C`` to round-off."""
    mesh = _grid((2, 2, 2), warp=warp)
    stiffness, _ = homogenise(mesh)
    solid = float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())
    assert solid == pytest.approx(1.0, abs=1e-12)
    exact = isotropic_mandel_stiffness(3, YOUNG, POISSON)
    np.testing.assert_allclose(stiffness, exact, atol=1e-9)


def bench_cell_with_a_void_layer_is_a_free_slab():
    """A solid slab of fraction ``f`` stacked with void along z.

    In plane (strain in x, y; z free) ``C11 = f (M - l^2 / M)``, ``C12 = f (l -
    l^2 / M)``, ``M = l + 2 mu``, and the in-plane shear is ``2 f mu`` in
    Mandel; every entry that loads z is zero. Q1 holds these fields exactly.
    """
    mesh = _grid((2, 2, 4), layers=3)
    stiffness, _ = homogenise(mesh)
    fraction = 0.75
    solid = float(np.asarray(mesh.evaluate_mesh_weights_points()[0]).sum())
    assert solid == pytest.approx(fraction)
    lam = YOUNG * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    mu = YOUNG / (2 * (1 + POISSON))
    m = lam + 2 * mu
    exact = np.zeros((6, 6))
    exact[0, 0] = exact[1, 1] = fraction * (m - lam**2 / m)
    exact[0, 1] = exact[1, 0] = fraction * (lam - lam**2 / m)
    exact[3, 3] = fraction * 2 * mu
    np.testing.assert_allclose(stiffness, exact, atol=1e-8)
    np.testing.assert_allclose(stiffness, stiffness.T, atol=1e-12)


@pytest.mark.skipif(not HAVE_GMSH, reason="needs the optional gmsh")
def bench_octet_truss_mesh_is_an_all_hex_periodic_cell():
    """Hexahedra only, the six faces named, each node of x = 0 has its twin at x = 1."""
    mesh = gmsh_shapes.gmsh_hex_octet_truss(0.1, 1.0, 0.3)
    assert mesh.dim == 3 and mesh.cells.shape[1] == 8
    assert sorted(mesh.face_groups) == [
        f"{a}{e}" for a in "xyz" for e in ("max", "min")
    ]
    nodes = mesh.nodes
    for axis, letter in enumerate("xyz"):
        low = np.unique(mesh.face_groups[f"{letter}min"])
        high = np.unique(mesh.face_groups[f"{letter}max"])
        assert len(low) == len(high)
        moved = nodes[high].copy()
        moved[:, axis] -= 1.0
        # Every translated node of x = 1 is a node of x = 0, and conversely.
        gap = cKDTree(nodes[low]).query(moved)[0]
        assert gap.max() < 1e-5
        assert cKDTree(moved).query(nodes[low])[0].max() < 1e-5
    # Solid fraction of the struts of radius 0.1 (the two-radius cell, 0.247, is the
    # benchmark's: its mesh takes 8 s alone).
    quad = UnitSquareTensorized(dim=3, order=2)
    unstructured = mesh.unstructured_mesh(quad)
    volume = float(np.asarray(unstructured.evaluate_mesh_weights_points()[0]).sum())
    assert 0.3 < volume < 0.6
