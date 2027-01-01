"""Field patch mappings: a field of a tensor-product space as a patch map (S1)."""

import numpy as np
import pytest

import scimba
from scimba_jax.mapping.bsplines import BSplineSurface, open_knots
from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace
from scimba_jax.mapping.quad_mappings import SplinePatchMapping

xp = scimba.xp
_RNG = np.random.default_rng(0)
_POINTS = _RNG.random((40, 2))

#: (kind, degree, cells): the polynomial degree per direction is 3 everywhere
#: (HB order 1 is cubic).
_KINDS = [
    ("bspline", 3, 2),
    ("hermite_bezier", 1, 2),
    ("lagrange", 3, 2),
    ("bernstein", 3, 2),
]


def _cubic_map(y):
    """A polynomial map of degree 3 per direction (bi-cubic terms included)."""
    u, v = y[..., 0], y[..., 1]
    return np.stack(
        [
            1.0 + u + 0.3 * u**3 * v**2 - 0.2 * v**3,
            -0.5 + 2.0 * v + 0.4 * u**2 * v**3 + 0.1 * u * v,
        ],
        axis=-1,
    )


def _fitted(kind, degree, cells, target):
    """Coefficients of ``target`` in the space, by least squares on a dense grid."""
    space = FieldSpace.uniform(kind, (degree, degree), (cells, cells))
    s = np.linspace(0.0, 1.0, 4 * cells * 3 + 1)
    grid = np.stack([g.reshape(-1) for g in np.meshgrid(s, s, indexing="ij")], 1)
    basis = space.basis_matrix(grid)
    coefficients = np.linalg.lstsq(basis, target(grid), rcond=None)[0]
    return FieldPatchMapping(space, coefficients)


@pytest.mark.parametrize("kind, degree, cells", _KINDS[1:])
def test_a_polynomial_map_of_the_degree_is_reproduced(kind, degree, cells):
    mapping = _fitted(kind, degree, cells, _cubic_map)
    got = np.asarray(scimba.vmap(mapping.forward)(xp.asarray(_POINTS)))
    assert np.abs(got - _cubic_map(_POINTS)).max() < 1e-13


@pytest.mark.parametrize("kind, degree, cells", [_KINDS[3]])
def test_the_jets_are_the_derivatives_of_the_forward(kind, degree, cells):
    """``jets`` against nested forward mode, second derivatives included."""
    mapping = _fitted(kind, degree, cells, _cubic_map)
    y = xp.asarray(_POINTS[:7])
    jets = np.asarray(mapping.jets(y, 2))
    jac = np.asarray(scimba.vmap(scimba.jacfwd(mapping.forward))(y))
    hess = np.asarray(scimba.vmap(scimba.jacfwd(scimba.jacfwd(mapping.forward)))(y))
    assert (
        np.abs(jets[0, 0] - np.asarray(scimba.vmap(mapping.forward)(y))).max() < 1e-14
    )
    assert np.abs(jets[1, 0] - jac[..., 0]).max() < 1e-12
    assert np.abs(jets[0, 1] - jac[..., 1]).max() < 1e-12
    assert np.abs(jets[1, 1] - hess[..., 0, 1]).max() < 1e-11
    assert np.abs(jets[2, 0] - hess[..., 0, 0]).max() < 1e-11


def _surface():
    """A cubic annulus quarter with an interior knot in each direction."""
    knots = open_knots(2, 3)
    r = np.linspace(1.0, 2.0, 5)
    a = np.linspace(0.0, 0.5 * np.pi, 5)
    rr, aa = np.meshgrid(r, a, indexing="ij")
    points = np.stack([rr * np.cos(aa), rr * np.sin(aa)], -1)
    return BSplineSurface(points, knots, knots, degrees=3)


@pytest.mark.parametrize("box", [(0.0, 1.0, 0.0, 1.0), (0.2, 0.9, 0.5, 1.0)])
def test_a_bspline_field_is_the_spline_patch(box):
    """``FieldPatchMapping(bspline)`` is ``SplinePatchMapping`` (exact insertion)."""
    surface = _surface()
    field = FieldPatchMapping.from_bspline_surface(surface, box)
    patch = SplinePatchMapping(surface, box)
    y = xp.asarray(_POINTS)
    a = np.asarray(scimba.vmap(field.forward)(y))
    b = np.asarray(scimba.vmap(patch.forward)(y))
    # Measured 4.4e-16 on the sub-box (rounding of the knot insertion).
    assert np.abs(a - b).max() < 2e-15


def _annulus_sector_field(kind="hermite_bezier", degree=1, cells=2):
    def target(y):
        r, t = 1.0 + y[..., 0], 0.5 * np.pi * y[..., 1]
        return np.stack([r * np.cos(t), r * np.sin(t)], -1)

    return _fitted(kind, degree, cells, target)


def test_the_inverse_round_trips_on_a_patch_turning_nearly_a_full_loop():
    """An annulus sector of 340 degrees (cubic B-splines, 2 x 12 cells): its
    corners' bilinear inverse is no seed (measured 0.92 off in the reference
    square after Newton); the grid seed gives 1e-14."""

    def target(y):
        r, t = 1.0 + 0.3 * y[..., 0], 0.1 + (340.0 / 180.0) * np.pi * y[..., 1]
        return np.stack([r * np.cos(t), r * np.sin(t)], -1)

    space = FieldSpace.uniform("bspline", (3, 3), (2, 12))
    s = np.linspace(0.0, 1.0, 97)
    grid = np.stack([g.reshape(-1) for g in np.meshgrid(s, s, indexing="ij")], 1)
    coefficients = np.linalg.lstsq(space.basis_matrix(grid), target(grid), rcond=None)
    field = FieldPatchMapping(space, coefficients[0])
    y = xp.asarray(0.02 + 0.96 * _POINTS)
    x = scimba.vmap(field.forward)(y)
    back = np.asarray(scimba.vmap(field.inverse)(x))
    assert np.abs(back - np.asarray(y)).max() < 1e-12


def test_two_fields_of_one_space_share_a_treedef():
    """Coefficients (and breaks) are children: one compilation per space structure."""
    a = _annulus_sector_field()
    b = FieldPatchMapping(a.space, 2.0 * a.coefficients)
    structure = scimba.tree_util.tree_structure
    assert structure(a) == structure(b)
    assert len(scimba.tree_util.tree_leaves(a)) >= 2
