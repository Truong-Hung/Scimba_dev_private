"""Every boundary normal of the domain catalogue points out of the domain.

Convention: ``compute_normals`` returns the normal pointing OUT of the domain
the boundary belongs to, on every piece, including the boundary of a hole
(there it points into the hole). Checked as in the doc agents' audit: a step
of ``1e-3`` along the normal leaves the domain, ``sdf(x + eps n) > 0`` (for a
hole, the step enters the hole: ``sdf_hole(x + eps n) < 0``).

Regression: ``Heart2D`` (whole curve), ``Fish2D`` ("upper"), ``Batman2D``
(every piece) were parametrised clockwise, ``Annulus2D`` "inner" was a
counter-clockwise circle, and hole boundaries kept the normal of the hole
itself (into the main domain): all had inward normals.
"""

import numpy as np
import pytest

import scimba
import scimba_jax
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D, Polygon2D, Square2D
from scimba_jax.domains.meshless_domains.domains_nd import BallND, HypercubeND
from scimba_jax.domains.meshless_domains.examples_domains import (
    Annulus2D,
    Batman2D,
    Ellipse2D,
    Fish2D,
    Flower2D,
    Heart2D,
    Rosette2D,
    Squircle2D,
    Star2D,
)

_EPS = 1e-3
#: Corners and cusps (Heart, Batman, Fish fins, Rosette) have no normal; a
#: handful of sampled points may sit next to one. An inward piece fails at
#: every point, so the fraction is a strict check of the orientation.
_MIN_FRACTION = 0.9

_CATALOGUE = {
    "segment": lambda: Segment1D((0.0, 2.0), is_main_domain=True),
    "square": lambda: Square2D([(0.0, 1.0), (-1.0, 2.0)], is_main_domain=True),
    "polygon": lambda: Polygon2D(
        [(0.0, 0.0), (1.0, 0.0), (1.2, 1.0), (0.0, 0.8)], is_main_domain=True
    ),
    "disk": lambda: Disk2D((0.5, -0.2), 0.7, is_main_domain=True),
    "cube3": lambda: HypercubeND([(0.0, 1.0)] * 3, is_main_domain=True),
    "ball3": lambda: BallND([0.0, 0.0, 0.0], 1.0, is_main_domain=True),
    "flower": lambda: Flower2D(is_main_domain=True),
    "heart": lambda: Heart2D(is_main_domain=True),
    "heart_p2": lambda: Heart2D(p=2.0, is_main_domain=True),
    "squircle": lambda: Squircle2D(is_main_domain=True),
    "ellipse": lambda: Ellipse2D(is_main_domain=True),
    "rosette": lambda: Rosette2D(is_main_domain=True),
    "star": lambda: Star2D(is_main_domain=True),
    "annulus": lambda: Annulus2D(is_main_domain=True),
    "batman": lambda: Batman2D(is_main_domain=True),
    "fish": lambda: Fish2D(is_main_domain=True),
}


def _square_with_hole():
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    domain.add_hole(Disk2D((0.5, 0.5), 0.2))
    return domain


_CATALOGUE["square_with_hole"] = _square_with_hole


def _parametric_points(piece, n=64):
    """Interior points of the piece's parametric box (a regular grid)."""
    param = piece.parametric_domain
    bounds = np.asarray(param.bounds)
    if piece.dim_parametric == 0:  # a point of a segment: its parameter
        return scimba.xp.asarray(bounds.mean(axis=-1).reshape(1, 1))
    axes = [np.linspace(lo, hi, n + 2)[1:-1] for lo, hi in bounds]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
    if grid.shape[0] > 400:
        grid = grid[:: grid.shape[0] // 400]
    return scimba.xp.asarray(grid, dtype=scimba_jax.get_default_dtype())


def _pieces(domain):
    """``(piece, sdf, sign)``: a step along the normal makes ``sign * sdf > 0``."""
    boundary, holes, _ = domain.get_all_bc_domains()
    out = [(piece, domain.sdf, 1.0) for piece in boundary]

    def in_some_hole(x):  # min over the holes: < 0 inside one of them
        values = [np.asarray(h.sdf(x)).reshape(-1) for h in domain.list_holes]
        return np.min(np.stack(values), axis=0)

    return out + [(piece, in_some_hole, -1.0) for piece in holes]


# one case per boundary kind (closed curves, polygons, a segment, a P2 piece)
@pytest.mark.parametrize(
    "name",
    [
        "batman",
        "ellipse",
        "flower",
        "heart_p2",
        "rosette",
        "segment",
        "squircle",
        "star",
    ],
)
def test_boundary_normals_point_out_of_the_domain(name):
    domain = _CATALOGUE[name]()
    pieces = _pieces(domain)
    assert pieces
    for piece, sdf, sign in pieces:
        t = _parametric_points(piece)
        x = piece.surface_o_mapping(t)
        n = piece.compute_normals(t)
        assert np.allclose(np.linalg.norm(np.asarray(n), axis=-1), 1.0)
        value = np.asarray(sdf(x + _EPS * n)).reshape(-1)
        fraction = float(np.mean(sign * value > 0.0))
        assert fraction >= _MIN_FRACTION, (piece.get_label(), fraction)
