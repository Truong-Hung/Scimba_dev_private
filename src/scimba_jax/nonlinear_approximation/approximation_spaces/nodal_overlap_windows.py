"""Nodal overlap windows of the Fuse-PINN / FEM-NN formulation.

One window per mesh vertex, from Appendix A.3.2 of Pamela et al.,
"Fuse-PINN: Combining Finite Element Methods and Physics-Informed Neural
Networks" (arXiv:2611.18409): the weights are built from the element
geometry (barycentric and median distances through a flat smooth step) so
the blended field and its derivatives are continuous across element edges.
The windows plug into
:class:`~scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces.FiniteBasisApproximationSpace`
as the ``window_function``, with one small network per grid node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (  # noqa: E501
    NormalizedWindows,
)

EPS_STEP = 1.0e-12


@dataclass(frozen=True)
class OverlapParams:
    """Weight-function control parameters (paper Table 2)."""

    sigma: float = 103.0 / 100.0
    lam: float = 20.0 / 100.0
    delta1: float = 20.0 / 100.0
    delta2: float = 20.0 / 100.0
    delta3: float = 20.0 / 100.0
    sigma3: float = 20.0 / 100.0


def _flat_bump(s: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``exp(-1/s)`` for ``s > eps``, exactly 0 below (C-infty at the switch)."""
    return scimba.xp.where(
        s > EPS_STEP, scimba.xp.exp(-1.0 / scimba.xp.maximum(s, EPS_STEP)), 0.0
    )


def flat_step(
    d: scimba.xp.ndarray,
    position: scimba.xp.ndarray,
    width: scimba.xp.ndarray,
) -> scimba.xp.ndarray:
    """C-infty step in [0, 1], exactly 0/1 outside the transition."""
    dn = (d - (position - width)) / (2.0 * width)
    e1 = _flat_bump(dn + EPS_STEP)
    e2 = _flat_bump(1.0 - dn + EPS_STEP)
    return e1 / (e1 + e2)


def barycentric_coordinates(
    point: scimba.xp.ndarray, corners: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Barycentric coordinates ``(r, s, t)`` of ``point`` in the triangle."""
    v1 = corners[1] - corners[0]
    v2 = corners[2] - corners[0]
    det = v1[0] * v2[1] - v1[1] * v2[0]
    local = point - corners[0]
    b1 = (local[0] * v2[1] - local[1] * v2[0]) / det
    b2 = (v1[0] * local[1] - v1[1] * local[0]) / det
    return scimba.xp.array([1.0 - b1 - b2, b1, b2])


def corner_weight(
    point: scimba.xp.ndarray,
    corners: scimba.xp.ndarray,
    barycentric: scimba.xp.ndarray,
    params: OverlapParams,
) -> scimba.xp.ndarray:
    """Un-normalised overlap weight of corner 0 (paper Eq 29)."""
    c1, c2, c3 = corners[0], corners[1], corners[2]
    r, s, t = barycentric[0], barycentric[1], barycentric[2]

    x_l = (c1 + c2) / 2.0
    x_r = (c1 + c3) / 2.0
    m_l = (1.0 - t) * x_l + t * c3
    m_r = (1.0 - s) * x_r + s * c2

    d1_l = scimba.xp.linalg.norm(c1 - x_l)
    d2_l = scimba.xp.linalg.norm(c1 - m_l)
    d1_r = scimba.xp.linalg.norm(c1 - x_r)
    d2_r = scimba.xp.linalg.norm(c1 - m_r)

    # Eqs 33-36; the factor 3 is the barycentre.
    t1 = flat_step(t, (1.0 - r) / 2.0, params.delta1)
    t2 = flat_step(t, (1.0 - r) / 2.0, params.delta2)
    t_l = flat_step(3.0 * t, params.sigma3, params.delta3)
    t_r = flat_step(3.0 * s, params.sigma3, params.delta3)

    d_l = d1_l + t_l * (d2_l - d1_l)
    d_r = d1_r + t_r * (d2_r - d1_r)
    d_ref = d_l + t1 * (d_r - d_l)

    width_l = params.lam * d1_l
    width_r = params.lam * d1_r
    width = width_l + t2 * (width_r - width_l)

    dist = scimba.xp.linalg.norm(point - c1)
    return 1.0 - flat_step(dist, params.sigma * d_ref, width)


def _cyclic(index: int) -> scimba.xp.ndarray:
    """A corner, then its two neighbours in the triangle's cyclic order."""
    return scimba.xp.asarray([index, (index + 1) % 3, (index + 2) % 3])


def overlap_corner_weights(
    point: scimba.xp.ndarray,
    corners: scimba.xp.ndarray,
    params: OverlapParams | None = None,
) -> scimba.xp.ndarray:
    """The three normalized overlap weights of a triangle (paper Eq 13)."""
    params = OverlapParams() if params is None else params
    barycentric = barycentric_coordinates(point, corners)
    raw = scimba.xp.array(
        [
            corner_weight(point, corners[_cyclic(m)], barycentric[_cyclic(m)], params)
            for m in range(3)
        ]
    )
    return raw / scimba.xp.sum(raw)


def make_unit_square_overlap_windows(
    bounds: tuple[tuple[float, float], ...] = ((0.0, 1.0), (0.0, 1.0)),
    n_cells: tuple[int, ...] = (4, 4),
    params: OverlapParams | None = None,
):
    """Nodal windows on a regular unit-square triangulation, one per lattice vertex."""
    params = OverlapParams() if params is None else params
    nx, ny = int(n_cells[0]), int(n_cells[1])
    (x_lo, x_hi), (y_lo, y_hi) = bounds
    hx, hy = (x_hi - x_lo) / nx, (y_hi - y_lo) / ny
    n_nodes = (nx + 1) * (ny + 1)

    # static geometry, host-side; becomes a constant once traced
    lattice = np.empty((nx + 1, ny + 1, 2))
    lattice[..., 0] = np.linspace(x_lo, x_hi, nx + 1)[:, None]
    lattice[..., 1] = np.linspace(y_lo, y_hi, ny + 1)[None, :]
    lattice_flat = scimba.xp.asarray(lattice.reshape(n_nodes, 2))

    def node(a: int, b: int) -> int:
        """The row-major global index of lattice vertex ``(a, b)``."""
        return a * (ny + 1) + b

    def raw_windows(x: scimba.xp.ndarray) -> list:
        """The dense per-node window list at ``x``; exactly three are nonzero."""
        cell_x = scimba.xp.clip(
            scimba.xp.floor((x[0] - x_lo) / hx).astype(scimba.xp.int32), 0, nx - 1
        )
        cell_y = scimba.xp.clip(
            scimba.xp.floor((x[1] - y_lo) / hy).astype(scimba.xp.int32), 0, ny - 1
        )
        u = (x[0] - x_lo) / hx - cell_x
        v = (x[1] - y_lo) / hy - cell_y

        # The main diagonal (u = v) splits the cell; the weights agree on it.
        above = v > u
        v00 = node(cell_x, cell_y)
        v10 = node(cell_x + 1, cell_y)
        v01 = node(cell_x, cell_y + 1)
        v11 = node(cell_x + 1, cell_y + 1)
        ids = scimba.xp.where(
            above,
            scimba.xp.array([v00, v01, v11]),
            scimba.xp.array([v00, v10, v11]),
        )
        corners = scimba.xp.take(lattice_flat, ids, axis=0)
        weights = overlap_corner_weights(x, corners, params)

        dense = scimba.at(scimba.xp.zeros(n_nodes))[ids].set(weights)
        return [dense[j] for j in range(n_nodes)]

    return NormalizedWindows(raw_windows), n_nodes
