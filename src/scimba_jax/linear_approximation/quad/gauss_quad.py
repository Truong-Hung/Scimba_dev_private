"""Tensor-product quadrature rules (volumic and surfacic) on ``[0, 1]^d``."""

import functools

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss

import scimba
from scimba_jax.linear_approximation.quad.abstractquad import (
    UnitSquareQuad,
    constant_table,
)
from scimba_jax.utils.scimba_pytree import KeyEquality


@functools.lru_cache(maxsize=64)
def gauss_lobatto(n: int):
    """The ``n``-point Gauss-Lobatto rule on ``[-1, 1]``, endpoints included.

    Interior nodes are the roots of ``P'_{n-1}``, weights
    ``w_i = 2 / (n (n-1) P_{n-1}(x_i)^2)``.

    Args:
        n: Number of points, at least 2.

    Returns:
        ``(points, weights)`` on ``[-1, 1]``, ascending, as numpy arrays.

    Raises:
        ValueError: If ``n < 2`` (a Lobatto rule holds both endpoints).
    """
    if n < 2:
        raise ValueError(
            f"a Gauss-Lobatto rule needs both endpoints, so n >= 2, got {n}"
        )
    if n == 2:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    raw = np.asarray(Legendre.basis(n - 1).deriv().roots())
    if raw.size and np.max(np.abs(raw.imag)) > 1e-10:
        raise ValueError(f"the Gauss-Lobatto nodes of order {n} are not real: {raw}")
    interior = np.sort(np.asarray(raw.real, dtype=np.float64))
    points = np.concatenate(([-1.0], interior, [1.0]))
    values = np.asarray(Legendre.basis(n - 1)(points), dtype=np.float64)
    weights = 2.0 / (n * (n - 1) * values**2)
    return points, weights


@functools.lru_cache(maxsize=64)
def _tensorized_quad_arrays(
    dim: int, order: int, rule: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All quadrature arrays for (dim, order, rule), cached (numpy, no tracer)."""
    if rule == "gauss":
        pts, wts = leggauss(order)  # on [-1, 1]
        pts = 0.5 * (pts + 1.0)  # map to [0, 1]
        wts = 0.5 * wts
    elif rule == "lobatto":
        pts, wts = gauss_lobatto(order)
        pts = 0.5 * (pts + 1.0)
        wts = 0.5 * wts
    elif rule == "uniform":
        # Midpoints of M equal parts: on a period, exact for every
        # trigonometric polynomial of degree < M (no point at the junction).
        pts = (np.arange(order) + 0.5) / order
        wts = np.full(order, 1.0 / order)
    elif rule == "chebyshev":
        k = np.arange(order)
        pts = np.cos((2 * k + 1) * np.pi / (2 * order))[::-1]  # ascending
        wts = np.full_like(pts, np.pi / order)
        pts = 0.5 * (pts + 1.0)
        wts = 0.5 * wts
    else:
        raise ValueError(f"Unknown quadrature rule: {rule}")

    # Volumic tensor product (C order: first axis slowest, like itertools.product)
    grids = np.meshgrid(*([pts] * dim), indexing="ij")
    volumic_points = np.stack([g.reshape(-1) for g in grids], axis=-1)
    weight_grids = np.meshgrid(*([wts] * dim), indexing="ij")
    volumic_weights = np.prod(np.stack(weight_grids, axis=-1), axis=-1).reshape(-1)

    # Surfacic: for each axis, tensorized quadrature in the (d-1) tangent
    # directions, two faces (fixed coordinate 0 and 1) per axis.
    points_faces = []
    weights_faces = []
    for dim_idx in range(dim):
        tangential_dims = [i for i in range(dim) if i != dim_idx]
        if dim == 1:
            tang_pts = np.zeros((1, 0))
            tang_wts = np.ones((1,))
        else:
            tgrids = np.meshgrid(*([pts] * (dim - 1)), indexing="ij")
            tang_pts = np.stack([g.reshape(-1) for g in tgrids], axis=-1)
            twgrids = np.meshgrid(*([wts] * (dim - 1)), indexing="ij")
            tang_wts = np.prod(np.stack(twgrids, axis=-1), axis=-1).reshape(-1)

        for fixed_val in (0.0, 1.0):
            face_points = np.zeros((tang_pts.shape[0], dim))
            for j, dim_t in enumerate(tangential_dims):
                face_points[:, dim_t] = tang_pts[:, j]
            face_points[:, dim_idx] = fixed_val
            points_faces.append(face_points)
            weights_faces.append(tang_wts)

    return (
        pts,
        wts,
        volumic_points,
        volumic_weights,
        np.array(points_faces),
        np.array(weights_faces),
    )


class UnitSquareTensorized(KeyEquality, UnitSquareQuad):
    """Tensorized quadrature rules on the d-dimensional unit square [0, 1]^d.

    Arrays are cached per ``(dim, order, rule)``, and instances compare and hash
    equal on that key.

    Args:
        dim: The spatial dimension of the unit square.
        order: The number of quadrature points per dimension. Defaults to 2.
        rule: The 1D rule, ``"gauss"`` (default), ``"lobatto"``, ``"chebyshev"`` or
            ``"uniform"`` (midpoints, for a periodic direction: exact for the
            trigonometric polynomials of degree < ``order`` over the period).

    Attributes:
        dim (int): The spatial dimension.
        order (int): The number of points in each 1D direction.
        points_1d (scimba.Array): 1D quadrature points mapped to [0, 1].
        weights_1d (scimba.Array): 1D quadrature weights mapped to [0, 1].
        volumic_points (scimba.Array): Coordinates of the volumic quadrature
            points in [0, 1]^dim.
        volumic_weights (scimba.Array): Weights of the volumic quadrature points.
        surfacic_points (scimba.Array): Quadrature points for each face, shape
            (2*dim, order^(d-1), dim).
        surfacic_weights (scimba.Array): Quadrature weights for each face, shape
            (2*dim, order^(d-1)).
    """

    def __init__(self, dim: int, order: int = 2, rule: str = "gauss") -> None:
        super().__init__(dim, n_points=order)

        self.dim = dim
        self.order = order
        self.rule = rule
        (
            points_1d,
            weights_1d,
            volumic_points,
            volumic_weights,
            surfacic_points,
            surfacic_weights,
        ) = _tensorized_quad_arrays(dim, order, rule)
        self.points_1d = constant_table(points_1d)
        self.weights_1d = constant_table(weights_1d)
        self.volumic_points = constant_table(volumic_points)
        self.volumic_weights = constant_table(volumic_weights)
        self.surfacic_points = constant_table(surfacic_points)
        self.surfacic_weights = constant_table(surfacic_weights)

    # Value equality: the quadrature sits in the mesh's aux_data.
    def _eq_key(self):
        return (type(self), self.dim, self.order, self.rule)

    def _make_ref_volumic_quad(self):
        """Generate volumic quadrature points and weights on [0, 1]^d."""
        _, _, volumic_points, volumic_weights, _, _ = _tensorized_quad_arrays(
            self.dim, self.order, self.rule
        )
        return scimba.xp.asarray(volumic_points), scimba.xp.asarray(volumic_weights)

    def _make_ref_surfacic_quad(self):
        """Generate surfacic quadrature points and weights on every face of [0, 1]^d."""
        _, _, _, _, surfacic_points, surfacic_weights = _tensorized_quad_arrays(
            self.dim, self.order, self.rule
        )
        return scimba.xp.asarray(surfacic_points), scimba.xp.asarray(surfacic_weights)


class ProductQuad(KeyEquality, UnitSquareQuad):
    """The product of two reference rules, each on its own axes of ``[0, 1]^d``.

    Volumes: every pair of points, the first rule's axes first (slowest), the
    weights multiplied. Faces, in the axis order of ``[0, 1]^d``: the first
    rule's faces times the second's volume points, then the first's volume
    points times the second's faces. Faces of different sizes are padded to
    the largest with zero weights (repeating a point), so the face arrays stay
    rectangular. Equal by value on the two factors.

    Args:
        quad_a: The rule of the first axes.
        quad_b: The rule of the last axes.

    Attributes:
        quad_a: The first rule.
        quad_b: The second rule.
        order: The larger of the two orders.
    """

    def __init__(self, quad_a: UnitSquareQuad, quad_b: UnitSquareQuad) -> None:
        dim = quad_a.dim + quad_b.dim
        volumic_points, volumic_weights, surfacic_points, surfacic_weights = (
            _product_arrays(quad_a, quad_b)
        )
        super().__init__(dim, n_points=int(volumic_weights.shape[0]))
        self.quad_a = quad_a
        self.quad_b = quad_b
        self.order = max(int(quad_a.order), int(quad_b.order))
        self.volumic_points = constant_table(volumic_points)
        self.volumic_weights = constant_table(volumic_weights)
        self.surfacic_points = constant_table(surfacic_points)
        self.surfacic_weights = constant_table(surfacic_weights)

    def _eq_key(self):
        return (type(self), self.quad_a, self.quad_b)

    def _make_ref_volumic_quad(self):
        """Volume points and weights of the product on [0, 1]^d."""
        return self.volumic_points, self.volumic_weights

    def _make_ref_surfacic_quad(self):
        """Face points and weights of the product on every face of [0, 1]^d."""
        return self.surfacic_points, self.surfacic_weights


def _product_arrays(quad_a: UnitSquareQuad, quad_b: UnitSquareQuad) -> tuple:
    """``(volumic_points, volumic_weights, surfacic_points, surfacic_weights)``."""
    pa, wa = (np.asarray(x) for x in (quad_a.volumic_points, quad_a.volumic_weights))
    pb, wb = (np.asarray(x) for x in (quad_b.volumic_points, quad_b.volumic_weights))
    fa_p, fa_w = (
        np.asarray(x) for x in (quad_a.surfacic_points, quad_a.surfacic_weights)
    )
    fb_p, fb_w = (
        np.asarray(x) for x in (quad_b.surfacic_points, quad_b.surfacic_weights)
    )

    def pair(points_a, weights_a, points_b, weights_b):
        points = np.concatenate(
            [
                np.repeat(points_a, points_b.shape[0], axis=0),
                np.tile(points_b, (points_a.shape[0], 1)),
            ],
            axis=1,
        )
        return points, np.outer(weights_a, weights_b).reshape(-1)

    volumic_points, volumic_weights = pair(pa, wa, pb, wb)
    faces = [pair(fa_p[f], fa_w[f], pb, wb) for f in range(fa_p.shape[0])]
    faces += [pair(pa, wa, fb_p[f], fb_w[f]) for f in range(fb_p.shape[0])]
    width = max(points.shape[0] for points, _ in faces)
    surfacic_points = np.stack(
        [
            np.concatenate([p, np.repeat(p[:1], width - p.shape[0], axis=0)])
            for p, _ in faces
        ]
    )
    surfacic_weights = np.stack(
        [np.concatenate([w, np.zeros(width - w.shape[0])]) for _, w in faces]
    )
    return volumic_points, volumic_weights, surfacic_points, surfacic_weights


def composite_rule(
    dim: int, order: int, n_sub: int, rule: str = "gauss"
) -> tuple[np.ndarray, np.ndarray]:
    """A tensor rule repeated on ``n_sub ** dim`` equal sub-cells of ``[0, 1]^d``.

    Args:
        dim: the dimension.
        order: the points per direction of the base rule (as
            :class:`UnitSquareTensorized`).
        n_sub: the sub-cells per direction.
        rule: ``"gauss"`` or ``"lobatto"``.

    Returns:
        ``(points, weights)``, ``(n_sub^d n_q, dim)`` and ``(n_sub^d n_q,)``,
        weights summing to 1.
    """
    base = UnitSquareTensorized(dim=dim, order=order, rule=rule)
    points = np.asarray(base.volumic_points)
    weights = np.asarray(base.volumic_weights)
    corners = np.stack(
        np.meshgrid(*[np.arange(n_sub)] * dim, indexing="ij"), axis=-1
    ).reshape(-1, dim)
    all_points = (corners[:, None, :] + points[None, :, :]) / n_sub
    all_weights = np.broadcast_to(
        weights / n_sub**dim, (corners.shape[0], len(weights))
    )
    return all_points.reshape(-1, dim), np.ascontiguousarray(all_weights).reshape(-1)
