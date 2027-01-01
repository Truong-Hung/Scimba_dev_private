"""JAX reference-cell to physical-cell mappings for block-structured macro-cells.

Each forward map is a differentiable ``(d,) -> (d,)`` (quadrilaterals; the
Lagrange map also hexahedra). The inverse is Newton by default: a seed
(``_QuadMapping.seed``: analytic bilinear through the corners in 2D, affine
through the centre in 3D) polished by a fixed number of projected Newton
steps. A child overrides ``seed`` for a better start, or ``inverse`` when it
has the exact analytic inverse (bilinear quad, ``FunctionQuadMapping`` with an
``inverse_function``). See NOTES.md, "Inverse".
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

# Reference-square corners, in the P0,P1,P2,P3 order the mappings assume:
# (0,0) -> P0, (1,0) -> P1, (1,1) -> P2, (0,1) -> P3.
_REF_CORNERS = scimba.xp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

_DEFAULT_NEWTON_ITERS = 8


def _project_to_cube(
    u: NDARRAY_TYPE, lo: float = 0.0, hi: float = 1.0, tol: float = 1e-9
) -> NDARRAY_TYPE:
    """Clip to ``[lo, hi]``, keeping the derivative within ``tol`` of the cube.

    The value is always ``clip(u, lo, hi)``. Within ``tol`` of the cube the
    derivative is that of ``u``, not the zero of ``clip``: a point of the
    boundary lands at ``1 + 1e-16`` by round-off, and must keep its ``J^-1``
    (measured: with a plain ``clip`` the derivative of the inverse at the
    points of a patch boundary, quadrature points of a face, was wrong). Farther
    out the derivative is zero, as for a projected solution.
    """
    clipped = scimba.xp.clip(u, lo, hi)
    near = scimba.xp.abs(u - clipped) <= tol
    return scimba.xp.where(near, u + scimba.lax.stop_gradient(clipped - u), clipped)


def _newton_inverse(
    forward: Callable[[NDARRAY_TYPE], NDARRAY_TYPE],
    q: NDARRAY_TYPE,
    u0: NDARRAY_TYPE,
    n_iter: int,
    lo: float | None = None,
    hi: float | None = None,
) -> NDARRAY_TYPE:
    """Polish an inverse guess by ``n_iter`` Newton steps.

    Where the Jacobian is singular (a side collapsed to a point, a pole:
    ``det^2 <= 1e-26 prod |column|^2``) the iterate moves halfway to the
    centre of the reference cube instead, and Newton goes on from there.
    The singular matrix is replaced by the identity before the solve, so
    that no NaN reaches a derivative through the unselected branch (reverse
    mode). A regular map never takes that branch (same iterates).
    """
    from scimba_jax.linear_approximation.meshes.mesh import solve_small

    jac = scimba.jacfwd(forward)

    def body(_: int, u: NDARRAY_TYPE) -> NDARRAY_TYPE:
        r = forward(u) - q
        j = jac(u)
        columns = scimba.xp.prod(scimba.xp.sum(j * j, axis=0))
        det = scimba.xp.linalg.det(j)
        regular = det * det > 1e-26 * columns
        eye = scimba.xp.eye(j.shape[0], dtype=j.dtype)
        # closed form (2D, 3D): a batched LAPACK call per step costs ~20 us
        step = solve_small(scimba.xp.where(regular, j, eye), r)
        u = scimba.xp.where(regular, u - step, 0.5 * u + 0.25)
        if lo is not None and hi is not None:
            u = _project_to_cube(u, lo, hi)
        return u

    return scimba.lax.fori_loop(0, n_iter, body, u0)


def _constant_start(seed: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """A Newton start the derivative does not see.

    The inverse is a root of ``F(u) = q``: its derivative is what the Newton
    steps give (``J^-1``), whatever the start. The start's own derivative is
    worth nothing, and it is NaN where the bilinear seed's discriminant is
    negative (a curved patch bowing out of its corner quadrilateral): the
    clamped square root has an infinite slope, times a zero cotangent in
    reverse mode.
    """
    return scimba.lax.stop_gradient(seed)


#: A stand-in for "far outside the square" in the branch selection of
#: :func:`_bilinear_inverse` (finite, so that no inf reaches a derivative).
_FAR = 1e10


def _bilinear_inverse(corners: NDARRAY_TYPE, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Analytic inverse of the bilinear map defined by 4 physical corners.

    Eliminating ``v`` from ``q - P0 = u a + v (b + u c)`` with 2D cross
    products gives ``alpha u^2 + beta u + gamma = 0``. The two roots come from
    the cancellation-free form ``t = -(beta + sign(beta) sqrt(disc)) / 2``,
    ``u in {t / alpha, gamma / t}``: ``gamma / t`` stays accurate when
    ``alpha -> 0`` (a parallelogram, where the other root runs off to
    infinity), so no separate linear branch nor threshold is needed. ``v`` is
    ``(d - u a)_k / w_k`` along the larger component ``k`` of
    ``w = b + u c``. The root
    whose ``(u, v)`` is closest to the square is kept (the other one is the
    spurious preimage of the quadratic). A negative discriminant (``q`` out of
    the image of a quad, or a curved patch bowing out of its corner
    quadrilateral) puts both roots at the vertex ``-beta / (2 alpha)`` of the
    parabola, with a zero derivative through the square root. Not clipped.

    Args:
        corners: Physical corners ``(4, 2)`` in P0,P1,P2,P3 order.
        q: Physical point, shape ``(2,)``.

    Returns:
        ``(u, v)``, shape ``(2,)``; not finite only for a collapsed quad.
    """
    xp = scimba.xp
    p0, p1, p2, p3 = corners[0], corners[1], corners[2], corners[3]
    a = p1 - p0
    b = p3 - p0
    c = p0 - p1 - p3 + p2
    d = q - p0

    def cross(x, y):
        return x[0] * y[1] - x[1] * y[0]

    alpha = cross(a, c)
    beta = cross(a, b) - cross(d, c)
    gamma = -cross(d, b)

    disc = beta * beta - 4.0 * alpha * gamma
    positive = disc > 0.0
    sq = xp.where(positive, xp.sqrt(xp.where(positive, disc, 1.0)), 0.0)
    t = -0.5 * (beta + xp.where(beta >= 0.0, sq, -sq))
    u_a = xp.where(alpha != 0.0, t / xp.where(alpha != 0.0, alpha, 1.0), _FAR)
    u_b = xp.where(t != 0.0, gamma / xp.where(t != 0.0, t, 1.0), _FAR)
    u_b = xp.where(positive, u_b, u_a)  # no real root: the vertex, twice

    scale = xp.sum(a * a) + xp.sum(b * b) + xp.sum(c * c)

    def with_v(u):
        # v along the coordinate of w = b + u c with the larger component
        # (well conditioned); where w vanishes (a collapsed side) v = 1/2.
        w = b + u * c
        use_x = xp.abs(w[0]) >= xp.abs(w[1])
        wk = xp.where(use_x, w[0], w[1])
        rk = xp.where(use_x, d[0] - u * a[0], d[1] - u * a[1])
        ok = wk * wk > 1e-28 * scale
        v = xp.where(ok, rk / xp.where(ok, wk, 1.0), 0.5)
        excess = (
            xp.maximum(-u, 0.0)
            + xp.maximum(u - 1.0, 0.0)
            + xp.maximum(-v, 0.0)
            + xp.maximum(v - 1.0, 0.0)
        )
        return v, excess

    v_a, e_a = with_v(u_a)
    v_b, e_b = with_v(u_b)
    first = e_b <= e_a
    return xp.where(first, xp.array([u_b, v_b]), xp.array([u_a, v_a]))


def _affine_seed(
    forward: Callable[[NDARRAY_TYPE], NDARRAY_TYPE], q: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    """Inverse of the affine map through the centre of ``[0,1]^d`` (the 3D seed)."""
    centre = scimba.xp.full(q.shape, 0.5)
    jac = scimba.jacfwd(forward)(centre)
    return centre + scimba.xp.linalg.solve(jac, q - forward(centre))


def _tensor_corner_indices(order: int, dim: int) -> np.ndarray:
    """Flat tensor indices of the ``2**dim`` corners (corners first axis slowest)."""
    bits = np.array(list(itertools.product((0, 1), repeat=dim)), dtype=int)
    strides = (order + 1) ** np.arange(dim - 1, -1, -1)
    return bits @ (order * strides)


@functools.lru_cache(maxsize=16)
def _equispaced_nodes(order: int):
    """``lagrange.nodes(order)`` on the device, cached by order."""
    # Concrete even on a first call inside a trace: the memo outlives it.
    with scimba.ensure_compile_time_eval():
        return scimba.xp.asarray(lagrange.nodes(order))


class _QuadMapping(ScimbaPytree):
    """Base for reference-square to physical-quad mappings.

    Subclasses implement :meth:`forward`. Arrays are pytree children, so two
    patches of the same class and order share a treedef.

    Args:
        n_newton: Number of Newton polish steps in :meth:`inverse`.
    """

    n_newton = _DEFAULT_NEWTON_ITERS

    def __init__(self, n_newton: int = _DEFAULT_NEWTON_ITERS):
        self.n_newton = n_newton

    def __call__(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Forward map, the interface a ``Mapping`` element must offer."""
        return self.forward(p)

    def backward(self, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Inverse map, the other half of that interface.

        Args:
            q: Physical point ``(x, y)``, shape ``(2,)``.

        Returns:
            Reference point ``(u, v)`` in ``[0,1]^2``, shape ``(2,)``.
        """
        return self.inverse(q)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Map a reference point to physical space.

        Args:
            p: Reference point ``(u, v)`` in ``[0,1]^2``, shape ``(2,)``.

        Returns:
            Physical point ``(x, y)``, shape ``(2,)``.

        Raises:
            NotImplementedError: Always; subclasses must override.
        """
        raise NotImplementedError

    def physical_corners(self) -> NDARRAY_TYPE:
        """Physical images of the reference corners, shape ``(4, 2)``.

        Returns:
            ``forward`` evaluated at ``(0,0), (1,0), (1,1), (0,1)``.
        """
        return scimba.vmap(self.forward)(_REF_CORNERS)

    def seed(self, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Newton start for the preimage of ``q``; override for a better one.

        The default is the analytic bilinear inverse through the corners in 2D
        (exact for a straight-edged quad, close for a mildly curved one) and
        the affine map through the centre Jacobian in 3D. It may be
        non-finite or outside the cube: :meth:`inverse` repairs and clips it.

        Args:
            q: Physical point, shape ``(d,)``.

        Returns:
            A reference point guess, shape ``(d,)``.
        """
        if q.shape[0] == 2:
            return _bilinear_inverse(self.physical_corners(), q)
        return _affine_seed(self.forward, q)

    def inverse(self, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Invert the mapping: Newton from :meth:`seed`, projected on ``[0,1]^d``.

        The derivative is that of the Newton steps (``J^-1``): the start
        carries none (:func:`_constant_start`).

        Args:
            q: Physical point, shape ``(d,)``.

        Returns:
            Reference point in ``[0,1]^d``, shape ``(d,)``.
        """
        seed = self.seed(q)
        seed = scimba.xp.where(scimba.xp.isfinite(seed), seed, 0.5)
        u0 = _constant_start(scimba.xp.clip(seed, 0.0, 1.0))
        return _newton_inverse(self.forward, q, u0, self.n_newton, 0.0, 1.0)

    def inverse_from(
        self, q: NDARRAY_TYPE, start: NDARRAY_TYPE, n_iter: int = 3
    ) -> NDARRAY_TYPE:
        """Invert from a reference point known to be close: ``n_iter`` Newton steps.

        For a point that moved a little from a located one (a point from
        its seed): Newton converges quadratically from there, a few steps
        instead of :attr:`n_newton` from the corners' bilinear guess.

        Args:
            q: Physical point, shape ``(d,)``.
            start: Reference point the inverse starts from, shape ``(d,)``.
            n_iter: Newton steps (static).

        Returns:
            Reference point in ``[0,1]^d``, shape ``(d,)``.
        """
        u0 = _constant_start(scimba.xp.clip(start, 0.0, 1.0))
        return _newton_inverse(self.forward, q, u0, int(n_iter), 0.0, 1.0)

    def as_invertible_function(self) -> InvertibleFunction:
        """Wrap as an :class:`InvertibleFunction` (forward + inverse).

        Returns:
            An ``InvertibleFunction`` with this mapping's forward and inverse.
        """
        return InvertibleFunction(self.forward, self.inverse)

    def as_mapping(self) -> Mapping:
        """Wrap as a single-element :class:`Mapping` holding ``self`` itself.

        Returns:
            A ``Mapping`` containing this mapping itself.
        """
        return Mapping([self])


class BilinearQuadMapping(_QuadMapping):
    """Bilinear map of ``[0,1]^2`` onto a straight-edged quadrilateral.

    ``forward(u,v) = P0 + u a + v b + u v c`` with ``a=P1-P0``, ``b=P3-P0``,
    ``c=P0-P1-P3+P2``.

    The inverse is analytic (:func:`_bilinear_inverse`, a quadratic solve), no
    Newton: its derivative is the implicit-function ``DF^-1``. A point outside
    the square gets the clipped preimage (:func:`_project_to_cube`).

    Args:
        corners: Physical corners ``(4, 2)`` in P0,P1,P2,P3 order.
        n_newton: Newton polish steps after the analytic inverse (default 0,
            see NOTES.md "Inverse").
    """

    def __init__(self, corners: Any, n_newton: int = 0):
        super().__init__(n_newton)
        self.corners = scimba.xp.asarray(corners, dtype=float)

    # Properties computed from the corners, not stored.
    @property
    def p0(self):
        """The first corner."""
        return self.corners[0]

    @property
    def a(self):
        """The edge P0->P1."""
        return self.corners[1] - self.corners[0]

    @property
    def b(self):
        """The edge P0->P3."""
        return self.corners[3] - self.corners[0]

    @property
    def c(self):
        """The bilinear correction, ``P0 - P1 - P3 + P2``."""
        return self.corners[0] - self.corners[1] - self.corners[3] + self.corners[2]

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Bilinear image of a reference point.

        Args:
            p: Reference point ``(u, v)``, shape ``(2,)``.

        Returns:
            Physical point ``(x, y)``, shape ``(2,)``.
        """
        u, v = p[0], p[1]
        return self.p0 + u * self.a + v * self.b + u * v * self.c

    def inverse(self, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Exact inverse: the quadratic solve, clipped to the square.

        Args:
            q: Physical point ``(x, y)``, shape ``(2,)``.

        Returns:
            Reference point ``(u, v)`` in ``[0,1]^2``, shape ``(2,)``.
        """
        u = _bilinear_inverse(self.corners, q)
        if self.n_newton == 0:
            return _project_to_cube(scimba.xp.where(scimba.xp.isfinite(u), u, 0.5))
        return super().inverse(q)


class TransfiniteQuadMapping(_QuadMapping):
    """Transfinite map: 3 straight edges and one curved top edge (``v=1``).

    ``forward(u,v) = (1-v) L(u) + v Γ(u)`` with ``L(u) = P0 + u (P1-P0)`` the
    straight bottom edge and ``Γ(u) = A u² + B u + C`` the curved top edge
    (``C = P3``, ``A+B+C = P2``).

    Args:
        corners: Physical corners ``(4, 2)`` in P0,P1,P2,P3 order.
        gamma_coeffs: ``(3, 2)`` array ``[A, B, C]`` of the top-edge polynomial.
        n_newton: Newton polish steps in :meth:`inverse`.
    """

    def __init__(
        self, corners: Any, gamma_coeffs: Any, n_newton: int = _DEFAULT_NEWTON_ITERS
    ):
        super().__init__(n_newton)
        self.corners = scimba.xp.asarray(corners, dtype=float)
        self.gamma = scimba.xp.asarray(gamma_coeffs, dtype=float)
        self.p0 = self.corners[0]
        self.dp = self.corners[1] - self.corners[0]

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Transfinite image of a reference point.

        Args:
            p: Reference point ``(u, v)``, shape ``(2,)``.

        Returns:
            Physical point ``(x, y)``, shape ``(2,)``.
        """
        u, v = p[0], p[1]
        line = self.p0 + u * self.dp
        gamma_u = self.gamma[0] * u**2 + self.gamma[1] * u + self.gamma[2]
        return (1.0 - v) * line + v * gamma_u


class Q2QuadMapping(_QuadMapping):
    """Biquadratic map of a GMSH 9-node quad, ``forward = Σ_i N_i(u,v) X_i``.

    Node order (GMSH type 10): ``[P0,P1,P2,P3, m01,m12,m23,m30, center]``.

    Args:
        coords9: Physical node coordinates ``(9, 2)`` in the GMSH ordering.
        n_newton: Newton polish steps in :meth:`inverse`.
    """

    def __init__(self, coords9: Any, n_newton: int = _DEFAULT_NEWTON_ITERS):
        super().__init__(n_newton)
        self.coords = scimba.xp.asarray(coords9, dtype=float)  # (9, 2)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Biquadratic image of a reference point.

        Args:
            p: Reference point ``(u, v)``, shape ``(2,)``.

        Returns:
            Physical point ``(x, y)``, shape ``(2,)``.
        """
        lu = lagrange.values(p[0], 2, "axpy")  # [at u=0, mid, at u=1]
        lv = lagrange.values(p[1], 2, "axpy")
        # Shape-function weights in GMSH 9-node order.
        n = scimba.xp.array(
            [
                lu[0] * lv[0],  # P0 (0,0)
                lu[2] * lv[0],  # P1 (1,0)
                lu[2] * lv[2],  # P2 (1,1)
                lu[0] * lv[2],  # P3 (0,1)
                lu[1] * lv[0],  # m01 bottom
                lu[2] * lv[1],  # m12 right
                lu[1] * lv[2],  # m23 top
                lu[0] * lv[1],  # m30 left
                lu[1] * lv[1],  # center
            ]
        )
        return n @ self.coords

    def physical_corners(self) -> NDARRAY_TYPE:
        """Physical corners: the first 4 stored nodes (exact).

        Returns:
            ``coords9[0:4]``, shape ``(4, 2)``.
        """
        return self.coords[0:4]


class LagrangeQuadMapping(_QuadMapping):
    """Degree-``p`` tensor-Lagrange map of ``[0,1]^d``, quadrilateral or hexahedral.

    ``forward = Σ_{i,j} L_i(u) L_j(v) X_{ij}`` in 2D and
    ``Σ_{i,j,k} L_i(u) L_j(v) L_k(w) X_{ijk}`` in 3D (the curved hexahedron).
    Equispaced nodes; tensor node order, first axis slowest: ``i*(p+1)+j`` for
    ``(i/p, j/p)``, ``(i*(p+1)+j)*(p+1)+k`` for ``(i/p, j/p, k/p)``. The
    dimension is the length of the reference point.

    Args:
        coords: Physical node coordinates ``((p+1)^d, d)`` in tensor order.
        order: Polynomial degree ``p``.
        n_newton: Newton polish steps in :meth:`inverse`.
    """

    # `_nodes1d` is a pytree child on purpose (see NOTES.md).

    def __init__(self, coords: Any, order: int, n_newton: int = _DEFAULT_NEWTON_ITERS):
        super().__init__(n_newton)
        self.order = int(order)
        self.coords = scimba.xp.asarray(coords, dtype=float)  # ((p+1)^2, 2)
        # Cached per order.
        self._nodes1d = _equispaced_nodes(self.order)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Tensor-Lagrange image of a reference point.

        Args:
            p: Reference point, shape ``(d,)``.

        Returns:
            Physical point, shape ``(d,)``.
        """
        # Tensor order, first axis slowest; in 2D the very jaxpr of the former
        # `(lu[:, None] * lv[None, :]).reshape(-1)` (1-D bases first).
        factors = [lagrange.node_values(p[a], self._nodes1d) for a in range(p.shape[0])]
        n = factors[0]
        for factor in factors[1:]:
            n = (n[:, None] * factor[None, :]).reshape(-1)
        return n @ self.coords

    def physical_corners(self) -> NDARRAY_TYPE:
        """Physical corners from the tensor-order node grid.

        Returns:
            2D: ``coords[[0, p(p+1), p(p+1)+p, p]]``, shape ``(4, 2)``, the
            counter-clockwise order of ``_bilinear_inverse``. 3D: the 8 corners
            in tensor order ``4 i + 2 j + k``, as ``TrilinearHexMapping``.
        """
        p = self.order
        if self.coords.shape[0] == (p + 1) ** 2:
            return self.coords[scimba.xp.array([0, p * (p + 1), p * (p + 1) + p, p])]
        return self.coords[_tensor_corner_indices(p, 3)]


class SplinePatchMapping(_QuadMapping):
    """A surface restricted to a parameter rectangle, as a patch mapping.

    ``forward(p) = surface(lo + p (hi - lo))``: the reference square goes
    affinely onto ``[u0, u1] x [v0, v1]``, then through the surface. A patch
    of a block-structured mesh whose geometry is the surface itself (an
    isogeometric geometry, a flux-aligned tokamak mesh), cut out of it so
    that one surface can give several patches (a periodic surface cut into
    sectors, a surface cut at its knots).

    Args:
        surface: A map of ``[0, 1]^2`` with ``forward(p (2,)) -> (d,)``, e.g. a
            :class:`~scimba_jax.mapping.bsplines.BSplineSurface`.
        box: ``(u0, u1, v0, v1)``, the parameter rectangle.
        n_newton: Newton polish steps in :meth:`inverse`.
    """

    def __init__(
        self,
        surface: Any,
        box: Any = (0.0, 1.0, 0.0, 1.0),
        n_newton: int = _DEFAULT_NEWTON_ITERS,
    ):
        super().__init__(n_newton)
        self.surface = surface
        self.box = scimba.xp.asarray(box, dtype=float)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Image of a reference point.

        Args:
            p: Reference point ``(u, v)`` in ``[0,1]^2``, shape ``(2,)``.

        Returns:
            Physical point, shape ``(d,)``.
        """
        lo, hi = self.box[0::2], self.box[1::2]
        return self.surface.forward(lo + p * (hi - lo))


class FunctionQuadMapping(_QuadMapping):
    """A patch map given by a point function, ``forward(p) = function(p, params)``.

    For analytic geometries (an annulus sector, a polar or elliptic map) in a
    ``MacroMesh``: the function is static (``aux_data``, compared by
    identity, so a module-level function), ``params`` are floats (children):
    patches that differ by their parameters only (the sectors of one ring)
    share a treedef and form one group. The inverse is the shared Newton,
    unless ``inverse_function`` is given: then it is the exact inverse.

    Args:
        function: ``(p (d,), params) -> (d_phys,)``, differentiable.
        params: Array of parameters, or ``None``.
        n_newton: Newton polish steps in :meth:`inverse` (unused with an
            ``inverse_function``).
        inverse_function: Optional ``(q (d_phys,), params) -> (d,)``, the exact
            inverse of ``function`` (static like ``function``: a module-level
            function). It should return the preimage on the branch of the
            patch, and be differentiable (its derivative is then the
            ``DF^-1`` of the implicit function theorem, no Newton step is
            taken). The result is clipped to ``[0,1]^d``.
    """

    def __init__(
        self,
        function: Callable,
        params: Any = None,
        n_newton: int = _DEFAULT_NEWTON_ITERS,
        inverse_function: Callable | None = None,
    ):
        super().__init__(n_newton)
        self.function = function
        self.inverse_function = inverse_function
        # Floats: children (two patches of one function share a treedef).
        self.params = None if params is None else scimba.xp.asarray(params, float)

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Image of a reference point.

        Args:
            p: Reference point, shape ``(d,)``.

        Returns:
            Physical point, shape ``(d_phys,)``.
        """
        return self.function(p, self.params)

    def inverse(self, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Exact inverse when ``inverse_function`` is given, else Newton.

        Args:
            q: Physical point, shape ``(d_phys,)``.

        Returns:
            Reference point in ``[0,1]^d``, shape ``(d,)``.
        """
        if self.inverse_function is None:
            return super().inverse(q)
        u = self.inverse_function(q, self.params)
        return _project_to_cube(scimba.xp.where(scimba.xp.isfinite(u), u, 0.5))

    def inverse_from(
        self, q: NDARRAY_TYPE, start: NDARRAY_TYPE, n_iter: int = 3
    ) -> NDARRAY_TYPE:
        """The exact inverse when there is one (the start is not needed), else Newton.

        Args:
            q: Physical point, shape ``(d_phys,)``.
            start: Reference point the Newton steps would start from.
            n_iter: Newton steps (without an exact inverse).

        Returns:
            Reference point in ``[0,1]^d``, shape ``(d,)``.
        """
        if self.inverse_function is None:
            return super().inverse_from(q, start, n_iter)
        return self.inverse(q)
