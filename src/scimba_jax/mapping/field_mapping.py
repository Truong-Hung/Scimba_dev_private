"""Tensor-product field spaces on ``[0, 1]^d`` and patch mappings that are such fields.

A :class:`FieldSpace` is a tensor product of 1D factors of one kind:

- ``"bspline"``: a B-spline space with any knots (open or periodic), the
  evaluation of :mod:`~scimba_jax.mapping.bsplines`;
- ``"hermite_bezier"``: the Hermite-Bezier ``S^{2n+1, n}`` space on breaks,
  a coefficient per (vertex, derivative order) = ``d^q x / dt^q`` at the
  vertex (``t`` the global parameter of the direction);
- ``"lagrange"``: ``C^0`` piecewise ``Q_p`` on breaks, equispaced nodes per cell;
- ``"bernstein"``: ``C^0`` piecewise Bernstein (Bezier) of degree ``p`` on breaks.

:class:`FieldPatchMapping` is a patch map ``F(y) = sum_j X_j psi_j(y)``: any
vector field of such a space (the isoparametric geometry of a patch), with
its jets ``d^alpha F``. Coefficients are pytree children (a geometry can be
learned), the kind and degrees are aux data.
"""

from __future__ import annotations

import functools
import itertools
import string
import weakref
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax import lagrange
from scimba_jax.mapping.bsplines import _parameter
from scimba_jax.mapping.quad_mappings import (
    _DEFAULT_NEWTON_ITERS,
    _bilinear_inverse,
    _QuadMapping,
)
from scimba_jax.splines.bernstein import bernstein_to_monomial
from scimba_jax.splines.evaluation import local_basis
from scimba_jax.splines.insertion import restrict
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.padded_batch import (
    bucket,
    concrete_eval,
    is_concrete,
    pad_axis,
    padded_call,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.tensor_product import row_kron
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

__all__ = ["FIELD_KINDS", "FieldPatchMapping", "FieldSpace", "padded_fields"]

#: The kinds of 1D factors a :class:`FieldSpace` knows.
FIELD_KINDS = ("bspline", "hermite_bezier", "lagrange", "bernstein")


# ── 1D polynomial tables (Python floats, cached by degree) ─────────────────


@functools.lru_cache(maxsize=64)
def _local_polynomials(kind: str, degree: int) -> tuple:
    """Monomial coefficients (increasing powers) of the local functions on ``[0, 1]``.

    Returns a tuple over the derivative order ``q = 0..deg`` of a tuple over
    the local functions of their coefficient tuples: Python floats, so that
    torch.compile reads constants and a trace has no numpy.
    """
    if kind == "hermite_bezier":
        from scimba_jax.linear_approximation.basis.hermite_bezier import (
            _monomial_coefficients,
        )

        base = np.asarray(_monomial_coefficients(degree))
    elif kind == "lagrange":
        base = lagrange.monomial_coefficients(degree)
    elif kind == "bernstein":
        base = bernstein_to_monomial(degree)
    else:
        raise ValueError(f"no polynomial table for kind {kind!r}")
    top = base.shape[1] - 1
    tables = []
    for q in range(top + 1):
        rows = []
        for row in base:
            c = np.polynomial.polynomial.polyder(row, q) if q else row
            rows.append(tuple(float(v) for v in np.atleast_1d(c)))
        tables.append(tuple(rows))
    return tuple(tables)


def _repeated_powers(h: Any, top: int) -> list:
    """``[1, h, h^2, ..., h^top]`` by repeated multiplication."""
    out = [scimba.xp.ones_like(h)]
    for _ in range(top):
        out.append(out[-1] * h)
    return out


# ── The space ──────────────────────────────────────────────────────────────


class FieldSpace(ScimbaPytree):
    """A tensor-product space on ``[0, 1]^d``, one 1D factor per direction.

    Coefficient layout: ``(n_1, ..., n_d, out)``, C order over the directions;
    a 1D factor numbers its functions as follows. ``"bspline"``: as its knot
    vector. ``"hermite_bezier"`` (order ``n``): ``v (n + 1) + q`` for vertex
    ``v`` (break index) and derivative order ``q``. ``"lagrange"`` and
    ``"bernstein"`` (degree ``p``): ``e p + j`` for local function ``j`` of
    cell ``e`` (the cells share their end coefficient).

    Args:
        kind: One of :data:`FIELD_KINDS`.
        degrees: Per direction, the degree ``p`` (``"hermite_bezier"``: the
            order ``n``, degree ``2n + 1``).
        knots: Per direction, the knot vector (``"bspline"``, extended if
            periodic) or the breaks (others, increasing from 0 to 1).
        periodic: Per direction, a periodic B-spline direction.

    Raises:
        ValueError: For an unknown kind, a periodic non-spline direction, or
            inconsistent lengths.
    """

    def __init__(
        self,
        kind: str,
        degrees: Sequence[int],
        knots: Sequence[Any],
        periodic: Sequence[bool] | None = None,
    ):
        if kind not in FIELD_KINDS:
            raise ValueError(f"unknown kind {kind!r}, expected one of {FIELD_KINDS}")
        self.kind = kind
        self.degrees = tuple(int(d) for d in degrees)
        dim = len(self.degrees)
        self.periodic = (
            (False,) * dim if periodic is None else tuple(bool(p) for p in periodic)
        )
        if len(knots) != dim or len(self.periodic) != dim:
            raise ValueError("one knot vector (or breaks) and one flag per direction.")
        if kind != "bspline" and any(self.periodic):
            raise ValueError("only a B-spline direction can be periodic here.")
        if kind == "hermite_bezier" and min(self.degrees) < 1:
            raise ValueError("a Hermite-Bezier order is >= 1.")
        # Floats: children (a learned knot vector or breaks).
        self.knots = tuple(scimba.xp.asarray(k, dtype=float) for k in knots)
        sizes = []
        for p, k, per in zip(self.degrees, self.knots, self.periodic):
            n_k = int(k.shape[0])
            if kind == "bspline":
                sizes.append(n_k - 2 * p - 1 if per else n_k - p - 1)
            elif kind == "hermite_bezier":
                sizes.append(n_k * (p + 1))
            else:
                sizes.append((n_k - 1) * p + 1)
        self.n_per_dir = tuple(int(s) for s in sizes)
        # The true knot counts of a padded copy (:meth:`padded`), else None.
        self.knot_counts = None

    @classmethod
    def uniform(
        cls,
        kind: str,
        degrees: Sequence[int],
        n_cells: Sequence[int],
        regularity: Sequence[int] | None = None,
    ) -> FieldSpace:
        """A space on uniform cells (open knots for a B-spline direction).

        Args:
            kind: One of :data:`FIELD_KINDS`.
            degrees: Per direction, the degree (HB: the order).
            n_cells: Per direction, the number of cells.
            regularity: B-spline only: the continuity at the interior breaks
                (``None``: ``p - 1``).

        Returns:
            The space.
        """
        from scimba_jax.splines.knots import open_knots

        knots = []
        for axis, (p, n) in enumerate(zip(degrees, n_cells)):
            if kind == "bspline":
                r = None if regularity is None else regularity[axis]
                knots.append(open_knots(int(n), int(p), r))
            else:
                knots.append(np.linspace(0.0, 1.0, int(n) + 1))
        return cls(kind, degrees, knots)

    @property
    def dim(self) -> int:
        """The reference dimension ``d``."""
        return len(self.degrees)

    @property
    def n_coefficients(self) -> int:
        """Number of coefficients per component, ``prod n_a``."""
        return int(np.prod(self.n_per_dir))

    def polynomial_degree(self, axis: int) -> int:
        """The polynomial degree along ``axis`` (HB: ``2n + 1``).

        Args:
            axis: The direction.

        Returns:
            The degree.
        """
        p = self.degrees[axis]
        return 2 * p + 1 if self.kind == "hermite_bezier" else p

    def breaks(self, axis: int) -> np.ndarray:
        """The distinct breakpoints of a direction (numpy).

        Args:
            axis: The direction.

        Returns:
            ``(n_cells + 1,)`` from 0 to 1.
        """
        k = np.asarray(self.knots[axis])
        if self.kind != "bspline":
            return k
        p = self.degrees[axis]
        inner = k[p : len(k) - p]
        return np.unique(np.clip(inner, 0.0, 1.0))

    def padded(self, coefficients: Any, minimum: int = 32) -> tuple:
        """A copy whose arrays have a few shapes, with its coefficients.

        Every knot vector (or breaks) is padded to :func:`bucket` of its length
        by repeating its last entry, the coefficients by zeros. The true knot
        counts become a child (:attr:`knot_counts`), so the spans and cells
        are clipped to the true ones and the padding is never read: the copy
        gives the same values, and spaces of different sizes share one
        compiled program (set-up code, see ``utils/padded_batch.py``).

        Args:
            coefficients: ``(n_1, ..., n_d, out)`` (or flat ``(n, out)``),
                concrete.
            minimum: The smallest padded knot count.

        Returns:
            ``(space, coefficients)``, the padded copies.
        """
        knots = [scimba.to_numpy(k) for k in self.knots]
        padded_knots = [pad_axis(k, bucket(k.shape[0], minimum)) for k in knots]
        space = FieldSpace(self.kind, self.degrees, padded_knots, self.periodic)
        space.knot_counts = scimba.xp.asarray(
            np.array([k.shape[0] for k in knots], dtype=np.int64)
        )
        c = np.reshape(scimba.to_numpy(coefficients), self.n_per_dir + (-1,))
        widths = [(0, n - c.shape[a]) for a, n in enumerate(space.n_per_dir)]
        c = np.pad(c, widths + [(0, 0)])
        return space, scimba.xp.asarray(c)

    def _knot_count(self, axis: int) -> Any:
        """The true knot count along ``axis`` (traced for a padded copy)."""
        if self.knot_counts is None:
            return int(self.knots[axis].shape[0])
        return self.knot_counts[axis]

    # ── 1D factors (traced) ────────────────────────────────────────────────

    def factor(self, axis: int, t: NDARRAY_TYPE, n_deriv: int = 0) -> tuple:
        """The functions of one direction non-zero at ``t``, with derivatives.

        Args:
            axis: The direction.
            t: ``(m,)`` parameters in ``[0, 1]``.
            n_deriv: Highest derivative (with respect to ``t``).

        Returns:
            ``(index (m, w), values (n_deriv + 1, m, w))``: the global 1D index
            of each local function and the derivatives of order ``0..n_deriv``.
        """
        xp = scimba.xp
        p = self.degrees[axis]
        knots = self.knots[axis]
        t = xp.asarray(t, dtype=float)
        if self.kind == "bspline":
            per = self.periodic[axis]
            n_ext = self._knot_count(axis) - p - 1
            index, ders = local_basis(knots, p, n_ext, _parameter(t, per), n_deriv)
            if per:
                index = index % (n_ext - p)
            return index, ders
        n_cells = self._knot_count(axis) - 1
        # Cell by counting the interior knots at or below t (searchsorted with
        # batched knots under torch's vmap fails; same result, the knots are few)
        cell = xp.sum(t[..., None] >= knots[1:-1], axis=-1).astype(int)
        cell = xp.clip(cell, 0, n_cells - 1)
        lo, hi = knots[cell], knots[cell + 1]
        h = hi - lo
        s = (t - lo) / h
        tables = _local_polynomials(self.kind, p)
        top = len(tables) - 1
        inv_h = _repeated_powers(1.0 / h, n_deriv)
        if self.kind == "hermite_bezier":
            width = 2 * (p + 1)
            local = xp.arange(width)
            index = (cell[:, None] + local[None, :] // (p + 1)) * (p + 1) + (
                local[None, :] % (p + 1)
            )
            h_pow = _repeated_powers(h, p)
            scale = [h_pow[j % (p + 1)] for j in range(width)]
        else:
            width = p + 1
            index = cell[:, None] * p + xp.arange(width)[None, :]
            scale = [None] * width
        rows = []
        for q in range(n_deriv + 1):
            if q > top:
                rows.append(xp.zeros((t.shape[0], width)))
                continue
            values = []
            for j in range(width):
                v = lagrange.horner(tables[q][j], s, scimba.xp.full_like) * inv_h[q]
                if scale[j] is not None:
                    v = v * scale[j]
                values.append(v)
            rows.append(xp.stack(values, axis=-1))
        return index, xp.stack(rows)

    # ── Tensor product ─────────────────────────────────────────────────────

    def jets(
        self, coefficients: NDARRAY_TYPE, y: NDARRAY_TYPE, n_deriv: int = 1
    ) -> NDARRAY_TYPE:
        """``d^alpha u`` at reference points, for every ``alpha_a <= n_deriv``.

        Args:
            coefficients: ``(n_1, ..., n_d, out)`` (or flat ``(n, out)``).
            y: ``(m, d)`` reference points.
            n_deriv: Highest derivative order per direction.

        Returns:
            ``(n_deriv + 1,) * d + (m, out)``: entry ``[a_1, ..., a_d]`` is
            ``d^(a_1 + ... + a_d) u / dy_1^a_1 ... dy_d^a_d``.
        """
        m = y.shape[0] if len(getattr(y, "shape", ())) else 0
        if m and is_concrete(self, coefficients, y):
            # Concrete (set-up) points: one compiled call on a padded batch
            # (utils/padded_batch.py); eager, every operation compiled again
            # for each new number of points.
            space, padded = self.padded(coefficients)
            return padded_call(
                lambda z: _field_jets(space, padded, z, n_deriv), y, axis=self.dim
            )
        return self._jets(coefficients, y, n_deriv)

    def _jets(self, coefficients: Any, y: Any, n_deriv: int) -> Any:
        """The work of :meth:`jets`, traceable."""
        xp = scimba.xp
        d = self.dim
        coefficients = xp.reshape(coefficients, self.n_per_dir + (-1,))
        indices, values = [], []
        for axis in range(d):
            index, ders = self.factor(axis, y[:, axis], n_deriv)
            indices.append(index)
            values.append(ders)
        gather = []
        for axis, index in enumerate(indices):
            shape = [index.shape[0]] + [1] * d
            shape[axis + 1] = index.shape[1]
            gather.append(xp.reshape(index, shape))
        local = coefficients[tuple(gather)]  # (m, w_1, ..., w_d, out)
        letters = string.ascii_lowercase
        derivs = letters[:d]
        locs = letters[d : 2 * d]
        spec = ",".join(f"{derivs[a]}m{locs[a]}" for a in range(d))
        spec += f",m{locs}z->{derivs}mz"
        return xp.einsum(spec, *values, local)

    def evaluate(self, coefficients: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The field at reference points.

        Args:
            coefficients: ``(n_1, ..., n_d, out)``.
            y: ``(m, d)``.

        Returns:
            ``(m, out)``.
        """
        out = self.jets(coefficients, y, 0)
        m = y.shape[0] if len(getattr(y, "shape", ())) else 0
        if m and is_concrete(coefficients, y):  # indexed on the host
            return scimba.xp.asarray(scimba.to_numpy(out)[(0,) * self.dim])
        return out[(0,) * self.dim]

    def basis_matrix(
        self, y: Any, multi_index: Sequence[int] | None = None
    ) -> np.ndarray:
        """``d^alpha psi_j(y_i)`` as a dense ``(m, n)`` matrix (numpy, setup code).

        Args:
            y: ``(m, d)`` reference points.
            multi_index: The derivative ``alpha`` (zeros by default).

        Returns:
            ``(m, n_coefficients)``, columns in the C order of the coefficients.
        """
        y = np.atleast_2d(np.asarray(y, dtype=float))
        alpha = (0,) * self.dim if multi_index is None else tuple(multi_index)
        m = y.shape[0]
        out = np.ones((m, 1))
        for axis in range(self.dim):
            with concrete_eval():
                index, ders = self.factor(
                    axis, scimba.xp.asarray(y[:, axis]), alpha[axis]
                )
            index, ders = np.asarray(index), np.asarray(ders)[alpha[axis]]
            dense = np.zeros((m, self.n_per_dir[axis]))
            rows = np.broadcast_to(np.arange(m)[:, None], index.shape)
            np.add.at(dense, (rows, index), ders)
            out = row_kron(out, dense)
        return out

    def interpolation_points(self) -> np.ndarray:
        """Points where the space is unisolvent for value data (Greville / nodes).

        Returns:
            ``(n, d)``: a tensor grid, C order. HB directions use each cell's
            Lagrange nodes of degree ``2n + 1`` (a value-only unisolvent set of
            the same dimension); B-splines their Greville abscissae.
        """
        from scimba_jax.splines.knots import greville

        per_dir = []
        for axis in range(self.dim):
            p = self.degrees[axis]
            if self.kind == "bspline":
                if self.periodic[axis]:
                    n = self.n_per_dir[axis]
                    per_dir.append((np.arange(n) + 0.5) / n)
                else:
                    per_dir.append(greville(np.asarray(self.knots[axis]), p))
                continue
            b = self.breaks(axis)
            deg = self.polynomial_degree(axis)
            if self.kind == "hermite_bezier":
                # (n_cells + 1)(n + 1) points: spread uniformly on the breaks.
                n = self.n_per_dir[axis]
                per_dir.append(
                    np.interp(np.linspace(0, len(b) - 1, n), np.arange(len(b)), b)
                )
                continue
            pts = [b[0]]
            for lo, hi in zip(b[:-1], b[1:]):
                pts.extend(lo + (hi - lo) * np.arange(1, deg + 1) / deg)
            per_dir.append(np.asarray(pts))
        grid = np.meshgrid(*per_dir, indexing="ij")
        return np.stack([g.reshape(-1) for g in grid], axis=1)


# ── The patch mapping ──────────────────────────────────────────────────────


@functools.partial(scimba.jit, static_argnums=(3,))
def _field_jets(space: FieldSpace, coefficients: Any, y: Any, n_deriv: int) -> Any:
    """Evaluate :meth:`FieldSpace.jets` on concrete points, compiled."""
    return space._jets(coefficients, y, n_deriv)


@functools.partial(scimba.jit, static_argnums=(3,))
def _stacked_field_jets(spaces: Any, coefficients: Any, y: Any, n_deriv: int) -> Any:
    """:func:`_field_jets` of stacked (padded) spaces at the same points.

    Args:
        spaces: The padded spaces, stacked.
        coefficients: Their coefficients, stacked.
        y: ``(m, d)`` the points.
        n_deriv: Highest derivative order per direction.

    Returns:
        The jets, a leading map axis.
    """
    return scimba.vmap(lambda s, c: s._jets(c, y, n_deriv))(spaces, coefficients)


#: Maps per call of :func:`many_jets` (one shape whatever their number).
JETS_MAPS = 64


def many_jets(mappings: Sequence[Any], y: Any, n_deriv: int = 1) -> list:
    """``mapping.jets(y, n_deriv)`` of many concrete field maps, in few calls.

    The maps are padded (:meth:`FieldSpace.padded`), stacked by padded
    structure and evaluated ``JETS_MAPS`` at a time: one compiled call per
    structure and chunk where the set-up of a mesh of hundreds of pieces
    made one call per piece. Maps that are not concrete field maps keep
    their own ``jets``.

    Args:
        mappings: The maps.
        y: ``(m, d)`` reference points, shared.
        n_deriv: Highest derivative order per direction.

    Returns:
        Per map, its ``jets`` (numpy).
    """
    y = np.asarray(y, dtype=float)
    out = [None] * len(mappings)
    groups: dict = {}
    for i, mapping in enumerate(mappings):
        if not isinstance(mapping, FieldPatchMapping) or not is_concrete(mapping):
            out[i] = np.asarray(mapping.jets(scimba.xp.asarray(y), n_deriv))
            continue
        space, coefficients = mapping.space.padded(mapping.coefficients)
        leaves, treedef = scimba.tree_util.tree_flatten(space)
        key = (treedef, tuple(np.shape(a) for a in leaves), np.shape(coefficients))
        groups.setdefault(key, []).append((i, leaves, coefficients))
    size = bucket(y.shape[0]) if y.shape[0] else 0
    points = scimba.xp.asarray(pad_axis(y, size)) if size else scimba.xp.asarray(y)
    for (treedef, _, _), members in groups.items():
        for start in range(0, len(members), JETS_MAPS):
            chunk = members[start : start + JETS_MAPS]
            full = chunk + [chunk[-1]] * (JETS_MAPS - len(chunk))
            spaces = scimba.tree_util.tree_unflatten(
                treedef,
                [
                    scimba.xp.asarray(np.stack([np.asarray(m[1][k]) for m in full]))
                    for k in range(len(full[0][1]))
                ],
            )
            coefficients = scimba.xp.asarray(np.stack([np.asarray(m[2]) for m in full]))
            jets = np.asarray(
                _stacked_field_jets(spaces, coefficients, points, n_deriv)
            )
            for k, (i, _, _) in enumerate(chunk):
                out[i] = jets[k][..., : y.shape[0], :]
    return out


class FieldPatchMapping(_QuadMapping):
    """A patch map ``F(y) = sum_j X_j psi_j(y)``, a field of a :class:`FieldSpace`.

    Plugs into a ``MacroMesh`` like any quad mapping (``as_mapping``). Its
    inverse is the shared projected Newton with the bilinear (2D) or affine
    (3D) seed.

    Args:
        space: The tensor-product space.
        coefficients: ``(n_1, ..., n_d, d_phys)`` (or flat ``(n, d_phys)``).
        n_newton: Newton polish steps of :meth:`inverse`.

    Raises:
        ValueError: If the coefficients do not match the space.
    """

    def __init__(
        self,
        space: FieldSpace,
        coefficients: Any,
        n_newton: int = _DEFAULT_NEWTON_ITERS,
    ):
        super().__init__(n_newton)
        self.space = space
        coefficients = scimba.xp.asarray(coefficients, dtype=float)
        if int(np.prod(coefficients.shape[:-1])) != space.n_coefficients:
            raise ValueError(
                f"{int(np.prod(coefficients.shape[:-1]))} coefficients for a space "
                f"of {space.n_coefficients}."
            )
        # Floats: children (the geometry).
        self.coefficients = scimba.xp.reshape(
            coefficients, space.n_per_dir + (coefficients.shape[-1],)
        )

    @property
    def kind(self) -> str:
        """The space's kind."""
        return self.space.kind

    def forward(self, p: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Image of one reference point.

        Args:
            p: ``(d,)``.

        Returns:
            ``(d_phys,)``.
        """
        return self.space.evaluate(self.coefficients, p[None, :])[0]

    def seed(self, q: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Newton start of :meth:`inverse` (the shared projected Newton).

        The seed is the better (smaller residual) of the corners' bilinear
        inverse (2D) and the nearest image of a grid of the reference
        square, as many points per direction as coefficients (at most 32).
        The bilinear seed alone fails on a strongly curved patch: measured
        on the pieces of a flux-aligned mesh that turn by nearly a full
        loop, reference points 0.98 off after Newton; the grid seed puts
        Newton in the right cell.

        Args:
            q: Physical point, shape ``(d,)``.

        Returns:
            Reference point guess, shape ``(d,)``.
        """
        xp = scimba.xp
        sizes = [min(max(int(n), 3), 32) for n in self.space.n_per_dir]
        axes = np.meshgrid(*[np.linspace(0.0, 1.0, n) for n in sizes], indexing="ij")
        grid = xp.asarray(np.stack([a.reshape(-1) for a in axes], axis=1))
        images = self.space.evaluate(self.coefficients, grid)  # (G, D)
        nearest = grid[xp.argmin(xp.sum((images - q[None, :]) ** 2, axis=1))]
        if q.shape[0] == 2 and self.space.dim == 2:
            bilinear = _bilinear_inverse(self.physical_corners(), q)
            bilinear = xp.clip(xp.where(xp.isfinite(bilinear), bilinear, 0.5), 0.0, 1.0)
            gap_b = xp.sum((self.forward(bilinear) - q) ** 2)
            gap_n = xp.sum((self.forward(nearest) - q) ** 2)
            nearest = xp.where(gap_b <= gap_n, bilinear, nearest)
        return nearest

    def jets(self, y: NDARRAY_TYPE, n_deriv: int = 1) -> NDARRAY_TYPE:
        """``d^alpha F`` at reference points.

        Args:
            y: ``(m, d)``.
            n_deriv: Highest derivative order per direction.

        Returns:
            ``(n_deriv + 1,) * d + (m, d_phys)``.
        """
        return self.space.jets(self.coefficients, y, n_deriv)

    @classmethod
    def hermite_interpolant(
        cls, space: FieldSpace, mapping: Any, **kwargs: Any
    ) -> FieldPatchMapping:
        """The HB field of ``space`` interpolating a patch map at the vertices.

        The coefficient of vertex ``v`` and derivative orders ``q`` is
        ``d^q F`` there (forward mode), so the field reproduces every
        polynomial of degree ``2n + 1`` per direction, and two maps that
        agree to order ``n`` along a side give fields that agree there.

        Args:
            space: A ``"hermite_bezier"`` :class:`FieldSpace`.
            mapping: A patch map with ``forward((d,)) -> (D,)`` (a quad
                mapping; one compilation serves the maps of one treedef).
            **kwargs: Passed to the constructor.

        Returns:
            The mapping.

        Raises:
            ValueError: If the space is not Hermite-Bezier.
        """
        if space.kind != "hermite_bezier":
            raise ValueError("a Hermite interpolant needs a 'hermite_bezier' space.")
        dim = space.dim
        breaks = [space.breaks(a) for a in range(dim)]
        grid = np.meshgrid(*breaks, indexing="ij")
        vertices = np.stack([g.reshape(-1) for g in grid], axis=1)
        top = int(sum(space.degrees))
        with concrete_eval():
            tensors = _derivative_tensors(top, mapping, scimba.xp.asarray(vertices))
        tensors = [np.asarray(t) for t in tensors]  # (m, D, d, ..., d)
        n_out = tensors[0].shape[1]
        coefficients = np.zeros(space.n_per_dir + (n_out,))
        counts = [len(b) for b in breaks]
        for q in itertools.product(*(range(n + 1) for n in space.degrees)):
            axes = [a for a in range(dim) for _ in range(q[a])]
            values = tensors[sum(q)][(slice(None), slice(None), *axes)]
            for flat, value in enumerate(values):
                v = np.unravel_index(flat, counts)
                slot = tuple(
                    int(v[a]) * (space.degrees[a] + 1) + q[a] for a in range(dim)
                )
                coefficients[slot] = value
        return cls(space, coefficients, **kwargs)

    @classmethod
    def from_bspline_surface(
        cls, surface: Any, box: Any = (0.0, 1.0, 0.0, 1.0), **kwargs: Any
    ) -> FieldPatchMapping:
        """The B-spline field equal to ``surface`` restricted to a parameter box.

        Exact: the box edges are inserted as knots of multiplicity ``p`` and
        the knots rescaled to ``[0, 1]`` (what ``SplinePatchMapping`` does by
        an affine change of parameter).

        Args:
            surface: A :class:`~scimba_jax.mapping.bsplines.BSplineSurface`.
            box: ``(u0, u1, v0, v1)``.
            **kwargs: Passed to the constructor.

        Returns:
            The mapping.

        Raises:
            NotImplementedError: For a box cut out of a periodic direction.
        """
        knots = [np.asarray(surface.knots_u), np.asarray(surface.knots_v)]
        q = np.asarray(surface.control_points)
        box = np.asarray(box, dtype=float)
        periodic = list(surface.periodic)
        for axis in range(2):
            lo, hi = float(box[2 * axis]), float(box[2 * axis + 1])
            if (lo, hi) == (0.0, 1.0):
                continue
            if periodic[axis]:
                raise NotImplementedError(
                    "a sub-box of a periodic direction: clamp the surface first."
                )
            q = np.moveaxis(q, axis, 0)
            knots[axis], q = restrict(knots[axis], q, surface.degrees[axis], lo, hi)
            q = np.moveaxis(q, 0, axis)
        space = FieldSpace("bspline", surface.degrees, knots, periodic)
        return cls(space, q, **kwargs)


@functools.partial(scimba.jit, static_argnums=(0,))
def _derivative_tensors(top: int, mapping: Any, y: Any) -> list:
    """``[F, DF, ..., D^top F]`` at each point, in one compiled call."""
    out, current = [], mapping.forward
    for k in range(top + 1):
        out.append(scimba.vmap(current)(y))
        current = scimba.jacfwd(current)
    return out


def padded_fields(tree: Any) -> Any:
    """``tree`` with every concrete :class:`FieldPatchMapping` padded.

    The copies (:meth:`FieldSpace.padded`) give the same values, and patches
    of different sizes share one compiled program: for set-up kernels that
    take a mapping as a pytree argument.

    Args:
        tree: A pytree (a mapping, a mesh...).

    Returns:
        The same pytree.
    """

    def pad(node: Any) -> Any:
        if not isinstance(node, FieldPatchMapping) or not is_concrete(node):
            return node
        space, coefficients = node.space.padded(node.coefficients)
        return FieldPatchMapping(space, coefficients, node.n_newton)

    # the same object padded again by every set-up call (mapped_points per
    # patch side: 2 s of a JET multigrid set-up): kept while its leaves are
    leaves = scimba.tree_util.tree_leaves(tree)
    concrete = is_concrete(leaves)
    known = _PADDED.get(id(tree)) if concrete else None
    if (
        known is not None
        and known[0]() is tree
        and len(known[1]) == len(leaves)
        and all(a is b for a, b in zip(known[1], leaves))
    ):
        return known[2]
    out = scimba.tree_util.tree_map(
        pad, tree, is_leaf=lambda node: isinstance(node, FieldPatchMapping)
    )
    if concrete:
        try:
            _PADDED[id(tree)] = (weakref.ref(tree), leaves, out)
        except TypeError:  # no weak reference to this object
            pass
    return out


#: ``id(tree) -> (weak reference, leaves, padded copy)`` of :func:`padded_fields`.
_PADDED = BoundedCache(4096)
