r"""Second-order MUSCL reconstruction of the face states, on any mesh.

``FiniteVolumeScheme(reconstruction=MUSCLReconstruction(...))`` replaces the
two cell averages a numerical flux sees by point values at each face
quadrature point,

    u_f = u_K + phi_K grad u_K . (x_f - x_K),

with ``grad u_K`` a least-squares gradient over the face neighbours (exact
for a linear field on any mesh) and ``phi_K`` a slope limiter. The cell
averages, the flux and the conservative scatter are unchanged, so the scheme
stays conservative to round-off; the time scheme brings the second order in
time (``build_rk2_tableau``, Heun = SSPRK2, or ``build_ssprk3_tableau``).

Two families of limiters, both small static objects:

* scalar limiters (:class:`BarthJespersenLimiter`,
  :class:`VenkatakrishnanLimiter`): one ``phi_K`` per cell and variable, the
  smallest over the face points of the cell, so that no reconstructed value
  leaves the range of the cell and its face neighbours. Valid on any mesh.
* directional limiters (:class:`MinmodLimiter`, :class:`MCLimiter`,
  :class:`VanLeerLimiter`): one slope per axis, ``limit(backward, forward)``
  of the one-sided differences, on axis-aligned (Cartesian) cells.

The state is reconstructed in the conserved variables or in the primitive
ones of the model (``to_primitive`` / ``to_conserved`` of the conservative
PDE, the ``(rho, v, p)`` of Euler). With ``positivity=True`` a cell whose
reconstructed face states are not admissible (``pde.admissible``: positive
density and pressure for Euler) falls back to first order (``phi_K = 0``).

The structure (face-neighbour tables, the axis tables of the directional
limiters) is built once on the host by :meth:`MUSCLReconstruction.prepare`,
together with the geometric coefficients of the least-squares gradient; the
face states are then one vectorised pass over all cells and faces.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.utils.padded_batch import concrete_jit
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree

# ── Slope limiters ───────────────────────────────────────────────────────────


class AbstractSlopeLimiter(KeyEquality):
    """A slope limiter of a MUSCL reconstruction (static, equal by value)."""

    #: True for a per-axis limiter of one-sided differences.
    directional: bool = False

    def _eq_key(self) -> Any:
        return ()


class BarthJespersenLimiter(AbstractSlopeLimiter):
    r"""Barth and Jespersen (AIAA 89-0366): ``phi = min(1, Delta_max / delta)``.

    ``delta`` is the unlimited increment at a face point, ``Delta_max`` (or
    ``Delta_min`` when ``delta < 0``) the distance from the cell value to the
    largest (smallest) value of the cell and its face neighbours: the
    reconstruction creates no new extremum. Not differentiable, which can
    stall a steady-state residual (:class:`VenkatakrishnanLimiter` then).
    """

    def __call__(
        self,
        delta: scimba.xp.ndarray,
        d_max: scimba.xp.ndarray,
        d_min: scimba.xp.ndarray,
        size: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """``phi`` at every face point.

        Args:
            delta: Unlimited increments ``grad u . (x_f - x_K)``.
            d_max: ``max(neighbours) - u_K >= 0``, broadcast to ``delta``.
            d_min: ``min(neighbours) - u_K <= 0``, broadcast to ``delta``.
            size: The cell size ``|K|^(1/dim)`` (unused here).

        Returns:
            ``phi`` in ``[0, 1]``, the shape of ``delta``.
        """
        del size
        bound = scimba.xp.where(delta > 0.0, d_max, d_min)
        safe = scimba.xp.where(delta == 0.0, 1.0, delta)
        return scimba.xp.where(delta == 0.0, 1.0, scimba.xp.minimum(1.0, bound / safe))


class VenkatakrishnanLimiter(AbstractSlopeLimiter):
    r"""Venkatakrishnan (J. Comput. Phys. 118, 1995): a smooth Barth-Jespersen.

    ``phi = (D^2 + eps^2 + 2 delta D) / (D^2 + 2 delta^2 + delta D + eps^2)``
    with ``D = Delta_max`` or ``Delta_min`` on the side of ``delta`` and
    ``eps^2 = (k h)^3``, ``h = |K|^(1/dim)``. Differentiable, so a steady march
    converges further; ``eps`` lets small oscillations of size ``(k h)^(3/2)``
    through unlimited (smooth extrema are not clipped).

    Args:
        k: The constant ``K`` of the threshold (``K -> 0`` tends to
            Barth-Jespersen).
    """

    def __init__(self, k: float = 0.3):
        self.k = float(k)

    def _eq_key(self) -> Any:
        return self.k

    def __call__(
        self,
        delta: scimba.xp.ndarray,
        d_max: scimba.xp.ndarray,
        d_min: scimba.xp.ndarray,
        size: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """``phi`` at every face point (same arguments as Barth-Jespersen).

        Args:
            delta: Unlimited increments.
            d_max: ``max(neighbours) - u_K``.
            d_min: ``min(neighbours) - u_K``.
            size: The cell size ``|K|^(1/dim)``, broadcast to ``delta``.

        Returns:
            ``phi`` in ``[0, 1]``.
        """
        bound = scimba.xp.where(delta > 0.0, d_max, d_min)
        kh = self.k * size
        eps2 = kh * kh * kh
        numerator = bound * bound + eps2 + 2.0 * delta * bound
        denominator = bound * bound + 2.0 * delta * delta + delta * bound + eps2
        safe = scimba.xp.where(denominator == 0.0, 1.0, denominator)
        return scimba.xp.where(
            denominator == 0.0, 1.0, scimba.xp.minimum(1.0, numerator / safe)
        )


class _DirectionalLimiter(AbstractSlopeLimiter):
    """``limit(backward, forward)`` of the one-sided slopes along each axis."""

    directional = True

    def __call__(
        self, backward: scimba.xp.ndarray, forward: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The limited slope.

        Args:
            backward: ``(u_K - u_{K-1}) / dx``.
            forward: ``(u_{K+1} - u_K) / dx``.

        Returns:
            The slope, the shape of the inputs.

        Raises:
            NotImplementedError: In the base class.
        """
        raise NotImplementedError


class MinmodLimiter(_DirectionalLimiter):
    """``minmod(a, b)``: the smaller slope when both agree in sign, else 0."""

    def __call__(  # noqa: D102
        self, backward: scimba.xp.ndarray, forward: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        same = backward * forward > 0.0
        smaller = scimba.xp.where(
            scimba.xp.abs(backward) < scimba.xp.abs(forward), backward, forward
        )
        return scimba.xp.where(same, smaller, 0.0)


class MCLimiter(_DirectionalLimiter):
    """Van Leer's monotonized central limiter, ``minmod(2a, 2b, (a + b) / 2)``."""

    def __call__(  # noqa: D102
        self, backward: scimba.xp.ndarray, forward: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        same = backward * forward > 0.0
        size = scimba.xp.minimum(
            scimba.xp.minimum(
                2.0 * scimba.xp.abs(backward), 2.0 * scimba.xp.abs(forward)
            ),
            0.5 * scimba.xp.abs(backward + forward),
        )
        return scimba.xp.where(same, scimba.xp.sign(backward) * size, 0.0)


class VanLeerLimiter(_DirectionalLimiter):
    """Van Leer's harmonic limiter, ``2 a b / (a + b)`` when ``a b > 0``."""

    def __call__(  # noqa: D102
        self, backward: scimba.xp.ndarray, forward: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        same = backward * forward > 0.0
        total = scimba.xp.where(same, backward + forward, 1.0)
        return scimba.xp.where(same, 2.0 * backward * forward / total, 0.0)


# ── Host-side tables ─────────────────────────────────────────────────────────


def _cell_geometry(mesh: Any) -> tuple:
    """Centroids ``(n, dim)`` and measures ``(n,)`` of every cell.

    The centroid is ``int_K x / |K|`` by the cell quadrature (on a mapped or
    bilinear cell ``mesh.cell_centroid`` is the image of the reference centre,
    another point): the cell average of a linear field is its value there.
    """

    def one(cell):
        weights, points = mesh._local_weights_points(cell)
        return scimba.xp.sum(weights[:, None] * points, axis=0), scimba.xp.sum(weights)

    centroids, measures = scimba.vmap(one)(scimba.xp.arange(mesh.n_cells_total))
    return centroids / measures[:, None], measures


_cell_geometry_compiled = concrete_jit(_cell_geometry)


def _face_quadrature(mesh: Any, faces: Any) -> tuple:
    """``(weights (n_f, n_q), points (n_f, n_q, dim))`` of each face."""
    return scimba.vmap(mesh._local_weights_points_interface)(faces)


_face_quadrature_compiled = concrete_jit(_face_quadrature)


def face_neighbour_table(
    mesh: Any, ghost_inside: np.ndarray | None = None
) -> np.ndarray:
    """The face neighbours of every cell, ghosts included, padded with the cell.

    Args:
        mesh: A mesh with ``face_neighbors_numpy`` and ``internal_faces_idx``.
        ghost_inside: The cell behind each boundary face, in
            ``external_faces_idx`` order; ghost ``b`` is neighbour
            ``n_cells + b`` of that cell.

    Returns:
        ``(n_cells, max_neighbours)`` integers into the cells followed by the
        ghosts; a padded slot holds the cell's own index, so it adds a zero
        offset and a zero difference.

    Raises:
        NotImplementedError: For a mesh without host face tables.
    """
    if not hasattr(mesh, "face_neighbors_numpy"):
        raise NotImplementedError(
            f"MUSCL reconstruction needs host face tables; {type(mesh).__name__} "
            "has no face_neighbors_numpy"
        )
    n = int(mesh.n_cells_total)
    left, right = mesh.face_neighbors_numpy(np.asarray(mesh.internal_faces_idx))
    left, right = np.asarray(left, dtype=np.intp), np.asarray(right, dtype=np.intp)
    owner = np.concatenate([left, right])
    other = np.concatenate([right, left])
    if ghost_inside is not None and ghost_inside.size:
        owner = np.concatenate([owner, ghost_inside])
        other = np.concatenate([other, n + np.arange(ghost_inside.size, dtype=np.intp)])
    order = np.argsort(owner, kind="stable")
    owner, other = owner[order], other[order]
    degree = np.bincount(owner, minlength=n)
    width = max(int(degree.max()) if degree.size else 0, 1)
    table = np.repeat(np.arange(n, dtype=np.intp)[:, None], width, axis=1)
    start = np.concatenate([[0], np.cumsum(degree)[:-1]])
    slot = np.arange(owner.size) - start[owner]
    table[owner, slot] = other
    return table


def least_squares_coefficients(
    centroids: np.ndarray, neighbours: np.ndarray, inverse_distance: bool
) -> np.ndarray:
    r"""``C`` with ``grad u_K = sum_j C_Kj (u_j - u_K)``, weighted least squares.

    ``grad u_K`` minimises ``sum_j w_j (u_K + g . d_j - u_j)^2``,
    ``d_j = x_j - x_K``: ``g = M^+ sum_j w_j d_j (u_j - u_K)`` with
    ``M = sum_j w_j d_j d_j^T``. The pseudo-inverse covers a cell whose
    neighbours span fewer than ``dim`` directions (its gradient is then the
    least-norm one).

    Args:
        centroids: ``(n + n_ghosts, dim)``, the cells then the ghosts.
        neighbours: :func:`face_neighbour_table`.
        inverse_distance: ``w_j = 1 / |d_j|^2`` (else 1).

    Returns:
        ``(n, max_neighbours, dim)``.
    """
    offsets = centroids[neighbours] - centroids[: neighbours.shape[0], None, :]
    length2 = np.sum(offsets * offsets, axis=-1)
    present = length2 > 0.0
    if inverse_distance:
        weights = np.where(present, 1.0 / np.where(present, length2, 1.0), 0.0)
    else:
        weights = present.astype(float)
    normal = np.einsum("nm,nmi,nmj->nij", weights, offsets, offsets)
    return np.einsum(
        "nij,nm,nmj->nmi", np.linalg.pinv(normal, hermitian=True), weights, offsets
    )


def axis_neighbour_tables(
    centroids: np.ndarray, neighbours: np.ndarray, tolerance: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Backward and forward neighbours along each axis, for directional limiters.

    Args:
        centroids: ``(n + n_ghosts, dim)``, the cells then the ghosts.
        neighbours: :func:`face_neighbour_table`.
        tolerance: Allowed misalignment of a neighbour offset with an axis.

    Returns:
        ``(index (n, dim, 2), inverse_spacing (n, dim, 2))``; slot 0 is the
        backward neighbour, 1 the forward one (a ghost at a boundary). A
        missing one holds the cell itself and a zero inverse spacing, hence a
        zero slope.

    Raises:
        ValueError: If a neighbour is not along an axis, or two neighbours
            share an axis side (the cells are not axis-aligned).
    """
    n, dim = neighbours.shape[0], centroids.shape[1]
    index = np.repeat(np.arange(n, dtype=np.intp)[:, None, None], dim, axis=1)
    index = np.repeat(index, 2, axis=2)
    inverse = np.zeros((n, dim, 2))
    offsets = centroids[neighbours] - centroids[:n, None, :]
    length = np.linalg.norm(offsets, axis=-1)
    present = length > 0.0
    axis = np.argmax(np.abs(offsets), axis=-1)
    along = np.take_along_axis(offsets, axis[..., None], axis=-1)[..., 0]
    aligned = np.abs(along) >= (1.0 - tolerance) * length
    if np.any(present & ~aligned):
        raise ValueError(
            "directional slope limiters (minmod, MC, van Leer) need axis-aligned "
            "Cartesian cells; use BarthJespersenLimiter or VenkatakrishnanLimiter "
            "on this mesh"
        )
    cells, slots = np.nonzero(present)
    a = axis[cells, slots]
    side = (along[cells, slots] > 0.0).astype(np.intp)
    keys = (cells * dim + a) * 2 + side
    if np.unique(keys).size != keys.size:
        raise ValueError(
            "two face neighbours on the same side of an axis: directional slope "
            "limiters need a conforming Cartesian mesh"
        )
    index[cells, a, side] = neighbours[cells, slots]
    inverse[cells, a, side] = 1.0 / np.abs(along[cells, slots])
    return index, inverse


# ── The reconstruction ───────────────────────────────────────────────────────


class MUSCLReconstruction(KeyEquality, ScimbaPytree):
    r"""Piecewise-linear face states ``u_K + phi_K grad u_K . (x_f - x_K)``.

    Args:
        limiter: An :class:`AbstractSlopeLimiter`, or None for the unlimited
            least-squares reconstruction (exact on linear fields, oscillates at
            discontinuities). Barth-Jespersen by default.
        variables: ``"primitive"`` (the model's ``to_primitive``), ``"conserved"``,
            or None for primitive when the model defines them, else conserved.
        positivity: Fall back to first order in a cell whose reconstructed face
            states are not admissible (``pde.admissible``).
        inverse_distance: Weight the least-squares fit by ``1 / |x_j - x_K|^2``.

    Raises:
        ValueError: For an unknown ``variables``.
    """

    #: Set by :meth:`prepare`: geometry (children) and topology (aux_data).
    centroids: Any = None
    coefficients: Any = None
    sizes: Any = None
    axis_inverse: Any = None
    neighbours: Any = None
    axis_index: Any = None
    #: The boundary faces (``mesh.external_faces_idx``) and the cell behind each.
    ghost_faces: Any = None
    ghost_inside: Any = None
    #: ``x_q - x_K`` at every face point of every face slot of every cell
    #: ``(n_cells, n_slots, n_q, dim)`` (geometry, children; zero on a padded
    #: slot) and which slots hold a face (topology, aux_data).
    slot_offsets: Any = None
    slot_present: Any = None

    def __init__(
        self,
        limiter: AbstractSlopeLimiter | None = BarthJespersenLimiter(),  # noqa: B008
        variables: str | None = None,
        positivity: bool = True,
        inverse_distance: bool = True,
    ):
        if variables not in (None, "primitive", "conserved"):
            raise ValueError(
                f"variables is 'primitive', 'conserved' or None, not {variables!r}"
            )
        self.limiter = limiter
        self.variables = variables
        self.positivity = bool(positivity)
        self.inverse_distance = bool(inverse_distance)

    def _eq_key(self) -> Any:
        shape = None if self.neighbours is None else tuple(self.neighbours.shape)
        return (
            self.limiter,
            self.variables,
            self.positivity,
            self.inverse_distance,
            shape,
        )

    @property
    def directional(self) -> bool:
        """Whether the limiter works axis by axis."""
        return self.limiter is not None and self.limiter.directional

    @property
    def prepared(self) -> bool:
        """Whether :meth:`prepare` has run."""
        return self.neighbours is not None

    def prepare(self, mesh: Any, layout: Any = None) -> MUSCLReconstruction:
        """A copy holding the neighbour tables and the gradient coefficients.

        Runs once, on the host, when the scheme is built.

        Args:
            mesh: The finite-volume mesh.
            layout: The mesh's :class:`FVFaceLayout` (its face slots); built
                here when None.

        Returns:
            The prepared reconstruction.
        """
        from scimba_jax.linear_approximation.finite_volume.face_layout import (
            FVFaceLayout,
        )

        layout = FVFaceLayout(mesh) if layout is None else layout
        centroids, measures = _cell_geometry_compiled(mesh)
        centroids = np.asarray(scimba.device_get(centroids), dtype=float)
        measures = np.asarray(scimba.device_get(measures), dtype=float).reshape(-1)
        n_if = layout.n_interior
        faces = np.concatenate(
            [np.asarray(mesh.internal_faces_idx, dtype=np.intp), layout.exterior]
        )
        weights, points = (
            np.asarray(scimba.device_get(a), dtype=float)
            for a in _face_quadrature_compiled(mesh, scimba.xp.asarray(faces))
        )
        # Ghost cells mirrored through the boundary face centroids.
        b_weights, b_points = weights[n_if:], points[n_if:]
        face_centroids = np.sum(b_weights[..., None] * b_points, axis=1) / np.sum(
            b_weights, axis=1, keepdims=True
        )
        inside = layout.inside
        ghost_positions = 2.0 * face_centroids - centroids[inside]
        neighbours = face_neighbour_table(mesh, inside)
        extended = np.concatenate([centroids, ghost_positions])
        out = MUSCLReconstruction(
            self.limiter, self.variables, self.positivity, self.inverse_distance
        )
        out.neighbours = neighbours
        out.ghost_faces = layout.exterior
        out.ghost_inside = inside
        out.centroids = scimba.xp.asarray(centroids)
        out.sizes = scimba.xp.asarray(measures ** (1.0 / centroids.shape[1]))
        # The face points of every side (interior left, interior right,
        # boundary), placed in the slots of their cell.
        side_points = np.concatenate([points[:n_if], points[:n_if], points[n_if:]])
        offsets = np.zeros(
            (layout.n_cells, layout.n_slots) + side_points.shape[1:], dtype=float
        )
        offsets[layout.side_cell, layout.side_slot] = (
            side_points - centroids[layout.side_cell][:, None, :]
        )
        out.slot_offsets = scimba.xp.asarray(offsets)
        out.slot_present = layout.slot_present
        if self.directional:
            index, inverse = axis_neighbour_tables(extended, neighbours)
            out.axis_index = index
            out.axis_inverse = scimba.xp.asarray(inverse)
        else:
            out.coefficients = scimba.xp.asarray(
                least_squares_coefficients(extended, neighbours, self.inverse_distance)
            )
        return out

    # -- Traced part ---------------------------------------------------------

    def _conversions(self, pde: Any) -> tuple:
        """``(to_reconstructed, to_conserved)`` on single states."""
        primitive = self.variables == "primitive" or (
            self.variables is None and pde.has_primitive_variables
        )
        if primitive:
            return pde.to_primitive, pde.to_conserved
        return None, None

    @staticmethod
    def _map_states(fn: Any, states: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``fn`` on every state of ``(..., n_variables)``."""
        if fn is None:
            return states
        flat = states.reshape(-1, states.shape[-1])
        return scimba.vmap(fn)(flat).reshape(states.shape)

    def cell_gradients(self, q: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Gradients of the reconstructed variables, before the scalar limiter.

        Least squares, or the directional limiter's slopes axis by axis.

        Args:
            q: Cell values then ghost values ``(n_cells + n_ghosts, n_variables)``.

        Returns:
            ``(n_cells, n_variables, dim)``.
        """
        cells = q[: self.neighbours.shape[0]]
        if self.directional:
            backward = (
                cells[:, None, :] - q[self.axis_index[..., 0]]
            ) * self.axis_inverse[..., 0, None]
            forward = (
                q[self.axis_index[..., 1]] - cells[:, None, :]
            ) * self.axis_inverse[..., 1, None]
            return scimba.xp.swapaxes(self.limiter(backward, forward), 1, 2)
        differences = q[self.neighbours] - cells[:, None, :]
        # A product and a sum over the neighbours rather than an einsum: a
        # batched dot of tiny matrices is a library call per cell on XLA CPU.
        return scimba.xp.sum(
            self.coefficients[:, :, None, :] * differences[:, :, :, None], axis=1
        )

    def ghost_values(
        self, q: scimba.xp.ndarray, to_rec: Any, ghosts: Sequence[tuple]
    ) -> tuple:
        """The ghost values in the reconstructed variables, ``(n_ghosts, n_v)``.

        Args:
            q: Cell values in the reconstructed variables.
            to_rec: The conversion of a conserved state, or None.
            ghosts: ``(slots, states, at_face)`` per boundary part: positions
                in ``ghost_faces``, conserved exterior states, and whether
                a state is a value AT the face (Dirichlet: the ghost cell is
                ``2 g - u_K``) or the mirror cell itself (wall, transmissive).
                A boundary face without a condition gets ``u_K``.

        Returns:
            ``(for_gradients, for_range)`` in the order of ``ghost_faces``: the
            ghost cells, and the values a scalar limiter keeps the faces
            between (``g`` itself for a Dirichlet face: ``2 g - u_K`` would
            widen the range past the data).
        """
        inside = q[self.ghost_inside]
        cells, bounds = inside, inside
        for slots, states, at_face in ghosts:
            exterior = self._map_states(to_rec, states)
            bounds = scimba.at(bounds)[slots].set(exterior)
            if at_face:
                exterior = 2.0 * exterior - inside[slots]
            cells = scimba.at(cells)[slots].set(exterior)
        return cells, bounds

    def cell_states(
        self,
        pde: Any,
        dofsl: scimba.xp.ndarray,
        ghosts: Sequence[tuple] = (),
    ) -> scimba.xp.ndarray:
        """Conserved reconstructed states at the face points of every cell slot.

        Cell by cell: the increments, the limiter (the smallest ``phi`` over
        the slots of the cell) and the positivity fallback are reductions over
        the slots of each cell, with no scatter.

        Args:
            pde: The conservative PDE (conversions, admissibility).
            dofsl: Cell averages ``(n_cells, n_variables)``.
            ghosts: The boundary data of :meth:`ghost_values`.

        Returns:
            ``(n_cells, n_slots, n_q, n_variables)``; a padded slot holds the
            cell's own state (never read).
        """
        to_rec, to_cons = self._conversions(pde)
        q = self._map_states(to_rec, dofsl)
        ghost_cells, ghost_bounds = self.ghost_values(q, to_rec, ghosts)
        gradients = self.cell_gradients(scimba.xp.concatenate([q, ghost_cells]))
        n_cells, n_variables = q.shape
        # Elementwise rather than an einsum: ``dim`` is 1 to 3, and XLA fuses
        # the product with what follows.
        increments = scimba.xp.sum(
            gradients[:, None, None, :, :] * self.slot_offsets[:, :, :, None, :],
            axis=-1,
        )
        if self.limiter is not None and not self.directional:
            # The cell itself is in the range (a full row has no padded slot).
            around = scimba.xp.concatenate([q, ghost_bounds])[self.neighbours]
            d_max = scimba.xp.maximum(scimba.xp.max(around, axis=1) - q, 0.0)
            d_min = scimba.xp.minimum(scimba.xp.min(around, axis=1) - q, 0.0)
            # A padded slot has a zero offset, hence phi = 1 there.
            limited = self.limiter(
                increments,
                d_max[:, None, None, :],
                d_min[:, None, None, :],
                self.sizes[:, None, None, None],
            )
            phi = scimba.xp.min(limited.reshape(n_cells, -1, n_variables), axis=1)
            increments = increments * phi[:, None, None, :]
        states = self._map_states(to_cons, q[:, None, None, :] + increments)
        if not self.positivity:
            return states
        # A cell with an inadmissible face state falls back to its average on
        # every face: the flux stays single valued, hence conservative.
        ok = scimba.vmap(pde.admissible)(states.reshape(-1, n_variables))
        ok = scimba.xp.where(
            self.slot_present[:, :, None], ok.reshape(states.shape[:3]), True
        )
        good = scimba.xp.all(ok.reshape(n_cells, -1), axis=1)
        return scimba.xp.where(
            good[:, None, None, None], states, dofsl[:, None, None, :]
        )
