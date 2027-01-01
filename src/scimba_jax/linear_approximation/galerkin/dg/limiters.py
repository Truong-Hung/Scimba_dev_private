r"""Limiters of the DG state, applied by the time schemes after every stage.

A limiter is ``dofsl -> dofsl``, cell by cell, vectorised over all cells. It is
built in two steps: :meth:`AbstractLimiter.prepare` evaluates once, on the host,
whatever it needs from the space (basis values at check points, the weights of
the cell mean) and returns a prepared copy holding them as arrays;
:meth:`AbstractLimiter.__call__` is then traceable and reads arrays only.
``TimeDiscreteDGscheme(limiter=...)`` prepares it before the time loop and
applies it to the initial state and after every stage.

:class:`PositivityLimiter` is the scaling limiter of Zhang and Shu (J. Comput.
Phys. 229, 2010, 3091-3120; 8918-8934): per cell ``u <- ubar + theta (u - ubar)``
with the largest ``theta`` in ``[0, 1]`` that keeps every constraint above
``eps`` at every check point, the cell mean ``ubar`` unchanged. Slope limiters
(minmod, TVB) and WENO limiters are other :class:`AbstractLimiter` subclasses
with the same two methods (not written yet).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.utils.padded_batch import concrete_jit
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree

# ── Constraints ──────────────────────────────────────────────────────────────


class AbstractConstraint(KeyEquality):
    """A scalar function ``g`` of the state whose superlevel set is admissible.

    ``g(u) >= eps`` is required; ``g`` must be concave (its superlevel sets
    convex), or linear for the closed-form scaling.

    ``__call__`` takes states of shape ``(..., n_variables)`` and returns
    ``(...)``. Equal by value: a constraint sits in the scheme's ``aux_data``.
    """

    #: True for an affine ``g``: ``theta`` in closed form, else by bisection.
    linear: bool = False

    def __call__(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``g(u)``, over the last axis of ``u``."""
        raise NotImplementedError


class ComponentConstraint(AbstractConstraint):
    """``g(u) = u[index]``: one component (a density, a water height) positive.

    Args:
        index: The component.
    """

    linear = True

    def __init__(self, index: int):
        self.index = int(index)

    def __call__(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:  # noqa: D102
        return u[..., self.index]

    def _eq_key(self) -> Any:
        return self.index


class LinearConstraint(AbstractConstraint):
    """``g(u) = a . u + b``.

    Args:
        coefficients: ``a``, one per variable.
        offset: ``b``.
    """

    linear = True

    def __init__(self, coefficients: Sequence[float], offset: float = 0.0):
        self.coefficients = tuple(float(a) for a in coefficients)
        self.offset = float(offset)

    def __call__(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:  # noqa: D102
        a = scimba.xp.asarray(self.coefficients, dtype=u.dtype)
        return u @ a + self.offset

    def _eq_key(self) -> Any:
        return (self.coefficients, self.offset)


class ConcaveConstraint(AbstractConstraint):
    """A concave ``g`` given as a function (a pressure, an internal energy).

    Args:
        fn: ``u -> g(u)`` over the last axis of ``u``, concave where the
            previous constraints hold. Compared by identity: a module-level
            function keeps one compiled loop across rebuilt schemes.
    """

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, u: scimba.xp.ndarray) -> scimba.xp.ndarray:  # noqa: D102
        return self.fn(u)

    def _eq_key(self) -> Any:
        return self.fn


class QuadraticConstraint(ConcaveConstraint):
    """A concave ``g`` such that ``u[weight_index] g(u)`` is a quadratic polynomial.

    The Euler pressure is one: ``rho p / (gamma - 1) = rho E - |rho v|^2 / 2``.
    Along the segment ``u(t) = ubar + t (u - ubar)`` of a check point the
    weight is affine and ``q(t) = w(t) (g(u(t)) - eps)`` is a quadratic in
    ``t``, read off ``g`` at ``t = 0, 1/2, 1``: ``theta`` is then its root, in
    closed form, instead of a bisection. The weight must be positive at the
    check points once the earlier constraints hold (a density).

    Args:
        fn: ``u -> g(u)`` over the last axis of ``u``. Compared by identity.
        weight_index: The component ``w`` of the state.
    """

    def __init__(self, fn: Callable, weight_index: int):
        super().__init__(fn)
        self.weight_index = int(weight_index)

    def _eq_key(self) -> Any:
        return (self.fn, self.weight_index)


#: Relative step back from the root of the closed-form crossing, so that
#: round-off does not land the scaled point just below ``eps`` (the bisection
#: leaves ``2^-30`` on the feasible side for the same reason).
_ROOT_MARGIN = 1e-10


def _quadratic_crossing(
    g: QuadraticConstraint,
    mean: scimba.xp.ndarray,
    current: scimba.xp.ndarray,
    eps: scimba.xp.ndarray,
) -> tuple:
    """``t`` per check point from the root of ``q(t)``, and where it is verified.

    Args:
        g: The constraint.
        mean: The cell means ``(c, v)``.
        current: The check-point states ``(c, p, v)``.
        eps: The threshold per cell ``(c,)``.

    Returns:
        ``(t, ok)``, both ``(c, p)``: ``ok`` where ``g(u(t)) >= eps`` holds at
        the returned ``t`` and the root was found in ``[0, 1]``.
    """
    k = g.weight_index
    direction = current - mean[:, None, :]
    half = mean[:, None, :] + 0.5 * direction
    w0 = mean[:, None, k]
    w1 = current[..., k]
    q0 = w0 * (g(mean)[:, None] - eps[:, None])
    q1 = w1 * (g(current) - eps[:, None])
    qh = 0.5 * (w0 + w1) * (g(half) - eps[:, None])
    # q(t) = q0 + b t + a t^2 through the three values.
    a = 2.0 * (q1 - 2.0 * qh + q0)
    b = 4.0 * qh - 3.0 * q0 - q1
    disc = scimba.xp.sqrt(scimba.xp.maximum(b * b - 4.0 * a * q0, 0.0))
    # The two roots without cancellation: qq / a and q0 / qq.
    qq = -0.5 * (b + scimba.xp.where(b >= 0.0, disc, -disc))
    safe_qq = scimba.xp.where(qq == 0.0, 1.0, qq)
    safe_a = scimba.xp.where(a == 0.0, 1.0, a)
    r_small = scimba.xp.where(qq == 0.0, -1.0, q0 / safe_qq)
    r_large = scimba.xp.where(a == 0.0, -1.0, qq / safe_a)

    def inside(r):
        return (r >= 0.0) & (r <= 1.0)

    # q0 > 0 > q(1) at a bad point: one root in (0, 1).
    found = (q0 > 0.0) & (inside(r_small) | inside(r_large))
    t = scimba.xp.where(inside(r_small), r_small, r_large)
    t = scimba.xp.where(found, scimba.xp.clip(t, 0.0, 1.0), 0.0) * (1.0 - _ROOT_MARGIN)
    ok = found & (g(mean[:, None, :] + t[..., None] * direction) >= eps[:, None])
    return t, ok


# ── Limiters ─────────────────────────────────────────────────────────────────


class AbstractLimiter(KeyEquality, ScimbaPytree):
    """A map of the DG DOFs applied after every stage of a DG time scheme.

    Static configuration (Python values, compared by value) plus, once
    prepared, the arrays it reads (pytree children). Subclasses implement
    :meth:`_eq_key`, and :meth:`prepare` when they read the space.
    """

    def prepare(self, variables: Any) -> AbstractLimiter:
        """A copy holding, as arrays, what :meth:`__call__` reads from the space.

        Runs once, on the host, before the time loop (``_before_solve``).

        Args:
            variables: The DG space (mesh and basis).

        Returns:
            The prepared limiter (this one if there is nothing to prepare).
        """
        return self

    @property
    def prepared(self) -> bool:
        """Whether :meth:`prepare` has run (or was not needed)."""
        return True

    def __call__(self, dofsl: scimba.xp.ndarray, ctx: Any) -> scimba.xp.ndarray:
        """The limited DOFs, same layout.

        Traceable, vectorised over all cells, batchable with ``vmap``.

        Args:
            dofsl: The DOFs ``(n_cells, nb_basis, n_variables)``, or flat.
            ctx: The :class:`StepTransformContext` of the stage (or None).

        Returns:
            The limited DOFs.

        Raises:
            NotImplementedError: In the abstract class.
        """
        raise NotImplementedError


def _tensor_degree(nb_basis: int, dim: int) -> int | None:
    """``p`` when ``nb_basis == (p + 1)^dim``, else None."""
    p = round(nb_basis ** (1.0 / dim)) - 1
    return p if (p + 1) ** dim == nb_basis else None


def _lobatto_interior(n_points: int) -> np.ndarray:
    """The interior Gauss-Lobatto nodes on ``[0, 1]`` of an ``n_points`` rule."""
    if n_points <= 2:
        return np.zeros(0)
    # Interior nodes: the roots of P'_{n-1} on [-1, 1].
    legendre = np.polynomial.legendre.Legendre.basis(n_points - 1)
    roots = np.sort(np.real(legendre.deriv().roots()))
    return 0.5 * (roots + 1.0)


def check_points(mesh: Any, degree: int | None, zhang_shu_points: bool) -> tuple:
    """Unit-cell check points of a hypercube mesh, and how many are volume points.

    The volume quadrature points first (their weights give the cell mean), then
    the quadrature points of the ``2 dim`` faces, then (``zhang_shu_points``)
    the interior nodes of the tensor Gauss-Lobatto x Gauss sets of Zhang and
    Shu: in direction ``a``, ``N = ceil((degree + 3) / 2)`` Gauss-Lobatto nodes
    times the 1D quadrature points in the other directions. The face points are
    the Lobatto end nodes, already listed.

    Args:
        mesh: The mesh (its ``ref_quad`` on ``[0, 1]^dim``).
        degree: The tensor degree of the basis, or None (no Lobatto points).
        zhang_shu_points: Whether to add the interior Lobatto points.

    Returns:
        ``(points (n_points, dim), volume_weights (n_volume,))``.
    """
    ref = mesh.ref_quad
    dim = mesh.dim
    volume = np.asarray(ref.volumic_points, dtype=float).reshape(-1, dim)
    weights = np.asarray(ref.volumic_weights, dtype=float).reshape(-1)
    faces = np.asarray(ref.surfacic_points, dtype=float).reshape(-1, dim)
    parts = [volume, faces]
    points_1d = getattr(ref, "points_1d", None)
    if zhang_shu_points and degree is not None and points_1d is not None:
        lobatto = _lobatto_interior(int(np.ceil((degree + 3) / 2)))
        gauss = np.asarray(points_1d, dtype=float).reshape(-1)
        for axis in range(dim):
            if lobatto.size == 0:
                break
            axes = [gauss] * dim
            axes[axis] = lobatto
            grids = np.meshgrid(*axes, indexing="ij")
            parts.append(np.stack([g.reshape(-1) for g in grids], axis=-1))
    return np.concatenate(parts, axis=0), weights


def _cell_tables(
    variables: Any, points: scimba.xp.ndarray, weights: scimba.xp.ndarray
) -> tuple:
    """Basis values at the check points, mean weights, coefficients of ``1``.

    Args:
        variables: The DG space.
        points: The unit-cell check points, volume points first.
        weights: The unit-cell volume quadrature weights.

    Returns:
        ``values (c, p, nb, v)``, ``mean (c, nb, v)``, ``ones (c, nb, v)``.
    """
    mesh = variables.mesh
    basis = variables.trial_basis
    n_volume = weights.shape[0]
    # The full rule, zero weights at the extra points: one mapped point set.
    full = (
        points,
        scimba.xp.concatenate([weights, scimba.xp.zeros(points.shape[0] - n_volume)]),
    )
    x_hat = points if unit_cell_quad_points(mesh) is not None else None

    def one(idx):
        w, x = mesh._local_weights_points(idx, full)
        if x_hat is None:
            b = scimba.vmap(lambda p: basis_values(basis, idx, p, None)[0])(x)
        else:
            b = scimba.vmap(lambda p, h: basis_values(basis, idx, p, h)[0])(x, x_hat)
        wv = w[:n_volume]
        bv = b[:n_volume]
        mean = scimba.xp.einsum("q,qiv->iv", wv, bv) / scimba.xp.sum(wv)
        # Coefficients of the constant 1 per variable: M a = (1, phi_i).
        mass = scimba.xp.einsum("q,qiv,qjv->vij", wv, bv, bv)
        rhs = scimba.xp.einsum("q,qiv->vi", wv, bv)
        ones = scimba.xp.linalg.solve(mass, rhs[..., None])[..., 0].T
        return b, mean, ones

    return scimba.vmap(one)(scimba.xp.arange(mesh.n_cells_total))


_cell_tables_compiled = concrete_jit(_cell_tables)


def _compress(table: np.ndarray, rtol: float = 1e-12) -> np.ndarray:
    """Drop the cell axis (0) or the variable axis (-1) when they do not vary.

    Equal up to ``rtol`` of the table's scale (the round-off of the per-cell
    mass solves is ~1e-14): a Cartesian mesh with a Taylor basis, or a vector
    basis whose components share their shape functions, store one cell or one
    variable.
    """
    scale = max(float(np.max(np.abs(table))), 1e-300)
    tol = rtol * scale
    if table.shape[0] > 1 and np.max(np.abs(table - table[:1])) <= tol:
        table = table[:1]
    if table.shape[-1] > 1 and np.max(np.abs(table - table[..., :1])) <= tol:
        table = table[..., :1]
    return table


def _contract(table: scimba.xp.ndarray, dofs: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``sum_i table[c, ..., i, v] dofs[c, i, v]`` with a possibly shared c or v.

    ``table`` is ``(c or 1, [p,] nb, v or 1)``; the result ``(c, [p,] v)``.
    """
    shared_cell = table.shape[0] == 1
    shared_var = table.shape[-1] == 1
    t = table[0] if shared_cell else table
    if t.ndim == (3 if shared_cell else 4):  # point axis present
        spec = ("pi" if shared_cell else "cpi") + ("" if shared_var else "v")
        return scimba.xp.einsum(
            f"{spec},civ->cpv", t if not shared_var else t[..., 0], dofs
        )
    spec = ("i" if shared_cell else "ci") + ("" if shared_var else "v")
    return scimba.xp.einsum(f"{spec},civ->cv", t if not shared_var else t[..., 0], dofs)


class PositivityLimiter(AbstractLimiter):
    r"""Zhang-Shu scaling limiter for any system with a convex admissible set.

    Per cell, ``u <- ubar + theta (u - ubar)`` with ``ubar`` the cell mean and
    ``theta`` in ``[0, 1]`` the largest keeping ``g_k(u) >= eps`` at every check
    point for every constraint ``g_k``, taken in order (each scaling keeps the
    earlier constraints: their superlevel sets are convex and hold ``ubar``).
    Linear ``g``: ``theta = (g(ubar) - eps) / (g(ubar) - min_x g(u(x)))`` in
    closed form; concave ``g``: the crossing of each check point's segment by a
    fixed number of bisection steps, no branch on values; the feasible end of
    the bracket is kept, so fewer steps only limit a little more. The cell mean is
    unchanged, so mass is conserved to round-off. A cell already admissible
    at every check point is returned bit for bit.

    Check points (:func:`check_points`): the cell quadrature points, the face
    quadrature points (the traces the numerical flux reads) and, with
    ``zhang_shu_points``, the interior Gauss-Lobatto x Gauss points of Zhang
    and Shu, whose union with the face points is the set on which the mean is
    a convex combination of point values; that is what makes the means of the
    next step admissible under the CFL condition of the scheme.

    A cell whose mean is itself inadmissible (``g(ubar) < eps``; Zhang and Shu
    exclude it by the CFL condition) gets ``theta`` from the threshold
    ``min(eps, g(ubar))``, as in the paper: if ``g(ubar) <= 0`` the cell is set
    to its mean (``theta = 0``) and stays inadmissible; the limiter never
    produces a non-finite value from finite DOFs.

    The cell mean is computed with the basis of the space (quadrature of the
    cell), so a Taylor or Lagrange basis works alike; ``ubar`` is put back on
    the DOFs through the coefficients of the constant function.

    Args:
        constraints: :class:`AbstractConstraint` objects, or plain callables
            (treated as concave).
        eps: The lower bound on every constraint.
        n_bisection: Bisection steps for a concave constraint (``2^-30`` in
            ``t``: the over-limiting it leaves is negligible, and each step costs
            one evaluation of the constraint at every check point).
        zhang_shu_points: Add the interior Gauss-Lobatto x Gauss check points.
    """

    #: Set by :meth:`prepare` (pytree children once set).
    values: Any = None
    mean_weights: Any = None
    ones: Any = None
    #: Number of cells of the prepared space (to read a flat DOF vector).
    n_cells: int = 0

    def __init__(
        self,
        constraints: Sequence[AbstractConstraint | Callable],
        eps: float = 1e-13,
        n_bisection: int = 30,
        zhang_shu_points: bool = True,
    ):
        self.constraints = tuple(
            c if isinstance(c, AbstractConstraint) else ConcaveConstraint(c)
            for c in constraints
        )
        self.eps = float(eps)
        self.n_bisection = int(n_bisection)
        self.zhang_shu_points = bool(zhang_shu_points)

    def _eq_key(self) -> Any:
        return (
            self.constraints,
            self.eps,
            self.n_bisection,
            self.zhang_shu_points,
            None if self.values is None else tuple(self.values.shape),
            self.n_cells,
        )

    @property
    def prepared(self) -> bool:  # noqa: D102
        return self.values is not None

    def prepare(self, variables: Any) -> PositivityLimiter:
        """Basis values at the check points, the mean weights, the constant.

        Args:
            variables: The DG space.

        Returns:
            A prepared copy.
        """
        mesh = variables.mesh
        degree = _tensor_degree(variables.trial_basis.nb_basis, mesh.dim)
        points, weights = check_points(mesh, degree, self.zhang_shu_points)
        values, mean, ones = _cell_tables_compiled(
            variables, scimba.xp.asarray(points), scimba.xp.asarray(weights)
        )
        out = PositivityLimiter(
            self.constraints, self.eps, self.n_bisection, self.zhang_shu_points
        )
        out.values = scimba.xp.asarray(_compress(np.asarray(scimba.device_get(values))))
        out.mean_weights = scimba.xp.asarray(
            _compress(np.asarray(scimba.device_get(mean)))
        )
        out.ones = scimba.xp.asarray(_compress(np.asarray(scimba.device_get(ones))))
        out.n_cells = int(mesh.n_cells_total)
        return out

    def cell_means(self, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The mean of every cell, ``(n_cells, n_variables)``.

        Args:
            dofsl: The DOFs ``(n_cells, nb_basis, n_variables)``.

        Returns:
            The means.
        """
        return _contract(self.mean_weights, dofsl)

    def point_values(self, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The state at every check point, ``(n_cells, n_points, n_variables)``.

        Args:
            dofsl: The DOFs ``(n_cells, nb_basis, n_variables)``.

        Returns:
            The values.
        """
        return _contract(self.values, dofsl)

    def thetas(self, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The scaling factor of every cell, ``(n_cells,)`` (1: untouched).

        Args:
            dofsl: The DOFs ``(n_cells, nb_basis, n_variables)``.

        Returns:
            ``theta`` per cell.
        """
        mean = self.cell_means(dofsl)
        current = self.point_values(dofsl)
        theta = scimba.xp.ones(mean.shape[0], dtype=dofsl.dtype)
        for g in self.constraints:
            g_mean = g(mean)
            eps = scimba.xp.minimum(self.eps, g_mean)
            g_points = g(current)
            bad = g_points < eps[:, None]
            if g.linear:
                gap = g_mean[:, None] - g_points
                safe = scimba.xp.where(bad, gap, 1.0)
                t = scimba.xp.where(bad, (g_mean - eps)[:, None] / safe, 1.0)
            else:
                # Skipped when no point anywhere is bad (most stages of a
                # run); under vmap the cond becomes a select of both.
                t = scimba.lax.cond(
                    scimba.xp.any(bad),
                    lambda: scimba.xp.where(
                        bad, self._crossing(g, mean, current, eps, bad), 1.0
                    ),
                    lambda: scimba.xp.ones_like(g_points),
                )
            t_cell = scimba.xp.clip(scimba.xp.min(t, axis=1), 0.0, 1.0)
            # A non-positive mean: nothing between it and the points is
            # admissible; the cell is set to its mean.
            t_cell = scimba.xp.where(g_mean > 0.0, t_cell, 0.0)
            theta = theta * t_cell
            current = mean[:, None, :] + t_cell[:, None, None] * (
                current - mean[:, None, :]
            )
        return theta

    def _crossing(
        self,
        g: AbstractConstraint,
        mean: scimba.xp.ndarray,
        current: scimba.xp.ndarray,
        eps: scimba.xp.ndarray,
        bad: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Largest feasible ``t`` per check point: closed form, else bisection.

        A :class:`QuadraticConstraint` gets the root of its quadratic; the
        bisection runs only if that root fails its check at some bad point
        (round-off, an inadmissible mean), and only there its value is used.
        """
        if not isinstance(g, QuadraticConstraint):
            return self._bisect(g, mean, current, eps)
        t, ok = _quadratic_crossing(g, mean, current, eps)
        ok = ok | ~bad
        return scimba.lax.cond(
            scimba.xp.all(ok),
            lambda: t,
            lambda: scimba.xp.where(ok, t, self._bisect(g, mean, current, eps)),
        )

    def _bisect(
        self,
        g: AbstractConstraint,
        mean: scimba.xp.ndarray,
        current: scimba.xp.ndarray,
        eps: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Largest ``t`` with ``g(mean + t (u - mean)) >= eps`` at each point.

        Bisection keeps the feasible end ``lo``. A regula falsi (Illinois) was
        tried and dropped: after the density step a point sits at
        ``rho = eps``, where the pressure falls like ``-1/rho`` and the chord
        steps stall (``theta = 1e-9`` instead of 0.985 after 8 steps).
        """
        direction = current - mean[:, None, :]
        lo = scimba.xp.zeros(current.shape[:2], dtype=current.dtype)
        hi = scimba.xp.ones_like(lo)

        def step(_, bounds):
            lo, hi = bounds
            mid = 0.5 * (lo + hi)
            ok = g(mean[:, None, :] + mid[..., None] * direction) >= eps[:, None]
            return scimba.xp.where(ok, mid, lo), scimba.xp.where(ok, hi, mid)

        lo, _ = scimba.lax.fori_loop(0, self.n_bisection, step, (lo, hi))
        return lo

    def __call__(self, dofsl: scimba.xp.ndarray, ctx: Any = None) -> scimba.xp.ndarray:
        """The limited DOFs (see the class docstring).

        Args:
            dofsl: The DOFs ``(n_cells, nb_basis, n_variables)``, or flat.
            ctx: Unused (the stage context).

        Returns:
            The limited DOFs, in the layout of ``dofsl``.

        Raises:
            RuntimeError: If the limiter was not prepared.
        """
        if not self.prepared:
            raise RuntimeError(
                "PositivityLimiter.prepare(variables) must run first; the DG time "
                "schemes do it in _before_solve."
            )
        shape = dofsl.shape
        dofs = dofsl.reshape(self.n_cells, self.values.shape[-2], -1)
        theta = self.thetas(dofs)
        mean = self.cell_means(dofs)
        ones = self.ones[0] if self.ones.shape[0] == 1 else self.ones
        constant = ones * mean[:, None, :]
        limited = constant + theta[:, None, None] * (dofs - constant)
        # Untouched cells bit for bit (theta == 1 would still round).
        out = scimba.xp.where((theta < 1.0)[:, None, None], limited, dofs)
        return out.reshape(shape)
