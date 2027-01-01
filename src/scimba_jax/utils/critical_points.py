"""Critical points of a scalar field given as a smooth function of ``x``.

For any field a space hands out as a function (a network, a kernel
expansion, a spline): seeds on a grid, then Newton on ``grad f = 0`` with the
exact Hessian (automatic differentiation). Piecewise-polynomial fields (FEM,
DG), whose gradient jumps across cells, are searched cell by cell instead
(:func:`~scimba_jax.linear_approximation.variables.critical_points.
cellwise_critical_points`).
"""

import functools
from typing import Any, Callable, NamedTuple

import numpy as np

import scimba


class CriticalPoints(NamedTuple):
    """Candidate critical points of a scalar field.

    Args:
        x: ``(n, dim)`` positions.
        value: ``(n,)`` the field there.
        found: ``(n,)`` the candidates that are critical points.
        saddle: ``(n,)`` saddles (``det H < 0`` in 2D); the others found are
            extrema.
        hessian: ``(n, dim, dim)`` the Hessians, or None.
        cell: ``(n,)`` the cell of each point (cell-wise search), or None.
        x_hat: ``(n, dim)`` their unit-cell coordinates, or None.
    """

    x: Any
    value: Any
    found: Any
    saddle: Any
    hessian: Any = None
    cell: Any = None
    x_hat: Any = None


def grid_critical_points(
    fn: Callable[[Any], Any],
    lo: Any,
    hi: Any,
    spacing: float,
    inside: Callable[[Any], Any] | None = None,
    n_newton: int = 30,
    n_seeds: int = 64,
    tol: float = 1e-8,
    seeds: Any = None,
    compiled: bool = False,
    params: Any = None,
    inside_params: Any = None,
) -> CriticalPoints:
    """The non-degenerate critical points of a smooth 2D field in a box.

    Seeds: the local minima of ``|grad f|^2`` on a grid of the box (inside
    the region, if given), the ``n_seeds`` smallest; Newton steps clipped to
    the grid step, so that a seed cannot jump to another point. Kept:
    converged (gradient below ``tol`` times the grid's median), inside, not
    degenerate, found once. Jittable: the grid's shape depends on the box and
    the step only.

    Args:
        fn: ``(2,) -> ()``.
        lo: ``(2,)`` lower corner of the box (numpy).
        hi: ``(2,)`` upper corner.
        spacing: The grid step.
        inside: ``(n, 2) -> (n,)`` booleans, the region; None: the box.
        n_newton: Newton steps.
        n_seeds: How many seeds are polished.
        tol: Convergence threshold, relative to the median gradient.
        seeds: ``(k, 2)`` points polished too, whatever the grid ranks (a
            point known to be near a critical point: the grid may rank a
            rough field's spurious minima of ``|grad f|^2`` first).
        compiled: Run the search as one compiled program, ``fn`` and
            ``inside`` its static arguments (keyed by identity): for a field
            searched once (a set-up). A fresh closure per call would compile
            at every call; by default the search runs eagerly.
        params: The field's data: ``fn(x, params)`` (a pytree, an argument
            of the compiled program): fields of one structure (one spline
            space, other coefficients) share one program. None: ``fn(x)``.
        inside_params: The same for ``inside``: ``inside(x, inside_params)``.

    Returns:
        The candidates, with their Hessians.
    """
    h = float(spacing)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    axes = [np.arange(lo[k], hi[k] + h, h) for k in range(2)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    shape = tuple(int(n) for n in grid.shape[:2])
    points = scimba.xp.asarray(grid.reshape(-1, 2))
    if seeds is not None:
        seeds = scimba.xp.asarray(seeds, dtype=points.dtype).reshape(-1, 2)
    options = dict(
        fn=fn,
        inside=inside,
        shape=shape,
        h=h,
        n_newton=int(n_newton),
        n_seeds=int(n_seeds),
        tol=float(tol),
        params=params,
        inside_params=inside_params,
    )
    if not compiled:
        return _search(points, seeds, **options)
    try:
        hash((fn, inside))
    except TypeError:  # an unhashable callable: evaluated as it comes
        return _search(points, seeds, **options)
    # one compiled program (eager, the seeding and the vmapped Newton
    # compiled op by op: NOTES)
    try:
        return _compiled_search(points, seeds, **options)
    except Exception:  # noqa: BLE001
        # a callable that reads concrete values (numpy): evaluated as it comes,
        # which raises again if the error was not that
        return _search(points, seeds, **options)


def _search(
    points: Any,
    seeds: Any,
    fn: Callable,
    inside: Callable | None,
    shape: tuple,
    h: float,
    n_newton: int,
    n_seeds: int,
    tol: float,
    params: Any = None,
    inside_params: Any = None,
) -> CriticalPoints:
    """The search of :func:`grid_critical_points` on its grid ``points``."""
    xp = scimba.xp
    if params is not None:
        fn = functools.partial(_with_params, fn, params)
    if inside is not None and inside_params is not None:
        inside = functools.partial(_with_params, inside, inside_params)
    gradient, hessian = scimba.grad(fn), scimba.hessian(fn)

    def region(x):
        return xp.ones(x.shape[0], bool) if inside is None else inside(x)

    in_region = region(points).reshape(shape)
    g2 = xp.sum(scimba.vmap(gradient)(points) ** 2, -1).reshape(shape)
    g2 = xp.where(in_region, g2, xp.inf)
    padded = xp.pad(g2, 1, constant_values=xp.inf)
    neighbours = xp.stack(
        [
            padded[1 + i : 1 + i + shape[0], 1 + j : 1 + j + shape[1]]
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (i, j) != (0, 0)
        ]
    )
    score = xp.where(in_region & xp.all(g2 <= neighbours, axis=0), g2, xp.inf)
    score = score.ravel()
    order = xp.argsort(score)[:n_seeds]
    seeded = xp.isfinite(score[order])

    def newton(x):
        def step(x, _):
            dx = -xp.linalg.solve(hessian(x), gradient(x))
            norm = xp.linalg.norm(dx)
            return x + xp.where(norm > h, dx * h / norm, dx), None

        x, _ = scimba.lax.scan(step, x, None, length=n_newton)
        return x, fn(x), gradient(x), hessian(x)

    starts = points[order]
    if seeds is not None:
        extra = seeds
        starts = xp.concatenate([starts, extra])
        seeded = xp.concatenate([seeded, xp.ones(extra.shape[0], bool)])
    x, value, g, hess = scimba.vmap(newton)(starts)
    typical = xp.sqrt(xp.nanmedian(xp.where(xp.isfinite(g2), g2, xp.nan)))
    det = xp.linalg.det(hess)
    trace = hess[:, 0, 0] + hess[:, 1, 1]
    found = (
        seeded
        & (xp.linalg.norm(g, axis=-1) < tol * typical)
        & region(x)
        & (xp.abs(det) >= 1e-12 * trace**2)
    )
    # Several seeds may converge to one point: keep the first.
    n = x.shape[0]
    close = xp.linalg.norm(x[:, None] - x[None], axis=-1) < 0.5 * h
    earlier = xp.asarray(np.tril(np.ones((n, n), bool), k=-1))
    found = found & ~xp.any(close & earlier & found[None, :], axis=1)
    return CriticalPoints(x, value, found, det < 0.0, hess)


def _with_params(fn: Callable, params: Any, x: Any) -> Any:
    """``fn(x, params)``."""
    return fn(x, params)


_compiled_search = scimba.jit(
    _search,
    static_argnames=("fn", "inside", "shape", "h", "n_newton", "n_seeds", "tol"),
)
