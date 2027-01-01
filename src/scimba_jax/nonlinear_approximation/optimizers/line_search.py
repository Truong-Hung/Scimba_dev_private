"""A strong-Wolfe line search on a flat parameter vector, without optax.

With ``phi(a) = f(theta + a*direction)``: ``phi(a) <= phi(0) + c1*a*phi'(0)``
(sufficient decrease) and ``|phi'(a)| <= c2*|phi'(0)|`` (strong curvature).
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import scimba

NDARRAY_TYPE = scimba.xp.ndarray


class LineSearchResult(NamedTuple):
    """What a line search returns.

    Attributes:
        alpha: The accepted step length.
        step: ``alpha * direction``, the update to add to ``theta``.
        value: ``f`` at the accepted point.
        grad: The gradient there.
        done: Whether the Wolfe conditions were met (False: out of iterations).
        aux: The third item of ``value_and_grad_fn`` at the accepted point, or
            None.
    """

    alpha: NDARRAY_TYPE
    step: NDARRAY_TYPE
    value: NDARRAY_TYPE
    grad: NDARRAY_TYPE
    done: NDARRAY_TYPE
    aux: Any = None


class _ZoomState(NamedTuple):
    """Bracket ``[lo, hi]`` and the best point seen, threaded through the loop."""

    lo: NDARRAY_TYPE
    hi: NDARRAY_TYPE
    f_lo: NDARRAY_TYPE
    g_lo: NDARRAY_TYPE
    f_hi: NDARRAY_TYPE
    g_hi: NDARRAY_TYPE
    alpha: NDARRAY_TYPE
    value: NDARRAY_TYPE
    grad: NDARRAY_TYPE
    slope: NDARRAY_TYPE
    done: NDARRAY_TYPE
    count: NDARRAY_TYPE
    aux: Any = None


def strong_wolfe_line_search(
    value_and_grad_fn: Callable[[NDARRAY_TYPE], tuple[NDARRAY_TYPE, NDARRAY_TYPE]],
    theta: NDARRAY_TYPE,
    direction: NDARRAY_TYPE,
    value: NDARRAY_TYPE,
    grad: NDARRAY_TYPE,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_steps: int = 25,
    alpha_init: float = 1.0,
    alpha_max: float = 1e3,
    approx_dec_rtol: float | None = 1e-6,
    aux: Any = None,
) -> LineSearchResult:
    """Find a step along ``direction`` satisfying the strong Wolfe conditions.

    Bracket, then zoom (Nocedal & Wright, algorithms 3.5 and 3.6).

    Args:
        value_and_grad_fn: ``theta -> (f, grad)``, evaluated at trial points.
        theta: The current point.
        direction: The search direction; must be a descent direction.
        value: ``f(theta)``, already known to the caller.
        grad: ``grad f(theta)``, already known to the caller.
        c1: Sufficient-decrease constant (well below ``c2``).
        c2: Curvature constant (``0.9`` for quasi-Newton, ``0.1`` for CG).
        max_steps: Cap on evaluations in each phase.
        alpha_init: First trial step.
        alpha_max: Largest step the bracketing phase will try.
        approx_dec_rtol: Relative tolerance switching to Hager & Zhang's
            approximate decrease test near a minimum; None: classical Armijo.
        aux: When given, ``value_and_grad_fn`` returns ``(f, grad, aux)`` and
            this is the ``aux`` at ``theta``. If ``value_and_grad_fn`` has a
            true ``chains_aux`` attribute, each trial also receives the
            ``aux`` of the previous evaluation, ``value_and_grad_fn(theta,
            aux)`` (a solve warm-started from the last trial's solution).

    Returns:
        The :class:`LineSearchResult`; check ``done`` before trusting it.
    """
    slope_0 = scimba.xp.vdot(grad, direction)

    chains = aux is not None and getattr(value_and_grad_fn, "chains_aux", False)

    def evaluate(alpha, previous):
        point = theta + alpha * direction
        out = value_and_grad_fn(point, previous) if chains else value_and_grad_fn(point)
        trial_value, trial_grad = out[0], out[1]
        trial_aux = out[2] if aux is not None else None
        return trial_value, trial_grad, scimba.xp.vdot(trial_grad, direction), trial_aux

    def decrease_met(
        alpha: scimba.xp.ndarray,
        trial_value: scimba.xp.ndarray,
        slope: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """The sufficient-decrease test, classical or approximate (Hager & Zhang).

        Args:
            alpha: The trial step length.
            trial_value: ``f`` there.
            slope: The directional derivative there.

        Returns:
            Whether the decrease condition holds.
        """
        classical = trial_value - value - c1 * alpha * slope_0
        if approx_dec_rtol is None:
            return classical <= 0.0
        approximate = slope - (2.0 * c1 - 1.0) * slope_0
        close_enough = trial_value - value - approx_dec_rtol * scimba.xp.abs(value)
        return (
            scimba.xp.minimum(scimba.xp.maximum(approximate, close_enough), classical)
            <= 0.0
        )

    def wolfe_met(alpha, trial_value, slope):
        curvature = scimba.xp.abs(slope) <= c2 * scimba.xp.abs(slope_0)
        return decrease_met(alpha, trial_value, slope) & curvature

    # ── bracketing ──────────────────────────────────────────────────────────
    # Both ends of the bracket are evaluated points, and so is `state.alpha`
    # (0 before the first evaluation, with the caller's value and gradient):
    # the next trial is derived from it, so a phase that stops without a
    # bracket returns the last point it evaluated, never an untried step.
    def next_trial(state):
        return scimba.xp.where(state.count == 0, alpha_init, 2.0 * state.alpha)

    def bracket_cond(state):
        return (
            (~state.done)
            & (state.hi < 0.0)  # negative hi flags "no bracket yet"
            & (state.count < max_steps)
            & (next_trial(state) <= alpha_max)
        )

    def bracket_body(state):
        alpha = next_trial(state)
        trial_value, trial_grad, slope, trial_aux = evaluate(alpha, state.aux)
        rose = (~decrease_met(alpha, trial_value, slope)) | (
            (trial_value >= state.f_lo) & (state.count > 0)
        )
        accepted = wolfe_met(alpha, trial_value, slope)
        turned = slope >= 0.0
        # `rose`: the minimiser is between the previous point and this one.
        # `turned`: between this one and the previous, the other way round
        # ([lo, hi] with lo the better end, not necessarily lo < hi).
        return _ZoomState(
            lo=scimba.xp.where(rose, state.lo, alpha),
            hi=scimba.xp.where(rose, alpha, scimba.xp.where(turned, state.lo, -1.0)),
            f_lo=scimba.xp.where(rose, state.f_lo, trial_value),
            g_lo=scimba.xp.where(rose, state.g_lo, slope),
            f_hi=scimba.xp.where(rose, trial_value, state.f_lo),
            g_hi=scimba.xp.where(rose, slope, state.g_lo),
            alpha=alpha,
            value=trial_value,
            grad=trial_grad,
            slope=slope,
            done=accepted,
            count=state.count + 1,
            aux=trial_aux,
        )

    initial = _ZoomState(
        lo=scimba.xp.zeros_like(slope_0),
        hi=-scimba.xp.ones_like(slope_0),
        f_lo=value,
        g_lo=slope_0,
        f_hi=value,
        g_hi=slope_0,
        alpha=scimba.xp.zeros_like(slope_0),
        value=value,
        grad=grad,
        slope=slope_0,
        done=scimba.xp.asarray(False),
        count=scimba.xp.zeros((), dtype=scimba.xp.int32),
        aux=aux,
    )
    bracketed = scimba.lax.while_loop(bracket_cond, bracket_body, initial)

    # ── zoom ────────────────────────────────────────────────────────────────
    def zoom_cond(state):
        return (~state.done) & (state.count < max_steps) & (state.hi >= 0.0)

    def zoom_body(state):
        # Safeguarded cubic through both endpoints and both slopes (scipy's
        # `_cubicmin`). `(f_lo - f_hi) / (a_lo - a_hi)`: `a_lo - a_hi` is -width.
        lo, hi = state.lo, state.hi
        width = hi - lo
        d1 = state.g_lo + state.g_hi + 3.0 * (state.f_lo - state.f_hi) / width
        discriminant = d1**2 - state.g_lo * state.g_hi
        d2 = scimba.xp.sign(width) * scimba.xp.sqrt(
            scimba.xp.maximum(discriminant, 0.0)
        )
        denominator = state.g_hi - state.g_lo + 2.0 * d2
        candidate = hi - width * (state.g_hi + d2 - d1) / denominator

        low, high = scimba.xp.minimum(lo, hi), scimba.xp.maximum(lo, hi)
        margin = 1e-3 * scimba.xp.abs(width)
        usable = (
            scimba.xp.isfinite(candidate)
            & (discriminant >= 0.0)
            & (scimba.xp.abs(denominator) > 1e-30)
            & (candidate > low + margin)
            & (candidate < high - margin)
        )
        # Bisection fallback on degenerate intervals.
        alpha = scimba.xp.where(usable, candidate, 0.5 * (lo + hi))

        trial_value, trial_grad, slope, trial_aux = evaluate(alpha, state.aux)
        accepted = wolfe_met(alpha, trial_value, slope)
        too_high = (~decrease_met(alpha, trial_value, slope)) | (
            trial_value >= state.f_lo
        )
        # Failing point -> new `hi`; passing -> new `lo`, `hi` swaps to the old
        # `lo` when the slope points back.
        swap = (~too_high) & (slope * width >= 0.0)
        return _ZoomState(
            lo=scimba.xp.where(too_high, state.lo, alpha),
            hi=scimba.xp.where(
                too_high, alpha, scimba.xp.where(swap, state.lo, state.hi)
            ),
            f_lo=scimba.xp.where(too_high, state.f_lo, trial_value),
            g_lo=scimba.xp.where(too_high, state.g_lo, slope),
            f_hi=scimba.xp.where(
                too_high, trial_value, scimba.xp.where(swap, state.f_lo, state.f_hi)
            ),
            g_hi=scimba.xp.where(
                too_high, slope, scimba.xp.where(swap, state.g_lo, state.g_hi)
            ),
            alpha=alpha,
            value=trial_value,
            grad=trial_grad,
            slope=slope,
            done=accepted,
            count=state.count + 1,
            aux=trial_aux,
        )

    zoomed = scimba.lax.while_loop(
        zoom_cond,
        zoom_body,
        bracketed._replace(count=scimba.xp.zeros((), dtype=scimba.xp.int32)),
    )
    final = scimba.lax.cond(bracketed.done, lambda: bracketed, lambda: zoomed)

    return LineSearchResult(
        alpha=final.alpha,
        step=final.alpha * direction,
        value=final.value,
        grad=final.grad,
        done=final.done,
        aux=final.aux,
    )
