"""One engine for the composition of a step in time.

``state_{k+1} = step(t_k, state_k, mu)``, ``k = 0, ..., n - 1``.

Two layers:

- :func:`scan_steps` is ``scan(body, carry0, xs, length=n)`` with the body used as
  given (the caller owns and caches it), an optional checkpoint of the body and
  ``unroll``. Nothing else.
- :func:`rollout_steps` composes a step ``n`` times: ``t`` in the carry only when
  ``t0`` is given, what is kept (``keep``), checkpointing (``remat``) and an
  opt-in traced number of steps (``n_max``). It traces into the caller's
  program (no ``jit`` of its own), so a caller that is already compiled (a flow
  space's rollout, a training loss) gets the same program as a hand-written
  scan. :func:`rollout` is the same, compiled at module level: ``n``, ``keep``,
  ``remat``, ``unroll``, ``n_max`` and ``first`` are static, everything else
  (``state0``, ``t0``, ``dt``, ``mu``, the step's array leaves, ``n`` when
  ``n_max`` is given) is traced, so a new value never recompiles.

The step is ``step(t, state, mu) -> state``: ``t`` is ``None`` when ``t0`` is
``None``; ``state`` and ``mu`` are any pytrees. Design notes: ``utils/NOTES.md``
and ``ode_approx/doc_math/04_rollout_engine.html``.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba

#: What a rollout keeps: the final state, every state, or every k-th state.
KEEP_TYPE = str | int

#: Checkpointing: none, every step, or segments of k steps.
REMAT_TYPE = str | int | None


def scan_steps(
    body: Callable[[Any, Any], tuple[Any, Any]],
    carry0: Any,
    n: int,
    *,
    xs: Any = None,
    remat: str | None = None,
    unroll: int = 1,
) -> tuple[Any, Any]:
    """``scan(body, carry0, xs, length=n, unroll=unroll)``, the shared low layer.

    Args:
        body: ``(carry, x) -> (carry, y)``, used as given.
        carry0: The initial carry.
        n: The number of iterations.
        xs: Scanned over its leading axis (None: ``x`` is None).
        remat: ``"step"`` checkpoints ``body``; None adds nothing.
        unroll: Iterations per loop trip (JAX; ignored on torch).

    Returns:
        ``(final carry, stacked ys)``.

    Raises:
        ValueError: For a ``remat`` other than None or ``"step"``.
    """
    if remat == "step":
        body = scimba.checkpoint(body)
    elif remat is not None:
        raise ValueError(f"scan_steps: remat must be None or 'step', got {remat!r}")
    if unroll == 1:
        return scimba.lax.scan(body, carry0, xs, length=n)
    return scimba.lax.scan(body, carry0, xs, length=n, unroll=unroll)


def _check(keep: KEEP_TYPE, remat: REMAT_TYPE, length: int) -> None:
    """Reject the combinations the engine does not define."""
    if not (keep in ("last", "all") or (isinstance(keep, int) and keep >= 1)):
        raise ValueError(f"keep must be 'last', 'all' or an int >= 1, got {keep!r}")
    if not (remat in (None, "step") or (isinstance(remat, int) and remat >= 1)):
        raise ValueError(f"remat must be None, 'step' or an int >= 1, got {remat!r}")
    if isinstance(keep, int) and length % keep:
        raise ValueError(f"keep={keep} must divide the number of steps ({length})")
    if isinstance(keep, int) and isinstance(remat, int) and remat != keep:
        raise ValueError(
            f"remat={remat} segments with keep={keep}: use remat=keep "
            "(the kept states end the checkpointed segments) or remat='step'"
        )


def _stack_first(first: Any, ys: Any) -> Any:
    """``ys`` with ``first`` prepended along a new leading axis, leaf by leaf."""
    return scimba.tree_util.tree_map(
        lambda a, b: scimba.xp.concatenate([a[None], b], axis=0), first, ys
    )


def rollout_steps(
    step: Callable[[Any, Any, Any], Any],
    state0: Any,
    t0: Any = None,
    dt: Any = None,
    n: Any = 1,
    mu: Any = None,
    *,
    keep: KEEP_TYPE = "last",
    remat: REMAT_TYPE = None,
    n_max: int | None = None,
    unroll: int = 1,
    first: bool = True,
    observe: Callable[[Any], Any] | None = None,
) -> Any:
    """Compose ``step`` ``n`` times, traced into the caller's program.

    Args:
        step: ``step(t, state, mu) -> state`` (``t`` None when ``t0`` is None).
        state0: The initial state, any pytree.
        t0: The initial time, or None for a step without time.
        dt: Added to ``t`` after each step; None keeps ``t`` at ``t0``.
        n: The number of steps: a Python int, or with ``n_max`` a traced
            integer ``<= n_max``.
        mu: Passed unchanged to every step.
        keep: ``"last"`` the final state only (nothing stacked), ``"all"``
            every state, an int ``k`` every k-th state (k must divide the
            number of steps).
        remat: None; ``"step"`` checkpoints each step; an int ``k`` checkpoints
            segments of k steps (memory ~ ``n/k + k`` states).
        n_max: Opt-in dynamic length: the loop runs ``n_max`` steps, those with
            index ``>= n`` are skipped (``cond``), and the kept states are
            padded with the final state; a validity mask is returned.
        unroll: Steps per loop trip (JAX only).
        first: With ``keep`` other than ``"last"``, whether ``state0`` heads
            the kept states.
        observe: What of a state is kept (default: all of it), e.g. the
            newest slot of a multistep window.

    Returns:
        ``keep="last"``: the final (observed) state. Otherwise the kept states
        stacked on a new leading axis; with ``n_max``, a pair
        ``(kept, mask)``, ``mask[i]`` True where the i-th kept state is a real
        one (step index ``<= n``).
    """
    dynamic = n_max is not None
    length = int(n_max) if dynamic else int(n)
    _check(keep, remat, length)
    observe = (lambda s: s) if observe is None else observe
    timed = t0 is not None
    advance = timed and dt is not None

    if timed:

        def one(carry: Any) -> Any:
            state, t = carry
            state = step(t, state, mu)
            return (state, t + dt) if advance else (state, t)

        carry0 = (state0, t0)

        def state_of(carry: Any) -> Any:
            return carry[0]

    else:

        def one(carry: Any) -> Any:
            return step(None, carry, mu)

        carry0 = state0

        def state_of(carry: Any) -> Any:
            return carry

    if remat == "step":
        one = scimba.checkpoint(one)

    if dynamic:

        def one_k(carry: Any, k: Any) -> Any:
            return scimba.lax.cond(k < n, one, lambda c: c, carry)

        def indices(start: Any, count: int) -> Any:
            return start + scimba.xp.arange(count)

    else:

        def one_k(carry: Any, k: Any) -> Any:
            return one(carry)

        def indices(start: Any, count: int) -> Any:
            return None

    def run(carry: Any, ks: Any, count: int, emit: bool, unroll_: int = 1) -> Any:
        """``count`` steps from ``carry`` (step indices ``ks``): (carry, ys)."""
        if count == 0:
            return carry, None

        def body(c: Any, k: Any) -> tuple[Any, Any]:
            c = one_k(c, k)
            return c, (observe(state_of(c)) if emit else None)

        return scan_steps(body, carry, count, xs=ks, unroll=unroll_)

    def segments(carry: Any, k: int, emit_each: bool, emit_end: bool) -> Any:
        """``length // k`` checkpointed segments of k steps (ys per step or per end)."""
        q = length // k
        starts = None if not dynamic else k * scimba.xp.arange(q)

        def seg(c: Any, s: Any) -> tuple[Any, Any]:
            c, ys = run(c, indices(s, k) if dynamic else None, k, emit_each)
            return c, (observe(state_of(c)) if emit_end else ys)

        if isinstance(remat, int):
            seg = scimba.checkpoint(seg)
        return scan_steps(seg, carry, q, xs=starts, unroll=unroll)

    if keep == "last":
        if isinstance(remat, int):
            carry, _ = segments(carry0, remat, False, False)
            r = length % remat
            carry, _ = run(carry, indices(length - r, r), r, False)
        else:
            carry, _ = run(carry0, indices(0, length), length, False, unroll)
        return observe(state_of(carry))

    if keep == "all":
        if isinstance(remat, int):
            carry, ys = segments(carry0, remat, True, False)
            ys = scimba.tree_util.tree_map(lambda a: a.reshape((-1, *a.shape[2:])), ys)
            r = length % remat
            if r:
                carry, tail = run(carry, indices(length - r, r), r, True)
                ys = scimba.tree_util.tree_map(
                    lambda a, b: scimba.xp.concatenate([a, b], axis=0), ys, tail
                )
        else:
            carry, ys = run(carry0, indices(0, length), length, True, unroll)
        stride = 1
    else:  # every k-th state
        stride = int(keep)
        carry, ys = segments(carry0, stride, False, True)

    if first:
        ys = _stack_first(observe(state0), ys)
    if not dynamic:
        return ys
    # step index of each kept state (computed only here: no op on the static path)
    index = stride * scimba.xp.arange(0 if first else 1, length // stride + 1)
    return ys, index <= n


_STATIC = ("n_static", "keep", "remat", "n_max", "unroll", "first")


def _rollout_body(
    step, state0, t0, dt, n_static, n_dyn, mu, keep, remat, n_max, unroll, first
):  # noqa: D103, E501
    return rollout_steps(
        step,
        state0,
        t0,
        dt,
        n_static if n_max is None else n_dyn,
        mu,
        keep=keep,
        remat=remat,
        n_max=n_max,
        unroll=unroll,
        first=first,
    )


#: The step's leaves traced, its structure in the key.
_rollout_pytree_step = scimba.jit(_rollout_body, static_argnames=_STATIC)
#: A plain-function step: the function itself (its identity) in the key.
_rollout_static_step = scimba.jit(_rollout_body, static_argnames=("step", *_STATIC))


def _is_pytree(obj: Any) -> bool:
    """Whether ``obj`` flattens to something other than itself (a registered node)."""
    leaves = scimba.tree_util.tree_leaves(obj)
    return not (len(leaves) == 1 and leaves[0] is obj)


def rollout(
    step: Callable[[Any, Any, Any], Any],
    state0: Any,
    t0: Any = None,
    dt: Any = None,
    n: Any = 1,
    mu: Any = None,
    *,
    keep: KEEP_TYPE = "last",
    remat: REMAT_TYPE = None,
    n_max: int | None = None,
    unroll: int = 1,
    first: bool = True,
) -> Any:
    """:func:`rollout_steps`, compiled once per step structure and static options.

    ``step`` is a pytree callable (a flow, a ``ScimbaPytree`` with
    ``__call__``): its array leaves are traced, its structure keys the
    compilation. A plain function is a static key (its identity): a closure
    over arrays bakes them in as constants, so pass arrays through ``mu``.

    Args:
        step: ``step(t, state, mu) -> state``.
        state0: The initial state, any pytree.
        t0: The initial time, or None.
        dt: The time increment (traced: a new value does not recompile).
        n: The number of steps (static), or a traced int with ``n_max``.
        mu: Parameters passed to every step (traced).
        keep: See :func:`rollout_steps`.
        remat: See :func:`rollout_steps`.
        n_max: See :func:`rollout_steps`; ``n`` is then a runtime value.
        unroll: See :func:`rollout_steps`.
        first: See :func:`rollout_steps`.

    Returns:
        As :func:`rollout_steps`.
    """
    fn = _rollout_pytree_step if _is_pytree(step) else _rollout_static_step
    dynamic = n_max is not None
    return fn(
        step,
        state0,
        t0,
        dt,
        n_static=None if dynamic else int(n),
        n_dyn=n if dynamic else None,
        mu=mu,
        keep=keep,
        remat=remat,
        n_max=n_max,
        unroll=unroll,
        first=first,
    )
