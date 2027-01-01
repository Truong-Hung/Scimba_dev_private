"""How a time loop is differentiated: the reverse sweep of ``solve``.

A time scheme carries one of these (``time_adjoint``). The default lets the
autodiff go through the ``lax.scan``; :class:`DiscreteTimeAdjoint` writes the
discrete adjoint out, so that each step's stage adjoints start from the next
step's, as the forward solves start from ``u_n``. Another adjoint (continuous,
checkpointed...) is a subclass overriding :meth:`AbstractTimeAdjoint.run`.
"""

from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from typing import Any, Callable

import scimba


class AbstractTimeAdjoint(ABC):
    """The forward run of a time loop, and therefore its reverse sweep.

    Stateless: equal (and hashed) by type, so a scheme's treedef does not
    depend on which instance it holds.
    """

    @abstractmethod
    def run(
        self,
        scheme: Any,
        run_fn: Callable,
        dofsl_init: scimba.xp.ndarray,
        t0: float,
        nt: int,
        keep_history: bool,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """``(dofsl_final, history_tail)`` of ``nt`` steps from ``dofsl_init``.

        Args:
            scheme: The time scheme (its ``step``).
            run_fn: The scheme's jitted scan, ``(scheme, dofsl_init, t0) ->
                (dofsl_final, history_tail)``.
            dofsl_init: DOFs at ``t0``.
            t0: Initial time.
            nt: Number of steps.
            keep_history: Whether ``history_tail`` (every ``u_{n+1}``) is wanted.

        Returns:
            ``(dofsl_final, history_tail)``, ``history_tail`` None without history.
        """

    def __eq__(self, other: object) -> bool:
        """Two adjoints of the same class."""
        return type(self) is type(other)

    def __hash__(self) -> int:
        """Hash of the class."""
        return hash(type(self))


class AutodiffTimeAdjoint(AbstractTimeAdjoint):
    """The autodiff through the scan: no recomputation, stage adjoints from zero."""

    def run(
        self,
        scheme: Any,
        run_fn: Callable,
        dofsl_init: scimba.xp.ndarray,
        t0: float,
        nt: int,
        keep_history: bool,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """The scheme's scan, as it is.

        Args:
            scheme: See :meth:`AbstractTimeAdjoint.run`.
            run_fn: See :meth:`AbstractTimeAdjoint.run`.
            dofsl_init: See :meth:`AbstractTimeAdjoint.run`.
            t0: See :meth:`AbstractTimeAdjoint.run`.
            nt: See :meth:`AbstractTimeAdjoint.run`.
            keep_history: See :meth:`AbstractTimeAdjoint.run`.

        Returns:
            ``(dofsl_final, history_tail)``.
        """
        return run_fn(scheme, dofsl_init, t0)


class DiscreteTimeAdjoint(AbstractTimeAdjoint):
    """The discrete adjoint written out, each step's stage adjoints warm-started.

    The forward stores the states ``u_0 .. u_{nt-1}``; the reverse sweep, from
    the last step to the first, pulls the cotangent back through one
    ``scheme.step`` at a time, recomputed from the stored ``u_n`` with ``u_{n+1}``
    as every stage's first iterate. Each stage solve gets the adjoint of the
    same stage one step later as the start of its adjoint (``adjoint_init``):
    that is the cotangent the solve's warm-start contract returns. Memory: the
    states, one per step, against every stage's residuals for the autodiff.
    """

    def run(
        self,
        scheme: Any,
        run_fn: Callable,
        dofsl_init: scimba.xp.ndarray,
        t0: float,
        nt: int,
        keep_history: bool,
    ) -> tuple[scimba.xp.ndarray, Any]:
        """The loop under its own ``custom_vjp``.

        Only the scheme's floating-point leaves are differentiated; the others
        (index tables) ride along with a symbolic-zero cotangent.

        Args:
            scheme: See :meth:`AbstractTimeAdjoint.run`.
            run_fn: Unused: the forward is this class's own scan.
            dofsl_init: See :meth:`AbstractTimeAdjoint.run`.
            t0: See :meth:`AbstractTimeAdjoint.run`.
            nt: See :meth:`AbstractTimeAdjoint.run`.
            keep_history: See :meth:`AbstractTimeAdjoint.run`.

        Returns:
            ``(dofsl_final, history_tail)``.
        """
        del run_fn
        leaves, treedef = scimba.tree_util.tree_flatten(scheme)
        floating = tuple(i for i, leaf in enumerate(leaves) if _is_floating(leaf))
        others = tuple(i for i in range(len(leaves)) if i not in floating)
        layout = (treedef, floating, others)
        return _discrete_loop(
            nt,
            keep_history,
            layout,
            [leaves[i] for i in floating],
            [leaves[i] for i in others],
            dofsl_init,
            scimba.xp.asarray(t0, dtype=float),
        )


def _is_floating(leaf: Any) -> bool:
    """A leaf with a real or complex floating dtype (a differentiable one)."""
    name = str(getattr(leaf, "dtype", "")).removeprefix("torch.")
    return name.startswith(("float", "complex", "bfloat"))


def _scheme_of(layout: tuple, floating: list, others: list) -> Any:
    """The scheme rebuilt from its two leaf lists."""
    treedef, float_index, other_index = layout
    leaves = [None] * (len(float_index) + len(other_index))
    for i, leaf in zip(float_index, floating):
        leaves[i] = leaf
    for i, leaf in zip(other_index, others):
        leaves[i] = leaf
    return scimba.tree_util.tree_unflatten(treedef, leaves)


def _forward_states(nt: int, scheme: Any, dofsl_init: Any, t0: Any) -> tuple:
    """``(u_nt, (u_1 .. u_nt), (u_0 .. u_{nt-1}))``."""
    ts = t0 + scheme.dt * scimba.xp.arange(nt)

    def body(dofsl_n, t_n):
        dofsl_next = scheme.step(dofsl_n, t_n)
        return dofsl_next, (dofsl_next, dofsl_n)

    final, (tail, starts) = scimba.lax.scan(body, dofsl_init, ts)
    return final, tail, starts


@functools.partial(scimba.custom_vjp, nondiff_argnums=(0, 1, 2))
def _discrete_loop(
    nt: int,
    keep_history: bool,
    layout: tuple,
    floating: list,
    others: list,
    dofsl_init: Any,
    t0: Any,
) -> tuple:
    """``nt`` steps; differentiated by :func:`_discrete_bwd`."""
    scheme = _scheme_of(layout, floating, others)
    final, tail, _ = _forward_states(nt, scheme, dofsl_init, t0)
    return final, (tail if keep_history else None)


def _discrete_fwd(
    nt: int,
    keep_history: bool,
    layout: tuple,
    floating: list,
    others: list,
    dofsl_init: Any,
    t0: Any,
) -> tuple:
    scheme = _scheme_of(layout, floating, others)
    final, tail, starts = _forward_states(nt, scheme, dofsl_init, t0)
    out = (final, (tail if keep_history else None))
    return out, (floating, others, starts, tail, t0)


def _discrete_bwd(
    nt: int, keep_history: bool, layout: tuple, res: tuple, g: tuple
) -> tuple:
    """The reverse sweep: one ``vjp`` of ``step`` per step, adjoints carried."""
    floating, others, starts, tail, t0 = res
    scheme = _scheme_of(layout, floating, others)
    g_final, g_tail = g
    ts = t0 + scheme.dt * scimba.xp.arange(nt)
    n_stages = scheme.butcher_tableau.n_stages
    seeds0 = [scimba.tree.map(scimba.xp.zeros_like, g_final)] * n_stages
    if g_tail is None:
        g_tail = scimba.tree.map(scimba.xp.zeros_like, tail)

    def body(carry, x):
        g_next, g_floating, seeds = carry
        dofsl_n, dofsl_next, t_n, g_out = x
        # the cotangent of u_{n+1}: from step n+1, plus the history's own
        g_total = scimba.tree.map(lambda a, b: a + b, g_next, g_out)

        def one_step(u, fl, sd):
            sch = _scheme_of(layout, fl, others)
            return sch.step(u, t_n, adjoint_seeds=sd, guess=dofsl_next)

        _, pullback = scimba.vjp(one_step, dofsl_n, floating, seeds)
        g_n, g_fl, new_seeds = pullback(g_total)
        g_floating = [a + b for a, b in zip(g_floating, g_fl)]
        return (g_n, g_floating, list(new_seeds)), None

    start = (g_final, [scimba.xp.zeros_like(leaf) for leaf in floating], seeds0)
    (g_init, g_floating, _), _ = scimba.lax.scan(
        body, start, (starts, tail, ts, g_tail), reverse=True
    )
    return g_floating, None, g_init, None


_discrete_loop.defvjp(_discrete_fwd, _discrete_bwd)
