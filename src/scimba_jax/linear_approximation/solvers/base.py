"""The nonlinear-solve layer: one differentiable entry point, several strategies.

A strategy writes its forward loop; :func:`solve_with_implicit_diff` carries the
gradient once, by the implicit function theorem ``du*/dθ = -(dF/du)^-1 dF/dθ``.
"""

from __future__ import annotations

import abc
import dataclasses
import functools
from typing import Any, Callable, NamedTuple

import scimba


class SolveReport(NamedTuple):
    """What a nonlinear solve did: iterations, final residual, convergence.

    Attributes:
        n_iter: Nonlinear iterations performed.
        residual: ``||F||`` at the returned state.
        converged: Whether ``residual <= tol``.
        n_linear: Total inner linear-solve iterations over all nonlinear steps
            (``0`` for direct solvers and Krylov methods without a count).
        tol: The tolerance ``converged`` was tested against (the effective
            one of a relative tolerance, ``NewtonKrylov.rtol``).
    """

    n_iter: scimba.xp.ndarray
    residual: scimba.xp.ndarray
    converged: scimba.xp.ndarray
    n_linear: scimba.xp.ndarray
    tol: Any = None


def make_report(
    n_iter: scimba.xp.ndarray,
    residual: scimba.xp.ndarray,
    tol: float,
    n_linear: int = 0,
) -> SolveReport:
    """Assemble a :class:`SolveReport` from a strategy's loop state.

    Args:
        n_iter: Nonlinear iterations performed.
        residual: ``||F||`` at the returned state.
        tol: Tolerance the convergence test compares against.
        n_linear: Total inner linear-solve iterations.

    Returns:
        The assembled :class:`SolveReport`.
    """
    return SolveReport(
        scimba.xp.asarray(n_iter, dtype=int),
        scimba.xp.asarray(residual),
        scimba.xp.asarray(residual) <= tol,
        scimba.xp.asarray(n_linear, dtype=int),
        scimba.xp.asarray(tol, dtype=scimba.xp.asarray(residual).dtype),
    )


class AbstractNonlinearSolver(abc.ABC):
    """A strategy for solving ``F(scheme, dofsl) = 0``.

    Subclasses are frozen (hashable) dataclasses; they implement :meth:`forward`
    and may override :meth:`adjoint_solve`.
    """

    #: Whether the caller must supply an assembled Jacobian.
    needs_jacobian: bool = True
    #: Whether the caller must supply a Jacobian-vector product.
    needs_jvp: bool = False
    #: Whether the caller must supply the residual and the JVP together.
    needs_linearize: bool = False

    @abc.abstractmethod
    def forward(
        self,
        scheme_pytree: Any,
        dofsl_init: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
    ) -> tuple[scimba.xp.ndarray, SolveReport]:
        """Run the iteration.

        Args:
            scheme_pytree: The scheme, carrying the differentiable parameters.
            dofsl_init: Starting DOFs.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or
                None. Supplied iff :attr:`needs_linearize`.

        Returns:
            ``(dofsl, report)``.
        """

    def adjoint_solve(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
        lam_init: scimba.xp.ndarray | None = None,
    ) -> scimba.xp.ndarray:
        """Solve the adjoint system ``(dF/du)^T lam = rhs`` at the solution.

        The default assembles the Jacobian and transposes it.

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The converged DOFs.
            rhs: Right-hand side, flat.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or None.
            lam_init: Starting iterate of an iterative adjoint, flat, or None (zero).

        Returns:
            ``lam``, flat.
        """
        n = scimba.xp.size(dofsl_sol)
        j_u = jacobian_fn(scheme_pytree, dofsl_sol).reshape(n, n)
        return scimba.xp.linalg.solve(j_u.T, rhs)

    def adjoint_solve_report(
        self,
        scheme_pytree: Any,
        dofsl_sol: scimba.xp.ndarray,
        rhs: scimba.xp.ndarray,
        assembly_fn: Callable,
        jacobian_fn: Callable | None,
        jvp_fn: Callable | None,
        linearize_fn: Callable | None = None,
        lam_init: scimba.xp.ndarray | None = None,
        with_report: bool = True,
    ) -> tuple:
        """:meth:`adjoint_solve` and what it did; here unknown (NaN).

        An iterative strategy overrides it with its count and residuals.

        Args:
            scheme_pytree: The scheme.
            dofsl_sol: The converged DOFs.
            rhs: Right-hand side, flat.
            assembly_fn: ``(scheme, dofsl) -> residual``.
            jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
            jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
            linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or None.
            lam_init: Starting iterate of an iterative adjoint, or None.
            with_report: Unused here.

        Returns:
            ``(lam, (n_iter, initial_residual, residual))``.
        """
        del with_report
        lam = self.adjoint_solve(
            scheme_pytree, dofsl_sol, rhs, assembly_fn, jacobian_fn, jvp_fn,
            linearize_fn, lam_init,
        )  # fmt: skip
        unknown = scimba.xp.asarray(float("nan"))
        return lam, (unknown, unknown, unknown)


def solve_with_implicit_diff(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    scheme_pytree: Any,
    dofsl_init: scimba.xp.ndarray,
    adjoint_init: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, SolveReport]:
    """Run ``solver`` and make the result differentiable w.r.t. the scheme.

    With ``adjoint_init`` given, the cotangents of ``(dofsl_init, adjoint_init)``
    are the solution and the new adjoint ``(u, lam)``: the next warm starts.

    Args:
        solver: An :class:`AbstractNonlinearSolver`.
        assembly_fn: ``(scheme, dofsl) -> residual``. Non-differentiable.
        jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
        jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
        linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or None.
        scheme_pytree: The scheme, carrying the differentiable parameters.
        dofsl_init: Starting DOFs.
        adjoint_init: Starting iterate of the adjoint solve, shaped like
            ``dofsl_init``, or None (zero).

    Returns:
        ``(dofsl, report)``.
    """
    from scimba_jax.utils.scimba_pytree import ScimbaPytree

    preconditioner = getattr(solver, "preconditioner", None)
    if isinstance(preconditioner, ScimbaPytree) and dataclasses.is_dataclass(solver):
        solver = dataclasses.replace(solver, preconditioner=None)
    else:
        preconditioner = None
    if scimba.get_backend() == "jax":
        # the scheme and the preconditioner enter as their leaves: custom_vjp
        # walked both trees several times per trace (utils NOTES)
        scheme_leaves, scheme_def = scimba.tree_util.tree_flatten(scheme_pytree)
        pre_leaves, pre_def = scimba.tree_util.tree_flatten(preconditioner)
        return _flat_solve_with_implicit_diff(
            solver,
            assembly_fn,
            jacobian_fn,
            jvp_fn,
            linearize_fn,
            (scheme_def, pre_def),
            scheme_leaves,
            dofsl_init,
            pre_leaves,
            adjoint_init,
        )
    return _solve_with_implicit_diff(
        solver,
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
        scheme_pytree,
        dofsl_init,
        preconditioner,
        adjoint_init,
    )


def _forward(
    solver: Any, scheme_pytree: Any, dofsl_init: scimba.xp.ndarray, *fns: Any
) -> tuple[scimba.xp.ndarray, SolveReport]:
    """``solver.forward``, the DOFs NaN when the final residual is not finite."""
    dofsl, report = solver.forward(scheme_pytree, dofsl_init, *fns)
    ok = scimba.xp.isfinite(report.residual)
    return scimba.xp.where(ok, dofsl, scimba.xp.nan), report


def _with_preconditioner(solver: Any, preconditioner: Any) -> Any:
    """The solver with its preconditioner put back (None: as it is)."""
    if preconditioner is None:
        return solver
    return dataclasses.replace(solver, preconditioner=preconditioner)


@functools.partial(scimba.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4))
def _solve_with_implicit_diff(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    scheme_pytree: Any,
    dofsl_init: scimba.xp.ndarray,
    preconditioner: Any,
    adjoint_init: scimba.xp.ndarray | None,
) -> tuple[scimba.xp.ndarray, SolveReport]:
    """``solve_with_implicit_diff``, the preconditioner an argument."""
    return _forward(
        _with_preconditioner(solver, preconditioner),
        scheme_pytree,
        dofsl_init,
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
    )


def _solve_fwd(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    scheme_pytree: Any,
    dofsl_init: scimba.xp.ndarray,
    preconditioner: Any,
    adjoint_init: scimba.xp.ndarray | None,
) -> tuple[tuple[scimba.xp.ndarray, SolveReport], tuple[Any, ...]]:
    result = _forward(
        _with_preconditioner(solver, preconditioner),
        scheme_pytree,
        dofsl_init,
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
    )
    dofsl_sol, _ = result
    return result, (scheme_pytree, dofsl_sol, preconditioner, adjoint_init)


def _solve_bwd(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    res: tuple[Any, ...],
    g: tuple[scimba.xp.ndarray, scimba.xp.ndarray],
) -> tuple[Any, ...]:
    """Backward pass: solve ``(dF/du)^T lam = -g``, pull ``lam`` back through ``F``."""
    scheme_pytree, dofsl_sol, preconditioner, adjoint_init = res
    g_dofsl, _ = g  # the report carries no gradient

    lam = _with_preconditioner(solver, preconditioner).adjoint_solve(
        scheme_pytree,
        dofsl_sol,
        -g_dofsl.reshape(-1),
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
        lam_init=None if adjoint_init is None else adjoint_init.reshape(-1),
    )

    _, vjp_fn_scheme = scimba.vjp(
        lambda sp: assembly_fn(sp, dofsl_sol).reshape(-1), scheme_pytree
    )
    (g_scheme,) = vjp_fn_scheme(lam)

    lam_out = None if adjoint_init is None else lam.reshape(adjoint_init.shape)
    # `None`: symbolic zeros (the solution itself when warm-starting).
    u_out = None if adjoint_init is None else dofsl_sol.reshape(adjoint_init.shape)
    return g_scheme, u_out, None, lam_out


_solve_with_implicit_diff.defvjp(_solve_fwd, _solve_bwd)


def _unflattened(treedefs: tuple, scheme_leaves: list, pre_leaves: list) -> tuple:
    """The scheme and the preconditioner back from their leaves."""
    unflatten = scimba.tree_util.tree_unflatten
    return unflatten(treedefs[0], scheme_leaves), unflatten(treedefs[1], pre_leaves)


@functools.partial(scimba.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4, 5))
def _flat_solve_with_implicit_diff(
    solver, assembly_fn, jacobian_fn, jvp_fn, linearize_fn, treedefs,
    scheme_leaves, dofsl_init, pre_leaves, adjoint_init,
):  # fmt: skip
    """``_solve_with_implicit_diff`` on the leaves of the scheme and preconditioner."""
    scheme, pre = _unflattened(treedefs, scheme_leaves, pre_leaves)
    return _forward(
        _with_preconditioner(solver, pre), scheme, dofsl_init,
        assembly_fn, jacobian_fn, jvp_fn, linearize_fn,
    )  # fmt: skip


def _flat_solve_fwd(
    solver, assembly_fn, jacobian_fn, jvp_fn, linearize_fn, treedefs,
    scheme_leaves, dofsl_init, pre_leaves, adjoint_init,
):  # fmt: skip
    scheme, pre = _unflattened(treedefs, scheme_leaves, pre_leaves)
    result, (_, dofsl_sol, _, _) = _solve_fwd(
        solver, assembly_fn, jacobian_fn, jvp_fn, linearize_fn,
        scheme, dofsl_init, pre, adjoint_init,
    )  # fmt: skip
    return result, (scheme_leaves, dofsl_sol, pre_leaves, adjoint_init)


def _flat_solve_bwd(
    solver, assembly_fn, jacobian_fn, jvp_fn, linearize_fn, treedefs, res, g
):  # fmt: skip
    scheme_leaves, dofsl_sol, pre_leaves, adjoint_init = res
    scheme, pre = _unflattened(treedefs, scheme_leaves, pre_leaves)
    g_scheme, u_out, _, lam_out = _solve_bwd(
        solver, assembly_fn, jacobian_fn, jvp_fn, linearize_fn,
        (scheme, dofsl_sol, pre, adjoint_init), g,
    )  # fmt: skip
    return scimba.tree_util.tree_leaves(g_scheme), u_out, None, lam_out


_flat_solve_with_implicit_diff.defvjp(_flat_solve_fwd, _flat_solve_bwd)


# ── A batch of solves sharing part of their data ──────────────────────────────


def solve_batch_with_implicit_diff(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    build: Callable,
    shared: Any,
    items: Any,
    dofsl_init: scimba.xp.ndarray,
    adjoint_init: scimba.xp.ndarray | None = None,
    grouped: bool = False,
    stats_init: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, SolveReport]:
    """A batch of solves ``build(shared, item_b)``, differentiable w.r.t. both.

    Same forward and adjoints as a ``vmap`` of :func:`solve_with_implicit_diff`;
    the pullback through ``shared`` runs once for the whole batch.

    Args:
        solver: An :class:`AbstractNonlinearSolver`, applied to every item.
        assembly_fn: ``(scheme, dofsl) -> residual``.
        jacobian_fn: ``(scheme, dofsl) -> Jacobian``, or None.
        jvp_fn: ``(scheme, dofsl, v) -> J @ v``, or None.
        linearize_fn: ``(scheme, dofsl) -> (residual, v -> J @ v)``, or None.
        build: ``(shared, item) -> scheme``, non-differentiable itself.
        shared: What every solve reads (a medium, a network).
        items: What differs, stacked on a leading batch axis.
        dofsl_init: ``(B, ...)`` starting DOFs.
        adjoint_init: ``(B, ...)`` starting iterates of the adjoint solves, or
            None; its cotangent is the new adjoint.
        grouped: ``items`` is ``(group_data, member_data)`` with leaves ``(G, ...)``
            and ``(G, B, ...)``, one preconditioner per group, stacked.
        stats_init: ``(B, ..., N_SOLVE_STATS)`` zeros, or None: its cotangent
            is then what every forward and adjoint solve did
            (:data:`SOLVE_STATS`), read through the same channel as the warm
            starts (one more residual per forward solve and one more product
            per adjoint solve).

    Returns:
        ``(dofsl, report)``, both with the leading batch axis (or axes).
    """
    from scimba_jax.utils.scimba_pytree import ScimbaPytree

    preconditioner = getattr(solver, "preconditioner", None)
    if isinstance(preconditioner, ScimbaPytree) and dataclasses.is_dataclass(solver):
        solver = dataclasses.replace(solver, preconditioner=None)
    else:
        preconditioner = None
    # `build` may close over tracers: hoist them into an explicit argument.
    first = (
        (
            scimba.tree_util.tree_map(lambda leaf: leaf[0], items[0]),
            scimba.tree_util.tree_map(lambda leaf: leaf[0, 0], items[1]),
        )
        if grouped
        else scimba.tree_util.tree_map(lambda leaf: leaf[0], items)
    )
    converted, captured = scimba.closure_convert(build, shared, first)
    return _solve_batch(
        solver,
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
        _Hoisted(converted),
        grouped,
        (shared, tuple(captured)),
        items,
        dofsl_init,
        preconditioner,
        adjoint_init,
        stats_init,
    )


#: What the cotangent of ``stats_init`` holds per solve, in this order.
SOLVE_STATS = (
    "forward_iterations",
    "forward_initial_residual",
    "forward_residual",
    "adjoint_iterations",
    "adjoint_initial_residual",
    "adjoint_residual",
)
N_SOLVE_STATS = len(SOLVE_STATS)


class _Hoisted:
    """``build``, its captured values an argument: ``((shared, captured), item)``.

    Args:
        converted: ``(shared, item, *captured) -> scheme``, from
            ``scimba.closure_convert``.
    """

    def __init__(self, converted: Callable):
        self.converted = converted

    def __call__(self, shared_and_captured: tuple, item: Any) -> Any:
        shared, captured = shared_and_captured
        return self.converted(shared, item, *captured)


@functools.partial(scimba.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4, 5, 6))
def _solve_batch(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    build: Callable,
    grouped: bool,
    shared: Any,
    items: Any,
    dofsl_init: scimba.xp.ndarray,
    preconditioner: Any,
    adjoint_init: scimba.xp.ndarray | None,
    stats_init: scimba.xp.ndarray | None = None,
) -> tuple[scimba.xp.ndarray, SolveReport]:
    """``solve_batch_with_implicit_diff``, the preconditioner an argument."""
    return _batch_forward(
        solver,
        preconditioner,
        grouped,
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
        build,
        shared,
        items,
        dofsl_init,
    )


def _batch_forward(
    solver: Any,
    preconditioner: Any,
    grouped: bool,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    build: Callable,
    shared: Any,
    items: Any,
    dofsl_init: scimba.xp.ndarray,
) -> tuple[scimba.xp.ndarray, SolveReport]:
    """Every item's forward, vmapped: the primal of :func:`_solve_batch`."""

    def solve_group(group_preconditioner, group, members, starts):
        run = _with_preconditioner(solver, group_preconditioner)

        def one(member, start):
            item = member if group is None else (group, member)
            return _forward(
                run,
                build(shared, item),
                start,
                assembly_fn,
                jacobian_fn,
                jvp_fn,
                linearize_fn,
            )

        return scimba.vmap(one)(members, starts)

    if grouped:
        return scimba.vmap(solve_group)(preconditioner, *items, dofsl_init)
    return solve_group(preconditioner, None, items, dofsl_init)


def _solve_batch_fwd(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    build: Callable,
    grouped: bool,
    shared: Any,
    items: Any,
    dofsl_init: scimba.xp.ndarray,
    preconditioner: Any,
    adjoint_init: scimba.xp.ndarray | None,
    stats_init: scimba.xp.ndarray | None = None,
) -> tuple[tuple[scimba.xp.ndarray, SolveReport], tuple[Any, ...]]:
    result = _batch_forward(
        solver,
        preconditioner,
        grouped,
        assembly_fn,
        jacobian_fn,
        jvp_fn,
        linearize_fn,
        build,
        shared,
        items,
        dofsl_init,
    )
    forward_stats = None
    if stats_init is not None:
        dofsl, report = result
        first = _batch_map(
            lambda item, start: scimba.xp.linalg.norm(
                assembly_fn(build(shared, item), start).reshape(-1)
            ),
            grouped,
            items,
            dofsl_init,
        )
        forward_stats = (
            scimba.xp.asarray(report.n_linear, dtype=dofsl.dtype),
            first.astype(dofsl.dtype),
            scimba.xp.asarray(report.residual, dtype=dofsl.dtype),
        )
    residuals = (shared, items, result[0], preconditioner, adjoint_init)
    return result, residuals + (forward_stats,)


def _batch_map(fn: Callable, grouped: bool, items: Any, *batched: Any) -> Any:
    """``fn(item, *b)`` over a batch, grouped (``(group, members)``) or not."""
    if not grouped:
        return scimba.vmap(fn)(items, *batched)

    def group(group_data, members, *rest):
        return scimba.vmap(lambda m, *r: fn((group_data, m), *r))(members, *rest)

    return scimba.vmap(group)(*items, *batched)


def _solve_batch_bwd(
    solver: Any,
    assembly_fn: Callable,
    jacobian_fn: Callable | None,
    jvp_fn: Callable | None,
    linearize_fn: Callable | None,
    build: Callable,
    grouped: bool,
    res: tuple[Any, ...],
    g: tuple[scimba.xp.ndarray, Any],
) -> tuple[Any, ...]:
    """The adjoints, batched; then one pullback of the summed contraction."""
    shared, items, dofsl_sol, preconditioner, adjoint_init, forward_stats = res
    g_dofsl, _ = g
    with_stats = forward_stats is not None

    def adjoints(group_preconditioner, group, members, solutions, cotangents, starts):
        run = _with_preconditioner(solver, group_preconditioner)

        def adjoint(member, solution, cotangent, start):
            item = member if group is None else (group, member)
            args = (
                build(shared, item),
                solution,
                -cotangent.reshape(-1),
                assembly_fn,
                jacobian_fn,
                jvp_fn,
                linearize_fn,
                None if start is None else start.reshape(-1),
            )
            if not with_stats:
                return run.adjoint_solve(*args)
            lam, (count, first, last) = run.adjoint_solve_report(*args)
            dtype = solution.dtype
            stats = scimba.xp.stack(
                [scimba.xp.asarray(v).astype(dtype) for v in (count, first, last)]
            )
            return lam, stats

        if starts is None:
            return scimba.vmap(lambda i, s, c: adjoint(i, s, c, None))(
                members, solutions, cotangents
            )
        return scimba.vmap(adjoint)(members, solutions, cotangents, starts)

    if grouped:
        if adjoint_init is None:
            lam = scimba.vmap(lambda p, gr, m, s, c: adjoints(p, gr, m, s, c, None))(
                preconditioner, *items, dofsl_sol, g_dofsl
            )
        else:
            lam = scimba.vmap(adjoints)(
                preconditioner, *items, dofsl_sol, g_dofsl, adjoint_init
            )
    else:
        lam = adjoints(preconditioner, None, items, dofsl_sol, g_dofsl, adjoint_init)
    adjoint_stats = None
    if with_stats:
        lam, adjoint_stats = lam

    # The batch sum is inside the pulled-back function: `shared` is pulled once.
    def contracted(shared, items):
        def residual(item, solution):
            return assembly_fn(build(shared, item), solution).reshape(-1)

        if grouped:

            def group_residuals(group, members, solutions):
                return scimba.vmap(lambda m, sol: residual((group, m), sol))(
                    members, solutions
                )

            residuals = scimba.vmap(group_residuals)(*items, dofsl_sol)
        else:
            residuals = scimba.vmap(residual)(items, dofsl_sol)
        return scimba.xp.sum(residuals * lam.reshape(residuals.shape))

    _, pullback = scimba.vjp(contracted, shared, items)
    g_shared, g_items = pullback(scimba.xp.ones(()))
    lam_out = None if adjoint_init is None else lam.reshape(adjoint_init.shape)
    u_out = None if adjoint_init is None else dofsl_sol.reshape(adjoint_init.shape)
    stats_out = None
    if with_stats:
        stats_out = scimba.xp.concatenate(
            [scimba.xp.stack(forward_stats, -1), adjoint_stats], -1
        )
    return g_shared, g_items, u_out, None, lam_out, stats_out


_solve_batch.defvjp(_solve_batch_fwd, _solve_batch_bwd)
