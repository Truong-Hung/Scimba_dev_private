"""Global closure of an FE scheme: ``u = u_h + g``, ``g`` read from every DOF.

``u_h = sum_j alpha_j phi_j`` on the scheme's space ``V_h``; ``g = sum_k
gamma_k psi_k`` on a space ``W`` of the same mesh (a :class:`ClosureOp` on the
space); ``gamma = mask * G(alpha)``, ``G`` non local (a network reading every
DOF). The residual is the scheme's at ``u_h + g``, tested on ``V_h``. Design
and measurements: ``notes/post_processing_closures_plan.md`` (section 9) and
``notes/global_closure.md`` of this folder.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
from typing import Any, Callable, NamedTuple

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.galerkin import (
    Galerkin,
    _prepare_preconditioner,
)
from scimba_jax.linear_approximation.galerkin.time_discrete_galerkin_scheme import (
    _scheme_linearisation,
)
from scimba_jax.linear_approximation.solvers.newton import (
    NewtonKrylov,
    NewtonSolver,
    make_solver,
)
from scimba_jax.physical_models.abstract_postprocessing_op import ClosureOp
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.memo import memo
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class ClosureReport(NamedTuple):
    """A closed solve: the composite Newton's report and the fixed point's.

    Attributes:
        n_iter: Composite Newton iterations (0 when the fixed point converged).
        residual: ``||R(alpha, G(alpha))||`` at the returned state.
        converged: Whether ``residual <= tol``.
        n_linear: Krylov iterations, fixed point and composite Newton.
        n_outer: Fixed-point iterations (0 with ``closure_iteration="newton"``).
        contraction: Last ``|alpha_{k+1} - alpha_k| / |alpha_k - alpha_{k-1}|``.
    """

    n_iter: Any
    residual: Any
    converged: Any
    n_linear: Any
    n_outer: Any
    contraction: Any


def with_closure_dofs(scheme: Any, gamma: Any) -> Any:
    """``scheme`` whose :class:`ClosureOp` reads ``gamma`` (shallow copies).

    Args:
        scheme: An FE scheme whose one space carries a ``ClosureOp``.
        gamma: The DOFs of ``g``.

    Returns:
        The scheme with ``gamma`` in the operator.
    """
    out = copy.copy(scheme)
    space = copy.copy(scheme.variables_list[0])
    op = copy.copy(space.post_processing)
    op.gamma = gamma
    space.post_processing = op
    out.variables_list = [space]
    return out


def _closure_operator(scheme: Any) -> ClosureOp:
    """The scheme's ``ClosureOp``, checked."""
    spaces = getattr(scheme, "variables_list", None)
    if spaces is None or len(spaces) != 1:
        raise ValueError(
            "ClosedScheme closes a scheme on ONE FE space (its post-processing "
            "is the ClosureOp)."
        )
    op = getattr(spaces[0], "post_processing", None)
    if not isinstance(op, ClosureOp):
        raise TypeError(
            "the scheme's space must carry the closure's representation: "
            "VariablesFE(..., post_processing=ClosureOp(W)), W an FE space on "
            f"the same mesh; got {type(op).__name__}."
        )
    return op


def _positions(space: Any) -> np.ndarray:
    """Every DOF's position (nodal spaces)."""
    n = int(space.dofsl.shape[0])
    return np.asarray(space.boundary_dof_positions(np.arange(n)))


def held_closure_dofs(scheme: Any, surplus: bool = True) -> np.ndarray:
    """The DOFs of ``W`` the mask zeroes: under ``V_h``'s nodes, on Dirichlet sides.

    ``surplus``: ``W``'s DOFs at the nodes of ``V_h`` (both nodal), so that
    ``I_h g = 0`` and ``g`` adds what ``V_h`` cannot hold (hierarchical
    surplus). Dirichlet: ``W``'s DOFs on the sides the scheme constrains, so
    that ``u_h + g`` takes the datum.

    Args:
        scheme: The FE scheme whose space carries a ``ClosureOp``.
        surplus: Whether to zero the DOFs at ``V_h``'s nodes.

    Returns:
        Sorted node indices of ``W`` (numpy).

    Raises:
        ValueError: If ``surplus`` and a node of ``V_h`` is not a node of ``W``
            (``Q_3`` over ``Q_2``: take ``surplus=False``, or a ``W`` whose
            nodes contain ``V_h``'s, ``Q_2`` over ``Q_1``).
    """
    op = _closure_operator(scheme)
    space, closure_space = scheme.variables_list[0], op.space
    held = []
    for key, condition in getattr(scheme.pde, "boundary_conditions", {}).items():
        if isinstance(condition, Dirichlet):
            for _space, side in scheme._resolve_key(key):
                held.append(np.asarray(closure_space.boundary_dofs(side)))
    if surplus:
        fine, nodes = _positions(closure_space), _positions(space)
        n_w = fine.shape[0]
        # positions matched to 1e-9 of the domain's size
        scale = 1e-9 * max(1.0, float(np.max(np.abs(fine))))
        both = np.round(np.concatenate([fine, nodes]) / scale).astype(np.int64)
        _, inverse = np.unique(both, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        at_nodes = np.nonzero(np.isin(inverse[:n_w], inverse[n_w:]))[0]
        if at_nodes.size != nodes.shape[0]:
            raise ValueError(
                f"{nodes.shape[0] - at_nodes.size} nodes of the solved space are "
                "not nodes of W: the hierarchical surplus zeroes W's DOFs there. "
                "Take W's nodes containing V_h's (Q2 over Q1), or surplus=False."
            )
        held.append(at_nodes)
    if not held:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(held)).astype(np.int64)


class FieldClosure(ScimbaPytree):
    """``G(alpha) = N(x_k)``: a field of ``x`` alone, read at ``W``'s nodes.

    The closure that does not read the FE DOFs: ``g`` is the nodal
    interpolant on ``W`` of ``N`` (masked as any closure). The simplest
    closure to train, and an enrichment ``u_h + N`` written as a closure.

    Args:
        field: ``N``, ``x (dim,) -> (out,)``: a network (its trainable
            leaves learn) or a callable.
        space: ``W``, a nodal FE space (its DOF positions).
    """

    def __init__(self, field: Callable, space: Any):
        self.field = field
        # Floats: a child (data of the closure, not a compile constant).
        self.points = scimba.xp.asarray(_positions(space))

    def __call__(self, dofsl: Any) -> Any:
        """``N`` at the nodes of ``W``; ``dofsl`` is not read.

        Args:
            dofsl: ``alpha`` (unused).

        Returns:
            ``(n_nodes, out)``.
        """
        del dofsl
        return scimba.vmap(lambda x: scimba.xp.atleast_1d(self.field(x)))(self.points)


class ClosedScheme(Galerkin):
    """An FE scheme closed by ``u = u_h + g``, ``gamma = mask * G(alpha)``.

    ``R(alpha) = <F(u_h + g_alpha), phi_i>``, the scheme's residual with the
    closure's DOFs ``gamma = G(alpha)`` written into its :class:`ClosureOp`;
    tested on ``V_h`` only. Every solve entry of :class:`Galerkin` is
    inherited (``solve``, ``solve_pure``, ``solve_pure_batch``, the implicit
    differentiation: the gradient reaches ``G``'s parameters through the
    residual). The linearisation is ``v -> J_u v + J_g (L_G v)``: the scheme's
    own (element blocks) plus the residual linearised in ``gamma`` composed
    with the network's linearisation; the composite Jacobian is not
    symmetric. No element blocks of the composite: a block consumer would
    take ``J_u`` for the Jacobian. A preconditioner is built on the FE scheme
    (``preconditioner_scheme``), e.g. ``MG(hierarchy, own_operator=True)``.

    Args:
        scheme: The FE scheme, its one space carrying ``ClosureOp(W)``.
        closure: ``G``, ``alpha (flat) -> values`` of ``W``'s DOF count; a
            network (its trainable leaves learn through the solve) or a
            callable.
        surplus: Zero ``W``'s DOFs at ``V_h``'s nodes (hierarchical surplus).
    """

    def __init__(self, scheme: Any, closure: Callable, surplus: bool = True):
        op = _closure_operator(scheme)
        self.scheme = scheme
        self.closure = closure
        self.closure_shape = tuple(int(n) for n in op.space.dofsl.shape)
        # Integer topology: static (aux_data).
        self.held_dofs = held_closure_dofs(scheme, surplus)

    def with_closure(self, closure: Callable) -> ClosedScheme:
        """This scheme with another ``G`` (a shallow copy; nothing recomputed).

        The ``build`` of a batch over networks:
        ``solve_pure_batch(lambda c, g: c.with_closure(g), closed, stacked)``.

        Args:
            closure: The new ``G``.

        Returns:
            The closed scheme reading ``closure``.
        """
        out = copy.copy(self)
        out.closure = closure
        return out

    # -- what the solve entries read ---------------------------------------

    @property
    def pde(self) -> Any:
        """The FE scheme's physical model."""
        return self.scheme.pde

    @property
    def preconditioner_scheme(self) -> Any:
        """What a preconditioner is built on: the FE scheme (``J_u``)."""
        return self.scheme

    @property
    def variables(self) -> Any:
        """The FE space; after :meth:`solve` it evaluates ``u_h + g``."""
        return self.scheme.variables

    def prepare(self) -> None:
        """Prepare the FE scheme's assembly plan."""
        prepare = getattr(self.scheme, "prepare", None)
        if prepare is not None:
            prepare()

    def _initial_dofs(self) -> Any:
        """The FE scheme's starting DOFs."""
        return self.scheme._initial_dofs()

    def _store_dofs(self, dofsl_sol: Any) -> None:
        """Store ``alpha`` in the space and ``G(alpha)`` in its operator."""
        self.scheme._store_dofs(dofsl_sol)
        _closure_operator(self.scheme).gamma = _closure_dofs_jit(self, dofsl_sol)

    def field(self, dofsl: Any) -> Any:
        """The FE scheme's field at ``alpha``, with ``g = G(alpha)``.

        Args:
            dofsl: ``alpha``.

        Returns:
            The space holding ``alpha``, evaluating ``u_h + g``.
        """
        gamma = ClosedScheme.closure_dofs(self, dofsl)
        return with_closure_dofs(self.scheme, gamma).field(dofsl)

    def evaluation_variables(self, dofsl: Any) -> Any:
        """The space evaluating ``u_h + g`` at ``alpha``, ``g = G(alpha)``.

        What an approximation space wrapping the solve evaluates
        (``DGEllipticApproximationSpace``): ``G`` is applied to the DOFs it is
        given, so ``u`` depends on ``G``'s parameters directly and through
        ``alpha``.

        Args:
            dofsl: ``alpha``.

        Returns:
            The FE space whose ``ClosureOp`` holds ``G(alpha)``.
        """
        gamma = ClosedScheme.closure_dofs(self, dofsl)
        return with_closure_dofs(self.scheme, gamma).variables

    # -- the closure and the residual --------------------------------------

    @staticmethod
    def closure_dofs(closed: ClosedScheme, dofsl: Any) -> Any:
        """``gamma = mask * G(alpha)``, shaped like ``W``'s DOFs.

        Args:
            closed: The closed scheme.
            dofsl: ``alpha``.

        Returns:
            ``gamma``.
        """
        gamma = scimba.xp.reshape(
            closed.closure(dofsl.reshape(-1)), closed.closure_shape
        )
        if closed.held_dofs.size:
            gamma = scimba.at(gamma)[closed.held_dofs].set(0.0)
        return gamma

    @staticmethod
    def _assembly_scheme_pure(closed: ClosedScheme, dofsl: Any) -> Any:
        """``R(alpha) = R_h(alpha; gamma = G(alpha))``."""
        inner = with_closure_dofs(
            closed.scheme, ClosedScheme.closure_dofs(closed, dofsl)
        )
        return type(inner)._assembly_scheme_pure(inner, dofsl)

    @staticmethod
    def _linearize_scheme(closed: ClosedScheme, dofsl: Any) -> tuple:
        """``(R(alpha), v -> J_u v + J_g (L_G v))``, the FE part in blocks.

        ``J_u`` is the FE scheme's own linearisation at ``gamma`` frozen,
        ``J_g`` its residual linearised in ``gamma`` at ``alpha`` frozen,
        ``L_G`` the network's linearisation alone.
        """
        shape = dofsl.shape
        gamma, closure_lin = scimba.linearize(
            lambda a: ClosedScheme.closure_dofs(closed, a), dofsl
        )
        inner = with_closure_dofs(closed.scheme, gamma)
        residual, fe_operator = _scheme_linearisation(inner, dofsl)
        cls = type(inner)
        _, closure_operator = scimba.linearize(
            lambda g: cls._assembly_scheme_pure(
                with_closure_dofs(closed.scheme, g), dofsl
            ),
            gamma,
        )

        def operator(v: Any) -> Any:
            v = v.reshape(shape)
            return fe_operator(v).reshape(shape) + closure_operator(
                closure_lin(v)
            ).reshape(shape)

        return residual.reshape(shape), operator

    @staticmethod
    def _jacobian_vector_product(closed: ClosedScheme, dofsl: Any, v: Any) -> Any:
        """``J v``, through :meth:`_linearize_scheme`."""
        return ClosedScheme._linearize_scheme(closed, dofsl)[1](v)

    @staticmethod
    def _jacobian_scheme(closed: ClosedScheme, dofsl: Any) -> Any:
        """The dense ``J_u + (dR/dgamma)(dG/dalpha)`` (small cases)."""
        n = scimba.xp.size(dofsl)
        gamma = ClosedScheme.closure_dofs(closed, dofsl)
        inner = with_closure_dofs(closed.scheme, gamma)
        cls = type(inner)
        j_u = cls._jacobian_scheme(inner, dofsl).reshape(n, n)

        def through_closure(a: Any) -> Any:
            g = ClosedScheme.closure_dofs(closed, a.reshape(dofsl.shape))
            return cls._assembly_scheme_pure(
                with_closure_dofs(closed.scheme, g), dofsl
            ).reshape(-1)

        return j_u + scimba.jacfwd(through_closure)(dofsl.reshape(-1))

    # -- solves ------------------------------------------------------------

    @staticmethod
    def solve_pure(
        scheme_pytree: ClosedScheme,
        dofsl_init: Any = None,
        matrix_free: bool = True,
        solver: Any = None,
        adjoint_init: Any = None,
        closure_iteration: str = "newton",
        inner_solver: Any = None,
        max_outer: int = 50,
        **newton_kwargs: Any,
    ) -> tuple[Any, ClosureReport]:
        """``(alpha, report)``: the closed problem, differentiable w.r.t. the scheme.

        ``closure_iteration="newton"``: the composite Newton (``solver``).
        ``"fixed_point"``: ``gamma_k = G(alpha_k)`` frozen, ``alpha_{k+1}`` the
        FE scheme's solve by ``inner_solver`` (any solver of the FE scheme,
        multigrid included), until the composite residual is below the
        solver's ``tol``; then the composite solve from there (0 iteration
        when converged), which carries the implicit differentiation. A
        contraction ``>= 1`` or ``max_outer`` hands over to the composite
        Newton from the last iterate.

        Args:
            scheme_pytree: The closed scheme.
            dofsl_init: Starting ``alpha``; the FE scheme's by default.
            matrix_free: Default solver: ``NewtonKrylov`` (BiCGSTAB) if True,
                the dense ``NewtonSolver`` otherwise.
            solver: The composite solver (``NewtonKrylov`` with BiCGSTAB or
                GMRES, or ``NewtonSolver``).
            adjoint_init: Start of the adjoint solve, or None.
            closure_iteration: ``"newton"`` or ``"fixed_point"``.
            inner_solver: The fixed point's FE solver; ``solver`` by default.
            max_outer: Cap on the fixed-point iterations.
            **newton_kwargs: Settings of the default solver.

        Returns:
            ``(alpha, ClosureReport)``.

        Raises:
            ValueError: On an unknown ``closure_iteration``.
        """
        solver = _composite_solver(solver, matrix_free, newton_kwargs)
        if dofsl_init is None:
            dofsl_init = scheme_pytree._initial_dofs()
        outer = None
        if closure_iteration == "fixed_point":
            inner = solver if inner_solver is None else inner_solver
            dofsl_init, outer = _fixed_point(
                scheme_pytree, dofsl_init, inner, solver.tol, max_outer
            )
        elif closure_iteration != "newton":
            raise ValueError(
                f"closure_iteration={closure_iteration!r}: expected 'newton' or "
                "'fixed_point'."
            )
        dofsl, report = Galerkin.solve_pure(
            scheme_pytree, dofsl_init, solver=solver, adjoint_init=adjoint_init
        )
        return dofsl, _report(report, outer)

    @staticmethod
    def solve_pure_batch(
        build: Callable,
        shared: Any,
        items: Any,
        dofsl_init: Any = None,
        solver: Any = None,
        adjoint_init: Any = None,
        matrix_free: bool = True,
        grouped: bool = False,
        closure_iteration: str = "newton",
        inner_solver: Any = None,
        max_outer: int = 50,
        **newton_kwargs: Any,
    ) -> tuple[Any, ClosureReport]:
        """A batch of closed solves, :meth:`Galerkin.solve_pure_batch` behind.

        The fixed point runs vmapped over the items, then the batched
        composite solve carries the implicit differentiation. Not jitted:
        call it inside a ``scimba.jit``.

        Args:
            build: ``(shared, item) -> ClosedScheme``.
            shared: What every item reads.
            items: What differs, stacked on a leading axis.
            dofsl_init: ``(B, ...)`` starting DOFs, or None.
            solver: See :meth:`solve_pure`.
            adjoint_init: ``(B, ...)`` adjoint starts, or None.
            matrix_free: See :meth:`solve_pure`.
            grouped: See :meth:`Galerkin.solve_pure_batch` (newton only).
            closure_iteration: See :meth:`solve_pure`.
            inner_solver: See :meth:`solve_pure`.
            max_outer: See :meth:`solve_pure`.
            **newton_kwargs: Settings of the default solver.

        Returns:
            ``(alpha, ClosureReport)`` with the leading batch axis.

        Raises:
            ValueError: On an unknown ``closure_iteration``.
            NotImplementedError: For a grouped batch by fixed point.
        """
        solver = _composite_solver(solver, matrix_free, newton_kwargs)
        outer = None
        if closure_iteration == "fixed_point":
            if grouped:
                raise NotImplementedError("a grouped batch is solved by 'newton'.")
            if dofsl_init is None:
                first = scimba.tree_util.tree_map(lambda leaf: leaf[0], items)
                start = build(shared, first)._initial_dofs()
                batch = scimba.tree_util.tree_leaves(items)[0].shape[:1]
                dofsl_init = scimba.xp.broadcast_to(start, batch + start.shape)
            inner = solver if inner_solver is None else inner_solver
            frozen = scimba.lax.stop_gradient(shared)

            def one(item: Any, start: Any) -> tuple:
                return _fixed_point(
                    build(frozen, item), start, inner, solver.tol, max_outer
                )

            dofsl_init, outer = scimba.vmap(one)(
                scimba.lax.stop_gradient(items), dofsl_init
            )
        elif closure_iteration != "newton":
            raise ValueError(
                f"closure_iteration={closure_iteration!r}: expected 'newton' or "
                "'fixed_point'."
            )
        dofsl, report = Galerkin.solve_pure_batch(
            build,
            shared,
            items,
            dofsl_init,
            solver=solver,
            adjoint_init=adjoint_init,
            grouped=grouped,
        )
        return dofsl, _report(report, outer)

    @staticmethod
    def solve(
        scheme_pytree: ClosedScheme,
        dofsl_init: Any = None,
        matrix_free: bool = True,
        verbose: bool = False,
        return_report: bool = False,
        solver: Any = None,
        **options: Any,
    ) -> Any:
        """:meth:`solve_pure`, then store ``alpha`` and ``G(alpha)``.

        Args:
            scheme_pytree: The closed scheme.
            dofsl_init: Starting ``alpha``.
            matrix_free: See :meth:`solve_pure`.
            verbose: Print the report.
            return_report: Also return the report.
            solver: See :meth:`solve_pure`.
            **options: ``closure_iteration``, ``inner_solver``, ``max_outer``,
                or the default solver's settings.

        Returns:
            The scheme, or ``(scheme, report)``.
        """
        dofsl, report = ClosedScheme.solve_pure(
            scheme_pytree, dofsl_init, matrix_free=matrix_free, solver=solver, **options
        )
        if verbose:
            scimba.debug.print(
                "  closure: {o} fixed-point iterations, Newton {n}, residual "
                "{r:.3e}, Krylov {k}",
                o=report.n_outer,
                n=report.n_iter,
                r=report.residual,
                k=report.n_linear,
            )
        scheme_pytree._store_dofs(dofsl)
        return (scheme_pytree, report) if return_report else scheme_pytree


_closure_dofs_jit = scimba.jit(ClosedScheme.closure_dofs)


def _composite_solver(solver: Any, matrix_free: bool, options: dict) -> Any:
    """The composite solver, the default one BiCGSTAB; refuse what would be wrong."""
    if solver is None and matrix_free:
        options = {"cg_solver": "bicgstab", **options}
    solver = make_solver(solver, matrix_free, **options)
    if not isinstance(solver, (NewtonKrylov, NewtonSolver)):
        raise ValueError(
            f"{type(solver).__name__} on a closed scheme: the problem is "
            "nonlinear in alpha through G; use NewtonKrylov (BiCGSTAB or GMRES) "
            "or NewtonSolver. A one-step linear solve is the fixed point's "
            "inner_solver."
        )
    if isinstance(solver, NewtonKrylov):
        if solver.cg_solver == "lax":
            raise ValueError(
                "the composite Jacobian J_u + J_g L_G is not symmetric: CG "
                "('lax') does not apply; use cg_solver='bicgstab' or 'gmres'."
            )
        if solver.adjoint != "transpose":
            raise ValueError(
                "the composite adjoint is the transpose of J_u + J_g L_G "
                "(adjoint='transpose')."
            )
    if getattr(solver, "operator_source", "own") == "preconditioner":
        raise ValueError(  # pragma: no cover - Newton solvers have none
            "operator_source='preconditioner' takes J_u for the Jacobian."
        )
    return solver


def _report(report: Any, outer: Any) -> ClosureReport:
    """The composite report, with the fixed point's counts."""
    if outer is None:
        zero = scimba.xp.zeros_like(report.n_iter)
        return ClosureReport(
            report.n_iter,
            report.residual,
            report.converged,
            report.n_linear,
            zero,
            scimba.xp.zeros_like(report.residual),
        )
    n_outer, contraction, n_linear = outer
    return ClosureReport(
        report.n_iter,
        report.residual,
        report.converged,
        report.n_linear + n_linear,
        n_outer,
        contraction,
    )


def _fixed_point(
    closed: ClosedScheme, dofsl_init: Any, inner_solver: Any, tol: float, max_outer: int
) -> tuple:
    """The fixed point, gradient-free: ``(alpha, (n_outer, contraction, n_linear))``."""
    if getattr(inner_solver, "operator_source", "own") == "preconditioner":
        raise ValueError(
            "the fixed point's inner solves change their linearisation point: "
            "operator_source='preconditioner' would read a stale operator."
        )
    cls = type(closed.scheme)
    fns = (
        cls._make_assembly_fn(),
        cls._make_jacobian_fn() if inner_solver.needs_jacobian else None,
        cls._make_jvp_base_fn() if inner_solver.needs_jvp else None,
        cls._make_linearize_fn() if inner_solver.needs_linearize else None,
    )
    preconditioner = getattr(inner_solver, "preconditioner", None)
    if isinstance(preconditioner, ScimbaPytree) and dataclasses.is_dataclass(
        inner_solver
    ):
        template = dataclasses.replace(inner_solver, preconditioner=None)
    else:
        template, preconditioner = inner_solver, None
    _prepare_preconditioner(inner_solver, closed.scheme)
    run = _fixed_point_program(template, *fns, float(tol), int(max_outer))
    return run(closed, dofsl_init, preconditioner)


@memo
def _fixed_point_program(
    template: Any,
    assembly_fn: Callable,
    jacobian_fn: Any,
    jvp_fn: Any,
    linearize_fn: Any,
    tol: float,
    max_outer: int,
) -> Callable:
    """The jitted fixed point, keyed on the inner solver's structure."""
    xp = scimba.xp

    def run(closed: ClosedScheme, alpha0: Any, preconditioner: Any) -> tuple:
        solver = (
            template
            if preconditioner is None
            else dataclasses.replace(template, preconditioner=preconditioner)
        )
        closed = scimba.lax.stop_gradient(closed)
        alpha0 = scimba.lax.stop_gradient(alpha0)

        def composite_norm(alpha: Any, gamma: Any) -> Any:
            inner = with_closure_dofs(closed.scheme, gamma)
            return xp.linalg.norm(assembly_fn(inner, alpha))

        def cond(state: tuple) -> Any:
            _, _, residual, k, _, contraction, _, stop = state
            return (residual > tol) & (k < max_outer) & (contraction < 1.0) & ~stop

        def body(state: tuple) -> tuple:
            alpha, gamma, _, k, step_prev, _, n_linear, _ = state
            inner = with_closure_dofs(closed.scheme, gamma)
            new, report = solver.forward(
                inner, alpha, assembly_fn, jacobian_fn, jvp_fn, linearize_fn
            )
            gamma_new = ClosedScheme.closure_dofs(closed, new)
            residual = composite_norm(new, gamma_new)
            finite = xp.isfinite(residual)
            step = xp.linalg.norm(new - alpha)
            contraction = xp.where(k > 0, step / xp.maximum(step_prev, 1e-300), 0.0)
            # A failed inner solve: keep the last iterate, stop (Newton takes over).
            return (
                xp.where(finite, new, alpha),
                xp.where(finite, gamma_new, gamma),
                xp.where(finite, residual, xp.inf),
                k + 1,
                step,
                contraction,
                n_linear + report.n_linear,
                ~finite,
            )

        gamma0 = ClosedScheme.closure_dofs(closed, alpha0)
        zero = xp.zeros((), dtype=int)
        state = (
            alpha0,
            gamma0,
            composite_norm(alpha0, gamma0),
            zero,
            xp.zeros((), alpha0.dtype),
            xp.zeros((), alpha0.dtype),
            zero,
            xp.zeros((), dtype=bool),
        )
        alpha, _, _, k, _, contraction, n_linear, _ = scimba.lax.while_loop(
            cond, body, state
        )
        return alpha, (k, contraction, n_linear)

    if scimba.get_backend() != "jax":
        return scimba.jit(run)

    @functools.partial(scimba.jit, static_argnums=0)
    def run_flat(treedef: Any, leaves: list, alpha0: Any) -> tuple:
        closed, preconditioner = scimba.tree_util.tree_unflatten(treedef, leaves)
        return run(closed, alpha0, preconditioner)

    def call(closed: ClosedScheme, alpha0: Any, preconditioner: Any) -> tuple:
        leaves, treedef = scimba.tree_util.tree_flatten((closed, preconditioner))
        return run_flat(treedef, leaves, alpha0)

    return call
