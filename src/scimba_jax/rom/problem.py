"""A parametric stationary problem: ``mu -> scheme``, its solves and its pointwise data.

:class:`ParametricProblem` wraps ``build(shared, mu) -> scheme`` (a FEM or DG
Galerkin scheme, ``mu`` a leaf of the scheme as in ``snapshots.py``). It
solves (one ``mu``, or a batch through ``Galerkin.solve_pure_batch``), gives
the snapshots, the Dirichlet lifting, the FOM residual, and the flux ``N``
and tangent ``D`` at every quadrature point
(``linear_approximation/galerkin/pointwise.py``), all vmappable in ``mu``.
The assembly from given fields is :func:`assemble_from_tangents` and
:func:`assemble_from_flux` (re-exported here).
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Callable

import scimba
from scimba_jax.linear_approximation.galerkin.pointwise import (
    PointwiseTangents,
    assemble_from_flux,
    assemble_from_tangents,
    entity_groups,
    entity_values,
    make_state,
    pointwise,
)
from scimba_jax.rom.snapshots import Snapshots, _flat_dofs, _item, snapshots
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "ParametricProblem",
    "assemble_from_flux",
    "assemble_from_tangents",
    "pointwise_batch",
]


class ParametricProblem(ScimbaPytree):
    """``mu -> scheme`` with what a reduced model reads of it.

    ``build`` must be a stable callable (a module-level function: it is a
    static of every program built on the problem) and ``mu`` a leaf of the
    scheme it returns (a ``jnp`` value or a ``dynamic()`` field), never a
    value captured by a closure.

    The batched FOM solves (:meth:`solve_batch`, :meth:`snapshots`) run as one
    compiled program with the problem as its argument: a preconditioner
    set up in each solve (``per_solve``) would otherwise run its setup op by
    op under ``vmap`` (12 s per batch on the DG multigrid). The solver's
    pytree preconditioner is a child of the problem, so its arrays are
    arguments of that program, not constants.

    Args:
        build: ``(shared, mu) -> scheme``, a stationary FEM or DG scheme.
        shared: What every scheme reads (a pytree), or None.
        solver: The FOM solver (see ``Galerkin.solve_pure``), or None.
        matrix_free: See ``Galerkin.solve_pure``.
    """

    def __init__(
        self,
        build: Callable,
        shared: Any = None,
        solver: Any = None,
        matrix_free: bool = True,
    ):
        self.build = build
        self.shared = shared
        preconditioner = getattr(solver, "preconditioner", None)
        if isinstance(preconditioner, ScimbaPytree) and dataclasses.is_dataclass(
            solver
        ):
            # The arrays of a multigrid: children, not constants of the program.
            self.solver_template = dataclasses.replace(solver, preconditioner=None)
            self.preconditioner = preconditioner
        else:
            self.solver_template = solver
            self.preconditioner = None
        self.matrix_free = matrix_free

    @property
    def solver(self) -> Any:
        """The FOM solver, its preconditioner put back."""
        if self.preconditioner is None:
            return self.solver_template
        return dataclasses.replace(
            self.solver_template, preconditioner=self.preconditioner
        )

    def without_fom_preconditioner(self) -> "ParametricProblem":
        """A shallow copy without the FOM solver's pytree preconditioner.

        For a program that never solves the FOM (the online reduced solve):
        a multigrid's arrays would be flattened at every call (0.36 to 1.36 ms
        per online batch on the thermal block, measured).

        Returns:
            The copy (``self`` when there is no such preconditioner).
        """
        if self.preconditioner is None:
            return self
        copied = copy.copy(self)
        copied.preconditioner = None
        return copied

    # -- the scheme ---------------------------------------------------------
    def scheme(self, mu: Any) -> Any:
        """The scheme of one parameter.

        Args:
            mu: The parameter (a pytree; may be traced).

        Returns:
            ``build(shared, mu)``.
        """
        return self.build(self.shared, mu)

    def prepare(self, mu: Any) -> "ParametricProblem":
        """Build one scheme eagerly, before any trace.

        The first construction fills the meshes' stored geometry; inside a
        ``jit`` it would store tracers. The scheme's assembly plan is prepared
        too (``prepare``): inside a batched program it would be prepared in
        the trace, op by op (191 small compilations on the Stokes channel).
        :func:`~scimba_jax.rom.detect.detect` and the model builders call it
        with their first parameter.

        Args:
            mu: A concrete parameter.

        Returns:
            ``self``.
        """
        if not any(scimba.is_tracing(x) for x in scimba.tree_util.tree_leaves(mu)):
            scheme = self.scheme(mu)
            prepare = getattr(scheme, "prepare", None)
            if prepare is not None:
                prepare()
        return self

    def groups(self, mu: Any) -> tuple:
        """The entity groups of the scheme (static: the same for every ``mu``).

        Args:
            mu: A parameter.

        Returns:
            The ``EntityGroup`` tuple.
        """
        return entity_groups(self.scheme(mu))

    # -- FOM solves -----------------------------------------------------------
    def solve(self, mu: Any, dofs_init: Any = None) -> tuple:
        """The FOM solution of one parameter.

        Args:
            mu: The parameter.
            dofs_init: Starting DOFs, or None.

        Returns:
            ``(dofs, report)``, the DOFs flat.
        """
        scheme = self.scheme(mu)
        dofs, report = type(scheme).solve_pure(
            scheme, dofs_init, matrix_free=self.matrix_free, solver=self.solver
        )
        return dofs.reshape(-1), report

    def solve_batch(self, mus: Any) -> tuple:
        """FOM solutions of a batch of parameters (``Galerkin.solve_pure_batch``).

        Args:
            mus: The parameters, stacked on a leading axis.

        Returns:
            ``(dofs (B, N), report)``.
        """
        # Eager first: the meshes' stored geometry and the assembly plan
        # (inside the program they would hold tracers, or be prepared op by op).
        self.prepare(_item(mus, 0))
        return _solve_batch(self, mus)

    def snapshots(self, mus: Any, with_residuals: bool = False) -> Snapshots:
        """Lifted snapshots of a batch (``rom.snapshots.snapshots``).

        Args:
            mus: The parameters, stacked on a leading axis.
            with_residuals: Also the FOM residuals (weak greedy).

        Returns:
            The ``Snapshots``.
        """
        dofs, _ = self.solve_batch(mus)
        return snapshots(
            self.build,
            mus,
            shared=self.shared,
            with_residuals=with_residuals,
            dofs=dofs,
        )

    def residual(self, mu: Any, dofs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The FOM residual at flat DOFs (the lifting is the scheme's own).

        Args:
            mu: The parameter.
            dofs: ``(N,)``.

        Returns:
            ``(N,)``.
        """
        scheme = self.scheme(mu)
        shape = scheme._initial_dofs().shape
        assembly = type(scheme)._make_assembly_fn()
        return assembly(scheme, dofs.reshape(shape)).reshape(-1)

    # -- lifting --------------------------------------------------------------
    def lifting(self, mu: Any) -> scimba.xp.ndarray:
        """The Dirichlet lifting (FEM data on the constrained DOFs, zero in DG).

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        scheme = self.scheme(mu)
        return _flat_dofs(scheme.field(scheme._initial_dofs()))

    def free(self, mu: Any) -> scimba.xp.ndarray:
        """1 on the free DOFs, 0 on the constrained ones.

        Args:
            mu: A parameter (the mask is topology).

        Returns:
            ``(N,)``.
        """
        scheme = self.scheme(mu)
        zero = scheme._initial_dofs()
        offset = _flat_dofs(scheme.field(zero))
        return _flat_dofs(scheme.field(scimba.xp.ones_like(zero))) - offset

    # -- pointwise data -------------------------------------------------------
    def pointwise(self, mu: Any, dofs: Any = None) -> PointwiseTangents:
        """``N`` and ``D`` at every quadrature point (vmappable in ``mu``).

        Args:
            mu: The parameter.
            dofs: Where the jets are read (flat); the zero DOFs if None (the
                lifting in FEM): ``N`` is then the right-hand side part.

        Returns:
            The ``PointwiseTangents``.
        """
        return pointwise(self.scheme(mu), dofs)

    def pointwise_batch(self, mus: Any) -> PointwiseTangents:
        """:meth:`pointwise` at the zero DOFs of every parameter (one ``vmap``).

        Args:
            mus: The parameters, stacked on a leading axis.

        Returns:
            ``PointwiseTangents`` whose leaves carry the batch axis first.
        """
        return scimba.vmap(lambda mu: self.pointwise(mu))(mus)

    def entity_values(self, mu: Any, group: Any, entity: Any) -> tuple:
        """``(N, D)`` of one entity at the zero DOFs (an online sample).

        Args:
            mu: The parameter.
            group: An ``EntityGroup`` of :meth:`groups`.
            entity: The entity's index in the group (may be traced).

        Returns:
            ``(N, D)`` of that entity.
        """
        scheme = self.scheme(mu)
        return entity_values(scheme, group, entity, state=make_state(scheme, None))

    def operator(self, mu: Any, tangents: PointwiseTangents) -> Any:
        """``assemble_from_tangents`` on this problem's scheme.

        Args:
            mu: A parameter (its scheme's geometry; the model is not read).
            tangents: The tangents ``D``.

        Returns:
            The block operator (``x -> A x`` on one vector or columns).
        """
        return assemble_from_tangents(self.scheme(mu), tangents)


@scimba.jit
def pointwise_batch(problem: ParametricProblem, mus: Any) -> PointwiseTangents:
    """:meth:`ParametricProblem.pointwise_batch`, one compiled program.

    Shared by ``detect`` and the reduced models: the same function object,
    so the second call reuses the first one's executable.

    Args:
        problem: The problem.
        mus: The parameters, stacked.

    Returns:
        The ``PointwiseTangents`` over ``mus``.
    """
    return problem.pointwise_batch(mus)


def first_item(batch: PointwiseTangents) -> PointwiseTangents:
    """The pointwise data of the first parameter of a batch.

    Args:
        batch: ``PointwiseTangents`` with a leading batch axis.

    Returns:
        The same groups, the first entry of every leaf.
    """
    return batch.with_values(scimba.tree_util.tree_map(lambda x: x[0], batch.values))


@scimba.jit
def _solve_batch(problem: ParametricProblem, mus: Any) -> tuple:
    """:meth:`ParametricProblem.solve_batch`, one program, the problem an argument.

    Args:
        problem: The problem.
        mus: The parameters, stacked on a leading axis.

    Returns:
        ``(dofs (B, N), report)``.
    """
    first = problem.scheme(_item(mus, 0))
    dofs, report = type(first).solve_pure_batch(
        problem.build,
        problem.shared,
        mus,
        solver=problem.solver,
        matrix_free=problem.matrix_free,
    )
    return dofs.reshape(dofs.shape[0], -1), report
