"""Snapshots of a parametric stationary problem: batched FOM solves.

``snapshots(build, mus)`` solves ``build(shared, mu)`` for every ``mu`` in one
``Galerkin.solve_pure_batch`` call. Dirichlet data are lifted: the snapshots
are the homogeneous parts (zero on the constrained DOFs) and the lifting is
returned beside them, space by space for a multi-space scheme. Optionally
the FOM residuals of the candidates come along, for
:class:`~scimba_jax.rom.basis.WeakGreedy`.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef


def _item(items: Any, j: Any) -> Any:
    return scimba.tree_util.tree_map(lambda leaf: leaf[j], items)


class FOMResidual(ScimbaPytree):
    """The FOM residuals of a parameter set, ``(j, u) -> R_{mu_j}(lifting_j + u)``.

    Args:
        build: ``(shared, mu) -> scheme``.
        shared: What every scheme reads (None for nothing).
        items: The parameters, stacked on a leading axis.
        lifting: ``(N, Ns)``, the Dirichlet lifting of each parameter.
        dof_shape: The scheme's DOF shape.
        scheme_class: The scheme's class.
    """

    def __init__(
        self,
        build: Callable,
        shared: Any,
        items: Any,
        lifting: scimba.xp.ndarray,
        dof_shape: tuple,
        scheme_class: type,
    ):
        self.build = build
        self.shared = shared
        self.items = items
        self.lifting = lifting
        self.dof_shape = tuple(dof_shape)
        self.scheme_class = scheme_class

    @property
    def n_candidates(self) -> int:
        """Number of parameters.

        Returns:
            ``Ns``.
        """
        return self.lifting.shape[1]

    def __call__(self, j: Any, u: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The residual of parameter ``j`` at the homogeneous DOFs ``u``.

        Args:
            j: The parameter's index (may be traced).
            u: ``(N,)``, homogeneous DOFs (the lifting is added).

        Returns:
            ``(N,)``.
        """
        scheme = self.build(self.shared, _item(self.items, j))
        full = u + scimba.xp.take(self.lifting, j, axis=1)
        assembly = self.scheme_class._make_assembly_fn()
        return assembly(scheme, full.reshape(self.dof_shape)).reshape(-1)


class Snapshots(ScimbaPytree):
    """Homogeneous snapshots, their lifting and their space(s).

    The rows are the scheme's flat DOFs: for a multi-space scheme, the spaces
    one after the other (:meth:`blocks` splits them).

    Args:
        values: ``(N, Ns)``, the homogeneous parts (columns).
        lifting: ``(N, Ns)``, the Dirichlet lifting of each column.
        space: The FE/DG variables, or the list of a multi-space scheme.
        residual: The FOM residuals, or None.
    """

    def __init__(
        self,
        values: scimba.xp.ndarray,
        lifting: scimba.xp.ndarray,
        space: Any,
        residual: FOMResidual | None = None,
    ):
        self.values = values
        self.lifting = lifting
        spaces = tuple(space) if isinstance(space, (list, tuple)) else (space,)
        self.space_ref = StaticRef(spaces)
        self.residual = residual

    @property
    def spaces(self) -> tuple:
        """The FE/DG variables, one per space.

        Returns:
            A tuple.
        """
        return self.space_ref.value

    @property
    def space(self) -> Any:
        """The FE/DG variables (the tuple of them for several spaces).

        Returns:
            The space.
        """
        spaces = self.spaces
        return spaces[0] if len(spaces) == 1 else spaces

    @property
    def sizes(self) -> tuple:
        """The number of DOFs of each space.

        Returns:
            A tuple of ints.
        """
        return tuple(int(np.prod(s.dofsl.shape)) for s in self.spaces)

    def blocks(self, full: bool = False) -> list:
        """The snapshots space by space.

        Args:
            full: Return the FOM solutions (lifting added).

        Returns:
            One ``(N_i, Ns)`` array per space.
        """
        values = self.full() if full else self.values
        out, start = [], 0
        for size in self.sizes:
            out.append(values[start : start + size])
            start += size
        return out

    def full(self) -> scimba.xp.ndarray:
        """The FOM solutions, ``values + lifting``.

        Returns:
            ``(N, Ns)``.
        """
        return self.values + self.lifting

    def shifted(self, reference: scimba.xp.ndarray) -> "Snapshots":
        """The same solutions with ``reference`` moved from the values to the lifting.

        Args:
            reference: ``(N,)``, ``u_ref``.

        Returns:
            Snapshots whose values are ``values - u_ref`` and whose lifting is
            ``lifting + u_ref`` (``full()`` unchanged).
        """
        ref = reference[:, None]
        residual = self.residual
        if residual is not None:
            residual = copy.copy(residual)
            residual.lifting = residual.lifting + ref
        return Snapshots(
            self.values - ref, self.lifting + ref, list(self.spaces), residual
        )


def _flat_dofs(field: Any) -> scimba.xp.ndarray:
    """The flat DOFs of ``Galerkin.field`` (a list for several spaces)."""
    fields = field if isinstance(field, list) else [field]
    return scimba.xp.concatenate([f.dofsl.reshape(-1) for f in fields])


def snapshots(
    build: Callable,
    mus: Any,
    *,
    shared: Any = None,
    with_residuals: bool = False,
    solver: Any = None,
    matrix_free: bool = True,
    dofs: Any = None,
    **newton_kwargs: Any,
) -> Snapshots:
    """FOM solutions of ``build(shared, mu)`` for every ``mu``, lifted.

    The parameter must be a leaf of the scheme (a ``jnp`` value or a field
    declared ``dynamic()``), never captured by a ``lambda``: the schemes are
    traced once for the batch. One space or several (a multi-space scheme:
    the lifting is made space by space); any space kind (Lagrange, DG,
    vector elements).

    Args:
        build: ``(shared, mu) -> scheme``, a stationary FEM or DG scheme.
        mus: The parameters, stacked on a leading axis (a pytree).
        shared: What every scheme reads, or None.
        with_residuals: Also return the :class:`FOMResidual` of the set.
        solver: See ``Galerkin.solve_pure_batch``.
        matrix_free: See ``Galerkin.solve_pure_batch``.
        dofs: ``(B, ...)`` FOM solutions already computed (by
            ``ParametricProblem.solve_batch``), or None to solve here.
        **newton_kwargs: See ``Galerkin.solve_pure_batch``.

    Returns:
        The :class:`Snapshots`.
    """
    first = build(shared, _item(mus, 0))
    cls = type(first)
    dof_shape = tuple(first._initial_dofs().shape)
    spaces = list(first.variables_list)

    if dofs is None:
        dofs, _ = cls.solve_pure_batch(
            build,
            shared,
            mus,
            solver=solver,
            matrix_free=matrix_free,
            **newton_kwargs,
        )

    def lift(mu):
        # field(0) holds the Dirichlet data on the constrained DOFs (FEM) and
        # nothing in DG; field(1) - field(0) is 0 on constrained DOFs, 1 elsewhere.
        # Space by space for a multi-space scheme (a list of fields).
        scheme = build(shared, mu)
        zero = scheme._initial_dofs()
        offset = _flat_dofs(scheme.field(zero))
        free = _flat_dofs(scheme.field(scimba.xp.ones_like(zero))) - offset
        return offset, free

    offsets, free = scimba.vmap(lift)(mus)
    n_s = offsets.shape[0]
    values = (dofs.reshape(n_s, -1) - offsets) * free
    residual = None
    if with_residuals:
        residual = FOMResidual(build, shared, mus, offsets.T, dof_shape, cls)
    return Snapshots(values.T, offsets.T, spaces, residual)
