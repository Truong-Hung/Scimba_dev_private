"""The metric a residual is measured in by the LSPG / Petrov-Galerkin projections.

LSPG minimises ``||R(u(z))||_Y^2 = R^T Y R``. Two families give ``Y``:

- an :class:`~scimba_jax.rom.inner_product.InnerProduct` ``X`` (``Y = X^{-1}``,
  the dual norm: the L2 mass, the energy of the linear operator...);
- a linear preconditioner ``P`` (:class:`PreconditionedMetric`, ``Y = P^T P``):
  the inverse of the linear part of the operator, a multigrid cycle, the
  preconditioner of the FOM. ``||P R||_2`` is then the norm of the *error*
  when the residual is that of a linear problem (``R = A e``, ``P = A^{-1}``),
  the reason the TP of the course (``correction_tp_reduction_fermeture``)
  recovers 1.5e-4 with ``P = L_0^{-1}`` where the Euclidean ``Y = I`` gives
  4.8e-2: ``Y = I`` measures an ``H^2``-type norm of the error.

Both answer the same four calls, so that every site that used ``X.solve`` reads
the metric through them:

- ``dual_left(V)``, ``dual_right(V)``, ``dual_pair(V)``: ``A^T Y B =
  dual_right(A)^T dual_left(B)``. For an inner product ``dual_left`` is the
  identity and ``dual_right`` the solve; for ``P`` both are ``P V`` (``P^T`` is
  never needed: a Gram matrix is ``(P U)^T (P U)``);
- ``dual_gram(U)``: ``U^T Y U``. Offline, on the ``m`` residual modes of a
  hyper-reduction, it costs ``m`` applications of ``P``; the online stage does
  not see the metric.

Without hyper-reduction the metric is applied online (to the ``r`` tangent
columns and the residual at every Gauss-Newton iteration): ``O(N)`` per
iteration times the cost of ``P``, which the model report states.
"""

from __future__ import annotations

import warnings
from typing import Any

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "InverseOf",
    "MatrixPreconditioner",
    "MultigridInverse",
    "PreconditionedMetric",
    "resolve_residual_metric",
]


class InverseOf(ScimbaPytree):
    """``P = X^{-1}``, the solve of an ``InnerProduct``.

    ``P = L^{-1}`` with ``X`` the energy product of the linear operator ``L``
    (``InnerProduct.energy``): the inverse of the linear part, the
    preconditioner of the TP. ``Y = P^T P = L^{-2}``.

    Args:
        inner: The inner product whose ``solve`` is applied.
    """

    def __init__(self, inner: Any):
        self.inner = inner

    def __call__(self, r: Any) -> Any:
        """``X^{-1} r``.

        Args:
            r: ``(N,)``.

        Returns:
            ``(N,)``.
        """
        return self.inner.solve(r)


class MatrixPreconditioner(ScimbaPytree):
    """``P`` given as a dense matrix (small problems, tests).

    Args:
        matrix: ``(N, N)``.
    """

    def __init__(self, matrix: Any):
        self.matrix = scimba.xp.asarray(matrix)

    def __call__(self, r: Any) -> Any:
        """``P r``.

        Args:
            r: ``(N,)``.

        Returns:
            ``(N,)``.
        """
        return self.matrix @ r


class MultigridInverse(ScimbaPytree):
    """``P r``: ``n_cycles`` cycles of a set-up multigrid on ``A e = r`` from ``e = 0``.

    The multigrid of the linear part of the operator (the same object that
    preconditions the FOM solve, :class:`~scimba_jax.linear_approximation.solvers.
    multigrid.MG`). A V-cycle with adjoint smoothing is symmetric, so ``P^T =
    P`` and ``Y = P^2``.

    Args:
        multigrid: A set-up ``MG`` (``setup=True``), linear (not FAS).
        n_cycles: Cycles per application (static).

    Raises:
        ValueError: For a FAS multigrid, or one built with ``setup=False``.
    """

    def __init__(self, multigrid: Any, n_cycles: int = 1):
        if getattr(multigrid, "fas", False):
            raise ValueError("a FAS cycle is not a linear preconditioner")
        if not getattr(multigrid, "is_set_up", True):
            raise ValueError("the multigrid was built with setup=False")
        self.multigrid = multigrid
        self.n_cycles = int(n_cycles)

    def __call__(self, r: Any) -> Any:
        """The correction after ``n_cycles`` cycles from zero.

        Args:
            r: ``(N,)``, flat.

        Returns:
            ``(N,)``.
        """
        e = scimba.xp.zeros_like(r)
        for _ in range(self.n_cycles):
            e = self.multigrid.cycle(e, r)
        return e


class PreconditionedMetric(ScimbaPytree):
    """``Y = P^T P`` with ``P`` a linear preconditioner (see the module docstring).

    Args:
        preconditioner: ``P``, a callable pytree ``(N,) -> (N,)`` acting on one
            vector (:class:`InverseOf`, :class:`MultigridInverse`,
            :class:`MatrixPreconditioner`, any ``ScimbaPytree`` with
            ``__call__``). It must be linear.
        description: A short name for the report.
    """

    def __init__(self, preconditioner: Any, description: str | None = None):
        self.preconditioner = preconditioner
        self.description = description or type(preconditioner).__name__

    @classmethod
    def inverse_of(cls, inner: Any) -> "PreconditionedMetric":
        """``P = X^{-1}`` for an inner product (the energy of the linear part).

        Args:
            inner: An ``InnerProduct`` (``InnerProduct.energy(scheme)``).

        Returns:
            The metric ``Y = X^{-2}``.
        """
        return cls(InverseOf(inner), "inverse of the linear operator")

    @classmethod
    def multigrid(cls, multigrid: Any, n_cycles: int = 1) -> "PreconditionedMetric":
        """``P`` = ``n_cycles`` cycles of the multigrid of the linear part.

        Args:
            multigrid: A set-up ``MG``.
            n_cycles: Cycles per application.

        Returns:
            The metric.
        """
        return cls(
            MultigridInverse(multigrid, n_cycles),
            f"multigrid ({n_cycles} cycle{'s' if n_cycles > 1 else ''})",
        )

    @classmethod
    def from_matrix(cls, matrix: Any) -> "PreconditionedMetric":
        """``P`` as a dense matrix.

        Args:
            matrix: ``(N, N)``.

        Returns:
            The metric.
        """
        return cls(MatrixPreconditioner(matrix), "dense matrix")

    def apply(self, v: Any) -> Any:
        """``P v``, column by column for a matrix.

        Args:
            v: ``(N,)`` or ``(N, k)``.

        Returns:
            Same shape.
        """
        if v.ndim == 1:
            return self.preconditioner(v)
        return scimba.vmap(self.preconditioner, in_axes=1, out_axes=1)(v)

    def dual_left(self, v: Any) -> Any:
        """``P v``.

        Args:
            v: ``(N,)`` or ``(N, k)``.

        Returns:
            Same shape.
        """
        return self.apply(v)

    dual_right = dual_left

    def dual_pair(self, v: Any) -> tuple:
        """``(P v, P v)``: one application serves both sides.

        Args:
            v: ``(N,)`` or ``(N, k)``.

        Returns:
            The pair.
        """
        pv = self.apply(v)
        return pv, pv

    def dual_gram(self, u: Any) -> Any:
        """``(P U)^T (P U)``: ``k`` applications of ``P`` for ``k`` columns.

        Args:
            u: ``(N, k)``.

        Returns:
            ``(k, k)``.
        """
        pu = self.apply(u)
        return pu.T @ pu

    def solve(self, r: Any) -> Any:
        """``Y r = P^T P r``, for a symmetric ``P`` (``P^T = P``).

        Args:
            r: ``(N,)`` or ``(N, k)``.

        Returns:
            Same shape.
        """
        return self.apply(self.apply(r))

    def describe(self) -> str:
        """A short name for the model report.

        Returns:
            The description.
        """
        return f"P^T P, P = {self.description}"

    @property
    def online_cost(self) -> str:
        """What applying the metric online costs (stated by the model report).

        Returns:
            A sentence.
        """
        return (
            f"{self.describe()}: P applied online to the residual and to the "
            "tangent columns at every Gauss-Newton iteration"
        )


def resolve_residual_metric(norm: Any, residual_metric: Any) -> Any:
    """The metric of the residual norm: ``residual_metric``, or the deprecated ``norm``.

    ``norm=`` is a DEPRECATED alias of ``residual_metric=`` (same role, same
    behaviour bit for bit): it emits a ``DeprecationWarning`` that names the
    replacement.

    Args:
        norm: The deprecated ``norm=`` argument of a ``build`` (an
            ``InnerProduct`` or None).
        residual_metric: An ``InnerProduct``, a :class:`PreconditionedMetric`,
            or None.

    Returns:
        The metric, or None (the L2 mass of the spaces).

    Raises:
        ValueError: When both are given.
    """
    if norm is not None:
        if residual_metric is not None:
            raise ValueError("give residual_metric= or norm=, not both (same role)")
        warnings.warn(
            "norm= is deprecated: use residual_metric= (same argument, same behaviour)",
            DeprecationWarning,
            stacklevel=3,
        )
        return norm
    return residual_metric
