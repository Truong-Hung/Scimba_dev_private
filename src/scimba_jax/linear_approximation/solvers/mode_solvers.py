"""One linear solve per mode: the Krylov driver, a sparse direct, sums of spaces.

A mode's problem is a :class:`~...basis.mode_operator.LinearMap` at an index; a
preconditioner is a pytree ``r -> e`` (:func:`solve_mode` takes it as an
argument, so the modes of one structure share one compiled program).
"""

from __future__ import annotations

import copy
import functools
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.mode_operator import LinearMap
from scimba_jax.linear_approximation.solvers import sparse_direct
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import FrozenSchwarz
from scimba_jax.linear_approximation.solvers.sparse_direct import host_lu
from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
    _jacobi_base,
    _power_bound,
    chebyshev_smoother_apply,
)
from scimba_jax.linear_approximation.transfer.sparse import CooMatvec, RowMatvec
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree, array_digest


class ModeReport(NamedTuple):
    """A solve of one mode.

    Attributes:
        iterations: Krylov iterations (0 for a direct solve).
        residual: ``||b - A x|| / ||b||``, recomputed.
    """

    iterations: Any
    residual: Any


# -- sparse direct -----------------------------------------------------------------

#: Factors by index: the callback looks them up, so that the factor is no
#: static field (a compiled program per mode).
_FACTORS: dict[int, Any] = {}


def _factor_solve(index: Any, r: Any) -> np.ndarray:
    return _FACTORS[int(index)].solve(np.asarray(r, dtype=float))


def _direct_apply(
    index: Any,
    r: Any,
    backend: str = "callback",
    size: int | None = None,
    keep: int | None = None,
) -> Any:
    """The solve of a registered factor, inside a trace or not.

    Args:
        index: The factor's index (``"callback"``) or native handle (``"ffi"``).
        r: The right-hand side.
        backend: ``"callback"`` or ``"ffi"`` (:func:`~.sparse_direct.backend_of`).
        size: The factored size, with ``keep``.
        keep: The leading unknowns solved for (``"ffi"``; the callback's factor
            pads itself).

    Returns:
        The solution.

    Raises:
        NotImplementedError: Inside a trace of the torch backend.
    """
    if backend == "ffi":
        return _ffi_direct(index, r, size, keep)
    if not scimba.is_tracing(r) and not scimba.is_tracing(index):
        return scimba.xp.asarray(_factor_solve(index, r))
    if scimba.get_backend() != "jax":
        raise NotImplementedError("SparseDirect inside a trace: JAX only.")
    import jax

    return jax.pure_callback(_factor_solve, r, index, r, vmap_method="sequential")


@functools.partial(scimba.jit, static_argnames=("size", "keep"))
def _ffi_direct(handle: Any, r: Any, size: int | None, keep: int | None) -> Any:
    if keep is None:
        return sparse_direct.lu_solve(handle, r)
    padded = scimba.xp.zeros(r.shape[:-1] + (size,), dtype=r.dtype)
    padded = scimba.at(padded)[..., :keep].set(r)
    return sparse_direct.lu_solve(handle, padded)[..., :keep]


class _Leading:
    """The leading part of an augmented factorisation's solution."""

    def __init__(self, factor: Any, size: int, keep: int):
        self.factor, self.size, self.keep = factor, size, keep
        self.L, self.U = factor.L, factor.U

    def solve(self, r: np.ndarray) -> np.ndarray:
        padded = np.zeros(self.size)
        padded[: self.keep] = r
        return self.factor.solve(padded)[: self.keep]


class SparseDirect(ScimbaPytree):
    """``r -> A^-1 r`` by SuperLU.

    Two backends (:func:`~.sparse_direct.backend_of`): ``"ffi"`` (scimba-native:
    the factor in a compiled library, the solve an XLA FFI call that batches
    right-hand sides under ``vmap`` and differentiates in ``r``) and
    ``"callback"`` (scipy's factor on the host, applied by a callback inside a
    compiled solve: no batch, no derivative). ``"auto"`` takes the native one
    when it is installed. Both give the same solution for the same ordering.

    Args:
        matrix: A ``scipy`` sparse matrix.
        keep: The number of leading unknowns solved for: the others are
            auxiliary (an augmented matrix ``[[A, B], [C, D]]``, zero right-hand
            side on them), so that ``(A - B D^-1 C)^-1`` is applied.
        ordering: The column ordering (:func:`~.sparse_direct.ordering_of`):
            ``"auto"`` takes the minimum degree on ``A^T + A`` for a
            structurally symmetric pattern, COLAMD otherwise.
        backend: ``"auto"``, ``"ffi"`` or ``"callback"``.
    """

    def __init__(
        self,
        matrix: Any,
        keep: int | None = None,
        ordering: str = "auto",
        backend: str = "auto",
    ):
        self.backend = sparse_direct.backend_of(backend)
        self.size = int(matrix.shape[0])
        self.keep = None if keep is None else int(keep)
        if self.backend == "ffi":
            pattern = sparse_direct.SparsePattern(matrix, ordering)
            self._set_factor(pattern, pattern.factor())
            return
        self.owner = None
        factor = host_lu(matrix, ordering)
        if keep is not None:
            factor = _Leading(factor, self.size, self.keep)
        key = 1 + max(_FACTORS, default=0)
        _FACTORS[key] = factor
        self.index = scimba.xp.asarray(key)
        self.nnz = scimba.xp.asarray(factor.L.nnz + factor.U.nnz)

    def _set_factor(self, pattern: Any, factor: Any) -> None:
        # the owner frees the native factor with the last copy of this pytree
        # and keeps the analysed pattern for refreshes (out of the pytree)
        self.owner = factor.owner
        self.owner.pattern = pattern
        self.index = factor.handles
        self.nnz = scimba.xp.asarray(factor.fill)

    def refreshed(self, values: Any) -> "SparseDirect":
        """The direct solve of new values on the same pattern (``"ffi"``).

        The pattern's analysis (CSR to CSC map, ordering) is reused; the new
        object runs the same compiled programs.

        Args:
            values: A ``scipy`` matrix on the pattern, or its ``(nnz,)`` CSR
                values (``sparse_direct.CsrPlan.values`` gives them).

        Returns:
            The new solve; this one stays valid.

        Raises:
            ValueError: With the callback backend.
        """
        if self.backend != "ffi":
            raise ValueError("A refresh on a fixed pattern needs the ffi backend.")
        pattern = self.owner.pattern
        if scipy.sparse.issparse(values):
            values = pattern.values_of(values)
        out = copy.copy(self)
        out._set_factor(pattern, pattern.factor(np.asarray(values, dtype=float)))
        return out

    def release(self) -> None:
        """Drop the factor (the object must not be applied afterwards)."""
        if self.backend == "ffi":
            self.owner.release()
        else:
            _FACTORS.pop(int(self.index), None)

    def __call__(self, r: Any) -> Any:
        """``A^-1 r``.

        Args:
            r: The right-hand side, flat.

        Returns:
            The solution.
        """
        return _direct_apply(self.index, r, self.backend, self.size, self.keep)


class LumpedInverse(LinearMap):
    """The inverse of the row-sum lumped form of a one-block mass.

    Args:
        mass: A one-term :class:`~...basis.mode_operator.ModeOperator`, ``A x B``.
    """

    def __init__(self, mass: Any):
        a = mass.matrices[0]
        rows = scimba.ops.segment_sum(a.values, a.rows, num_segments=a.shape[0])
        self.scale = 1.0 / rows
        self.symbols = scimba.xp.linalg.inv(mass.symbols[0])
        self.shape = mass.shape

    def apply(self, mode: Any, x: Any) -> Any:
        """The product.

        Args:
            mode: Index of the mode.
            x: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        fields = x.reshape(self.scale.shape[0], -1) @ self.symbols[mode].T
        return (self.scale[:, None] * fields).reshape(-1)

    def transpose(self, mode: Any, y: Any) -> Any:
        """The transpose's product.

        Args:
            mode: Index of the mode.
            y: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        fields = y.reshape(self.scale.shape[0], -1) @ self.symbols[mode]
        return (self.scale[:, None] * fields).reshape(-1)

    def matrix(self, mode: int) -> Any:
        """The matrix of a mode.

        Args:
            mode: Index of the mode.

        Returns:
            The ``scipy`` matrix.
        """
        diagonal = scipy.sparse.diags(np.asarray(self.scale))
        block = np.asarray(self.symbols[mode])
        return scipy.sparse.kron(diagonal, block, format="csr")


class MassInverse(LinearMap):
    """The inverse of a one-block mass: exact as a product, lumped as a matrix.

    ``apply`` solves with a factorisation per mode (:class:`SparseDirect`: on the
    host, neither batched nor differentiable); ``matrix`` is
    :class:`LumpedInverse`'s, a sparse stand-in for preconditioners.

    Args:
        mass: A one-term :class:`~...basis.mode_operator.ModeOperator`, ``A x B``.
        n_modes: Number of modes.
    """

    def __init__(self, mass: Any, n_modes: int):
        self.lumped, self.shape = LumpedInverse(mass), mass.shape
        factors = [SparseDirect(mass.matrix(n)) for n in range(int(n_modes))]
        self.indices = scimba.xp.stack([f.index for f in factors])
        self.backend = factors[0].backend
        # the native factors live as long as this pytree's copies
        self.owners = tuple(f.owner for f in factors)

    def apply(self, mode: Any, x: Any) -> Any:
        """``M^-1 x``.

        Args:
            mode: Index of the mode.
            x: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return _direct_apply(self.indices[mode], x, self.backend)

    def transpose(self, mode: Any, y: Any) -> Any:
        """``M^-T y = M^-1 y``.

        Args:
            mode: Index of the mode.
            y: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return self.apply(mode, y)

    def matrix(self, mode: int) -> Any:
        """The inverse of the lumped mass.

        Args:
            mode: Index of the mode.

        Returns:
            The ``scipy`` matrix.
        """
        return self.lumped.matrix(mode)


class DiagonalInverse(LinearMap):
    """``x -> diag(A_n)^-1 x``: the Jacobi map of every mode, as a map per mode.

    The diagonals are read once on the host (``matrix(mode)``) and stacked, so the
    map may be applied to a traced mode (every mode under ``vmap``).

    Args:
        operator: The map per mode (square).
        n_modes: Number of modes.
    """

    def __init__(self, operator: Any, n_modes: int):
        diagonals = [operator.matrix(n).diagonal() for n in range(int(n_modes))]
        self.scale = scimba.xp.asarray(1.0 / np.stack(diagonals))
        self.shape = operator.shape

    def apply(self, mode: Any, x: Any) -> Any:
        """The product.

        Args:
            mode: Index of the mode.
            x: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return self.scale[mode] * x

    def transpose(self, mode: Any, y: Any) -> Any:
        """The transpose's product (the same).

        Args:
            mode: Index of the mode.
            y: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return self.scale[mode] * y

    def matrix(self, mode: int) -> Any:
        """The diagonal matrix of a mode.

        Args:
            mode: Index of the mode.

        Returns:
            The ``scipy`` matrix.
        """
        return scipy.sparse.diags(np.asarray(self.scale[mode])).tocsr()


# -- preconditioners as pytrees ------------------------------------------------------


class FrozenInverse(ScimbaPytree):
    """A set-up preconditioner with the operator it sweeps on, as ``r -> e``.

    Args:
        preconditioner: A set-up object with ``build`` (a ``FrozenSchwarz``, an
            ``MG``), a pytree.
        matrix: The operator (``scipy``, or its :func:`coo_operator` already
            made), or ``None`` when an application reads no operator.
        symmetrise: Take the symmetric form of a multiplicative sweep.
    """

    def __init__(
        self, preconditioner: Any, matrix: Any = None, symmetrise: bool = True
    ):
        self.preconditioner = preconditioner
        self.operator = (
            matrix
            if matrix is None or isinstance(matrix, (CooMatvec, RowMatvec))
            else coo_operator(matrix)
        )
        # not named `symmetric`: a Krylov method reads that attribute as an operator
        self.symmetrise = bool(symmetrise)

    def __call__(self, r: Any) -> Any:
        """``M^-1 r``.

        Args:
            r: The residual, flat.

        Returns:
            The correction.
        """
        apply = self.preconditioner.build(None, None, operator=self.operator)
        form = getattr(apply, "symmetric", None) if self.symmetrise else None
        return (apply if form is None else form)(r)


def coo_operator(matrix: Any) -> RowMatvec:
    """A ``scipy`` matrix as the operator a Schwarz method or a Krylov solve reads.

    Its rows padded (:class:`~...transfer.sparse.RowMatvec`): a gather where the
    COO product scatters every entry; its triplets (``coo()``) for the set-ups.

    Args:
        matrix: The sparse matrix.

    Returns:
        The product.
    """
    return RowMatvec.from_matrix(matrix)


class MatrixCoupling(KeyEquality):
    """The pairs of DOFs that given matrices couple, as a Schwarz ``coupling`` rule.

    The default rule reads the scheme's cells. A matrix with a wider stencil (a
    projection that averages cells) couples more: a sweep whose colours miss these
    couplings is a block Jacobi inside each colour and may amplify (measured: 68
    eigenvalues of negative real part).

    Args:
        matrices: One ``scipy`` matrix per scheme the rule will serve (the levels
            of a hierarchy), told apart by their sizes.
    """

    def __init__(self, matrices: list):
        self.pairs = {}
        for matrix in matrices:
            coo = scipy.sparse.coo_matrix(matrix)
            self.pairs[coo.shape[0]] = (coo.row, coo.col)
        self._key = tuple((n, array_digest(p)) for n, p in sorted(self.pairs.items()))

    def _eq_key(self) -> Any:
        return self._key

    def __call__(self, scheme: Any) -> tuple:
        """``(rows, cols)`` of the matrix of the scheme's size."""
        return self.pairs[int(scimba.xp.size(scheme._initial_dofs()))]


def on_matrices(schwarz: Any, matrices: list) -> Any:
    """The Schwarz method, its sweep coloured on the couplings of the matrices.

    Args:
        schwarz: A ``Schwarz`` (returned as it is when it does not sweep, or is
            not a Schwarz method).
        matrices: The matrices it will be set up on.

    Returns:
        A copy with ``sweep_colours="coupling"``.
    """
    if getattr(schwarz, "combine", None) != "multiplicative":
        return schwarz
    out = copy.copy(schwarz)
    out.coupling, out.sweep_colours = MatrixCoupling(matrices), "coupling"
    return out


def schwarz_inverse(
    schwarz: Any, carrier: Any, matrix: Any, matrix_colours: bool = True
) -> FrozenInverse:
    """A Schwarz method of a matrix, its patches read off a structure scheme.

    Args:
        schwarz: A :class:`~.schwarz.schwarz.Schwarz`.
        carrier: The scheme holding the numbering, the cells and the essential
            DOFs (``ProductDeRham.carrier``).
        matrix: The ``scipy`` matrix of the operator, in that numbering.
        matrix_colours: Colour a multiplicative sweep on the matrix's own couplings
            (:class:`MatrixCoupling`): safe for any stencil, more colours. ``False``:
            the patches' overlaps, for an operator that couples inside its cells.

    Returns:
        The preconditioner.
    """
    operator = coo_operator(matrix)
    if matrix_colours:
        schwarz = on_matrices(schwarz, [matrix])
    frozen: FrozenSchwarz = schwarz.freeze(carrier, matvec=operator)
    sweeps = schwarz.combine == "multiplicative" or schwarz.coarse is not None
    return FrozenInverse(frozen, operator if sweeps else None)


class AdditiveSpaces(ScimbaPytree):
    """``sum_i R_i B_i R_i^T + w D^-1``: subspace corrections with given maps.

    The fictitious-space (auxiliary-space) form: ``R_i`` maps an auxiliary space
    into the space of the problem and ``B_i`` is a preconditioner there; the
    weighted inverse diagonal reaches what the ``R_i`` do not.

    Args:
        maps: The ``R_i`` as ``scipy`` matrices (``None``: the identity).
        inverses: The ``B_i``, pytrees ``r -> e``.
        diagonal: The diagonal of the operator, or ``None`` (no point term).
        weight: ``w``.
    """

    def __init__(
        self, maps: list, inverses: list, diagonal: Any = None, weight: float = 1.0
    ):
        self.maps = [None if r is None else _Rectangular(r) for r in maps]
        self.inverses = list(inverses)
        self.scale = (
            None
            if diagonal is None
            else scimba.xp.asarray(weight / np.asarray(diagonal, dtype=float))
        )

    def __call__(self, r: Any) -> Any:
        """``M^-1 r``.

        Args:
            r: The residual, flat.

        Returns:
            The sum of the corrections.
        """
        out = scimba.xp.zeros_like(r) if self.scale is None else self.scale * r
        for m, inverse in zip(self.maps, self.inverses):
            out = out + (
                inverse(r) if m is None else m.apply(inverse(m.apply_transpose(r)))
            )
        return out


class ChebyshevJacobi(ScimbaPytree):
    """``degree`` Jacobi-preconditioned Chebyshev steps on a sparse matrix, ``r -> e``.

    A fixed polynomial of ``D^-1 A`` (``chebyshev_smoother_apply``), damping its
    spectrum on ``[lambda_max / ratio, 1.1 lambda_max]``, ``lambda_max`` measured
    once by a power iteration on the host's set-up. Symmetric positive definite
    for a symmetric positive definite ``A``: a preconditioner of CG.

    Args:
        matrix: The ``scipy`` matrix (symmetric positive definite).
        degree: Polynomial degree.
        ratio: Width of the damped interval.
    """

    def __init__(self, matrix: Any, degree: int = 8, ratio: float = 30.0):
        self.operator = coo_operator(matrix)
        self.inverse_diagonal = scimba.xp.asarray(
            1.0 / np.asarray(matrix.diagonal(), dtype=float)
        )
        start = scimba.xp.asarray(
            np.random.default_rng(0).standard_normal(matrix.shape[0])
        )
        self.bound = _power_bound(
            self.operator, _jacobi_base, self.inverse_diagonal, start
        )
        self.degree, self.ratio = int(degree), float(ratio)

    def __call__(self, r: Any) -> Any:
        """``q(D^-1 A) D^-1 r``.

        Args:
            r: The residual, flat.

        Returns:
            The correction.
        """
        return chebyshev_smoother_apply(
            self.operator, _jacobi_base, self.inverse_diagonal, self.bound, r,
            self.degree, self.ratio,
        )  # fmt: skip


class LeadingPart(ScimbaPytree):
    """The leading unknowns of an inverse of a larger (coupled) system, ``r -> e``.

    ``e`` is the first ``size`` entries of ``inverse([r, 0])``: with an exact
    inverse of ``[[A, B], [C, D]]`` it is ``(A - B D^-1 C)^-1 r``, the inverse of
    the Schur complement on the leading block.

    Args:
        inverse: A pytree ``r -> e`` of the coupled system.
        size: The leading unknowns.
        total: The unknowns of the coupled system.
    """

    def __init__(self, inverse: Any, size: int, total: int):
        self.inverse = inverse
        self.size, self.total = int(size), int(total)

    def __call__(self, r: Any) -> Any:
        """The leading part of ``inverse([r, 0])``.

        Args:
            r: ``(size,)``.

        Returns:
            ``(size,)``.
        """
        padded = scimba.xp.concatenate([r, scimba.xp.zeros(self.total - self.size)])
        return self.inverse(padded)[: self.size]


class _Rectangular(ScimbaPytree):
    """A rectangular sparse matrix and its transpose, as COO products."""

    def __init__(self, matrix: Any):
        coo = scipy.sparse.coo_matrix(matrix)
        self.values = scimba.device_put(coo.data.astype(float))
        self.rows = scimba.device_put(coo.row.astype(np.int32))
        self.cols = scimba.device_put(coo.col.astype(np.int32))
        self.shape = tuple(int(n) for n in coo.shape)

    def apply(self, x: Any) -> Any:
        return scimba.ops.segment_sum(
            self.values * x[self.cols], self.rows, num_segments=self.shape[0]
        )

    def apply_transpose(self, y: Any) -> Any:
        return scimba.ops.segment_sum(
            self.values * y[self.rows], self.cols, num_segments=self.shape[1]
        )


# -- the Krylov driver ---------------------------------------------------------------


@functools.partial(scimba.jit, static_argnames=("solver", "max_iter"))
def _krylov(operator, mode, b, preconditioner, rtol, x0, solver, max_iter):
    norm = scimba.xp.linalg.norm(b)
    x, n_iter, _ = linear_solve(
        solver,
        lambda v: operator.apply(mode, v),
        b,
        rtol * norm,
        preconditioner,
        max_iter,
        x0=x0,
    )
    residual = scimba.xp.linalg.norm(b - operator.apply(mode, x))
    return x, ModeReport(n_iter, residual / scimba.xp.where(norm > 0.0, norm, 1.0))


@scimba.jit
def _residual(operator, mode, b, x):
    norm = scimba.xp.maximum(scimba.xp.linalg.norm(b), 1e-300)
    return scimba.xp.linalg.norm(b - operator.apply(mode, x)) / norm


def solve_mode(
    operator: Any,
    mode: int,
    b: Any,
    preconditioner: Any = None,
    solver: str = "lax",
    rtol: float = 1e-8,
    max_iter: int = 500,
    x0: Any = None,
) -> tuple[Any, ModeReport]:
    """Solve one mode's system to a relative (recomputed) residual.

    Args:
        operator: The map per mode.
        mode: Index of the mode.
        b: The right-hand side, flat.
        preconditioner: A pytree ``r -> e``; a :class:`SparseDirect` solves
            alone, without iterating; ``None``.
        solver: The Krylov method (``krylov.linear_solve``): ``"lax"`` (CG),
            ``"fgmres:50"``...
        rtol: Relative tolerance.
        max_iter: Most iterations.
        x0: Starting iterate.

    Returns:
        ``(x, report)``.
    """
    if isinstance(preconditioner, SparseDirect):
        x = preconditioner(b)
        return x, ModeReport(0, _residual(operator, scimba.xp.asarray(mode), b, x))
    x0 = scimba.xp.zeros_like(b) if x0 is None else x0
    return _krylov(
        operator, scimba.xp.asarray(mode), b, preconditioner, rtol, x0, solver, max_iter
    )
