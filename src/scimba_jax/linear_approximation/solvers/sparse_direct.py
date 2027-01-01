"""Sparse LU factorisations: ordering rule, host factorisation, native backend.

Two backends apply a factor inside a compiled program: ``"callback"`` (scipy's
SuperLU on the host, through ``jax.pure_callback``) and ``"ffi"`` (scimba-native:
SuperLU in a compiled library, the solve an XLA FFI call that batches under
``vmap`` and differentiates in the right-hand side). :func:`backend_of` picks.

The ordering decides the fill, hence the memory, the factor time and the solve
time. On FE matrices (a structurally symmetric pattern), the minimum degree on
``A^T + A`` with a small diagonal pivot threshold halves the fill of scipy's
default (COLAMD with partial pivoting), see ``notes/ffi_sparse_direct_plan.md``.
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

import scimba
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree, array_digest


class Ordering(NamedTuple):
    """SuperLU options of a factorisation.

    Attributes:
        permc_spec: The column ordering (``"MMD_AT_PLUS_A"``, ``"COLAMD"``...).
        diag_pivot_thresh: The threshold under which a diagonal pivot is
            replaced (1: partial pivoting).
        symmetric_mode: SuperLU's symmetric mode (diagonal pivots preferred).
    """

    permc_spec: str
    diag_pivot_thresh: float
    symmetric_mode: bool


#: The ordering of a nearly structurally symmetric pattern.
SYMMETRIC_PATTERN = Ordering("MMD_AT_PLUS_A", 0.01, True)
#: scipy's default, for any other pattern.
GENERAL_PATTERN = Ordering("COLAMD", 1.0, False)
ORDERINGS = {"mmd": SYMMETRIC_PATTERN, "colamd": GENERAL_PATTERN}
#: Least fraction of off-diagonal entries whose transpose is stored for the
#: minimum degree on ``A^T + A`` (the JET k = 1 Schur matrices: 0.99).
SYMMETRY_THRESHOLD = 0.9


def pattern_symmetry(matrix: Any) -> float:
    """The fraction of stored off-diagonal entries whose transpose is stored.

    Args:
        matrix: A square ``scipy`` sparse matrix.

    Returns:
        1 for a structurally symmetric pattern (explicit zeros count as
        entries), 1 for a diagonal one, 0 for a strictly triangular one.
    """
    csr = scipy.sparse.csr_matrix(matrix)
    # copies of the index arrays: `sum_duplicates` sorts them in place, and
    # `csr_matrix(a)` of a CSR shares them with the caller's matrix
    pattern = scipy.sparse.csr_matrix(
        (np.ones(csr.nnz, dtype=np.int8), csr.indices.copy(), csr.indptr.copy()),
        shape=csr.shape,
    )
    pattern.sum_duplicates()
    pattern.setdiag(0)
    pattern.eliminate_zeros()
    if pattern.nnz == 0:
        return 1.0
    both = pattern.multiply(pattern.T)
    return float(both.nnz) / float(pattern.nnz)


def ordering_of(matrix: Any, ordering: str | Ordering = "auto") -> Ordering:
    """The factorisation options of a matrix.

    Args:
        matrix: A square ``scipy`` sparse matrix.
        ordering: ``"auto"`` (``"mmd"`` when :func:`pattern_symmetry` is at
            least :data:`SYMMETRY_THRESHOLD`, ``"colamd"`` otherwise),
            ``"mmd"``, ``"colamd"`` or an :class:`Ordering`.

    Returns:
        The options.

    Raises:
        ValueError: For an unknown name.
    """
    if isinstance(ordering, Ordering):
        return ordering
    if ordering == "auto":
        symmetric = pattern_symmetry(matrix) >= SYMMETRY_THRESHOLD
        return SYMMETRIC_PATTERN if symmetric else GENERAL_PATTERN
    if ordering not in ORDERINGS:
        raise ValueError(f"ordering {ordering!r}: 'auto', 'mmd' or 'colamd'.")
    return ORDERINGS[ordering]


def host_lu(matrix: Any, ordering: str | Ordering = "auto") -> Any:
    """``scipy``'s SuperLU factorisation with the ordering rule.

    Args:
        matrix: A square ``scipy`` sparse matrix.
        ordering: See :func:`ordering_of`.

    Returns:
        The ``scipy.sparse.linalg.SuperLU`` object.
    """
    options = ordering_of(matrix, ordering)
    return scipy.sparse.linalg.splu(
        scipy.sparse.csc_matrix(matrix),
        permc_spec=options.permc_spec,
        diag_pivot_thresh=options.diag_pivot_thresh,
        options={"SymmetricMode": options.symmetric_mode},
    )


# -- the native backend (scimba-native): factors in the library, solves as FFI calls


#: ``SCIMBA_SPARSE_DIRECT``: ``auto`` (native when it imports), ``ffi`` or ``callback``.
BACKEND_VARIABLE = "SCIMBA_SPARSE_DIRECT"
_native_module: Any = None
_native_checked = False


def native() -> Any:
    """The ``scimba_native.superlu`` module, or ``None`` when it is not installed.

    Returns:
        The module, or ``None``.
    """
    global _native_module, _native_checked
    if not _native_checked:
        _native_checked = True
        try:
            from scimba_native import superlu

            superlu.live_factors()  # loads the library
            _native_module = superlu
        except (ImportError, OSError):
            _native_module = None
    return _native_module


def backend_of(backend: str = "auto") -> str:
    """The sparse direct backend that applies.

    Args:
        backend: ``"auto"``, ``"ffi"`` or ``"callback"``; ``"auto"`` reads
            ``SCIMBA_SPARSE_DIRECT`` and takes ``"ffi"`` on the JAX backend when
            scimba-native is installed, ``"callback"`` otherwise.

    Returns:
        ``"ffi"`` or ``"callback"``.

    Raises:
        ValueError: For an unknown name, or ``"ffi"`` without scimba-native or
            on the torch backend.
    """
    if backend == "auto":
        backend = os.environ.get(BACKEND_VARIABLE, "auto")
    if backend not in ("auto", "ffi", "callback"):
        raise ValueError(f"sparse direct backend {backend!r}: auto, ffi or callback.")
    usable = (
        native() is not None
        and scimba.get_backend() == "jax"
        and (platform() == "cpu" or cudss() is not None)
    )
    if backend == "auto":
        return "ffi" if usable else "callback"
    if backend == "ffi" and not usable:
        raise ValueError(
            "The ffi sparse direct needs scimba-native (pip install scimba[native]), "
            "the JAX backend and, on a GPU, its cuDSS library."
        )
    return backend


def _double() -> bool:
    """Whether scimba runs in double precision (``set_default_dtype``).

    Returns:
        True for float64.
    """
    import scimba_jax

    return scimba_jax.get_default_dtype() is scimba.xp.float64


def platform() -> str:
    """Where the factors are made: ``"gpu"`` when JAX runs on a GPU, else ``"cpu"``.

    Returns:
        The platform.
    """
    import jax

    return "gpu" if jax.default_backend() in ("gpu", "cuda") else "cpu"


_cudss_module: Any = None
_cudss_checked = False


def cudss() -> Any:
    """The ``scimba_native.cudss`` module when its library loads, else ``None``.

    Returns:
        The module, or ``None``.
    """
    global _cudss_module, _cudss_checked
    if not _cudss_checked:
        _cudss_checked = True
        try:
            from scimba_native import cudss as module

            _cudss_module = module if module.available() else None
        except (ImportError, OSError):
            _cudss_module = None
    return _cudss_module


class _Owner:
    """Frees factors when the last pytree holding it is collected.

    It sits in the ``aux_data`` of :class:`SparseFactor`; all owners compare
    equal, so that the compiled programs do not key on a factor.
    """

    def __init__(self, handles: np.ndarray, library: Any):
        self.handles = np.asarray(handles, dtype=np.int64)
        self.library = library  # scimba_native.superlu or scimba_native.cudss
        self.released = False
        self.pattern = None  # the analysed pattern a refresh reuses, if kept

    def release(self) -> None:
        if not self.released:
            self.released = True
            self.library.release(self.handles)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:  # noqa: BLE001 (interpreter shutdown: modules are gone)
            pass

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Owner)

    def __hash__(self) -> int:
        return hash(_Owner)


class SparsePattern:
    """The analysis of a sparsity pattern: CSR -> CSC map and column ordering.

    Made once on the host for a pattern; :meth:`factor` then factors values on
    it, one matrix or a batch (the local matrices of Schwarz patches of one
    pattern, the coarse operators of a batch of problems).

    Args:
        matrix: A square ``scipy`` sparse matrix; its pattern is analysed and
            its values kept for :meth:`values_of`.
        ordering: See :func:`ordering_of`.

    Raises:
        ValueError: Without scimba-native.
    """

    def __init__(self, matrix: Any, ordering: str | Ordering = "auto"):
        from scimba_jax.linear_approximation.transfer.sparse import canonical_csr

        csr = canonical_csr(matrix)
        self.n = int(csr.shape[0])
        self.indptr = np.asarray(csr.indptr, dtype=np.int32)
        self.indices = np.asarray(csr.indices, dtype=np.int32)
        self.values = np.asarray(csr.data, dtype=float)
        self.ordering = ordering_of(csr, ordering)
        module = native()
        if module is None:
            raise ValueError("SparsePattern needs scimba-native.")
        self.platform = platform()
        self.analysis = 0
        self._module = module
        if self.platform == "gpu":
            # cuDSS orders and analyses on the device, at the first factor
            if cudss() is None:
                raise ValueError("SparsePattern on a GPU needs the cuDSS library.")
            self._device_pattern = None
            return
        self.analysis = module.analyse(
            self.n,
            self.indptr,
            self.indices,
            self.ordering.permc_spec,
            self.ordering.diag_pivot_thresh,
            self.ordering.symmetric_mode,
        )

    @property
    def nnz(self) -> int:
        """Stored entries of the pattern."""
        return int(self.indices.shape[0])

    def device(self) -> "DevicePattern":
        """The pattern as program leaves (:func:`factor_traced`), made once.

        Returns:
            The device pattern.
        """
        if getattr(self, "_device", None) is None:
            self._device = DevicePattern(self)
        return self._device

    def __del__(self) -> None:
        """Release the analysis (the factors keep what they need)."""
        module = getattr(self, "_module", None)
        if module is not None and getattr(self, "analysis", None):
            try:
                module.release_analysis(self.analysis)
            except Exception:  # noqa: BLE001 (interpreter shutdown)
                pass

    def values_of(self, matrix: Any) -> np.ndarray:
        """The values of a matrix on this pattern, in CSR order.

        Args:
            matrix: A ``scipy`` sparse matrix whose entries lie on the pattern.

        Returns:
            ``(nnz,)`` values (zero where the matrix stores nothing).

        Raises:
            ValueError: When the matrix has an entry off the pattern.
        """
        from scimba_jax.linear_approximation.transfer.sparse import canonical_csr

        csr = canonical_csr(matrix)
        rows = np.repeat(np.arange(self.n), np.diff(self.indptr))
        key = rows.astype(np.int64) * self.n + self.indices
        other = np.repeat(np.arange(self.n), np.diff(csr.indptr)).astype(np.int64)
        where = np.searchsorted(key, other * self.n + csr.indices)
        where = np.minimum(where, key.shape[0] - 1)
        if np.any(key[where] != other * self.n + csr.indices):
            raise ValueError("The matrix has entries off the analysed pattern.")
        values = np.zeros(self.nnz)
        values[where] = csr.data
        return values

    def factor(
        self, values: Any = None, n_threads: int | None = None
    ) -> "SparseFactor":
        """LU factors of values on the pattern (on the host, eager).

        On a GPU, cuDSS factors on the device (one FFI call); on the CPU,
        SuperLU on the host.

        Args:
            values: ``(nnz,)`` or ``(batch, nnz)`` values in CSR order; ``None``:
                the matrix given at construction.
            n_threads: Threads over a batch (default: one per member, at most
                the cores).

        Returns:
            The factors.
        """
        values = self.values if values is None else values
        if self.platform == "gpu":
            return self._gpu_factor(values)
        handles = self._module.factor(
            self.analysis, np.asarray(values, float), n_threads
        )
        return SparseFactor(handles, self.n, self._module)

    def _gpu_factor(self, values: Any) -> "SparseFactor":
        """CuDSS factors made by an FFI call on the device (eagerly, at set-up)."""
        import jax
        import scimba_native

        if scimba.is_tracing(values):
            raise NotImplementedError(
                "A GPU factor is made at set-up: values inside a trace need the "
                "factor call of phase 2 (ffi_sparse_direct_plan.md)."
            )
        native_targets()  # registers the CUDA targets
        if self._device_pattern is None:
            self._device_pattern = (
                scimba.xp.asarray(self.indptr),
                scimba.xp.asarray(self.indices),
            )
        values = scimba.xp.asarray(values)
        if _double():
            # as SuperLU on the CPU: the factor in double, whatever the data
            values = values.astype(np.float64)
        dtype = np.dtype(values.dtype).name
        call = jax.ffi.ffi_call(
            scimba_native.FACTOR_TARGETS[dtype],
            jax.ShapeDtypeStruct(values.shape[:-1], np.int64),
        )
        handles = call(
            *self._device_pattern,
            values,
            pivot_threshold=float(self.ordering.diag_pivot_thresh),
        )
        return SparseFactor(np.asarray(handles), self.n, cudss())


class _NoOwner:
    """The owner of factors that a slot holds (the slot frees them)."""

    def release(self) -> None:
        pass

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _NoOwner)

    def __hash__(self) -> int:
        return hash(_NoOwner)


class SparseFactor(ScimbaPytree):
    """LU factors held by scimba-native, applied as an XLA FFI call.

    The handles are an int64 leaf: one compiled program serves every factor,
    and a batch of factors (a leading batch shape) is a batch leaf that
    ``vmap`` maps over. Factors made on the host (:meth:`SparsePattern.factor`)
    are released when no copy of the pytree is left, or by :meth:`release`.
    Factors made inside a program (:func:`factor_traced`) also carry their
    values and pattern: a solve whose handle went stale refactors the values,
    and derivatives flow to them.

    Args:
        handles: The int64 handles (shape ``()`` or the batch shape).
        n: The size of each factored matrix.
        library: The module that frees them (``scimba_native.superlu``, the
            default, or ``scimba_native.cudss``).
    """

    def __init__(self, handles: Any, n: int, library: Any = None):
        host = np.asarray(handles, dtype=np.int64)
        self.handles = scimba.xp.asarray(host)
        self.n = int(n)
        self.owner = _Owner(host, native() if library is None else library)
        self.values = None
        self.pattern = None

    @classmethod
    def traced(
        cls, handles: Any, values: Any, pattern: "DevicePattern"
    ) -> "SparseFactor":
        """Factors made by :func:`factor_traced` (their slot owns them).

        Args:
            handles: The handles (traced or concrete).
            values: The values factored, ``(..., nnz)``.
            pattern: The device pattern they are on.

        Returns:
            The factors.
        """
        out = cls.__new__(cls)
        out.handles, out.values, out.pattern = handles, values, pattern
        out.n = pattern.n
        out.owner = _NoOwner()
        return out

    def release(self) -> None:
        """Free host-made factors now (the object must not be applied afterwards)."""
        self.owner.release()

    @property
    def fill(self) -> int:
        """Stored entries of ``L`` and ``U`` over the batch (SuperLU's count)."""
        module = getattr(self.owner, "library", None)
        if not hasattr(module, "fill"):
            return -1  # cuDSS, or factors held by a slot: not read back
        return int(sum(module.fill(h) for h in np.asarray(self.owner.handles).ravel()))

    def __call__(self, b: Any, transpose: bool = False) -> Any:
        """``A^-1 b`` (``A^-T b``), batched by ``vmap``.

        Differentiable in ``b``; for factors of :func:`factor_traced`, also in
        the values (``dvalues_k = -lambda[row_k] x[col_k]``, from the product
        of the values that ``custom_linear_solve`` differentiates).

        Args:
            b: ``(..., n)`` right-hand sides; with a batch of factors, the
                leading dimensions follow the handles' (or are 1).
            transpose: Solve with ``A^T``.

        Returns:
            The solutions, shaped as ``b``.
        """
        if self.values is None:
            return lu_solve(self.handles, b, transpose)
        return _values_solve(self, b, transpose)


def _ffi_solve(handles: Any, b: Any, transpose: bool) -> Any:
    import jax

    targets = native_targets()
    dtype = np.dtype(b.dtype).name
    if dtype not in targets:
        raise TypeError(f"The sparse direct solves float32 / float64, got {dtype}.")
    if dtype == "float32" and platform() == "gpu" and _double():
        # cuDSS solves in the type of its (double) factor: float32 data are
        # solved in double and rounded once, as SuperLU does on the CPU
        x = _ffi_solve(handles, b.astype(np.float64), transpose)
        return x.astype(np.float32)
    if int(np.prod(handles.shape, dtype=np.int64)) == 1:
        handles = handles.reshape((1,) * (b.ndim - 1))
    call = jax.ffi.ffi_call(
        targets[dtype],
        jax.ShapeDtypeStruct(b.shape, b.dtype),
        vmap_method="expand_dims",
    )
    return call(handles, b, transpose=bool(transpose))


_targets: dict = {}


def native_targets() -> dict:
    """The FFI targets of scimba-native, registered with JAX on first use.

    Returns:
        ``{dtype name: target name}``.
    """
    if not _targets:
        import scimba_native

        _targets.update(scimba_native.register_jax())
    return _targets


def lu_solve(handles: Any, b: Any, transpose: bool = False) -> Any:
    """``A^-1 b`` with native factors, differentiable in ``b``.

    ``jax.lax.custom_linear_solve`` gives the JVP, the transpose (the solve with
    ``A^T`` on the same factor) and batching. Its matrix-vector product is the
    identity placeholder: the factor is constant here, so no derivative flows
    to the matrix (factors of :func:`factor_traced` carry their values: call
    the :class:`SparseFactor`).

    Args:
        handles: The int64 handles.
        b: The right-hand sides, ``(..., n)``.
        transpose: Solve with ``A^T``.

    Returns:
        The solutions.
    """
    import jax

    return jax.lax.custom_linear_solve(
        lambda x: x,
        b,
        solve=lambda _, r: _ffi_solve(handles, r, transpose),
        transpose_solve=lambda _, r: _ffi_solve(handles, r, not transpose),
    )


# -- phase 2: factors of traced values on an analysed pattern


class _PatternOwner:
    """Keeps a :class:`SparsePattern` (its analysis) alive; all compare equal."""

    def __init__(self, pattern: "SparsePattern"):
        self.pattern = pattern

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PatternOwner)

    def __hash__(self) -> int:
        return hash(_PatternOwner)


class DevicePattern(ScimbaPytree):
    """An analysed pattern as the leaves a compiled program reads.

    The analysis id, the CSR rows and columns (for the product of the values,
    hence their derivative) are children: one program serves every pattern of
    the same size.

    Args:
        pattern: The host :class:`SparsePattern`.
    """

    def __init__(self, pattern: "SparsePattern"):
        self.analysis = scimba.xp.asarray(np.int64(pattern.analysis))
        self.rows = scimba.xp.asarray(
            np.repeat(np.arange(pattern.n, dtype=np.int32), np.diff(pattern.indptr))
        )
        self.cols = scimba.xp.asarray(pattern.indices)
        self.n = int(pattern.n)
        self.keep = _PatternOwner(pattern)

    def matvec(self, values: Any, x: Any) -> Any:
        """``A x`` for CSR values on the pattern.

        Args:
            values: ``(nnz,)``.
            x: ``(n,)``.

        Returns:
            ``(n,)``.
        """
        return scimba.ops.segment_sum(
            values * x[self.cols],
            self.rows,
            num_segments=self.n,
            indices_are_sorted=True,
        )


class _SlotOwner:
    """Frees a slot when the last pytree holding it is collected; all equal."""

    def __init__(self, slot: int):
        self.slot = int(slot)
        self.released = False

    def release(self) -> None:
        if not self.released:
            self.released = True
            native().release_slot(self.slot)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:  # noqa: BLE001 (interpreter shutdown)
            pass

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SlotOwner)

    def __hash__(self) -> int:
        return hash(_SlotOwner)


class FactorSlot(ScimbaPytree):
    """Where an in-jit factor call keeps its factors (one per batch member).

    Each execution of :func:`factor_traced` on the slot replaces the factors it
    holds; a solve that still names a replaced one refactors its values (a
    small exact-value cache), so results never depend on which execution ran
    last. The slot id is a leaf (one program for every slot); the slot is
    freed with its last pytree copy.

    Raises:
        ValueError: Without scimba-native.
    """

    def __init__(self):
        module = native()
        if module is None:
            raise ValueError("FactorSlot needs scimba-native.")
        slot = module.create_slot()
        self.slot = scimba.xp.asarray(np.int64(slot))
        self.owner = _SlotOwner(slot)


def factor_traced(
    pattern: DevicePattern, slot: FactorSlot, values: Any
) -> SparseFactor:
    """LU factors of values on an analysed pattern, inside a compiled program.

    A batch of matrices of one pattern, ``(..., nnz)`` values (or a ``vmap``
    over them), is factored in one call, in threads over the members. New
    values compile nothing (the pattern, the slot and the values are leaves).
    CPU only (cuDSS factors are made at set-up, :meth:`SparsePattern.factor`).

    Args:
        pattern: :meth:`SparsePattern.device`.
        slot: The slot that holds the factors.
        values: ``(..., nnz)`` values in the pattern's CSR order.

    Returns:
        The factors (they carry their values: derivatives flow to them).

    Raises:
        NotImplementedError: On a GPU.
    """
    import jax
    import scimba_native

    if platform() != "cpu":
        raise NotImplementedError("Factors of traced values: CPU (SuperLU) only.")
    native_targets()
    call = jax.ffi.ffi_call(
        scimba_native.TRACED_FACTOR_TARGET,
        jax.ShapeDtypeStruct(values.shape[:-1], np.int64),
        vmap_method="expand_dims",
    )
    primal = jax.lax.stop_gradient(values).astype(np.float64)
    handles = call(pattern.analysis, slot.slot, primal)
    return SparseFactor.traced(handles, values, pattern)


def _resolve(factor: SparseFactor, b: Any, transpose: bool) -> Any:
    import jax
    import scimba_native

    values = jax.lax.stop_gradient(factor.values).astype(np.float64)
    handles = factor.handles
    if int(np.prod(handles.shape, dtype=np.int64)) == 1:
        handles = handles.reshape((1,) * (b.ndim - 1))
        values = values.reshape((1,) * (b.ndim - 1) + values.shape[-1:])
    call = jax.ffi.ffi_call(
        scimba_native.RESOLVE_TARGET,
        jax.ShapeDtypeStruct(b.shape, np.float64),
        vmap_method="expand_dims",
    )
    out = call(
        handles, factor.pattern.analysis, values, b.astype(np.float64),
        transpose=bool(transpose),
    )  # fmt: skip
    return out.astype(b.dtype)


def _values_solve(factor: SparseFactor, b: Any, transpose: bool) -> Any:
    import jax

    pattern, values = factor.pattern, factor.values

    def one(v, x):
        if transpose:
            return scimba.ops.segment_sum(
                v * x[pattern.rows], pattern.cols, num_segments=pattern.n
            )
        return pattern.matvec(v, x)

    def matvec(x):
        if x.ndim == 1 and values.ndim == 1:
            return one(values, x)
        # a batch of factors applied to a batch of right-hand sides: the
        # values broadcast against the right-hand sides' batch dimensions
        batch = x.shape[:-1]
        v = scimba.xp.broadcast_to(values, batch + values.shape[-1:])
        flat = scimba.vmap(one)(
            v.reshape((-1, v.shape[-1])), x.reshape((-1, x.shape[-1]))
        )
        return flat.reshape(x.shape)

    return jax.lax.custom_linear_solve(
        matvec,
        b,
        solve=lambda _, r: _resolve(factor, r, transpose),
        transpose_solve=lambda _, r: _resolve(factor, r, not transpose),
    )


def factor_matrix(matrix: Any, ordering: str | Ordering = "auto") -> SparseFactor:
    """Native LU factors of one ``scipy`` matrix.

    Args:
        matrix: A square sparse matrix.
        ordering: See :func:`ordering_of`.

    Returns:
        The factors.
    """
    return SparsePattern(matrix, ordering).factor()


# -- the matrix of an operator: pattern once on the host, values in a jit


class _HostPattern(KeyEquality):
    """The canonical CSR pattern of a plan (host arrays), equal by value."""

    def __init__(
        self, n_rows: int, n_cols: int, indptr: np.ndarray, indices: np.ndarray
    ):
        self.n_rows, self.n_cols = int(n_rows), int(n_cols)
        self.indptr = np.asarray(indptr, dtype=np.int32)
        self.indices = np.asarray(indices, dtype=np.int32)
        self._key = (
            self.n_rows,
            self.n_cols,
            array_digest([self.indptr, self.indices]),
        )

    def _eq_key(self) -> Any:
        return self._key


class CsrPlan(ScimbaPytree):
    """Triplets of a fixed pattern to canonical CSR values by a precomputed map.

    The structure (the summed pattern and the entry of each triplet) is computed
    once on the host from the triplets' rows and columns; :meth:`values` then
    sums new triplet values into CSR order with one segment sum, traceable
    (no sort per refresh, no Python loop, one compiled program for every set of
    values). The triplets come from any assembled operator: the ``coo()`` of a
    ``BlockMatvec`` (cell blocks), a ``CooMatvec`` / ``RowMatvec``, a level's
    blocks, a weak-form assembly.

    Args:
        rows: ``(n_triplets,)`` row indices (host).
        cols: ``(n_triplets,)`` column indices (host).
        shape: ``(n_rows, n_cols)``.
    """

    def __init__(self, rows: Any, cols: Any, shape: tuple):
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        n_rows, n_cols = (int(s) for s in shape)
        keys, entry = np.unique(rows * n_cols + cols, return_inverse=True)
        counts = np.bincount(keys // n_cols, minlength=n_rows)
        indptr = np.concatenate([[0], np.cumsum(counts)])
        self.pattern = _HostPattern(n_rows, n_cols, indptr, keys % n_cols)
        # the entry of each triplet: a child (an index table in a program's
        # constants would be compiled in)
        self.segments = scimba.xp.asarray(entry.reshape(-1).astype(np.int32))

    @classmethod
    def from_operator(cls, operator: Any, n: int | None = None) -> "CsrPlan":
        """The plan of an operator that gives its triplets (``operator.coo()``).

        Args:
            operator: A ``BlockMatvec``, ``CooMatvec``, ``RowMatvec``... with
                concrete triplet indices.
            n: The size (default: ``operator.n_dofs`` or the largest index + 1).

        Returns:
            The plan.

        Raises:
            ValueError: When the operator gives no triplets.
        """
        triplets = operator.coo()
        if triplets is None:
            raise ValueError("The operator gives no triplets (coo() is None).")
        _, rows, cols = triplets
        rows, cols = np.asarray(rows), np.asarray(cols)
        if n is None:
            n = getattr(operator, "n_dofs", None)
        if n is None:
            n = int(max(rows.max(), cols.max())) + 1
        return cls(rows, cols, (int(n), int(n)))

    @property
    def nnz(self) -> int:
        """Entries of the summed pattern."""
        return int(self.pattern.indices.shape[0])

    def values(self, triplet_values: Any) -> Any:
        """The CSR values of triplet values, ``(..., n_triplets) -> (..., nnz)``.

        Args:
            triplet_values: The values, in the order of the plan's triplets (a
                leading batch shape is mapped over).

        Returns:
            The summed values in CSR order.
        """
        if triplet_values.ndim > 1:
            return scimba.vmap(self.values)(triplet_values)
        return scimba.ops.segment_sum(
            triplet_values.reshape(-1), self.segments, num_segments=self.nnz
        )

    def matrix(self, triplet_values: Any) -> Any:
        """The ``scipy`` CSR matrix of concrete triplet values (host).

        Args:
            triplet_values: ``(n_triplets,)`` values.

        Returns:
            The canonical CSR matrix.
        """
        p = self.pattern
        data = np.asarray(_csr_values(self, scimba.xp.asarray(triplet_values)))
        return scipy.sparse.csr_matrix(
            (data, p.indices, p.indptr), shape=(p.n_rows, p.n_cols)
        )

    def block(self, rows: Any, cols: Any = None) -> "CsrBlock":
        """The sub-block ``A[rows][:, cols]`` as a gather of the CSR values.

        Args:
            rows: The kept rows (host, any order).
            cols: The kept columns (default: ``rows``, a principal block such as
                a Schwarz patch or a coarse space).

        Returns:
            The block plan.
        """
        return CsrBlock(self.pattern, rows, rows if cols is None else cols)


@scimba.jit
def _csr_values(plan: CsrPlan, triplet_values: Any) -> Any:
    return plan.values(triplet_values)


class CsrBlock(ScimbaPytree):
    """A sub-block ``A[rows][:, cols]`` of a CSR pattern, its values by a gather.

    Args:
        pattern: The parent's ``_HostPattern``.
        rows: The kept rows, in the block's order.
        cols: The kept columns, in the block's order.
    """

    def __init__(self, pattern: _HostPattern, rows: Any, cols: Any):
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        position = np.full(pattern.n_cols, -1, dtype=np.int64)
        position[cols] = np.arange(cols.shape[0])
        starts, stops = pattern.indptr[rows], pattern.indptr[rows + 1]
        lengths = stops - starts
        # every parent entry of the kept rows, then those of kept columns
        parent = np.repeat(starts - np.cumsum(np.r_[0, lengths[:-1]]), lengths)
        parent = parent + np.arange(int(lengths.sum()))
        local_rows = np.repeat(np.arange(rows.shape[0]), lengths)
        local_cols = position[pattern.indices[parent]]
        kept = local_cols >= 0
        parent, local_rows, local_cols = (
            parent[kept],
            local_rows[kept],
            local_cols[kept],
        )
        order = np.lexsort((local_cols, local_rows))
        parent, local_rows, local_cols = (
            parent[order],
            local_rows[order],
            local_cols[order],
        )
        counts = np.bincount(local_rows, minlength=rows.shape[0])
        self.pattern = _HostPattern(
            rows.shape[0],
            cols.shape[0],
            np.concatenate([[0], np.cumsum(counts)]),
            local_cols,
        )
        self.gather = scimba.xp.asarray(parent.astype(np.int32))

    def values(self, parent_values: Any) -> Any:
        """The block's CSR values from the parent's, ``(..., nnz) -> (..., nnz_block)``.

        Args:
            parent_values: The parent's CSR values.

        Returns:
            The block's values in its CSR order.
        """
        return parent_values[..., self.gather]


def pattern_of(plan: Any, ordering: str | Ordering = "auto") -> "SparsePattern":
    """The analysed pattern of a :class:`CsrPlan` or :class:`CsrBlock`.

    Args:
        plan: The plan (square).
        ordering: See :func:`ordering_of`.

    Returns:
        The pattern, its stored values zero (give values to ``factor``).
    """
    p = plan.pattern
    matrix = scipy.sparse.csr_matrix(
        (np.ones(p.indices.shape[0]), p.indices, p.indptr), shape=(p.n_rows, p.n_cols)
    )
    return SparsePattern(matrix, ordering)


class SparseLU(ScimbaPytree):
    """``r -> A^-1 r`` for an operator of fixed pattern, refreshed in a jit.

    The structure is read once on the host: the triplets' plan
    (:class:`CsrPlan`), the analysed pattern (:class:`DevicePattern`) and a
    :class:`FactorSlot`. :meth:`refreshed` then factors new values of the
    operator inside a compiled program (the triplets' values summed by the
    plan, factored by :func:`factor_traced`): a multigrid's coarse level, a
    direct preconditioner of a time loop, a batch of operators under ``vmap``.

    Args:
        plan: The operator's triplet plan.
        pattern: Its analysed pattern on the device.
        slot: The slot that holds the factors.
        factor: The current factors.
    """

    def __init__(
        self, plan: CsrPlan, pattern: DevicePattern, slot: FactorSlot, factor: Any
    ):
        self.plan, self.pattern, self.slot, self.factor = plan, pattern, slot, factor

    @classmethod
    def of_operator(
        cls, operator: Any, n: int | None = None, ordering: Any = "auto"
    ) -> "SparseLU":
        """Set up on an operator that gives its triplets (``operator.coo()``).

        Args:
            operator: A ``BlockMatvec``, ``CooMatvec``, ``RowMatvec``...
            n: Its size (see :meth:`CsrPlan.from_operator`).
            ordering: See :func:`ordering_of`.

        Returns:
            The solve, factored on the operator's values.
        """
        plan = CsrPlan.from_operator(operator, n)
        pattern = pattern_of(plan, ordering).device()
        empty = cls(plan, pattern, FactorSlot(), None)
        return _refresh_lu(empty, operator.coo()[0]).with_owners_of(empty)

    def with_owners_of(self, other: "SparseLU") -> "SparseLU":
        """This solve with the slot and pattern owners of ``other`` (its own).

        All owners compare equal (programs do not key on them), so a pytree
        unflattened from a jit's output carries the owner of the first call of
        that program; this puts back the one of the solve it was refreshed
        from, which frees the slot when the solve is collected.

        Args:
            other: The solve this one was refreshed from.

        Returns:
            ``self``, its owners replaced.
        """
        self.slot.owner = other.slot.owner
        self.pattern.keep = other.pattern.keep
        return self

    def refreshed(self, triplet_values: Any) -> "SparseLU":
        """The factors of new triplet values (traceable; one program).

        Args:
            triplet_values: ``(..., n_triplets)`` in the plan's order (an
                operator's ``coo()[0]``).

        Returns:
            The refreshed solve (same structure).
        """
        values = self.plan.values(scimba.xp.asarray(triplet_values))
        factor = factor_traced(self.pattern, self.slot, values)
        return SparseLU(self.plan, self.pattern, self.slot, factor)

    def __call__(self, r: Any) -> Any:
        """``A^-1 r``, differentiable in ``r`` and in the values.

        Args:
            r: ``(..., n)``.

        Returns:
            The solution.
        """
        return self.factor(r)


@scimba.jit
def _refresh_lu(lu: SparseLU, triplet_values: Any) -> SparseLU:
    return lu.refreshed(triplet_values)


def refreshable(operator: Any, n: int | None = None) -> bool:
    """Whether :class:`SparseLU` applies: the native backend on the CPU, triplets.

    Args:
        operator: The operator.
        n: Its size.

    Returns:
        ``True`` when the backend is ``"ffi"`` on the CPU and the operator gives
        its triplets.
    """
    if backend_of() != "ffi" or platform() != "cpu":
        return False
    coo = getattr(operator, "coo", None)
    return coo is not None and coo() is not None


# -- many patterns in one call: the local problems of a Schwarz method


def factor_patches(analyses: Any, slot_ids: Any, values: Any) -> Any:
    """Handles of the LU factors of ``(..., stride)`` values, each its own pattern.

    One FFI call for every member (XLA's thread pool): member ``i`` is
    factored on ``analyses[i]`` (broadcast against the members), its values
    the first ``nnz`` of ``values[i]`` (padded to the widest). Traceable.

    Args:
        analyses: The analysis ids, shaped as the members (or one).
        slot_ids: The slot's id (any shape, its first entry is read).
        values: ``(..., stride)``.

    Returns:
        The int64 handles, ``values.shape[:-1]``.
    """
    import jax
    import scimba_native

    native_targets()
    call = jax.ffi.ffi_call(
        scimba_native.TRACED_FACTOR_TARGET,
        jax.ShapeDtypeStruct(values.shape[:-1], np.int64),
        vmap_method="expand_dims",
    )
    primal = jax.lax.stop_gradient(values).astype(np.float64)
    return call(analyses, slot_ids, primal)


class PatchFactors(ScimbaPytree):
    """LU factors of a stack of local problems, one pattern per member.

    Every leaf has the members' leading shape (the handles, the analysis ids,
    the slot id repeated, the values padded to the widest pattern), so the
    layouts of a Schwarz method take and reshape them like stacked dense
    inverses. One FFI call solves every member.

    Args:
        handles: ``(n,)`` handles.
        analyses: ``(n,)`` analysis ids.
        values: ``(n, stride)`` values (a stale handle refactors them).
        slot_ids: ``(n,)`` the slot holding the factors.
        owners: The slot's and the patterns' owners (``aux_data``).
    """

    def __init__(
        self, handles: Any, analyses: Any, values: Any, slot_ids: Any, owners: Any
    ):
        self.handles, self.analyses, self.values = handles, analyses, values
        self.slot_ids = slot_ids
        self.owners = owners

    def take(self, rows: Any) -> "PatchFactors":
        """The factors of some members.

        Args:
            rows: Member indices.

        Returns:
            The same factors for those members.
        """
        return PatchFactors(
            self.handles[rows], self.analyses[rows], self.values[rows],
            self.slot_ids[rows], self.owners,
        )  # fmt: skip

    def solve(self, r: Any, transpose: bool = False) -> Any:
        """``A_i^-1 r_i`` (``A_i^-T r_i``) for every member, differentiable in ``r``.

        Args:
            r: ``(..., w)``, the members' leading shape.
            transpose: Apply the transposes.

        Returns:
            The solutions, shaped as ``r``.
        """
        import jax

        return jax.lax.custom_linear_solve(
            lambda x: x,
            r,
            solve=lambda _, b: _patch_resolve(self, b, transpose),
            transpose_solve=lambda _, b: _patch_resolve(self, b, not transpose),
        )


def _patch_resolve(factors: PatchFactors, b: Any, transpose: bool) -> Any:
    import jax
    import scimba_native

    call = jax.ffi.ffi_call(
        scimba_native.RESOLVE_TARGET,
        jax.ShapeDtypeStruct(b.shape, np.float64),
        vmap_method="expand_dims",
    )
    values = jax.lax.stop_gradient(factors.values).astype(np.float64)
    out = call(
        factors.handles, factors.analyses, values, b.astype(np.float64),
        transpose=bool(transpose),
    )  # fmt: skip
    return out.astype(b.dtype)


def keep_owners(new: Any, old: Any) -> Any:
    """``new`` with the owners of ``old`` put back, node by node.

    All owners compare equal (programs do not key on them), so a pytree
    unflattened from a jit's output carries the owners of that program's first
    call; the owners of the pytree it was refreshed from are the ones that
    free its slots (``SparseLU``, ``PatchFactors``).

    Args:
        new: A pytree a jit returned (a refreshed state).
        old: The one it was refreshed from (same structure).

    Returns:
        ``new``, its owners replaced in place.
    """
    kinds = (SparseLU, PatchFactors)

    def nodes(tree):
        return [
            x
            for x in scimba.tree_util.tree_leaves(
                tree, is_leaf=lambda x: isinstance(x, kinds)
            )
            if isinstance(x, kinds)
        ]

    for fresh, own in zip(nodes(new), nodes(old)):
        if isinstance(fresh, SparseLU):
            fresh.with_owners_of(own)
        else:
            fresh.owners = own.owners
    return new
