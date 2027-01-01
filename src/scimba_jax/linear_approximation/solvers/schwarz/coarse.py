"""Coarse spaces of the two-level Schwarz methods.

``Q = Z E^-1 Z^T`` with ``E = Z^T A Z``. ``GeometricCoarse``: ``Z = P``, the
prolongation from a coarse space of the same family (the multigrid
transfers, ``transfer_between_spaces``), ``E`` the Galerkin product, dense
and LU-factored (the coarse space is small by design). ``GenEOCoarse``: the
local eigenvectors of a generalized eigenproblem. The algebraic ones, read
off the decomposition and the operator only: ``NicolaidesCoarse`` (the
partition of unity, one vector per subdomain and component) and
``GDSWCoarse`` (the interface classes extended discrete-harmonically).
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between_spaces
from scimba_jax.utils.bounded_cache import BoundedCache
from scimba_jax.utils.host_graph import clique_pairs, padded_groups, pattern_colours
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree, array_digest


class CoarseState(ScimbaPytree):
    """A coarse space set up at one operator: ``Z``, ``Z^T`` and ``E``'s LU.

    A pytree, its arrays children (a frozen preconditioner carries it as
    data, not as constants of the compiled solve). ``Z`` is a transfer
    (``transfer.prolong``, the geometric space), a dense matrix (GenEO) or
    patch blocks (Nicolaides, GDSW): ``Z = sum_b R_b^T Z_b C_b``, ``Z_b`` a
    dense ``(width, k)`` block on the DOFs ``idx[b]`` and the coarse columns
    ``cols[b]`` (both padded with a scratch slot), the index tables children
    too.

    Args:
        factor: ``lu_factor(E)``.
        transfer: The coarse -> fine transfer, or None.
        z: The ``(n_dofs, n_coarse)`` basis, or None.
        coarse_shape: The coarse DOFs' shape (with a transfer).
        fine_shape: The fine DOFs' shape (with a transfer).
        blocks: ``(idx, cols, values)``: ``(n_b, width)`` DOFs (scratch
            ``n_dofs``), ``(n_b, k)`` columns (scratch ``n_coarse``) and the
            ``(n_b, width, k)`` blocks, or None.
        sizes: ``(n_dofs, n_coarse)`` (with ``blocks``).
    """

    def __init__(
        self,
        factor: tuple,
        transfer: Any = None,
        z: Any = None,
        coarse_shape: tuple | None = None,
        fine_shape: tuple | None = None,
        blocks: tuple | None = None,
        sizes: tuple | None = None,
    ):
        self.factor = factor
        self.transfer = transfer
        self.z = z
        self.coarse_shape = None if coarse_shape is None else tuple(coarse_shape)
        self.fine_shape = None if fine_shape is None else tuple(fine_shape)
        self.blocks = None if blocks is None else tuple(blocks)
        self.sizes = None if sizes is None else tuple(int(s) for s in sizes)
        #: The kept eigenvalues of a GenEO space (a diagnostic), or None.
        self.eigenvalues = None

    def prolong(self, c: Any) -> Any:
        """``Z c``.

        Args:
            c: Coarse coefficients, flat.

        Returns:
            A fine vector, flat.
        """
        if self.blocks is not None:
            idx, cols, values = self.blocks
            padded = scimba.xp.concatenate([c, scimba.xp.zeros(1, dtype=c.dtype)])
            local = scimba.xp.einsum("bwk,bk->bw", values, padded[cols])
            out = scimba.xp.zeros(self.sizes[0] + 1, dtype=local.dtype)
            return scimba.at(out)[idx].add(local)[: self.sizes[0]]
        if self.z is not None:
            return self.z @ c
        return self.transfer.prolong(c.reshape(self.coarse_shape)).reshape(-1)

    def restrict(self, r: Any) -> Any:
        """``Z^T r``.

        Args:
            r: A fine vector, flat.

        Returns:
            Coarse coefficients, flat.
        """
        if self.blocks is not None:
            idx, cols, values = self.blocks
            padded = scimba.xp.concatenate([r, scimba.xp.zeros(1, dtype=r.dtype)])
            local = scimba.xp.einsum("bwk,bw->bk", values, padded[idx])
            out = scimba.xp.zeros(self.sizes[1] + 1, dtype=local.dtype)
            return scimba.at(out)[cols].add(local)[: self.sizes[1]]
        if self.z is not None:
            return self.z.T @ r
        return self.transfer.restrict_dual(r.reshape(self.fine_shape)).reshape(-1)

    def apply(self, r: Any, transpose: bool = False) -> Any:
        """``Q r = Z E^-1 Z^T r`` (or ``Z E^-T Z^T r``).

        Args:
            r: A fine residual, flat.
            transpose: Use ``E^-T``.

        Returns:
            The coarse correction, flat.
        """
        c = scimba.scipy.linalg.lu_solve(
            self.factor, self.restrict(r), trans=1 if transpose else 0
        )
        return self.prolong(c)


#: Coarse unit vectors pushed through ``Z^T A Z`` together (see NOTES.md).
GALERKIN_CHUNK = 256


def _galerkin_columns_eager(
    probe: CoarseState, matvec: Any, n_coarse: int, chunk: int = GALERKIN_CHUNK
) -> Any:
    """Column j of ``E`` is ``Z^T A Z e_j``; mapped, the rows are the columns."""

    def column(j):
        return probe.restrict(matvec(probe.prolong(scimba.nn.one_hot(j, n_coarse))))

    return scimba.lax.map(
        column, scimba.xp.arange(n_coarse), batch_size=min(int(chunk), n_coarse)
    )


_galerkin_columns = functools.partial(scimba.jit, static_argnums=(2, 3))(
    _galerkin_columns_eager
)


@functools.partial(scimba.jit, donate_argnums=0)
def _lu_donating(columns: Any) -> tuple:
    """``lu_factor(columns.T)`` writing over ``columns`` (2 copies, not 3)."""
    return scimba.scipy.linalg.lu_factor(columns.T)


def _lu_of_transpose(columns: Any) -> tuple:
    """The LU of ``E = columns^T``; concrete columns are consumed (donated)."""
    if scimba.is_tracing(columns):
        return scimba.scipy.linalg.lu_factor(columns.T)
    return _lu_donating(columns)


class GeometricCoarse(KeyEquality):
    """``Z = P`` from a coarser space of the same family.

    Args:
        coarse: The coarse space (``VariablesFE`` / ``VariablesDG``) or a
            scheme carrying it, or a coarse conforming container (the fine
            scheme is then a container on the same patches).
        transfer: The transfer coarse -> fine; ``transfer_between_spaces`` by
            default (nested Cartesian, nested table, spline, vector element,
            Hermite-Bezier), ``transfer_between`` for containers.
    """

    def __init__(self, coarse: Any, transfer: Any = None):
        # A container keeps itself: its flat vector is not one space's.
        self.coarse = (
            coarse
            if hasattr(coarse, "schemes")
            else getattr(coarse, "variables", coarse)
        )
        self.transfer = transfer
        self._key = None

    def _eq_key(self) -> tuple:
        if self._key is None:
            from scimba_jax.linear_approximation.solvers.schwarz.patches import (
                value_key,
            )

            self._key = (type(self), value_key(self.coarse), id(self.transfer))
        return self._key

    def setup(self, scheme: Any, matvec: Callable) -> CoarseState:
        """``Z``, ``Z^T`` and the factored ``E = Z^T A Z`` at this operator.

        Args:
            scheme: The fine scheme (its space is the fine side).
            matvec: ``v -> A v``, flat.

        Returns:
            The coarse state.
        """
        if hasattr(self.coarse, "schemes"):
            from scimba_jax.linear_approximation.transfer.hierarchy import (
                transfer_between,
            )

            transfer = (
                transfer_between(self.coarse, scheme)
                if self.transfer is None
                else self.transfer
            )
            coarse_shape = tuple(transfer.coarse_example().shape)
            fine_shape = tuple(transfer.fine_example().shape)
        else:
            coarse, fine = self.coarse, scheme.variables
            transfer = (
                transfer_between_spaces(coarse, fine)
                if self.transfer is None
                else self.transfer
            )
            coarse_shape, fine_shape = coarse.dofsl.shape, fine.dofsl.shape
        n_coarse = int(np.prod(coarse_shape))
        probe = CoarseState(
            None,
            transfer=transfer,
            coarse_shape=coarse_shape,
            fine_shape=fine_shape,
        )
        if isinstance(matvec, ScimbaPytree) and not scimba.is_tracing(
            scimba.tree_util.tree_leaves(matvec)[0]
        ):
            # one compiled call (op by op, the eager vmap took 1 s at 66k DOFs)
            columns = _galerkin_columns(probe, matvec, n_coarse, GALERKIN_CHUNK)
        else:
            columns = _galerkin_columns_eager(probe, matvec, n_coarse, GALERKIN_CHUNK)
        probe.factor = _lu_of_transpose(columns)
        return probe


class GenEOCoarse(KeyEquality):
    """GenEO: a spectral coarse space from local generalized eigenproblems.

    On each subdomain ``i`` (Spillane, Dolean, Hauret, Nataf, Pechstein,
    Scheichl 2014): ``A_i^N v = lambda D_i A_i D_i v``, ``A_i^N`` the Neumann
    problem of the subdomain's cells, ``A_i = R_i A R_i^T`` the Dirichlet
    one, ``D_i`` the partition of unity (``1 / multiplicity``). The ``nev``
    smallest pairs carry what the subdomain solves cannot see (the constants
    of a floating subdomain, the high-conductivity channels); ``Z`` stacks
    ``R_i^T D_i v``. With ``tau``, the pairs above it are dropped (their
    columns zeroed, ``E`` regularised there).

    Args:
        patches: A ``Subdomains`` rule (closure DOFs, overlap).
        nev: Eigenvectors per subdomain (a static count).
        tau: The threshold on ``lambda``, or None (keep the ``nev``).
    """

    def __init__(self, patches: Any, nev: int = 4, tau: float | None = None):
        self.patches = patches
        self.nev = int(nev)
        self.tau = tau

    def _eq_key(self) -> tuple:
        return (type(self), self.patches, self.nev, self.tau)

    def _pencils(self, scheme: Any, matvec: Callable) -> tuple:
        """Each subdomain's ``(A_i^N, D_i A_i D_i)``, the slots in the problem."""
        from scimba_jax.linear_approximation.solvers.preconditioners import (
            coupling_edges,
        )
        from scimba_jax.linear_approximation.solvers.schwarz.local import (
            dense_blocks_from_coo,
            probe_colours,
            probe_dense_blocks,
        )
        from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
            local_problems,
        )
        from scimba_jax.linear_approximation.solvers.schwarz.patches import (
            PatchSet,
            constrained_dofs,
        )

        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        patchset = PatchSet(self.patches(scheme), n_dofs, cover=False)
        constrained = constrained_dofs(scheme)
        neumann = local_problems(
            scheme,
            self.patches.cells(scheme),
            patchset,
            robin=0.0,
            constrained=constrained,
        )
        idx, width = patchset.idx, patchset.width
        triplets = matvec.coo() if hasattr(matvec, "coo") else None
        if triplets is not None:
            dirichlet = dense_blocks_from_coo(triplets, idx, width, n_dofs)
        else:
            colours = probe_colours(
                coupling_edges(scheme), patchset.table, patchset.n_patches, n_dofs
            )
            dirichlet = probe_dense_blocks(matvec, colours, idx, width, n_dofs)
        d = patchset.partition("multiplicity")  # D_i on the slots
        safe = np.minimum(idx, n_dofs - 1)
        keep = (patchset.mask > 0) & ~np.isin(safe, constrained)
        rhs = _as_concrete(dirichlet)
        if not scimba.is_tracing(rhs):
            rhs = d[:, :, None] * rhs * d[:, None, :]
        else:
            dd = scimba.xp.asarray(d)
            rhs = dd[:, :, None] * rhs * dd[:, None, :]
        return patchset, _as_concrete(neumann), rhs, d, keep

    def setup(self, scheme: Any, matvec: Callable) -> CoarseState:
        """The local eigenproblems, ``Z`` and the factored ``E = Z^T A Z``.

        Concrete (``freeze``): the pencils in numpy, the ``nev`` smallest pairs
        by LAPACK's subset solver in threads, ``Z`` by patch blocks and ``E``
        by a sparse product. Traced: a Cholesky transform and ``eigh``.

        Args:
            scheme: The fine one-space FE scheme.
            matvec: ``v -> A v``, flat.

        Returns:
            The coarse state.
        """
        patchset, lhs, rhs, d, keep = self._pencils(scheme, matvec)
        n_dofs = patchset.n_dofs
        if not (scimba.is_tracing(lhs) or scimba.is_tracing(rhs)):
            values, vectors = _smallest_pairs_numpy(lhs, rhs, keep, self.nev)
            columns = d[:, :, None] * vectors
            if self.tau is not None:
                columns = columns * (values < self.tau)[:, None, :]
        else:
            values, vectors = _smallest_pairs_traced(lhs, rhs, keep, self.nev)
            columns = scimba.xp.asarray(d)[:, :, None] * vectors
            if self.tau is not None:
                columns = columns * (values < self.tau)[:, None, :]
        n_coarse = patchset.n_patches * self.nev
        cols = np.arange(n_coarse).reshape(patchset.n_patches, self.nev)
        triplets = matvec.coo() if hasattr(matvec, "coo") else None
        state = _block_state(
            scheme, patchset.idx, cols, columns, (n_dofs, n_coarse), matvec, triplets
        )
        #: The kept eigenvalues, ``(n_subdomains, nev)`` (a diagnostic). On the
        #: device: a numpy array would sit in the treedef (a recompilation per
        #: new set of values).
        state.eigenvalues = (
            scimba.device_put(values) if isinstance(values, np.ndarray) else values
        )
        return state


def _as_concrete(blocks: Any) -> Any:
    """Numpy when concrete (the eigenproblems then run in LAPACK)."""
    return blocks if scimba.is_tracing(blocks) else np.asarray(blocks)


def _masked_pencil(lhs: Any, rhs: Any, keep: np.ndarray, xp: Any) -> tuple:
    """The symmetric pencil on the kept slots, a huge eigenvalue elsewhere."""
    both = keep[:, :, None] & keep[:, None, :]
    eye = xp.eye(keep.shape[1])
    off = (1.0 - keep.astype(float))[:, None, :]
    lhs = xp.where(xp.asarray(both), 0.5 * (lhs + xp.swapaxes(lhs, 1, 2)), 0.0)
    rhs = xp.where(xp.asarray(both), 0.5 * (rhs + xp.swapaxes(rhs, 1, 2)), 0.0)
    return lhs + eye[None] * 1e12 * xp.asarray(off), rhs + eye[None] * xp.asarray(off)


def _smallest_pairs_numpy(
    lhs: np.ndarray, rhs: np.ndarray, keep: np.ndarray, nev: int
) -> tuple:
    """The ``nev`` smallest pairs of each pencil, LAPACK's subset solver in threads."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    import scipy.linalg

    lhs, rhs = _masked_pencil(lhs, rhs, keep, np)
    n, width = lhs.shape[0], lhs.shape[1]
    values = np.empty((n, nev))
    vectors = np.empty((n, width, nev))

    def solve(i):
        values[i], vectors[i] = scipy.linalg.eigh(
            lhs[i], rhs[i], subset_by_index=[0, nev - 1]
        )

    with ThreadPoolExecutor(min(os.cpu_count() or 1, n)) as pool:
        list(pool.map(solve, range(n)))
    return values, vectors


def _smallest_pairs_traced(lhs: Any, rhs: Any, keep: np.ndarray, nev: int) -> tuple:
    """The same in the backend: ``B = L L^T``, ``eigh(L^-1 A L^-T)``."""
    lhs, rhs = _masked_pencil(lhs, rhs, keep, scimba.xp)
    eye = scimba.xp.eye(keep.shape[1])

    def smallest(a, b):
        chol = scimba.xp.linalg.cholesky(b)
        inv = scimba.scipy.linalg.solve_triangular(chol, eye, lower=True)
        values, vectors = scimba.xp.linalg.eigh(inv @ a @ inv.T)
        return values[:nev], (inv.T @ vectors)[:, :nev]

    return scimba.vmap(smallest)(lhs, rhs)


_ALGEBRAIC = BoundedCache(16)


def dof_components(scheme: Any) -> np.ndarray:
    """The component of each flat DOF (``node * width + c``), one per space.

    Args:
        scheme: A scheme (mono-domain, multi-space or container).

    Returns:
        ``(n_dofs,)`` labels, ``0 .. n_components - 1``.
    """
    from scimba_jax.linear_approximation.scheme_api import is_multi_space

    if is_multi_space(scheme):
        parts, first = [], 0
        for variables in scheme.variables_list:
            width = int(variables.dofsl.shape[-1])
            size = int(scimba.xp.size(variables.dofsl))
            parts.append(first + np.arange(size) % width)
            first += width
        return np.concatenate(parts)
    dofsl = scheme.variables.dofsl
    width = dofsl.shape[-1] if dofsl.ndim >= 2 else getattr(scheme, "out_dim", 1)
    return np.arange(int(scimba.xp.size(scheme._initial_dofs()))) % int(width)


def _constant_by_gathers(extraction: Any, local: list) -> np.ndarray:
    """The constant mode of an extraction without masters (a vertex frame)."""
    width = local[0].shape[1]
    out = np.zeros((extraction.n_global, width))
    for p, values in enumerate(local):
        sign = (
            np.ones(extraction.sizes[p])
            if extraction.signs is None
            else extraction.signs[p].array.astype(float)
        )
        plain = np.flatnonzero(sign != 0)
        out[extraction.index[p].array[plain]] = values[plain] * sign[plain, None]
    return out.reshape(-1)


def constant_mode(scheme: Any) -> np.ndarray:
    """Per flat DOF, its coefficient in the constant field 1 of its component.

    One on every DOF of a nodal, spline or vector-free space (a constant is
    all ones there). A Hermite-Bezier space holds derivatives too: the
    constant is one on the value DOFs (``q = 0``) and zero on the
    derivatives, which an indicator over all DOFs would get wrong (a coarse
    vector with unit slopes at every vertex, not a constant).

    Args:
        scheme: A scheme (mono-domain, multi-space or container).

    Returns:
        ``(n_dofs,)`` floats.
    """
    from scimba_jax.linear_approximation.scheme_api import is_multi_space

    def per_space(variables: Any, size: int, width: int) -> np.ndarray:
        dof_map = getattr(variables, "_dof_map", None)
        if not hasattr(dof_map, "multi_indices"):
            return np.ones(size)
        node = np.arange(size) // max(1, int(width))
        return np.all(dof_map.multi_indices(node) == 0, axis=1).astype(float)

    if is_multi_space(scheme):
        return np.concatenate(
            [
                per_space(v, int(scimba.xp.size(v.dofsl)), int(v.dofsl.shape[-1]))
                for v in scheme.variables_list
            ]
        )
    size = int(scimba.xp.size(scheme._initial_dofs()))
    patches = getattr(scheme, "schemes", None)
    extraction = getattr(scheme, "extraction", None)
    if extraction is not None and not extraction.is_permutation:
        # Through a weighted extraction: the patches' constants read back by
        # the left inverse (``R c``, plan 3.3); the global numbering is E's.
        width = int(scheme.out_dim)
        local = [
            per_space(p.variables, extraction.sizes[k] * width, width).reshape(
                -1, width
            )
            for k, p in enumerate(patches)
        ]
        if extraction.masters is None:
            return _constant_by_gathers(extraction, local)
        # Integer gathers on constants: concrete inside a solve's trace too.
        with scimba.ensure_compile_time_eval():
            stacked = scimba.xp.asarray(np.concatenate(local))
            return np.asarray(extraction.left_inverse(stacked)).reshape(-1)
    if patches is not None:
        variables = patches[0].variables
        width = int(getattr(scheme, "out_dim", 1))
    else:
        variables = scheme.variables
        dofsl = variables.dofsl
        width = int(dofsl.shape[-1]) if dofsl.ndim >= 2 else 1
    # A container numbers its HB DOFs as each patch does (``v m + q``).
    return per_space(variables, size, width)


def _block_galerkin(
    blocks: tuple, triplets: tuple, n_dofs: int, n_coarse: int
) -> np.ndarray:
    """``Z^T A Z`` in scipy, ``Z`` from its patch blocks, ``A`` its triplets."""
    import scipy.sparse

    idx, cols, values = blocks
    rows = np.broadcast_to(idx[:, :, None], values.shape)
    columns = np.broadcast_to(cols[:, None, :], values.shape)
    keep = (rows < n_dofs) & (columns < n_coarse) & (values != 0.0)
    # the shared rows of several blocks are summed (duplicates add up)
    z = scipy.sparse.csr_matrix(
        (values[keep], (rows[keep], columns[keep])), shape=(n_dofs, n_coarse)
    )
    a_values, a_rows, a_cols = (np.asarray(t).reshape(-1) for t in triplets)
    a = scipy.sparse.csr_matrix((a_values, (a_rows, a_cols)), shape=(n_dofs, n_dofs))
    return np.asarray((z.T @ (a @ z)).todense())


#: Coarse probings (`_coarse_probes`), by the bytes of the patterns of Z and A.
_PROBES = BoundedCache(16)


def _coarse_probes(
    scheme: Any, idx: np.ndarray, cols: np.ndarray, sizes: tuple, triplets: Any
) -> tuple:
    """Probes that read ``E = Z^T A Z`` off a few products (numpy, cached)."""
    import scipy.sparse

    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coupling_edges,
    )

    n_dofs, n_coarse = sizes
    if triplets is not None:
        a_rows, a_cols = np.asarray(triplets[1]), np.asarray(triplets[2])
    else:
        a_rows, a_cols = coupling_edges(scheme)
    key = array_digest((idx, cols, a_rows, a_cols))
    cached = _PROBES.get(key)
    if cached is not None:
        return cached
    rows = np.broadcast_to(idx[:, :, None], idx.shape + cols.shape[1:])
    columns = np.broadcast_to(cols[:, None, :], rows.shape)
    keep = (rows < n_dofs) & (columns < n_coarse)
    z = scipy.sparse.csr_matrix(
        (np.ones(int(keep.sum())), (rows[keep], columns[keep])),
        shape=(n_dofs, n_coarse),
    )
    a = scipy.sparse.csr_matrix(
        (np.ones(a_rows.size), (a_rows.reshape(-1), a_cols.reshape(-1))),
        shape=(n_dofs, n_dofs),
    )
    pattern = (z.T @ (a @ z)).tocsr()
    colour = pattern_colours(pattern)
    indicators = np.zeros((int(colour.max()) + 1, n_coarse))
    indicators[colour, np.arange(n_coarse)] = 1.0
    pattern = pattern.tocoo()
    probes = (indicators, colour, pattern.row.astype(np.int64), pattern.col)
    _PROBES[key] = probes
    return probes


#: Bytes of fine vectors the coarse probes hold at a time (each probe holds
#: about ``PROBE_VECTORS`` of them through the operator).
PROBE_BYTES = 128 << 20
PROBE_VECTORS = 8


def _galerkin_probed_eager(
    probe: CoarseState, matvec: Any, indicators: Any, colour: Any, rows: Any, cols: Any
) -> Any:
    """``E[l, j] = (Z^T A Z 1_colour(j))[l]`` on ``E``'s pattern."""
    n_dofs = probe.sizes[0]
    batch = max(1, PROBE_BYTES // (8 * PROBE_VECTORS * n_dofs))
    y = scimba.lax.map(
        lambda e: probe.restrict(matvec(probe.prolong(e))),
        indicators,
        batch_size=int(min(batch, indicators.shape[0])),
    )
    n = indicators.shape[1]
    out = scimba.xp.zeros((n, n), dtype=y.dtype)
    return scimba.at(out)[rows, cols].set(y[colour[cols], rows])


_galerkin_probed = scimba.jit(_galerkin_probed_eager)


def _block_state(
    scheme: Any,
    idx: np.ndarray,
    cols: np.ndarray,
    values: Any,
    sizes: tuple,
    matvec: Callable,
    triplets: tuple | None,
) -> CoarseState:
    """``Z`` by patch blocks and the factored ``E = Z^T A Z``."""
    n_dofs, n_coarse = sizes
    concrete = isinstance(values, np.ndarray)
    # device_put: `xp.asarray` of a numpy array compiles a program per shape
    state = CoarseState(
        None,
        blocks=(
            scimba.device_put(idx),
            scimba.device_put(cols),
            scimba.device_put(values) if concrete else values,
        ),
        sizes=sizes,
    )
    if concrete and triplets is not None and not scimba.is_tracing(triplets[0]):
        e = scimba.device_put(
            _block_galerkin((idx, cols, values), triplets, n_dofs, n_coarse)
        )
    else:
        probes = scimba.device_put(_coarse_probes(scheme, idx, cols, sizes, triplets))
        if (
            concrete
            and isinstance(matvec, ScimbaPytree)
            and not scimba.is_tracing(scimba.tree_util.tree_leaves(matvec)[0])
        ):
            e = _galerkin_probed(state, matvec, *probes)
        else:
            e = _galerkin_probed_eager(state, matvec, *probes)
    # a column zeroed (GenEO above its threshold) is a zero row and column of
    # E: 1 on its diagonal, the column inert
    empty = scimba.xp.sum(scimba.xp.abs(e), axis=0) == 0.0
    e = e + scimba.xp.diag(empty.astype(e.dtype))
    state.factor = scimba.scipy.linalg.lu_factor(e)
    return state


class NicolaidesCoarse(KeyEquality):
    """Nicolaides: the partition of unity, one coarse vector per subdomain.

    ``Z[:, i] = D_i R_i^T 1`` (Nicolaides 1987), ``D_i`` the multiplicity
    partition of the patches (``1 / m`` on a DOF held by ``m`` of them), the
    constrained DOFs set to zero: the columns sum to one on the free DOFs.
    With several components (a vector or a multi-space unknown), one vector
    per subdomain and component (the constants of each, the kernel of a
    Laplacian per component). Neither the operator nor the coefficients
    enter ``Z``.

    Args:
        patches: A ``Subdomains`` rule (closure DOFs), usually the
            preconditioner's own.
    """

    def __init__(self, patches: Any):
        self.patches = patches

    def _eq_key(self) -> Any:
        """What equality compares."""
        return self.patches

    def setup(self, scheme: Any, matvec: Callable) -> CoarseState:
        """``Z`` from the patches and the factored ``E = Z^T A Z``.

        Args:
            scheme: The fine scheme.
            matvec: ``v -> A v``, flat (its ``coo()`` triplets when it has them).

        Returns:
            The coarse state.
        """
        from scimba_jax.linear_approximation.solvers.schwarz.patches import (
            PatchSet,
            constrained_dofs,
        )

        n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
        patchset = PatchSet(self.patches(scheme), n_dofs, cover=False)
        safe = np.minimum(patchset.idx, n_dofs - 1)
        weights = patchset.partition("multiplicity")
        weights[np.isin(safe, constrained_dofs(scheme))] = 0.0
        # the constant of the space (zero on the derivative DOFs of HB)
        weights = weights * constant_mode(scheme)[safe]
        # one column per (patch, component) holding a free DOF
        component = dof_components(scheme)[safe]
        n_components = int(component.max()) + 1
        patch, slot = np.nonzero(weights)
        values = np.zeros(patchset.idx.shape + (n_components,))
        values[patch, slot, component[patch, slot]] = weights[patch, slot]
        present = values.any(axis=1)
        n_coarse = int(present.sum())
        cols = np.full(present.shape, n_coarse, dtype=np.int64)
        cols[present] = np.arange(n_coarse)
        triplets = matvec.coo() if hasattr(matvec, "coo") else None
        return _block_state(
            scheme, patchset.idx, cols, values, (n_dofs, n_coarse), matvec, triplets
        )


def _gdsw_topology(scheme: Any, rule: Any, reduced: bool) -> dict:
    """The interface classes and the patterns of a GDSW set-up (cached)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        PatchSet,
        _cell_table,
        constrained_dofs,
    )

    table = _cell_table(scheme)
    n_dofs = int(scimba.xp.size(scheme._initial_dofs()))
    seeds = [np.asarray(s, dtype=np.int64).reshape(-1) for s in rule.seeds(scheme)]
    constrained = constrained_dofs(scheme)
    component = dof_components(scheme)
    mode = constant_mode(scheme)
    key = (
        "gdsw",
        rule,
        bool(reduced),
        type(scheme).__name__,
        n_dofs,
        array_digest(
            (
                table,
                np.concatenate(seeds),
                np.array([len(s) for s in seeds]),
                constrained,
                component,
                (mode > 0).astype(np.int8),
            )
        ),
    )
    cached = _ALGEBRAIC.get(key)
    if cached is not None:
        return cached

    n_seeds = len(seeds)
    label = np.full(table.shape[0], -1, dtype=np.int64)
    for index, seed in enumerate(seeds):
        label[seed] = index
    held = label >= 0
    # the seeds whose cells hold each DOF, sorted, padded with -1
    pairs = np.unique(
        table[held].reshape(-1) * n_seeds + np.repeat(label[held], table.shape[1])
    )
    dof, seed_of = pairs // n_seeds, pairs % n_seeds
    count = np.bincount(dof, minlength=n_dofs)
    (sets,) = padded_groups(dof, (seed_of,), n_dofs, (-1,))
    free = np.ones(n_dofs, dtype=bool)
    free[constrained] = False
    interface = free & (count >= 2)
    interior = free & (count == 1)
    if not interface.any():
        raise ValueError(
            "GDSWCoarse: no free DOF is shared by two subdomains; it needs a "
            "continuous space (Lagrange, splines, RT, Nedelec) split in two "
            "subdomains or more"
        )

    # classes: one seed set, connected through the cells
    gamma = np.flatnonzero(interface)
    position = np.full(n_dofs, -1, dtype=np.int64)
    position[gamma] = np.arange(len(gamma))
    _, key_of = np.unique(sets[gamma], axis=0, return_inverse=True)
    key_of = key_of.reshape(-1)
    near = table[np.any(interface[table], axis=1)]
    a, b = clique_pairs(near)
    both = interface[a] & interface[b]
    a, b = position[a[both]], position[b[both]]
    same = key_of[a] == key_of[b]
    graph = coo_matrix(
        (np.ones(int(same.sum())), (a[same], b[same])), shape=(len(gamma),) * 2
    )
    n_classes, part = connected_components(graph, directed=False)

    # the coarse nodes of each class with their weights: itself (GDSW), or
    # its adjacent coarse nodes of larger seed sets (RGDSW, option 1 of
    # Dohrmann and Widlund: 1 / their count)
    if reduced:
        first = np.unique(part, return_index=True)[1]
        seed_sets = [frozenset(s[s >= 0].tolist()) for s in sets[gamma[first]]]
        neighbours = [set() for _ in range(n_classes)]
        links = np.unique(np.stack([part[a], part[b]], axis=1), axis=0)
        for p, q in links[links[:, 0] != links[:, 1]]:
            neighbours[p].add(int(q))
        node = np.zeros(n_classes, dtype=bool)
        ancestors = [[] for _ in range(n_classes)]
        for q in sorted(range(n_classes), key=lambda c: -len(seed_sets[c])):
            found = sorted(
                v for v in neighbours[q] if node[v] and seed_sets[q] < seed_sets[v]
            )
            if not found:
                node[q], found = True, [q]
            ancestors[q] = found
    else:
        ancestors = [[q] for q in range(n_classes)]
    n_ancestors = np.array([len(x) for x in ancestors])
    flat_ancestors = np.concatenate([np.asarray(x) for x in ancestors])
    start = np.cumsum(n_ancestors) - n_ancestors
    per_dof = n_ancestors[part]
    g_rows = np.repeat(gamma, per_dof)
    offset = np.arange(len(g_rows)) - np.repeat(np.cumsum(per_dof) - per_dof, per_dof)
    g_nodes = flat_ancestors[np.repeat(start[part], per_dof) + offset]
    # the class's constant: 1 on its value DOFs, 0 on HB derivative DOFs
    g_values = mode[g_rows] / np.repeat(per_dof, per_dof).astype(float)
    # A class of derivative DOFs only (an interface vertex whose value a
    # Dirichlet side fixes) carries no constant: no column (it would be zero
    # and make E singular); its DOFs stay at zero on the interface.
    carried = g_values != 0.0
    g_rows, g_nodes, g_values = g_rows[carried], g_nodes[carried], g_values[carried]
    n_components = int(component.max()) + 1
    used, g_cols = np.unique(
        g_nodes * n_components + component[g_rows], return_inverse=True
    )
    g_cols = g_cols.reshape(-1)
    n_coarse = len(used)

    # the seeds' closure blocks and where the interface entries sit in them
    closure = PatchSet([np.unique(table[s]) for s in seeds], n_dofs, cover=False)
    idx, width = closure.idx, closure.width
    safe = np.minimum(idx, n_dofs - 1)
    inner = (closure.mask > 0) & interior[safe]
    holders = sets[g_rows]
    entry, column = np.nonzero(holders >= 0)
    k_e = holders[entry, column]
    sorted_slots = (idx + np.arange(n_seeds)[:, None] * (n_dofs + 1)).reshape(-1)
    s_e = np.searchsorted(sorted_slots, k_e * (n_dofs + 1) + g_rows[entry])
    s_e = s_e - k_e * width
    # each seed's local columns, numbered from 0
    local, l_e = np.unique(k_e * n_coarse + g_cols[entry], return_inverse=True)
    owner = local // n_coarse
    n_local = np.bincount(owner, minlength=n_seeds)
    local_rank = np.arange(len(local)) - np.repeat(
        np.cumsum(n_local) - n_local, n_local
    )
    k_max = max(1, int(n_local.max()))
    columns = np.full((n_seeds, k_max), n_coarse, dtype=np.int64)
    columns[owner, local_rank] = local % n_coarse
    # A seed's block is its harmonic extension; an interface row sits in
    # every closure holding it, weighted 1 / count so that the blocks sum
    # to Z (the interior rows have count 1, the others are zero).
    share = closure.partition("multiplicity") * (inner | interface[safe])
    topology = {
        "closure": closure,
        "inner": inner,
        "rhs": (k_e, s_e, local_rank[l_e.reshape(-1)], g_values[entry]),
        "columns": columns,
        "share": share,
        "shape": (n_seeds, width, k_max),
        "n_coarse": n_coarse,
        "n_classes": n_classes,
    }
    _ALGEBRAIC[key] = topology
    return topology


def _harmonic_extension(topology: dict, triplets: tuple) -> Any:
    """Every seed's ``X``: ``X_G = Z_G``, ``A_II X_I = -A_IG Z_G``, banded."""
    from scimba_jax.linear_approximation.solvers.schwarz.local import (
        banded_entry_plan,
        banded_entry_solve,
        coo_lookup,
    )

    closure = topology["closure"]
    n_dofs = closure.n_dofs
    values, rows, cols = triplets
    keys = np.asarray(rows).astype(np.int64) * n_dofs + np.asarray(cols)
    n_unique, inverse, patch, i, j, entry = coo_lookup(keys, closure.idx, n_dofs)
    digest = array_digest((keys,))
    plans = topology.setdefault("extension", {})
    if digest not in plans:
        inner = topology["inner"]
        coupling = np.flatnonzero(inner[patch, i] & ~inner[patch, j])
        plans.clear()  # one pattern at a time
        plans[digest] = (banded_entry_plan(patch, i, j, inner), coupling)
    plan, coupling = plans[digest]
    k_e, s_e, l_e, v_e = topology["rhs"]
    traced = scimba.is_tracing(values)
    if traced:
        xp = scimba.xp
        summed = scimba.at(xp.zeros(n_unique, dtype=values.dtype))[
            xp.asarray(inverse)
        ].add(values.reshape(-1))
        entries = summed[entry]
        # Z_G made in the program (as a numpy array it is a constant of it)
        known = scimba.at(xp.zeros(topology["shape"], dtype=values.dtype))[
            k_e, s_e, l_e
        ].set(xp.asarray(v_e))
        pc, ic, jc = patch[coupling], i[coupling], j[coupling]
        rhs = scimba.at(known)[pc, ic].add(-entries[coupling][:, None] * known[pc, jc])
    else:
        known = np.zeros(topology["shape"])
        known[k_e, s_e, l_e] = v_e
        summed = np.bincount(
            inverse, weights=np.asarray(values).reshape(-1), minlength=n_unique
        )
        entries = summed[entry]
        rhs = known
        np.add.at(
            rhs,
            (patch[coupling], i[coupling]),
            -entries[coupling][:, None] * known[patch[coupling], j[coupling]],
        )
    out = banded_entry_solve(plan, entries, rhs)
    return out if traced else np.asarray(out)


class GDSWCoarse(KeyEquality):
    """GDSW: interface functions extended discrete-harmonically.

    The generalized Dryja-Smith-Widlund space (Dohrmann, Klawonn, Widlund
    2008) on the non-overlapping split of the rule (its ``seeds``). The
    interface (the free DOFs held by the cells of several subdomains) is cut
    into classes: the DOFs held by the same set of subdomains, connected
    (vertices and edges in 2D, faces too in 3D). Per class and component the
    interface function is 1 on the class, 0 on the rest of the interface,
    extended into each subdomain interior by ``Z_I = -A_II^-1 A_IG Z_G``
    (``A_II`` block-diagonal over the interiors, dense local solves). The
    constrained DOFs are zero. Continuous spaces only: a DG space has no DOF
    shared by two subdomains.

    With ``reduced``, RGDSW (Dohrmann, Widlund 2017, option 1): one function
    per coarse node, a class whose subdomain set no adjacent class contains
    (the vertices on boxes); a class that is not a node takes ``1 / n`` of
    each of its ``n`` adjacent nodes of larger sets. A smaller space (in 3D
    the vertices only, against vertices, edges and faces).

    Args:
        patches: A ``Subdomains`` rule (its seeds give the split; the
            overlap of the preconditioner does not enter).
        reduced: RGDSW instead of GDSW.
    """

    def __init__(self, patches: Any, reduced: bool = False):
        self.patches = patches
        self.reduced = bool(reduced)

    def _eq_key(self) -> Any:
        """What equality compares."""
        return (self.patches, self.reduced)

    def setup(self, scheme: Any, matvec: Callable) -> CoarseState:
        """The harmonic extensions, ``Z`` and the factored ``E = Z^T A Z``.

        Args:
            scheme: The fine scheme (continuous elements).
            matvec: ``v -> A v``, flat (its ``coo()`` triplets when it has them).

        Returns:
            The coarse state.
        """
        from scimba_jax.linear_approximation.solvers.preconditioners import (
            coupling_edges,
        )
        from scimba_jax.linear_approximation.solvers.schwarz.local import (
            numpy_solve,
            probe_colours,
            probe_dense_blocks,
        )

        topology = _gdsw_topology(scheme, self.patches, self.reduced)
        closure = topology["closure"]
        n_dofs, width = closure.n_dofs, closure.width
        triplets = matvec.coo() if hasattr(matvec, "coo") else None
        k_e, s_e, l_e, v_e = topology["rhs"]
        inner = topology["inner"][:, :, None]
        share = topology["share"][:, :, None]
        if triplets is not None:
            values = _harmonic_extension(topology, triplets) * share
            return _block_state(
                scheme,
                closure.idx,
                topology["columns"],
                values,
                (n_dofs, topology["n_coarse"]),
                matvec,
                triplets,
            )
        # Without triplets (a matrix-free operator) the closure blocks are
        # probed, dense: n_seeds w^2 numbers (prefer an operator with triplets)
        colours = probe_colours(
            coupling_edges(scheme), closure.table, closure.n_patches, n_dofs
        )
        blocks = probe_dense_blocks(matvec, colours, closure.idx, width, n_dofs)
        # [[A_II, A_IG], [0, I]] X = [0, Z_G]: X_G = Z_G, X_I the extension
        if scimba.is_tracing(blocks):
            system = scimba.xp.where(
                scimba.xp.asarray(inner), blocks, scimba.xp.eye(width)[None]
            )
            rhs = scimba.at(scimba.xp.zeros(topology["shape"]))[k_e, s_e, l_e].set(
                scimba.xp.asarray(v_e)
            )
            values = scimba.xp.linalg.solve(system, rhs) * scimba.xp.asarray(share)
        else:
            system = np.where(inner, np.asarray(blocks), np.eye(width)[None])
            rhs = np.zeros(topology["shape"])
            rhs[k_e, s_e, l_e] = v_e
            values = numpy_solve(system, rhs) * share
        return _block_state(
            scheme,
            closure.idx,
            topology["columns"],
            values,
            (n_dofs, topology["n_coarse"]),
            matvec,
            triplets,
        )
