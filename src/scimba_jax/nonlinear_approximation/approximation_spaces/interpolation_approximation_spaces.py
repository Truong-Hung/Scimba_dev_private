"""Interpolation approximation spaces: a mesh field built from point data.

The data an interpolation reads -- nodal values (Lagrange), values at the
Greville points (B-splines), the vertex jets of the space (Hermite-Bezier)
-- are turned ONCE into the space's DOFs, which it stores (the weights
``theta``, as a DG space stores its coefficients). The field is

    u(x) = sum_j B_j(x) c_j,        c = E theta,       theta = A data,

with ``B_j`` the cells' basis functions (patch-local), ``E`` the extraction
of a glued container (identity on one mesh) and ``A`` the map from the data
to the global DOFs: identity for Lagrange and Hermite-Bezier, a local
quasi-interpolant (default) or a factorised collocation for B-splines,
applied when data come in (:meth:`~AbstractApproximationInterpolationSpace.
with_values`), never at an evaluation. The data are kept beside the DOFs
(:attr:`~AbstractApproximationInterpolationSpace.values`). The bases stay
apart from the weights, so that they can later be multiplied by a network.

:meth:`AbstractApproximationInterpolationSpace.prepare` locates a point set
once and stores, per point, the rows of its functions in ``c`` and their
values (and physical gradients, Hessians); :meth:`evaluate` is then a
gather and a contraction, vectorised over a leading batch axis of the
weights. Unprepared points go through the same program in one ``jit``.
Mathematics: ``doc_math/06_interpolation_spaces.html``; design: ``NOTES.md``.
"""

from __future__ import annotations

import collections
import copy
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import scipy.sparse as sp

import scimba
from scimba_jax.linear_approximation.galerkin.block_structured_scheme import _select
from scimba_jax.linear_approximation.meshes.point_location import CellLocator
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    default_post_processing,
    dofsl_pre_processing,
    typed_variable,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.splines.projections import interpolation_1d as bspline_interpolation_1d
from scimba_jax.utils.host_graph import csr_to_ell, merge_points
from scimba_jax.utils.scimba_pytree import ScimbaPytree, stack_pytrees, trainable
from scimba_jax.utils.tensor_product import kron_all
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

__all__ = [
    "AbstractApproximationInterpolationSpace",
    "BSplineInterpolationSpace",
    "HermiteBezierInterpolationSpace",
    "LagrangeInterpolationSpace",
    "PreparedPoints",
    "bspline_interpolation_1d",
]

#: Points handled at a time by the per-point kernels (``lax.map`` beyond).
POINT_CHUNK = 8192


# ── Host-side linear algebra (numpy / scipy, built once) ───────────────────


def _ell(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    """A scipy matrix as fixed-width rows ``(cols, vals)``, zeros dropped."""
    csr = sp.csr_matrix(matrix)
    csr.eliminate_zeros()
    return csr_to_ell(csr)


def _array(table: Any) -> np.ndarray:
    """A ``StaticTable`` or an array, as numpy."""
    return np.asarray(getattr(table, "array", table))


def _extraction_matrices(extraction: Any) -> tuple[Any, Any]:
    """``(E, L)``: the extraction and a left inverse (``L E = I``), scipy.

    Args:
        extraction: The ``ExtractionOperator``.

    Returns:
        ``(E, L)``, scipy CSR matrices ``(n_local, N)`` and ``(N, n_local)``.

    Raises:
        NotImplementedError: For a product extraction (``kron``).
    """
    if extraction.n_b != 1 or extraction.factor is not None or extraction.is_product:
        raise NotImplementedError(
            "an interpolation space on a product extraction (kron) is not written."
        )
    if extraction.masters is None and extraction.inverse_cols is None:
        extraction = extraction.with_left_inverse()
    e = extraction.matrix().tocsr()
    n_local, n_global = e.shape
    if extraction.masters is not None:
        masters = _array(extraction.masters).reshape(-1)
        if extraction.master_signs is not None:
            signs = _array(extraction.master_signs).reshape(-1).astype(float)
        else:
            signs = np.asarray(e[masters, np.arange(n_global)]).reshape(-1)
        rows, cols, vals = np.arange(n_global), masters, signs
    else:
        cols = _array(extraction.inverse_cols)
        vals = np.asarray(extraction.inverse_weights)
        rows = np.repeat(np.arange(n_global), cols.shape[1])
        cols, vals = cols.reshape(-1), vals.reshape(-1)
    left = sp.csr_matrix((vals, (rows, cols)), shape=(n_global, n_local))
    left.eliminate_zeros()
    return e, left


def _pseudo_left(e: Any) -> Any:
    """``(E^T E)^-1 E^T``, the Moore-Penrose left inverse of ``E``, sparse.

    ``E^T E`` is the identity but on the glued DOFs a constraint couples
    (the clusters of an interface): inverted block by block, one dense
    inverse per connected component.

    Args:
        e: ``(n_local, N)`` scipy matrix.

    Returns:
        ``(N, n_local)`` scipy CSR.
    """
    from scipy.sparse.csgraph import connected_components

    gram = (e.T @ e).tocsr()
    n_comp, labels = connected_components(gram, directed=False)
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(n_comp + 1))
    rows, cols, vals = [], [], []
    for c in range(n_comp):
        idx = order[bounds[c] : bounds[c + 1]]
        block = gram[idx][:, idx].toarray()
        inv = np.linalg.inv(block)
        r, q = np.meshgrid(idx, idx, indexing="ij")
        rows.append(r.ravel())
        cols.append(q.ravel())
        vals.append(inv.ravel())
    inverse = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=gram.shape,
    )
    left = (inverse @ e.T).tocsr()
    left.data[np.abs(left.data) < 1e-14] = 0.0
    left.eliminate_zeros()
    return left


# ── The per-point data ─────────────────────────────────────────────────────


class PreparedPoints(NamedTuple):
    """A located point set and its basis functions (what :meth:`prepare` returns).

    Args:
        rows: ``(n, nb)`` rows of each point's functions in ``c``.
        values: ``(n, nb)`` the functions at the points.
        gradients: ``(n, nb, d)`` their physical gradients, or ``None``.
        hessians: ``(n, nb, d, d)`` their physical Hessians, or ``None``.
        ok: ``(n,)`` whether the point was located inside the mesh.
        patches: ``(n,)`` the patch of each point.
        cells: ``(n,)`` its cell in the patch (the ``hint_cells`` of the
            next location of nearby points).
    """

    rows: Any
    values: Any
    gradients: Any = None
    hessians: Any = None
    ok: Any = None
    patches: Any = None
    cells: Any = None


def _cell_jets(forward: Callable, y0: Any, depth: int) -> tuple:
    """``(F(y0), DF(y0), D^2F(y0) or None)`` of a cell map at a (stopped) point."""
    y0 = scimba.lax.stop_gradient(y0)
    jac = scimba.jacfwd(forward)(y0)
    hess = scimba.jacfwd(scimba.jacfwd(forward))(y0) if depth >= 2 else None
    return forward(y0), jac, hess


def _local_inverse(jets: tuple, y0: Any, x: Any) -> Any:
    """``F^-1(x)`` near a known preimage ``y0``, exact to order 2 at ``x = F(y0)``.

    ``y = y0 + J^-1 d - 1/2 J^-1 D^2F[J^-1 d, J^-1 d]``, ``d = x - F(y0)``:
    the value, the first and (with ``D^2F``) second derivatives in ``x``
    are those of the inverse map at the point.
    """
    origin, jac, hess = jets
    y0 = scimba.lax.stop_gradient(y0)
    # On a collapsed edge (a pole) J is singular: the value stays at y0 (the
    # located preimage), no derivative through the inverse (an identity
    # Jacobian in its place, so that no nan reaches a gradient either).
    det = scimba.xp.linalg.det(jac)
    regular = scimba.xp.isfinite(det) & (
        scimba.xp.abs(det) > 1e-12 * scimba.xp.sum(jac * jac)
    )
    jac = scimba.xp.where(regular, jac, scimba.xp.eye(jac.shape[0], dtype=jac.dtype))
    step = scimba.xp.where(regular, scimba.xp.linalg.solve(jac, x - origin), 0.0)
    if hess is None:
        return y0 + step
    curvature = scimba.xp.einsum("cab,a,b->c", hess, step, step)
    return y0 + step - 0.5 * scimba.xp.linalg.solve(jac, curvature)


class _Pieces:
    """The patches of the space: their bases, rows in ``c`` and point location.

    A plain object (``aux_data`` of the space, identity equality): its
    arrays are constants of the compiled programs. Patches of one structure
    are stacked (a group) and read by their slot. A container locates
    points with the block mesh's ``BlockCellLocator`` (patch ranking, then the
    inverse map of the best candidates, the first that maps back wins); when the bases
    form one cell family (``meshes/cell_family.py``), every cell's
    functions go through one kernel, and only the derivatives read the
    patch map (one branch per group).

    Args:
        spaces: Per patch a ``VariablesFE`` with a scalar basis.
        block_mesh: The ``BlockStructuredMesh`` of several patches, or None.

    Raises:
        ValueError: Without the block mesh of several patches, or for bases of
            different sizes or without a unit-cell evaluation.
    """

    def __init__(self, spaces: Sequence[Any], block_mesh: Any = None):
        self.spaces = list(spaces)
        self.block_mesh = block_mesh
        if len(self.spaces) > 1 and block_mesh is None:
            raise ValueError("several patches need their block_mesh")
        nbs = {int(v.trial_basis.nb_basis) for v in self.spaces}
        if len(nbs) != 1:
            raise ValueError(f"the patches carry different numbers of functions: {nbs}")
        for v in self.spaces:
            if getattr(v.trial_basis, "local_basis_by_logical", None) is None:
                raise ValueError("the bases must evaluate at unit-cell points")
        self.nb = nbs.pop()
        self.dim = int(self.spaces[0].mesh.dim)
        self.sizes = [int(v.n_nodes_total) for v in self.spaces]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.n_coefficients = int(self.offsets[-1])
        mesh = self.spaces[0].mesh
        self.unstructured = len(self.spaces) == 1 and hasattr(mesh, "_locator_tables")
        buckets: dict = collections.defaultdict(list)
        for p, v in enumerate(self.spaces):
            leaves, treedef = scimba.tree_util.tree_flatten(v.trial_basis)
            buckets[(treedef, tuple(np.shape(a) for a in leaves))].append(p)
        self.groups = tuple(tuple(m) for m in buckets.values())
        self.group_of = np.zeros(len(self.spaces), dtype=np.int64)
        self.slot_of = np.zeros(len(self.spaces), dtype=np.int64)
        for g, members in enumerate(self.groups):
            self.group_of[list(members)] = g
            self.slot_of[list(members)] = np.arange(len(members))
        if len(self.spaces) == 1:
            self.bases = [self.spaces[0].trial_basis]
        else:
            self.bases = [
                stack_pytrees(*(self.spaces[p].trial_basis for p in m), host=True)
                for m in self.groups
            ]
        # every cell of every patch: its rows in c
        connectivity = [np.asarray(v.connectivity) for v in self.spaces]
        self.cell_start = np.concatenate(
            [[0], np.cumsum([c.shape[0] for c in connectivity])]
        ).astype(np.int64)
        self.rows = scimba.xp.asarray(
            np.concatenate([c + o for c, o in zip(connectivity, self.offsets)])
        )
        # One cell family (the basis protocol of meshes/cell_family.py; the
        # geometry is read through the cells' maps, so the maps need no jets).
        self.family_key, self.family_params = None, None
        local = [v.trial_basis.local_basis_by_logical for v in self.spaces]
        if len(self.spaces) > 1 and all(hasattr(f, "cell_family_key") for f in local):
            keys = {f.cell_family_key(v.mesh) for f, v in zip(local, self.spaces)}
            if len(keys) == 1 and None not in keys:
                self.family_key = keys.pop()
                self.family_params = scimba.xp.asarray(
                    np.concatenate(
                        [f.cell_parameters(v.mesh) for f, v in zip(local, self.spaces)]
                    )
                )
        if len(self.spaces) > 1:
            self.locator = block_mesh.locator()
        elif self.unstructured:
            # the mesh's own strategy
            self.locator = CellLocator(
                mesh, strategy=mesh._locator_strategy(), tables=mesh._locator_tables
            )
        else:
            self.locator = None

    # Identity equality: one object, one compiled program.
    __hash__ = object.__hash__

    def __eq__(self, other: Any) -> bool:
        return self is other

    def _patch(self, g: int, slot: Any) -> Any:
        """The basis of slot ``slot`` of group ``g``."""
        return self.bases[0] if len(self.spaces) == 1 else _select(self.bases[g], slot)

    # -- location --

    def locate(self, points: Any, hint: Any = None) -> tuple:
        """``(patches, cells, y, ok)`` of a batch, under ``stop_gradient``."""
        points = scimba.lax.stop_gradient(points)
        zeros = scimba.xp.zeros((points.shape[0],), dtype=scimba.xp.int32)
        if len(self.spaces) > 1:
            if hint is not None:  # (patches, logical starts): near a known point
                return self.locator.locate_from(points, hint[0], hint[1])
            return self.locator.locate(points)
        if self.unstructured:
            cells, y, ok = self.locator.locate(points, starts=hint)
            return zeros, cells, y, ok
        cells, y, ok = self.spaces[0].mesh.locate(points)
        return zeros, cells, y, ok

    def locate_one(self, point: Any) -> tuple:
        """``(patch, cell, y)`` of one point, branch-free (inside an outer ``vmap``)."""
        point = scimba.lax.stop_gradient(point)
        if len(self.spaces) > 1:
            return self.locator.locate_one(point)[:3]
        if self.unstructured:
            cell, y, _ = self.locator.locate_pointwise(point)
        else:
            cell, y, _ = self.spaces[0].mesh.locate(point)
        return 0, cell, y

    # -- the functions of a located point --

    def _branches(self, patch: Any, run: Callable) -> Any:
        """``run(g, slot)`` on the patch's group (``lax.switch`` over the groups)."""
        if len(self.groups) == 1:
            slot = (
                0 if len(self.spaces) == 1 else scimba.xp.asarray(self.slot_of)[patch]
            )
            return run(0, slot)
        slot = scimba.xp.asarray(self.slot_of)[patch]
        group = scimba.xp.asarray(self.group_of)[patch]
        return scimba.lax.switch(
            group, [lambda g=g: run(g, slot) for g in range(len(self.groups))]
        )

    def functions(self, patch: Any, cell: Any, y0: Any, x: Any, order: int) -> tuple:
        """Rows and ``(values, gradients, hessians)`` up to ``order`` at one point.

        ``order = -1``: the values as a function of ``x`` through a second
        order local inverse (what a ``ParamFunction`` differentiates).
        """
        flat = scimba.xp.asarray(self.cell_start)[patch] + cell
        rows = self.rows[flat]
        depth = 2 if order < 0 else order
        if self.family_key is not None:
            params = self.family_params[flat]

            def phi_of_y(y):
                return self.family_key[0].evaluate_cell(self.family_key, params, y)[
                    :, 0
                ]

            if order == 0:
                return rows, (phi_of_y(y0),)
            jets = self._branches(
                patch,
                lambda g, slot: _cell_jets(
                    self._patch(g, slot).mesh._cell_forward(cell), y0, depth
                ),
            )
        else:

            def run(g, slot):
                basis = self._patch(g, slot)
                values = basis.local_basis_by_logical(y0, cell, basis.mesh)[:, 0]
                if order == 0:
                    return values, None
                return values, _cell_jets(basis.mesh._cell_forward(cell), y0, depth)

            values, jets = self._branches(patch, run)
            if order == 0:
                return rows, (values,)

            def phi_of_y(y):
                def run_at(g, slot):
                    basis = self._patch(g, slot)
                    return basis.local_basis_by_logical(y, cell, basis.mesh)[:, 0]

                return self._branches(patch, run_at)

        def phi(z):
            # the value at the located preimage y0 (as the batch path), the
            # derivatives through the local inverse: an unlocated point (off
            # the mesh, y0 clamped to its cell) is not extrapolated
            y = _local_inverse(jets, y0, z)
            return phi_of_y(
                scimba.lax.stop_gradient(y0) + y - scimba.lax.stop_gradient(y)
            )

        if order < 0:
            return rows, (phi(x),)
        out = [phi_of_y(y0), scimba.jacfwd(phi)(x)]
        if order >= 2:
            out.append(scimba.jacfwd(scimba.jacfwd(phi))(x))
        return rows, tuple(out)

    def prepare(self, points: Any, order: int, hint: Any = None) -> PreparedPoints:
        """Locate and evaluate (traceable): the body of the prepare program."""
        patches, cells, y, ok = self.locate(points, hint)

        def one(args):
            patch, cell, y0, x = args
            return self.functions(patch, cell, y0, x, order)

        rows, out = _map_points(one, (patches, cells, y, points), POINT_CHUNK)
        out = tuple(out) + (None,) * (3 - len(out))
        return PreparedPoints(rows, out[0], out[1], out[2], ok, patches, cells)


def _map_points(fn: Callable, args: Any, chunk: int) -> Any:
    """``vmap(fn)(args)`` over a tuple of batched arrays, ``chunk`` at a time."""
    n = int(scimba.tree_util.tree_leaves(args)[0].shape[0])
    if n <= chunk:
        return scimba.vmap(fn)(args)
    return scimba.lax.map(fn, args, batch_size=int(chunk))


# ── The weights -> coefficients operators ──────────────────────────────────


class _SparseOperator(ScimbaPytree):
    """``c = M theta`` with ``M`` stored as fixed-width rows (gather, weights).

    Args:
        cols: ``(n_c, w)`` columns.
        vals: ``(n_c, w)`` weights.
    """

    def __init__(self, cols: np.ndarray, vals: np.ndarray):
        self.cols = scimba.xp.asarray(cols)
        self.vals = scimba.xp.asarray(vals)

    def __call__(self, theta: Any) -> Any:
        """``(n_theta, k) -> (n_c, k)``."""
        return scimba.xp.einsum("cw,cwk->ck", self.vals, theta[self.cols])


class _PatchwiseOperator(ScimbaPytree):
    """``theta = L blockdiag(A_p^1 x ... x A_p^d) G data``, patch by patch.

    The patches of one shape go together: their data gathered (``G``), the
    1D factors applied axis by axis, the raw coefficients written in the
    patches' concatenation, then the sparse ``L`` (the left inverse of the
    extraction: the glued DOFs; none on one patch).

    Args:
        groups: Per group of patches of one shape ``(gather, factors,
            positions)``: ``(s, n_p)`` rows of the data, one ``(s, n_a, n_a)``
            per axis, ``(s, n_p)`` rows of the raw coefficients.
        n_raw: Number of raw coefficients (the patches' DOFs).
        glue: ``L`` as a :class:`_SparseOperator`; None for the raw
            coefficients.
    """

    def __init__(self, groups: Sequence[tuple], n_raw: int, glue: Any = None):
        self.gathers = [scimba.xp.asarray(g) for g, _, _ in groups]
        self.factors = [[scimba.xp.asarray(f) for f in fs] for _, fs, _ in groups]
        self.positions = [scimba.xp.asarray(q) for _, _, q in groups]
        self.n_raw = int(n_raw)
        self.glue = glue  # None: the raw coefficients themselves

    def __call__(self, theta: Any) -> Any:
        """``(n_points, k) -> (n_weights, k)``."""
        k = theta.shape[-1]
        raw = scimba.xp.zeros((self.n_raw, k), dtype=theta.dtype)
        for gather, factors, positions in zip(
            self.gathers, self.factors, self.positions
        ):
            shape = tuple(int(f.shape[-1]) for f in factors)
            out = scimba.xp.reshape(theta[gather], (gather.shape[0],) + shape + (k,))
            for axis, factor in enumerate(factors):
                out = scimba.xp.moveaxis(
                    scimba.xp.einsum(
                        "sab,sb...->sa...", factor, scimba.xp.moveaxis(out, axis + 1, 1)
                    ),
                    1,
                    axis + 1,
                )
            raw = scimba.at(raw)[positions.reshape(-1)].set(
                scimba.xp.reshape(out, (-1, k))
            )
        return raw if self.glue is None else self.glue(raw)


# ── The space ──────────────────────────────────────────────────────────────


def _patches_of(space: Any) -> tuple[list, Any, Any]:
    """``(spaces, extraction, block_mesh)`` of a variables object or a container."""
    if hasattr(space, "schemes") and hasattr(space, "extraction"):
        return (
            [s.variables for s in space.schemes],
            space.extraction,
            space.block_mesh,
        )
    if isinstance(space, (list, tuple)):
        return list(space), None, None
    return [space], None, None


def _extract(operator: Any, theta: Any) -> Any:
    """``c = E theta`` (``theta`` maybe batched); ``theta`` itself for E = None."""
    if operator is None:
        return theta
    return scimba.vmap(operator)(theta) if theta.ndim == 3 else operator(theta)


def _contract(prepared: PreparedPoints, c: Any, derivatives: int) -> Any:
    """``sum_j B_j c_j`` (and derivatives) at prepared points, ``c`` maybe batched."""
    gathered = c[..., prepared.rows, :]  # (..., n, nb, k)
    out = [scimba.xp.einsum("nb,...nbk->...nk", prepared.values, gathered)]
    if derivatives >= 1:
        out.append(scimba.xp.einsum("nbd,...nbk->...nkd", prepared.gradients, gathered))
    if derivatives >= 2:
        out.append(
            scimba.xp.einsum("nbde,...nbk->...nkde", prepared.hessians, gathered)
        )
    return out[0] if derivatives == 0 else tuple(out)


class AbstractApproximationInterpolationSpace(AbstractApproxSpace):
    """A mesh field given by the data of an interpolation, stored as its DOFs.

    The weights ``theta`` (``(n_weights, nb_variables)``, the only trainable
    field) are the glued DOFs; the field is ``u(x) = sum_j B_j(x) (E
    theta)_j`` (:meth:`coefficients`, nothing more at an evaluation). The
    subclass's interpolation data at :attr:`points` (``(n_points,
    nb_variables)``) become DOFs once, ``theta = A data``
    (:meth:`with_values`, :meth:`weights_of`), and stay beside them
    (:attr:`values`); DOFs set directly (:meth:`with_weights`, a least
    squares fit) give their data by evaluation at the points. ``A = I``
    (Lagrange, Hermite-Bezier): the data are the DOFs. A ``theta`` with a
    leading batch axis evaluates every state at once.

    A fit that moves the trainable weights alone (the ``Projector``) leaves
    the stored data of a B-spline space behind: :meth:`with_weights` brings
    them back.

    Args:
        space: A ``VariablesFE`` (one mesh: tensor, block patch or
            unstructured), a list of patch ``VariablesFE`` with
            ``extraction`` and ``block_mesh``, or a
            ``ConformingBlockStructuredFEscheme`` (its patches and ``E``).
        extraction: The ``ExtractionOperator`` of a list of patches.
        block_mesh: The ``BlockStructuredMesh`` of a list of patches.
        nb_variables: Components of the field (columns of ``theta``).
        function: ``f(x) -> (nb_variables,)``, the space starts as its
            interpolant (:meth:`weights_of`); zeros if None.
        model_type: The ``ParamFunction`` type; the trailing ``dofsl`` is
            the coefficient vector ``c`` the projector appends.
        left: The left inverse ``L`` of ``E`` that reads the glued DOFs off
            the patches' coefficients: ``"masters"`` (each glued DOF its
            master's coefficient) or ``"pseudo"`` (``(E^T E)^-1 E^T``, the
            orthogonal projection onto the glued space, independent of the
            choice of the masters). Equal where the patches' data agree on
            the glued space (a C^0 gluing of interpolants); a C^k gluing
            (``k >= 1``) of patch-local interpolants does not, and the
            masters then break the symmetries of the mesh (measured: a
            polar ring glued C^2, the modes 1 to 3 at 1e-8 after one
            semi-Lagrangian step instead of 1e-18).

    Raises:
        ValueError: For a list of patches without its extraction, or an
            unknown ``left``.
    """

    weights = trainable(True)
    operator: Any  #: E, glued DOFs -> the patches' coefficients; None on one mesh
    interpolation: Any  #: A, data -> glued DOFs; None for A = I
    stored_values: Any  #: the data at the points; None for A = I (the weights)
    glue: Any  #: E, glued DOFs -> the patches' coefficients
    n_glued: int  #: number of glued DOFs
    # `pieces` (a plain object, hence aux_data, identity equality): the
    # patches' bases, tables and locator, constants of the compiled programs.
    pieces: Any

    def __init__(
        self,
        space: Any,
        extraction: Any = None,
        block_mesh: Any = None,
        nb_variables: int = 1,
        function: Callable | None = None,
        model_type: str = "x_dofsl",
        left: str = "masters",
    ):
        if left not in ("masters", "pseudo"):
            raise ValueError(f"left must be 'masters' or 'pseudo', got {left!r}")
        spaces, given, mesh = _patches_of(space)
        extraction = given if extraction is None else extraction
        block_mesh = mesh if block_mesh is None else block_mesh
        if len(spaces) > 1 and extraction is None:
            raise ValueError("a list of patches needs its extraction E")
        self.pieces = _Pieces(spaces, block_mesh)
        self.nb_variables = int(nb_variables)
        if extraction is None:
            e = sp.identity(self.pieces.n_coefficients, format="csr")
            left = e
        else:
            e, masters = _extraction_matrices(extraction)
            left = masters if left == "masters" else _pseudo_left(e)
        # E alone, glued DOFs -> patch coefficients (`sample_projection`)
        self.glue = _SparseOperator(*_ell(e))
        self.n_glued = int(e.shape[1])
        # concatenated patch DOF positions (where a DOF's datum is read)
        self._dof_positions = np.concatenate(
            [
                np.asarray(v.boundary_dof_positions(np.arange(v.n_nodes_total)))
                for v in spaces
            ]
        )
        interpolation, points = self._data_operator(e, left)
        # numpy, on the static pieces: point_starts locates them once, even
        # from inside a trace
        self.pieces.point_positions = np.asarray(points)
        self.interpolation = interpolation
        self.operator = None if extraction is None else self.glue
        self.points = scimba.xp.asarray(points)
        self.n_points = int(points.shape[0])
        self.n_weights = self.n_glued
        dim = self.pieces.dim
        super().__init__(
            {"x": dim, "dofsl": 1},
            model_type,
            [],
            ["scalar" if self.nb_variables == 1 else "vec"],
            [self.nb_variables],
            [dofsl_pre_processing],
            [default_post_processing],
        )
        data = (
            scimba.xp.zeros((self.n_points, self.nb_variables))
            if function is None
            else self.values_of(function)
        )
        self.weights = self.interpolate(data)
        self.stored_values = None if self.interpolation is None else data
        self.ndof = self.n_weights * self.nb_variables

    # -- what a subclass says --

    def _data_operator(self, e: Any, left: Any) -> tuple[Any, np.ndarray]:
        """``(A, points)``: the operator data -> glued DOFs and the data points.

        Default (``A = I``, None): the data are the global DOFs; the point of
        a global DOF is that of the local DOF ``L`` reads it from.
        """
        rows = sp.csr_matrix(left)
        first = rows.indices[rows.indptr[:-1]]
        return None, self._dof_positions[first]

    def values_of(self, f: Callable) -> NDARRAY_TYPE:
        """The interpolation data of ``f``: its values at :attr:`points`.

        Args:
            f: ``f(x) -> (nb_variables,)`` at one point.

        Returns:
            ``(n_points, nb_variables)``.
        """
        return scimba.vmap(lambda x: scimba.xp.reshape(f(x), (-1,)))(self.points)

    # -- data and DOFs --

    def interpolate(self, data: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The DOFs of the interpolant of data at :attr:`points`, ``A data``.

        Args:
            data: ``(n_points, k)`` or ``(batch, n_points, k)``.

        Returns:
            ``(n_weights, k)`` or ``(batch, n_weights, k)``.
        """
        if self.interpolation is None:
            return data
        if data.ndim == 3:
            return scimba.vmap(self.interpolation)(data)
        return self.interpolation(data)

    def weights_of(self, f: Callable) -> NDARRAY_TYPE:
        """The weights (DOFs) interpolating ``f``: ``A`` of its data.

        Args:
            f: ``f(x) -> (nb_variables,)`` at one point.

        Returns:
            ``(n_weights, nb_variables)``.
        """
        return self.interpolate(self.values_of(f))

    @property
    def values(self) -> NDARRAY_TYPE:
        """The interpolation data at :attr:`points`, ``(n_points, nb_variables)``."""
        return self.weights if self.interpolation is None else self.stored_values

    def with_values(
        self, data: NDARRAY_TYPE
    ) -> AbstractApproximationInterpolationSpace:
        """A copy holding the interpolant of data at :attr:`points` (same treedef).

        Args:
            data: ``(n_points, nb_variables)``.

        Returns:
            The copy, its DOFs ``A data`` and its data kept.
        """
        data = scimba.xp.reshape(data, (self.n_points, self.nb_variables))
        new = copy.copy(self)
        new.weights = self.interpolate(data)
        if self.interpolation is not None:
            new.stored_values = data
        return new

    def with_weights(
        self, weights: NDARRAY_TYPE
    ) -> AbstractApproximationInterpolationSpace:
        """A copy holding other DOFs, its data read at :attr:`points` (same treedef).

        Args:
            weights: ``(n_weights, nb_variables)``.

        Returns:
            The copy.
        """
        new = copy.copy(self)
        new.weights = scimba.xp.reshape(weights, self.weights.shape)
        if self.interpolation is not None:
            new.stored_values = new.evaluate(self.points)
        return new

    def with_function(self, f: Callable) -> AbstractApproximationInterpolationSpace:
        """A copy holding the interpolant of ``f`` (same treedef).

        Args:
            f: ``f(x) -> (nb_variables,)`` at one point.

        Returns:
            The copy.
        """
        return self.with_values(self.values_of(f))

    def point_starts(self) -> tuple | None:
        """``(patches, logical)`` of the data points on a container, else None.

        Each interpolation point's patch and patch-logical point, located once
        (cached on the static pieces, computed at compile time inside a
        trace): the start of the location of points that moved a little from
        them (``prepare(..., hint_cells=...)``, ``locate_from``) -- the feet of
        a backward semi-Lagrangian window started on these points.

        Returns:
            ``((n,) patches, (n, dim) logical)``, or None on one mesh.
        """
        pieces = self.pieces
        if len(pieces.spaces) == 1:
            return None
        cached = getattr(pieces, "point_starts", None)
        if cached is None:
            with scimba.ensure_compile_time_eval():
                points = scimba.xp.asarray(pieces.point_positions)
                patches, cells, x_hat, _ = pieces.locator.locate(points)
                logical = pieces.locator.logical_points(patches, cells, x_hat)
                cached = (np.asarray(patches), np.asarray(logical))
            pieces.point_starts = cached
        return cached

    def quadrature_weights(self) -> NDARRAY_TYPE:
        """``omega`` with ``sum_i omega_i v_i = int`` (the interpolant of ``v``).

        The integrals of the cardinal functions: ``omega = A^T m``, ``A`` the
        data-to-DOFs map, ``m_j = int phi_j`` on the mesh's quadrature (exact
        for the splines on an affine patch, the mesh's rule otherwise), read
        as the gradient of the linear map ``v -> int`` (one program, once).
        Interpolation points weighted by ``omega`` are a quadrature exact on
        the space.

        Returns:
            ``(n_points,)``.
        """
        cached = self.__dict__.get("_scimba_quadrature_weights")
        if cached is not None:
            return cached
        pieces = self.pieces
        mesh = pieces.block_mesh if len(pieces.spaces) > 1 else pieces.spaces[0].mesh
        w_q, x_q = mesh.evaluate_mesh_weights_points()
        w_q = scimba.xp.reshape(w_q, (-1,))
        prepared = self.prepare(scimba.xp.reshape(x_q, (-1, pieces.dim)))

        def integral(values: Any) -> Any:
            theta = self.interpolate(values[:, None])
            return scimba.xp.sum(w_q * self.evaluate(prepared, theta)[:, 0])

        zero = scimba.xp.zeros((self.n_points,), dtype=w_q.dtype)
        omega = scimba.jit(scimba.grad(integral))(zero)
        self.__dict__["_scimba_quadrature_weights"] = omega
        return omega

    # -- AbstractApproxSpace --

    def compute_ndof(self) -> int:
        """Number of weights times the number of components."""
        return int(getattr(self, "n_weights", 0)) * int(
            getattr(self, "nb_variables", 1)
        )

    def coefficients(self, theta: Any = None) -> NDARRAY_TYPE:
        """``c = E theta``, the patches' coefficients end to end.

        Args:
            theta: ``(n_weights, k)`` or ``(batch, n_weights, k)``; the
                space's weights if None.

        Returns:
            ``(n_c, k)`` or ``(batch, n_c, k)``.
        """
        theta = self.weights if theta is None else theta
        return _extract(self.operator, theta)

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """``(c,)``: the coefficients of the current weights."""
        return (self.coefficients(),)

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...], ...]:
        """The shape of ``c``."""
        return ((self.pieces.n_coefficients, self.nb_variables),)

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """One variable: the field at a point, differentiable in the point."""

        def eval_fn(space, x, c):
            pieces = space.pieces
            point = x[: pieces.dim]
            patch, cell, y0 = pieces.locate_one(point)
            rows, (phi,) = pieces.functions(patch, cell, y0, point, -1)
            return scimba.xp.einsum("b,bk->k", phi, c[rows])

        var = ParamFunction(self.dims, eval_fn, f_type=self.model_type)
        return (
            typed_variable(
                var,
                self.pre_processings[0],
                self.post_processings[0],
                self.types_models[0],
                self.size_models[0],
            ),
        )

    # -- fast evaluation --

    def _program(self, name: str, build: Callable) -> Callable:
        """A compiled program of this space, built once (outside the pytree)."""
        cache = self.pieces.__dict__.setdefault("_programs", {})
        if name not in cache:
            cache[name] = build()
        return cache[name]

    @property
    def traces(self) -> collections.Counter:
        """How many times each program was traced (one per configuration)."""
        return self.pieces.__dict__.setdefault("_traces", collections.Counter())

    def prepare(
        self, points: Any, derivatives: int = 0, hint_cells: Any = None
    ) -> PreparedPoints:
        """Locate ``points`` once and store their functions (one compiled program).

        Args:
            points: ``(n, d)`` physical points.
            derivatives: 0, 1 (physical gradients) or 2 (and Hessians).
            hint_cells: ``(n,)`` starting cells of the walk (unstructured
                meshes; a structured patch locates by index arithmetic); on a
                container ``(patches, logical)``, a patch and a logical
                point near each point's preimage (a previous location:
                ``BlockCellLocator.locate_from``).

        Returns:
            The :class:`PreparedPoints`.

        Raises:
            ValueError: If ``derivatives`` is not 0, 1 or 2.
        """
        if derivatives not in (0, 1, 2):
            raise ValueError(f"derivatives must be 0, 1 or 2, got {derivatives!r}")
        pieces = self.pieces
        container = len(pieces.spaces) > 1
        hinted = hint_cells is not None and (pieces.unstructured or container)
        key = f"prepare{derivatives}{'h' if hinted else ''}"

        def build():
            def body(points, hint):
                self.traces[key] += 1
                return pieces.prepare(points, derivatives, hint)

            return scimba.jit(body)

        if not hinted:
            hint = None
        elif container:
            patches, logical = hint_cells
            hint = (scimba.xp.asarray(patches).astype(scimba.xp.int32), logical)
        else:
            hint = scimba.xp.asarray(hint_cells, dtype=scimba.xp.int32)
        return self._program(key, build)(scimba.xp.asarray(points), hint)

    def evaluate(
        self, x: Any, theta: Any = None, derivatives: int = 0, hint_cells: Any = None
    ) -> Any:
        """The interpolant at points (prepared or not), for one or a batch of weights.

        Args:
            x: A :class:`PreparedPoints`, or ``(n, d)`` points (located and
                evaluated in the same compiled program).
            theta: ``(n_weights, k)`` or ``(batch, n_weights, k)``; the
                space's weights if None.
            derivatives: 0: values; 1: ``(values, gradients)``; 2: ``(values,
                gradients, hessians)``. At most what ``x`` was prepared with.
            hint_cells: Starting cells, for unprepared points (see :meth:`prepare`).

        Returns:
            ``(..., n, k)`` values, then ``(..., n, k, d)`` and ``(..., n, k, d, d)``.
        """
        theta = self.weights if theta is None else scimba.xp.asarray(theta)
        operator = self.operator
        if isinstance(x, PreparedPoints):
            key = f"evaluate{derivatives}"

            def build():
                def body(operator, prepared, theta):
                    self.traces[key] += 1
                    return _contract(prepared, _extract(operator, theta), derivatives)

                return scimba.jit(body)

            return self._program(key, build)(operator, x, theta)

        # the prepare program, then the contraction: the location compiles once
        prepared = self.prepare(x, derivatives, hint_cells)
        return self.evaluate(prepared, theta, derivatives)

    # -- projection of samples --

    def sample_projection(
        self,
        points: Any,
        values: Any,
        weights: Any = None,
        mass: str = "samples",
        regularisation: float = 0.0,
        hint: Any = None,
    ) -> NDARRAY_TYPE:
        """The glued DOFs of the L2 projection of ``sum_p w_p g_p delta_{z_p}``.

        On the glued space: the unknowns are its DOFs ``g``, the patches'
        coefficients ``c = E g``. With ``Phi`` the functions at a point set
        (:meth:`prepare`) and ``W`` its weights, ``E^T Phi^T W Phi E g = E^T
        Phi^T W y``, solved by CG matrix-free (gather, weight, scatter-add),
        Jacobi-preconditioned; the mass is that of the samples
        (``mass="samples"``, the discrete weighted least squares) or of the
        block mesh's quadrature (``"space"``), started from the space's own
        weights (a remap moves the field little). The DOFs are returned as they
        are (:meth:`with_weights` stores them): no interpolation, whichever
        ``A``. For a container, where ``VariablesFE.sample_projector`` (one
        patch) does not apply.

        Args:
            points: ``(n, d)`` sample points.
            values: ``(n, k)`` values ``g_p``.
            weights: ``(n,)`` or ``(n, 1)`` weights ``w_p``; ones if None.
            mass: ``"samples"`` or ``"space"``.
            regularisation: ``eps`` of ``M_samples + eps M_space``.
            hint: ``(patches, logical)`` near each sample's preimage (a
                previous location), see :meth:`prepare`.

        Returns:
            ``(n_weights, k)``.

        Raises:
            ValueError: For an unknown ``mass``, or a glued DOF that no sample
                sees (concrete points, no regularisation).
        """
        from scimba_jax.linear_approximation.solvers.krylov import cg_lax
        from scimba_jax.linear_approximation.variables.mass import CONSISTENT_RTOL
        from scimba_jax.linear_approximation.variables.samples import (
            check_sample_mass,
            weighted_values,
        )

        if mass not in ("samples", "space"):
            raise ValueError(f"mass must be 'samples' or 'space', got {mass!r}")
        glue, n_glued, n_c = self.glue, self.n_glued, self.pieces.n_coefficients
        samples = self.prepare(points, hint_cells=hint)
        located = samples.ok.astype(values.dtype)
        w = located if weights is None else scimba.xp.reshape(weights, (-1,)) * located
        y = weighted_values(values, w)

        def phi_t(prepared: PreparedPoints, r: Any) -> Any:
            # Phi^T r, (n, k) -> (n_c, k)
            rows = prepared.values[:, :, None] * r[:, None, :]
            out = scimba.xp.zeros((n_c, r.shape[-1]), dtype=r.dtype)
            return scimba.at(out)[prepared.rows.reshape(-1)].add(
                rows.reshape(-1, r.shape[-1])
            )

        def e_t(r: Any) -> Any:
            # E^T r, (n_c, k) -> (n_glued, k)
            rows = glue.vals[:, :, None] * r[:, None, :]
            out = scimba.xp.zeros((n_glued, r.shape[-1]), dtype=r.dtype)
            return scimba.at(out)[glue.cols.reshape(-1)].add(
                rows.reshape(-1, r.shape[-1])
            )

        def gram(prepared: PreparedPoints, w_m: Any) -> tuple[Callable, Any]:
            def matvec(g):
                at_points = _contract(prepared, glue(g), 0)
                return e_t(phi_t(prepared, w_m[:, None] * at_points))

            # Jacobi: sum_i E_ij^2 sum_p w_p phi_i(z_p)^2, the cross terms
            # of a glued DOF's several raw rows left out
            raw = scimba.at(scimba.xp.zeros((n_c,), dtype=w_m.dtype))[
                prepared.rows.reshape(-1)
            ].add((w_m[:, None] * prepared.values**2).reshape(-1))
            diag = scimba.at(scimba.xp.zeros((n_glued,), dtype=w_m.dtype))[
                glue.cols.reshape(-1)
            ].add((glue.vals**2 * raw[:, None]).reshape(-1))
            return matvec, diag

        if mass == "space" or regularisation > 0.0:
            w_q, x_q = self.pieces.block_mesh.evaluate_mesh_weights_points()
            quadrature = self.prepare(scimba.xp.reshape(x_q, (-1, self.pieces.dim)))
            space_matvec, space_diag = gram(quadrature, scimba.xp.reshape(w_q, (-1,)))
        if mass == "space":
            matvec, diag = space_matvec, space_diag
        else:
            matvec, diag = gram(samples, w)
            # samples each glued DOF sees: through |E| and |Phi| (C^1 gluing
            # has negative entries)
            hits = (w > 0).astype(w.dtype)[:, None] * abs(samples.values)
            raw = scimba.at(scimba.xp.zeros((n_c,), dtype=w.dtype))[
                samples.rows.reshape(-1)
            ].add((hits > 0).astype(w.dtype).reshape(-1))
            seen = scimba.at(scimba.xp.zeros((n_glued,), dtype=w.dtype))[
                glue.cols.reshape(-1)
            ].add(((abs(glue.vals) > 0) * raw[:, None]).reshape(-1))
            check_sample_mass(seen, 1, "DOF", regularisation)
            if regularisation > 0.0:
                matvec_s, diag_s = matvec, diag
                matvec = lambda g: matvec_s(g) + regularisation * space_matvec(g)  # noqa: E731
                diag = diag_s + regularisation * space_diag
        rhs = e_t(phi_t(samples, y))
        inverse = 1.0 / scimba.xp.where(diag > 0, diag, 1.0)
        rtol = max(CONSISTENT_RTOL, 100.0 * float(scimba.xp.finfo(rhs.dtype).eps))

        def one(b, start):
            x, _, _ = cg_lax(
                lambda v: matvec(v[:, None])[:, 0],
                b,
                tol=rtol * scimba.xp.linalg.norm(b),
                precond=lambda r: inverse * r,
                max_iter=4 * int(n_glued),
                x0=start,
            )
            return x

        # from the space's own DOFs: a remap's field is close to the last one
        start = scimba.xp.reshape(self.weights, rhs.shape).astype(rhs.dtype)
        return scimba.vmap(one, in_axes=1, out_axes=1)(rhs, start)


# ── The three spaces ───────────────────────────────────────────────────────


class LagrangeInterpolationSpace(AbstractApproximationInterpolationSpace):
    """Nodal Lagrange interpolation: the weights are the values at the nodes.

    ``A = I``: on a container the weights are the global nodal values
    (``c = E theta``, ``E`` a permutation), the interpolation points the
    global nodes. Exact on ``Q_q`` in the cell's reference coordinates.
    """


class HermiteBezierInterpolationSpace(AbstractApproximationInterpolationSpace):
    """Hermite-Bezier interpolation: the weights are the space's vertex DOFs.

    ``A = I``. One mesh: the weight of global DOF ``v (n + 1)^d + q`` is
    the derivative ``d^q u`` at vertex ``v`` (physical axes in the
    ``"physical"`` frame, ``d^q (u o F) / dY^q`` along the logical axes in
    the ``"parametric"`` one). A container: the global DOFs of ``E`` (the
    vertex frames), read from the patches' jets by the left inverse.
    :attr:`points` repeats each vertex once per DOF it carries.
    """

    def values_of(self, f: Callable) -> NDARRAY_TYPE:
        """The HB DOFs of ``f`` (its vertex jets, forward-mode autodiff).

        ``A = I``: the data are the DOFs (:meth:`weights_of` too).

        Args:
            f: ``f(x) -> (nb_variables,)`` at one point.

        Returns:
            ``(n_weights, nb_variables)``.
        """
        from scimba_jax.linear_approximation.basis.hermite_bezier import (
            hermite_bezier_interpolation,
        )

        def jets(v):
            # a tensor HB space reads its vertices' jets; a cell list (vertex
            # frames, `hermite_bezier_cells`) its representative corners'
            dof_map = v._dof_map
            if hasattr(dof_map, "interpolate"):
                return hermite_bezier_interpolation(v, f)
            return dof_map.interpolant(f)

        local = scimba.xp.concatenate(
            [
                scimba.xp.reshape(jets(v), (v.n_nodes_total, -1))
                for v in self.pieces.spaces
            ]
        )
        return local if self._left is None else self._left(local)

    def _data_operator(self, e: Any, left: Any) -> tuple[Any, np.ndarray]:
        self._left = (
            None if len(self.pieces.spaces) == 1 else _SparseOperator(*_ell(left))
        )
        return super()._data_operator(e, left)


class BSplineInterpolationSpace(AbstractApproximationInterpolationSpace):
    """B-spline interpolation from the values at the Greville points.

    One tensor patch: ``coefficients="quasi_interpolant"`` (default), the
    local quasi-interpolant of :func:`bspline_interpolation_1d` in each
    direction (``A = A_1 x ... x A_d``, ``(p + 1)^d`` entries per row,
    exact on ``Q_p`` in logical coordinates); ``"collocation"``, the
    Greville interpolant (``A = G_1^-1 x ... x G_d^-1``, applied axis by
    axis). The weights are the spline coefficients (the glued DOFs of a
    container), ``A`` applied once when data come in. A container: the data
    are the values at the patches' Greville points, merged where patches
    share them (interfaces, a collapsed pole); each patch's
    quasi-interpolant gives local coefficients, the left inverse ``L`` of
    ``E`` reads the glued DOFs off them and ``E`` gives the patches'
    coefficients back at an evaluation: ``A = L Q G``
    (``Q`` the patches' quasi-interpolants, ``G`` the gather of the merged
    points). ``"collocation"`` on a container: each patch's Greville
    interpolant (its 1D factorisations), then ``L`` and ``E``, ``A = L C G``:
    exact on the glued space, since each patch reproduces its splines and
    ``L E = I``; patch-local solves, no global system (a C^1 space has fewer
    DOFs than Greville points, so a global square collocation is not posed).

    ``periodic=(axis, ...)`` (one tensor patch, ``"collocation"``, maximal
    smoothness, a map affine along the axis): along those logical axes the
    periodic spline interpolant of :func:`bspline_interpolation_1d` (the
    ``n`` periodic Greville points, ``E (B E)^{-1}``), the other axes as
    before; applied axis by axis like the collocation (``_PatchwiseOperator``
    with rectangular factors). The field is a periodic spline along the axis
    (values and ``p - 1`` derivatives equal at the two ends). The classic
    semi-Lagrangian spline interpolation (Cheng-Knorr, Sonnendrucker et al.).

    Args:
        *args: As :class:`AbstractApproximationInterpolationSpace`.
        coefficients: ``"quasi_interpolant"`` or ``"collocation"``.
        merge_tol: Relative distance under which two Greville points are one.
        periodic: The periodic logical axes.
        **kwargs: As :class:`AbstractApproximationInterpolationSpace`.

    Raises:
        ValueError: For an unknown ``coefficients``, or periodic axes that
            are not a collocation on one patch.
    """

    def __init__(
        self,
        *args: Any,
        coefficients: str = "quasi_interpolant",
        merge_tol: float = 1e-9,
        periodic: Sequence[int] = (),
        **kwargs: Any,
    ):
        if coefficients not in ("quasi_interpolant", "collocation"):
            raise ValueError(
                "coefficients must be 'quasi_interpolant' or 'collocation', got "
                f"{coefficients!r}"
            )
        self.kind = coefficients
        self.merge_tol = float(merge_tol)
        self.periodic = tuple(int(a) for a in periodic)
        if self.periodic and coefficients != "collocation":
            raise ValueError("a periodic axis needs coefficients='collocation'")
        super().__init__(*args, **kwargs)

    def _data_operator(self, e: Any, left: Any) -> tuple[Any, np.ndarray]:
        pieces = self.pieces
        single = len(pieces.spaces) == 1
        factors = []
        for v in pieces.spaces:
            dof_map = v._dof_map
            n_cells = [int(n) for n in np.atleast_1d(v.mesh.n_cells)]
            factors.append(
                [
                    bspline_interpolation_1d(
                        n, dof_map.order, dof_map.regularity, self.kind
                    )[1]
                    for n in n_cells
                ]
            )
        if self.periodic:
            return self._periodic_operator(e, left)
        points = self._dof_positions  # the Greville points, mapped (BSplineDofMap)
        index = np.arange(len(points))
        if not single:
            scale = float(np.ptp(points, axis=0).max())
            points, index = merge_points(points, self.merge_tol * scale)
        if self.kind == "collocation":
            # dense per patch: the 1D inverses applied axis by axis, then E L
            buckets: dict = collections.defaultdict(list)
            for p, fs in enumerate(factors):
                buckets[tuple(f.shape[0] for f in fs)].append(p)
            offsets = pieces.offsets
            groups = []
            for members in buckets.values():
                rows = np.stack(
                    [np.arange(offsets[p], offsets[p + 1]) for p in members]
                )
                groups.append(
                    (
                        index[rows],
                        [
                            np.stack([factors[p][a] for p in members])
                            for a in range(pieces.dim)
                        ],
                        rows,
                    )
                )
            glue = None if single else _SparseOperator(*_ell(left))
            return _PatchwiseOperator(groups, pieces.n_coefficients, glue), points
        blocks = [kron_all(ops) for ops in factors]
        gather = sp.csr_matrix(
            (np.ones(len(index)), (np.arange(len(index)), index)),
            shape=(len(index), len(points)),
        )
        matrix = left @ (sp.block_diag(blocks, format="csr") @ gather)
        matrix = sp.csr_matrix(matrix)
        matrix.data[np.abs(matrix.data) < 1e-14 * np.abs(matrix.data).max()] = 0.0
        return _SparseOperator(*_ell(matrix)), points

    def _periodic_operator(self, e: Any, left: Any) -> tuple[Any, np.ndarray]:
        """``(A, points)`` with periodic axes: 1D factors, rectangular where periodic.

        The DOFs are the patch's raw coefficients (``E (B E)^{-1}`` already
        applied along the periodic axes: periodic when set from data).

        Args:
            e: The extraction (identity on one patch).
            left: Its left inverse.

        Returns:
            The operator data -> DOFs and the data points.

        Raises:
            ValueError: On a container.
        """
        from scimba_jax.mapping.mapping import mapped_points
        from scimba_jax.utils.padded_batch import concrete_eval

        pieces = self.pieces
        if len(pieces.spaces) != 1:
            raise ValueError("periodic axes are written for one tensor patch")
        v = pieces.spaces[0]
        dof_map = v._dof_map
        logical, factors = [], []
        for axis, n in enumerate(int(n) for n in np.atleast_1d(v.mesh.n_cells)):
            pts, a = bspline_interpolation_1d(
                n,
                dof_map.order,
                dof_map.regularity,
                "collocation",
                axis in self.periodic,
            )
            logical.append(pts)
            factors.append(a)
        grid = np.stack(np.meshgrid(*logical, indexing="ij"), axis=-1)
        grid = grid.reshape(-1, len(logical))
        with concrete_eval():
            points = np.array(mapped_points(v.mesh.mapping, scimba.xp.asarray(grid)))
        n_raw = int(np.prod([f.shape[0] for f in factors]))
        groups = [
            (
                np.arange(len(grid))[None],
                [f[None] for f in factors],
                np.arange(n_raw)[None],
            )
        ]
        return _PatchwiseOperator(groups, pieces.n_coefficients), points
