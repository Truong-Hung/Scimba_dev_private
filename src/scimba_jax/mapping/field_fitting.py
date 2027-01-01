"""Least-squares fitting of a geometry (or any vector field) in a field space.

``fit_field`` finds the global DOFs ``g`` (and optionally some entries of the
extraction ``E``, the scaling factors beta of an isoparametric HB mesh) that
bring ``x_h = B E g`` closest to target points: ``B`` the local spaces'
basis at the points' reference coordinates, patch by patch. Linear least
squares when only ``g`` (or only factors in front of fixed DOFs) is
unknown; Gauss-Newton (``scipy.optimize.least_squares``) when factors and
the DOFs they multiply are both unknown. Setup code, numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

__all__ = ["FitResult", "fit_field"]


@dataclass
class FitResult:
    """A fitted field.

    Attributes:
        global_dofs: ``(N, D)``, unit DOFs normalised.
        coefficients: One ``(n_p, D)`` local coefficient array per patch.
        matrix: ``E`` as fitted (scipy CSR, ``(sum n_p, N)``).
        entries: The fitted entries' values, ``None`` if none were fitted.
        max_residual: Largest ``|x_h - target|`` at the data points.
        rms_residual: Root mean square of ``|x_h - target|``.
        n_iterations: Function evaluations of the nonlinear solve (0: linear).
    """

    global_dofs: np.ndarray
    coefficients: list
    matrix: Any
    entries: np.ndarray | None
    max_residual: float
    rms_residual: float
    n_iterations: int


def _as_list(value: Any, n: int) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * n if n > 1 else [value]


def fit_field(
    spaces: Any,
    params: Any,
    targets: Any,
    extraction: Any = None,
    fixed: Any = None,
    fit_entries: Any = None,
    unit: Sequence[int] = (),
    data_weights: Any = None,
    max_nfev: int = 200,
) -> FitResult:
    """Fit a field ``x_h = B E g`` to target points.

    Args:
        spaces: A ``FieldSpace``, or one per patch.
        params: ``(m_p, d)`` reference coordinates of the data, one array per
            patch (a ``(m, 1)`` or ``(m,)`` array for a curve).
        targets: ``(m_p, D)`` data, one array per patch.
        extraction: ``E`` (an ``ExtractionOperator`` or a scipy/dense
            ``(sum n_p, N)`` matrix); ``None``: the identity (each patch's
            coefficients are free).
        fixed: ``(indices, values)``: global DOFs held at ``values (k, D)``.
        fit_entries: ``(n_w, 2)`` ``(flat local row, global column)`` of
            entries of ``E`` to fit (initial values: those of ``E``).
        unit: Free global DOFs kept of unit norm (directions of a frame),
            parametrised as ``v / |v|``.
        data_weights: Per patch ``(m_p,)`` weights of the data (ones).
        max_nfev: Function evaluations of the nonlinear solve.

    Returns:
        The :class:`FitResult`.

    Raises:
        ValueError: If the shapes disagree, a fitted entry is not in ``E``,
            or the linear system is rank deficient.
    """
    import scipy.sparse as sp
    from scipy.optimize import least_squares

    spaces = spaces if isinstance(spaces, (list, tuple)) else [spaces]
    n_patches = len(spaces)
    params = _as_list(params, n_patches)
    targets = _as_list(targets, n_patches)
    if not len(params) == len(targets) == n_patches:
        raise ValueError("one data set (params, targets) per patch.")
    blocks, data, weights = [], [], []
    for p, space in enumerate(spaces):
        y = np.asarray(params[p], dtype=float).reshape(-1, space.dim)
        blocks.append(space.basis_matrix(y))
        data.append(np.asarray(targets[p], dtype=float).reshape(y.shape[0], -1))
        w = (
            np.ones(y.shape[0])
            if data_weights is None
            else np.asarray(_as_list(data_weights, n_patches)[p], dtype=float)
        )
        weights.append(np.sqrt(w))
    basis = sp.block_diag(blocks).tocsr()
    target = np.concatenate(data)
    root_w = np.concatenate(weights)
    dim_out = target.shape[1]
    n_local = basis.shape[1]
    if extraction is None:
        e_mat = sp.identity(n_local, format="csr")
    elif hasattr(extraction, "matrix"):
        e_mat = extraction.matrix()
    else:
        e_mat = sp.csr_matrix(extraction)
    if e_mat.shape[0] != n_local:
        raise ValueError(
            f"E has {e_mat.shape[0]} rows for {n_local} local coefficients."
        )
    n_global = e_mat.shape[1]
    e_coo = e_mat.tocoo()
    rows, cols, vals = e_coo.row.copy(), e_coo.col.copy(), e_coo.data.copy()

    fixed_idx = np.zeros(0, dtype=np.int64)
    fixed_val = np.zeros((0, dim_out))
    if fixed is not None:
        fixed_idx = np.asarray(fixed[0], dtype=np.int64).reshape(-1)
        fixed_val = np.asarray(fixed[1], dtype=float).reshape(len(fixed_idx), dim_out)
    free = np.setdiff1d(np.arange(n_global), fixed_idx)
    unit = np.asarray(unit, dtype=np.int64)
    if np.isin(unit, fixed_idx).any():
        raise ValueError("a unit DOF is fixed: give it as a fixed unit vector.")

    slots = np.zeros(0, dtype=np.int64)
    if fit_entries is not None:
        lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
        fit_entries = np.asarray(fit_entries, dtype=np.int64).reshape(-1, 2)
        missing = [tuple(e) for e in fit_entries if tuple(e) not in lookup]
        if missing:
            raise ValueError(f"fitted entries not in E: {missing[:3]}...")
        slots = np.array(
            [lookup[(int(r), int(c))] for r, c in fit_entries], dtype=np.int64
        )

    a_w = basis.multiply(root_w[:, None]).tocsr()  # weighted B
    b_w = target * root_w[:, None]

    def assemble(entry_values: np.ndarray, g: np.ndarray) -> tuple:
        """Residual and Jacobian blocks at (entries, g)."""
        v = vals.copy()
        v[slots] = entry_values
        e_now = sp.coo_matrix((v, (rows, cols)), shape=e_mat.shape).tocsr()
        be = (a_w @ e_now).toarray()  # (m, N)
        residual = be @ g - b_w
        return be, residual

    pos = np.full(n_global, -1, dtype=np.int64)
    pos[free] = np.arange(len(free))
    unit_mask = np.isin(free, unit)

    def unpack(z: np.ndarray) -> tuple:
        entry_values = z[: len(slots)]
        raw = z[len(slots) :].reshape(len(free), dim_out)
        g = np.zeros((n_global, dim_out))
        g[fixed_idx] = fixed_val
        norms = np.linalg.norm(raw[unit_mask], axis=1, keepdims=True)
        values = raw.copy()
        values[unit_mask] = raw[unit_mask] / np.maximum(norms, 1e-300)
        g[free] = values
        return entry_values, g, raw

    def jacobian(entry_values, g, raw, be):
        m = be.shape[0]
        jac = np.zeros((m * dim_out, len(slots) + len(free) * dim_out))
        if len(slots):
            col_basis = a_w[:, rows[slots]].toarray()  # (m, n_w)
            # d r[:, c] / d w_s = B[:, row_s] * g[col_s, c]
            d = col_basis[:, :, None] * g[cols[slots]][None, :, :]  # (m, n_w, D)
            jac[:, : len(slots)] = np.transpose(d, (0, 2, 1)).reshape(m * dim_out, -1)
        for c in range(dim_out):
            # d r[:, c] / d g[j, c] = (B E)[:, j]
            jac[c::dim_out, len(slots) + c :: dim_out] = be[:, free]
        if unit_mask.any():
            for i in np.where(unit_mask)[0]:
                v = raw[i]
                nv = np.linalg.norm(v)
                chain = (np.eye(dim_out) - np.outer(v, v) / nv**2) / nv
                cols_i = len(slots) + i * dim_out + np.arange(dim_out)
                jac[:, cols_i] = jac[:, cols_i] @ chain
        return jac

    def residual_fn(z):
        entry_values, g, _ = unpack(z)
        _, residual = assemble(entry_values, g)
        return residual.reshape(-1)

    def jac_fn(z):
        entry_values, g, raw = unpack(z)
        be, _ = assemble(entry_values, g)
        return jacobian(entry_values, g, raw, be)

    # Linear when no fitted factor multiplies a free DOF and nothing is unit.
    coupled = len(slots) and np.isin(cols[slots], free).any()
    nonlinear = bool(coupled) or bool(unit_mask.any())
    z0_entries = vals[slots].copy()
    n_iter = 0
    if not nonlinear:
        g0 = np.zeros((n_global, dim_out))
        g0[fixed_idx] = fixed_val
        be, res0 = assemble(z0_entries, g0)
        jac = jacobian(z0_entries, g0, g0[free], be)
        # The residual is affine in z: r(z) = r(z0) + J (z - z0).
        z0 = np.concatenate([z0_entries, np.zeros(len(free) * dim_out)])
        rank = np.linalg.matrix_rank(jac)
        if rank < jac.shape[1]:
            raise ValueError(
                f"the fit is rank deficient ({rank} < {jac.shape[1]} unknowns): "
                "too few data for the space, or factors that only appear in "
                "front of zero DOFs."
            )
        step = np.linalg.lstsq(jac, -res0.reshape(-1), rcond=None)[0]
        z = z0 + step
    else:
        # Initial guess: the given entries, and the linear fit of the free
        # DOFs at those entries (unit DOFs start from that fit, normalised).
        g0 = np.zeros((n_global, dim_out))
        g0[fixed_idx] = fixed_val
        be, res0 = assemble(z0_entries, g0)
        sol = np.linalg.lstsq(be[:, free], -res0, rcond=None)[0]
        z0 = np.concatenate([z0_entries, sol.reshape(-1)])
        out = least_squares(residual_fn, z0, jac=jac_fn, method="lm", max_nfev=max_nfev)
        z = out.x
        n_iter = int(out.nfev)
    entry_values, g, _ = unpack(z)
    v = vals.copy()
    v[slots] = entry_values
    e_fit = sp.coo_matrix((v, (rows, cols)), shape=e_mat.shape).tocsr()
    local = e_fit @ g
    offsets = np.concatenate([[0], np.cumsum([b.shape[1] for b in blocks])])
    coefficients = [local[offsets[p] : offsets[p + 1]] for p in range(n_patches)]
    misfit = np.linalg.norm(basis @ local - target, axis=1)
    return FitResult(
        global_dofs=g,
        coefficients=coefficients,
        matrix=e_fit,
        entries=entry_values if len(slots) else None,
        max_residual=float(misfit.max()),
        rms_residual=float(np.sqrt(np.mean(misfit**2))),
        n_iterations=n_iter,
    )
