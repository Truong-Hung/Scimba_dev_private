"""Discrete derivatives between the spaces of a de Rham complex.

2-D complexes: ``H^1 --grad--> H(curl) --curl--> L^2`` and
``H^1 --rot--> H(div) --div--> L^2``, with ``rot phi = (d_y phi, -d_x phi)``.
3-D complex: ``H^1 --grad--> H(curl) --curl--> H(div) --div--> L^2``
(Lagrange ``Q_{k+1}``, Nedelec ``N_k``, Raviart-Thomas ``RT_k``, broken
``DQ_k``). The matrix of a derivative lets a smoother relax in the potential
space (Hiptmair). :func:`discrete_derivative` fits one dense matrix on the
whole mesh (the oracle); :func:`local_discrete_derivative` fits one small
matrix per cell and keeps the nonzero entries (:class:`SparseIncidence`).
:func:`discrete_gradient` and :func:`local_discrete_gradient` are the same
functions restricted to a vector target, returning whether the H(div) complex
was used.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import scipy.sparse

import scimba
from scimba_jax.linear_approximation.basis.general_bases import basis_values
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.tensor_product import kron_all


def sample_points_per_cell(mesh: Any, per_direction: int = 3) -> scimba.xp.ndarray:
    """Regular sampling points in every cell.

    Args:
        mesh: The mesh.
        per_direction: Points per direction and per cell.

    Returns:
        ``(n_cells * per_direction**dim, dim)`` in physical coordinates.
    """
    dim = int(mesh.dim)
    axis = (np.arange(per_direction) + 0.5) / per_direction
    grid = np.stack(
        [g.reshape(-1) for g in np.meshgrid(*([axis] * dim), indexing="ij")], axis=-1
    )
    rule = (scimba.xp.asarray(grid), scimba.xp.ones(grid.shape[0]) / grid.shape[0])
    _, points = scimba.vmap(lambda k: mesh._local_weights_points(k, rule))(
        scimba.xp.arange(mesh.n_cells_total)
    )
    return points.reshape(-1, dim)


def _vector_columns(space: Any, points: scimba.xp.ndarray) -> np.ndarray:
    """``(n_points * dim, n_dofs)``: one column per vector basis function."""
    n_dofs = int(scimba.xp.size(space.dofsl))
    canonical = scimba.xp.eye(n_dofs).reshape(n_dofs, *space.dofsl.shape)
    values = scimba.vmap(
        lambda dofs: scimba.vmap(lambda p: space.local_evaluate_pure(space, dofs, p))(
            points
        )
    )(canonical)
    return np.asarray(values).reshape(n_dofs, -1).T


def _potential_columns(
    space: Any, points: scimba.xp.ndarray, rotate: bool
) -> np.ndarray:
    """The gradient (or its quarter turn) of each nodal basis function, by autodiff."""
    n_dofs = int(scimba.xp.size(space.dofsl))
    canonical = scimba.xp.eye(n_dofs).reshape(n_dofs, *space.dofsl.shape)

    def one(dofs):
        gradient = scimba.vmap(
            scimba.jacfwd(lambda p: space.local_evaluate_pure(space, dofs, p)[0])
        )(points)
        if rotate:
            return scimba.xp.stack([gradient[:, 1], -gradient[:, 0]], axis=-1)
        return gradient

    return np.asarray(scimba.vmap(one)(canonical)).reshape(n_dofs, -1).T


def _vector_derivative_columns(
    space: Any, points: scimba.xp.ndarray, operator: str
) -> np.ndarray:
    """``div``, ``curl`` (3-D) or scalar ``curl`` (2-D) of each vector function."""
    n_dofs = int(scimba.xp.size(space.dofsl))
    canonical = scimba.xp.eye(n_dofs).reshape(n_dofs, *space.dofsl.shape)

    def one(dofs):
        jacobian = scimba.vmap(
            scimba.jacfwd(lambda p: space.local_evaluate_pure(space, dofs, p))
        )(points)
        return _derivative_of_jacobian(jacobian, operator)

    return np.asarray(scimba.vmap(one)(canonical)).reshape(n_dofs, -1).T


def _derivative_of_jacobian(
    jacobian: scimba.xp.ndarray, operator: str
) -> scimba.xp.ndarray:
    """``div`` or ``curl`` read off ``J[..., i, j] = d u_i / d x_j``."""
    if operator == "div":
        return scimba.xp.trace(jacobian, axis1=-2, axis2=-1)[..., None]
    if jacobian.shape[-1] == 2:
        return (jacobian[..., 1, 0] - jacobian[..., 0, 1])[..., None]
    return scimba.xp.stack(
        [
            jacobian[..., 2, 1] - jacobian[..., 1, 2],
            jacobian[..., 0, 2] - jacobian[..., 2, 0],
            jacobian[..., 1, 0] - jacobian[..., 0, 1],
        ],
        axis=-1,
    )


def _is_vector_element(space: Any) -> bool:
    """RT and Nedelec declare a ``dof_layout``; spline vectors a ``spline_kind``."""
    basis = space.trial_basis
    return getattr(basis, "dof_layout", None) is not None or getattr(
        basis, "spline_kind", None
    ) in ("hcurl", "hdiv")


def _candidate_operators(source: Any, target: Any) -> tuple[str, ...]:
    """The derivatives that can map ``source`` into ``target``, tried in turn."""
    if source.mesh is not target.mesh:
        raise ValueError(
            "the two spaces must share the SAME mesh object: a discrete "
            "derivative is a topological map between the entities of one mesh, "
            "not an interpolation."
        )
    dim = int(target.mesh.dim)
    if dim not in (2, 3):
        raise ValueError(f"de Rham complexes exist here in 2-D and 3-D, got {dim}.")
    source_vector = _is_vector_element(source)
    target_vector = _is_vector_element(target)
    if not source_vector and target_vector:
        return ("grad", "rot") if dim == 2 else ("grad",)
    if source_vector and target_vector and dim == 3:
        return ("curl",)
    if source_vector and not target_vector:
        return ("div", "curl") if dim == 2 else ("div",)
    raise ValueError(
        f"no derivative of the de Rham complex maps this pair in {dim}-D: the "
        f"source should be a nodal (H^1) or a vector element, the target a vector "
        f"element or a broken scalar space, and a vector-to-vector map exists in "
        f"3-D only (curl)."
    )


def discrete_derivative(
    source: Any, target: Any, tol: float = 1e-9
) -> tuple[np.ndarray, str]:
    """The target DOFs of the derivative of each source basis function, densely.

    Every derivative that can map the pair is fitted (:func:`_candidate_operators`)
    and the one with a zero least-squares residual wins. The oracle of
    :func:`local_discrete_derivative`: it reads the real global basis functions
    (autodiff of the space evaluation, through the DOF tables and their signs).

    Args:
        source: The potential space (Lagrange, or a vector element).
        target: The space the derivative lands in, on the same mesh.
        tol: Relative residual beyond which the result is refused.

    Returns:
        ``(matrix, operator)``: the ``(n_target_dofs, n_source_dofs)`` matrix,
        and ``"grad"``, ``"rot"``, ``"curl"`` or ``"div"``.

    Raises:
        ValueError: If no derivative maps the source into the target (two
            meshes, an incompatible order or element family).
    """
    operators = _candidate_operators(source, target)
    points = sample_points_per_cell(target.mesh)
    target_columns = _vector_columns(target, points)

    best = None
    for operator in operators:
        if operator in ("grad", "rot"):
            columns = _potential_columns(source, points, operator == "rot")
        else:
            columns = _vector_derivative_columns(source, points, operator)
        matrix, *_ = np.linalg.lstsq(target_columns, columns, rcond=None)
        residual = float(np.abs(target_columns @ matrix - columns).max())
        scale = max(float(np.abs(columns).max()), 1.0)
        if best is None or residual / scale < best[0]:
            best = (residual / scale, matrix, operator)

    relative, matrix, operator = best
    if relative > tol:
        raise ValueError(
            f"no de Rham derivative fits these two spaces: the best of "
            f"{operators} leaves a relative residual of {relative:.2e}. The "
            f"property is EXACT when it holds -- measured 2.1e-15 for grad(Q1) in "
            f"Nedelec_0 -- so this is a mismatch of order or of element family, "
            f"not a tolerance to widen."
        )
    return matrix, operator


def discrete_gradient(
    potential_space: Any, vector_space: Any, tol: float = 1e-9
) -> tuple[np.ndarray, bool]:
    """``G``: the vector dofs of the derivative of a potential, densely.

    In 2-D the potential is nodal and both complexes are tried (``grad`` into
    Nedelec, ``rot`` into RT); in 3-D a nodal potential gives ``grad`` into
    Nedelec and a Nedelec potential ``curl`` into RT.

    Args:
        potential_space: The potential: Lagrange, or Nedelec for a 3-D RT target.
        vector_space: The RT or Nédélec space.
        tol: Relative residual beyond which the result is refused.

    Returns:
        ``(matrix, rotate)``: the ``(n_vector_dofs, n_potential_dofs)``
        matrix (entries ``0``, ``±1`` at lowest order), and ``True`` when the
        target is H(div) (``rot`` in 2-D, ``curl`` in 3-D).

    Raises:
        ValueError: If the discrete gradient does not exist (two meshes, an
            incompatible order, or a non-vector target space).
    """
    if not _is_vector_element(vector_space):
        raise ValueError(
            "discrete_gradient needs a vector element (RT or Nedelec) as its "
            "target: a nodal space declares no dof_layout, and there is no "
            "de Rham complex to walk."
        )
    matrix, operator = discrete_derivative(potential_space, vector_space, tol)
    return matrix, operator in ("rot", "curl")


def _spline_flags(kind: str, dim: int) -> list[tuple[bool, ...]]:
    """Per component, per axis: is the factor reduced (degree ``p - 1``)?"""
    if kind == "h1":
        return [(False,) * dim]
    if kind == "l2":
        return [(True,) * dim]
    if kind == "hcurl":
        return [tuple(d == c for d in range(dim)) for c in range(dim)]
    if kind == "hdiv":
        return [tuple(d != c for d in range(dim)) for c in range(dim)]
    raise ValueError(f"unknown spline kind {kind!r}: h1, hcurl, hdiv or l2.")


def _spline_terms(source: str, target: str, dim: int):
    """``(operator, [(target comp, source comp, sign, axis)])`` of one derivative."""
    if (source, target) == ("h1", "hcurl"):
        return "grad", [(c, 0, 1.0, c) for c in range(dim)]
    if dim == 2 and (source, target) == ("h1", "hdiv"):
        return "rot", [(0, 0, 1.0, 1), (1, 0, -1.0, 0)]
    if dim == 2 and (source, target) == ("hcurl", "l2"):
        return "curl", [(0, 0, -1.0, 1), (0, 1, 1.0, 0)]
    if dim == 3 and (source, target) == ("hcurl", "hdiv"):
        terms = []
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            terms += [(a, c, 1.0, b), (a, b, -1.0, c)]
        return "curl", terms
    if (source, target) == ("hdiv", "l2"):
        return "div", [(0, c, 1.0, c) for c in range(dim)]
    raise ValueError(
        f"no derivative of the spline de Rham complex maps {source} to {target} "
        f"in {dim}-D."
    )


def spline_derham_incidence(
    source: str, target: str, counts: tuple[int, ...], periodic: dict | None = None
) -> tuple[scipy.sparse.csr_matrix, str]:
    """The analytic derivative of the spline de Rham complex, D-spline basis.

    Kronecker products of the 1D incidence matrices (basis/spline_1d.py) and
    identities, entries ``0, +-1``. It is the matrix, in the DOF numbering of
    ``BSplineDofMap`` and ``BSplineDerhamDofMap`` (components end to end, C-order),
    of the derivative between spaces built with ``normalisation="d"`` (on a
    flat or a curved map: the Piola maps commute with the derivatives; the L2
    member has the sign of ``det J``, so orientation-preserving maps give the
    stated sign). It depends on the knots only through the counts. ``d d = 0``
    holds exactly.

    Args:
        source: ``"h1"``, ``"hcurl"`` or ``"hdiv"``.
        target: ``"hcurl"``, ``"hdiv"`` or ``"l2"``.
        counts: Number of H1 B-splines per axis ``(n_0, ..., n_{dim-1})``.
        periodic: ``{axis: G}``, the square incidence of a periodic axis
            (``PeriodicSplineComplex1D.incidence``: ``n`` functions both sides).

    Returns:
        ``(matrix, operator)``, operator among ``"grad"``, ``"rot"``, ``"curl"``,
        ``"div"``.
    """
    from scimba_jax.splines.projections import incidence_1d

    dim = len(counts)
    operator, terms = _spline_terms(source, target, dim)
    src, tgt = _spline_flags(source, dim), _spline_flags(target, dim)

    periodic = periodic or {}

    def sizes(flags):
        return [
            int(
                np.prod(
                    [
                        n - (r and d not in periodic)
                        for d, (n, r) in enumerate(zip(counts, f))
                    ]
                )
            )
            for f in flags
        ]

    s_sizes, t_sizes = sizes(src), sizes(tgt)
    blocks = []
    for tc, sc, sign, axis in terms:
        factors = []
        for d in range(dim):
            if d == axis:
                assert not src[sc][d] and tgt[tc][d]
                factors.append(periodic.get(d, incidence_1d(counts[d])))
            else:
                assert src[sc][d] == tgt[tc][d]
                n = counts[d] - int(src[sc][d] and d not in periodic)
                factors.append(scipy.sparse.identity(n, format="csr"))
        blocks.append((tc, sc, sign * kron_all(factors)))
    rows = [[None] * len(src) for _ in tgt]
    for tc, sc, block in blocks:
        rows[tc][sc] = block if rows[tc][sc] is None else rows[tc][sc] + block
    return scipy.sparse.bmat(
        [
            [
                rows[i][j]
                if rows[i][j] is not None
                else scipy.sparse.csr_matrix((t_sizes[i], s_sizes[j]))
                for j in range(len(src))
            ]
            for i in range(len(tgt))
        ],
        format="csr",
    ), operator


class SparseIncidence(ScimbaPytree):
    """A sparse ``(n_rows, n_cols)`` matrix acting on node-indexed DOF arrays.

    ``x`` may be flat or ``(n_cols, n_fields)``: the matrix acts on the node
    index and repeats over the fields (the fields of one space share their
    discrete gradient).

    Args:
        values: The nonzero entries.
        rows: Their rows (numpy).
        cols: Their columns (numpy).
        shape: ``(n_rows, n_cols)``.
    """

    values: Any = None

    def __init__(self, values: Any, rows: np.ndarray, cols: np.ndarray, shape: tuple):
        self.values = scimba.xp.asarray(values)
        self.rows = np.asarray(rows)
        self.cols = np.asarray(cols)
        self.shape = (int(shape[0]), int(shape[1]))

    def _apply(
        self,
        x: scimba.xp.ndarray,
        take: np.ndarray,
        put: np.ndarray,
        n_in: int,
        n_out: int,
    ):
        flat = x.ndim == 1
        x = x.reshape(n_in, -1)
        out = scimba.ops.segment_sum(
            self.values[:, None] * x[take], put, num_segments=n_out
        )
        return out.reshape(-1) if flat else out

    def __matmul__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``G x``.

        Args:
            x: ``(n_cols,)``, ``(n_cols * n_fields,)`` or ``(n_cols, n_fields)``.

        Returns:
            ``G x``, flat if ``x`` was.
        """
        return self._apply(x, self.cols, self.rows, *self.shape[::-1])

    def rmatvec(self, r: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``G^T r``.

        Args:
            r: ``(n_rows,)``, ``(n_rows * n_fields,)`` or ``(n_rows, n_fields)``.

        Returns:
            ``G^T r``, flat if ``r`` was.
        """
        return self._apply(r, self.rows, self.cols, *self.shape)

    def without_columns_touching(self, rows: np.ndarray) -> "SparseIncidence":
        """The same matrix, minus every column with an entry in ``rows``.

        Hiptmair's potential must obey the field's strong condition: a nodal
        function whose gradient reaches a constrained edge is dropped whole.

        Args:
            rows: Constrained row (node) indices.

        Returns:
            A :class:`SparseIncidence` of the same shape.
        """
        touching = np.unique(self.cols[np.isin(self.rows, np.asarray(rows))])
        keep = ~np.isin(self.cols, touching)
        return SparseIncidence(
            np.asarray(self.values)[keep], self.rows[keep], self.cols[keep], self.shape
        )

    def todense(self) -> np.ndarray:
        """The dense matrix (tests and small problems).

        Returns:
            ``(n_rows, n_cols)``.
        """
        dense = np.zeros(self.shape)
        np.add.at(dense, (self.rows, self.cols), np.asarray(self.values))
        return dense


def _values_at(
    basis: Any, cell: Any, x: scimba.xp.ndarray, unit: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """The shape functions at ``x``, read at its unit-cell point when the basis can."""
    known = unit if getattr(basis, "local_basis_by_logical", None) is not None else None
    return basis_values(basis, cell, x, known)


def overdetermined_per_direction(
    nb_basis: int, dim: int, components: int | None = None
) -> int:
    """Points per direction making a per-cell fit twice overdetermined.

    ``per_direction**dim`` points give ``dim`` equations each; a fit with fewer
    equations than unknowns has a zero residual by construction and a wrong
    answer (Nedelec_3 has 40 functions per cell, 4 x 4 points 32 equations).

    Args:
        nb_basis: Unknowns of the fit (functions per cell).
        dim: Space dimension (the points are ``per_direction ** dim``).
        components: Equations per point (the target's components); ``dim``
            by default, for a vector basis.

    Returns:
        The smallest count with ``dim * per_direction**dim >= 2 * nb_basis``,
        and at least 4.
    """
    count = 4
    equations = dim if components is None else components
    while equations * count**dim < 2 * nb_basis:
        count += 1
    return count


def _unit_grid(per_direction: int, dim: int) -> np.ndarray:
    """``per_direction**dim`` interior points of the unit cell."""
    axis = (np.arange(per_direction) + 0.5) / per_direction
    return np.stack(
        [g.reshape(-1) for g in np.meshgrid(*([axis] * dim), indexing="ij")], axis=-1
    )


def _signed(space: Any, cell: Any) -> Any:
    """The cell's DOF signs, or ``None`` for a space without (nodal, broken)."""
    signs = getattr(space, "signs", None)
    return None if signs is None else signs[cell]


@functools.partial(scimba.jit, static_argnums=(3, 4))
def _cell_derivatives(
    source: Any,
    target: Any,
    unit: scimba.xp.ndarray,
    operators: tuple,
    batch_size: int,
) -> tuple:
    """Per cell, ``D_K`` for each operator, and their relative fit residuals."""
    rule = (unit, scimba.xp.full(unit.shape[0], 1.0 / unit.shape[0]))
    nodal_source = not _is_vector_element(source)

    def one(cell):
        _, points = target.mesh._local_weights_points(cell, rule)

        def target_values(x, y):
            return _values_at(target.trial_basis, cell, x, y)[0]

        values = scimba.vmap(target_values)(points, unit)  # (n, k_t, d_t)
        target_signs = _signed(target, cell)
        if target_signs is not None:
            values = values * target_signs[None, :, None]
        values = scimba.xp.transpose(values, (0, 2, 1)).reshape(-1, values.shape[1])

        if nodal_source:

            def potential_gradient(x, y):
                return scimba.jacfwd(
                    lambda z: _values_at(source.trial_basis, cell, z, y)[0][:, 0]
                )(x)

            gradient = scimba.vmap(potential_gradient)(points, unit)  # (n, k_s, dim)
            derived = {"grad": gradient}
            if "rot" in operators:
                derived["rot"] = scimba.xp.stack(
                    [gradient[..., 1], -gradient[..., 0]], axis=-1
                )
        else:

            def source_jacobian(x, y):
                return scimba.jacfwd(
                    lambda z: _values_at(source.trial_basis, cell, z, y)[0]
                )(x)

            # (n, k_s, d_s, dim): d u_i / d x_j of every source function.
            jacobian = scimba.vmap(source_jacobian)(points, unit)
            source_signs = _signed(source, cell)
            if source_signs is not None:
                jacobian = jacobian * source_signs[None, :, None, None]
            derived = {op: _derivative_of_jacobian(jacobian, op) for op in operators}

        inverse = scimba.xp.linalg.pinv(values)
        singular = scimba.xp.linalg.svd(values, compute_uv=False)
        rank_gap = singular[-1] / singular[0]
        out = [rank_gap]
        for operator in operators:
            image = derived[operator]
            image = scimba.xp.transpose(image, (0, 2, 1)).reshape(-1, image.shape[1])
            matrix = inverse @ image
            residual = scimba.xp.abs(values @ matrix - image).max()
            out.append(
                (matrix, residual / scimba.xp.maximum(scimba.xp.abs(image).max(), 1.0))
            )
        return out

    return scimba.lax.map(
        one, scimba.xp.arange(target.mesh.n_cells_total), batch_size=batch_size
    )


def local_discrete_derivative(
    source: Any,
    target: Any,
    per_direction: int | None = None,
    tol: float = 1e-9,
    batch_size: int = 4096,
    operator: str | None = None,
) -> tuple[SparseIncidence, str]:
    """``D`` cell by cell, kept sparse: what :func:`discrete_derivative` gives, densely.

    A cell's target DOFs see the derivative of its own source functions only,
    so ``D_K`` is fitted per cell on the signed bases; an entry shared by the
    cells around an entity is the same in each and is averaged.

    Args:
        source: The potential space (Lagrange, or a vector element), any number
            of fields.
        target: The space the derivative lands in, on the same mesh.
        per_direction: Sampling points per direction and per cell; by default
            enough for a twice overdetermined fit
            (:func:`overdetermined_per_direction`).
        tol: Relative residual beyond which the result is refused.
        batch_size: Cells per batch of the setup.
        operator: The derivative wanted (``"grad"``, ``"rot"``, ``"curl"``,
            ``"div"``); by default the one that fits, which two derivatives may
            do: on rectangles the curl of ``RT_0`` is exactly zero, so it
            "fits" any target, with a zero matrix.

    Returns:
        ``(D, operator)``: the :class:`SparseIncidence`
        ``(n_target_nodes, n_source_nodes)``, and ``"grad"``, ``"rot"``,
        ``"curl"`` or ``"div"``.

    Raises:
        ValueError: If no derivative maps the pair, if the two spaces do not
            share the mesh, if the sampling does not determine the target
            basis, if no candidate fits, or if ``operator`` is not one.
    """
    operators = _candidate_operators(source, target)
    if operator is not None:
        if operator not in operators:
            raise ValueError(
                f"no derivative {operator!r} maps this pair: one of {operators}."
            )
        operators = (operator,)
    dim = int(target.mesh.dim)
    if per_direction is None:
        # equations per point: the target's components (1 for a scalar target
        # such as the L2 member, where `dim` would leave p = 5 underdetermined)
        per_direction = overdetermined_per_direction(
            int(target.trial_basis.nb_basis),
            dim,
            int(getattr(target.trial_basis, "out_dim", dim)),
        )
    unit = scimba.xp.asarray(_unit_grid(per_direction, dim))
    rank_gap, *fits = _cell_derivatives(source, target, unit, operators, batch_size)
    if float(rank_gap.min()) < 1e-10:
        raise ValueError(
            f"the sampling does not determine the target basis on some cell "
            f"(smallest relative singular value {float(rank_gap.min()):.1e}): "
            f"a zero residual would mean nothing. Raise per_direction."
        )
    residuals = [float(residual.max()) for _, residual in fits]
    best = int(np.argmin(residuals))
    matrices, relative = fits[best][0], residuals[best]
    if relative > tol:
        raise ValueError(
            f"no de Rham derivative fits these two spaces: the best of "
            f"{operators} leaves a relative residual of {relative:.2e} on some "
            f"cell. The property is exact when it holds, so this is a mismatch "
            f"of order or of element family (or, for div into a broken space, a "
            f"non-affine cell: div of a Piola-mapped field carries 1/det J)."
        )
    return _assemble_incidence(target, source, matrices), operators[best]


def _assemble_incidence(target: Any, source: Any, matrices: Any) -> SparseIncidence:
    """Glue the per-cell matrices, each share divided by the row's multiplicity."""
    conn_t = np.asarray(target.connectivity)
    conn_s = np.asarray(source.connectivity)
    n_rows = int(target.dofsl.shape[0])
    n_cols = int(source.dofsl.shape[0])
    # A target DOF on a shared entity belongs to the cells around it, which
    # agree: the derivative's moment on an entity reads the source on the
    # closure of that entity only, which every one of those cells holds.
    multiplicity = np.bincount(conn_t.reshape(-1), minlength=n_rows)
    weights = np.asarray(matrices) / multiplicity[conn_t][:, :, None]
    k_t, k_s = conn_t.shape[1], conn_s.shape[1]
    matrix = scipy.sparse.coo_matrix(
        (
            weights.reshape(-1),
            (
                np.repeat(conn_t, k_s, axis=1).reshape(-1),
                np.tile(conn_s, (1, k_t)).reshape(-1),
            ),
        ),
        shape=(n_rows, n_cols),
    ).tocsr()
    matrix.sum_duplicates()
    matrix = matrix.tocoo()
    keep = np.abs(matrix.data) > 1e-10 * max(np.abs(matrix.data).max(), 1.0)
    return SparseIncidence(
        matrix.data[keep], matrix.row[keep], matrix.col[keep], (n_rows, n_cols)
    )


def local_discrete_gradient(
    potential_space: Any,
    vector_space: Any,
    per_direction: int | None = None,
    tol: float = 1e-9,
    batch_size: int = 4096,
) -> tuple[SparseIncidence, bool]:
    """``G`` cell by cell, kept sparse: what :func:`discrete_gradient` gives, densely.

    :func:`local_discrete_derivative` restricted to a vector target: in 2-D
    ``grad`` or ``rot`` of a nodal potential, in 3-D ``grad`` of a nodal one
    (into Nedelec) or ``curl`` of a Nedelec one (into RT).

    Args:
        potential_space: The potential space (Lagrange, or Nedelec for a 3-D
            RT target), same mesh.
        vector_space: The RT or Nédélec space (any number of fields).
        per_direction: Sampling points per direction and per cell; by default
            enough for a twice overdetermined fit
            (:func:`overdetermined_per_direction`).
        tol: Relative residual beyond which the result is refused.
        batch_size: Cells per batch of the setup.

    Returns:
        ``(G, rotate)``: the :class:`SparseIncidence`
        ``(n_vector_nodes, n_potential_dofs)``, and ``True`` when the target is
        H(div) (``rot`` in 2-D, ``curl`` in 3-D).

    Raises:
        ValueError: If the target is not a vector element, if the two spaces do
            not share the mesh, if the sampling does not determine the basis,
            or if neither complex fits.
    """
    if not _is_vector_element(vector_space):
        raise ValueError(
            "local_discrete_gradient needs a vector element (RT or Nedelec) as "
            "its target: a nodal space declares no dof_layout."
        )
    matrix, operator = local_discrete_derivative(
        potential_space, vector_space, per_direction, tol, batch_size
    )
    return matrix, operator in ("rot", "curl")


# -- Block-structured containers ---------------------------------------------


class GluedSpace:
    """A block container's space in its global numbering, for colourings.

    What :func:`~...solvers.smoothers.node_block_inverse` reads of a space:
    ``dofsl`` (zeros, ``(n_global, width)``) and ``connectivity`` (every patch's
    cells, in global DOFs; two DOFs of one cell never share a colour).

    Args:
        table: The container's :class:`~.dof_map.BlockDofTable`.
        spaces: One space per patch, same element.
    """

    def __init__(self, table: Any, spaces: list):
        width = int(spaces[0].dofsl.shape[-1])
        self.table = table
        self.spaces = list(spaces)
        self.dofsl = np.zeros((int(table.n_nodes_total), width))
        self.connectivity = np.concatenate(
            [
                np.asarray(g)[np.asarray(s.connectivity)]
                for g, s in zip(table.patch_to_global, spaces)
            ]
        )


def block_dof_table(block_mesh: Any, spaces: list) -> Any:
    """The C0 numbering of one space per patch: nodal, or signed vector moments.

    Args:
        block_mesh: The block-structured mesh.
        spaces: One space per patch.

    Returns:
        The :class:`~.dof_map.BlockDofTable`.

    Raises:
        ValueError: If a patch's DOF count is not the one the numbering built.
    """
    from scimba_jax.linear_approximation.basis.dof_map import (
        BlockStructuredNodalDofMap,
        BlockStructuredVectorDofMap,
    )

    if _is_vector_element(spaces[0]):
        return BlockStructuredVectorDofMap(block_mesh, spaces).build()
    dim = int(block_mesh.macro.dim)
    orders = [round(s.trial_basis.nb_basis ** (1.0 / dim)) - 1 for s in spaces]
    table = BlockStructuredNodalDofMap(block_mesh, orders, poles=None).build()
    for patch, space in enumerate(spaces):
        if len(table.patch_to_global[patch]) != int(space.n_nodes_total):
            raise ValueError(
                f"patch {patch}: the nodal numbering of order {orders[patch]} does "
                f"not match its space's {int(space.n_nodes_total)} DOFs."
            )
    return table


def block_discrete_derivative(
    block_mesh: Any,
    sources: list,
    targets: list,
    target_table: Any = None,
    per_direction: int | None = None,
    tol: float = 1e-9,
) -> tuple[SparseIncidence, str, GluedSpace]:
    """``D`` on a block container sharing its interface DOFs: per patch, glued.

    Each patch's :func:`local_discrete_derivative` is read through the two
    numberings, signs included (``u_local = s u_global`` on both sides). A target
    DOF shared by several patches gets the same row from each (the derivative's
    moment on an entity reads the source on that entity's closure only), so the
    patches' shares are averaged, as the cells' are inside a patch.

    Args:
        block_mesh: The block-structured mesh.
        sources: The potential space of each patch.
        targets: The space of each patch the derivative lands in.
        target_table: The targets' numbering when the container has it already.
        per_direction: Sampling points per direction and per cell.
        tol: Relative residual beyond which a patch's fit is refused.

    Returns:
        ``(D, operator, source)``: the :class:`SparseIncidence` in the global
        numberings, the operator's name, and the sources as a
        :class:`GluedSpace`.
    """
    source_table = block_dof_table(block_mesh, sources)
    if target_table is None:
        target_table = block_dof_table(block_mesh, targets)
    n_rows, n_cols = int(target_table.n_nodes_total), int(source_table.n_nodes_total)
    rows, cols, values, operator = [], [], [], None
    for patch, (source, target) in enumerate(zip(sources, targets)):
        local, operator = local_discrete_derivative(
            source, target, per_direction=per_direction, tol=tol
        )
        value = np.asarray(local.values)
        for table, index in ((target_table, local.rows), (source_table, local.cols)):
            if table.patch_signs is not None:
                value = value * table.patch_signs[patch][index]
        rows.append(np.asarray(target_table.patch_to_global[patch])[local.rows])
        cols.append(np.asarray(source_table.patch_to_global[patch])[local.cols])
        values.append(value)
    # Patches holding each target DOF (a DOF appears once per patch).
    holders = np.bincount(
        np.concatenate([np.unique(g) for g in target_table.patch_to_global]),
        minlength=n_rows,
    )
    rows_all = np.concatenate(rows)
    matrix = scipy.sparse.coo_matrix(
        (np.concatenate(values) / holders[rows_all], (rows_all, np.concatenate(cols))),
        shape=(n_rows, n_cols),
    ).tocsr()
    matrix.sum_duplicates()
    matrix = matrix.tocoo()
    keep = np.abs(matrix.data) > 1e-10 * max(np.abs(matrix.data).max(), 1.0)
    incidence = SparseIncidence(
        matrix.data[keep], matrix.row[keep], matrix.col[keep], (n_rows, n_cols)
    )
    return incidence, operator, GluedSpace(source_table, sources)
