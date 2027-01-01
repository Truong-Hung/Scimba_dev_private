"""Volume rows of a tensor basis by sum factorisation.

On a product cell ``K = (K_a, K_b)`` with the product rule of the factors'
rules, the field and its gradient at the ``n_qa x n_qb`` points are
``phi_a theta phi_b^T`` and its derivatives (``theta`` the cell's
coefficients as an ``(nb_a, nb_b)`` matrix), and a row of the residual is
``phi_a^T (w N) phi_b`` summed over the test jet: two small matrix products
per factor instead of a dense ``(n_qa n_qb) x (nb_a nb_b)`` table. The weak
form is read point by point, as the fast engine reads it (``_point_flux``).

For a section x Fourier modes space, ``phi_b`` is the DFT matrix of the
modes at the uniform points: this is the pseudo-spectral evaluation of the
phi integrals (notes/fourier_toroidal_plan.md). This module gives the
residual rows. The linearisation is stored by default (``"blocks"``,
:func:`default_linearization`); ``linearization="jvp"`` keeps it matrix-free
(the rows differentiated by JVP, a Krylov solver), the explicit choice when
the ``(nb_a nb_b)^2`` element matrices per cell do not fit in memory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis, _cell_count
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.quad.gauss_quad import ProductQuad
from scimba_jax.physical_models.abstract_weak_form import (
    known_jets,
    record_known_fields,
)

#: Quadrature points per batch of the factorised rows (their intermediates).
POINTS_PER_BATCH = 1 << 20


def applies_to_space(variables: Any) -> bool:
    """Whether a space's volume rows can be sum-factorised.

    A scalar space whose trial and test basis is a ``TensorBasis`` without an
    extra map, on a product mesh whose rule is the product of the factors'
    own rules, without post-processing.

    Args:
        variables: A ``VariablesFE``.

    Returns:
        True when ``factorised_rows`` can compute its volume rows.
    """
    basis = getattr(variables, "trial_basis", None)
    if not isinstance(basis, TensorBasis) or variables.test_basis is not basis:
        return False
    if basis.pullback is not None or getattr(variables, "post_processing", None):
        return False
    if int(variables.dofsl.shape[-1]) != 1:
        return False
    quad = basis.mesh.ref_quad
    quad_a, quad_b = basis.basis_a.mesh.ref_quad, basis.basis_b.mesh.ref_quad
    if isinstance(quad, ProductQuad):
        return quad.quad_a == quad_a and quad.quad_b == quad_b
    return _same_tensor_rule(quad, quad_a, quad_b)


def _same_tensor_rule(quad: Any, quad_a: Any, quad_b: Any) -> bool:
    """Whether a tensorised rule IS the product of the factors' rules."""

    def signature(q: Any) -> tuple | None:
        if isinstance(q, ProductQuad) or not hasattr(q, "rule"):
            return None
        return (q.rule, int(q.order))

    return (
        signature(quad) is not None
        and signature(quad) == signature(quad_a) == signature(quad_b)
        and int(quad.dim) == int(quad_a.dim) + int(quad_b.dim)
    )


def applies(scheme: Any) -> bool:
    """Whether the volume rows of ``scheme`` are sum-factorised.

    One space for which ``applies_to_space`` holds, and ``assembly="auto"``
    (``"general"`` keeps the cell-by-cell path, the oracle).

    Args:
        scheme: An ``EllipticFEscheme``.

    Returns:
        True when ``factorised_rows`` computes the volume rows.
    """
    if getattr(scheme, "_assembly", "auto") == "general":
        return False
    variables = getattr(scheme, "variables_list", None)
    return (
        variables is not None and len(variables) == 1 and applies_to_space(variables[0])
    )


def default_linearization(variables_list: Any, assembly: Any) -> str:
    """``"blocks"``, on every space: the linearisation stored once.

    In its best form (element matrices, ``D`` at the points or the Kronecker
    1D matrices of a factorised space, ``sum_factorisation.py``). ``"jvp"``
    is the explicit choice for a memory limit (a section x Fourier space,
    whose element matrices are ``(nb_a nb_b)^2`` per cell: 13 million entries
    for Q2 x 401 modes). The automatic ``"jvp"`` on a factorised tensor space
    was dropped by decision (2026-10-26, galerkin/fem NOTES).

    Args:
        variables_list: The scheme's spaces (or one space); unused.
        assembly: The scheme's ``assembly`` argument; unused.

    Returns:
        ``"blocks"``.
    """
    return "blocks"


def block_format_of(variables_list: Any, block_format: str | None = None) -> tuple:
    """``(format, layout)``: how a block linearisation stores the element matrices.

    ``"stencil"`` (``stencil.py``): beside the element matrices, one array per
    offset of the tensor grid, which the product reads (no gather, no
    scatter); ``"dense"``: the element matrices alone. The default is the
    basis's: a scalar space whose basis is a known tensor family on a
    structured patch (B-splines, Lagrange ``Q_k``, Hermite-Bezier: its
    :class:`~.sum_factorisation.TensorLayout`) takes the stencil, unless the
    basis says otherwise (a ``default_block_format`` attribute).

    Args:
        variables_list: The scheme's spaces.
        block_format: ``None`` (the basis's), ``"dense"`` or ``"stencil"``.

    Returns:
        The format and, for a stencil, the layout (static).

    Raises:
        ValueError: On an unknown format, or a stencil asked of a space that
            is not a scalar tensor one.
    """
    from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
        _unchecked_layout,
    )

    if block_format not in (None, "dense", "stencil"):
        raise ValueError(
            f"block_format={block_format!r}: expected 'dense' or 'stencil'."
        )
    if block_format is None and len(variables_list) == 1:
        block_format = getattr(
            variables_list[0].trial_basis, "default_block_format", None
        )
    if block_format == "dense":
        return "dense", None
    layout = None
    if len(variables_list) == 1 and int(variables_list[0].dofsl.shape[1]) == 1:
        # the numbering alone (numpy): the stencil's values are the element
        # matrices', whatever the basis; checking the basis against its 1D
        # factors (``tensor_layout``) would compile programs per level shape
        try:
            layout = _unchecked_layout(variables_list[0], True)
        except Exception:  # a space the layout cannot read: no stencil
            layout = None
    if layout is None:
        if block_format == "stencil":
            raise ValueError(
                "block_format='stencil' needs one scalar space with a tensor layout."
            )
        return "dense", None
    return "stencil", layout


def factor_tables(basis: Any, cell: Any) -> tuple:
    """A factor's weights, points, values and gradients on one of its cells.

    Args:
        basis: The factor's basis (on its own mesh).
        cell: The factor's cell index.

    Returns:
        ``(w, x, phi, grad)``: ``(n_q,)``, ``(n_q, d)``, ``(n_q, nb)``,
        ``(n_q, nb, d)``.
    """
    mesh = basis.mesh
    w, x = mesh._local_weights_points(cell)
    x_hat = unit_cell_quad_points(mesh)
    if x_hat is None:
        phi = basis(cell, x)[..., 0]
        grad = basis.derivative(cell, x)[:, :, 0, :]
        return w, x, phi, grad

    def at(xq, xh):
        f = basis.at_unit_cell_point(cell, xh)
        return f(xq)[:, 0], scimba.jacfwd(lambda z: f(z)[:, 0])(xq)

    phi, grad = scimba.vmap(at)(x, scimba.xp.asarray(x_hat))
    return w, x, phi, grad


def _known_fields_of(sp: Any, var: Any, jet: Any = None) -> list:
    """The known DOF arrays of ``var``'s space the weak form reads (deduplicated)."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import _point_flux

    dim = int(var.mesh.dim)
    x_hat = unit_cell_quad_points(var.mesh)
    point = scimba.xp.zeros(dim)
    from scimba_jax.physical_models.abstract_field_model import (
        static_fields_as_zeros,
    )

    # the values are discarded: the coefficients read as zeros
    with record_known_fields() as record, static_fields_as_zeros():
        _point_flux(
            sp,
            0,
            0,
            point,
            None if x_hat is None else scimba.xp.asarray(x_hat)[0],
            (scimba.xp.zeros(1 + dim) if jet is None else jet,),
            None,
        )
    seen, out = set(), []
    for space, dofsl in record:
        if _same_space(space, var) and id(dofsl) not in seen:
            seen.add(id(dofsl))
            out.append(dofsl)
    return out


def _same_space(space: Any, var: Any) -> bool:
    """Whether a known field's space is ``var``'s: its DOFs read by ``var``'s tables."""
    if space is var or space.trial_basis is var.trial_basis:
        return True
    a, b = space.trial_basis, var.trial_basis
    if not (isinstance(a, TensorBasis) and isinstance(b, TensorBasis)):
        return False
    sizes = (a.basis_a.nb_basis, a.basis_b.nb_basis, tuple(space.dofsl.shape))
    if sizes != (b.basis_a.nb_basis, b.basis_b.nb_basis, tuple(var.dofsl.shape)):
        return False
    try:
        same_meshes = all(
            x.mesh is y.mesh or x.mesh == y.mesh
            for x, y in ((a.basis_a, b.basis_a), (a.basis_b, b.basis_b))
        )
        tables = np.asarray(space.connectivity), np.asarray(var.connectivity)
    except Exception:  # a traced table, or meshes without value equality
        return False
    return bool(same_meshes) and np.array_equal(*tables)


def factorised_rows(sp: Any, dofsl_lift: list, eq_idx: int) -> scimba.xp.ndarray:
    """The volume rows ``a(u, phi_k) - l(phi_k)``, ``(n_cells, nb, 1)``.

    Args:
        sp: The scheme (pytree), ``applies(sp)``.
        dofsl_lift: The lifted DOFs, one array per space.
        eq_idx: The equation (0: one space).

    Returns:
        The rows, in the cells' local order ``i * nb_b + j``.
    """
    return _factorised(sp, dofsl_lift, eq_idx, False)


def factorised_blocks_and_rows(sp: Any, dofsl_lift: list, eq_idx: int) -> tuple:
    """The element matrices and the volume rows, factor by factor.

    The tangent ``D`` of the pointwise flux in the trial jet is taken at
    every point of the product rule (any coefficient of ``(x, v)``: nothing
    is assumed of its dependence on the second factor), then contracted
    with the factors' tables one factor at a time: over the second factor's
    points first, ``T[a, b, J, p, q] = sum_qb B_b[p] D_bJ B_J[q] w_b``, then
    over the section's, ``E[i p, j q] = sum_qa A_b[i] T[b, J, p, q] A_J[j]
    w_a`` (``A``, ``B`` the value or derivative tables of the jet entries):
    ``O(n_qa (nb_a nb_b)^2 n_jet^2)`` per cell instead of the product
    basis' ``O(n_qa n_qb (nb_a nb_b)^2 n_jet^2)``, and the factors' tables
    computed once per factor cell (fem NOTES, "Element matrices of a
    tensor space").

    Args:
        sp: The scheme (pytree), ``applies(sp)``.
        dofsl_lift: The lifted DOFs (the linearisation point), one array per
            space.
        eq_idx: The equation (0: one space).

    Returns:
        ``(blocks, rows)``: ``(n_cells, nb, 1, nb, 1)``, ``d row / d coeff``
        in the cells' local order ``i * nb_b + j``, and ``(n_cells, nb, 1)``.
    """
    rows, blocks = _factorised(sp, dofsl_lift, eq_idx, True)
    return blocks, rows


def _factorised(sp: Any, dofsl_lift: list, eq_idx: int, with_blocks: bool) -> Any:
    """The factorised rows, and the element matrices when ``with_blocks`` is set."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _point_flux,
        _probes_for,
    )
    from scimba_jax.linear_approximation.galerkin.jet_probe import probes_relaxed

    var = sp.variables_list[0]
    basis = var.trial_basis
    basis_a, basis_b = basis.basis_a, basis.basis_b
    nb_a, nb_b = int(basis_a.nb_basis), int(basis_b.nb_basis)
    dim_a = int(basis_a.mesh.dim)
    product = basis.mesh
    x_hat_all = unit_cell_quad_points(product)
    theta_all = dofsl_lift[0][var.connectivity][..., 0]  # (n_cells, nb)
    known = _known_fields_of(sp, var)
    known_thetas = [d[var.connectivity][..., 0] for d in known]

    n_ca, n_cb = _cell_count(basis_a.mesh), _cell_count(basis_b.mesh)
    tables_a = scimba.vmap(lambda c: factor_tables(basis_a, c))(scimba.xp.arange(n_ca))
    tables_b = scimba.vmap(lambda c: factor_tables(basis_b, c))(scimba.xp.arange(n_cb))
    n_qa, n_qb = int(tables_a[0].shape[1]), int(tables_b[0].shape[1])
    dim_b = int(tables_b[1].shape[-1])
    dim = dim_a + dim_b

    def at_point(cell, xq, xh, jq, kq):
        x_q = xq if probes_relaxed() else None
        jets = {id(d): (k[:1], k[1:].reshape(1, dim), x_q) for d, k in zip(known, kq)}
        with known_jets(jets if known else None):
            return _point_flux(
                sp, 0, cell, xq, None if x_hat_all is None else xh, (jq,), None
            )

    def chunk_rows(k_b, tables_b_k, cells_a, tables_a_c, theta, thetas):
        """The rows of a batch of section cells times one cell of the factor.

        Every product spelt over the whole batch: the DFTs are GEMMs of
        ``(cells x points, nb_b)`` by ``(nb_b, n_qb)``, and only the
        pointwise form is mapped (functorch batched a matmul inside a map
        as one small product per cell, under the JVP's backward too).
        """
        w_a, x_a, phi_a, grad_a = tables_a_c  # (C, qa), (C, qa, d_a), ...
        w_b, x_b, phi_b, grad_b = tables_b_k  # (qb,), (qb, d_b), ...
        n_c = w_a.shape[0]

        def jets_of(t):
            t = t.reshape(n_c, nb_a, nb_b)
            left = scimba.xp.einsum("cai,cij->caj", phi_a, t)  # (C, qa, nb_b)
            flat = left.reshape(-1, nb_b)
            value = (flat @ phi_b.T).reshape(n_c, n_qa, n_qb, 1)
            g = scimba.xp.einsum("caid,cij->cadj", grad_a, t)  # (C, qa, d_a, nb_b)
            d_a = (g.reshape(-1, nb_b) @ phi_b.T).reshape(n_c, n_qa, dim_a, n_qb)
            d_a = scimba.xp.moveaxis(d_a, 2, 3)  # (C, qa, qb, d_a)
            d_b = flat @ scimba.xp.moveaxis(grad_b, 0, 1).reshape(nb_b, -1)
            d_b = d_b.reshape(n_c, n_qa, n_qb, dim_b)
            jets = scimba.xp.concatenate([value, d_a, d_b], axis=-1)
            return jets.reshape(-1, 1 + dim)

        flat_jets = jets_of(theta)
        known_jets_all = [jets_of(t) for t in thetas]
        points = scimba.xp.concatenate(
            [
                scimba.xp.broadcast_to(
                    x_a[:, :, None, :], (n_c, n_qa, n_qb, x_a.shape[-1])
                ),
                scimba.xp.broadcast_to(
                    x_b[None, None, :, :], (n_c, n_qa, n_qb, x_b.shape[-1])
                ),
            ],
            axis=-1,
        ).reshape(-1, dim)
        x_hats = (
            scimba.xp.zeros((points.shape[0], 0))
            if x_hat_all is None
            else scimba.xp.broadcast_to(
                scimba.xp.asarray(x_hat_all)[None],
                (n_c,) + tuple(np.shape(x_hat_all)),
            ).reshape(points.shape[0], -1)
        )
        cells = scimba.xp.broadcast_to(
            (cells_a * n_cb + k_b)[:, None], (n_c, n_qa * n_qb)
        ).reshape(-1)
        flux = scimba.vmap(at_point)(cells, points, x_hats, flat_jets, known_jets_all)
        weights = w_a[:, :, None] * w_b[None, None, :]  # (C, qa, qb)
        blocks = None
        if with_blocks:
            # the tangent at every product point, in the trial jet
            tangent = scimba.vmap(
                lambda c, x, h, j, k: scimba.jacfwd(
                    lambda jj: at_point(c, x, h, jj, k)[0]
                )(j)
            )(cells, points, x_hats, flat_jets, known_jets_all)
            d = tangent.reshape(n_c, n_qa, n_qb, 1 + dim, 1 + dim)
            d = d * weights[..., None, None]
            # jet entry tables: value, section gradient, factor gradient
            zeros_b = scimba.xp.zeros((n_qb, dim_a, nb_b), dtype=phi_b.dtype)
            table_b = scimba.xp.concatenate(  # (qb, 1 + dim, nb_b)
                [
                    phi_b[:, None, :],
                    zeros_b + phi_b[:, None, :],
                    scimba.xp.moveaxis(grad_b, 2, 1),
                ],
                axis=1,
            )
            table_a = scimba.xp.concatenate(  # (C, qa, 1 + dim, nb_a)
                [
                    phi_a[:, :, None, :],
                    scimba.xp.moveaxis(grad_a, 3, 2),
                    scimba.xp.broadcast_to(
                        phi_a[:, :, None, :], (n_c, n_qa, dim_b, nb_a)
                    ),
                ],
                axis=2,
            )
            # over the second factor's points, then over the section's
            t = scimba.xp.einsum("xbp,caxbJ,xJq->cabJpq", table_b, d, table_b)
            u = scimba.xp.einsum("cabi,cabJpq->caJipq", table_a, t)
            e = scimba.xp.einsum("caJipq,caJj->cipjq", u, table_a)
            blocks = e.reshape(n_c, nb_a * nb_b, 1, nb_a * nb_b, 1)
        # (q, n_eq = 1, 1 + dim) -> weighted, on the grid
        n = flux[:, 0, :].reshape(n_c, n_qa, n_qb, -1)
        n = n * weights[..., None]
        # rows: phi_a^T (N_value) phi_b + grad terms, contracted factor by factor
        value = (n[..., 0].reshape(-1, n_qb) @ phi_b).reshape(n_c, n_qa, nb_b)
        grad_b_n = n[..., 1 + dim_a :].reshape(-1, n_qb * dim_b) @ grad_b.reshape(
            n_qb * dim_b, nb_b
        )
        left = value + grad_b_n.reshape(n_c, n_qa, nb_b)
        rows = scimba.xp.einsum("cai,caj->cij", phi_a, left)
        grad_a_n = scimba.xp.moveaxis(n[..., 1 : 1 + dim_a], 3, 2)  # (C, qa, d_a, qb)
        grad_a_n = (grad_a_n.reshape(-1, n_qb) @ phi_b).reshape(n_c, n_qa, dim_a, nb_b)
        rows = rows + scimba.xp.einsum("caid,cadj->cij", grad_a, grad_a_n)
        rows = rows.reshape(n_c, nb_a * nb_b, 1)
        return rows if blocks is None else (rows, blocks)

    # The second factor's cells outside, the section's inside, in batches of
    # section cells (`POINTS_PER_BATCH` quadrature points: the pointwise
    # intermediates stay bounded). Mapped over the product cells instead,
    # the second factor's tables were gathered per cell (815 copies of a
    # 401 x 401 DFT matrix at 201 modes) and every DFT a batch of small
    # products: 5.9 s a JVP against 0.35 s.
    # the tangents hold 1 + dim jets per point: as many fewer points a batch
    per_point = (2 + dim) if with_blocks else 1
    batch = max(1, min(n_ca, POINTS_PER_BATCH // (n_qa * n_qb * per_point)))
    n_chunks = -(-n_ca // batch)
    pad = n_chunks * batch - n_ca

    def chunked(t):  # (n_ca, ...) -> (n_chunks, batch, ...), padded by cell 0
        if pad:
            t = scimba.xp.concatenate(
                [t, scimba.xp.broadcast_to(t[:1], (pad,) + tuple(t.shape[1:]))]
            )
        return t.reshape((n_chunks, batch) + tuple(t.shape[1:]))

    def rows_of(k_b, tables_b_k, theta_b, thetas_b):
        inner = (scimba.xp.arange(n_ca), tables_a, theta_b, thetas_b)
        if n_chunks == 1:
            return chunk_rows(k_b, tables_b_k, *inner)
        out = scimba.lax.map(
            lambda a: chunk_rows(k_b, tables_b_k, *a),
            scimba.tree_util.tree_map(chunked, inner),
        )
        return scimba.tree_util.tree_map(
            lambda o: o.reshape((n_chunks * batch,) + tuple(o.shape[2:]))[:n_ca], out
        )

    def by_b(t):  # (n_cells, ...) -> (n_cb, n_ca, ...), cell = k_a * n_cb + k_b
        return scimba.xp.swapaxes(t.reshape((n_ca, n_cb) + tuple(t.shape[1:])), 0, 1)

    with _probes_for(sp):
        if n_cb == 1:
            # one cell (a Fourier factor): no outer map
            rows = rows_of(
                0,
                scimba.tree_util.tree_map(lambda t: t[0], tables_b),
                theta_all,
                list(known_thetas),
            )
            rows = scimba.tree_util.tree_map(lambda t: t[None], rows)
        elif with_blocks:
            # one factor cell after the other: the tangents and the element
            # matrices of every factor cell at once would be n_cb times the
            # memory of one
            rows = scimba.lax.map(
                lambda a: rows_of(*a),
                (
                    scimba.xp.arange(n_cb),
                    tables_b,
                    by_b(theta_all),
                    [by_b(t) for t in known_thetas],
                ),
            )
        else:
            rows = scimba.vmap(rows_of)(
                scimba.xp.arange(n_cb),
                tables_b,
                by_b(theta_all),
                [by_b(t) for t in known_thetas],
            )

    def product_order(t):  # (n_cb, n_ca, ...) -> (n_ca * n_cb, ...)
        t = scimba.xp.swapaxes(t, 0, 1)
        return t.reshape((n_ca * n_cb,) + tuple(t.shape[2:]))

    return scimba.tree_util.tree_map(product_order, rows)
