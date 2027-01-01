"""Independent section problems, one per frequency of the factor: ``FrequencyMG``.

A section x factor space (``TensorBasis(section, factor)``, a 1D factor in a
periodic angle: Fourier modes, ``fourier_basis``, or Lagrange on uniform
periodic cells, ``periodic_lagrange_dof_map``) carries a weak form whose
tangent at a point does not depend on the angle. Its operator is then

    A = sum_t S_t (x) F_t,   t = (alpha, beta) in {0, 1}^2,

``S_t`` the section operators of the form's tangent (``alpha``, ``beta``: the
trial and test jets taken along the angle) and ``F_t`` the 1D matrices
``int psi_p^(beta) psi_q^(alpha)`` of the factor. One orthogonal transform
``Q`` of the factor block-diagonalises every ``F_t`` at once: the grouping by
mode of a Fourier factor (cos / sin of one ``n``), the real DFT along the
cells of a uniform periodic factor (its 1D matrices are block-circulant). So
``Q^T A Q`` is block diagonal, one section problem of ``k`` components per
frequency (``k = 2`` for modes, ``2 p`` for ``p`` DOFs per periodic cell),
and the preconditioner solves each one with a section multigrid:

    M^-1 = Q blockdiag_l(V_l) Q^T,   V_l = cycles of the section MG on A_l.

The section multigrid is the caller's (a ``k``-component scheme on a
hierarchy of sections, Galerkin coarse levels, any smoother): its structure
(transfers, patches, colours) is set up once and every frequency only
refreshes its values (``MG.refreshed``'s body, ``lax.map``-ed over the
frequencies: one compiled program, none when ``dt`` or the coefficients
change). The tangent is averaged over the factor's points (exact for an
angle-independent form; for an angle-dependent one, the blocks of the
phi-averaged coefficients, JOREK's choice). Design, measurements: Schwarz
NOTES, "Frequency blocks"; doc_math page 07.
"""

from __future__ import annotations

import copy
import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.solvers.schwarz.schwarz import SchwarzOperator
from scimba_jax.physical_models.classical_weakform.diagonal_reaction_diffusion_weak_form import (  # noqa: E501
    DiagonalReactionDiffusionWeakForm,
)
from scimba_jax.utils.scimba_pytree import KeyEquality, ScimbaPytree

#: Quadrature points of the tangent probes per batch (their intermediates).
POINTS_PER_BATCH = 1 << 18

#: Relative size of the entries ``Q^T F_t Q`` may keep outside the frequency
#: blocks: above it the factor is not block-diagonalised (a non-uniform or
#: non-periodic factor) and the set-up refuses.
BLOCK_TOLERANCE = 1e-10

#: The pairs ``t = (alpha, beta)``: trial / test jet along the factor.
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))


# -- the factor and its frequencies ---------------------------------------------


class FactorFrequencies(KeyEquality):
    """The numbering of a section x factor space and its frequency transform.

    Host data only (numpy), read once.

    Args:
        n_section: Section DOFs ``n_a``.
        n_factor: Factor DOFs ``N_b``; a product DOF is ``g_a N_b + g_b``.
        section_cells: ``(n_ca, nb_a)`` section DOFs of each section cell.
        factor_cells: ``(n_cb, nb_b)`` factor DOFs of each factor cell.
        kind: ``"modes"`` (Fourier) or ``"dft"`` (uniform periodic cells).
        q: ``(N_b, n_groups, k)``, the orthonormal transform by groups (zero
            columns on the slots a group does not use).
        labels: The frequency of each group (mode ``n`` or DFT index ``l``).
        columns: ``"modes"``: ``(n_groups, k)`` factor DOF of each slot,
            ``N_b`` on an unused slot.
        order: ``"dft"``: ``(M, p)``, the factor DOF of class ``s`` in cell
            ``m`` (the orbits of the cell shift).
    """

    def __init__(
        self,
        n_section: int,
        n_factor: int,
        section_cells: np.ndarray,
        factor_cells: np.ndarray,
        kind: str,
        q: np.ndarray,
        labels: Any,
        columns: np.ndarray | None = None,
        order: np.ndarray | None = None,
    ):
        self.n_section = int(n_section)
        self.n_factor = int(n_factor)
        self.section_cells = section_cells
        self.factor_cells = factor_cells
        self.kind = kind
        self.q = q
        self.labels = tuple(int(x) for x in labels)
        self.columns = columns
        self.order = order
        self.active = np.linalg.norm(q, axis=0) > 0.5  # (n_groups, k)

    @property
    def n_groups(self) -> int:
        """Frequencies (independent section problems)."""
        return int(self.q.shape[1])

    @property
    def width(self) -> int:
        """Components ``k`` of each section problem."""
        return int(self.q.shape[2])

    def _eq_key(self) -> tuple:
        return (
            self.n_section,
            self.n_factor,
            self.kind,
            self.labels,
            self.width,
            None if self.columns is None else self.columns.tobytes(),
            None if self.order is None else self.order.tobytes(),
        )

    # -- the transform ----------------------------------------------------------

    def forward(self, x: Any) -> Any:
        """``Q^T x``, by groups: ``(n_a N_b,)`` -> ``(n_groups, n_a, k)``.

        Args:
            x: A product vector, flat.

        Returns:
            Its coefficients on each group's columns.
        """
        n_a, n_b = self.n_section, self.n_factor
        xs = x.reshape(n_a, n_b)
        if self.kind == "modes":
            padded = scimba.xp.concatenate(
                [xs, scimba.xp.zeros((n_a, 1), dtype=x.dtype)], 1
            )
            y = padded[:, scimba.xp.asarray(self.columns)]  # (n_a, G, k)
            return scimba.xp.moveaxis(y, 1, 0)
        n_cells, p = self.order.shape
        cells = xs[:, scimba.xp.asarray(self.order)]  # (n_a, M, p)
        z = scimba.xp.fft.rfft(cells, axis=1)  # (n_a, G, p)
        norm = scimba.xp.asarray(_dft_norms(n_cells), dtype=x.dtype)[None, :, None]
        y = scimba.xp.concatenate(
            [scimba.xp.real(z) * norm, -scimba.xp.imag(z) * norm], axis=-1
        )
        y = y * scimba.xp.asarray(self.active, dtype=x.dtype)[None]
        return scimba.xp.moveaxis(y, 1, 0)

    def backward(self, y: Any) -> Any:
        """``Q y``: ``(n_groups, n_a, k)`` -> ``(n_a N_b,)``.

        Args:
            y: Coefficients by group.

        Returns:
            The product vector, flat.
        """
        n_a, n_b = self.n_section, self.n_factor
        y = scimba.xp.moveaxis(y, 0, 1)  # (n_a, G, k)
        if self.kind == "modes":
            out = scimba.xp.zeros((n_a, n_b + 1), dtype=y.dtype)
            cols = scimba.xp.asarray(self.columns.reshape(-1))
            out = scimba.at(out)[:, cols].add(y.reshape(n_a, -1))
            return out[:, :n_b].reshape(-1)
        n_cells, p = self.order.shape
        scale = n_cells * _dft_norms(n_cells) * _dft_weights(n_cells)
        scale = scimba.xp.asarray(scale, dtype=y.dtype)[None, :, None]
        z = (y[..., :p] - 1j * y[..., p:]) * scale
        cells = scimba.xp.fft.irfft(z, n=n_cells, axis=1)  # (n_a, M, p)
        out = scimba.xp.zeros((n_a, n_b), dtype=y.dtype)
        out = scimba.at(out)[:, scimba.xp.asarray(self.order.reshape(-1))].set(
            cells.reshape(n_a, -1)
        )
        return out.reshape(-1)


def _dft_norms(n_cells: int) -> np.ndarray:
    """The orthonormalising factor of the cos / sin columns of each frequency."""
    groups = n_cells // 2 + 1
    norms = np.full(groups, np.sqrt(2.0 / n_cells))
    norms[0] = np.sqrt(1.0 / n_cells)
    if n_cells % 2 == 0:
        norms[-1] = np.sqrt(1.0 / n_cells)
    return norms


def _dft_weights(n_cells: int) -> np.ndarray:
    """``1 / (multiplicity in irfft)``: 1/2 inside, 1 at frequency 0 and M/2."""
    groups = n_cells // 2 + 1
    weights = np.full(groups, 0.5)
    weights[0] = 1.0
    if n_cells % 2 == 0:
        weights[-1] = 1.0
    return weights


def factor_frequencies(variables: Any) -> FactorFrequencies:
    """The numbering and frequency transform of a section x periodic factor space.

    Args:
        variables: A ``VariablesFE`` on a ``TensorBasis`` with a 1D factor:
            Fourier modes (``tensor_dof_map``) or a factor glued periodically
            on uniform cells (``glued_tensor_dof_map(...,
            periodic_lagrange_dof_map())``).

    Returns:
        The :class:`FactorFrequencies`.

    Raises:
        ValueError: If the space is not such a product.
    """
    basis = variables.trial_basis
    if not isinstance(basis, TensorBasis):
        raise ValueError("frequency blocks need a section x factor TensorBasis space")
    basis_a, basis_b = basis.basis_a, basis.basis_b
    if int(basis_b.mesh.dim) != 1:
        raise ValueError("frequency blocks need a 1D factor (a periodic angle)")
    nb_a, nb_b = int(basis_a.nb_basis), int(basis_b.nb_basis)
    n_cb = int(np.prod(np.atleast_1d(basis_b.mesh.n_cells)))
    dof_map = variables._dof_map
    factor_of = getattr(dof_map, "_factor_variables", None)
    if factor_of is not None:
        factor = factor_of()
        n_b = int(factor.n_nodes_total)
        factor_cells = np.asarray(factor.connectivity).reshape(n_cb, nb_b)
    else:
        n_b = n_cb * nb_b
        factor_cells = np.arange(n_b).reshape(n_cb, nb_b)
    conn = np.asarray(variables.connectivity).reshape(-1, nb_a * nb_b)
    n_ca = conn.shape[0] // n_cb
    section_cells = conn[::n_cb].reshape(n_ca, nb_a, nb_b)[:, :, 0] // n_b
    n_a = int(variables.ndof_linear) // n_b
    # the product numbering is g_a N_b + g_b, as assumed
    expected = (
        section_cells[:, None, :, None] * n_b + factor_cells[None, :, None, :]
    ).reshape(n_ca * n_cb, nb_a * nb_b)
    if not np.array_equal(expected, conn):
        raise ValueError("the product DOFs are not g_a * N_b + g_b")
    if n_cb == 1:
        return _mode_groups(basis_b, n_a, n_b, section_cells, factor_cells)
    return _dft_groups(n_a, n_b, section_cells, factor_cells)


def _mode_groups(basis_b, n_a, n_b, section_cells, factor_cells):
    """Fourier modes: one group per ``n``, slots (const or cos, sin)."""
    from scimba_jax.linear_approximation.solvers.schwarz.modes import (
        fourier_functions,
    )

    functions = fourier_functions(basis_b)
    modes = sorted({n for n, _ in functions})
    columns = np.full((len(modes), 2), n_b, dtype=np.int64)
    for j, (n, kind) in enumerate(functions):
        columns[modes.index(n), 1 if kind == "sin" else 0] = j
    q = np.zeros((n_b, len(modes), 2))
    g, s = np.nonzero(columns < n_b)
    q[columns[g, s], g, s] = 1.0
    return FactorFrequencies(
        n_a, n_b, section_cells, factor_cells, "modes", q, modes, columns=columns
    )


def _dft_groups(n_a, n_b, section_cells, factor_cells):
    """Uniform periodic cells: the real DFT along the orbits of the cell shift."""
    n_cells = factor_cells.shape[0]
    shift = np.full(n_b, -1, dtype=np.int64)
    shift[factor_cells] = factor_cells[(np.arange(n_cells) + 1) % n_cells]
    if (shift < 0).any() or len(np.unique(shift)) != n_b:
        raise ValueError(
            "the factor is not periodic: the cell shift is not a permutation of "
            "its DOFs (glue it with periodic_lagrange_dof_map)"
        )
    seen = np.zeros(n_b, dtype=bool)
    orbits = []
    for start in range(n_b):
        if seen[start]:
            continue
        orbit = [start]
        while shift[orbit[-1]] != start:
            orbit.append(int(shift[orbit[-1]]))
        if len(orbit) != n_cells:
            raise ValueError("the cell shift has an orbit of another length")
        seen[orbit] = True
        orbits.append(orbit)
    order = np.asarray(orbits, dtype=np.int64).T  # (M, p)
    p = order.shape[1]
    groups = n_cells // 2 + 1
    m = np.arange(n_cells)[:, None]
    angle = 2.0 * np.pi * m * np.arange(groups)[None, :] / n_cells  # (M, G)
    norms = _dft_norms(n_cells)
    q = np.zeros((n_b, groups, 2 * p))
    for s in range(p):
        q[order[:, s], :, s] = np.cos(angle) * norms
        q[order[:, s], :, p + s] = np.sin(angle) * norms
    q[np.abs(q) < 1e-14] = 0.0
    return FactorFrequencies(
        n_a, n_b, section_cells, factor_cells, "dft", q, range(groups), order=order
    )


def factor_matrices(variables: Any, frequencies: FactorFrequencies) -> np.ndarray:
    """The 1D matrices ``F_t[p, q] = int psi_p^(beta) psi_q^(alpha)``, host.

    Args:
        variables: The section x factor space.
        frequencies: Its :func:`factor_frequencies`.

    Returns:
        ``(4, N_b, N_b)`` in the order of :data:`PAIRS`.
    """
    from scimba_jax.linear_approximation.galerkin.fem.tensor_assembly import (
        factor_tables,
    )

    basis_b = variables.trial_basis.basis_b
    n_cb = frequencies.factor_cells.shape[0]
    w, _, phi, grad = (
        np.asarray(a)
        for a in scimba.vmap(lambda c: factor_tables(basis_b, c))(
            scimba.xp.arange(n_cb)
        )
    )
    jets = (phi, grad[..., 0])  # value, derivative: (n_cb, n_q, nb_b)
    out = np.zeros((4, frequencies.n_factor, frequencies.n_factor))
    cells = frequencies.factor_cells
    rows = np.repeat(cells[:, :, None], cells.shape[1], 2)
    cols = np.repeat(cells[:, None, :], cells.shape[1], 1)
    for t, (alpha, beta) in enumerate(PAIRS):
        local = np.einsum("cq,cqi,cqj->cij", w, jets[beta], jets[alpha])
        np.add.at(out[t], (rows, cols), local)
    return out


def frequency_factors(variables: Any, frequencies: FactorFrequencies) -> np.ndarray:
    """``Q_g^T F_t Q_g`` for every group: the frequencies' 1D symbols, host.

    The slots a group does not use get the mean mass on their diagonal
    (``t = (0, 0)``), so each section problem stays definite there.

    Args:
        variables: The section x factor space.
        frequencies: Its :func:`factor_frequencies`.

    Returns:
        ``(n_groups, 4, k, k)``.

    Raises:
        ValueError: If ``Q`` does not block-diagonalise the factor's matrices
            (a non-uniform or non-periodic factor).
    """
    f = factor_matrices(variables, frequencies)
    q = frequencies.q.reshape(frequencies.n_factor, -1)
    full = np.einsum("pa,tpq,qb->tab", q, f, q)
    g, k = frequencies.n_groups, frequencies.width
    blocks = np.stack(
        [full[:, i * k : (i + 1) * k, i * k : (i + 1) * k] for i in range(g)]
    )
    rest = full.copy()
    for i in range(g):
        rest[:, i * k : (i + 1) * k, i * k : (i + 1) * k] = 0.0
    scale = max(np.abs(f).max(), 1e-300)
    if np.abs(rest).max() > BLOCK_TOLERANCE * scale:
        raise ValueError(
            "the factor's 1D matrices are not block-diagonal by frequency "
            f"(off-block {np.abs(rest).max() / scale:.1e} of the largest entry): "
            "the factor needs uniform periodic cells or Fourier modes"
        )
    active = frequencies.active
    mass = np.einsum("gaa->ga", blocks[:, 0])[active].mean()
    g_idx, s_idx = np.nonzero(~active)
    blocks[g_idx, 0, s_idx, s_idx] = mass
    return blocks


def mass_normalisation(symbols: np.ndarray) -> tuple:
    """``T_l = F_00(l)^-1/2`` and the symbols ``T_l F_t(l) T_l``.

    The columns ``Q_l T_l`` are orthonormal in the factor's mass, so every
    frequency's angle-free part is ``S_00 (x) I``: the same scale for every
    slot and frequency (a periodic Lagrange factor's mass symbol mixes its
    vertex and mid-edge slots with eigenvalues 0.24 to 0.91 on 4 cells;
    Jacobi-type sweeps then diverged on the zero frequency).
    ``A^-1 = (I x Q T) blockdiag(A'_l^-1) (I x Q T)^T`` still holds.

    Args:
        symbols: ``(n_groups, 4, k, k)``, :func:`frequency_factors`.

    Returns:
        ``(T, symbols')``: ``(n_groups, k, k)`` and the normalised symbols.
    """
    values, vectors = np.linalg.eigh(symbols[:, 0])
    t = np.einsum("gab,gb,gcb->gac", vectors, 1.0 / np.sqrt(values), vectors)
    return t, np.einsum("gab,gtbc,gcd->gtad", t, symbols, t)


# -- the section operators ------------------------------------------------------


def _section_operators_body(sp: Any, average: bool) -> Any:
    """``S_t`` per section cell, ``(n_ca, 4, nb_a, nb_a)``, from the form's tangent."""
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _point_tangents,
        _probes_for,
    )
    from scimba_jax.linear_approximation.galerkin.fem.tensor_assembly import (
        _known_fields_of,
        factor_tables,
    )
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        unit_cell_quad_points,
    )
    from scimba_jax.physical_models.abstract_weak_form import known_jets

    var = sp.variables_list[0]
    basis = var.trial_basis
    basis_a, basis_b = basis.basis_a, basis.basis_b
    dim_a = int(basis_a.mesh.dim)
    dim = dim_a + 1
    nb_a = int(basis_a.nb_basis)
    n_ca = int(np.prod(np.atleast_1d(basis_a.mesh.n_cells)))
    n_cb = int(np.prod(np.atleast_1d(basis_b.mesh.n_cells)))
    x_hat_all = unit_cell_quad_points(basis.mesh)
    known = _known_fields_of(sp, var)
    tables_a = scimba.vmap(lambda c: factor_tables(basis_a, c))(scimba.xp.arange(n_ca))
    w_b, x_b, _, _ = scimba.vmap(lambda c: factor_tables(basis_b, c))(
        scimba.xp.arange(n_cb)
    )
    n_qa, n_qb = int(tables_a[0].shape[1]), int(w_b.shape[1])
    # the factor's points: all of them (averaged), or the first one
    cb_idx = np.repeat(np.arange(n_cb), n_qb)
    qb_idx = np.tile(np.arange(n_qb), n_cb)
    if not average:
        cb_idx, qb_idx = cb_idx[:1], qb_idx[:1]
    weights = w_b[cb_idx, qb_idx]
    weights = weights / scimba.xp.sum(weights)
    phis = x_b[cb_idx, qb_idx]  # (n_phi, 1)
    zero = scimba.xp.zeros(1 + dim)

    def tangent(cell, xq, xh):
        """``D[b, J]`` (test entry ``b``, trial entry ``J``) at the zero state."""
        jets = {id(d): (zero[:1], zero[1:].reshape(1, dim), xq) for d in known}
        with known_jets(jets if known else None):
            _, d = _point_tangents(sp, 0, cell, xq, xh, (zero,), None, (0,))
        return d[0][0]

    def cell_tangents(c_a, x_a):
        """``(n_qa, 1 + dim, 1 + dim)``, averaged over the factor's points."""

        def at(qa):
            def one(cb, qb, phi):
                point = scimba.xp.concatenate([x_a[qa], phi])
                xh = (
                    scimba.xp.zeros(0)
                    if x_hat_all is None
                    else scimba.xp.asarray(x_hat_all)[qa * n_qb + qb]
                )
                return tangent(c_a * n_cb + cb, point, xh)

            d = scimba.vmap(one)(
                scimba.xp.asarray(cb_idx), scimba.xp.asarray(qb_idx), phis
            )
            return scimba.xp.einsum("p,pij->ij", weights, d)

        return scimba.vmap(at)(scimba.xp.arange(n_qa))

    def chunk(args):
        c_a, (w, x, phi, grad) = args
        d = scimba.vmap(cell_tangents)(c_a, x)  # (C, qa, 1+dim, 1+dim)
        zeros = scimba.xp.zeros(phi.shape + (1,), dtype=phi.dtype)
        e0 = scimba.xp.concatenate([phi[..., None], grad, zeros], -1)
        e1 = scimba.xp.concatenate(
            [
                scimba.xp.zeros(phi.shape + (1 + dim_a,), dtype=phi.dtype),
                phi[..., None],
            ],
            -1,
        )
        e = (e0, e1)
        return scimba.xp.stack(
            [
                scimba.xp.einsum("cq,cqib,cqbJ,cqjJ->cij", w, e[beta], d, e[alpha])
                for alpha, beta in PAIRS
            ],
            axis=1,
        )

    batch = max(1, min(n_ca, POINTS_PER_BATCH // (n_qa * len(cb_idx) * (2 + dim))))
    n_chunks = -(-n_ca // batch)
    pad = n_chunks * batch - n_ca
    cells = scimba.xp.arange(n_chunks * batch) % n_ca

    def chunked(t):
        t = t[cells]
        return t.reshape((n_chunks, batch) + tuple(t.shape[1:]))

    inner = (
        cells.reshape(n_chunks, batch),
        scimba.tree_util.tree_map(chunked, tables_a),
    )
    with _probes_for(sp):
        out = scimba.lax.map(chunk, inner)
    out = out.reshape((n_chunks * batch, 4, nb_a, nb_a))
    return out[:n_ca] if pad else out


_section_operators = scimba.jit(_section_operators_body, static_argnums=(1,))


def section_operators(scheme: Any, average: bool = True) -> Any:
    """The section operators ``S_t`` of a scheme on a section x factor space.

    Args:
        scheme: A one-space scheme (``EllipticFEscheme``) on the product.
        average: Average the tangent over the factor's points (exact for an
            angle-independent form, the phi-averaged blocks otherwise); False
            reads it at the factor's first point.

    Returns:
        ``(n_ca, 4, nb_a, nb_a)``, ``[c, t, i, j]`` = the test ``i``, trial
        ``j`` entry of ``S_t`` on section cell ``c``.
    """
    return _section_operators(scheme, bool(average))


def frequency_element_blocks(s: Any, symbols: Any) -> Any:
    """Element matrices of one frequency: ``sum_t S_t (x) F_t^(l)``.

    Args:
        s: ``(n_ca, 4, nb_a, nb_a)``, :func:`section_operators`.
        symbols: ``(4, k, k)``, one group of :func:`frequency_factors`.

    Returns:
        ``(n_ca, nb_a, k, nb_a, k)``: the blocks of a ``k``-component
        section scheme (``[c, i, a, j, b]`` = d row ``(i, a)`` / d coeff
        ``(j, b)``).
    """
    return scimba.xp.einsum("ctij,tab->ciajb", s, symbols)


# -- the template section scheme ------------------------------------------------


class FrequencyTemplateForm(DiagonalReactionDiffusionWeakForm):
    """A ``k``-component SPD form whose blocks couple every component pair.

    The structure of the section multigrid of :class:`FrequencyMG` (its
    blocks, patches and Galerkin levels): ``grad u_i . grad v_i + (u_i + sum_j
    u_j) v_i``. Its values are replaced by each frequency's.

    Args:
        dim: The section's dimension.
        width: Components ``k`` (:attr:`FactorFrequencies.width`).
    """

    def __init__(self, dim: int, width: int):
        super().__init__(dim=dim, D=(1.0,) * int(width))

    def reaction(self, u: list, v: list) -> list:
        """``(u_i + sum_j u_j) v_i``.

        Args:
            u: Trial components.
            v: Test components.

        Returns:
            One term per equation.
        """
        total = sum(u[1:], u[0])
        return [(u_i + total) * v_i for u_i, v_i in zip(u, v)]


# -- the preconditioner ---------------------------------------------------------


def _refresh_all(shell, old, plan, s, symbols, precision):
    """Every frequency's cycle values, one after the other (``lax.map``)."""
    from scimba_jax.linear_approximation.solvers.multigrid import _refresh_body

    def one(sym):
        blocks = frequency_element_blocks(s, sym).astype(s.dtype)
        values = _refresh_body(shell, old, plan, None, blocks)
        return values if precision is None else _in_precision(values, precision)

    return scimba.lax.map(one, symbols)


_refreshed_all = scimba.jit(_refresh_all, static_argnums=(5,))


def _shared_structure(values: Any) -> tuple:
    """The integer leaves equal for every frequency (patch tables), kept once."""
    leaves, treedef = scimba.tree_util.tree_flatten(values)
    out, axes = [], []
    for leaf in leaves:
        shared = False
        if not scimba.xp.issubdtype(scimba.xp.result_type(leaf), scimba.xp.floating):
            host = np.asarray(leaf)
            shared = bool((host == host[:1]).all())
        out.append(leaf[0] if shared else leaf)
        axes.append(None if shared else 0)
    return (
        scimba.tree_util.tree_unflatten(treedef, out),
        scimba.tree_util.tree_unflatten(treedef, axes),
    )


def _with_values(mg: Any, values: tuple) -> Any:
    """The cycle ``mg`` with the blocks, smoother states and coarse factors given."""
    from scimba_jax.linear_approximation.transfer.hierarchy import Hierarchy, Level

    blocks, states, factors = values
    hierarchy = mg.hierarchy
    levels = [
        Level(
            space=level.space,
            scheme=level.scheme,
            dofsl_lin=level.dofsl_lin,
            shape=level.shape,
            n_dofs=level.n_dofs,
            blocks=new_blocks,
            residual_lin=residual,
        )
        for level, (new_blocks, residual) in zip(hierarchy.levels, blocks)
    ]
    out = copy.copy(mg)
    out.hierarchy = Hierarchy(levels, hierarchy.transfers, hierarchy.projectors)
    out._states, out._factors = states, factors
    return out


class FrequencyMG:
    """``Q blockdiag_l(V_l) Q^T``: one section multigrid per frequency.

    Args:
        mg: An ``MG`` on a ``k``-component section scheme (``k`` =
            ``factor_frequencies(space).width``), set up, with Galerkin
            coarse levels (the refresh projects each frequency's blocks), on
            the section numbering of the product space; e.g. the template
            scheme of :class:`FrequencyTemplateForm` on a section hierarchy.
            Its structure serves every frequency.
        cycles: Cycles per application (a fixed number: the preconditioner
            is a fixed symmetric operator, for CG).
        average: Average the form's tangent over the angle (exact for an
            axisymmetric form, the phi-averaged blocks otherwise).
        model: A scheme whose operator gives the blocks instead of the solved
            one (another time step, a simpler form), or None.
        precision: ``"float32"`` stores every frequency's values (and the
            shared structure) and runs the cycles in single precision under
            a double-precision Krylov (half the memory); None: as built.
        shared: One scalar section multigrid for every frequency and slot
            (``mg`` on a 1-component section): it is refreshed once on the
            angle-free operator ``S_00`` (every frequency's after the mass
            normalisation, :func:`mass_normalisation`), and each frequency
            runs ``cycles`` Richardson steps ``u <- u + B (b - A_l u)``, ``B``
            one cycle of it, ``A_l`` applied from the shared ``S_t`` and the
            frequency's ``k x k`` symbols: no per-frequency values in memory.
            Exact as ``cycles`` grows; natural boundaries only (the
            frequency operators carry no Dirichlet rows). False: a
            ``k``-component multigrid refreshed per frequency.
    """

    def __init__(
        self,
        mg: Any,
        cycles: int = 1,
        average: bool = True,
        model: Any = None,
        precision: str | None = None,
        shared: bool = False,
    ):
        self.mg = mg
        self.shared = bool(shared)
        self.cycles = int(cycles)
        self.average = bool(average)
        self.model = model
        self.precision = (
            None
            if precision is None
            else str(scimba.xp.dtype(precision)).removeprefix("torch.")
        )

    def freeze(self, scheme: Any) -> "FrozenFrequencyMG":
        """Set up once, outside any solve (a time loop's stages share it).

        Args:
            scheme: The (stage) scheme on the section x factor space, or the
                space of ``model``.

        Returns:
            The :class:`FrozenFrequencyMG`.

        Raises:
            ValueError: If the multigrid does not fit the space (width,
                numbering, coarse levels).
        """
        target = scheme if self.model is None else self.model
        variables = target.variables_list[0]
        frequencies = factor_frequencies(variables)
        mg = self.mg
        finest = mg.hierarchy.finest
        k = 1 if self.shared else frequencies.width
        cells = np.asarray(finest.scheme.variables.connectivity)
        if tuple(finest.shape) != (frequencies.n_section, k):
            raise ValueError(
                f"the section multigrid has DOFs {tuple(finest.shape)}, the space "
                f"needs ({frequencies.n_section}, {k})"
            )
        if not np.array_equal(cells, frequencies.section_cells):
            raise ValueError("the section multigrid is not on the space's section")
        plan = mg.refresh_plan()
        scaling, symbols = mass_normalisation(frequency_factors(variables, frequencies))
        s = section_operators(target, self.average)
        if self.shared:
            reference = mg.refreshed(plan, fine_blocks=s[:, 0, :, None, :, None])
            rotation, shifts = _shared_slots(symbols, s)
            data = tuple(scimba.xp.asarray(a) for a in (symbols, shifts, rotation))
            data = (s,) + data
            if self.precision is not None:
                reference, data = _in_precision((reference, data), self.precision)
            config = _FrequencyConfig(frequencies, self.cycles, None)
            return FrozenFrequencyMG(
                config, reference, data, scimba.xp.asarray(scaling), shared=True
            )
        shell = copy.copy(mg)
        shell._states, shell._factors = None, None
        values = _refreshed_all(
            shell,
            (mg._states, mg._factors),
            plan,
            s,
            scimba.xp.asarray(symbols),
            self.precision,
        )
        if self.precision is not None:
            shell = _in_precision(shell, self.precision)
        values, axes = _shared_structure(values)
        config = _FrequencyConfig(frequencies, self.cycles, axes)
        return FrozenFrequencyMG(config, shell, values, scimba.xp.asarray(scaling))


def _in_precision(tree: Any, precision: str) -> Any:
    """Every floating leaf of ``tree`` cast to ``precision``."""
    low = scimba.xp.dtype(precision)

    def cast(leaf):
        if scimba.is_array(leaf) and scimba.xp.issubdtype(
            scimba.xp.result_type(leaf), scimba.xp.floating
        ):
            return scimba.xp.asarray(leaf).astype(low)
        return leaf

    return scimba.tree_util.tree_map(cast, tree)


class _FrequencyConfig(KeyEquality):
    """The static part of a frozen :class:`FrequencyMG` (equal by value)."""

    def __init__(self, frequencies: FactorFrequencies, cycles: int, axes: Any):
        self.frequencies = frequencies
        self.cycles = int(cycles)
        self.axes = axes  # the values' vmap axes (None: shared structure)
        leaves, treedef = scimba.tree_util.tree_flatten(
            axes, is_leaf=lambda x: x is None
        )
        self._axes_key = (treedef, tuple(leaves))

    def _eq_key(self) -> Any:
        """What equality compares."""
        return (self.frequencies, self.cycles, self._axes_key)


class FrozenFrequencyMG(ScimbaPytree):
    """A :class:`FrequencyMG` set up once: the section cycle and the values.

    Args:
        config: The numbering, transform and cycle count (static).
        mg: The section multigrid without values (its structure, shared).
        values: Every frequency's ``(blocks, states, factors)``, stacked.
        scaling: ``(n_groups, k, k)``, the mass normalisation ``T_l``
            (:func:`mass_normalisation`).
        shared: ``mg`` is the one scalar cycle of every frequency and
            ``values`` the section operators, symbols, shifts and slot
            rotations (:class:`FrequencyMG` ``shared``).
    """

    wants_operator = False

    def __init__(
        self,
        config: _FrequencyConfig,
        mg: Any,
        values: Any,
        scaling: Any,
        shared: bool = False,
    ):
        self.config = config
        self.mg = mg
        self.values = values
        self.scaling = scaling
        self.shared = bool(shared)

    def apply(self, r: Any) -> Any:
        """``Q blockdiag_l(V_l) Q^T r``.

        Args:
            r: The residual, flat.

        Returns:
            The correction, flat.
        """
        frequencies, cycles, mg = self.config.frequencies, self.config.cycles, self.mg
        y = frequencies.forward(r.reshape(-1))  # (G, n_a, k)
        y = scimba.xp.einsum("gak,gkl->gal", y, self.scaling.astype(y.dtype))
        active = scimba.xp.asarray(frequencies.active, dtype=r.dtype)[:, None, :]
        low = self._dtype()
        y = y.astype(low)
        if self.shared:
            z = _shared_solve(self, y).astype(r.dtype) * active
            z = scimba.xp.einsum("gak,gkl->gal", z, self.scaling.astype(z.dtype))
            return frequencies.backward(z).reshape(r.shape)

        def one(args):
            values, rhs = args
            cycle = _with_values(mg, values)
            rhs = rhs.reshape(-1)
            u = scimba.xp.zeros_like(rhs)
            for _ in range(cycles):
                u = cycle.cycle(u, rhs)
            return u

        # every frequency in the same kernels (a cycle is many small sweeps:
        # one after the other they are bound by launches, NOTES)
        z = scimba.vmap(lambda v, b: one((v, b)), in_axes=(self.config.axes, 0))(
            self.values, y
        )
        z = z.reshape(y.shape).astype(r.dtype)
        z = z * active
        z = scimba.xp.einsum("gak,gkl->gal", z, self.scaling.astype(z.dtype))
        return frequencies.backward(z).reshape(r.shape)

    def _dtype(self) -> Any:
        """The dtype the cycles run in (that of the finest blocks)."""
        if self.shared:
            return self.values[0].dtype
        return self.values[0][-1][0].dtype

    def contraction(self, cycles: int = 10, seed: int = 0) -> np.ndarray:
        """The section multigrid's contraction factor, frequency by frequency.

        The stationary iteration ``u <- u + V_l (b - A_l u)`` from zero on a
        random right-hand side, ``(|r_c| / |r_0|)^(1 / c)`` after ``c``
        sweeps of :attr:`config` ``.cycles`` cycles: the robustness of the
        inner solve across the frequencies (a diagnostic, host values).

        Args:
            cycles: Iterations ``c``.
            seed: Of the right-hand side.

        Returns:
            ``(n_groups,)`` contraction factors, in the order of
            ``config.frequencies.labels``.
        """
        frequencies = self.config.frequencies
        shape = (frequencies.n_groups, frequencies.n_section * frequencies.width)
        low = self._dtype()
        rhs = np.random.default_rng(seed).normal(size=shape)
        rhs = rhs * np.repeat(frequencies.active, frequencies.n_section, 0).reshape(
            frequencies.n_groups, frequencies.n_section, -1
        ).reshape(shape)
        return np.asarray(
            _contraction(self, scimba.xp.asarray(rhs, dtype=low), int(cycles))
        )

    def build(
        self,
        scheme_pytree: Any = None,
        dofsl: Any = None,
        residual_fn: Any = None,
        jvp_fn: Any = None,
        operator: Any = None,
    ) -> SchwarzOperator:
        """``M^-1`` (symmetric: each cycle is), nothing set up.

        Args:
            scheme_pytree: Unused.
            dofsl: Unused.
            residual_fn: Unused.
            jvp_fn: Unused.
            operator: Unused.

        Returns:
            The operator.
        """
        return SchwarzOperator(self.apply, self.apply)


def _shared_matvec(frozen: Any, u: Any) -> Any:
    """``A_l u`` of every frequency, ``(G, n_a, k)``, from ``S_t`` and the symbols."""
    s, symbols = frozen.values[:2]
    cells = scimba.xp.asarray(frozen.config.frequencies.section_cells)
    local = scimba.xp.einsum("ctij,gcjk,gtlk->gcil", s, u[:, cells], symbols)
    out = scimba.xp.zeros_like(u)
    return scimba.at(out)[:, cells.reshape(-1)].add(
        local.reshape(u.shape[0], -1, u.shape[2])
    )


def _shared_slots(symbols: np.ndarray, s: Any) -> tuple:
    """Slots along the angle-stiffness eigenvectors, and a scale per slot."""
    host = np.asarray(s)
    rho = float(np.einsum("cii->", host[:, 3]) / np.einsum("cii->", host[:, 0]))
    lam, v = np.linalg.eigh(symbols[:, 3])
    return v, 1.0 / (1.0 + np.maximum(lam, 0.0) * rho)


def _shared_cycle(frozen: Any, r: Any) -> Any:
    """One cycle of the shared section multigrid on every column of ``r``."""
    _, _, shifts, rotation = frozen.values
    r = scimba.xp.einsum("gak,gkl->gal", r, rotation)  # along V_l
    g, n_a, k = r.shape
    columns = scimba.xp.moveaxis(r, 2, 1).reshape(g * k, n_a)
    mg = frozen.mg
    out = scimba.vmap(lambda b: mg.cycle(scimba.xp.zeros_like(b), b))(columns)
    out = scimba.xp.moveaxis(out.reshape(g, k, n_a), 1, 2) * shifts[:, None, :]
    return scimba.xp.einsum("gal,gkl->gak", out, rotation)  # back


def _shared_solve(frozen: Any, y: Any, steps: int | None = None) -> Any:
    """``cycles`` Richardson steps on every frequency, from zero."""
    steps = frozen.config.cycles if steps is None else steps
    u = _shared_cycle(frozen, y)
    for _ in range(steps - 1):
        u = u + _shared_cycle(frozen, y - _shared_matvec(frozen, u))
    return u


def _contraction_body(frozen: Any, rhs: Any, iterations: int) -> Any:
    """The body of :meth:`FrozenFrequencyMG.contraction`, every frequency at once."""
    mg, n_cycles = frozen.mg, frozen.config.cycles
    if frozen.shared:
        frequencies = frozen.config.frequencies
        b = rhs.reshape(frequencies.n_groups, frequencies.n_section, -1)

        def step(_, u):
            return u + _shared_solve(frozen, b - _shared_matvec(frozen, u))

        u = scimba.lax.fori_loop(0, iterations, step, scimba.xp.zeros_like(b))
        r = b - _shared_matvec(frozen, u)
        ratio = scimba.xp.linalg.norm(r.reshape(r.shape[0], -1), axis=1) / (
            scimba.xp.linalg.norm(b.reshape(b.shape[0], -1), axis=1)
        )
        return ratio ** (1.0 / iterations)

    def one(values, b):
        cycle = _with_values(mg, values)
        matvec = cycle.hierarchy.finest.matvec

        def step(_, u):
            r = b - matvec(u)
            v = scimba.xp.zeros_like(r)
            for _ in range(n_cycles):
                v = cycle.cycle(v, r)
            return u + v

        u = scimba.lax.fori_loop(0, iterations, step, scimba.xp.zeros_like(b))
        ratio = scimba.xp.linalg.norm(b - matvec(u)) / scimba.xp.linalg.norm(b)
        return ratio ** (1.0 / iterations)

    return scimba.vmap(one, in_axes=(frozen.config.axes, 0))(frozen.values, rhs)


_contraction = scimba.jit(_contraction_body, static_argnums=(2,))


def frequency_template(
    section_variables: Any, width: int, dirichlet: Any = None
) -> Any:
    """The template section scheme of :class:`FrequencyMG` on one section space.

    Args:
        section_variables: A function ``level -> VariablesFE`` of ``width``
            components (the section space of a level, from what the
            hierarchy builder passes: a mesh, or cell counts).
        width: Components ``k``.
        dirichlet: The section's Dirichlet datum (``x -> (k,)``) when the
            product constrains its section boundary, else None.

    Returns:
        ``level -> scheme``, for ``build_hierarchy_nested`` or
        ``build_hierarchy_structured``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (  # noqa: E501
        EllipticFEschemeMonoSpace,
    )
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )

    @functools.wraps(section_variables)
    def scheme_of(*args):
        variables = section_variables(*args)
        form = FrequencyTemplateForm(int(variables.trial_basis.mesh.dim), width)
        model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=dirichlet)
        # dense element matrices: the blocks each frequency replaces
        return EllipticFEschemeMonoSpace(model, variables, assembly="general")

    return scheme_of
