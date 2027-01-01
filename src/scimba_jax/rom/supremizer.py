"""Supremizer enrichment and the reduced inf-sup constant of a saddle-point problem.

For a Stokes-like system (velocity block ``u``, pressure block ``p``, the
momentum equation reading ``p`` through ``B^T``), a Galerkin pair
``(Phi_u, Psi_p)`` is stable when
``beta_r = min_q max_v (B v, q) / (||v||_X ||q||_M)`` stays away from zero.
The supremizer of a pressure mode ``psi`` is ``s = X^{-1} B^T psi``, the
velocity that realises the sup; adding the supremizers of the pressure modes
to the velocity basis gives ``beta_r >= beta_h`` (Rozza and Veroy, 2007;
Ballarin et al., 2015).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.basis import POD, ReducedBasis, StructuredReducedBasis, _pool
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.snapshots import _item

#: Relative singular value below which a new direction is already in the span.
RANK_RTOL = 1e-8


@scimba.jit
def _coupling_columns(problem: Any, mu: Any, columns: Any) -> Any:
    """``A(mu) x`` for each column ``x`` (``A`` from the tangents at the zero DOFs)."""
    return problem.operator(mu, problem.pointwise(mu))(columns)


def _offsets(basis: StructuredReducedBasis) -> list:
    sizes = [b.n for b in basis.blocks]
    return list(np.concatenate([[0], np.cumsum(sizes)]).astype(int))


def supremizers(
    problem: Any,
    basis: StructuredReducedBasis,
    mus: Any,
    velocity: int = 0,
    pressure: int = 1,
    inner_product: InnerProduct | None = None,
) -> scimba.xp.ndarray:
    """The supremizers ``X^{-1} (B^T psi)`` of every pressure mode, every ``mu``.

    ``B^T psi`` is the velocity rows of ``A(mu) [0; psi]`` (the scheme's
    operator assembled from its tangents), restricted to the free DOFs.

    Args:
        problem: The ``ParametricProblem`` (linear).
        basis: The structured basis (one block per space).
        mus: The parameters, stacked on a leading axis (one is enough when
            ``B`` does not depend on ``mu``, as for Stokes).
        velocity: The velocity block.
        pressure: The pressure block.
        inner_product: ``X`` on the full velocity DOFs; the velocity block's
            own product (on every component) if None.

    Returns:
        ``(N_u, n_mu * n_p)``, the supremizers as full velocity vectors.
    """
    offsets = _offsets(basis)
    n_total = offsets[-1]
    u_block, p_block = basis.block(velocity), basis.block(pressure)
    psi = p_block.full_modes()  # (N_p, n_p)
    columns = scimba.xp.zeros((n_total, psi.shape[1]))
    columns = scimba.at(columns)[offsets[pressure] : offsets[pressure + 1]].set(psi)
    x = u_block.full_inner_product() if inner_product is None else inner_product
    n_mu = int(scimba.tree_util.tree_leaves(mus)[0].shape[0])
    out = []
    for j in range(n_mu):
        mu = _item(mus, j)
        problem.prepare(mu)
        free = problem.free(mu)[offsets[velocity] : offsets[velocity + 1]]
        rows = _coupling_columns(problem, mu, columns)
        bt_psi = rows[offsets[velocity] : offsets[velocity + 1]] * free[:, None]
        out.append(x.solve(bt_psi) * free[:, None])
    return scimba.xp.concatenate(out, axis=1)


def enrich(
    basis: StructuredReducedBasis,
    extra: scimba.xp.ndarray,
    block: int = 0,
    n_extra: int | None = None,
) -> StructuredReducedBasis:
    """``basis`` with block ``block`` enriched by the span of ``extra`` (eager).

    The part of ``extra`` orthogonal to the block (in its product) is
    compressed by a POD to ``n_extra`` modes and appended. A shared block
    (``u_c = Phi a_c``) receives the components of ``extra`` as scalar
    modes, so that the vector fields ``extra`` lie in its span.

    Args:
        basis: The structured basis.
        extra: ``(N_b, m)`` full vectors of the block's space.
        block: The block to enrich.
        n_extra: Modes added, at most the number of independent directions
            of ``extra`` outside the block (``k m`` for a shared block of
            ``k`` components); all of them if None.

    Returns:
        The enriched basis (other blocks unchanged).
    """
    old = basis.block(block)
    k = old.components
    pooled = _pool(extra, k)  # (n, k m) scalar fields for a shared block
    ip = old.inner_product
    rest = pooled - old.modes @ (old.modes.T @ ip.apply(pooled))
    rest = rest - old.modes @ (old.modes.T @ ip.apply(rest))
    builder = POD(r=1, inner_product=ip)
    _, singular = builder.decompose(rest)
    s = np.asarray(scimba.device_get(singular))
    rank = int(np.sum(s > RANK_RTOL * s[0])) if s.size and s[0] > 0 else 0
    n_extra = rank if n_extra is None else min(int(n_extra), rank)
    if n_extra == 0:
        return basis
    added = POD(r=n_extra, inner_product=ip).build(rest).modes
    modes = scimba.xp.concatenate([old.modes, added], axis=1)
    new = ReducedBasis(
        modes,
        ip,
        None,
        space=old.space,
        kind=old.kind,
        components=old.components,
    )
    blocks = list(basis.blocks)
    blocks[block] = new
    return StructuredReducedBasis(blocks)


def supremizer_enrichment(
    problem: Any,
    basis: StructuredReducedBasis,
    mus: Any,
    velocity: int = 0,
    pressure: int = 1,
    inner_product: InnerProduct | None = None,
    n_extra: int | None = None,
) -> StructuredReducedBasis:
    """The velocity block enriched with the supremizers of the pressure modes.

    Args:
        problem: The ``ParametricProblem``.
        basis: The structured basis (velocity and pressure blocks).
        mus: Parameters of the supremizers (see :func:`supremizers`).
        velocity: The velocity block.
        pressure: The pressure block.
        inner_product: ``X`` of the supremizers (full velocity DOFs); the
            velocity block's product if None.
        n_extra: Modes added (see :func:`enrich`).

    Returns:
        The enriched basis.
    """
    extra = supremizers(problem, basis, mus, velocity, pressure, inner_product)
    return enrich(basis, extra, velocity, n_extra)


def inf_sup_constant(
    rom: Any,
    mu: Any,
    velocity: int = 0,
    pressure: int = 1,
    velocity_product: InnerProduct | None = None,
    pressure_product: InnerProduct | None = None,
) -> scimba.xp.ndarray:
    """``beta_r(mu) = min_q max_v (B_r v . q) / (||v||_X ||q||_M)`` of a reduced model.

    ``B_r = Psi^T A_pu Phi_u``, read off the reduced operator (continuity
    rows, velocity columns); the norms are those of the full fields
    reconstructed from the reduced coefficients (Gram matrices of the modes).

    Args:
        rom: A ``LinearROM`` with a structured basis.
        mu: The parameter.
        velocity: The velocity block.
        pressure: The pressure block.
        velocity_product: ``X`` on the full velocity DOFs; the block's own if
            None (an energy product makes it the classical constant).
        pressure_product: ``M`` on the full pressure DOFs; the block's own if
            None.

    Returns:
        ``beta_r`` (0 when the pair is rank deficient).
    """
    b_r = rom.block(pressure, velocity, mu)
    phi_u = rom.basis.block(velocity).full_modes()
    psi = rom.basis.block(pressure).full_modes()
    xu = rom.basis.block(velocity).full_inner_product()
    xu = xu if velocity_product is None else velocity_product
    mp = rom.basis.block(pressure).full_inner_product()
    mp = mp if pressure_product is None else pressure_product
    g_u = phi_u.T @ xu.apply(phi_u)
    g_p = psi.T @ mp.apply(psi)
    # beta^2 = lambda_min(L_p^{-1} B G_u^{-1} B^T L_p^{-T}), G_p = L_p L_p^T
    l_p = scimba.xp.linalg.cholesky(0.5 * (g_p + g_p.T))
    s = scimba.xp.linalg.solve(g_u, b_r.T)
    m = b_r @ s
    m = scimba.scipy.linalg.solve_triangular(l_p, m, lower=True)
    m = scimba.scipy.linalg.solve_triangular(l_p, m.T, lower=True)
    lam = scimba.xp.linalg.eigvalsh(0.5 * (m + m.T))
    return scimba.xp.sqrt(scimba.xp.maximum(lam[0], 0.0))
