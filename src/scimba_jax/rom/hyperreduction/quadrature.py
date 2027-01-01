"""Empirical quadrature of the reduced terms (ECSW / EQP): a few weighted entities.

The reduced Galerkin operator and right-hand side are sums over the
entities ``e`` (cells, interior faces, boundary faces) of the mesh:
``K(mu) = sum_e K_e(mu)``, ``f(mu) = sum_e f_e(mu)``, with
``K_e = Phi^T A(D_e) Phi`` and ``f_e = Phi^T r(N_e)`` (``D_e``, ``N_e`` the
pointwise tangent and flux of entity ``e``, free rows only). An empirical
quadrature keeps a subset ``E`` and weights ``w_e >= 0``:
``K ~ sum_{e in E} w_e K_e``, ``f ~ sum_{e in E} w_e f_e``. The weights are
the nonnegative least-squares fit (``utils/nnls.py``) that reproduces ``K``
and ``f`` over the training parameters (energy-conserving sampling and
weighting, Farhat, Chapman and Avery, IJNME 102, 2015; the empirical
quadrature procedure of Yano and Patera, CMAME 344, 2019).

``K_e`` is linear in ``D_e``: ``K_e = <G_e, D_e>`` with
``G_e = d(Phi^T A(D) Phi) / dD_e``, read off the scheme's own assembly by
reverse differentiation (``assemble_from_tangents``,
``assemble_from_flux``): nothing is assembled twice and every scheme the
pointwise reading covers (FEM, DG, faces, several spaces) is covered.
Online, only the sampled entities are evaluated (``pointwise.entity_values``
on a sampled state: the lifting at their cells only), then contracted with
their ``G_e``: the cost does not depend on the mesh.

On a nonlinear manifold ``decode(z) = B phi(z)`` (stored ``B``, ``n`` features,
``r`` unknowns) the fit is made in the TANGENT space (Farhat's ECSW on the
reduced forces): the rows are the ``r`` entries of ``J^T r(N_e)`` and the
``r^2`` of ``J^T A(D_e) J`` at each training state, ``J = B T(z)`` the
manifold's tangent there, and not the ``n + n^2`` entries of ``B^T r`` and
``B^T A B`` (``n^2`` rows per state: 43 264 for ``n = 208``, a fit matrix of
53 GB on the course TP). The online stage is unchanged (the maps are those of
``B``, contracted with ``T(z)`` by the model); the weights reproduce what the
reduced equations in ``z`` read instead of every entry of the feature system.
A basis, or a linear manifold (replaced by its basis), keeps the fit on ``Phi``
(there ``J = Phi``: the same rows). Before assembling, the fit estimates its
memory and raises above ``max_fit_bytes``.
"""

from __future__ import annotations

import copy
import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.pointwise import (
    assemble_from_flux,
    assemble_from_tangents,
    entity_cells,
    entity_values,
    sample_plan,
    sampled_state,
)
from scimba_jax.rom.hyperreduction.base import (
    HyperReduction,
    TrainingData,
    closure_state,
    sampled_modes,
)
from scimba_jax.utils.nnls import nnls

#: Floats of one chunk of reduced maps ``(pairs, entities, entries)``.
CHUNK_FLOATS = 4_000_000

#: Arrays of the size of the fit matrix alive at the peak of the offline fit
#: (the columns of both parts, the absolute values of their scaling, the stacked
#: matrix, the QR's copy of it and ``Q``; measured: 20.5 GB of peak memory for
#: a 2.2 GB matrix before the columns were filled in place).
FIT_COPIES = 6

#: Relative singular value below which a direction of an entity's maps is
#: dropped (:func:`tangent_factors`). The maps come from pullbacks with a
#: rounding floor near 1e-13 (``matrix_rank``'s ``eps max(shape)`` kept it:
#: rank 10 instead of 2 on 801 DOFs) and the smallest true value met is
#: 1.8e-5; only the Newton matrix is factored, the residual stays exact.
TANGENT_RANK_RTOL = 1e-10


def _reduced_operator(
    scheme: Any, tangents: Any, phi: Any, free: Any, test: Any = None
) -> Any:
    """``T^T (free * A(D) Phi)``, ``T = Phi`` by default (linear in ``D``).

    The constrained rows drop. ``T`` is the test matrix: ``Phi`` for the
    Galerkin terms, the selection of the magic DOFs for a residual DEIM.
    """
    test = phi if test is None else test
    return test.T @ (free[:, None] * assemble_from_tangents(scheme, tangents)(phi))


def _reduced_rhs(
    scheme: Any, tangents: Any, phi: Any, free: Any, test: Any = None
) -> Any:
    """``T^T (free * r(N))``, ``T = Phi`` by default (linear in ``N``)."""
    test = phi if test is None else test
    return test.T @ (free * assemble_from_flux(scheme, tangents))


def _pullbacks(
    fn: Any, scheme: Any, template: Any, phi: Any, free: Any, cot: Any, test=None
):
    """``d <cot_p, fn(D)> / dD`` for every cotangent ``cot_p`` (a stack)."""
    _, pull = scimba.vjp(lambda t: fn(scheme, t, phi, free, test), template)
    return scimba.vmap(lambda c: pull(c)[0])(cot)


def _leaves(values: Any, part: str) -> list:
    """``[(group, leaf, array)]`` of one part (``N`` or the ``D`` per space)."""
    out = []
    for g, (n, d) in enumerate(values):
        if part == "N":
            out.append((g, -1, n))
        else:
            out += [(g, t, x) for t, x in enumerate(d) if x is not None]
    return out


def _flat(x: Any, lead: int) -> Any:
    return x.reshape(x.shape[:lead] + (int(np.prod(x.shape[lead:])),))


@functools.partial(scimba.jit, static_argnames=("part",))
def _contributions(
    scheme: Any,
    template: Any,
    batch: Any,
    phi: Any,
    free: Any,
    cot: Any,
    part: str,
    test: Any = None,
) -> tuple:
    """Per group ``(Ns, P, n_g)``: entry ``p`` of each entity's term at each mu."""
    fn = _reduced_operator if part == "D" else _reduced_rhs
    pulled = _pullbacks(fn, scheme, template, phi, free, cot, test)
    out = [None] * len(template.groups)
    for (g, _t, gx), (_, _, bx) in zip(
        _leaves(pulled.values, part), _leaves(batch.values, part)
    ):
        c = scimba.xp.einsum("pek,jek->jpe", _flat(gx, 2), _flat(bx, 2))
        out[g] = c if out[g] is None else out[g] + c
    return tuple(out)


@functools.partial(scimba.jit, static_argnames=("part",))
def _selected_maps(
    scheme: Any,
    template: Any,
    phi: Any,
    free: Any,
    cot: Any,
    picks: tuple,
    part: str,
    test: Any = None,
) -> tuple:
    """Per group, per leaf, ``(P, n_sel, k)``: the maps of the picked entities."""
    fn = _reduced_operator if part == "D" else _reduced_rhs
    pulled = _pullbacks(fn, scheme, template, phi, free, cot, test)
    return tuple(
        _flat(scimba.xp.take(gx, picks[g], axis=1), 2)
        for g, _t, gx in _leaves(pulled.values, part)
    )


def _n_cotangents(n: int, part: str, p: int | None = None) -> int:
    """The number of entries of ``K`` (``p n``) or ``f`` (``p``)."""
    p = n if p is None else p
    return p * n if part == "D" else p


def _cotangents(
    n: int, part: str, p: int | None = None, start: int = 0, step: int | None = None
) -> np.ndarray:
    """The unit cotangents ``start .. start + step`` of the entries of ``K`` or ``f``.

    ``p`` is the number of test columns (``n`` for the Galerkin terms). Rows
    past the last entry are zero (a padded last chunk). Built per chunk: the
    whole identity of the ``n^2`` entries of ``K`` is ``n^4`` floats (15 GB
    for ``n = 208``).
    """
    p = n if p is None else p
    size = _n_cotangents(n, part, p)
    step = size if step is None else step
    block = np.zeros((step, size))
    rows = np.arange(min(step, size - start))
    block[rows, start + rows] = 1.0
    return block.reshape((step, p, n) if part == "D" else (step, p))


def _chunks(total: int, per_pair: int) -> int:
    return max(1, min(total, CHUNK_FLOATS // max(per_pair, 1)))


def _per_pair_floats(template: Any, part: str, phi_shape: tuple = (0, 0)) -> int:
    """Floats one cotangent holds: its pullback and the backward pass' ``N x n``.

    The pullback of ``T^T (free * A(D) Phi)`` carries the ``(N, n)`` cotangent
    of ``A(D) Phi`` (twice: before and after the mask); counting only the
    output made the chunk of ``_maps`` 8.5 GB for ``N = 258``, ``n = 208``.
    """
    pulled = sum(int(np.prod(x.shape)) for _, _, x in _leaves(template.values, part))
    n_rows, n_cols = phi_shape
    return pulled + 2 * int(n_rows) * (int(n_cols) if part == "D" else 1)


def _training_columns(data: TrainingData, part: str) -> np.ndarray:
    """``(Ns, P, E)``: every entry of ``K`` (or ``f``) of every entity and mu."""
    n = int(data.phi.shape[1])
    size = _n_cotangents(n, part)
    step = _chunks(size, _per_pair_floats(data.template, part, data.phi.shape))
    n_mu = int(scimba.tree_util.tree_leaves(data.batch.values)[0].shape[0])
    n_total = sum(grp.n for grp in data.template.groups)
    # Filled in place: one array of the final size, no list of pieces to join.
    out = np.empty((n_mu, size, n_total))
    for start in range(0, size, step):
        block = _cotangents(n, part, start=start, step=step)
        pad = max(0, start + step - size)
        per_group = _contributions(
            data.scheme,
            data.template,
            data.batch,
            data.phi,
            data.free,
            scimba.xp.asarray(block),
            part=part,
        )
        _fill(out, (slice(None), slice(start, start + step - pad)), per_group, data)
    return out


def _fill(out: np.ndarray, where: tuple, per_group: tuple, data: TrainingData) -> None:
    """Write the per-group ``(rows, P, n_g)`` blocks into ``out[where]`` (in place)."""
    first = 0
    for grp, c in zip(data.template.groups, per_group):
        target = out[where + (slice(first, first + grp.n),)]
        if c is None:
            target[...] = 0.0
        else:
            c = np.asarray(scimba.device_get(c))
            target[...] = c[: target.shape[0], : target.shape[1]]
        first += grp.n


def tangent_route(data: TrainingData) -> bool:
    """Whether the fit reads the terms in the tangent space of a nonlinear manifold.

    True for the data of a model on a nonlinear manifold with stored modes
    (``phi`` is its feature basis ``B``): the rows of the fit are then the
    ``r^2 + r`` entries of ``J^T A(D_e) J`` and ``J^T r(N_e)`` at each training
    state, ``J = B T(z)``, instead of the ``n^2 + n`` entries of ``B^T A B`` and
    ``B^T r``. False for a basis (or a linear manifold, replaced by its basis
    before the fit) and for the proxy basis of a manifold without modes.

    Args:
        data: The training data.

    Returns:
        The flag.
    """
    manifold = data.manifold
    return bool(
        manifold is not None
        and not data.linear
        and data.coefficients is not None
        and data.phi is not None
        and getattr(manifold, "has_stored_modes", False)
        and not getattr(manifold, "is_linear", False)
        and int(data.phi.shape[1]) == int(manifold.n_features)
    )


@functools.partial(scimba.jit, static_argnames=("part",))
def _tangent_contributions(
    scheme: Any,
    template: Any,
    values: Any,
    tangents: Any,
    free: Any,
    cot: Any,
    part: str,
) -> tuple:
    """Per group ``(S, P, n_g)``: entry ``p`` of ``J_s^T (term of e) [J_s]`` per state.

    ``tangents`` ``(S, N, r)`` and ``values`` (leading axis ``S``) are those
    of the same states: the pullback is taken with ``Phi = J_s`` and
    contracted with the pointwise data of state ``s`` only.
    """
    fn = _reduced_operator if part == "D" else _reduced_rhs

    def one(tangent: Any, vals: Any) -> tuple:
        pulled = _pullbacks(fn, scheme, template, tangent, free, cot)
        out = [None] * len(template.groups)
        for (g, _t, gx), (_, _, bx) in zip(
            _leaves(pulled.values, part), _leaves(vals, part)
        ):
            c = scimba.xp.einsum("pek,ek->pe", _flat(gx, 2), _flat(bx, 1))
            out[g] = c if out[g] is None else out[g] + c
        return tuple(out)

    return scimba.vmap(one)(tangents, values)


@scimba.jit
def _take_rows(values: Any, index: Any) -> Any:
    """The rows ``index`` of every leaf (one program, not one per leaf)."""
    return scimba.tree_util.tree_map(lambda x: x[index], values)


@scimba.jit
def _tangent_matrices(manifold: Any, z: Any) -> Any:
    """``(S, N, r)``: the tangent ``J`` at every ``z`` (one program, not eager)."""
    return scimba.vmap(lambda zz: manifold.tangent(zz).matrix())(z)


def _tangent_columns(data: TrainingData, part: str) -> np.ndarray:
    """``(S, P, E)``: every entry of ``J^T A(D_e) J`` (or ``J^T r(N_e)``) per state.

    ``J = d decode / dz`` at the training state's ``z`` (the manifold's own
    tangent), ``P = r^2`` (or ``r``): the contributions of each entity to the
    reduced Galerkin Jacobian (residual) in ``z``, up to the second-order term
    ``sum_s rho_s d^2 phi_s / dz^2`` that the fit of ``rho`` covers.
    """
    manifold = data.manifold
    z = np.asarray(data.coefficients)
    n_states = int(z.shape[0])
    cot = scimba.xp.asarray(_cotangents(int(manifold.n_reduced), part))
    shape = (int(data.phi.shape[0]), int(manifold.n_reduced))
    per_state = int(cot.shape[0]) * _per_pair_floats(data.template, part, shape)
    step = _chunks(n_states, per_state)
    n_total = sum(grp.n for grp in data.template.groups)
    out = np.empty((n_states, int(cot.shape[0]), n_total))
    for start in range(0, n_states, step):
        # The last chunk repeats the last state: one program for every chunk.
        index = np.minimum(np.arange(start, start + step), n_states - 1)
        values = _take_rows(data.batch.values, scimba.xp.asarray(index))
        tangents = _tangent_matrices(manifold, scimba.xp.asarray(z[index]))
        per_group = _tangent_contributions(
            data.scheme,
            data.template,
            values,
            tangents,
            data.free,
            cot,
            part=part,
        )
        rows = min(step, n_states - start)
        # both leading axes: _fill slices the entities on the next one
        _fill(out, (slice(start, start + rows), slice(None)), per_group, data)
    return out


def _maps(data: TrainingData, part: str, picks: tuple, test: Any = None) -> dict:
    """``{(group, leaf): (n_sel, p, n, k) or (n_sel, p, k)}`` of the picked entities.

    ``p`` is the number of test columns (``T = Phi`` by default, ``p = n``).
    """
    n = int(data.phi.shape[1])
    p = n if test is None else int(test.shape[1])
    size = _n_cotangents(n, part, p)
    step = _chunks(size, _per_pair_floats(data.template, part, data.phi.shape))
    pieces: dict = {}
    jpicks = tuple(scimba.xp.asarray(p, dtype=int) for p in picks)
    for start in range(0, size, step):
        block = _cotangents(n, part, p, start=start, step=step)
        pad = max(0, start + step - size)
        out = _selected_maps(
            data.scheme,
            data.template,
            data.phi,
            data.free,
            scimba.xp.asarray(block),
            jpicks,
            part=part,
            test=test,
        )
        keys = [(g, t) for g, t, _ in _leaves(data.template.values, part)]
        for key, value in zip(keys, out):
            pieces.setdefault(key, []).append(value[: step - pad])
    maps = {}
    for key, chunks in pieces.items():
        full = scimba.xp.concatenate(chunks, axis=0)  # (P, n_sel, k)
        shape = (p, n) if part == "D" else (p,)
        full = full.reshape(shape + full.shape[1:])
        maps[key] = scimba.xp.moveaxis(full, -2, 0)  # (n_sel, *shape, k)
    return maps


def _sampled_values(scheme: Any, state: Any, group: Any, picks: np.ndarray) -> tuple:
    """``(N, D)`` of the picked entities of one group on ``state`` (vmapped)."""
    return scimba.vmap(lambda e: entity_values(scheme, group, e, state=state))(
        scimba.xp.asarray(picks)
    )


def entity_sums(
    scheme: Any,
    state: Any,
    groups: tuple,
    entities: tuple,
    weights: tuple | None,
    maps_d: tuple,
    maps_n: tuple,
    shape: tuple,
) -> tuple:
    """``sum_e w_e <G_e, D_e>`` and ``sum_e w_e <H_e, N_e>`` over sampled entities.

    Every sampled entity is evaluated alone on ``state`` (one entity
    program each, ``pointwise.entity_values``), then contracted with its
    maps ``G_e`` (of ``D``) and ``H_e`` (of ``N``).

    Args:
        scheme: The scheme of the parameter.
        state: A ``sampled_state`` (or a full state) of the scheme.
        groups: The ``EntityGroup`` of the pointwise data.
        entities: Per group, numpy indices of the sampled entities (static).
        weights: Per group ``(n_sel,)`` weights, or None (all 1).
        maps_d: Per group, per trial space, ``(n_sel, p, n, k)`` or None.
        maps_n: Per group ``(n_sel, p, k)`` or None.
        shape: ``(p, n)``: test and trial sizes.

    Returns:
        ``(K (p, n), f (p,))``.
    """
    p, n = shape
    k = scimba.xp.zeros((p, n))
    f = scimba.xp.zeros(p)
    for g, picks in enumerate(entities):
        if not picks.size:
            continue
        n_values, d_values = _sampled_values(scheme, state, groups[g], picks)
        w = scimba.xp.ones(picks.size) if weights is None else weights[g]
        if maps_n[g] is not None:
            f = f + scimba.xp.einsum("e,eak,ek->a", w, maps_n[g], _flat(n_values, 1))
        for t, d in enumerate(d_values):
            g_map = maps_d[g][t]
            if d is None or g_map is None:
                continue
            k = k + scimba.xp.einsum("e,eabk,ek->ab", w, g_map, _flat(d, 1))
    return k, f


def _row_space(blocks: np.ndarray) -> tuple:
    """Per entity an orthonormal basis of the columns of ``blocks`` ``(E, n, m)``.

    Returns ``(U (E, n, rho), rho)``, ``rho`` the largest rank over the
    entities at the relative tolerance ``TANGENT_RANK_RTOL``.
    """
    u, s, _ = np.linalg.svd(blocks, full_matrices=False)
    tol = s[:, :1] * TANGENT_RANK_RTOL
    rho = max(1, int((s > tol).sum(axis=1).max()))
    return u[:, :, :rho], rho


def tangent_factors(maps_d: tuple, maps_n: tuple, n: int) -> tuple | None:
    """The maps ``G_e`` factored on each entity's own columns (eager, offline).

    ``G_e = Q_e C_e Q_e^T`` (contracted with ``D_e``): ``Q_e`` an orthonormal
    basis of the test and trial sides of every ``G_e`` and of ``H_e`` (the rows
    of ``B`` on the entity's DOFs, ``B_e^T`` up to a fixed change of basis),
    ``C_e`` ``(rho, rho, k)`` the local core. Online ``T^T G_e T = (Q_e^T T)^T
    C_e (Q_e^T T)`` costs ``rho n r`` instead of ``n^2 k`` (notes
    ``manifold_time_m4.md``).

    Args:
        maps_d: Per group, per trial space, ``(n_sel, n, n, k)`` or None.
        maps_n: Per group ``(n_sel, n, k)`` or None.
        n: The number of features.

    Returns:
        Per group ``(Q, (C or None per space))``, ``Q`` the ``(n, n_sel rho)``
        columns of every ``Q_e`` side by side (None without maps), or None when
        some entity's rank is ``n`` (no gain).
    """
    out = []
    for g_maps, h_map in zip(maps_d, maps_n):
        live = [np.asarray(m) for m in g_maps if m is not None]
        sides = [h_map] if h_map is not None else []
        for m in live:
            sides.append(m.reshape(m.shape[:2] + (-1,)))
            sides.append(np.moveaxis(m, 2, 1).reshape(m.shape[:2] + (-1,)))
        if not sides:
            out.append(None)
            continue
        q, rho = _row_space(np.concatenate([np.asarray(x) for x in sides], axis=2))
        if rho >= n:
            return None
        cores = tuple(
            None
            if m is None
            else scimba.xp.asarray(np.einsum("eak,eabq,ebs->eksq", q, m, q))
            for m in (None if m is None else np.asarray(m) for m in g_maps)
        )
        # (n, n_sel * rho): Q_e^T T of every entity is one product online
        columns = np.moveaxis(q, 0, 1).reshape(n, -1)
        out.append((scimba.xp.asarray(columns), cores))
    return tuple(out)


def entity_sums_tangent(
    scheme: Any,
    state: Any,
    groups: tuple,
    entities: tuple,
    weights: tuple,
    maps_n: tuple,
    factors: tuple,
    tangent: Any,
) -> tuple:
    """``sum_e w_e <H_e, N_e>`` and ``T^T (sum_e w_e <G_e, D_e>) T`` per entity.

    The Jacobian is assembled on each entity's tangent columns ``Q_e^T T``
    (:func:`tangent_factors`), never in the ``n`` features.

    Args:
        scheme: The scheme of the parameter.
        state: A ``sampled_state`` of the scheme.
        groups: The ``EntityGroup`` of the pointwise data.
        entities: Per group, numpy indices of the sampled entities (static).
        weights: Per group ``(n_sel,)`` weights.
        maps_n: Per group ``(n_sel, n, k)`` or None.
        factors: The output of :func:`tangent_factors`.
        tangent: ``T``, ``(n, r)``.

    Returns:
        ``(f (n,), T^T K T (r, r))``.
    """
    n, r = tangent.shape
    k = scimba.xp.zeros((r, r))
    f = scimba.xp.zeros(n)
    for g, picks in enumerate(entities):
        if not picks.size:
            continue
        n_values, d_values = _sampled_values(scheme, state, groups[g], picks)
        w = weights[g]
        if maps_n[g] is not None:
            f = f + scimba.xp.einsum("e,eak,ek->a", w, maps_n[g], _flat(n_values, 1))
        if factors[g] is None:
            continue
        columns, cores = factors[g]
        # Q_e^T T of every entity (r, n_sel * rho); the rho x rho products are
        # written elementwise (batched tiny dots were 2x slower, notes)
        local_t = tangent.T @ columns
        for d, core in zip(d_values, cores):
            if d is None or core is None:
                continue
            wd = w[:, None] * _flat(d, 1)
            local = (core * wd[:, None, None, :]).sum(-1)  # (n_sel, rho, rho)
            rows = local_t.reshape((r,) + local.shape[:2])
            left = (rows[:, :, :, None] * local[None]).sum(2)  # (r, n_sel, rho)
            k = k + left.reshape(r, -1) @ local_t.T
    return f, k


class EmpiricalQuadrature(HyperReduction):
    """A weighted subset of the entities (ECSW / EQP), weights from an NNLS fit.

    Args:
        n_entities: Largest number of sampled entities (cells and faces of
            all groups together; static); all the entities if None.
        tol: Relative residual of the fit over the training parameters
            (operator and right-hand side entries, each parameter's ``K`` and
            ``f`` scaled to norm 1) at which the selection stops.
        full: Every entity with weight 1, no fit: the unreduced reduced
            model, evaluated entity by entity (a reference).
        max_iter: Cap on the NNLS outer iterations; ``3 n_entities`` if None.
        max_fit_bytes: Largest memory of the offline fit matrix (its rows,
            ``samples x (P_D + P_N)``, times the entities, times 8 bytes, times
            the ``FIT_COPIES`` arrays of its size alive at the peak); above it
            :meth:`fit` raises a ``ValueError`` before assembling anything.

    On a nonlinear manifold with stored modes the rows are the entries of the
    reduced residual ``J^T R_e`` and Jacobian ``J^T A_e J`` in ``z`` (tangent
    space, ``P = r + r^2``), not those of the feature system (``n + n^2``):
    see the module docstring.
    """

    def __init__(
        self,
        n_entities: int | None = None,
        tol: float = 1e-10,
        full: bool = False,
        max_iter: int | None = None,
        max_fit_bytes: float = 2e9,
    ):
        self.n_entities = None if n_entities is None else int(n_entities)
        self.tol = float(tol)
        self.full = bool(full)
        self.max_iter = None if max_iter is None else int(max_iter)
        self.max_fit_bytes = float(max_fit_bytes)
        self.groups = ()
        self.entities = ()
        self.weights = ()
        self.maps_d = ()
        self.maps_n = ()
        self.n_reduced = 0
        self.plan = None
        self.modes = None
        self.tangent_maps = None
        self.fit_residual = None
        self._fitted = False

    def _new(self) -> "EmpiricalQuadrature":
        """An unfitted copy with the same hyper-parameters (subclasses extend it).

        Returns:
            The copy.
        """
        return EmpiricalQuadrature(
            self.n_entities, self.tol, self.full, self.max_iter, self.max_fit_bytes
        )

    # -- offline --------------------------------------------------------------
    def fit(self, data: TrainingData) -> "EmpiricalQuadrature":
        """The entities, weights and reduced maps (eager).

        Args:
            data: The training data.

        Returns:
            The fitted copy.

        On the data of a nonlinear model (``data.linear`` False) the rows are
        the entity contributions to the reduced residual and Jacobian at the
        training states, and the fitted copy keeps the rows of ``Phi`` on the
        closure of the sample (:meth:`galerkin` reads the state there).

        Raises:
            NotImplementedError: For LSPG or a residual norm (they need the
                residual in ``X^{-1}``, which is not a sum of entity terms).
        """
        if data.projection != "galerkin" or data.residual_norm:
            raise NotImplementedError(
                "EmpiricalQuadrature reproduces the Galerkin terms entity by "
                "entity; the LSPG normal equations and the residual norm "
                "involve X^{-1}, which is not a sum over entities: use "
                "OperatorEIM for them"
            )
        groups = tuple(data.template.groups)
        sizes = [g.n for g in groups]
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        n_total = int(offsets[-1])
        if self.full:
            weights = np.ones(n_total)
            residual = 0.0
        else:
            weights, residual = self._weights(data, n_total)
        picks = tuple(
            np.nonzero(weights[offsets[g] : offsets[g + 1]] > 0.0)[0]
            for g in range(len(groups))
        )
        weights_by_group = tuple(
            scimba.xp.asarray(weights[offsets[g] : offsets[g + 1]][p])
            for g, p in enumerate(picks)
        )
        return self._read(data, picks, weights_by_group, residual)

    def _read(
        self, data: TrainingData, picks: tuple, weights: tuple, residual: float
    ) -> "EmpiricalQuadrature":
        """The fitted copy of picked entities and weights, maps read on ``data.phi``."""
        groups = tuple(data.template.groups)
        out = self._new()
        out.groups = groups
        out.entities = picks
        out.weights = weights
        maps_d, maps_n = _maps(data, "D", picks), _maps(data, "N", picks)
        out.maps_d = tuple(
            tuple(maps_d.get((g, t)) for t in range(len(data.template.values[g][1])))
            for g in range(len(groups))
        )
        out.maps_n = tuple(maps_n.get((g, -1)) for g in range(len(groups)))
        out.n_reduced = int(data.phi.shape[1])
        cells = [entity_cells(data.scheme, groups[g], p) for g, p in enumerate(picks)]
        out.plan = sample_plan(data.scheme, np.concatenate(cells))
        if not data.linear:
            out.modes = sampled_modes(data.scheme, out.plan, data.phi)
        if tangent_route(data):
            out.tangent_maps = tangent_factors(out.maps_d, out.maps_n, out.n_reduced)
        out.fit_residual = float(residual)
        out._fitted = True
        return out

    def retarget(self, data: TrainingData) -> "EmpiricalQuadrature":
        """The same entities and weights, maps and sampled rows read on ``data.phi``.

        Args:
            data: The training data whose ``phi`` is the new trial matrix.

        Returns:
            The fitted copy.
        """
        return self._read(data, self.entities, self.weights, self.fit_residual or 0.0)

    def _weights(self, data: TrainingData, n_total: int) -> tuple:
        """The NNLS weights over all entities and the relative fit residual."""
        self._check_fit_size(data, n_total)
        rows = [x.reshape(-1, n_total) for x in self._scaled_columns(data)]
        c = np.concatenate(rows)
        b = c.sum(axis=1)
        if c.shape[0] > n_total:
            q, r = np.linalg.qr(c)
            c, b = r, q.T @ b
        result = _nnls(
            scimba.xp.asarray(c),
            scimba.xp.asarray(b),
            self.n_entities,
            self.tol,
            self.max_iter,
        )
        weights = np.asarray(scimba.device_get(result.x))
        return weights, float(result.residual)

    def _check_fit_size(self, data: TrainingData, n_total: int) -> None:
        """Raise before assembling a fit matrix above ``max_fit_bytes``."""
        samples = int(scimba.tree_util.tree_leaves(data.batch.values)[0].shape[0])
        tangent = tangent_route(data)
        p = int(data.manifold.n_reduced if tangent else data.phi.shape[1])
        rows = samples * (p * p + p)
        size = float(rows) * n_total * 8 * FIT_COPIES
        if size <= self.max_fit_bytes:
            return
        what = (
            f"(r^2 + r) = {p * p + p} entries of the reduced Jacobian and "
            f"residual in z (tangent space)"
            if tangent
            else f"(n^2 + n) = {p * p + p} entries of the reduced operator and "
            f"right-hand side on the {p} columns of phi"
        )
        raise ValueError(
            f"EmpiricalQuadrature: the NNLS fit would assemble a {rows} x "
            f"{n_total} matrix of entity contributions ({samples} training "
            f"samples x {what}), about {size / 1e9:.1f} GB with its "
            f"{FIT_COPIES} copies at the peak, above max_fit_bytes="
            f"{self.max_fit_bytes:.3g}. Remedies: fewer training snapshots "
            f"(or n_iterates), fewer columns (on a nonlinear manifold, give "
            f"stored modes B so that the fit is made in the tangent space, "
            f"r^2 + r rows per state), ResidualDEIM (its fit does not grow "
            f"with n^2), or a larger max_fit_bytes if the memory is there."
        )

    @staticmethod
    def _scaled_columns(data: TrainingData) -> list:
        """Per part (``D``, ``N``) the ``(S, P, E)`` entity contributions, scaled.

        ``S`` training samples (parameters, or states of a nonlinear model),
        ``P`` entries of ``K`` (or ``f``), ``E`` entities of all groups.
        Each sample's block is scaled to norm 1 (the norm of its sum for a
        linear model, of the sum of the absolute contributions otherwise).
        On a nonlinear manifold with stored modes (:func:`tangent_route`)
        ``P`` counts the entries of ``J^T A_e J`` (``r^2``) and ``J^T r_e``
        (``r``) at each state.
        """
        read = _tangent_columns if tangent_route(data) else _training_columns
        out = []
        for part in ("D", "N"):
            columns = read(data, part)  # (Ns, P, E)
            target = columns.sum(axis=2, keepdims=True)
            if data.linear:
                scale = np.sqrt((target**2).sum(axis=1, keepdims=True))
            else:
                # At a training state near the solution the reduced residual
                # (the sum) is small: scaling by it would amplify round-off.
                # The gross size of the contributions is used instead.
                gross = np.abs(columns).sum(axis=2, keepdims=True)
                scale = np.sqrt((gross**2).sum(axis=1, keepdims=True))
            ok = scale > 1e-300 * max(float(scale.max()), 1e-300)
            # In place (the same values as np.where(ok, columns / scale, 0)):
            # one array of the size of the fit less at the peak.
            np.divide(columns, np.where(ok, scale, 1.0), out=columns)
            columns[~ok[:, 0, 0]] = 0.0
            out.append(columns)
        return out

    def online(self) -> "EmpiricalQuadrature":
        """The same object without the fit's residual (a float for the aux_data).

        A float that only reports the fit made two models fitted on other
        snapshots (the same sampled entities) two treedefs, hence a
        recompilation.

        Returns:
            A copy whose ``fit_residual`` is None.
        """
        out = copy.copy(self)
        out.fit_residual = None
        return out

    # -- online ---------------------------------------------------------------
    def entity_weights(self, mu: Any) -> tuple:
        """The weights of the sampled entities, per group.

        A learned quadrature (the plan's H2) overrides this method: the same
        entities and maps, the weights from a model of ``mu`` (a softplus
        keeps them nonnegative).

        Args:
            mu: The parameter.

        Returns:
            One ``(n_sel,)`` array per group.
        """
        return self.weights

    def linear_system(self, problem: Any, mu: Any) -> tuple:
        """``K = sum_e w_e <G_e, D_e(mu)>``, ``f = sum_e w_e <H_e, N_e(mu)>``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.

        Returns:
            ``((n, n), (n,))``.
        """
        scheme = problem.scheme(mu)
        return self._entity_sums(scheme, mu, sampled_state(scheme, self.plan))

    def _entity_sums(self, scheme: Any, mu: Any, state: Any) -> tuple:
        """``sum_e w_e <G_e, D_e>`` and ``sum_e w_e <H_e, N_e>`` on a state."""
        n = self.n_reduced
        return entity_sums(
            scheme,
            state,
            self.groups,
            self.entities,
            self.entity_weights(mu),
            self.maps_d,
            self.maps_n,
            (n, n),
        )

    def galerkin(self, problem: Any, mu: Any, a: Any = None) -> tuple:
        """The reduced Galerkin residual at ``a`` and its Jacobian.

        Fitted on a nonlinear model: the state ``lifting + Phi a`` is built
        on the closure of the sample only (the rows of ``Phi`` there and the
        Dirichlet data at its constrained nodes), the sampled entities read
        their ``N`` and ``D`` on it, and ``r = sum_e w_e <H_e, N_e>``,
        ``J = sum_e w_e <G_e, D_e>`` (the exact derivative of ``r``: ``H``
        and ``G`` are the pullbacks of the same assembly).

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``, or None (zero).

        Returns:
            ``(r (n,), J (n, n))``.
        """
        if self.modes is None:
            return super().galerkin(problem, mu, a)
        if a is None:
            a = scimba.xp.zeros(self.n_reduced)
        scheme = problem.scheme(mu)
        state = sampled_state(scheme, self.plan, closure_state(self.modes, a))
        k, f = self._entity_sums(scheme, mu, state)
        return f, k

    def galerkin_tangent(self, problem: Any, mu: Any, a: Any, tangent: Any) -> tuple:
        """The residual at ``a`` and ``T^T J T``, assembled on the entities' columns.

        Fitted in the tangent space of a manifold (:func:`tangent_route`): each
        sampled entity contributes ``(U_e^T T)^T C_e(D_e) (V_e^T T)``
        (:func:`tangent_factors`), so the Jacobian never has the size of the
        features. Otherwise :meth:`galerkin` then ``T^T J T``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``, the features ``phi(z)``.
            tangent: ``(n, r)``, ``T = d phi / dz``.

        Returns:
            ``(r (n,), T^T J T (r, r))``.
        """
        if self.tangent_maps is None:
            return super().galerkin_tangent(problem, mu, a, tangent)
        scheme = problem.scheme(mu)
        state = sampled_state(scheme, self.plan, closure_state(self.modes, a))
        return entity_sums_tangent(
            scheme,
            state,
            self.groups,
            self.entities,
            self.entity_weights(mu),
            self.maps_n,
            self.tangent_maps,
            tangent,
        )

    def n_entity_programs(self) -> int:
        """Entity programs per online call: the sampled entities.

        Returns:
            The count.
        """
        return int(sum(p.size for p in self.entities))

    def report(self) -> dict:
        """The sampled entities per kind, the fit residual, the closure size.

        Returns:
            A dict.
        """
        per_kind: dict = {}
        for group, picks in zip(self.groups, self.entities):
            per_kind[group.kind] = per_kind.get(group.kind, 0) + int(picks.size)
        return {
            "hyper_reduction": "EmpiricalQuadrature",
            "entities": per_kind,
            "entity_programs": self.n_entity_programs(),
            "fit_residual": self.fit_residual,
            "closure_cells": self.plan.n_cells,
        }


def _nnls(c: Any, b: Any, m: int | None, tol: float, max_iter: int | None) -> Any:
    return _nnls_jit(c, b, scimba.xp.asarray(tol), m=m, max_iter=max_iter)


def _nnls_body(c: Any, b: Any, tol: Any, m: Any, max_iter: Any) -> Any:
    return nnls(c, b, max_nonzeros=m, tol=tol, max_iter=max_iter)


_nnls_jit = scimba.jit(_nnls_body, static_argnames=("m", "max_iter"))
