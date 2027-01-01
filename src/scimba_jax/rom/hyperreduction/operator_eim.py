"""Empirical interpolation of the pointwise tangents and flux of a parametric scheme.

:class:`OperatorEIM` is the hyper-reduction object (``hyperreduction/base.py``)
built on it: the reduced terms ``Phi^T A(Xi_q) Phi`` and ``Phi^T r(Z_l)``
offline, the coefficients read at the magic points online.

The tangent ``D(mu)`` and the flux ``N(mu)`` (at the zero DOFs) at every
quadrature point are flattened kind by kind (cells, interior faces, boundary
faces): ``kappa_k(mu)``. Entries that do not move with ``mu`` form a constant
part ``kappa_k^0``; the rest gets a collateral basis ``Xi_k`` with DEIM
indices ``P_k`` (``hyperreduction/collateral.py``):
``kappa_k(mu) ~ kappa_k^0 + Xi_k B_k^{-1} kappa_k(mu)[P_k]``. Online, the
entries at ``P_k`` are read entity by entity (only the cells or faces that
hold them), so the cost does not grow with the mesh.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.pointwise import (
    KINDS,
    PointwiseTangents,
    assemble_from_flux,
    assemble_from_tangents,
    entity_cells,
    entity_values,
    make_state,
    sample_plan,
    sampled_state,
)
from scimba_jax.rom.basis import energy_rank
from scimba_jax.rom.hyperreduction.base import HyperReduction, TrainingData
from scimba_jax.rom.hyperreduction.collateral import CollateralBasis
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: The two pointwise fields: the tangent ``D`` and the flux ``N``.
PARTS = ("D", "N")

#: Relative change below which an entry is constant in ``mu``.
CONSTANT_RTOL = 1e-12

#: Relative singular value below which the spectrum is at round-off.
EXACT_RTOL = 1e-10


@dataclass(frozen=True)
class Segment:
    """Where one leaf of the pointwise data sits in a kind's flat vector.

    Args:
        group: The group's index in ``PointwiseTangents.groups``.
        leaf: ``-1`` for ``N``, ``t`` for ``D[t]``.
        n: Number of entities of the group.
        rest: The leaf's shape after the entity axis.
        offset: First index of the leaf in the kind's vector.
    """

    group: int
    leaf: int
    n: int
    rest: tuple
    offset: int

    @property
    def per_entity(self) -> int:
        """Entries per entity.

        Returns:
            ``prod(rest)``.
        """
        return int(np.prod(self.rest)) if self.rest else 1

    @property
    def size(self) -> int:
        """Entries of the leaf.

        Returns:
            ``n * per_entity``.
        """
        return self.n * self.per_entity


def _leaf(values: tuple, segment: Segment) -> Any:
    n, d = values[segment.group]
    return n if segment.leaf < 0 else d[segment.leaf]


def segments(template: PointwiseTangents, kind: str, part: str) -> tuple:
    """The segments of one kind and part, in a fixed order.

    Args:
        template: Pointwise data of one parameter (arrays or shapes).
        kind: One of ``KINDS``.
        part: ``"D"`` or ``"N"``.

    Returns:
        A tuple of :class:`Segment` (empty if the kind is absent).
    """
    out, offset = [], 0
    for g in template.kind(kind):
        n, d = template.values[g]
        leaves = [(-1, n)] if part == "N" else list(enumerate(d))
        for t, leaf in leaves:
            if leaf is None:
                continue
            shape = tuple(leaf.shape)
            seg = Segment(g, t, shape[0], shape[1:], offset)
            out.append(seg)
            offset += seg.size
    return tuple(out)


def kind_vector(values: tuple, segs: tuple, batched: bool = False) -> Any:
    """The flat vector of one kind and part.

    Args:
        values: ``PointwiseTangents.values``.
        segs: Its :func:`segments`.
        batched: The leaves carry a leading batch axis.

    Returns:
        ``(L,)``, or ``(B, L)`` when batched.
    """
    parts = []
    for seg in segs:
        leaf = _leaf(values, seg)
        parts.append(leaf.reshape(leaf.shape[0], -1) if batched else leaf.reshape(-1))
    return scimba.xp.concatenate(parts, axis=-1)


def from_kind_vectors(template: PointwiseTangents, vectors: dict) -> PointwiseTangents:
    """Pointwise data that are zero but for the given kinds and parts.

    Args:
        template: Pointwise data of one parameter (its shapes and absent
            leaves are kept).
        vectors: ``{(kind, part): (L,) vector}``.

    Returns:
        The ``PointwiseTangents``.
    """
    values = [
        [
            scimba.xp.zeros(n.shape),
            [None if t is None else scimba.xp.zeros(t.shape) for t in d],
        ]
        for n, d in template.values
    ]
    for (kind, part), vector in vectors.items():
        for seg in segments(template, kind, part):
            leaf = vector[seg.offset : seg.offset + seg.size].reshape(
                (seg.n,) + seg.rest
            )
            if seg.leaf < 0:
                values[seg.group][0] = leaf
            else:
                values[seg.group][1][seg.leaf] = leaf
    return template.with_values(tuple((n, tuple(d)) for n, d in values))


def sample(
    problem: Any,
    mu: Any,
    groups: tuple,
    segs: tuple,
    indices: Any,
    state: Any = None,
) -> scimba.xp.ndarray:
    """Entries of a kind's vector at ``indices``, read entity by entity.

    For every segment, the entity holding each index is evaluated alone
    (``pointwise.entity_values``); the cost is ``len(indices)`` entities per
    segment, whatever the mesh.

    Args:
        problem: The ``ParametricProblem``.
        mu: The parameter (may be traced).
        groups: The ``EntityGroup`` of the pointwise data.
        segs: The kind's segments.
        indices: ``(m,)`` integer indices (may be traced).
        state: What the entities read: a ``pointwise.sampled_state`` of the
            cells of the magic entities (no full-size vector), or None (the
            full zero DOFs, the lifting built on every DOF).

    Returns:
        ``(m,)``.
    """
    scheme = problem.scheme(mu)
    if state is None:
        state = make_state(scheme, None)
    out = scimba.xp.zeros(indices.shape)
    for seg in segs:
        group = groups[seg.group]
        local = indices - seg.offset
        inside = (local >= 0) & (local < seg.size)
        local = scimba.xp.clip(local, 0, seg.size - 1)
        entity = local // seg.per_entity
        rest = local % seg.per_entity

        def one(e, r, _group=group, _seg=seg):
            values = ((entity_values(scheme, _group, e, state=state)),)
            leaf = _leaf(values, Segment(0, _seg.leaf, 1, _seg.rest, 0))
            return leaf.reshape(-1)[r]

        out = scimba.xp.where(inside, scimba.vmap(one)(entity, rest), out)
    return out


class KindInterpolation(ScimbaPytree):
    """The interpolation of one kind and part: constant part, modes, DEIM data.

    Args:
        kind: The entity kind.
        part: ``"D"`` or ``"N"``.
        segs: The kind's segments (static).
        constant: ``(L,)``, the entries that do not move with ``mu`` (zero
            elsewhere).
        basis: The ``CollateralReducedBasis`` of the varying entries, or None
            (nothing varies).
        exact: Whether the spectrum dropped to round-off (an exact affine
            decomposition).
    """

    def __init__(
        self,
        kind: str,
        part: str,
        segs: tuple,
        constant: Any,
        basis: Any,
        exact: bool,
    ):
        self.kind = kind
        self.part = part
        self.segs = tuple(segs)
        self.constant = constant
        self.basis = basis
        self.exact = bool(exact)

    @property
    def m(self) -> int:
        """Number of interpolation terms.

        Returns:
            ``m`` (0 when nothing varies).
        """
        return 0 if self.basis is None else self.basis.r

    def coefficients(
        self, problem: Any, mu: Any, groups: tuple, state: Any = None
    ) -> Any:
        """``B^{-1} kappa(mu)[P]``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            groups: The ``EntityGroup`` of the pointwise data.
            state: What the entities read (see :func:`sample`).

        Returns:
            ``(m,)``.
        """
        if self.basis is None:
            return scimba.xp.zeros((0,))
        values = sample(problem, mu, groups, self.segs, self.basis.indices, state)
        return self.basis.interpolation_coefficients(values)

    def magic_entities(self) -> list:
        """The entities holding the magic indices, per segment (eager).

        Returns:
            ``[(group, entities), ...]``, numpy entity indices.
        """
        if self.basis is None:
            return []
        indices = np.asarray(scimba.device_get(self.basis.indices)).reshape(-1)
        out = []
        for seg in self.segs:
            local = indices - seg.offset
            inside = (local >= 0) & (local < seg.size)
            if inside.any():
                out.append((seg.group, local[inside] // seg.per_entity))
        return out


def build_interpolation(
    kind: str,
    part: str,
    segs: tuple,
    kappa: scimba.xp.ndarray,
    m: int | None = None,
    tol: float = 1e-14,
) -> KindInterpolation:
    """The interpolation of one kind and part from its training vectors (eager).

    Args:
        kind: The entity kind.
        part: ``"D"`` or ``"N"``.
        segs: The kind's segments.
        kappa: ``(Ns, L)``, the vectors over the training parameters.
        m: Number of terms, or None (from ``tol``).
        tol: Relative discarded energy of the POD of the varying part.

    Returns:
        The :class:`KindInterpolation`.
    """
    kappa_np = np.asarray(scimba.device_get(kappa))
    scale = max(float(np.max(np.abs(kappa_np))), 1e-300)
    varying = np.ptp(kappa_np, axis=0) > CONSTANT_RTOL * scale
    constant = scimba.xp.asarray(np.where(varying, 0.0, kappa_np[0]))
    if not varying.any():
        return KindInterpolation(kind, part, segs, constant, None, True)
    var = kappa * scimba.xp.asarray(varying)[None, :]
    s = np.linalg.svd(np.asarray(scimba.device_get(var)), compute_uv=False)
    exact_rank = int(np.sum(s > EXACT_RTOL * s[0]))
    exact = exact_rank < s.size
    if m is None:
        m = exact_rank if exact else energy_rank(s, tol)
    basis = CollateralBasis(r=int(m)).build(var.T)
    return KindInterpolation(
        kind, part, segs, constant, basis, exact and m >= exact_rank
    )


class OperatorInterpolation(ScimbaPytree):
    """The interpolations of ``D`` and ``N``, kind by kind.

    Args:
        groups: The ``EntityGroup`` of the pointwise data (static).
        parts: One :class:`KindInterpolation` per (part, kind), in a fixed
            order.
    """

    def __init__(self, groups: tuple, parts: tuple):
        self.groups = tuple(groups)
        self.parts = tuple(parts)

    def of(self, part: str) -> list:
        """The interpolations of one part, in kind order.

        Args:
            part: ``"D"`` or ``"N"``.

        Returns:
            A list of :class:`KindInterpolation`.
        """
        return [p for p in self.parts if p.part == part]

    def n_terms(self, part: str) -> int:
        """Total number of terms of one part (the constant part not counted).

        Args:
            part: ``"D"`` or ``"N"``.

        Returns:
            The count.
        """
        return sum(p.m for p in self.of(part))

    def coefficients(self, problem: Any, mu: Any, part: str, state: Any = None) -> Any:
        """``(1, theta_k...)``: the constant part's 1, then every kind's terms.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            part: ``"D"`` or ``"N"``.
            state: What the entities read (see :func:`sample`).

        Returns:
            ``(1 + n_terms,)``.
        """
        pieces = [scimba.xp.ones((1,))]
        pieces += [
            p.coefficients(problem, mu, self.groups, state) for p in self.of(part)
        ]
        return scimba.xp.concatenate(pieces)

    def magic_cells(self, scheme: Any) -> np.ndarray:
        """The cells the magic entities read (eager): the closure of the sample.

        Args:
            scheme: A concrete scheme of the problem.

        Returns:
            Cell indices (numpy, with repetitions).
        """
        cells = [np.zeros(0, dtype=int)]
        for p in self.parts:
            for g, entities in p.magic_entities():
                cells.append(entity_cells(scheme, self.groups[g], entities))
        return np.concatenate(cells)

    def n_entity_programs(self) -> int:
        """Entity programs of one online call: ``m`` per segment of each part.

        Returns:
            The count.
        """
        return sum(p.m * len(p.segs) for p in self.parts if p.basis is not None)

    def term_tangents(self, template: PointwiseTangents, part: str) -> list:
        """The pointwise data of each term: the constant one, then each mode.

        Args:
            template: Pointwise data of one parameter (the shapes).
            part: ``"D"`` or ``"N"``.

        Returns:
            ``[constant, stacked modes]``: a ``PointwiseTangents`` and one
            whose leaves carry the mode axis first (None without modes).
        """
        constant = from_kind_vectors(
            template, {(p.kind, p.part): p.constant for p in self.of(part)}
        )
        moving = [p for p in self.of(part) if p.basis is not None]
        if not moving:
            return [constant, None]
        stacked = []
        for p in moving:
            for q in range(p.m):
                vectors = {(p.kind, p.part): p.basis.modes[:, q]}
                stacked.append(from_kind_vectors(template, vectors))
        modes = scimba.tree_util.tree_map(lambda *xs: scimba.xp.stack(xs), *stacked)
        return [constant, modes]


def build_operator_interpolation(
    template: PointwiseTangents,
    batch: PointwiseTangents,
    m: Any = None,
    tol: float = 1e-14,
) -> OperatorInterpolation:
    """The interpolations of ``D`` and ``N`` from the training data (eager).

    Args:
        template: Pointwise data of one parameter.
        batch: The same over the training parameters (leading axis).
        m: Terms per ``(kind, part)``: an int for all, a dict
            ``{(kind, part): m}``, or None (from ``tol``, exact when the
            spectrum drops to round-off).
        tol: Relative discarded energy when ``m`` is not given.

    Returns:
        The :class:`OperatorInterpolation`.
    """
    parts = []
    for part in PARTS:
        for kind in KINDS:
            segs = segments(template, kind, part)
            if not segs:
                continue
            kappa = kind_vector(batch.values, segs, batched=True)
            mk = m.get((kind, part)) if isinstance(m, dict) else m
            parts.append(build_interpolation(kind, part, segs, kappa, mk, tol))
    return OperatorInterpolation(template.groups, tuple(parts))


# ----------------------------------------------------------------------------
# The hyper-reduction object
# ----------------------------------------------------------------------------


def l2_product(spaces: tuple) -> InnerProduct:
    """The consistent L2 mass on the full DOFs of one space or several.

    Args:
        spaces: The FE/DG variables, in the scheme's order.

    Returns:
        The inner product (block-diagonal for several spaces).
    """
    products = [InnerProduct.l2(s) for s in spaces]
    return products[0] if len(products) == 1 else InnerProduct.block_diagonal(products)


@scimba.jit
def _operator_columns(scheme: Any, constant: Any, modes: Any, columns: Any) -> Any:
    """``(J, N, n)``: ``A(D^0) Phi`` and every ``A(Xi_q) Phi``."""
    first = assemble_from_tangents(scheme, constant)(columns)[None]
    if modes is None:
        return first
    rest = scimba.vmap(lambda t: assemble_from_tangents(scheme, t)(columns))(modes)
    return scimba.xp.concatenate([first, rest])


@scimba.jit
def _flux_vectors(scheme: Any, constant: Any, modes: Any) -> Any:
    """``(L, N)``: ``r(N^0)`` and every ``r(Z_l)``."""
    first = assemble_from_flux(scheme, constant)[None]
    if modes is None:
        return first
    rest = scimba.vmap(lambda t: assemble_from_flux(scheme, t))(modes)
    return scimba.xp.concatenate([first, rest])


def _gram(x: InnerProduct, a_phi: Any, r_vec: Any) -> tuple:
    """``G = (A_i Phi)^T X^{-1} (A_j Phi)``, ``H = (A_i Phi)^T X^{-1} r_l``, ``C``."""
    n_terms, n_dofs, n = a_phi.shape
    columns = scimba.xp.transpose(a_phi, (1, 0, 2)).reshape(n_dofs, n_terms * n)
    # ``x`` is an InnerProduct (left = identity, right = the solve) or a
    # preconditioned metric (left = right = P): ``A^T Y B = right(A)^T left(B)``.
    left, right = x.dual_pair(columns)
    w_columns = right.reshape(n_dofs, n_terms, n)
    left_phi = (
        a_phi
        if left is columns
        else left.reshape(n_dofs, n_terms, n).transpose(1, 0, 2)
    )
    r_left, r_right = x.dual_pair(r_vec.T)  # (N, L)
    g = scimba.xp.einsum("nia,njb->ijab", w_columns, left_phi.transpose(1, 0, 2))
    h = scimba.xp.einsum("nia,nl->ila", w_columns, r_left)
    c = r_left.T @ r_right
    g = 0.5 * (g + scimba.xp.transpose(g, (1, 0, 3, 2)))
    return g, h, 0.5 * (c + c.T)


class OperatorEIM(HyperReduction):
    """Empirical interpolation of the pointwise ``D`` and ``N``, kind by kind.

    ``D(mu) ~ D^0 + sum_q theta_q(mu) Xi_q``, ``N_0(mu) ~ N^0 + sum_l
    eta_l(mu) Z_l`` (exact when the problem is affine in ``mu``). Offline the
    terms are assembled and projected once (``A_q^r = Phi^T A(Xi_q) Phi``,
    ``b_l^r = Phi^T r(Z_l)``, and the Gram tensors of the residual norm for
    LSPG); online ``theta`` and ``eta`` are read at the magic points, the
    lifting at the cells of the magic entities only.

    Args:
        m: Terms per ``(kind, part)``: an int for all, a dict
            ``{(kind, part): m}``, or None (exact when the spectrum drops to
            round-off, else from ``tol``).
        tol: Relative discarded energy when ``m`` is not given.
        exact: Refuse a problem that is not affine in ``mu`` (the
            ``hyper_reduction=None`` of the reduced models).
    """

    def __init__(self, m: Any = None, tol: float = 1e-14, exact: bool = False):
        self.m = m
        self.tol = float(tol)
        self.exact = bool(exact)
        self.interpolation = None
        self.a_terms = None
        self.b_terms = None
        self.gram = None
        self.plan = None
        self.groups = ()
        self.sampled_parts = ()
        self.samplers = ()
        self._fitted = False

    def _new(self) -> "OperatorEIM":
        """An unfitted copy with the same hyper-parameters (subclasses extend it).

        Returns:
            The copy.
        """
        return OperatorEIM(self.m, self.tol, self.exact)

    def fit(self, data: TrainingData) -> "OperatorEIM":
        """The interpolation and the reduced terms (eager).

        Args:
            data: The training data.

        Returns:
            The fitted copy.

        Raises:
            ValueError: With ``exact=True`` on a problem that ``detect`` does
                not find affine in ``mu``.
            NotImplementedError: On data of a nonlinear problem (phase B3).
        """
        if not data.linear:
            raise NotImplementedError(
                "OperatorEIM on the state-dependent data of a nonlinear problem "
                "is phase B3"
            )
        if self.exact and not data.structure.affine:
            raise ValueError(
                "hyper_reduction=None asks for the exact affine decomposition, "
                "but detect finds the problem not affine in mu; give "
                "hyper_reduction=OperatorEIM(m=...) or EmpiricalQuadrature(...)"
            )
        template, scheme, phi, free = data.template, data.scheme, data.phi, data.free
        interpolation = build_operator_interpolation(
            template, data.batch, self.m, self.tol
        )
        d_const, d_modes = interpolation.term_tangents(template, "D")
        n_const, n_modes = interpolation.term_tangents(template, "N")
        a_phi = _operator_columns(scheme, d_const, d_modes, phi) * free[None, :, None]
        r_vec = _flux_vectors(scheme, n_const, n_modes) * free[None, :]
        out = self._new()
        out.interpolation = interpolation
        out.a_terms = scimba.xp.einsum("na,jnb->jab", phi, a_phi)
        out.b_terms = r_vec @ phi
        if data.projection == "lspg" or data.residual_norm:
            x = l2_product(data.basis.spaces) if data.norm is None else data.norm
            out.gram = _gram(x, a_phi, r_vec)
        out.plan = sample_plan(scheme, interpolation.magic_cells(scheme))
        # What the online stage reads of the interpolation, apart from it (the
        # collateral modes are offline data): per part, its segments (static)
        # and the magic indices with the LU of B (children).
        out.groups = interpolation.groups
        out.sampled_parts = tuple(
            (p.part, p.segs if p.basis is not None else None)
            for p in interpolation.parts
        )
        out.samplers = tuple(
            None if p.basis is None else (p.basis.indices, p.basis.lu, p.basis.pivots)
            for p in interpolation.parts
        )
        out._fitted = True
        return out

    @property
    def n_reduced(self) -> int:
        """Number of reduced unknowns.

        Returns:
            ``n``.
        """
        return int(self.a_terms.shape[-1])

    def online(self) -> "OperatorEIM":
        """The same object without the offline interpolation (lighter to pass).

        Returns:
            A copy whose ``interpolation`` is None.
        """
        out = copy.copy(self)
        out.interpolation = None
        return out

    # -- online ---------------------------------------------------------------
    def _state(self, problem: Any, mu: Any) -> Any:
        return sampled_state(problem.scheme(mu), self.plan)

    def coefficients(self, problem: Any, mu: Any) -> tuple:
        """``theta(mu)`` and ``eta(mu)``, read at the magic points.

        A learned interpolation (the plan's H1) overrides this method: the
        same terms, the coefficients from a model of ``mu``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.

        Returns:
            ``((J,), (L,))``, the constant parts' 1 first.
        """
        state = self._state(problem, mu)
        pieces = {"D": [scimba.xp.ones((1,))], "N": [scimba.xp.ones((1,))]}
        for (part, segs), data in zip(self.sampled_parts, self.samplers):
            if data is None:
                pieces[part].append(scimba.xp.zeros((0,)))
                continue
            indices, lu, pivots = data
            values = sample(problem, mu, self.groups, segs, indices, state)
            pieces[part].append(scimba.scipy.linalg.lu_solve((lu, pivots), values))
        return (
            scimba.xp.concatenate(pieces["D"]),
            scimba.xp.concatenate(pieces["N"]),
        )

    def linear_system(self, problem: Any, mu: Any) -> tuple:
        """``K = sum_j theta_j A_j^r``, ``f = sum_l eta_l b_l^r``.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.

        Returns:
            ``((n, n), (n,))``.
        """
        theta, eta = self.coefficients(problem, mu)
        return (
            scimba.xp.einsum("j,jab->ab", theta, self.a_terms),
            eta @ self.b_terms,
        )

    def normal_system(self, problem: Any, mu: Any) -> tuple:
        """The LSPG normal equations from the Gram tensors.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.

        Returns:
            ``(K, f)``.
        """
        theta, eta = self.coefficients(problem, mu)
        g, h, _ = self.gram
        k = scimba.xp.einsum("i,j,ijab->ab", theta, theta, g)
        f = scimba.xp.einsum("i,l,ila->a", theta, eta, h)
        return k, f

    def residual_norm(self, problem: Any, mu: Any, a: Any) -> Any:
        """``||R(Phi a)||_{X^{-1}}`` from the Gram tensors.

        Args:
            problem: The ``ParametricProblem``.
            mu: The parameter.
            a: ``(n,)``.

        Returns:
            A scalar.

        Raises:
            ValueError: Without the Gram tensors.
        """
        if self.gram is None:
            raise ValueError("build with residual_norm=True (or LSPG)")
        theta, eta = self.coefficients(problem, mu)
        g, h, c = self.gram
        quad = scimba.xp.einsum("i,j,a,ijab,b->", theta, theta, a, g, a)
        cross = scimba.xp.einsum("i,l,a,ila->", theta, eta, a, h)
        const = scimba.xp.einsum("l,m,lm->", eta, eta, c)
        return scimba.xp.sqrt(scimba.xp.maximum(quad + 2.0 * cross + const, 0.0))

    def n_entity_programs(self) -> int:
        """Entity programs per online call (``m`` per segment of each part).

        Returns:
            The count.
        """
        return sum(
            data[0].shape[0] * len(segs)
            for (_, segs), data in zip(self.sampled_parts, self.samplers)
            if data is not None
        )

    def n_terms(self, part: str) -> int:
        """Interpolation terms of one part.

        Args:
            part: ``"D"`` or ``"N"``.

        Returns:
            The count.
        """
        return sum(
            int(data[0].shape[0])
            for (p, _), data in zip(self.sampled_parts, self.samplers)
            if p == part and data is not None
        )

    def report(self) -> dict:
        """The terms and exactness per kind, and the closure size.

        Returns:
            A dict.
        """
        interp = self.interpolation
        return {
            "hyper_reduction": "OperatorEIM",
            "terms_D": interp.n_terms("D"),
            "terms_N": interp.n_terms("N"),
            "exact": {(p.kind, p.part): p.exact for p in interp.parts},
            "entity_programs": self.n_entity_programs(),
            "closure_cells": self.plan.n_cells,
        }
