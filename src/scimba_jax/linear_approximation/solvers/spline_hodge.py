"""Masses and Hodge operators of the multipatch spline de Rham sequence (plan P4).

* Masses ``M_k[w]`` of every member, weighted by a coefficient field ``w``
  (a density, a resistivity, the axisymmetric measure ``R dR dZ``), glued
  (``E^T M^pw E``, a conforming container) or broken (block diagonal per
  patch, the same container read with :func:`broken_extraction`). The
  assembly is scimba's, from :class:`~...hodge_weak_form.HodgeWeakForm`.
* The mixed mass ``M_{curl,div}[w]`` between the two vector members, through
  the 2D quarter turn ``V1div = R^T V1curl`` (:func:`turn_matrix`): the
  container of the turned form (:class:`TurnedMassWeakForm`) times the signed
  permutation ``T``.
* :class:`PatchMassInverse`: the weight-adjusted patchwise Kronecker inverse
  ``blockdiag(D M_hat^-1 D)`` (glued: ``R_avg (.) R_avg^T``), ``D^2 =
  diag(M[w]) / diag(M_hat)``. Structure (1D inverses, quadrature grids,
  metric weights) on the host once; the scaling ``D`` for a new weight in one
  jitted program (:meth:`PatchMassInverse.refreshed`), so a batch of weights
  is one ``vmap``.
* :class:`SplineHodge`: the CONGA (broken FEEC) Hodge operators, the dual
  derivative ``D~_k = (M_k^pw)^-1 (D_k^pw P_k)^T M_{k+1}^pw`` and the
  H(div) -> H(curl) map ``P_curl (M_curl^pw)^-1 M^pw_{curl,div} P_div``, each
  inverse a PCG on the broken mass preconditioned by :class:`PatchMassInverse`;
  ``conforming=True`` the Galerkin version on the glued masses (the oracle).

Mathematics, choices and measurements: ``solvers/doc_math/10_spline_hodge.html``
and the solvers notes ``spline_auxiliary_space.md`` (section "Hodge").
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import scipy.sparse as sp

import scimba
from scimba_jax import splines
from scimba_jax.linear_approximation.basis.derham import SparseIncidence
from scimba_jax.linear_approximation.basis.extraction import ExtractionOperator
from scimba_jax.linear_approximation.basis.spline_multipatch import (
    _component_layout,
    _map_jets,
    member_factors,
)
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
    _factor_rows,
    _global_tables,
    _mass_apply,
    _pad,
    factor_mass_1d,
    mass_weight_diagonal,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
    HodgeWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: The members of the 2D sequence.
MEMBERS = ("h1", "hcurl", "hdiv", "l2")


# -- masses -------------------------------------------------------------------------


def broken_extraction(seq: Any, kind: str) -> ExtractionOperator:
    """The identity extraction: every patch keeps its own coefficients.

    A container built with it assembles the broken (patchwise block diagonal)
    operator ``M^pw`` in the numbering of the patches' concatenation, the
    numbering of ``seq.E[kind]``'s rows.

    Args:
        seq: The :class:`~...spline_multipatch.SplineDeRham` sequence.
        kind: The member.

    Returns:
        An :class:`~...extraction.ExtractionOperator` with disjoint gathers.
    """
    sizes = [int(t.array.shape[0]) for t in seq.extraction[kind].index]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    n = int(offsets[-1])
    return ExtractionOperator(
        [np.arange(offsets[q], offsets[q + 1]) for q in range(len(sizes))],
        n,
        np.arange(n),
    )


def mass_form(kind: str, weight: Any = None) -> HodgeWeakForm:
    """``(w u, v)`` of a member (``w = 1`` when ``weight`` is None).

    Args:
        kind: The member.
        weight: A number, a callable ``x -> (1,)`` or a ``ParametricField``.

    Returns:
        The form.
    """
    return HodgeWeakForm(
        dim=2, kind=kind, alpha=None, tau=1.0 if weight is None else weight
    )


def spline_mass(seq: Any, kind: str, weight: Any = None, broken: bool = False) -> Any:
    """The (weighted) mass of a member as a container, without boundary condition.

    Args:
        seq: The sequence.
        kind: The member.
        weight: See :func:`mass_form`.
        broken: The patchwise block-diagonal mass ``M^pw`` (local numbering);
            ``False``: the conforming ``E^T M^pw E`` (global numbering).

    Returns:
        A ``ConformingBlockStructuredFEscheme``.
    """
    return _container(seq, kind, mass_form(kind, weight), broken)


def _container(seq: Any, kind: str, form: Any, broken: bool) -> Any:
    extraction = broken_extraction(seq, kind) if broken else None
    return seq.container(kind, form, essential=False, extraction=extraction)


class TurnedMassWeakForm(AbstractWeakForm):
    """``a(u, v) = (w R^T u, v)``, ``R^T u = (u_1, -u_0)`` (2D, vector members).

    On ``V1curl`` it assembles ``K_ik = int w (R^T phi_k) . phi_i``; with the
    quarter turn ``T`` (:func:`turn_matrix`), ``M_{curl,div} = K T``.

    Args:
        dim: 2.
        weight: A number, a callable ``x -> (1,)`` or a ``ParametricField``.
    """

    def __init__(self, dim: int = 2, weight: Any = 1.0):
        super().__init__(dim=dim)
        self.weight = weight

    def bilinear_form(self, u: Any, v: Any) -> Any:
        """``w (u_1 v_0 - u_0 v_1)``.

        Args:
            u: Trial field.
            v: Test field.

        Returns:
            The integrand.
        """
        turned = u[1] * v[0] - u[0] * v[1]
        if callable(self.weight):
            return self.get_fields()["weight"] * turned
        return turned if self.weight == 1.0 else self.weight * turned

    def linear_form(self, v: Any) -> Any:
        """Zero.

        Args:
            v: Test field.

        Returns:
            ``0``.
        """
        return 0.0 * v.dot(v)


def turn_matrix(seq: Any, broken: bool = False) -> sp.csr_matrix:
    """``T``: the H(curl) coefficients of the turned H(div) field.

    In 2D the contravariant field of logical coefficients ``v`` is the turn
    ``R^T`` of the covariant field of ``w = s (-v_1, v_0)``, ``s`` the patch
    orientation (``J^-T = R J R^T / det J``); the factors match component by
    component (H(div) component 0 is H(curl) component 1, both D-spline on
    axis 1). So ``psi(c) = R^T phi(T c)`` for every ``c`` of ``V1div``.

    Args:
        seq: The sequence.
        broken: Local numbering (block diagonal per patch); ``False``:
            global, ``R_curl T^pw E_div`` (exact: ``T^pw`` maps conforming
            fields to conforming fields).

    Returns:
        ``(n_curl, n_div)`` signed permutation (CSR).

    Raises:
        ValueError: If the factors of the two members do not match.
    """
    blocks = []
    for patch, mesh in enumerate(seq.block_mesh.meshes):
        p, r = seq.degree, seq.regularity
        curl_counts, curl_off = _component_layout(member_factors(mesh, "hcurl", p, r))
        div_counts, div_off = _component_layout(member_factors(mesh, "hdiv", p, r))
        if curl_counts[0] != div_counts[1] or curl_counts[1] != div_counts[0]:
            raise ValueError("the H(curl) and H(div) factors do not match.")
        s = float(seq.orientation[patch])
        n0, n1 = div_off[1], div_off[2] - div_off[1]
        # w_0 = -s v_1, w_1 = s v_0
        block = sp.bmat(
            [[None, -s * sp.identity(n1)], [s * sp.identity(n0), None]], format="csr"
        )
        blocks.append(block)
    local = sp.block_diag(blocks, format="csr")
    if broken:
        return local
    return (seq.R["hcurl"] @ local @ seq.E["hdiv"]).tocsr()


def _sparse(matrix: Any) -> SparseIncidence:
    coo = sp.coo_matrix(matrix)
    return SparseIncidence(coo.data.astype(float), coo.row, coo.col, coo.shape)


class MixedMass(ScimbaPytree):
    """``M_{curl,div}[w] = K T``: ``x (V1div) -> int w phi_i . psi(x)``.

    Args:
        seq: The sequence.
        weight: See :func:`mass_form`.
        broken: Local (patchwise) numbering on both sides.
    """

    container: Any = None
    turn: Any = None

    def __init__(self, seq: Any, weight: Any = None, broken: bool = False):
        form = TurnedMassWeakForm(2, 1.0 if weight is None else weight)
        self.container = _container(seq, "hcurl", form, broken)
        self.turn = _sparse(turn_matrix(seq, broken))

    def operator(self) -> Callable:
        """``x -> K T x`` (assembled once per call; traceable).

        Returns:
            The action.
        """
        apply = _block_operator(self.container)
        return lambda x: apply(self.turn @ x)


def _block_operator(container: Any) -> Callable:
    """``x -> A x`` of a container, its blocks assembled once (traceable)."""
    zeros = scimba.xp.zeros(int(container.n_dofs))
    return type(container).block_operator(container, zeros)


# -- the weight-adjusted patchwise Kronecker inverse --------------------------------


def _metric_weight(jac: np.ndarray, kind: str) -> np.ndarray:
    """The diagonal of the pulled-back mass weight per component, ``(..., n_comp)``."""
    det = np.abs(np.linalg.det(jac))
    if kind == "h1":
        return det[..., None]
    if kind == "l2":
        return 1.0 / det[..., None]
    return mass_weight_diagonal(jac, kind)


def _map_grid(mapping: Any, g0: np.ndarray, g1: np.ndarray) -> tuple:
    """``(x, J)`` of a patch map on the grid ``g0 x g1`` (points padded to 2^k)."""
    m0, m1 = np.meshgrid(g0, g1, indexing="ij")
    points = np.stack([m0.ravel(), m1.ravel()], axis=-1)
    m = points.shape[0]
    size = 1 << max(int(m - 1).bit_length(), 4)
    padded = np.full((size, 2), 0.5)
    padded[:m] = points
    from scimba_jax.mapping.field_mapping import padded_fields

    x, jac = _map_jets(padded_fields(mapping), scimba.xp.asarray(padded))
    x = np.asarray(x)[:m, :2].reshape(g0.size, g1.size, 2)
    jac = np.asarray(jac)[:m, :2, :2].reshape(g0.size, g1.size, 2, 2)
    return x, jac


def _local_tables(seq: Any, kind: str) -> tuple:
    """Per patch ``(index, coef)`` of the broken numbering (identity, coefficient 1)."""
    sizes = [int(t.array.shape[0]) for t in seq.extraction[kind].index]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    tables = [
        (np.arange(offsets[q], offsets[q + 1]), np.ones(sizes[q]))
        for q in range(len(sizes))
    ]
    return tables, int(offsets[-1])


def _true_diagonal(op: "PatchMassInverse", weight: Any) -> Any:
    """``int w g_cc phi^2`` per block entry, ``(n_blocks, N0, N1)`` (traceable)."""
    xp = scimba.xp
    shape = op.points.shape
    flat = op.points.reshape(-1, 2)
    if weight is None:
        values = xp.ones(flat.shape[0])
    elif callable(weight):
        values = scimba.vmap(lambda x: xp.reshape(weight(x), (-1,))[0])(flat)
    else:
        values = xp.full(flat.shape[0], float(weight))
    density = op.metric * values.reshape(shape[:3])
    return xp.einsum("bgi,bgh,bhj->bij", op.square0, density, op.square1)


def _scale_body(op: "PatchMassInverse", weight: Any) -> Any:
    true = _true_diagonal(op, weight)
    real = op.hat > 0.0
    return scimba.xp.where(
        real, scimba.xp.sqrt(op.hat / scimba.xp.where(real, true, 1.0)), 0.0
    )


_scale_dynamic = scimba.jit(_scale_body)
_scale_static = scimba.jit(_scale_body, static_argnums=1)


def _refreshed_scale(op: "PatchMassInverse", weight: Any) -> Any:
    """``D`` for a weight."""
    if weight is None or isinstance(weight, ScimbaPytree):
        return _scale_dynamic(op, weight)
    return _scale_static(op, weight)


class PatchMassInverse(ScimbaPytree):
    """``blockdiag(D_b M_hat_b^-1 D_b)``: the weight-adjusted Kronecker mass inverse.

    One block per (patch, component): ``M_hat_b = M_b0 (x) M_b1`` the
    parametric 1D Grams of the component's factors, ``D_b^2 = diag M_b[w] /
    diag M_hat_b`` with ``diag M_b[w] = int w g_cc phi_i^2`` (``g_cc`` the
    diagonal of the pulled-back metric: ``|det J|`` on H1, ``1 / |det J|`` on
    L2, :func:`~.spline_auxiliary_space.mass_weight_diagonal` on the vector
    members). Exact on an affine patch with a diagonal Jacobian and a
    constant weight; otherwise a preconditioner whose condition number
    (``B M``) stays bounded in ``h`` and ``p``.

    Broken (``broken=True``): the blocks act on the patches' own coefficients
    (what the CONGA Hodge inverts). Glued: ``R_avg (.) R_avg^T`` on the global
    coefficients, the boundary DOFs zeroed when ``boundary``.

    The structure (1D inverses, quadrature grids, the metric weights, the
    physical quadrature points) is host numpy built once; the weight enters
    only ``scale``, recomputed by :meth:`refreshed` in one jitted program
    (vmappable over a batch of weights, no recompilation for new values).

    Args:
        seq: The sequence.
        kind: The member.
        weight: ``None`` (1), a number, a callable ``x -> (1,)`` or a
            ``ParametricField``.
        broken: Patchwise numbering.
        boundary: Glued only: zero the essential boundary DOFs.

    Raises:
        ValueError: On an unknown member.
    """

    inverse0: Any = None
    inverse1: Any = None
    scale: Any = None
    coef: Any = None
    hat: Any = None
    square0: Any = None
    square1: Any = None
    metric: Any = None
    points: Any = None

    def __init__(
        self,
        seq: Any,
        kind: str,
        weight: Any = None,
        broken: bool = True,
        boundary: bool = False,
    ):
        if kind not in MEMBERS:
            raise ValueError(f"kind must be one of {MEMBERS}, got {kind!r}.")
        if broken:
            tables, n_global = _local_tables(seq, kind)
        else:
            tables, n_global, _ = _global_tables(seq, kind, boundary)
        p, r = seq.degree, seq.regularity
        inv0, inv1, hats, coefs, indices = [], [], [], [], []
        sq0, sq1, metrics, points = [], [], [], []
        for patch, mesh in enumerate(seq.block_mesh.meshes):
            factors = member_factors(mesh, kind, p, r)
            counts, offsets = _component_layout(factors)
            mapping = seq.block_mesh.macro.cell_mapping(patch).as_mapping()
            index, coef = tables[patch]
            grids, squares = [], []
            for c, factor in enumerate(factors):
                masses = [factor_mass_1d(k, q, red) for k, q, red in factor]
                inv0.append(np.linalg.inv(masses[0]))
                inv1.append(np.linalg.inv(masses[1]))
                hats.append(np.outer(np.diag(masses[0]), np.diag(masses[1])))
                grids, squares = [], []
                for knots, q, red in factor:
                    g, w = splines.gauss_on_breaks(splines.breaks_of(knots), q + 2)
                    rows = _factor_rows(knots, q, red, g)
                    grids.append(g)
                    squares.append(w[:, None] * rows**2)
                x, jac = _map_grid(mapping, *grids)
                sq0.append(squares[0])
                sq1.append(squares[1])
                metrics.append(_metric_weight(jac, kind)[..., c])
                points.append(x)
                local = slice(offsets[c], offsets[c + 1])
                coefs.append(coef[local].reshape(counts[c]))
                indices.append(index[local].reshape(counts[c]))
        n0 = max(a.shape[0] for a in inv0)
        n1 = max(a.shape[0] for a in inv1)
        g0 = max(a.shape[0] for a in sq0)
        g1 = max(a.shape[0] for a in sq1)
        xp = scimba.xp
        self.inverse0 = xp.asarray(_pad(inv0, (n0, n0)))
        self.inverse1 = xp.asarray(_pad(inv1, (n1, n1)))
        self.hat = xp.asarray(_pad(hats, (n0, n1)))
        self.square0 = xp.asarray(_pad(sq0, (g0, n0)))
        self.square1 = xp.asarray(_pad(sq1, (g1, n1)))
        self.metric = xp.asarray(_pad(metrics, (g0, g1)))
        self.points = xp.asarray(_pad(points, (g0, g1, 2), 0.5))
        self.coef = xp.asarray(_pad(coefs, (n0, n1)).reshape(len(coefs), -1))
        self.index = _pad(indices, (n0, n1), n_global, np.int64).reshape(
            len(indices), -1
        )
        self.n_global = int(n_global)
        self.shape = (int(n0), int(n1))
        self.kind = kind
        self.scale = None
        self.scale = _refreshed_scale(self, weight)

    def refreshed(self, weight: Any) -> "PatchMassInverse":
        """The same inverse for another weight (one jitted program, traceable).

        Args:
            weight: See the class.

        Returns:
            A copy with the new ``scale``.
        """
        out = scimba.tree_util.tree_map(lambda a: a, self)
        out.scale = _refreshed_scale(self, weight)
        return out

    def __call__(self, r: Any) -> Any:
        """``B r``.

        Args:
            r: ``(n_global,)``.

        Returns:
            ``(n_global,)``.
        """
        return _mass_apply(self, r)


# -- the Hodge operators ------------------------------------------------------------


class SplineHodge(ScimbaPytree):
    """The weighted CONGA (or conforming) Hodge operators of a spline sequence.

    CONGA (``conforming=False``, decision D3 of the plan): fields live in the
    broken spaces (the patches' concatenated coefficients), the masses are
    patchwise ``M_k^pw[w]``, each inverse a per-patch PCG preconditioned by
    the broken :class:`PatchMassInverse` (no global solve: the block-diagonal
    mass decouples the patches), and the conforming projection
    ``P_k = E_k R_avg,k`` brings an image back to the conforming space.
    Conforming: global coefficients, ``E^T M E`` solved by a PCG with the
    glued :class:`PatchMassInverse`; the Galerkin oracle.

    Built for one weight ``w`` (the masses' coefficient); a
    ``ParametricField`` weight makes every value a pytree leaf: replacing its
    parameters (:meth:`with_weight_params`) under ``jit`` / ``vmap``
    compiles nothing new.

    Args:
        seq: The sequence.
        weight: See :func:`mass_form`.
        conforming: The Galerkin version.
        members: The members whose masses are needed.
        tol: Relative tolerance of the mass solves.

    Attributes:
        masses: ``{kind: container}``.
        inverses: ``{kind: PatchMassInverse}``.
        mixed: The :class:`MixedMass` (when both vector members are asked).
    """

    masses: Any = None
    inverses: Any = None
    mixed: Any = None
    weight: Any = None

    def __init__(
        self,
        seq: Any,
        weight: Any = None,
        conforming: bool = False,
        members: tuple = MEMBERS,
        tol: float = 1e-12,
    ):
        broken = not conforming
        self.seq_degree = seq.degree
        self.conforming = bool(conforming)
        self.tol = float(tol)
        self.weight = weight
        self.masses = {k: spline_mass(seq, k, weight, broken) for k in members}
        self.inverses = {
            k: PatchMassInverse(seq, k, weight, broken=broken) for k in members
        }
        self.mixed = (
            MixedMass(seq, weight, broken)
            if "hcurl" in members and "hdiv" in members
            else None
        )
        self.projections = {k: _sparse(seq.conforming_projection(k)) for k in members}
        self.patch_derivative = {
            pair: _sparse(seq.patch_derivative[pair])
            for pair in seq.patch_derivative
            if pair[0] in members and pair[1] in members
        }
        self.derivative = {
            pair: _sparse(seq.derivative[pair])
            for pair in seq.derivative
            if pair[0] in members and pair[1] in members
        }
        # host, once: where the weight's parameters sit among the leaves (the
        # identity of a shared leaf does not survive a jit boundary)
        params = getattr(weight, "params", None)
        self.weight_leaves = (
            tuple(weight_leaf_paths(self, params)) if params is not None else ()
        )

    def with_weight_params(self, params: Any) -> "SplineHodge":
        """The same operators for new parameters of a ``ParametricField`` weight.

        Traceable: the masses take the new leaves, the Kronecker inverses
        their new scaling (:meth:`PatchMassInverse.refreshed`); under
        ``jit`` / ``vmap`` new values compile nothing.

        Args:
            params: The weight's new parameters (same structure).

        Returns:
            The refreshed operators.

        Raises:
            ValueError: If the weight is not a ``ParametricField``.
        """
        if not self.weight_leaves:
            raise ValueError("with_weight_params needs a ParametricField weight.")
        out = with_leaves(self, self.weight_leaves, params)
        out.inverses = {
            k: inverse.refreshed(out.weight) for k, inverse in out.inverses.items()
        }
        return out

    # -- building blocks --

    def mass(self, kind: str) -> Callable:
        """``x -> M_k[w] x`` (broken or glued).

        Args:
            kind: The member.

        Returns:
            The action (blocks assembled once per call; traceable).
        """
        return _block_operator(self.masses[kind])

    def solve_mass(self, kind: str, b: Any) -> tuple:
        """``M_k[w]^-1 b`` by PCG with the weight-adjusted Kronecker inverse.

        Args:
            kind: The member.
            b: Right-hand side.

        Returns:
            ``(x, iterations)``.
        """
        norm = scimba.xp.linalg.norm(b)
        x, its, _ = cg_lax(
            self.mass(kind),
            b,
            tol=self.tol * norm,
            precond=self.inverses[kind],
            max_iter=int(b.shape[0]),
        )
        return x, its

    # -- the Hodge operators --

    def dual_derivative(self, source: str, target: str, v: Any) -> tuple:
        """``D~ v``: the weak adjoint of the derivative ``source -> target``.

        CONGA: ``(M_s^pw)^-1 (D^pw P_s)^T M_t^pw v`` on broken coefficients
        (``v`` of the target member, broken); conforming: ``M_s^-1 D^T M_t v``
        on global coefficients. The weak divergence of an H(curl) field is
        ``-D~_{h1, hcurl}``, the weak curl of an L2 field ``D~_{hcurl, l2}``.

        Args:
            source: The derivative's source member.
            target: Its target member.
            v: Coefficients of the target member.

        Returns:
            ``(coefficients of the source member, PCG iterations)``.
        """
        rhs = self.mass(target)(v)
        if self.conforming:
            rhs = self.derivative[(source, target)].rmatvec(rhs)
        else:
            rhs = self.patch_derivative[(source, target)].rmatvec(rhs)
            rhs = self.projections[source].rmatvec(rhs)
        return self.solve_mass(source, rhs)

    def div_to_curl(self, b: Any) -> tuple:
        """The Hodge map ``V1div -> V1curl``: ``H`` with ``(w H, phi) = (w B, phi)``.

        CONGA: ``P_curl (M_curl^pw)^-1 M^pw_{curl,div} P_div b`` on broken
        coefficients; conforming: ``M_curl^-1 M_{curl,div} b``.

        Args:
            b: Coefficients of ``V1div`` (broken or global).

        Returns:
            ``(coefficients of V1curl, PCG iterations)``.
        """
        if not self.conforming:
            b = self.projections["hdiv"] @ b
        x, its = self.solve_mass("hcurl", self.mixed.operator()(b))
        if not self.conforming:
            x = self.projections["hcurl"] @ x
        return x, its


def weight_leaf_paths(tree: Any, params: Any) -> list:
    """Indices of the leaves of ``tree`` that are the array ``params`` (by identity).

    Host helper of :func:`with_leaves`: the parameters of a ``ParametricField``
    weight, shared by every container of a :class:`SplineHodge`, sit at these
    leaves.

    Args:
        tree: A pytree.
        params: The array to find.

    Returns:
        The flat leaf indices.
    """
    leaves = scimba.tree_util.tree_leaves(tree)
    return [i for i, leaf in enumerate(leaves) if leaf is params]


def with_leaves(tree: Any, indices: list, value: Any) -> Any:
    """``tree`` with the leaves at ``indices`` replaced by ``value`` (traceable).

    Args:
        tree: A pytree.
        indices: From :func:`weight_leaf_paths`.
        value: The new leaf.

    Returns:
        The new pytree.
    """
    leaves, treedef = scimba.tree_util.tree_flatten(tree)
    for i in indices:
        leaves[i] = value
    return scimba.tree_util.tree_unflatten(treedef, leaves)
