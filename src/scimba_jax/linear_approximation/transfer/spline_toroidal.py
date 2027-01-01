"""One poloidal multigrid per toroidal frequency: ``ToroidalModeMG`` (plan P7).

On ``V_pol x V_tor`` (:class:`~...spline_multipatch.ToroidalSplineDeRham`, a
block ``g_pol * n + j``) an operator ``sum_t A_t x F_t`` with circulant
symmetric ``F_t`` (the periodic masses and stiffness of uniform cells) is
block diagonal in the real DFT of the toroidal index (``solvers/schwarz/
frequencies.py``, the transform of ``FrequencyMG``): frequency ``l`` is the
poloidal problem ``sum_t f_t(l) A_t`` on its cos and sin columns. Its cycle
is one poloidal ``MG`` (Galerkin levels) refreshed with the blocks
``sum_t f_t(l) B_t`` (``B_t`` the element blocks of ``A_t``), every frequency
in one ``lax.map``, and the cycles of all frequencies and slots in one
``vmap``. Design and measurements: basis NOTES, "Toroidal product (P7)".
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

import scimba
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def circulant_symbols(frequencies: Any, matrices: list) -> np.ndarray:
    """``f_t(l)``: the eigenvalue of each circulant symmetric matrix per frequency.

    Args:
        frequencies: A ``FactorFrequencies`` of the toroidal factor.
        matrices: ``(n, n)`` circulant symmetric matrices.

    Returns:
        ``(n_groups, n_terms)``.
    """
    q = frequencies.q[:, :, 0]  # the cos column, active at every frequency
    return np.stack([np.einsum("pg,pq,qg->g", q, m, q) for m in matrices], axis=1)


def toroidal_frequencies(n_poloidal: int, n_toroidal: int) -> Any:
    """The real DFT of ``n_toroidal`` periodic cells of one DOF each.

    Args:
        n_poloidal: Poloidal DOFs.
        n_toroidal: Toroidal cells.

    Returns:
        The ``FactorFrequencies`` (cos and sin slots per frequency).
    """
    from scimba_jax.linear_approximation.solvers.schwarz.frequencies import (
        _dft_groups,
    )

    return _dft_groups(n_poloidal, n_toroidal, None, np.arange(n_toroidal)[:, None])


def _refresh_all(shell: Any, old: tuple, plan: Any, terms: list, symbols: Any) -> Any:
    from scimba_jax.linear_approximation.solvers.multigrid import _refresh_body

    def one(coefficients):
        blocks = scimba.tree_util.tree_map(
            lambda *b: sum(c * x for c, x in zip(coefficients, b)), *terms
        )
        return _refresh_body(shell, old, plan, None, blocks)

    return scimba.lax.map(one, symbols)


_refreshed_all = scimba.jit(_refresh_all)


class _ModeConfig:
    """The static part (equal by value): the transform and the values' axes."""

    def __init__(self, frequencies: Any, axes: Any, cycles: int):
        self.frequencies, self.axes, self.cycles = frequencies, axes, int(cycles)
        leaves, treedef = scimba.tree_util.tree_flatten(
            axes, is_leaf=lambda x: x is None
        )
        self._key = (frequencies, treedef, tuple(leaves), self.cycles)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ModeConfig) and self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)


class ToroidalModeMG(ScimbaPytree):
    """``Q blockdiag_l(V_l) Q^T`` on a ``V_pol x V_tor`` block, ``V_l`` poloidal cycles.

    Args:
        mg: A set-up poloidal ``MG`` with Galerkin coarse levels (its
            structure serves every frequency).
        terms: The poloidal containers ``A_t`` (the structure of ``mg``'s
            finest scheme).
        factors: The toroidal circulant symmetric ``F_t`` (dense ``(n, n)``).
        cycles: Cycles per application.
    """

    def __init__(self, mg: Any, terms: list, factors: list, cycles: int = 1):
        from scimba_jax.linear_approximation.solvers.schwarz.frequencies import (
            _shared_structure,
        )
        from scimba_jax.linear_approximation.transfer.hierarchy import Level

        finest = mg.hierarchy.finest
        frequencies = toroidal_frequencies(finest.n_dofs, factors[0].shape[0])
        blocks = [
            Level(None, a, finest.dofsl_lin, finest.shape, finest.n_dofs).blocks
            for a in terms
        ]
        shell = copy.copy(mg)
        shell._states, shell._factors = None, None
        self._set_up = (shell, (mg._states, mg._factors), mg.refresh_plan())
        self.blocks = blocks
        self.symbols = scimba.xp.asarray(circulant_symbols(frequencies, factors))
        full = _refreshed_all(*self._set_up, blocks, self.symbols)
        values, axes = _shared_structure(full)
        # the leaves equal at every frequency (integer tables), kept once
        self._shared = tuple(
            np.shape(a) != np.shape(b)
            for a, b in zip(
                scimba.tree_util.tree_leaves(full), scimba.tree_util.tree_leaves(values)
            )
        )
        self.config = _ModeConfig(frequencies, axes, cycles)
        self.mg, self.values = shell, values

    def with_weights(self, weights: Any) -> "ToroidalModeMG":
        """The cycles of ``sum_t w_t A_t x F_t`` (``w`` may be traced: a batch).

        Args:
            weights: ``(n_terms,)``.

        Returns:
            A refreshed copy.
        """
        values = _refreshed_all(*self._set_up, self.blocks, self.symbols * weights)
        out = copy.copy(self)
        leaves, treedef = scimba.tree_util.tree_flatten(values)
        out.values = scimba.tree_util.tree_unflatten(
            treedef, [x[0] if s else x for x, s in zip(leaves, self._shared)]
        )
        return out

    def __call__(self, r: Any) -> Any:
        """``Q blockdiag_l(V_l) Q^T r``.

        Args:
            r: ``(n_pol * n,)``.

        Returns:
            The correction, same shape.
        """
        from scimba_jax.linear_approximation.solvers.schwarz.frequencies import (
            _with_values,
        )

        frequencies, cycles = self.config.frequencies, self.config.cycles
        y = frequencies.forward(r)  # (G, n_pol, 2)

        def one(values, rhs):
            cycle = _with_values(self.mg, values)
            u = scimba.xp.zeros_like(rhs)
            for _ in range(cycles):
                u = cycle.cycle(u, rhs)
            return u

        def group(values, rhs):  # the cos and sin slots share the cycle
            return scimba.vmap(lambda b: one(values, b), in_axes=1, out_axes=1)(rhs)

        z = scimba.vmap(group, in_axes=(self.config.axes, 0))(self.values, y)
        z = z * scimba.xp.asarray(frequencies.active, dtype=z.dtype)[:, None, :]
        return frequencies.backward(z)


def held_operators(seq3: Any, kind: str) -> tuple:
    """``(S, M, mask)``: ``alpha S + tau M``, the Hodge-Laplacian, boundary held.

    ``S = F D^T M' D F + (I - F)`` and ``M = F M F``, ``F`` the free DOFs.

    Args:
        seq3: A :class:`~...spline_multipatch.ToroidalSplineDeRham`.
        kind: ``"h1"`` or ``"hcurl"``.

    Returns:
        Two ``SparseIncidence`` and the free mask.
    """
    import scipy.sparse as sp

    mask = held_operators_mask(seq3, kind)
    free = sp.diags(mask)
    stiffness = free @ seq3.hodge_laplacian(kind) @ free + sp.diags(1.0 - mask)
    return _incidence(stiffness), _incidence(free @ seq3.mass(kind) @ free), mask


def _incidence(matrix: Any) -> Any:
    from scimba_jax.linear_approximation.basis.derham import SparseIncidence

    coo = matrix.tocoo()
    return SparseIncidence(coo.data, coo.row, coo.col, coo.shape)


def _smoother(kind: str) -> Any:
    """Chebyshev over cell closures (H1, L2), multiplicative AFW stars (vector)."""
    from scimba_jax.linear_approximation.solvers.schwarz.patches import (
        SplineSupportStars,
    )
    from scimba_jax.linear_approximation.solvers.schwarz.schwarz import Schwarz
    from scimba_jax.linear_approximation.solvers.smoothers import (
        ChebyshevSmoother,
        cell_closure_patches,
    )

    if kind in ("h1", "l2"):
        inner = Schwarz(
            patches=cell_closure_patches,
            combine="additive",
            local_solver="inverse",
            scaling="multiplicity",
        )
        return ChebyshevSmoother(lower_fraction=None, inner=inner)
    return Schwarz(
        patches=SplineSupportStars(),
        combine="multiplicative",
        local_solver="auto",
        sweep_colours="coupling",
    )


class ToroidalHodgePreconditioner(ScimbaPytree):
    """``alpha D^T M D + tau M`` on the 3D H1, H(curl) or H(div) member.

    H1: one :class:`ToroidalModeMG`, the frequency operators ``m(l) (alpha
    K[R] + tau M[R]) + alpha k(l) M[1/R]``. H(curl) (``tau > 0``): the block
    diagonal of the poloidal H(curl) block (``m(l) (alpha C[R] + tau M[R]) +
    alpha k(l) M[1/R]``, AFW stars) and of the ``E_phi`` block (``d(l) (alpha
    K[1/R] + tau M[1/R])``), plus the gradients ``D_0 B_0 D_0^T``, ``B_0``
    the H1 cycles of ``tau D_0^T M_1 D_0`` (Hiptmair). ``m``, ``k``, ``d``:
    the symbols of ``M_S``, ``G^T M_D G`` and ``M_D``. H(div) (``tau > 0``):
    the block diagonal of ``B_pol`` (``d(l) (alpha K_div[1/R] + tau
    M_div[1/R])``, AFW stars) and of ``B_phi`` (the L2 masses ``alpha k(l)
    M[1/R] + tau m(l) M[R]``), plus the curls ``D_1 B_1 D_1^T``, ``B_1`` the
    H(curl) blocks above on ``tau (C + M)`` (Hiptmair-Xu, the ADS split).

    Args:
        seq3: The 3D sequence.
        kind: ``"h1"``, ``"hcurl"`` or ``"hdiv"``.
        n_levels: Poloidal levels (by break removal).
        alpha: Derivative coefficient.
        tau: Mass coefficient.

    Raises:
        ValueError: On another member.
    """

    def __init__(
        self,
        seq3: Any,
        kind: str,
        n_levels: int = 2,
        alpha: float = 1.0,
        tau: float = 0.0,
    ):
        from scimba_jax.linear_approximation.basis.spline_multipatch import (
            _reciprocal,
        )
        from scimba_jax.linear_approximation.solvers.multigrid import MG
        from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
            HodgeWeakForm,
        )

        seq, tor, r = seq3.poloidal, seq3.toroidal, seq3.radius
        w = (1.0, 1.0) if r is None else (r, _reciprocal(r))
        g = tor.incidence.toarray()
        k_s = g.T @ tor.mass1 @ g

        def modes(member, forms, factors):
            template = HodgeWeakForm(2, member, alpha=1.0, tau=1.0)
            mg = MG(seq.hierarchy(member, template, n_levels), _smoother(member))
            terms = [
                seq.container(member, HodgeWeakForm(2, member, alpha=a, tau=t))
                for a, t in forms
            ]
            return ToroidalModeMG(mg, terms, factors)

        def scalar_or_curl(member):
            forms = [(w[0], None), (None, w[0]), (None, w[1])]
            return modes(member, forms, [tor.mass0, tor.mass0, k_s])

        if kind not in ("h1", "hcurl", "hdiv"):
            raise ValueError(f"kind must be h1, hcurl or hdiv, got {kind!r}.")
        self.kind = kind
        if kind == "hdiv":
            # B_pol: d(l) (alpha K_div[1/R] + tau M_div[1/R]); B_phi: the L2
            # masses alpha k(l) M[1/R] + tau m(l) M[R]; the kernel of div (the
            # curls) through D_1 B_1 D_1^T, B_1 the blocks of the H(curl) case
            forms = [(w[1], None), (None, w[1])]
            self.div = modes("hdiv", forms, [tor.mass1, tor.mass1])
            self.l2 = modes("l2", [(None, w[1]), (None, w[0])], [k_s, tor.mass0])
            self.n_div = seq.n_global("hdiv") * tor.n
            d1 = seq3.derivative[("hcurl", "hdiv")]
            self.d1, self.d1t = _incidence(d1), _incidence(d1.T)
        self.mask = {
            k: scimba.xp.asarray(held_operators_mask(seq3, k))
            for k in {"h1", "hcurl", kind}
        }
        if kind != "hdiv":
            self.h1 = scalar_or_curl("h1")
        if kind != "h1":
            self.curl = scalar_or_curl("hcurl")
            forms = [(w[1], None), (None, w[1])]
            self.phi = modes("h1", forms, [tor.mass1, tor.mass1])
            self.n_curl = seq.n_global("hcurl") * tor.n
        if kind == "hcurl":
            d0 = seq3.derivative[("h1", "hcurl")]
            self.d0, self.d0t = _incidence(d0), _incidence(d0.T)
        self._weights(alpha, tau)

    def _weights(self, alpha: Any, tau: Any) -> None:
        if self.kind == "hdiv":
            self.div = self.div.with_weights(scimba.xp.stack([alpha, tau]))
            self.l2 = self.l2.with_weights(scimba.xp.stack([alpha, tau]))
            # B_1 inverts tau D_1^T M_2 D_1 on the curls: curl-curl plus a mass
            self.curl = self.curl.with_weights(scimba.xp.stack([tau, tau, tau]))
            self.phi = self.phi.with_weights(scimba.xp.stack([tau, tau]))
            return
        if self.kind == "h1":
            self.h1 = self.h1.with_weights(scimba.xp.stack([alpha, tau, alpha]))
            return
        self.h1 = self.h1.with_weights(scimba.xp.stack([tau, 0.0 * tau, tau]))
        self.curl = self.curl.with_weights(scimba.xp.stack([alpha, tau, alpha]))
        self.phi = self.phi.with_weights(scimba.xp.stack([alpha, tau]))

    def with_weights(self, alpha: Any, tau: Any) -> "ToroidalHodgePreconditioner":
        """The same structure for other coefficients (traced: one per batch member).

        Args:
            alpha: Derivative coefficient.
            tau: Mass coefficient.

        Returns:
            A refreshed copy.
        """
        out = copy.copy(self)
        out._weights(
            scimba.xp.asarray(alpha, dtype=float), scimba.xp.asarray(tau, dtype=float)
        )
        return out

    def __call__(self, r: Any) -> Any:
        """The preconditioned residual (held DOFs: identity).

        Args:
            r: ``(n_global,)``.

        Returns:
            Same shape.
        """
        m = self.mask[self.kind].astype(r.dtype)
        if self.kind == "h1":
            return m * self.h1(m * r) + (1.0 - m) * r
        if self.kind == "hdiv":
            m1 = self.mask["hcurl"].astype(r.dtype)
            f = m * r
            z = scimba.xp.concatenate(
                [self.div(f[: self.n_div]), self.l2(f[self.n_div :])]
            )
            g = m1 * (self.d1t @ f)
            g = scimba.xp.concatenate(
                [self.curl(g[: self.n_curl]), self.phi(g[self.n_curl :])]
            )
            z = z + self.d1 @ (m1 * g)
            return m * z + (1.0 - m) * r
        m0 = self.mask["h1"].astype(r.dtype)
        f = m * r
        z = scimba.xp.concatenate(
            [self.curl(f[: self.n_curl]), self.phi(f[self.n_curl :])]
        )
        z = z + self.d0 @ (m0 * self.h1(m0 * (self.d0t @ f)))
        return m * z + (1.0 - m) * r


def held_operators_mask(seq3: Any, kind: str) -> np.ndarray:
    """The free mask of a member (0 on the poloidal boundary DOFs)."""
    mask = np.ones(seq3.n_global(kind))
    mask[seq3.boundary_dofs(kind)] = 0.0
    return mask
