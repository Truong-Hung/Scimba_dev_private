"""Symplectic reduced bases of ``(q, p)`` systems (phase T2).

The FOM state is a two-component FE field ``(q, p)`` (``p`` the velocity, the
momentum ``X p``); the canonical form is ``omega(x, y) = q_x^T X p_y - p_x^T X
q_y`` with ``X`` the L2 mass. A basis ``Phi`` of ``2 r`` columns is symplectic
when ``Phi^T J_X Phi = J_r``, with ``J_r = [[0, I], [-I, 0]]`` and the reduced
unknowns ordered ``z = [a; b]``. Both builders give an ``X``-orthonormal and
symplectic basis (orthosymplectic), for which the symplectic inverse is
``Phi^T X``: the Galerkin projection of the reduced field is then Hamiltonian.

- ``"cotangent_lift"``: the POD of the ``q`` and ``p`` snapshots pooled, one
  scalar basis ``Psi`` on both components (``Phi = diag(Psi, Psi)``; it is the
  existing ``"shared"`` block of ``POD``, so this builder only checks it);
- ``"complex_svd"``: the SVD of ``Q + i P``; the modes ``a_j + i b_j`` give the
  columns ``[a_j; b_j]`` and ``[-b_j; a_j]`` (Peng and Mohseni 2016).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.basis import ReducedBasis, energy_rank
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.time_bases import TimePOD
from scimba_jax.rom.time_structures import canonical_matrix

__all__ = ["SymplecticPOD", "symplectic_defect"]

#: The symplectic builders.
METHODS = ("cotangent_lift", "complex_svd")


def _components(modes: Any) -> tuple:
    """``(q rows, p rows)`` of node-major, component-minor full modes ``(2 Nn, k)``."""
    return modes[0::2], modes[1::2]


def symplectic_defect(basis: Any) -> float:
    """``max |Phi^T J_X Phi - J_r|`` (eager): 0 for a symplectic basis.

    Args:
        basis: A :class:`ReducedBasis` of a two-component space, reduced
            unknowns ``z = [a; b]``.

    Returns:
        The largest entry of the defect.

    Raises:
        ValueError: If the basis is not on two components.
    """
    phi = basis.full_modes()
    if phi.shape[0] % 2 or phi.shape[1] % 2:
        raise ValueError("a symplectic basis acts on (q, p): even sizes")
    # X acts alike on the two components: (X Phi)_q = X Phi_q, (X Phi)_p = X Phi_p
    weighted = basis.full_inner_product().apply(phi)
    q, p = _components(phi)
    wq, wp = _components(weighted)
    gram = q.T @ wp - p.T @ wq
    return float(scimba.xp.max(scimba.xp.abs(gram - canonical_matrix(phi.shape[1]))))


class SymplecticPOD(TimePOD):
    """Orthosymplectic POD basis of ``(q, p)`` time snapshots.

    ``r`` is the number of ``q``-modes: the basis has ``2 r`` columns and the
    reduced state ``z = [a; b]`` is canonical (``a`` the coordinates of ``q``,
    ``b`` those of ``p`` for the cotangent lift).

    Args:
        r: Number of mode pairs, or None (then ``tol``).
        tol: Relative discarded energy.
        method: ``"cotangent_lift"`` or ``"complex_svd"``.
        inner_product: See ``AbstractBasisBuilder`` (the mass of ONE component).
        space: The two-component FE variables of ``(q, p)``.
        **options: The other arguments of ``POD`` (cotangent lift only).

    Raises:
        ValueError: On an unknown method.
        NotImplementedError: For ``r_max`` with the complex SVD.
    """

    def __init__(
        self,
        r: Any = None,
        tol: Any = None,
        method: str = "cotangent_lift",
        inner_product: Any = None,
        space: Any = None,
        **options: Any,
    ):
        if method not in METHODS:
            raise ValueError(f"method={method!r}: pick one of {METHODS}")
        if method == "complex_svd" and options.get("r_max") is not None:
            raise NotImplementedError("complex_svd does not take r_max")
        super().__init__(r, tol, inner_product, space, **options)
        self.symplectic_method = method

    def build(self, snapshots: Any, **kwargs: Any) -> ReducedBasis:
        """The symplectic basis of the pooled time snapshots (eager).

        Args:
            snapshots: A :class:`~scimba_jax.rom.time_snapshots.TimeSnapshots`
                of ``(q, p)`` (two components, node-major).
            **kwargs: See ``POD.build``.

        Returns:
            The :class:`ReducedBasis` (checked symplectic).

        Raises:
            ValueError: If the snapshots are not a two-component field, or the
                built basis fails the symplectic check.
        """
        if self.symplectic_method == "cotangent_lift":
            basis = super().build(snapshots, **kwargs)
            if getattr(basis, "components", 1) != 2 or basis.kind != "shared":
                raise ValueError(
                    "the cotangent lift needs ONE two-component FE space (q, p) "
                    "(a 'shared' block of two components)"
                )
        else:
            basis = self._complex(snapshots)
        defect = symplectic_defect(basis)
        if defect > 1e-8:
            raise ValueError(f"the basis is not symplectic: defect {defect:.2e}")
        return basis

    def _complex(self, snapshots: Any) -> ReducedBasis:
        """The complex SVD of ``Q + i P`` in the ``X`` product (eager)."""
        pooled = snapshots.to_snapshots(self.pool)
        values, spaces = pooled.values, tuple(pooled.spaces)
        layouts = self._layouts(values.shape[0], spaces)
        if len(layouts) != 1 or layouts[0].components != 2:
            raise ValueError("complex_svd needs ONE two-component FE space (q, p)")
        (ip,) = self._products(layouts)
        q, p = _components(values)
        z = np.asarray(scimba.device_get(q)) + 1j * np.asarray(scimba.device_get(p))
        chol = np.linalg.cholesky(np.asarray(scimba.device_get(ip.dense())))
        u, s, _ = np.linalg.svd(chol.T @ z, full_matrices=False)
        k = self.r if self.r is not None else energy_rank(s, self.tol)
        u = np.linalg.solve(chol.T, u[:, :k])
        a, b = u.real, u.imag
        n_nodes = a.shape[0]
        top = np.concatenate([a, -b], axis=1)  # q rows of [c; d]
        bottom = np.concatenate([b, a], axis=1)  # p rows
        modes = np.stack([top, bottom], axis=1).reshape(2 * n_nodes, 2 * k)
        return ReducedBasis(
            scimba.xp.asarray(modes),
            InnerProduct.block_diagonal([ip], (2,)),
            singular_values=scimba.xp.asarray(s),
            space=self._block_spaces(layouts, spaces)[0],
            kind="monolithic",
            components=1,
        )
