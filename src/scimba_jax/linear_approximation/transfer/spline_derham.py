"""Knot-insertion transfer of a spline de Rham member on one patch.

Members: H1, H(curl), H(div), L2.

A coarse spline field IS a fine spline field: the prolongation is exact. Each
component of a member is a tensor product of 1D factors, and each factor is
prolonged by its own 1D knot-insertion matrix (``splines.knot_insertion_matrix``,
the B family on a full axis, the D family on a reduced one when the space is
D-normalised, so that ``P_{k+1} D = D P_k`` holds to round-off); the
prolongation of a component is the Kronecker product, applied axis by axis.
The breaks may be non-uniform (a reparametrised patch) and the coarse ones any
subset of the fine ones (a level made by break removal, graded or
flux-aligned breaks): each fine cell's parent is the coarse cell holding it.
``restrict_primal`` is the per-axis pseudo-inverse (exact on coarse fields),
the dual restriction is the transpose.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax import splines
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_derham_spaces,
    bspline_l2_degrees,
    bspline_per_direction,
)
from scimba_jax.linear_approximation.basis.spline_patch import (
    axis_breaks_or_uniform,
    effective_regularity,
    factor_knots,
)
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.linear_approximation.transfer.tensor import apply_axes
from scimba_jax.utils.tensor_product import kron_all


def spline_member(space: Any) -> tuple[str, tuple, tuple, bool]:
    """``(kind, orders_h1, regularities_h1, d_norm)`` of a spline space.

    Args:
        space: A variables object on a spline basis (H1, H(curl), H(div), L2).

    Returns:
        The member kind (``"h1"``, ``"hcurl"``, ``"hdiv"``, ``"l2"``), the H1
        degrees and regularities per axis, and whether the reduced factors
        are D-splines.

    Raises:
        ValueError: If the basis is not a spline space.
    """
    basis = space.trial_basis
    dim = int(space.mesh.dim)
    regularity = getattr(basis, "spline_regularity", None)
    if regularity is None:
        raise ValueError(
            "a spline transfer needs a spline space: its basis must declare "
            "`spline_regularity`."
        )
    kind = getattr(basis, "spline_kind", None) or "h1"
    declared = getattr(basis, "spline_order", None)
    if kind in ("hcurl", "hdiv"):
        orders = bspline_per_direction(declared, dim, "order")
        regularities = bspline_per_direction(regularity, dim, "regularity")
    elif kind == "l2":
        # the L2 basis declares ITS regularity (r - 1) and has prod(p_d) functions
        if declared is not None:
            orders = bspline_per_direction(declared, dim, "order")
        else:
            p = round(basis.nb_basis ** (1.0 / dim))
            orders = (p,) * dim
        regularities = tuple(r + 1 for r in bspline_per_direction(regularity, dim, ""))
    else:
        orders = bspline_per_direction(
            declared
            if declared is not None
            else round(basis.nb_basis ** (1.0 / dim)) - 1,
            dim,
            "order",
        )
        regularities = bspline_per_direction(regularity, dim, "regularity")
    d_norm = getattr(basis, "spline_normalisation", None) == "d"
    return kind, orders, regularities, d_norm


def member_components(
    kind: str, orders: tuple, regularities: tuple, dim: int
) -> list[tuple[tuple, tuple, tuple]]:
    """Per component ``(orders, regularities, reduced)`` of a member's factors."""
    if kind == "h1":
        return [(orders, regularities, (False,) * dim)]
    if kind == "l2":
        o, r = bspline_l2_degrees(orders, regularities, dim)
        return [(o, r, (True,) * dim)]
    out = []
    for o, r in bspline_derham_spaces(orders, regularities, dim, kind):
        reduced = tuple(oi < full for oi, full in zip(o, orders))
        out.append((o, r, reduced))
    return out


class SplineDerhamTransfer(AbstractTransfer):
    """Exact prolongation between two nested spline members of one patch.

    Args:
        coarse: The coarse space (H1, H(curl), H(div) or L2 member).
        fine: The fine space, same member, degree and regularity, whose
            breaks contain the coarse ones.

    Raises:
        ValueError: If the two levels are not the same member, or the fine
            knots do not contain the coarse ones.
    """

    # 1D matrices (floats) are children; counts (structural integers) aux_data.
    prolongations: tuple = ()
    restrictions: tuple = ()
    coarse_shapes: tuple = ()
    fine_shapes: tuple = ()
    kind: str = ""
    orders: tuple = ()
    regularities: tuple = ()
    parents: tuple = ()

    def __init__(self, coarse: Any, fine: Any):
        super().__init__(coarse, fine)
        kind_c, orders, regs, d_norm = spline_member(coarse)
        kind_f, orders_f, regs_f, d_norm_f = spline_member(fine)
        if (kind_c, orders, regs, d_norm) != (kind_f, orders_f, regs_f, d_norm_f):
            raise ValueError(
                "a spline h-transfer needs the same member, degree, regularity and "
                f"normalisation on both levels, got {(kind_c, orders, regs, d_norm)} "
                f"and {(kind_f, orders_f, regs_f, d_norm_f)}."
            )
        dim = int(coarse.mesh.dim)
        self.kind = kind_c
        self.orders, self.regularities = orders, regs
        components = member_components(kind_c, orders, regs, dim)
        breaks_c = [axis_breaks_or_uniform(coarse.mesh, d) for d in range(dim)]
        breaks_f = [axis_breaks_or_uniform(fine.mesh, d) for d in range(dim)]
        # the coarse cell holding each fine cell's centre, per axis
        self.parents = tuple(
            tuple(
                int(i)
                for i in np.searchsorted(c, 0.5 * (f[1:] + f[:-1]), side="right") - 1
            )
            for c, f in zip(breaks_c, breaks_f)
        )
        for c, f in zip(breaks_c, breaks_f):
            if not np.all(np.min(np.abs(c[:, None] - f[None]), axis=1) < 1e-12):
                raise ValueError(
                    "the fine breaks must contain the coarse ones (nested "
                    f"levels), got {c} and {f}."
                )
        prolongations, restrictions, shapes_c, shapes_f = [], [], [], []
        cache: dict = {}
        for c_orders, c_regs, reduced in components:
            mats = []
            for d in range(dim):
                key = (d, c_orders[d], c_regs[d], reduced[d])
                if key not in cache:
                    # the continuity caps of each level (C^0 lines) enter its knots
                    reg_c = effective_regularity(coarse.mesh, d, c_regs[d], reduced[d])
                    reg_f = effective_regularity(fine.mesh, d, c_regs[d], reduced[d])
                    kc, deg = factor_knots(
                        breaks_c[d], c_orders[d], reg_c, reduced[d], d_norm
                    )
                    kf, _ = factor_knots(
                        breaks_f[d], c_orders[d], reg_f, reduced[d], d_norm
                    )
                    family = "d" if (reduced[d] and d_norm) else "b"
                    cache[key] = splines.knot_insertion_matrix(
                        kc, kf, deg, family
                    ).toarray()
                mats.append(cache[key])
            prolongations.append(tuple(scimba.xp.asarray(m) for m in mats))
            restrictions.append(
                tuple(scimba.xp.asarray(np.linalg.pinv(m)) for m in mats)
            )
            shapes_c.append(tuple(m.shape[1] for m in mats))
            shapes_f.append(tuple(m.shape[0] for m in mats))
        self.prolongations = tuple(prolongations)
        self.restrictions = tuple(restrictions)
        self.coarse_shapes = tuple(shapes_c)
        self.fine_shapes = tuple(shapes_f)

    @staticmethod
    def _apply(dofs, matrices_per_component, in_shapes):
        out_dim = dofs.shape[-1]
        blocks, offset = [], 0
        for matrices, shape in zip(matrices_per_component, in_shapes):
            size = int(np.prod(shape))
            x = dofs[offset : offset + size].reshape(*shape, out_dim)
            offset += size
            blocks.append(apply_axes(x, matrices).reshape(-1, out_dim))
        return blocks[0] if len(blocks) == 1 else scimba.xp.concatenate(blocks, axis=0)

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Write the coarse field in the fine basis, component by component.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The same field in the fine basis, shaped like ``fine.dofsl``.
        """
        return self._apply(dofs_coarse, self.prolongations, self.coarse_shapes)

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coarse coefficients of a fine field (exact when it has some).

        Args:
            dofs_fine: DOFs on :attr:`fine`.

        Returns:
            Coarse DOFs, shaped like ``coarse.dofsl``.
        """
        return self._apply(dofs_fine, self.restrictions, self.fine_shapes)

    def prolongation_matrix(self) -> Any:
        """``P`` as a scipy CSR matrix (block diagonal over components), or ``None``.

        Returns:
            ``(n_fine, n_coarse)``, or ``None`` if the matrices are traced.
        """
        import scipy.sparse as sp

        blocks = []
        for matrices in self.prolongations:
            if any(scimba.is_tracing(m) for m in matrices):
                return None
            blocks.append(kron_all([np.asarray(m) for m in matrices]))
        return sp.block_diag(blocks, format="csr")

    def local_prolongation(self) -> tuple:
        """``P`` read on each fine cell and its parent: exact and cell-local.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        from scimba_jax.linear_approximation.transfer.tensor import _cell_weights

        dim = int(self.coarse.mesh.dim)
        n_c = tuple(int(n) for n in np.atleast_1d(self.coarse.mesh.n_cells))
        # cells in C order of their axis indices, as the structured meshes
        parent = np.ravel_multi_index(
            np.meshgrid(*[np.asarray(p) for p in self.parents], indexing="ij"), n_c
        ).reshape(-1)
        conn_f = np.asarray(self.fine.connectivity)
        conn_c = np.asarray(self.coarse.connectivity)[parent]
        out_dim = int(self.coarse.dofsl.shape[-1])
        components = member_components(self.kind, self.orders, self.regularities, dim)
        sizes = [
            int(np.prod([o + 1 for o in c_orders])) for c_orders, _, _ in components
        ]
        # the local slots of a cell: the components end to end
        slots = np.concatenate([[0], np.cumsum(sizes)])
        off_f = np.concatenate(
            [[0], np.cumsum([int(np.prod(s)) for s in self.fine_shapes])]
        )
        off_c = np.concatenate(
            [[0], np.cumsum([int(np.prod(s)) for s in self.coarse_shapes])]
        )
        k = int(slots[-1])
        blocks = np.zeros((conn_f.shape[0], k, k))
        for c in range(len(components)):
            lo, hi = slots[c], slots[c + 1]
            idx_f = np.unravel_index(conn_f[:, lo:hi] - off_f[c], self.fine_shapes[c])
            idx_c = np.unravel_index(conn_c[:, lo:hi] - off_c[c], self.coarse_shapes[c])
            mats = tuple(np.asarray(m) for m in self.prolongations[c])
            weights = _cell_weights(1, mats, tuple(idx_f), tuple(idx_c))
            blocks[:, lo:hi, lo:hi] = np.asarray(weights)[:, 0]
        # on the host: an eager slice and broadcast are two programs per level
        shape = (blocks.shape[0], out_dim, k, k)
        return (
            scimba.xp.asarray(
                np.ascontiguousarray(np.broadcast_to(blocks[:, None], shape))
            ),
            parent,
        )
