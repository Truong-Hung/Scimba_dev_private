"""Transfer of vector element spaces: Raviart-Thomas and Nédélec.

The coarse space is contained in the fine one on a 2:1 refinement, so the
prolongation is exact; it is fitted by least squares on the real bases (signs
included). :class:`VectorElementTransfer` fits one dense matrix on the whole
mesh; :class:`NestedVectorElementTransfer` fits one small matrix per fine cell
on a nested (GMSH) hierarchy, where the parent's unit-cell point of a child's
point is known.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.derham import (
    _signed,
    _unit_grid,
    _values_at,
    _vector_columns,
    overdetermined_per_direction,
    sample_points_per_cell,
)
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer


def vector_element_prolongation(
    coarse: Any, fine: Any, tol: float = 1e-9
) -> np.ndarray:
    """The exact prolongation matrix, by least squares on the bases.

    ``P`` makes the fine expansion of ``P d`` equal the coarse expansion of ``d``
    everywhere; the residual is checked.

    Args:
        coarse: The coarse space.
        fine: The fine space.
        tol: Residual beyond which one refuses.

    Returns:
        ``(n_fine, n_coarse)``.

    Raises:
        ValueError: If the coarse space is not contained in the fine one.
    """
    # On the fine mesh: the most DOFs to determine, cells inside the coarse ones.
    points = sample_points_per_cell(fine.mesh)
    a_fine = _vector_columns(fine, points)
    a_coarse = _vector_columns(coarse, points)
    matrix, *_ = np.linalg.lstsq(a_fine, a_coarse, rcond=None)

    residual = float(np.abs(a_fine @ matrix - a_coarse).max())
    scale = float(np.abs(a_coarse).max())
    if residual > tol * max(scale, 1.0):
        raise ValueError(
            f"the coarse vector space is not contained in the fine one: the "
            f"best fine field reproducing a coarse basis function is off by "
            f"{residual:.2e} (scale {scale:.2e}). A vector-element transfer is "
            f"an exact interpolation and there is nothing to interpolate here. "
            f"Check that the two levels differ by a nested refinement and carry "
            f"the same element family and order."
        )
    return matrix


class VectorElementTransfer(AbstractTransfer):
    """Exact prolongation between two nested RT or Nédélec spaces.

    The matrix is a pytree child and dense (``n_fine x n_coarse``).

    Args:
        coarse: The coarse space (``VariablesVectorElement``).
        fine: The fine space.

    Raises:
        ValueError: If one of the two is not a vector space, or if the two are
            not nested.
    """

    prolongation: Any = None
    restriction: Any = None

    def __init__(self, coarse: Any, fine: Any):
        super().__init__(coarse, fine)
        for space, name in ((coarse, "coarse"), (fine, "fine")):
            if getattr(space.trial_basis, "dof_layout", None) is None:
                raise ValueError(
                    f"the {name} space does not declare a dof_layout, so it is "
                    f"not a vector element. RT and Nedelec carry one; a nodal "
                    f"space is transferred by StructuredTransfer."
                )
        matrix = vector_element_prolongation(coarse, fine)
        self.prolongation = scimba.xp.asarray(matrix)
        # The primal restriction is the pseudo-inverse; the dual one is derived.
        self.restriction = scimba.xp.asarray(np.linalg.pinv(matrix))

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coarse field, written exactly in the fine DOFs.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The coarse field expressed in the fine basis, shaped like
            ``fine.dofsl``.
        """
        shape = self.fine.dofsl.shape
        return (self.prolongation @ dofs_coarse.reshape(-1)).reshape(shape)

    def local_prolongation(self) -> tuple:
        """The dense matrix cut into one block per fine cell, checked to be local.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.

        Raises:
            ValueError: If an entry of ``P`` lies outside the parent's
                columns, i.e. the prolongation is not local by cell.
        """
        from scimba_jax.linear_approximation.transfer.modal import (
            _parent_and_slot,
            structured_children_nd,
        )

        dim = int(self.coarse.mesh.dim)
        counts = tuple(int(n) for n in np.atleast_1d(self.coarse.mesh.n_cells))
        if len(counts) == 1 and dim > 1:
            counts = counts * dim
        parent, _ = _parent_and_slot(structured_children_nd(counts))
        conn_fine = np.asarray(self.fine.connectivity)
        conn_coarse = np.asarray(self.coarse.connectivity)[parent]
        matrix = np.asarray(self.prolongation)
        rows = matrix[conn_fine]  # (n_fine_cells, k_fine, n_coarse_dofs)
        per_cell = np.take_along_axis(rows, conn_coarse[:, None, :], axis=2)
        kept = np.zeros_like(rows)
        np.put_along_axis(kept, conn_coarse[:, None, :], per_cell, axis=2)
        leak = float(np.abs(rows - kept).max())
        scale = max(float(np.abs(matrix).max()), 1.0)
        if leak > 1e-10 * scale:
            raise ValueError(
                f"the vector-element prolongation is not local by cell: an entry "
                f"of {leak:.2e} (scale {scale:.2e}) lies outside the parent "
                "cell's columns, so Galerkin coarsening by cell blocks would "
                "drop it."
            )
        out_dim = int(self.coarse.dofsl.shape[-1])
        shape = (per_cell.shape[0], out_dim) + per_cell.shape[1:]
        return scimba.xp.broadcast_to(
            scimba.xp.asarray(per_cell)[:, None], shape
        ), parent

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The best coarse representation of the fine field (pseudo-inverse).

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            The coarse representation of the fine field, shaped like
            ``coarse.dofsl``.
        """
        shape = self.coarse.dofsl.shape
        return (self.restriction @ dofs_fine.reshape(-1)).reshape(shape)


def _signed_values(space: Any, cell: Any, points: Any, unit: Any) -> scimba.xp.ndarray:
    """``(n_points * dim, nb_basis)``: the global basis functions living on ``cell``."""
    values = scimba.vmap(lambda x, y: _values_at(space.trial_basis, cell, x, y)[0])(
        points, unit
    )  # (n_points, nb_basis, dim)
    signs = _signed(space, cell)
    if signs is not None:
        values = values * signs[None, :, None]
    return scimba.xp.transpose(values, (0, 2, 1)).reshape(-1, values.shape[1])


@functools.partial(scimba.jit, static_argnums=5)
def _cell_relations(
    coarse: Any,
    fine: Any,
    parent: scimba.xp.ndarray,
    slot: scimba.xp.ndarray,
    unit: scimba.xp.ndarray,
    batch_size: int,
) -> tuple:
    """Per fine cell: ``P_f``, its inverse, fit residual, seam gap, rank margin."""
    rule = (unit, scimba.xp.full(unit.shape[0], 1.0 / unit.shape[0]))

    dim = unit.shape[1]

    def one(args):
        cell, cell_parent, cell_slot = args
        # Child `2a+b` (`4a+2b+c` in 3D) is the sub-cell whose corner is at
        # `(a, b, ...) / 2` in its parent: the slot's bits, first axis slowest.
        bits = [(cell_slot >> (dim - 1 - d)) & 1 for d in range(dim)]
        corner = scimba.xp.stack(bits).astype(unit.dtype)
        unit_parent = (corner[None, :] + unit) / 2.0
        _, points = fine.mesh._local_weights_points(cell, rule)
        _, seen = coarse.mesh._local_weights_points(cell_parent, (unit_parent, rule[1]))
        a_fine = _signed_values(fine, cell, points, unit)
        a_coarse = _signed_values(coarse, cell_parent, points, unit_parent)
        relation = scimba.xp.linalg.pinv(a_fine) @ a_coarse
        residual = scimba.xp.abs(a_fine @ relation - a_coarse).max()
        scale = scimba.xp.abs(a_coarse).max()
        gap = scimba.xp.abs(points - seen).max()
        singular = scimba.xp.linalg.svd(a_fine, compute_uv=False)
        return (
            relation,
            scimba.xp.linalg.pinv(relation),
            residual / scale,
            gap,
            singular[-1] / singular[0],
        )

    return scimba.lax.map(
        one, (scimba.xp.arange(parent.shape[0]), parent, slot), batch_size=batch_size
    )


class _ScaledUnitCell:
    """A one-cell stand-in for a mesh: the unit cell mapped by ``x -> scale x``.

    What a logical evaluator (``local_basis_by_logical(y, i, mesh)``) reads of a
    mesh to apply its Piola map: ``dim`` and the cell map, here of Jacobian
    ``scale I``. ``scale = 1`` gives the reference shape functions.
    """

    def __init__(self, dim: int, scale: float):
        self.dim = self.ambient_dim = int(dim)
        self.scale = float(scale)
        self.mapping = self

    def _unit_hypercube_to_cell(self, i: Any, x_hat: Any) -> Any:
        return x_hat

    def local_mapping(self, x: Any) -> Any:
        return self.scale * x


def reference_child_relations(
    coarse: Any,
    fine: Any,
    per_direction: int | None = None,
    tol: float = 1e-9,
    ratio: int = 2,
) -> np.ndarray:
    """``L_s`` per child slot: the coarse shape functions in the fine ones.

    On the reference cell. The child ``s`` is the sub-cell
    ``F_s(y) = (c_s + y) / r`` of its parent's unit cell (``r = 1``: the same
    cell at two degrees, a p-multigrid step). A field mapped by a Piola map
    (contravariant, covariant or as a density) is written in the child's own
    frame by the Piola map of
    ``F_s^-1`` (Jacobian ``r I``), whatever the cell map: the map of the child
    and of the parent cancel (doc_math transfer 03). So ``L_s`` depends on
    neither the cell nor the geometry, as Lagrange's child matrices
    (``NestedTransfer``). The orientation signs are the cells'.

    Args:
        coarse: The coarse space (its basis has ``local_basis_by_logical``).
        fine: The fine space, the same element family and degree or higher.
        per_direction: Sampling points per direction; by default a twice
            overdetermined fit.
        tol: Relative fit residual beyond which the coarse element is not
            contained in the fine one.
        ratio: ``r``, children per direction (slots in the ``r a + b`` order).

    Returns:
        ``(r**dim, nb_fine, nb_coarse)``.

    Raises:
        ValueError: If the sampling does not determine the fine basis, or if the
            coarse element is not contained in the fine one.
    """
    dim = int(fine.mesh.dim)
    fine_eval = fine.trial_basis.local_basis_by_logical
    coarse_eval = coarse.trial_basis.local_basis_by_logical
    if per_direction is None:
        per_direction = overdetermined_per_direction(
            int(fine.trial_basis.nb_basis), dim
        )
    unit = _unit_grid(per_direction, dim)
    same, scaled = _ScaledUnitCell(dim, 1.0), _ScaledUnitCell(dim, float(ratio))

    def flat(values: Any) -> np.ndarray:
        values = np.asarray(scimba.to_numpy(values))  # (n_points, nb, comp)
        return np.transpose(values, (0, 2, 1)).reshape(-1, values.shape[1])

    a_fine = flat(scimba.vmap(lambda y: fine_eval(y, 0, same))(scimba.xp.asarray(unit)))
    singular = np.linalg.svd(a_fine, compute_uv=False)
    if singular[-1] < 1e-10 * singular[0]:
        raise ValueError(
            "the sampling does not determine the fine basis on the reference cell "
            f"(smallest relative singular value {singular[-1] / singular[0]:.1e}): "
            "raise per_direction."
        )
    out = []
    for slot in range(ratio**dim):
        digits = [(slot // ratio ** (dim - 1 - d)) % ratio for d in range(dim)]
        corner = np.array(digits, dtype=float)
        points = scimba.xp.asarray((corner[None, :] + unit) / ratio)
        a_coarse = flat(scimba.vmap(lambda y: coarse_eval(y, 0, scaled))(points))
        relation, *_ = np.linalg.lstsq(a_fine, a_coarse, rcond=None)
        residual = np.abs(a_fine @ relation - a_coarse).max()
        if residual > tol * max(float(np.abs(a_coarse).max()), 1.0):
            raise ValueError(
                f"the coarse vector space is not contained in the fine one: on the "
                f"reference child {slot} the best fine field is off by {residual:.2e}. "
                "Check that the two levels carry the same element family and order."
            )
        out.append(relation)
    return np.stack(out)


class NestedVectorElementTransfer(AbstractTransfer):
    """Exact prolongation between two RT, Nédélec or density-mapped DQ spaces.

    On two levels of a nested hierarchy.

    One matrix per fine cell, ``P_f = diag(s_f) L_f diag(s_K)``. With
    ``frame="reference"`` (the default) ``L_f`` is the child slot's reference
    matrix (:func:`reference_child_relations`): the levels need to be nested in
    reference space only (a child is the sub-square of its parent's unit cell),
    as for ``NestedTransfer``, so levels that each sample a curved geometry
    (a cell list re-sampled per level) qualify. With ``frame="physical"`` it is
    fitted by least squares on the signed bases at points of the child, read in
    the parent at their known unit-cell point, and the two must coincide
    (exactly nested geometry; the same matrices then, transfer NOTES).
    Prolonging gathers the parent's DOFs, applies ``P_f`` and averages the shared
    fine DOFs (equal values, written by every cell holding them).

    Args:
        coarse: The coarse ``VariablesVectorElement``.
        fine: The fine one, on the next level of the hierarchy.
        children_of: ``(n_coarse_cells, 2**dim)`` fine cells of each coarse
            cell, in the ``2a+b`` order (``4a+2b+c`` in 3D), or ``(n_cells, 1)``
            for the same cells at a lower degree (reference frame):
            ``MeshHierarchy.children_of(level)``, or ``structured_children_nd``
            on a Cartesian grid.
        per_direction: Sampling points per direction and per fine cell; by
            default enough for a twice overdetermined fit.
        tol: Relative fit residual beyond which the two spaces are not nested.
        batch_size: Fine cells per batch of the setup.
        frame: ``"reference"`` or ``"physical"`` (see above); a basis without a
            logical evaluator (``local_basis_by_logical``) is fitted physically.

    Raises:
        ValueError: If a space is not a vector element, if ``children_of`` does
            not match the cell counts, if the sampling does not determine the
            fine basis, if a child is not the sub-square of its parent, or if
            the coarse space is not contained in the fine one.
    """

    # Floats are children; the integer tables are numpy topology.
    per_cell: Any = None
    per_cell_inverse: Any = None

    def __init__(
        self,
        coarse: Any,
        fine: Any,
        children_of: np.ndarray,
        per_direction: int | None = None,
        tol: float = 1e-9,
        batch_size: int = 4096,
        frame: str = "reference",
    ):
        super().__init__(coarse, fine)
        from scimba_jax.linear_approximation.transfer.modal import _parent_and_slot

        if frame not in ("reference", "physical"):
            raise ValueError(f"frame must be 'reference' or 'physical', got {frame!r}.")

        for space, name in ((coarse, "coarse"), (fine, "fine")):
            if (
                getattr(space.trial_basis, "dof_layout", None) is None
                and getattr(space.trial_basis, "derham_kind", None) != "l2"
            ):
                raise ValueError(
                    f"the {name} space does not declare a dof_layout, so it is "
                    "not a vector element; a nodal space on a nested hierarchy "
                    "is transferred by NestedTransfer."
                )
        children_of = np.asarray(children_of)
        n_coarse_cells = int(coarse.mesh.n_cells_total)
        n_fine_cells = int(fine.mesh.n_cells_total)
        dim = int(fine.mesh.dim)
        width = children_of.shape[1] if children_of.ndim == 2 else 0
        ratio = int(round(width ** (1.0 / dim))) if width else 0
        if (
            children_of.shape != (n_coarse_cells, max(ratio, 1) ** dim)
            or ratio not in (1, 2)
            or int(children_of.max()) + 1 != n_fine_cells
        ):
            raise ValueError(
                f"children_of should be ({n_coarse_cells}, {2**dim}) (or "
                f"({n_coarse_cells}, 1): the same cells at two degrees) and name "
                f"the {n_fine_cells} fine cells, got {children_of.shape} naming "
                f"{int(children_of.max()) + 1}."
            )
        parent, slot = _parent_and_slot(children_of)
        logical = all(
            getattr(space.trial_basis, "local_basis_by_logical", None) is not None
            for space in (coarse, fine)
        )
        if ratio == 1 and not (frame == "reference" and logical):
            raise ValueError(
                "a degree step (children_of (n, 1)) is set up in the reference "
                "frame only: both bases need local_basis_by_logical."
            )
        if frame == "reference" and logical:
            per_cell, inverse = self._reference(coarse, fine, parent, slot, tol, ratio)
        else:
            per_cell, inverse = self._physical(
                coarse, fine, parent, slot, per_direction, tol, batch_size
            )
        self.per_cell = per_cell
        self.per_cell_inverse = inverse
        self.parent = parent
        self.slot = slot
        self.conn_fine = np.asarray(fine.connectivity)
        self.conn_parent = np.asarray(coarse.connectivity)[parent]
        # How many fine cells write each fine DOF, and each coarse DOF.
        n_fine, n_coarse = fine.dofsl.shape[0], coarse.dofsl.shape[0]
        fine_count = np.bincount(self.conn_fine.reshape(-1), minlength=n_fine)
        coarse_count = np.bincount(self.conn_parent.reshape(-1), minlength=n_coarse)
        self.fine_weight = scimba.xp.asarray(1.0 / np.maximum(fine_count, 1))
        self.coarse_weight = scimba.xp.asarray(1.0 / np.maximum(coarse_count, 1))

    @staticmethod
    def _reference(
        coarse: Any, fine: Any, parent: Any, slot: Any, tol: float, ratio: int
    ):
        """``(P_f, P_f^-1)`` from the slots' reference matrices and the signs."""
        relations = reference_child_relations(coarse, fine, tol=tol, ratio=ratio)
        inverses = np.stack([np.linalg.pinv(r) for r in relations])
        per_cell, inverse = relations[slot], inverses[slot]
        fine_signs = getattr(fine, "signs", None)
        coarse_signs = getattr(coarse, "signs", None)
        if fine_signs is not None:
            s_f = np.asarray(scimba.to_numpy(fine_signs))[:, :, None]
            per_cell, inverse = s_f * per_cell, inverse * np.swapaxes(s_f, 1, 2)
        if coarse_signs is not None:
            s_k = np.asarray(scimba.to_numpy(coarse_signs))[parent][:, None, :]
            per_cell = per_cell * s_k
            inverse = np.swapaxes(s_k, 1, 2) * inverse
        return scimba.xp.asarray(per_cell), scimba.xp.asarray(inverse)

    @staticmethod
    def _physical(
        coarse: Any,
        fine: Any,
        parent: Any,
        slot: Any,
        per_direction: int | None,
        tol: float,
        batch_size: int,
    ):
        """``(P_f, P_f^-1)`` fitted on the physical cells, which must coincide."""
        dim = int(fine.mesh.dim)
        if per_direction is None:
            per_direction = overdetermined_per_direction(
                int(fine.trial_basis.nb_basis), dim
            )
        unit = scimba.xp.asarray(_unit_grid(per_direction, dim))
        per_cell, inverse, residual, gap, rank_gap = _cell_relations(
            coarse,
            fine,
            scimba.xp.asarray(parent),
            scimba.xp.asarray(slot),
            unit,
            batch_size,
        )
        if float(rank_gap.min()) < 1e-10:
            raise ValueError(
                f"the sampling does not determine the fine basis on some cell "
                f"(smallest relative singular value {float(rank_gap.min()):.1e}): "
                f"a zero residual would mean nothing. Raise per_direction."
            )

        gap = float(gap.max())
        if gap > 1e-8:
            raise ValueError(
                f"a fine cell is not the sub-cell of its parent: a point of a "
                f"child and its image in the parent are {gap:.2e} apart. The "
                f"hierarchy must come from mesh_hierarchy or a Cartesian grid "
                f"(1-to-2**dim splits in reference space, children in the 2a+b "
                f"order)."
            )
        residual = float(residual.max())
        if residual > tol:
            raise ValueError(
                f"the coarse vector space is not contained in the fine one: the "
                f"best fine field reproducing a coarse basis function on a child "
                f"is off by {residual:.2e} (relative). Check that the two levels "
                f"carry the same element family and order."
            )
        return per_cell, inverse

    def _cell_apply(self, dofs: scimba.xp.ndarray, restrict: bool) -> Any:
        """Per fine cell ``P_c`` (``P_c^-1``) on its parent's (own) DOFs, averaged."""
        gather, scatter = self.conn_parent, self.conn_fine
        per_cell, weight, target = self.per_cell, self.fine_weight, self.fine
        if restrict:
            gather, scatter = scatter, gather
            per_cell, weight = self.per_cell_inverse, self.coarse_weight
            target = self.coarse
        values = scimba.xp.einsum("eij,ejf->eif", per_cell, dofs[gather])
        out = scimba.xp.zeros(target.dofsl.shape, dtype=values.dtype)
        return scimba.at(out)[scatter].add(values * weight[scatter][..., None])

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coarse field, written exactly in the fine DOFs.

        Args:
            dofs_coarse: DOFs on :attr:`coarse`, shaped like ``coarse.dofsl``.

        Returns:
            The same field in the fine basis, shaped like ``fine.dofsl``.
        """
        return self._cell_apply(dofs_coarse, restrict=False)

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The coarse field each child reads back, averaged (exact on coarse fields).

        Args:
            dofs_fine: DOFs on :attr:`fine`, shaped like ``fine.dofsl``.

        Returns:
            Coarse DOFs, shaped like ``coarse.dofsl``.
        """
        return self._cell_apply(dofs_fine, restrict=True)

    def local_prolongation(self) -> tuple:
        """``P_f`` per fine cell and field, and the parent table.

        Returns:
            ``(P_local, parent)``, see ``AbstractTransfer.local_prolongation``.
        """
        out_dim = int(self.coarse.dofsl.shape[-1])
        shape = (self.per_cell.shape[0], out_dim) + self.per_cell.shape[1:]
        return scimba.xp.broadcast_to(self.per_cell[:, None], shape), self.parent
