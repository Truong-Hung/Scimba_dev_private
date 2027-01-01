"""Transfer over a patch container or a multi-space scheme: one transfer per block.

Weakly glued patches and the spaces of a multi-space scheme own their DOFs,
so the transfer is block-diagonal; a conforming container (shared DOFs,
C^0 or through a weighted extraction) uses :class:`ConformingPatchTransfer`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.transfer.base import AbstractTransfer
from scimba_jax.linear_approximation.transfer.tensor import StructuredTransfer


class BlockDiagonalTransfer(AbstractTransfer):
    """A transfer per block, on a concatenated DOF vector.

    Args:
        coarse_space: The coarse space, as is, for the base class.
        fine_space: The fine space.
        transfers: One transfer per block.
        coarse_blocks: ``(size, shape)`` of each coarse block.
        fine_blocks: Same on the fine side.
    """

    transfers: tuple = ()
    coarse_blocks: tuple = ()
    fine_blocks: tuple = ()
    n_coarse: int = 0
    n_fine: int = 0

    def __init__(
        self,
        coarse_space: Any,
        fine_space: Any,
        transfers: Any,
        coarse_blocks: Any,
        fine_blocks: Any,
    ):
        super().__init__(coarse_space, fine_space)
        self.transfers = tuple(transfers)
        self.coarse_blocks = tuple((int(n), tuple(shape)) for n, shape in coarse_blocks)
        self.fine_blocks = tuple((int(n), tuple(shape)) for n, shape in fine_blocks)
        self.n_coarse = sum(n for n, _ in self.coarse_blocks)
        self.n_fine = sum(n for n, _ in self.fine_blocks)

    # The dofs arrive flat, as the container's residual speaks them.
    def coarse_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """Zeros of the shape of the coarse dof vector, flat.

        Args:
            dtype: The dtype; float64 by default.

        Returns:
            A flat zero vector of the coarse size.
        """
        return scimba.xp.asarray(  # host: no program per size
            np.zeros(self.n_coarse), dtype=dtype or scimba.xp.float64
        )

    def fine_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """Zeros of the shape of the fine dof vector, flat.

        Args:
            dtype: The dtype; float64 by default.

        Returns:
            A flat zero vector of the fine size.
        """
        return scimba.xp.asarray(  # host: no program per size
            np.zeros(self.n_fine), dtype=dtype or scimba.xp.float64
        )

    @staticmethod
    def _split(flat: scimba.xp.ndarray, blocks: tuple) -> list:
        """A flat vector into one array per block, each with its own shape."""
        out, start = [], 0
        for size, shape in blocks:
            out.append(flat[start : start + size].reshape(shape))
            start += size
        return out

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Prolong block by block, then re-concatenate.

        Args:
            dofs_coarse: The coarse dofs, flat.

        Returns:
            The prolonged dofs, flat.
        """
        blocks = self._split(dofs_coarse.reshape(-1), self.coarse_blocks)
        return scimba.xp.concatenate(
            [
                transfer.prolong(block).reshape(-1)
                for transfer, block in zip(self.transfers, blocks)
            ]
        )

    def local_prolongation(self) -> list:
        """One ``(P_local, parent)`` per block, in block order.

        Returns:
            The list of the block transfers' ``local_prolongation()``.
        """
        return [transfer.local_prolongation() for transfer in self.transfers]

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Restrict the solution block by block.

        Args:
            dofs_fine: The fine dofs, flat.

        Returns:
            The restricted solution, flat.
        """
        blocks = self._split(dofs_fine.reshape(-1), self.fine_blocks)
        return scimba.xp.concatenate(
            [
                transfer.restrict_primal(block).reshape(-1)
                for transfer, block in zip(self.transfers, blocks)
            ]
        )


def _check_blocks(
    what: str, transfers: Any, coarse_sizes: list, fine_sizes: list, holder: str
) -> None:
    """Refuse block counts or sizes that do not match the transfers."""
    n = len(coarse_sizes)
    if len(fine_sizes) != n:
        raise ValueError(
            f"Both levels need the same {what}s: {n} coarse against "
            f"{len(fine_sizes)} fine."
        )
    if len(transfers) != n:
        raise ValueError(f"{n} {what}s need {n} transfers, got {len(transfers)}.")
    for k, transfer in enumerate(transfers):
        for side, size in (("coarse", coarse_sizes[k]), ("fine", fine_sizes[k])):
            expected = scimba.xp.size(getattr(transfer, side).dofsl)
            if expected != size:
                raise ValueError(
                    f"{what} {k}: transfer expects {expected} {side} DOFs, "
                    f"{holder} {size}."
                )


class MultiSpaceTransfer(BlockDiagonalTransfer):
    """Transfer between two multi-space schemes: one transfer per space.

    Each space gets the transfer it would get alone.

    Args:
        coarse_scheme: The coarse multi-space scheme.
        fine_scheme: The fine one, same spaces in the same order.
        transfers: One transfer per space.
    """

    def __init__(self, coarse_scheme: Any, fine_scheme: Any, transfers: Any):
        coarse_spaces = coarse_scheme.variables_list
        fine_spaces = fine_scheme.variables_list
        _check_blocks(
            "space",
            transfers,
            [scimba.xp.size(v.dofsl) for v in coarse_spaces],
            [scimba.xp.size(v.dofsl) for v in fine_spaces],
            "the space has",
        )
        super().__init__(
            coarse_spaces,
            fine_spaces,
            transfers,
            [(scimba.xp.size(v.dofsl), v.dofsl.shape) for v in coarse_spaces],
            [(scimba.xp.size(v.dofsl), v.dofsl.shape) for v in fine_spaces],
        )


class PatchTransfer(BlockDiagonalTransfer):
    """Block-diagonal transfer between two patch containers.

    Args:
        coarse_container: The coarse ``BlockStructuredScheme``.
        fine_container: The fine one, same patches in the same order.
        transfers: One :class:`~.base.AbstractTransfer` per patch.
    """

    def __init__(self, coarse_container: Any, fine_container: Any, transfers: Any):
        _check_blocks(
            "patch",
            transfers,
            [int(n) for n in coarse_container.block_sizes],
            [int(n) for n in fine_container.block_sizes],
            "the container's block has",
        )
        super().__init__(
            coarse_container.variables,
            fine_container.variables,
            transfers,
            zip(coarse_container.block_sizes, coarse_container.block_shapes),
            zip(fine_container.block_sizes, fine_container.block_shapes),
        )

    @classmethod
    def structured(cls, coarse_container: Any, fine_container: Any) -> Any:
        """Build with a tensor-product transfer on every patch.

        Args:
            coarse_container: The coarse container.
            fine_container: The fine one.

        Returns:
            A ``PatchTransfer``.
        """
        return cls(
            coarse_container,
            fine_container,
            [
                StructuredTransfer(coarse.variables, fine.variables)
                for coarse, fine in zip(
                    coarse_container.schemes, fine_container.schemes
                )
            ],
        )


class ConformingPatchTransfer(AbstractTransfer):
    """Transfer between two patch containers that share their DOFs.

    A signed permutation on both levels (C^0 gluing, HB phase 1, RT /
    Nedelec): gather per patch, transfer of the patch, averaged scatter, on
    the ``patch_to_global`` numbering. A weighted extraction on either level
    (a C^1 gluing, vertex frames): ``P = R_f P_loc E_c`` (plan 2.7), the
    coarse field extracted per patch, prolonged by the patch transfer and
    read back by the fine level's left inverse (its masters, or the small
    solves of a frame); exact when the spaces are nested, so that
    ``E_f P = P_loc E_c``. ``restrict_primal`` is ``R_c R_loc E_f`` and
    ``restrict_dual`` the transpose of :meth:`prolong`.

    Args:
        coarse_container: The coarse conforming container.
        fine_container: The fine one, same patches in the same order.
        transfers: One transfer per patch.

    Raises:
        ValueError: If the patch counts disagree, if a container does not share
            its dofs, or if a transfer does not match the block it is given.
        NotImplementedError: If a weighted level has no left inverse.
    """

    transfers: tuple = ()
    coarse_index: tuple = ()
    fine_index: tuple = ()
    coarse_signs: tuple | None = None
    fine_signs: tuple | None = None
    coarse_shape: tuple = ()
    fine_shape: tuple = ()
    coarse_extraction: Any = None
    fine_extraction: Any = None
    # P = R_f P_loc E_c assembled once (weighted path, concrete tables): its
    # entries, and P and P^T as HybridEllMatvec (topology numpy, entries children)
    global_values: Any = None
    global_product: Any = None
    global_transpose: Any = None

    def __init__(self, coarse_container: Any, fine_container: Any, transfers: Any):
        for role, container in (("coarse", coarse_container), ("fine", fine_container)):
            if getattr(container, "extraction", None) is None:
                raise ValueError(
                    f"the {role} container does not share its DOFs between "
                    "patches, so its vector is a plain concatenation and "
                    "PatchTransfer is the transfer it wants. This class reads an "
                    "`extraction` (patch to global DOFs), which only a "
                    "conforming container has."
                )
        n_patches = len(coarse_container.schemes)
        if len(fine_container.schemes) != n_patches:
            raise ValueError(
                f"Both levels need the same patches: {n_patches} coarse against "
                f"{len(fine_container.schemes)} fine."
            )
        if len(transfers) != n_patches:
            raise ValueError(
                f"{n_patches} patches need {n_patches} transfers, got {len(transfers)}."
            )
        for patch, transfer in enumerate(transfers):
            for role, container, level in (
                ("coarse", coarse_container, transfer.coarse),
                ("fine", fine_container, transfer.fine),
            ):
                expected = container.extraction.sizes[patch] * container.out_dim
                n_level = scimba.xp.size(level.dofsl)
                if n_level != expected:
                    raise ValueError(
                        f"patch {patch}: transfer expects {n_level} "
                        f"{role} DOFs, the container's patch holds {expected}."
                    )

        super().__init__(coarse_container.variables, fine_container.variables)
        self.transfers = tuple(transfers)
        self.coarse_shape = (coarse_container.n_nodes_global, coarse_container.out_dim)
        self.fine_shape = (fine_container.n_nodes_global, fine_container.out_dim)
        coarse_e, fine_e = coarse_container.extraction, fine_container.extraction
        if not (coarse_e.is_permutation and fine_e.is_permutation):
            for role, extraction in (("coarse", coarse_e), ("fine", fine_e)):
                if not extraction.has_left_inverse:
                    raise NotImplementedError(
                        f"the {role} extraction has no left inverse (no masters, "
                        "no solved table): the transfer reads the global DOFs "
                        "back from the patches. Build it with "
                        "`with_left_inverse()`."
                    )
            # Weights are children: a level built inside a solve stays traced.
            self.coarse_extraction = coarse_e
            self.fine_extraction = fine_e
            assembled = _assembled_prolongation(coarse_e, fine_e, self.transfers)
            if assembled is not None:
                import scipy.sparse as sp

                from scimba_jax.linear_approximation.transfer.sparse import (
                    HybridEllMatvec,
                )

                rows, cols, values = assembled
                self.global_values = scimba.xp.asarray(values)
                matrix = sp.csr_matrix(
                    (values, (rows, cols)),
                    shape=(self.fine_shape[0], self.coarse_shape[0]),
                )
                # gathers, no scatter of every entry; P^T stored from the same
                # entries, not derived (the transpose of a gather is a scatter)
                self.global_product = HybridEllMatvec(matrix)
                self.global_transpose = HybridEllMatvec(matrix.T)
                # the patch transfers serve the set-up only now: stacked by
                # structure, they cross a solve as a few leaves (galerkin NOTES)
                from scimba_jax.linear_approximation.galerkin.block_structured_scheme import (  # noqa: E501
                    grouped_by_structure,
                )

                self.transfers = grouped_by_structure(self.transfers)
            return
        # In numpy on purpose: topology, not differentiated, not batched.
        self.coarse_index = tuple(
            np.asarray(g) for g in coarse_container.patch_to_global
        )
        self.fine_index = tuple(np.asarray(g) for g in fine_container.patch_to_global)
        # Vector elements: each patch reads a shared moment with its own sign.
        self.coarse_signs = getattr(coarse_container, "patch_signs", None)
        self.fine_signs = getattr(fine_container, "patch_signs", None)
        self.coarse_multiplicity = _multiplicity(
            self.coarse_index, self.coarse_shape[0]
        )
        self.fine_multiplicity = _multiplicity(self.fine_index, self.fine_shape[0])

    @property
    def n_coarse(self) -> int:
        """Scalar dofs of the coarse level."""
        return int(self.coarse_shape[0] * self.coarse_shape[1])

    @property
    def n_fine(self) -> int:
        """Scalar dofs of the fine level."""
        return int(self.fine_shape[0] * self.fine_shape[1])

    def coarse_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """Zeros of the shape of the coarse vector, flat.

        Args:
            dtype: The dtype; float64 by default.

        Returns:
            A flat zero vector of the coarse size.
        """
        return scimba.xp.asarray(  # host: no program per size
            np.zeros(self.n_coarse), dtype=dtype or scimba.xp.float64
        )

    def fine_example(self, dtype: Any = None) -> scimba.xp.ndarray:
        """Zeros of the shape of the fine vector, flat.

        Args:
            dtype: The dtype; float64 by default.

        Returns:
            A flat zero vector of the fine size.
        """
        return scimba.xp.asarray(  # host: no program per size
            np.zeros(self.n_fine), dtype=dtype or scimba.xp.float64
        )

    def _move(
        self,
        flat: scimba.xp.ndarray,
        source: Any,
        target: Any,
        multiplicity: Any,
        run: Any,
    ) -> scimba.xp.ndarray:
        """Gather per patch, transfer of the patch, averaged scatter."""
        source_index, source_signs, source_shape = source
        target_index, target_signs, target_shape = target
        values = scimba.xp.reshape(flat, source_shape)
        out = scimba.xp.zeros(target_shape, dtype=values.dtype)
        n = len(self.transfers)
        source_signs = source_signs or (None,) * n
        target_signs = target_signs or (None,) * n
        for transfer, take, put, sign_in, sign_out in zip(
            self.transfers, source_index, target_index, source_signs, target_signs
        ):
            block = values[scimba.xp.asarray(take)]
            if sign_in is not None:
                block = block * scimba.xp.asarray(sign_in)[:, None]
            moved = run(transfer, block).reshape(len(put), target_shape[1])
            if sign_out is not None:
                moved = moved * scimba.xp.asarray(sign_out)[:, None]
            out = scimba.at(out)[scimba.xp.asarray(put)].add(moved)
        return scimba.xp.reshape(out / scimba.xp.asarray(multiplicity)[:, None], (-1,))

    def _extract_move(
        self,
        flat: scimba.xp.ndarray,
        source: Any,
        target: Any,
        source_shape: tuple,
        target_shape: tuple,
        run: Any,
    ) -> scimba.xp.ndarray:
        """``R_target (patch transfers) E_source``: the weighted-extraction path."""
        values = scimba.xp.reshape(flat, source_shape)
        moved = [
            run(transfer, source.patch(values, patch)).reshape(-1, target_shape[1])
            for patch, transfer in enumerate(self.transfers)
        ]
        out = target.left_inverse(scimba.xp.concatenate(moved))
        return scimba.xp.reshape(out, (-1,))

    def prolong(self, dofs_coarse: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Prolong patch by patch, on the shared numbering.

        Args:
            dofs_coarse: The coarse dofs, flat.

        Returns:
            The fine dofs, flat.
        """
        if self.global_values is not None:
            # one product whatever the number of patches (the patch-by-patch
            # path traced 227 gathers per transfer on JET)
            values = scimba.xp.reshape(dofs_coarse, self.coarse_shape)
            return scimba.xp.reshape(self.global_product(values), (-1,))
        if self.coarse_extraction is not None:
            return self._extract_move(
                dofs_coarse,
                self.coarse_extraction,
                self.fine_extraction,
                self.coarse_shape,
                self.fine_shape,
                lambda transfer, block: transfer.prolong(block),
            )
        return self._move(
            dofs_coarse,
            (self.coarse_index, self.coarse_signs, self.coarse_shape),
            (self.fine_index, self.fine_signs, self.fine_shape),
            self.fine_multiplicity,
            lambda transfer, block: transfer.prolong(block),
        )

    def restrict_dual(self, residual_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``P^T r``: the stored transpose of the assembled ``P``, else derived.

        Args:
            residual_fine: The fine residual, flat.

        Returns:
            The coarse residual, flat, in the residual's dtype.
        """
        if self.global_values is None:
            return super().restrict_dual(residual_fine)
        values = scimba.xp.reshape(residual_fine, self.fine_shape)
        return scimba.xp.reshape(self.global_transpose(values), (-1,))

    def restrict_primal(self, dofs_fine: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Restrict a solution patch by patch (averaged, as it is primal).

        Args:
            dofs_fine: The fine dofs, flat.

        Returns:
            The coarse dofs, flat.
        """
        if self.fine_extraction is not None:
            return self._extract_move(
                dofs_fine,
                self.fine_extraction,
                self.coarse_extraction,
                self.fine_shape,
                self.coarse_shape,
                lambda transfer, block: transfer.restrict_primal(block),
            )
        return self._move(
            dofs_fine,
            (self.fine_index, self.fine_signs, self.fine_shape),
            (self.coarse_index, self.coarse_signs, self.coarse_shape),
            self.coarse_multiplicity,
            lambda transfer, block: transfer.restrict_primal(block),
        )

    def local_prolongation(self) -> list:
        """One ``(P_local, parent)`` per patch, in patch order.

        Returns:
            The list of the patch transfers' ``local_prolongation()``.
        """
        return [transfer.local_prolongation() for transfer in self.transfers]

    @classmethod
    def structured(cls, coarse_container: Any, fine_container: Any) -> Any:
        """Build with a tensorial transfer on every patch.

        Args:
            coarse_container: The coarse container.
            fine_container: The fine one.

        Returns:
            A ``ConformingPatchTransfer``.
        """
        return cls(
            coarse_container,
            fine_container,
            [
                StructuredTransfer(coarse.variables, fine.variables)
                for coarse, fine in zip(
                    coarse_container.schemes, fine_container.schemes
                )
            ],
        )


def _assembled_prolongation(coarse_e: Any, fine_e: Any, transfers: Any) -> Any:
    """``P = R_f diag(P_p) E_c`` as COO triplets, or ``None`` where it cannot be."""
    import scipy.sparse as sp

    for e in (coarse_e, fine_e):
        if e.n_b != 1 or e.factor is not None or e.is_product:
            return None
    leaves = scimba.tree_util.tree_leaves((coarse_e, fine_e))
    if any(scimba.is_tracing(leaf) for leaf in leaves):
        return None
    local = []
    for transfer in transfers:
        matrix = getattr(transfer, "prolongation_matrix", None)
        matrix = None if matrix is None else matrix()
        if matrix is None:
            return None
        local.append(sp.csr_matrix(matrix))
    n_local_f = int(sum(fine_e.sizes))
    if fine_e.masters is not None:
        masters = np.asarray(fine_e.masters.array)
        signs = (
            np.ones(masters.size)
            if fine_e.master_signs is None
            else np.asarray(fine_e.master_signs.array, dtype=float)
        )
        left = sp.csr_matrix(
            (signs, (np.arange(masters.size), masters)),
            shape=(fine_e.n_global, n_local_f),
        )
    else:
        cols = np.asarray(fine_e.inverse_cols.array)
        weights = np.asarray(fine_e.inverse_weights)
        left = sp.csr_matrix(
            (
                weights.reshape(-1),
                (np.repeat(np.arange(cols.shape[0]), cols.shape[1]), cols.reshape(-1)),
            ),
            shape=(fine_e.n_global, n_local_f),
        )
    product = (left @ sp.block_diag(local, format="csr") @ coarse_e.matrix()).tocoo()
    product.sum_duplicates()
    keep = product.data != 0.0
    rows, cols, values = product.row[keep], product.col[keep], product.data[keep]
    order = np.lexsort((cols, rows))
    return (
        rows[order].astype(np.int64),
        cols[order].astype(np.int64),
        values[order],
    )


def _multiplicity(index_tables: Any, n_dofs: int) -> np.ndarray:
    """How many patches touch each global dof."""
    return np.bincount(
        np.concatenate([np.asarray(t) for t in index_tables]), minlength=n_dofs
    ).astype(np.int64)
