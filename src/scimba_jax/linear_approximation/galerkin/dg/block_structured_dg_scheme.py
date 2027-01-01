"""DG on a block-structured mesh: one scheme per patch, glued by the interface flux.

The shared machinery is in ``BlockStructuredScheme``; DG only adds an interface
face's rows to its cell's block of DOFs.
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.block_structured_scheme import (
    BlockStructuredScheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space import (
    EllipticDGschemeMonoSpace,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    physical_boundary_sides,
)

__all__ = ["BlockStructuredDGscheme", "physical_boundary_sides"]


class BlockStructuredDGscheme(BlockStructuredScheme):
    """DG over patches.

    Args:
        block_mesh: The patches and their interface pairing.
        schemes: One :class:`EllipticDGschemeMonoSpace` per patch, in patch order,
            with boundary conditions on :func:`physical_boundary_sides` only.
        flux: The interface flux; ``None`` takes each face's left patch flux.
    """

    @staticmethod
    def _patch_element_matrices(scheme, dofs):
        return EllipticDGschemeMonoSpace.element_matrices(scheme, dofs)

    @classmethod
    def _patch_element_matrices_and_residual(cls, scheme, dofs):
        return EllipticDGschemeMonoSpace.element_matrices_and_residual(scheme, dofs)

    @staticmethod
    def _patch_galerkin_projector(
        fine_blocks, prolongation, coarse_scheme, fine_scheme
    ):
        return EllipticDGschemeMonoSpace.galerkin_projector(
            fine_blocks, prolongation, coarse_scheme, fine_scheme
        )

    @staticmethod
    def _patch_block_apply(scheme, blocks, x):
        return EllipticDGschemeMonoSpace._block_apply(scheme, blocks, x)

    @staticmethod
    def _cell_dofs(example, dofs, cell):
        return dofs[cell]

    @staticmethod
    def _cell_dof_indices(example, cell):
        width = int(example.variables.dofsl.shape[1] * example.variables.dofsl.shape[2])
        return cell * width + np.arange(width)

    @staticmethod
    def _patch_residual(scheme, dofs):
        return EllipticDGschemeMonoSpace._assembly_scheme_pure(scheme, dofs)

    @staticmethod
    def _scatter(
        example: Any,
        parts: scimba.xp.ndarray,
        slots: scimba.xp.ndarray,
        cells: scimba.xp.ndarray,
        rows: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Add the face rows to their ``(patch, cell)`` blocks, duplicates summed."""
        return scimba.at(parts)[slots, cells].add(rows)
