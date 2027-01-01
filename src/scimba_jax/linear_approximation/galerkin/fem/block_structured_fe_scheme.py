"""CG-FEM on a block-structured mesh: continuous inside a patch, Nitsche across.

Nitsche is the SIPG form written on CG patches, so the coupling is
:class:`~...dg.flux.SIPGFlux`; FEM adds its scatter and re-imposes the Dirichlet
rows after the interface terms. Raviart-Thomas and Nedelec patches take the
same form on the trace they glue (:class:`~...dg.flux.HdivSIPGFlux`,
:class:`~...dg.flux.HcurlSIPGFlux`).
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.block_structured_scheme import (
    BlockStructuredScheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    EllipticFEschemeMonoSpace,
    _lift_dirichlet,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

__all__ = ["BlockStructuredFEscheme", "physical_boundary_sides"]


class BlockStructuredFEscheme(BlockStructuredScheme):
    """CG-FEM over patches, glued by Nitsche.

    Args:
        block_mesh: The patches and their interface pairing.
        schemes: One :class:`EllipticFEschemeMonoSpace` per patch, in patch order,
            with boundary conditions on :func:`physical_boundary_sides` only.
        flux: The interface interior-penalty flux (required): ``SIPGFlux`` for
            a nodal space, ``HdivSIPGFlux`` / ``HcurlSIPGFlux`` for RT / Nedelec.
        interface_geometry: ``False`` for a Galerkin-projected level, which does
            not assemble its interface faces.

    Raises:
        ValueError: If no flux is given, or if a vector element is given a
            flux that does not penalise one trace.
    """

    def __init__(
        self,
        block_mesh: Any,
        schemes: Any,
        flux: Any | None = None,
        interface_geometry: bool = True,
    ):
        if flux is None:
            raise ValueError(
                "BlockStructuredFEscheme needs an interface flux: a CG patch "
                "carries none of its own, and Nitsche's penalty constant has no "
                "safe default. Pass SIPGFlux(sigma=..., h=None)."
            )
        super().__init__(
            block_mesh, schemes, flux=flux, interface_geometry=interface_geometry
        )
        vector = [isinstance(s.variables, VariablesVectorElement) for s in self.schemes]
        if any(vector) and not hasattr(flux, "_trace"):
            raise ValueError(
                f"the patches carry a vector element and the flux is "
                f"{type(flux).__name__}, which penalises every component. "
                "Glue the trace the element is conforming in: HdivSIPGFlux "
                "(Raviart-Thomas, u.n) or HcurlSIPGFlux (Nedelec, n x u)."
            )
        widths = {int(s.variables.dofsl.shape[-1]) for s in self.schemes}
        # One width when the patches agree (always, for one model); the
        # constrained nodes below are declared only then.
        self.out_dim = widths.pop() if len(widths) == 1 else None
        self._boundary_node_indices = self._constrained_nodes()

    def _constrained_nodes(self) -> np.ndarray:
        """The patches' strongly imposed nodes, numbered in the container's layout."""
        if self.out_dim is None:
            return np.zeros(0, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(self.block_sizes)]) // self.out_dim
        constrained = []
        for patch, scheme in enumerate(self.schemes):
            scale = scheme.boundary_scale
            pde = self.shared_pde if self.shared_pde is not None else scheme.pde
            for name, condition in pde.boundary_conditions.items():
                if not isinstance(condition, Dirichlet) or scale[name] == 0.0:
                    continue
                local, _ = scheme._boundary_nodes(name)
                constrained.append(int(starts[patch]) + np.asarray(local))
        if not constrained:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(constrained)).astype(np.int64)

    @staticmethod
    def _patch_residual(scheme, dofs):
        return EllipticFEschemeMonoSpace._assembly_scheme_pure(scheme, dofs)

    @staticmethod
    def _patch_element_matrices(scheme, dofs):
        return EllipticFEschemeMonoSpace.element_matrices(scheme, dofs)

    @classmethod
    def _patch_element_matrices_and_residual(cls, scheme, dofs):
        return EllipticFEschemeMonoSpace.element_matrices_and_residual(scheme, dofs)

    @staticmethod
    def _patch_galerkin_projector(
        fine_blocks, prolongation, coarse_scheme, fine_scheme
    ):
        return EllipticFEschemeMonoSpace.galerkin_projector(
            fine_blocks, prolongation, coarse_scheme, fine_scheme
        )

    @staticmethod
    def _patch_block_apply(scheme, blocks, x):
        return EllipticFEschemeMonoSpace._block_apply(scheme, blocks, x)

    @staticmethod
    def _cell_dofs(example, dofs, cell):
        return dofs[example.variables.connectivity[cell]]

    @staticmethod
    def _cell_dof_indices(example, cell):
        nodes = np.asarray(example.variables.connectivity)[cell]
        out_dim = int(example.variables.dofsl.shape[1])
        return (nodes[:, None] * out_dim + np.arange(out_dim)).reshape(-1)

    @staticmethod
    def _interface_dofs(scheme, dofs):
        # The coupling reads the lifted state, like the rest of the FEM residual.
        return _lift_dirichlet(scheme, dofs)

    @staticmethod
    def _scatter(
        example: Any,
        parts: scimba.xp.ndarray,
        slots: scimba.xp.ndarray,
        cells: scimba.xp.ndarray,
        rows: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Add the face rows through the patch connectivity (read off ``example``)."""
        nodes = example.variables.connectivity[cells]  # (n_faces, nb_basis)
        return scimba.at(parts)[slots[:, None], nodes].add(rows)

    @staticmethod
    def _finalise(
        scheme: Any, part: scimba.xp.ndarray, dofs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Re-impose the Dirichlet rows after the interface terms."""
        scale = scheme.boundary_scale
        for name, constraint in scheme.pde.boundary_conditions.items():
            if not isinstance(constraint, Dirichlet):
                continue
            indices, positions = scheme._boundary_nodes(name)
            values = scheme.variables.dirichlet_values(
                constraint.value, positions, indices=indices
            )
            rows = scimba.xp.asarray(indices)
            s = scale[name]
            part = scimba.at(part)[rows].set(
                s * (dofs[rows] - values) + (1.0 - s) * part[rows]
            )
        return part
