"""Cell-centred finite volumes on block-structured meshes.

The finite-volume counterpart of ``BlockStructuredScheme``, with the same pytree
layout, model ownership and interface geometry.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.finite_volume.finite_volume_scheme import (
    FiniteVolumeScheme,
)
from scimba_jax.linear_approximation.finite_volume.flux import FVFaceContext
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class _BlockVariablesFV:
    """Patch variables viewed as one state by the time-stepper (never stored).

    Args:
        schemes: The per-patch schemes, in patch order.
    """

    def __init__(self, schemes: Any):
        self._schemes = schemes

    @property
    def dofsl(self):
        return tuple(scheme.variables.dofsl for scheme in self._schemes)

    @dofsl.setter
    def dofsl(self, dofsl):
        for scheme, values in zip(self._schemes, dofsl):
            scheme.variables.dofsl = values

    def project(self, function):
        for scheme in self._schemes:
            scheme.variables.project(function)


def _with_model(scheme: Any, model: Any | None) -> Any:
    """``scheme`` seeing ``model``, without putting it back in the patch pytree."""
    if model is None:
        return scheme
    seen = copy.copy(scheme)
    seen.model = model
    return seen


class BlockFiniteVolumeScheme(ScimbaPytree):
    """One FV scheme per block, coupled by conservative interface fluxes.

    Each patch is an ordinary :class:`FiniteVolumeScheme`; the container adds
    the macro-interface flux, with the convention of an interior face.

    Args:
        block_mesh: The patches and their interface pairing.
        schemes: One `FiniteVolumeScheme` per patch, in patch order.
        flux: The interface flux. ``None`` takes the first patch's own.

    Raises:
        ValueError: If the patch count disagrees with the block mesh, if the
            interface flux is the same object as a patch's own, or if the
            patches disagree on which physical terms they assemble.
        NotImplementedError: If a patch has a MUSCL reconstruction.
    """

    def __init__(self, block_mesh: Any, schemes: Any, flux: Any = None):
        schemes = list(schemes)
        if len(schemes) != len(block_mesh.meshes):
            raise ValueError("need one finite-volume scheme for every block patch")
        if flux is not None and any(flux is scheme.flux for scheme in schemes):
            raise ValueError(
                "the interface flux is the same OBJECT as a patch's own flux. "
                "It would then sit in this container's pytree twice -- once "
                "here, once inside that patch -- and a transformation would "
                "give the two copies separate leaves. Pass flux=None, which "
                "means 'take the patches' flux', or build a separate instance."
            )
        for name in (
            "assemble_first_order",
            "assemble_second_order",
            "assemble_reaction",
            "assemble_source",
        ):
            if len({getattr(scheme, name) for scheme in schemes}) > 1:
                raise ValueError(
                    f"the patches disagree on {name}. The interface term is "
                    "assembled once for the whole container, so it cannot "
                    "follow a flag that changes from one patch to the next."
                )
        if any(getattr(s, "reconstruction", None) is not None for s in schemes):
            raise NotImplementedError(
                "MUSCL reconstruction across macro interfaces is not written: "
                "the patch gradients would miss their neighbours in the other "
                "patches. Use a single (unstructured) mesh for second order."
            )

        self.block_mesh = block_mesh
        self.flux = schemes[0].flux if flux is None else flux
        # One model for the whole container when the patches share it.
        shared = schemes[0].model
        if len(schemes) > 1 and all(s.model is shared for s in schemes):
            self.shared_model = shared
            schemes = [copy.copy(s) for s in schemes]
            for scheme in schemes:
                scheme.model_owned_by_parent = True
        else:
            self.shared_model = None
        self.schemes = schemes
        # Rows grouped by patch pair: one ``vmap`` per macro interface.
        self.interface_trace = block_mesh.interface_traces()
        groups = {}
        for row, pair in enumerate(
            zip(self.interface_trace.patch_left, self.interface_trace.patch_right)
        ):
            groups.setdefault(pair, []).append(row)
        # numpy: JAX refuses a list as an index. The cells of each group are
        # gathered here once.
        trace = self.interface_trace
        self.interface_groups = tuple(
            (
                patch_left,
                patch_right,
                np.asarray(rows),
                np.asarray([trace.cell_left[row] for row in rows]),
                np.asarray([trace.cell_right[row] for row in rows]),
            )
            for (patch_left, patch_right), rows in groups.items()
        )

    @property
    def model(self):
        """The model: ``shared_model`` if the container owns it, else a patch's."""
        shared = getattr(self, "shared_model", None)
        return shared if shared is not None else self.schemes[0].model

    @property
    def variables(self):
        """The tuple-like patch variable view consumed by TimeDiscreteFVscheme."""
        return _BlockVariablesFV(self.schemes)

    def _interface_flux(
        self,
        scheme_left: Any,
        scheme_right: Any,
        dofsl_left: Any,
        dofsl_right: Any,
        cells_left: Any,
        cells_right: Any,
        points: Any,
        normals: Any,
        weights: Any,
    ) -> Any:
        """Integrated left-going fluxes (first and second order) over one interface."""
        pde_left = scheme_left.model.conservative_pde
        pde_right = scheme_right.model.conservative_pde
        accessor_left = FiniteVolumeScheme._pde_accessor(scheme_left)
        accessor_right = FiniteVolumeScheme._pde_accessor(scheme_right)
        mesh_left = scheme_left.variables.mesh
        mesh_right = scheme_right.variables.mesh
        first_order = scheme_left.assemble_first_order
        second_order = scheme_left.assemble_second_order

        def one_face(cell_left, cell_right, face_points, face_normals, face_weights):
            u_left = dofsl_left[cell_left]
            u_right = dofsl_right[cell_right]
            left_state = FiniteVolumeScheme._state_function(
                scheme_left, dofsl_left, cell_left
            )
            right_state = FiniteVolumeScheme._state_function(
                scheme_right, dofsl_right, cell_right
            )
            fast_left = first_order and pde_left.has_fast_normal_flux
            fast_right = first_order and pde_right.has_fast_normal_flux
            f_left_fn = (
                pde_left._eval_F(left_state, pde_accessor=accessor_left)
                if first_order
                else None
            )
            f_right_fn = (
                pde_right._eval_F(right_state, pde_accessor=accessor_right)
                if first_order
                else None
            )
            a_left_fn = (
                pde_left._eval_A(left_state, pde_accessor=accessor_left)
                if second_order
                else None
            )
            a_right_fn = (
                pde_right._eval_A(right_state, pde_accessor=accessor_right)
                if second_order
                else None
            )
            center_left = mesh_left.cell_centroid(cell_left)
            center_right = mesh_right.cell_centroid(cell_right)

            def one(point, normal):
                # Centre-to-face distances: TPFA divides by d_L/a_L + d_R/a_R.
                context = FVFaceContext(
                    point=point,
                    normal=normal,
                    center_left=center_left,
                    distance_left=scimba.xp.abs(
                        scimba.xp.dot(point - center_left, normal)
                    ),
                    center_right=center_right,
                    distance_right=scimba.xp.abs(
                        scimba.xp.dot(center_right - point, normal)
                    ),
                    diffusion_left=(
                        None if a_left_fn is None else a_left_fn(scheme_left, point)
                    ),
                    diffusion_right=(
                        None if a_right_fn is None else a_right_fn(scheme_right, point)
                    ),
                    physical_flux_left=(
                        None if f_left_fn is None else f_left_fn(scheme_left, point)
                    ),
                    physical_flux_right=(
                        None if f_right_fn is None else f_right_fn(scheme_right, point)
                    ),
                    normal_flux_left=(
                        pde_left.normal_flux(u_left, normal) if fast_left else None
                    ),
                    normal_flux_right=(
                        pde_right.normal_flux(u_right, normal) if fast_right else None
                    ),
                )
                total = scimba.xp.zeros_like(u_left)
                if first_order:
                    total = total + self.flux.first_order(
                        scheme_left.model, u_left, u_right, context
                    )
                if second_order:
                    total = total + self.flux.second_order(
                        scheme_left.model, u_left, u_right, context
                    )
                return total

            return FiniteVolumeScheme._quadrature_sum(
                one, face_weights, face_points, face_normals
            )

        return scimba.vmap(one_face)(cells_left, cells_right, points, normals, weights)

    def spatial_rhs(self, dofsl: Any = None) -> Any:
        """Cell-average conservative RHS on every patch, including interfaces.

        Args:
            dofsl: Per-patch dofsl; the variables' own by default.

        Returns:
            An array of rates per patch.
        """
        dofsl = self.variables.dofsl if dofsl is None else dofsl
        shared = getattr(self, "shared_model", None)
        schemes = [_with_model(scheme, shared) for scheme in self.schemes]
        residuals = [
            FiniteVolumeScheme._assembly_scheme_pure(scheme, values).reshape(
                values.shape
            )
            for scheme, values in zip(schemes, dofsl)
        ]
        trace = self.interface_trace
        for (
            patch_left,
            patch_right,
            rows,
            cells_left,
            cells_right,
        ) in self.interface_groups:
            cells_left = scimba.xp.asarray(cells_left)
            cells_right = scimba.xp.asarray(cells_right)
            flux = self._interface_flux(
                schemes[patch_left],
                schemes[patch_right],
                dofsl[patch_left],
                dofsl[patch_right],
                cells_left,
                cells_right,
                trace.points[rows],
                trace.normals[rows],
                trace.weights[rows],
            )
            residuals[patch_left] = scimba.at(residuals[patch_left])[cells_left].add(
                flux
            )
            residuals[patch_right] = scimba.at(residuals[patch_right])[cells_right].add(
                -flux
            )
        return tuple(
            -residual / scheme.variables.mesh.cell_measures()[:, None]
            for scheme, residual in zip(schemes, residuals)
        )
