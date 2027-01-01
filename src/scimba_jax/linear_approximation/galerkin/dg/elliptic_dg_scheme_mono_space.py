"""The DG scheme on one approximation space, with a single-array API.

Every term lives in ``EllipticDGscheme``; this subclass keeps DOFs
``(n_cells, k, o)``, blocks ``(cells, couplings)`` and ``scheme.variables``.
"""

from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (  # noqa: E501, F401
    EllipticDGscheme,
    _cell_measure,
    _cell_size,
    _CellDofs,
    _dirichlet_value_fn,
    _face_length,
    _fast_faces_or_general,
    _flux_pair,
    boundary_batches,
    interior_face_geometry,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import AbstractFlux
from scimba_jax.linear_approximation.galerkin.galerkin import (
    Galerkin,
    element_blocks,
    refuse_blocks_with_global_derivative,
)
from scimba_jax.linear_approximation.galerkin.projection import DGPairProjector
from scimba_jax.linear_approximation.scheme_api import OneArrayScheme
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

_MS = EllipticDGscheme


class EllipticDGschemeMonoSpace(OneArrayScheme, EllipticDGscheme):
    """DG scheme on one space, assembled cell by cell and face by face.

    Args:
        pde: The physical model (weak form and boundary conditions).
        variables: The DG degrees of freedom and their basis.
        flux: The numerical flux used at interior and boundary faces.
        shared_test_basis: Whether the test basis is the trial basis.
        boundary_scale: One factor per boundary condition, or a ``BoundaryScale``
            (looked up by name).
        linearization: ``"blocks"`` (default, stored blocks) or ``"jvp"``.
        assembly: ``"auto"`` (default, fast engine where it applies) or ``"general"``.
    """

    #: The single-array API (see ``scheme_api.is_multi_space``).
    SINGLE_SPACE_API = True

    #: The residual is not wrapped in a ``jit`` (the multi-space one is).
    _JIT_ASSEMBLY = False

    def __init__(
        self,
        pde: AbstractWeakForm,
        variables: VariablesDG,
        flux: AbstractFlux,
        shared_test_basis: bool = True,
        boundary_scale: Any = None,
        linearization: str = "blocks",
        assembly: str | None = None,
    ):
        super().__init__(
            pde,
            [variables],
            flux,
            linearization=linearization,
            assembly=assembly,
            boundary_scale=boundary_scale,
            shared_test_basis=shared_test_basis,
        )

    # -- What derives from the one space (the rest: `OneSpaceAccess`) ----------

    @property
    def n_quad(self) -> int:
        """Volume quadrature points per cell.

        Returns:
            The number of volume points of the reference quadrature (a product
            rule need not be ``n_points ** dim``).
        """
        return int(self.variables.mesh.ref_quad.volumic_weights.shape[0])

    # -- Trial and test functions, one-array spelling ---------------------------

    def local_variables(
        self,
        idx: int,
        dofsl: scimba.xp.ndarray | None = None,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
        dofsl_is_gathered: bool = False,
    ) -> Any:
        """The expansion ``u_h`` (post-processed if any) on cell ``idx``.

        Args:
            idx: Cell index.
            dofsl: Degrees of freedom; defaults to the variables' own.
            x_hat: Unit-cell coordinate of the point, if the mesh needs it.
            geom: Stored geometry ``(centre, jacobian)``, if any.
            dofsl_is_gathered: Whether ``dofsl`` is this cell's block only.

        Returns:
            The expansion on cell ``idx``, with its ``freeze("dofsl")`` variant.
        """
        dofs = _CellDofs((idx,), (dofsl,)) if dofsl_is_gathered else dofsl
        return _MS._space_functions(self, idx, [dofs], x_hat, geom)[0]

    def local_test_basis(
        self, idx: int, i: int, x_hat: scimba.xp.ndarray | None = None, geom: Any = None
    ) -> Any:
        """The i-th test basis function on cell ``idx``, as a ``ParamFunction``.

        Args:
            idx: Cell index.
            i: Local test function index.
            x_hat: Unit-cell coordinate of the point, if the mesh needs it.
            geom: Stored geometry ``(centre, jacobian)``, if any.

        Returns:
            The test function.
        """
        return _MS.local_test_basis_for_equation(self, 0, idx, i, x_hat, geom)

    def local_test_field(
        self,
        idx: int,
        c: scimba.xp.ndarray,
        x_hat: scimba.xp.ndarray | None = None,
        geom: Any = None,
    ) -> Any:
        """Test field ``w_c = sum_i c_i phi_i`` on cell ``idx``.

        Args:
            idx: Cell index.
            c: Coefficient vector over the local test functions.
            x_hat: Unit-cell coordinate of the point, if the mesh needs it.
            geom: Stored geometry ``(centre, jacobian)``, if any.

        Returns:
            The test field.
        """
        return _MS.local_test_field_for_equation(self, 0, idx, c, x_hat, geom)

    # -- Local terms, one-array spelling -----------------------------------------

    def assembly_local_interior_flux_term(self, dofsl: scimba.xp.ndarray, g: int):
        """Interior-face flux term for the (face, local test function) pair ``g``.

        Args:
            dofsl: Degrees of freedom.
            g: Flat index over ``(interior face, local test function)`` pairs.

        Returns:
            The flux contribution.
        """
        return self._assembly_local_interior_flux_term_pure(self, dofsl, g)

    @staticmethod
    def _assembly_local_volume_terms_pure(scheme_pytree, dofsl, g):  # noqa: D102
        return _MS._assembly_local_volume_terms_pure(scheme_pytree, [dofsl], 0, g)

    @staticmethod
    def _assembly_local_interior_flux_term_pure(scheme_pytree, dofsl, g):  # noqa: D102
        return _MS._assembly_local_interior_flux_term_pure(scheme_pytree, [dofsl], 0, g)

    @staticmethod
    def _assembly_local_boundary_flux_term_pure(  # noqa: D102
        scheme_pytree, dofsl, g, dirichlet_bc
    ):
        return _MS._assembly_local_boundary_flux_term_pure(
            scheme_pytree, [dofsl], 0, g, [dirichlet_bc]
        )

    @staticmethod
    def _assembly_local_volume_cell_pure(scheme_pytree, dofsl, cell_idx):  # noqa: D102
        return _MS._assembly_local_volume_cell_pure(scheme_pytree, [dofsl], 0, cell_idx)

    @staticmethod
    def _paired_face_flux_pure(
        scheme_pytree: Any,
        dofsl: scimba.xp.ndarray,
        idxA: Any,  # noqa: N803
        idxB: Any,  # noqa: N803
        n_basis: int,
        out_dim: int,
        xA_quad: scimba.xp.ndarray,  # noqa: N803
        xB_quad: scimba.xp.ndarray,  # noqa: N803
        nA_all: scimba.xp.ndarray,  # noqa: N803
        w_quad: scimba.xp.ndarray,
        xA_hat: scimba.xp.ndarray | None = None,  # noqa: N803
        xB_hat: scimba.xp.ndarray | None = None,  # noqa: N803
        geomA: Any = None,  # noqa: N803
        geomB: Any = None,  # noqa: N803
        xA_field: scimba.xp.ndarray | None = None,  # noqa: N803
        xB_field: scimba.xp.ndarray | None = None,  # noqa: N803
        cell_measures: Any = None,
    ):
        """Antisymmetric flux between two cell traces: see the multi-space method."""
        return _MS._paired_face_flux_pure(
            scheme_pytree,
            [dofsl],
            0,
            idxA,
            idxB,
            xA_quad,
            xB_quad,
            nA_all,
            w_quad,
            xA_hat=xA_hat,
            xB_hat=xB_hat,
            geomA=geomA,
            geomB=geomB,
            xA_field=xA_field,
            xB_field=xB_field,
            cell_measures=cell_measures,
        )

    @staticmethod
    def _assembly_local_interior_flux_face_pure(  # noqa: D102
        scheme_pytree, dofsl, local_f, cell_measures=None
    ):
        return _MS._assembly_local_interior_flux_face_pure(
            scheme_pytree, [dofsl], 0, local_f, cell_measures
        )

    @staticmethod
    def _assembly_local_boundary_flux_face_pure(  # noqa: D102
        scheme_pytree, dofsl, idf, bc, name, cell_measures=None
    ):
        return _MS._assembly_local_boundary_flux_face_pure(
            scheme_pytree, [dofsl], 0, idf, bc, name, cell_measures
        )

    # -- Blocks, one-array spelling --------------------------------------------

    @staticmethod
    def element_matrices(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The Jacobian at ``dofsl`` in blocks (:meth:`element_matrices_and_residual`).

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: DOFs, ``(n_cells, nb_basis, out_dim)``.
            chunk: Cells (faces) per batch.

        Returns:
            ``(cells, couplings)``.
        """
        # Through the class, so a periodic subclass adds its couplings.
        return element_blocks(type(scheme_pytree), scheme_pytree, dofsl, chunk)

    @staticmethod
    def element_matrices_and_residual(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ) -> tuple:
        """The Jacobian at ``dofsl`` in blocks and the residual, from one trace.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: DOFs, ``(n_cells, nb_basis, out_dim)``.
            chunk: Cells (faces) per batch; ``None`` from ``BLOCK_COLUMNS``, ``0`` all.

        Returns:
            ``((cells, couplings), residual)``: cells ``(n_cells, k, o, k, o)``,
            couplings a tuple of ``(rows, cols, block)``, residual flat.
        """
        (cells, couplings), residual = _MS.element_matrices_and_residual.core(
            scheme_pytree, dofsl, chunk
        )
        return (cells[0][0], couplings[0][0]), residual

    @staticmethod
    def galerkin_projector(
        fine_blocks: tuple,
        prolongation: tuple,
        coarse_scheme: Any,
        fine_scheme: Any = None,
    ) -> DGPairProjector:
        """The projector ``P^T A_h P`` of this scheme's blocks, with no assembly.

        Differs from the rediscretised operator: the SIPG penalty is doubled on
        coarse faces.

        Args:
            fine_blocks: Concrete fine ``(cells, couplings)``.
            prolongation: ``transfer.local_prolongation()``.
            coarse_scheme: The coarse scheme, for its cell count.
            fine_scheme: Unused; a DG level imposes nothing strongly.

        Returns:
            A ``DGPairProjector``.
        """
        per_cell, parent = prolongation
        _, couplings = fine_blocks
        n_coarse = int(coarse_scheme.variables.dofsl.shape[0])
        return DGPairProjector(per_cell, per_cell, couplings, parent, n_coarse)

    @staticmethod
    def _block_apply(
        scheme_pytree: Any, blocks: tuple, x: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``J x`` from :meth:`element_matrices`."""
        cells, couplings = blocks
        return _MS._block_apply.core(
            scheme_pytree, (((cells,),), ((couplings,),)), x
        ).reshape(x.shape)

    @staticmethod
    def coo_from_blocks(
        scheme_pytree: Any, blocks: tuple
    ) -> tuple[scimba.xp.ndarray, np.ndarray, np.ndarray]:
        """The Jacobian as ``(values, rows, cols)`` triplets, from the blocks.

        Args:
            scheme_pytree: This scheme, possibly traced.
            blocks: What :meth:`element_matrices` returned.

        Returns:
            ``(values, rows, cols)``, flat DOF indices of the
            ``(n_cells, nb_basis, out_dim)`` layout.
        """
        cells, couplings = blocks
        return _MS.coo_from_blocks.core(scheme_pytree, (((cells,),), ((couplings,),)))

    @staticmethod
    def block_operator(
        scheme_pytree: Any, dofsl: scimba.xp.ndarray, chunk: int | None = None
    ):
        """The Jacobian at ``dofsl``, assembled once in blocks, as ``x -> J x``.

        Args:
            scheme_pytree: This scheme, possibly traced.
            dofsl: Where to linearise.
            chunk: See :meth:`element_matrices`.

        Returns:
            ``x -> J x`` on arrays shaped like ``dofsl``.
        """
        blocks = type(scheme_pytree).element_matrices(scheme_pytree, dofsl, chunk)
        return lambda x: EllipticDGschemeMonoSpace._block_apply(
            scheme_pytree, blocks, x
        )

    @staticmethod
    def _linearize_scheme(scheme_pytree: Any, dofsl: scimba.xp.ndarray):
        """The residual and the operator, the way ``linearization`` says."""
        if scheme_pytree.linearization != "blocks":
            return Galerkin._linearize_scheme(scheme_pytree, dofsl)
        refuse_blocks_with_global_derivative(
            scheme_pytree, f"{type(scheme_pytree).__name__}(linearization='blocks')"
        )
        # One trace: the residual is the primal of the blocks' vjp.
        blocks, residual = type(scheme_pytree).element_matrices_and_residual(
            scheme_pytree, dofsl
        )
        return (
            residual,
            lambda x: EllipticDGschemeMonoSpace._block_apply(scheme_pytree, blocks, x),
        )

    # -- Solve hooks ------------------------------------------------------------
