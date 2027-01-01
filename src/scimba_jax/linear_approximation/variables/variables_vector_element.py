"""Variables for vector elements whose DOFs live on faces and edges (RT, Nédélec).

One signed scalar coefficient per vector-valued shape function and per field;
the gather is ``signs * dofsl[connectivity]``. Galerkin only, without
post-processing.
"""

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.dof_map import (
    DofMap,
    EdgeDofMap,
    FaceDofMap,
    StaticTable,
    UnstructuredEdgeDofMap,
    UnstructuredFaceDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    GeneralBasis,
    basis_values,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    UnstructuredMesh,
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.variables.mass import solve_consistent
from scimba_jax.utils.padded_batch import concrete_jit, is_concrete, padded_call
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def _contract(theta: scimba.xp.ndarray, b: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``sum_i theta_i phi_i`` at the points of ``b``, per field."""
    if theta.ndim == 1:
        return scimba.xp.einsum("i,qiv->qv", theta, b)
    out = scimba.xp.einsum("if,qiv->qfv", theta, b)
    return out.reshape(out.shape[0], -1)


def _shape_functions_at(
    variables_pytree: Any, cell_idx: Any, point: scimba.xp.ndarray, x_hat: Any
) -> scimba.xp.ndarray:
    """The trial shape functions at one located point, ``(1, nb_basis, dim)``."""
    basis = variables_pytree.trial_basis
    usable = getattr(basis, "local_basis_by_logical", None) is not None
    return basis_values(basis, cell_idx, point, x_hat if usable else None)


def _classical_evaluate_of(variables: Any, inputs: Any) -> Any:
    """``type(variables)._classical_evaluate_pure``, one function for ``jit``."""
    return type(variables)._classical_evaluate_pure(variables, inputs)


#: Eager evaluations as one compiled program per structure (see the NOTES).
_classical_evaluate_compiled = concrete_jit(_classical_evaluate_of)


class VariablesVectorElement(ScimbaPytree):
    """Global DOFs of a face-based vector space, one scalar per face.

    Args:
        trial_basis: A field basis (``basis_type="field"``,
            ``out_dim == mesh.dim``) whose shape functions are those of
            ``local_rt_basis`` or ``local_nedelec_basis``.
        nb_variables: Number of components of one field; must equal
            ``mesh.dim``. (It is NOT the number of fields, as it is for
            ``VariablesFE``: in 2D, ``nb_variables=2`` has always meant one
            field. See ``n_fields``.)
        post_processing: Post-processing operator (not yet supported).
        test_basis: Test basis; must be the same object as ``trial_basis``.
        basis: Alias for ``trial_basis`` (backward compatibility).
        dof_map: The DOF map class that glues the faces (and edges). Default:
            :class:`EdgeDofMap` when the basis's ``dof_layout`` has edge DOFs
            (3D Nédélec), :class:`FaceDofMap` otherwise; their
            ``Unstructured*`` counterparts on an :class:`UnstructuredMesh`.
        n_fields: Number of fields in the space, each a full vector field
            (two for the real and imaginary parts of a time-harmonic field).
            A form then reads the trial function as a tuple of fields and
            returns one row per field.

    Attributes:
        connectivity: ``(n_cells_total, nb_basis)``, global face DOF of each
            local face.
        signs: ``(n_cells_total, nb_basis)`` of ±1, shared by the fields.
        dofsl: ``(n_dofs_total, n_fields)``, one scalar per face and field.

    Raises:
        ValueError: If ``basis`` and ``trial_basis`` are both given, or if
            ``basis_type`` is not ``"field"``, if ``nb_variables`` does
            not match ``trial_basis.out_dim``, or if ``n_fields < 1``.
        NotImplementedError: If a post-processing operator is passed, or if
            ``test_basis`` differs from ``trial_basis``.
    """

    trial_basis: GeneralBasis
    signs: scimba.xp.ndarray
    dofsl: scimba.xp.ndarray
    n_nodes_total: int
    ndof_linear: int
    ndof: int

    def __init__(
        self,
        trial_basis: GeneralBasis = None,
        nb_variables: int = 1,
        post_processing: Any = None,
        test_basis: GeneralBasis = None,
        basis: GeneralBasis = None,
        dof_map: type[DofMap] | None = None,
        n_fields: int = 1,
    ):
        if dof_map is None:
            # Read from the element's declaration (edge DOFs, the 3D Nedelec
            # element, go to an edge map) and from the mesh (an unstructured one
            # carries its topology in a face list, a structured one computes it).
            element = trial_basis if trial_basis is not None else basis
            layout = getattr(element, "dof_layout", None)
            has_edges = layout is not None and layout.per_edge > 0
            unstructured = isinstance(element.mesh, UnstructuredMesh)
            if has_edges:
                dof_map = UnstructuredEdgeDofMap if unstructured else EdgeDofMap
            else:
                dof_map = UnstructuredFaceDofMap if unstructured else FaceDofMap
        if basis is not None and trial_basis is None:
            trial_basis = basis
        elif basis is not None:
            raise ValueError("Specify either `trial_basis` or `basis`, not both.")

        if post_processing is not None:
            raise NotImplementedError(
                "VariablesVectorElement has no post-processing path yet. Op(u) "
                "on an H(div)/H(curl) expansion needs its own contract -- see the "
                "post-processing section of CLAUDE.md."
            )
        if test_basis is not None and test_basis is not trial_basis:
            raise NotImplementedError(
                "VariablesVectorElement is Galerkin only: pass a single basis."
            )

        if trial_basis.basis_type != "field":
            raise ValueError(
                f"Face-based shape functions are vector-valued: expected "
                f'basis_type="field", '
                f'got "{trial_basis.basis_type}".'
            )
        if nb_variables != trial_basis.out_dim:
            raise ValueError(
                f"nb_variables ({nb_variables}) must match trial_basis.out_dim "
                f"({trial_basis.out_dim})."
            )

        if int(n_fields) < 1:
            raise ValueError(f"n_fields must be at least 1, got {n_fields}.")

        self.nb_variables = nb_variables
        self.n_fields = int(n_fields)
        self._nb_variables_pre_postprocessing = trial_basis.out_dim
        self.trial_basis = trial_basis
        self.post_processing = None

        # The map's class travels in the aux_data; the map itself is a cache.
        self._dof_map_class = dof_map
        self._scimba_dof_map = dof_map(trial_basis)
        dof_table = self._scimba_dof_map.build()
        # Topology, static (see `StaticTable`); `connectivity` is its device view.
        self._connectivity_static = StaticTable(dof_table.connectivity)
        # A map with nothing to orient declares None: materialised as ones.
        self.signs = (
            dof_table.signs
            if dof_table.signs is not None
            else scimba.xp.asarray(np.ones(self.connectivity.shape))  # host: no program
        )
        self.n_nodes_total = dof_table.n_dofs_total
        # One scalar per face and field: the vector nature lives in the shape
        # function, the fields share the basis and its signs.
        width = dof_table.n_coeff_per_dof * self.n_fields
        self.ndof_linear = self.n_nodes_total * width
        self.dofsl = scimba.xp.asarray(np.zeros((self.n_nodes_total, width)))

        # Set before flattening: tree_flatten reads it.
        self.ndof = 0
        flat_params, _ = scimba.tree_util.tree_flatten(self)
        self.ndof = sum(
            scimba.xp.size(p) for p in flat_params if isinstance(p, scimba.xp.ndarray)
        )

    # -- Derived, not stored --

    @property
    def test_basis(self) -> GeneralBasis:
        """The test basis: the trial basis (always Galerkin here).

        Returns:
            The trial basis.
        """
        return self.trial_basis

    @property
    def basis(self) -> GeneralBasis:
        """Backward-compatible alias of :attr:`trial_basis`.

        Returns:
            The trial basis.
        """
        return self.trial_basis

    @property
    def mesh(self) -> Any:
        """The mesh of the trial basis.

        Returns:
            The mesh.
        """
        return self.trial_basis.mesh

    @property
    def connectivity(self) -> scimba.xp.ndarray:
        """The DOF table, as the ``scimba.xp`` array the traced gathers read.

        Returns:
            ``(n_cells, n_local)`` global DOF indices.
        """
        return self._connectivity_static.device

    @property
    def variable_type(self) -> str:
        """The basis type.

        Returns:
            The trial basis's type (``"field"`` if it declares none).
        """
        return getattr(self.trial_basis, "basis_type", "field")

    @property
    def _dof_map(self) -> DofMap:
        """The DOF map, rebuilt from its class after a round trip."""
        cached = self.__dict__.get("_scimba_dof_map")
        if cached is None:
            cached = self._dof_map_class(self.trial_basis)
            self.__dict__["_scimba_dof_map"] = cached
        return cached

    # ========== Pytree ==========

    # ========== DOF gathering ==========

    @staticmethod
    def _gather(
        variables_pytree: "VariablesVectorElement",
        dofsl: scimba.xp.ndarray,
        cell_idx: Any,
    ) -> scimba.xp.ndarray:
        """Local coefficients of one cell, orientation applied."""
        theta = dofsl[variables_pytree.connectivity[cell_idx]]  # (nb_basis, F)
        signed = theta * variables_pytree.signs[cell_idx][:, None]
        return signed[:, 0] if variables_pytree.n_fields == 1 else signed

    @staticmethod
    def cell_coefficients(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, cell_idx: Any
    ) -> scimba.xp.ndarray:
        """The signed coefficients of one cell's expansion, ``(nb_basis, n_fields)``.

        The contract of ``VariablesFE.cell_coefficients``: with
        :meth:`cell_value` and the basis's ``local_basis_by_logical`` (the
        Piola-mapped shape functions, ``(nb_basis, dim)``), the field at a
        located point.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read, ``(n_dofs, n_fields)``.
            cell_idx: The cell; may be traced.

        Returns:
            The cell's coefficients, orientation applied.
        """
        theta = dofsl[variables_pytree.connectivity[cell_idx]]
        return theta * variables_pytree.signs[cell_idx][:, None]

    @staticmethod
    def cell_value(theta: scimba.xp.ndarray, values: scimba.xp.ndarray) -> Any:
        """``sum_i theta_i phi_i`` from a cell's coefficients and shape functions.

        Args:
            theta: :meth:`cell_coefficients`, ``(nb_basis, n_fields)``.
            values: The shape functions at the point, ``(nb_basis, dim)``.

        Returns:
            ``(n_fields * dim,)``, the fields one after the other.
        """
        return _contract(theta, values[None])[0]

    def local_dofs(self, idx: Any) -> scimba.xp.ndarray:
        """Signed local coefficients for cell idx (see :meth:`_gather`).

        Args:
            idx: Cell index.

        Returns:
            Signed local coefficients, ``(nb_basis,)`` or ``(nb_basis, n_fields)``.
        """
        return self._gather(self, self.dofsl, idx)

    # ========== Evaluation ==========

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Global DOFs sitting on a named boundary: the boundary *faces*.

        Args:
            name: ``"boundary"`` / ``"all"``, or a side name.

        Returns:
            Global DOF indices, shape ``(n_bnd,)``.
        """
        return self._dof_map.boundary_dofs(name)

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Points where :meth:`check_strong_constraint` samples the datum.

        Face midpoints, or Greville abscissae for a spline map.

        Args:
            bnd_indices: Global DOF indices from :meth:`boundary_dofs`.

        Returns:
            Physical points, shape ``(n_bnd, dim)``.
        """
        return self._dof_map.boundary_dof_positions(bnd_indices)

    def check_strong_constraint(self, name: str, value_fn: Any) -> None:
        r"""Refuse a Dirichlet datum this space cannot impose.

        Only ``g = 0`` is supported (every moment ``\int_F g.n`` then vanishes).

        Args:
            name: Boundary name the condition applies to.
            value_fn: The Dirichlet datum ``g``.

        Raises:
            NotImplementedError: If the datum is not identically zero at the
                sampled points.
        """
        idx = self.boundary_dofs(name)
        if len(idx) == 0:
            return
        # A scheme built under a trace (a batch of parameters) still checks a
        # datum that does not depend on traced values.
        points = self.boundary_dof_positions(idx)
        if is_concrete(points):
            # eager, on a few padded lengths: the primitives' programs are
            # shared by every datum and patch (one per boundary size before;
            # a jit of the datum would compile again for every new closure)
            with scimba.ensure_compile_time_eval():
                sampled = padded_call(scimba.vmap(value_fn), np.asarray(points))
            zero = bool(np.all(np.abs(scimba.to_numpy(sampled)) < 1e-12))
        else:
            with scimba.ensure_compile_time_eval():
                sampled = scimba.vmap(value_fn)(scimba.xp.asarray(points))
                zero = scimba.xp.all(scimba.xp.abs(sampled) < 1e-12)
        if scimba.is_tracing(zero):
            raise NotImplementedError(
                f"Boundary {name!r}: the Dirichlet datum depends on traced "
                "values, so g = 0 (the only datum a face DOF space imposes) "
                "cannot be checked. Give a datum independent of the parameters."
            )
        if not bool(zero):
            raise NotImplementedError(
                f"Boundary {name!r}: a face DOF carries the flux through the "
                "face, so a strong constraint prescribes the moment of g.n "
                "over it, not a point value of g. Only the homogeneous case "
                "(g = 0, hence every moment 0) is implemented; the general "
                "lifting is not. Imposing the sampled values here would solve "
                "a different problem without saying so."
            )

    @staticmethod
    def dirichlet_values(
        value_fn: Any, positions: scimba.xp.ndarray, indices: Any = None
    ) -> scimba.xp.ndarray:
        """What to write into the constrained DOFs: zeros (homogeneous datum only).

        Args:
            value_fn: The Dirichlet datum, already checked to vanish.
            positions: Face midpoints, shape ``(n_bnd, dim)``.
            indices: The constrained DOFs (unused, the datum vanishes).

        Returns:
            Zeros, shape ``(n_bnd, 1)``.
        """
        return scimba.xp.zeros((len(positions), 1))

    #: The trace collocation of spline maps does not apply (homogeneous datum).
    dirichlet_trace_values = dirichlet_values

    @staticmethod
    def local_expansion_pure(
        variables_pytree: "VariablesVectorElement",
        dofsl: scimba.xp.ndarray,
        cell_idx: Any,
        x: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> scimba.xp.ndarray:
        """Value of ``sum_i s_i theta_i phi_i`` at ``x``, known to be in ``cell_idx``.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            cell_idx: Cell containing ``x``.
            x: One point, shape ``(dim,)``.
            x_hat: Unit-cell point ``x`` was mapped from, or None.
            geom: Optional geometry argument forwarded to the basis.

        Returns:
            Field value at ``x``, shape ``(dim,)``; ``(n_fields * dim,)`` for
            several fields.
        """
        theta = dofsl[variables_pytree.connectivity[cell_idx]]
        return VariablesVectorElement.local_expansion_from_gathered(
            variables_pytree, theta, cell_idx, x, x_hat, geom
        )

    @staticmethod
    def local_expansion_from_gathered(
        variables_pytree: "VariablesVectorElement",
        theta: scimba.xp.ndarray,
        cell_idx: Any,
        x: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> scimba.xp.ndarray:
        """Same as :meth:`local_expansion_pure`, from the cell's own coefficients.

        The face sign is applied here, to the gathered value.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            theta: The cell's unsigned coefficients, ``(nb_basis, n_fields)``.
            cell_idx: Cell containing ``x``.
            x: One point, shape ``(dim,)``.
            x_hat: Unit-cell point ``x`` was mapped from, or None.
            geom: Optional geometry argument forwarded to the basis.

        Returns:
            Field value at ``x``, shape ``(dim,)``; ``(n_fields * dim,)``, the
            fields one after the other, for several fields.
        """
        signed = theta * variables_pytree.signs[cell_idx][:, None]
        b = basis_values(variables_pytree.trial_basis, cell_idx, x, x_hat, geom)
        return _contract(signed, b)[0]

    @staticmethod
    def local_test_expansion_pure(
        variables_pytree: "VariablesVectorElement",
        c: scimba.xp.ndarray,
        cell_idx: Any,
        x: scimba.xp.ndarray,
        x_hat: Any = None,
        geom: Any = None,
    ) -> scimba.xp.ndarray:
        """Test field ``w_c = sum_j c_j s_j phi_j`` at ``x``, ``x`` in ``cell_idx``.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            c: Test coefficients, shape ``(nb_basis,)``.
            cell_idx: Cell containing ``x``.
            x: One point, shape ``(dim,)``.
            x_hat: Unit-cell point ``x`` was mapped from, or None.
            geom: Optional geometry argument forwarded to the basis.

        Returns:
            Test field value at ``x``, shape ``(dim,)``.
        """
        b = basis_values(variables_pytree.test_basis, cell_idx, x, x_hat, geom)
        return scimba.xp.einsum("i,qiv->qv", c * variables_pytree.signs[cell_idx], b)[0]

    def _classical_local_evaluate(self, point: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return self._classical_local_evaluate_pure(self, self.dofsl, point)

    @staticmethod
    def _classical_local_evaluate_pure(
        variables_pytree, dofsl, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        # Located as VariablesFE does: a surface has no inverse map to search with.
        cell_idx, x_hat, _ = variables_pytree.mesh.locate_pointwise(point)
        theta = VariablesVectorElement._gather(
            variables_pytree, dofsl, cell_idx
        )  # (nb_basis,)
        # (1, nb_basis, dim)
        b = _shape_functions_at(variables_pytree, cell_idx, point, x_hat)
        # One scalar coefficient per vector-valued shape function and field.
        return _contract(theta, b)[0]

    def _classical_evaluate(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return _classical_evaluate_compiled(self, scimba.xp.asarray(inputs))

    @staticmethod
    def _classical_evaluate_pure(
        variables_pytree, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        # Located as a batch, as VariablesFE does (a surface has no inverse map).
        cells, preimages, _ = variables_pytree.mesh.locate(inputs)

        def _local(idx, pt, x_hat):
            b = _shape_functions_at(variables_pytree, idx, pt, x_hat)
            theta = VariablesVectorElement._gather(
                variables_pytree, variables_pytree.dofsl, idx
            )
            return _contract(theta, b)[0]

        return scimba.vmap(_local)(cells, inputs, preimages)

    def _classical_evaluate_quad(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return self._classical_evaluate_quad_pure(self, inputs)

    @staticmethod
    def _classical_evaluate_quad_pure(
        variables_pytree, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        def _local(idx, x_pts):
            b = variables_pytree.trial_basis(idx, x_pts)
            theta = VariablesVectorElement._gather(
                variables_pytree, variables_pytree.dofsl, idx
            )
            return _contract(theta, b)

        return scimba.vmap(_local)(
            scimba.xp.arange(variables_pytree.mesh.n_cells_total), inputs
        )

    # ========== L2 projection ==========

    def project(self, f: Callable):
        """L2-project a field onto the vector element space.

        Args:
            f: The field to project.

        Returns:
            The updated DOF vector.
        """
        self.dofsl = self.projector(f)
        return self.dofsl

    def project_jit(self, f: Callable) -> None:
        """:meth:`project` in one jitted program, ``f`` batched as in ``VariablesFE``.

        Args:
            f: ``(n, dim) -> (n, n_fields * dim)``.
        """
        self.dofsl = scimba.jit(self.projector, static_argnums=0)(
            lambda x: f(x[scimba.xp.newaxis])[0]
        )

    def _classical_projector(self, f: Callable):
        return self._classical_projector_pure(self, f)

    @staticmethod
    def _local_mass_and_rhs(
        variables_pytree: "VariablesVectorElement", f: Callable | None = None
    ) -> tuple:
        """The signed vector mass of every cell and, if ``f`` is given, its load."""
        mesh = variables_pytree.mesh
        n_fields = variables_pytree.n_fields
        signs = variables_pytree.signs
        x_hat_quad = unit_cell_quad_points(mesh)

        def local_contributions(idx):
            w, x = mesh._local_weights_points(idx)
            if x_hat_quad is None:
                b = variables_pytree.trial_basis(idx, x)  # (n_quad, nb_basis, dim)
            else:
                b = scimba.vmap(
                    lambda x_hat, point: basis_values(
                        variables_pytree.trial_basis, idx, point, x_hat
                    )[0]
                )(x_hat_quad, x)
            s = signs[idx]  # (nb_basis,)
            m_local = scimba.xp.einsum("q,qiv,qjv,i,j->ij", w, b, b, s, s)
            if f is None:
                return m_local, None
            f_vals = scimba.vmap(f)(x).reshape(x.shape[0], n_fields, -1)  # (q, F, dim)
            rhs_local = scimba.xp.einsum("q,qfv,qiv,i->if", w, f_vals, b, s)
            return m_local, rhs_local

        return scimba.vmap(local_contributions)(scimba.xp.arange(mesh.n_cells_total))

    @staticmethod
    def _classical_projector_pure(
        variables_pytree: "VariablesVectorElement", f: Callable
    ) -> scimba.xp.ndarray:
        """L2 projection: ``M theta = rhs``, signed, solved by ``solve_consistent``."""
        n_fields = variables_pytree.n_fields
        n_dofs = variables_pytree.n_nodes_total
        connectivity = variables_pytree.connectivity
        m_locals, rhs_locals = VariablesVectorElement._local_mass_and_rhs(
            variables_pytree, f
        )

        rhs_global = scimba.at(scimba.xp.zeros((n_dofs, n_fields)))[
            connectivity.ravel()
        ].add(rhs_locals.reshape(-1, n_fields))
        # Matrix-free CG on the signed local masses, as VariablesFE projects: the
        # dense solve it replaces needed O(n_dofs^2) memory (6 GB for a C24 sphere).
        return solve_consistent(m_locals, connectivity, n_dofs, rhs_global)

    # One operation each, no post-processing to dispatch on: aliases.
    evaluate = _classical_evaluate
    local_evaluate = _classical_local_evaluate
    local_evaluate_pure = _classical_local_evaluate_pure
    evaluate_quad = _classical_evaluate_quad
    projector = _classical_projector
