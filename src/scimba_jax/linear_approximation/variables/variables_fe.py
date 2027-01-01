"""Degrees of freedom of a continuous finite-element space.

DOFs are shared between adjacent cells; the connectivity maps each cell to its
global DOFs.
"""

from typing import Any, Callable, Optional

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.dof_map import (
    DofMap,
    LagrangeDofMap,
    StaticTable,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    GeneralBasis,
    basis_values,
)
from scimba_jax.linear_approximation.meshes.mesh import side_to_axis
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.cell_expansion import (
    CellExpansionVariables,
)
from scimba_jax.linear_approximation.variables.mass import (
    LUMPING_RULES,
    MASS_RULES,
    lumped_diagonal,
    solve_consistent,
)
from scimba_jax.mapping.mapping import mapped_points
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
)
from scimba_jax.utils.padded_batch import (
    concrete_eval,
    concrete_jit,
    host_zeros,
    is_concrete,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def _require_tensor_lagrange_map(dof_map: Any, method: str) -> None:
    """Refuse the tensor-Lagrange node-grid fallback for any other DOF map."""
    if dof_map is None or isinstance(dof_map, LagrangeDofMap):
        return
    raise NotImplementedError(
        f"{type(dof_map).__name__} defines no {method}: the generic fallback "
        f"assumes the tensor Lagrange node grid and would return wrong DOFs "
        f"for this map. Define {method} on the DOF map."
    )


def _projection_points(variables: Any, ref_rule: Any) -> Any:
    """The quadrature points of every cell, ``(n_cells, n_quad, dim)``."""
    mesh = variables.mesh
    return scimba.vmap(lambda idx: mesh._local_weights_points(idx, ref_rule)[1])(
        scimba.xp.arange(mesh.n_cells_total)
    )


def _readout_plan_of(variables: Any, points: Any, cells: Any, x_hat: Any) -> tuple:
    """The index and the basis functions of each located point (see the method)."""
    basis = variables.trial_basis
    usable = getattr(basis, "local_basis_by_logical", None) is not None

    def one(point, cell, hat):
        values = basis_values(basis, cell, point, hat if usable else None)[0]
        return variables.connectivity[cell], values

    return scimba.vmap(one)(points, cells, x_hat)


#: A readout plan as one compiled program per mesh structure and batch shape.
_readout_plan_compiled = concrete_jit(_readout_plan_of)


def _projection_from_values(variables: Any, values: Any, ref_rule: Any) -> Any:
    """The L2 projection of the target given at :func:`_projection_points`."""
    mass_locals, rhs_locals = VariablesFE._local_mass_and_rhs(
        variables, None, ref_rule, values=values
    )
    return VariablesFE._dofs_from_local_mass_and_rhs(
        variables, mass_locals, rhs_locals, getattr(variables, "mass", "cg")
    )


#: The parts of an eager projection that do not call the target, compiled.
_projection_points_compiled = concrete_jit(_projection_points)
_projection_from_values_compiled = concrete_jit(_projection_from_values)


#: CGLS iterations per DOF of a linear solve of the post-processed projection.
_PP_CGLS_ITERATIONS = 20


class VariablesFE(ScimbaPytree, CellExpansionVariables):
    """Degrees of freedom of a finite-element space, shared between cells.

    Attributes:
        connectivity (scimba.xp.ndarray): ``(n_cells_total, nb_basis)`` global DOFs.
        n_nodes_total (int): Number of global DOFs.
        dofsl (scimba.xp.ndarray): ``(n_nodes_total, nb_variables_pre_postprocessing)``.

    Args:
        trial_basis: The basis functions used for the trial space.
        nb_variables: The number of variables after post-processing.
        post_processing: Optional post-processing applied to the variables.
        test_basis: The basis functions used for the test space; defaults to
            the trial basis (Galerkin).
        basis: Backward-compatibility alias for trial_basis.
        dof_map: The DOF map type used to glue cells; defaults to
            LagrangeDofMap.
        mass: Mass rule used when projecting; one of MASS_RULES.

    Raises:
        ValueError: If mass is not a known mass rule (the bases are checked by
            ``_set_bases``).
    """

    trial_basis: GeneralBasis = None
    nb_variables: int = 1
    post_processing: AbstractPostProcessingOp = None
    _nb_variables_pre_postprocessing: int = 1
    ndof_linear: int
    n_nodes_total: int
    dofsl: scimba.xp.ndarray  # (n_nodes_total, nb_variables_pre_postprocessing)
    ndof: int = 0
    mass: str = "cg"

    def __init__(
        self,
        trial_basis: GeneralBasis = None,
        nb_variables: int = 1,
        post_processing: AbstractPostProcessingOp = None,
        test_basis: GeneralBasis = None,
        basis: GeneralBasis = None,
        dof_map: type[DofMap] = LagrangeDofMap,
        mass: str = "cg",
    ):
        trial_basis = basis if trial_basis is None else trial_basis
        self._set_bases(trial_basis, nb_variables, post_processing, test_basis, basis)

        # The map's class travels in the aux_data; the map itself is a cache.
        self._dof_map_class = dof_map
        self._scimba_dof_map = dof_map(trial_basis)
        dof_table = self._scimba_dof_map.build()
        # Static topology; `connectivity` is its device view.
        self._connectivity_static = StaticTable(dof_table.connectivity)
        self.n_nodes_total = dof_table.n_dofs_total

        self.ndof_linear = self.n_nodes_total * self._nb_variables_pre_postprocessing
        self.dofsl = host_zeros(
            (self.n_nodes_total, self._nb_variables_pre_postprocessing)
        )
        assert self.test_basis.basis_type == self.variable_type

        # How the mass is inverted when projecting (see `variables/mass.py`).
        if mass not in MASS_RULES:
            raise ValueError(f"unknown mass rule {mass!r}; pick one of {MASS_RULES}")
        self.mass = mass
        if mass == "lobatto":
            self._check_lobatto_is_diagonal()

        flat_params, _ = scimba.tree_util.tree_flatten(self)
        self.ndof = sum(
            scimba.xp.size(p) for p in flat_params if isinstance(p, scimba.xp.ndarray)
        )

    # -- Derived, not stored --

    @property
    def connectivity(self) -> scimba.xp.ndarray:
        """The DOF table, as the ``scimba.xp`` array the traced gathers read.

        Returns:
            ``(n_cells, n_local)`` global DOF indices.
        """
        return self._connectivity_static.device

    @property
    def _dof_map(self) -> DofMap:
        """The DOF map, a cache rebuilt after a pytree round trip."""
        cached = self.__dict__.get("_scimba_dof_map")
        if cached is None:
            cached = self._dof_map_class(self.trial_basis)
            self.__dict__["_scimba_dof_map"] = cached
        return cached

    @staticmethod
    def cell_coefficients(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, cell_idx: int
    ) -> scimba.xp.ndarray:
        """The coefficients of one cell's expansion, ``(nb_basis, nb_variables)``.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            dofsl: Global DOF array to read.
            cell_idx: The cell.

        Returns:
            The cell's coefficients.
        """
        return dofsl[variables_pytree.connectivity[cell_idx]]

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Global DOFs sitting on a named boundary (corners belong to every side).

        Args:
            name: ``"boundary"`` / ``"all"``, or a side name.

        Returns:
            Global node indices, shape ``(n_bnd,)``.

        Raises:
            KeyError: If ``name`` is a side the mesh does not have.

        Note:
            A DOF map that defines no ``boundary_dofs`` and is not the tensor
            Lagrange map raises ``NotImplementedError`` (through
            ``_require_tensor_lagrange_map``): the node-grid fallback below would
            silently give wrong DOFs.
        """
        # getattr: a round-tripped object may have no map; nodal path then.
        _map = getattr(self, "_dof_map", None)
        if hasattr(_map, "boundary_dofs"):
            return _map.boundary_dofs(name)
        _require_tensor_lagrange_map(_map, "boundary_dofs")

        dim = self.mesh.dim
        n_cells = tuple(int(x) for x in np.atleast_1d(self.mesh.n_cells))
        order = round(self.trial_basis.nb_basis ** (1.0 / dim)) - 1
        n_nodes_per_dir = tuple(n * order + 1 for n in n_cells)

        midx = np.unravel_index(np.arange(self.n_nodes_total), n_nodes_per_dir)

        if name in ("boundary", "all"):
            is_boundary = np.zeros(self.n_nodes_total, dtype=bool)
            for d in range(dim):
                is_boundary |= (midx[d] == 0) | (midx[d] == n_nodes_per_dir[d] - 1)
        else:
            axis, is_max = side_to_axis(name)
            if axis >= dim:
                raise KeyError(f"boundary {name!r} needs dim > {axis}, mesh has {dim}")
            is_boundary = midx[axis] == (n_nodes_per_dir[axis] - 1 if is_max else 0)

        return np.where(is_boundary)[0]

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """Where to evaluate the boundary data for the given DOFs (here, the nodes).

        Args:
            bnd_indices: Global node indices from :meth:`boundary_dofs`.

        Returns:
            Their positions, shape ``(n_bnd, dim)``.
        """
        _map = getattr(self, "_dof_map", None)
        if hasattr(_map, "boundary_dof_positions"):
            return _map.boundary_dof_positions(bnd_indices)
        _require_tensor_lagrange_map(_map, "boundary_dof_positions")

        dim = self.mesh.dim
        n_cells = tuple(int(x) for x in np.atleast_1d(self.mesh.n_cells))
        order = round(self.trial_basis.nb_basis ** (1.0 / dim)) - 1
        n_nodes_per_dir = tuple(n * order + 1 for n in n_cells)

        midx = np.unravel_index(bnd_indices, n_nodes_per_dir)
        ref_positions = np.zeros((len(bnd_indices), dim))
        for d in range(dim):
            ref_positions[:, d] = midx[d] / (n_cells[d] * order)

        # A numpy table: built from the (constant) mesh even under an outer jit,
        # where the jitted mapping would otherwise return a tracer.
        with concrete_eval():
            return np.array(
                mapped_points(self.mesh.mapping, scimba.xp.array(ref_positions))
            )

    def check_strong_constraint(self, name: str, value_fn: Any) -> None:
        """Nodal DOFs accept any Dirichlet datum: setting one *is* setting u.

        Args:
            name: The name of the constrained boundary.
            value_fn: The Dirichlet datum; unused for nodal DOFs.
        """

    def dirichlet_values(
        self,
        value_fn: Any,
        positions: scimba.xp.ndarray,
        indices: Optional[np.ndarray] = None,
    ) -> scimba.xp.ndarray:
        """What to write into the constrained DOFs: ``g`` at the nodes.

        A DOF map whose DOFs are not nodal values (Hermite-Bezier: derivatives
        at a vertex) defines ``dirichlet_values`` and answers instead; it then
        needs the DOFs' indices to know which linear form each one is.

        Args:
            value_fn: The Dirichlet datum ``g``.
            positions: Node positions, shape ``(n_bnd, dim)``.
            indices: The constrained DOFs' global indices (numpy), as
                :meth:`boundary_dofs` returned them; required by such a map.

        Returns:
            Values to set, shape ``(n_bnd, out_dim)``.

        Raises:
            ValueError: If the DOF map needs ``indices`` and none are given.
        """
        _map = getattr(self, "_dof_map", None)
        custom = getattr(_map, "dirichlet_values", None)
        if custom is not None:
            if indices is None:
                raise ValueError(
                    f"{type(_map).__name__} needs the constrained DOFs' indices "
                    "to write a Dirichlet datum (its DOFs are not nodal values): "
                    "pass `indices=`."
                )
            return custom(value_fn, positions, indices)
        return scimba.vmap(value_fn)(positions)

    def dirichlet_trace_values(
        self,
        value_fn: Any,
        positions: scimba.xp.ndarray,
        indices: Optional[np.ndarray] = None,
    ) -> scimba.xp.ndarray:
        """The constrained DOFs whose trace interpolates the datum.

        :meth:`dirichlet_values` with, for a DOF map that answers
        ``dirichlet_trace_solver`` (B-splines), the collocation of the trace at
        the DOFs' points instead of the point values (which are only the
        Schoenberg quasi-interpolant, order 2). Other maps: unchanged.

        Args:
            value_fn: The Dirichlet datum ``g``.
            positions: Node positions, ``(n_bnd, dim)``.
            indices: The constrained DOFs' global indices (numpy).

        Returns:
            Values to set, ``(n_bnd, out_dim)``.
        """
        values = self.dirichlet_values(value_fn, positions, indices=indices)
        solver = getattr(
            getattr(self, "_dof_map", None), "dirichlet_trace_solver", None
        )
        if solver is None or indices is None:
            return values
        inverse = solver(indices)
        if inverse is None:
            return values
        return scimba.xp.asarray(inverse) @ values

    def dirichlet_point_keys(self, indices: np.ndarray) -> tuple | None:
        """Per constrained DOF, the point its datum is read at and its slot.

        The protocol by which a container takes the Dirichlet data of many
        sites (patches, conditions) in one batched call, the jets of a point
        once (:meth:`dirichlet_point_coordinates`,
        :meth:`dirichlet_point_jets`): ``dirichlet_values`` is
        ``jets(coordinates)[row's point, row's slot]``. Nodal DOFs: one point
        per DOF, one slot. A DOF map with its own ``dirichlet_values`` and
        no such protocol answers ``None`` (its data are taken site by site).

        Args:
            indices: The constrained DOFs' global indices (numpy).

        Returns:
            ``(keys, slots)`` numpy (equal keys: the same point), or ``None``.
        """
        _map = getattr(self, "_dof_map", None)
        custom = getattr(_map, "dirichlet_point_keys", None)
        if custom is not None:
            return custom(indices)
        if getattr(_map, "dirichlet_values", None) is not None:
            return None
        indices = np.asarray(indices, dtype=np.int64)
        return indices, np.zeros(indices.shape[0], dtype=np.int64)

    def dirichlet_point_coordinates(
        self, positions: scimba.xp.ndarray, indices: np.ndarray
    ) -> scimba.xp.ndarray:
        """Each constrained DOF's point, as :meth:`dirichlet_point_jets` reads it.

        Args:
            positions: Node positions, ``(n_bnd, dim)`` (may be traced).
            indices: The constrained DOFs' global indices (numpy).

        Returns:
            ``(n_bnd, dim)``.
        """
        custom = getattr(
            getattr(self, "_dof_map", None), "dirichlet_point_coordinates", None
        )
        return positions if custom is None else custom(positions, indices)

    def dirichlet_point_jets(
        self, value_fn: Any, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """What every slot of a point holds, ``(n_slots, out_dim)``.

        Args:
            value_fn: The Dirichlet datum ``g``, a function of one point.
            point: One point of :meth:`dirichlet_point_coordinates`.

        Returns:
            ``g(point)`` as one slot for nodal DOFs.
        """
        custom = getattr(getattr(self, "_dof_map", None), "dirichlet_point_jets", None)
        if custom is not None:
            return custom(value_fn, point)
        return scimba.xp.reshape(value_fn(point), (1, -1))

    def dirichlet_collocation(self, indices: np.ndarray) -> Any:
        """The functions' values at the points the data of ``indices`` are read at.

        ``None`` when a DOF is the value (or the jet) its datum gives (nodal,
        Hermite-Bezier): setting it interpolates. A spline map answers the
        matrix ``N_l(xi_i)`` (:meth:`BSplineDofMap.dirichlet_collocation`),
        with which a container interpolates the datum in its glued space.

        Args:
            indices: The constrained DOFs' indices (numpy).

        Returns:
            ``(n_bnd, n_dofs)`` scipy CSR matrix, or ``None``.
        """
        custom = getattr(getattr(self, "_dof_map", None), "dirichlet_collocation", None)
        return None if custom is None else custom(np.asarray(indices))

    @staticmethod
    def local_expansion_from_gathered(
        variables_pytree: Any,
        theta: scimba.xp.ndarray,
        cell_idx: int,
        x: scimba.xp.ndarray,
        x_hat: Optional[scimba.xp.ndarray] = None,
        geom: Optional[Any] = None,
    ) -> scimba.xp.ndarray:
        """Same contraction as :meth:`local_expansion_pure`, without the gather.

        Differentiating with respect to ``theta`` gives the element matrix.

        Args:
            variables_pytree: This object, possibly as a traced pytree.
            theta: The cell's coefficients, shape ``(nb_basis, out_dim)``.
            cell_idx: Cell containing ``x``.
            x: One point, shape ``(dim,)``.
            x_hat: Unit-cell coordinate of ``x``, if needed.
            geom: Precomputed geometry, if any.

        Returns:
            Field value at ``x``, shape ``(nb_variables,)``.
        """
        b = basis_values(variables_pytree.trial_basis, cell_idx, x, x_hat, geom)
        return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]

    @staticmethod
    def _classical_evaluate_pure(
        variables_pytree: Any, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Values at a batch of points, located as a batch then evaluated."""
        cells, preimages, _ = variables_pytree.mesh.locate(inputs)
        return VariablesFE._evaluate_located_pure(
            variables_pytree, inputs, cells, preimages
        )

    @staticmethod
    def _evaluate_located_pure(
        variables_pytree: Any,
        inputs: scimba.xp.ndarray,
        cells: scimba.xp.ndarray,
        preimages: scimba.xp.ndarray,
    ) -> scimba.xp.ndarray:
        """Values at points already located (``mesh.locate``'s output given)."""
        basis = variables_pytree.trial_basis
        # Pass the preimage only to a basis that can use it.
        usable = getattr(basis, "local_basis_by_logical", None) is not None

        def read(idx, point, x_hat):
            b = basis_values(basis, idx, point, x_hat if usable else None)
            theta = variables_pytree.dofsl[variables_pytree.connectivity[idx]]
            return scimba.xp.einsum("iv,qiv->qv", theta, b)[0]

        return scimba.vmap(read)(cells, inputs, preimages)

    def locate_points(self, points: scimba.xp.ndarray) -> tuple:
        """Where each point lies, for :meth:`readout_plan`.

        Args:
            points: ``(n, dim)`` physical points.

        Returns:
            ``(points, cells, x_hat, ok)``.
        """
        points = scimba.xp.asarray(points)
        return (points,) + tuple(self.mesh.locate(points))

    def readout_plan(self, located: tuple) -> tuple:
        """The field at fixed located points as a fixed sparse matrix (once).

        The twin of the container's ``readout_plan``
        (``BlockStructuredVariables``): the value at a point is ``sum_k W_k
        c[I_k]``, its cell's DOFs times its basis functions there.

        Args:
            located: What :meth:`locate_points` returned.

        Returns:
            ``(index, weights)``, ``(n, nb_basis)`` and ``(n, nb_basis, out_dim)``.
        """
        return _readout_plan_compiled(self, *located[:3])

    def evaluate_plan(self, plan: tuple) -> scimba.xp.ndarray:
        """The field at the points of a :meth:`readout_plan`: a gather and a sum.

        Args:
            plan: ``(index, weights)``.

        Returns:
            ``(n, nb_variables)``.
        """
        index, weights = plan[:2]
        return scimba.xp.sum(weights * self.dofsl[index], axis=1)

    # ========== Classical evaluate at quadrature points ==========

    @staticmethod
    def _classical_evaluate_quad_pure(
        variables_pytree: Any, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable version: takes variables_pytree as argument."""
        if _factorised_tensor(variables_pytree):
            return _tensor_evaluate_quad(variables_pytree)

        def _local_evaluate_quad_traced(idx, x_pts):
            b = variables_pytree.trial_basis(idx, x_pts)
            theta = variables_pytree.dofsl[variables_pytree.connectivity[idx]]
            return scimba.xp.einsum("iv,qiv->qv", theta, b)

        return scimba.vmap(_local_evaluate_quad_traced)(
            scimba.xp.arange(variables_pytree.mesh.n_cells_total), inputs
        )

    # ========== Projectors ==========

    def _classical_projector(self, f: Callable) -> scimba.xp.ndarray:
        """Non-differentiable version of the classical projector (uses self)."""
        rule = getattr(self, "mass", "cg")
        if is_concrete(self) and not (rule == "cg" and _factorised_tensor(self)):
            ref_rule = VariablesFE._lobatto_rule(self) if rule == "lobatto" else None
            points = _projection_points_compiled(self, ref_rule)
            values = scimba.vmap(f)(points)
            return _projection_from_values_compiled(self, values, ref_rule)
        return self._classical_projector_pure(self, f)

    @staticmethod
    def _local_mass_and_rhs(
        variables_pytree: Any,
        f: Callable,
        ref_rule: Optional[Any] = None,
        values: Optional[scimba.xp.ndarray] = None,
    ) -> tuple:
        """The mass and right-hand side of every cell, without assembling."""
        mesh = variables_pytree.mesh
        out_dim = variables_pytree._nb_variables_pre_postprocessing

        # Known quadrature preimages; not those of `ref_rule`'s points.
        x_hat_quad = None if ref_rule is not None else unit_cell_quad_points(mesh)

        def _shape_functions(basis, idx, x):
            if x_hat_quad is None:
                return basis(idx, x)  # (n_quad, nb_basis, out_dim)
            return scimba.vmap(
                lambda x_hat, point: basis_values(basis, idx, point, x_hat)[0]
            )(x_hat_quad, x)

        def local_contributions(idx, f_x=None):
            w, x = mesh._local_weights_points(idx, ref_rule)
            b_test = _shape_functions(variables_pytree.test_basis, idx, x)
            b_trial = _shape_functions(variables_pytree.trial_basis, idx, x)
            # Scalar mass, the same for every component.
            m_local = scimba.xp.einsum(
                "q,qi,qj->ij", w, b_test[:, :, 0], b_trial[:, :, 0]
            )
            f_x = f(x) if f_x is None else f_x
            f_vals = scimba.xp.broadcast_to(f_x, (x.shape[0], out_dim))
            rhs_local = scimba.xp.einsum("q,qv,qi->iv", w, f_vals, b_test[:, :, 0])
            return m_local, rhs_local

        cells = scimba.xp.arange(mesh.n_cells_total)
        if values is not None:
            return scimba.vmap(local_contributions)(cells, values)
        return scimba.vmap(local_contributions)(cells)

    def _check_lobatto_is_diagonal(self, tol: float = 1e-10):
        """Reject Lobatto lumping unless the Lobatto mass is diagonal."""
        mass_locals, _ = VariablesFE._local_mass_and_rhs(
            self,
            lambda x: scimba.xp.zeros((x.shape[0], 1)),
            VariablesFE._lobatto_rule(self),
        )
        block = mass_locals[0]
        off = scimba.xp.max(
            scimba.xp.abs(block - scimba.xp.diag(scimba.xp.diagonal(block)))
        )
        ratio = float(off / scimba.xp.max(scimba.xp.abs(scimba.xp.diagonal(block))))
        if ratio > tol:
            order = round(self.trial_basis.nb_basis ** (1.0 / self.mesh.dim)) - 1
            raise ValueError(
                f"mass='lobatto' needs a basis whose nodes ARE the Lobatto "
                f"points, and this one's are not: the mass it assembles is off "
                f"the diagonal by a relative {ratio:.1e}. Scimba's equispaced "
                f"Lagrange basis qualifies up to Q2 only, and this is Q{order}. "
                f"Lumping it anyway does not converge (measured: the projection "
                f"error stops at 1.5e-01 whatever the mesh). Use mass='row_sum' "
                f"for a lumped mass that stays consistent at any order, or "
                f"mass='cg' for the exact projection at linear memory."
            )

    @staticmethod
    def _lobatto_rule(variables_pytree: Any) -> tuple:
        """The Lobatto rule with ``order + 1`` points per direction (nodal basis)."""
        dim = variables_pytree.mesh.dim
        n_points = round(variables_pytree.trial_basis.nb_basis ** (1.0 / dim))
        rule = UnitSquareTensorized(dim=dim, order=n_points, rule="lobatto")
        return (
            scimba.xp.asarray(rule.volumic_points),
            scimba.xp.asarray(rule.volumic_weights),
        )

    @staticmethod
    def _classical_projector_pure(
        variables_pytree: Any, f: Callable
    ) -> scimba.xp.ndarray:
        """L2 finite-element projector, with the mass rule of the space."""
        # getattr: an object from an earlier version has no `mass`.
        rule = getattr(variables_pytree, "mass", "cg")
        if rule == "cg" and _factorised_tensor(variables_pytree):
            return _tensor_projection(variables_pytree, f)
        ref_rule = (
            VariablesFE._lobatto_rule(variables_pytree) if rule == "lobatto" else None
        )
        mass_locals, rhs_locals = VariablesFE._local_mass_and_rhs(
            variables_pytree, f, ref_rule
        )
        return VariablesFE._dofs_from_local_mass_and_rhs(
            variables_pytree, mass_locals, rhs_locals, rule
        )

    @staticmethod
    def _dofs_from_local_mass_and_rhs(
        variables_pytree: Any,
        mass_locals: scimba.xp.ndarray,
        rhs_locals: scimba.xp.ndarray,
        rule: str,
    ) -> scimba.xp.ndarray:
        """Assemble and solve, from the local masses and right-hand sides."""
        n_nodes = variables_pytree.n_nodes_total
        out_dim = variables_pytree._nb_variables_pre_postprocessing
        connectivity = variables_pytree.connectivity  # (n_cells_total, nb_basis)

        # rhs_global[conn[K,i], v] += rhs_locals[K, i, v]
        rhs_global = scimba.at(scimba.xp.zeros((n_nodes, out_dim)))[
            connectivity.ravel()
        ].add(rhs_locals.reshape(-1, out_dim))
        return VariablesFE._solve_assembled(
            variables_pytree, mass_locals, rhs_global, rule
        )

    @staticmethod
    def _solve_assembled(
        variables_pytree: Any,
        mass_locals: scimba.xp.ndarray,
        rhs_global: scimba.xp.ndarray,
        rule: str,
    ) -> scimba.xp.ndarray:
        """Solve the mass of the rule against an assembled right-hand side."""
        n_nodes = variables_pytree.n_nodes_total
        connectivity = variables_pytree.connectivity
        if rule in LUMPING_RULES:
            diagonal = lumped_diagonal(mass_locals, connectivity, n_nodes, rule)
            return rhs_global / diagonal[:, None]

        # `_test_basis` is None exactly in the Galerkin case (see `__init__`).
        return solve_consistent(
            mass_locals,
            connectivity,
            n_nodes,
            rhs_global,
            symmetric=variables_pytree._test_basis is None,
        )

    def shifted_projector(
        self, phi: Callable, u: Callable | None = None, rule: Any = None
    ) -> scimba.xp.ndarray:
        """Project ``u(phi(x)) J(x)``, ``phi`` a map that sends the points anywhere.

        Same mechanism as ``VariablesDG.shifted_projector`` and the same mass
        rules as :meth:`projector`: ``phi`` is applied once on the WHOLE
        batch of quadrature points (a non-local foot is allowed), ``u`` is
        read at the mapped points (this object's ``evaluate`` by default,
        which locates the cells), and the values are assembled as a table by
        :meth:`_local_mass_and_rhs` (``values``). Keeping the mapped points in
        the domain is ``phi``'s business. ``phi`` may return ``(mapped,
        jacobian)``, the factor ``J(x)`` at the unshifted points
        (``VariablesDG.shifted_projector``).

        Args:
            phi: ``(n_points, dim) -> (n_points, dim)``, the map, or ``->
                (mapped, jacobian)``.
            u: ``(n_points, dim) -> (n_points, out_dim)``, read at the mapped
                points; this object (its current ``dofsl``) when None.
            rule: another reference rule for the right-hand side only (as
                ``VariablesDG.shifted_projector``); the mass keeps the rule of
                :meth:`projector`.

        Returns:
            The projected expansion, ``(n_nodes_total, out_dim)``.
        """
        from scimba_jax.linear_approximation.variables.samples import (
            reference_rule,
            rule_points,
            shifted_values,
        )

        mass_rule = getattr(self, "mass", "cg")
        ref_rule = VariablesFE._lobatto_rule(self) if mass_rule == "lobatto" else None
        rhs_rule = reference_rule(rule)
        x_all = rule_points(self.mesh, ref_rule if rhs_rule is None else rhs_rule)
        n_cells, n_quad = x_all.shape[:2]
        values = shifted_values(
            phi, self.evaluate if u is None else u, x_all.reshape(n_cells * n_quad, -1)
        )
        values = values.reshape(n_cells, n_quad, -1)
        if rhs_rule is None:
            mass_locals, rhs_locals = VariablesFE._local_mass_and_rhs(
                self, None, ref_rule, values
            )
        else:
            _, rhs_locals = VariablesFE._local_mass_and_rhs(
                self, None, rhs_rule, values
            )
            mass_locals, _ = VariablesFE._local_mass_and_rhs(
                self, lambda x: scimba.xp.zeros((x.shape[0], 1)), ref_rule
            )
        return VariablesFE._dofs_from_local_mass_and_rhs(
            self, mass_locals, rhs_locals, mass_rule
        )

    def sample_projector(
        self,
        points: scimba.xp.ndarray,
        values: scimba.xp.ndarray,
        weights: scimba.xp.ndarray | None = None,
        mass: str = "space",
        regularisation: float = 0.0,
    ) -> scimba.xp.ndarray:
        """Project the measure ``sum_p w_p g_p delta_{z_p}``: scattered samples.

        The right-hand side ``b_i = sum_p w_p g_p test_i(z_p)`` (the points
        located once, each row added to its cell's global DOFs), solved by:

        - ``mass="space"``: the mass of :meth:`projector` (the same rule:
          consistent or lumped). With ``w_p g_p`` a quadrature of ``g``
          (particles carrying a value and a volume), a Monte-Carlo or
          particle quadrature of the L2 projection of ``g``;
        - ``mass="samples"``: the mass of the SAME samples, ``sum_p w_p
          test_i(z_p) trial_j(z_p)``, assembled from per-cell blocks and
          solved by the consistent route (never lumped: a lumping would lose
          the point of it). The discrete weighted least squares: an element
          of the space is reproduced exactly (``M_s^-1 M_s = I``); long
          repeated remaps of a general field are not guaranteed stable. A DOF
          whose support holds no sample has a zero row: refused on concrete
          points; a mass singular for
          the position of its samples is not detected (the Krylov solve then
          stalls). ``regularisation > 0`` solves ``M_s + eps M`` instead.

        Args:
            points: ``(n, dim)``, the sample points.
            values: ``(n, k)``, the values ``g_p``.
            weights: ``(n,)`` or ``(n, 1)``, the weights ``w_p``; ones if None.
            mass: ``"space"`` or ``"samples"``.
            regularisation: ``eps`` of ``M_s + eps M`` (``mass="samples"``).

        Returns:
            The projected expansion, ``(n_nodes_total, k)``.

        Raises:
            ValueError: for an unknown ``mass``, or a singular sample mass
                (concrete points, no regularisation).
        """
        from scimba_jax.linear_approximation.variables.samples import (
            check_sample_mass,
            located_test_trial_values,
            located_test_values,
            sample_masses,
            weighted_values,
        )

        if mass not in ("space", "samples"):
            raise ValueError(f"mass must be 'space' or 'samples', got {mass!r}")
        rule = getattr(self, "mass", "cg")
        ref_rule = VariablesFE._lobatto_rule(self) if rule == "lobatto" else None
        if mass == "space":
            cells, test = located_test_values(self, points)
        else:
            cells, test, trial = located_test_trial_values(self, points)
        gw = weighted_values(values, weights)
        k = gw.shape[1]
        rows = scimba.xp.einsum("pk,pi->pik", gw, test[:, :, 0])
        rhs = scimba.at(scimba.xp.zeros((self.n_nodes_total, k), dtype=gw.dtype))[
            self.connectivity[cells].reshape(-1)
        ].add(rows.reshape(-1, k))
        if mass == "space" or regularisation > 0.0:
            space_mass, _ = VariablesFE._local_mass_and_rhs(
                self, lambda x: scimba.xp.zeros((x.shape[0], 1)), ref_rule
            )
        if mass == "space":
            return VariablesFE._solve_assembled(self, space_mass, rhs, rule)
        n_cells = self.mesh.n_cells_total
        mass_locals = scimba.ops.segment_sum(
            sample_masses(test, trial, weights)[:, 0], cells, n_cells
        )
        per_cell = scimba.ops.segment_sum(scimba.xp.ones_like(cells), cells, n_cells)
        support = scimba.at(scimba.xp.zeros((self.n_nodes_total,), per_cell.dtype))[
            self.connectivity.reshape(-1)
        ].add(scimba.xp.repeat(per_cell, self.connectivity.shape[1]))
        check_sample_mass(support, 1, "DOF", regularisation)
        if regularisation > 0.0:
            mass_locals = mass_locals + regularisation * space_mass
        return VariablesFE._solve_assembled(self, mass_locals, rhs, "cg")

    @staticmethod
    def _projector_with_local_postprocessing_pure(
        variables_pytree: Any, f: Callable
    ) -> scimba.xp.ndarray:
        """Projector with local post-processing: ``PP(u_h) ≈ f`` in L2."""
        from scimba_jax.linear_approximation.solvers.krylov import linear_solve

        mesh = variables_pytree.mesh
        n_nodes = variables_pytree.n_nodes_total
        out_dim = variables_pytree._nb_variables_pre_postprocessing
        connectivity = variables_pytree.connectivity  # (n_cells_total, nb_basis)
        n_iter = variables_pytree.n_iter
        tol = 1e-10
        # Tikhonov term: a saturated operator leaves the systems singular.
        regularisation = 1e-6
        cells = scimba.xp.arange(mesh.n_cells_total)

        def target_at(idx):
            _, x = mesh._local_weights_points(idx)
            return scimba.xp.broadcast_to(f(x), (x.shape[0], out_dim))

        # An input of the solve, so a parametrised target is differentiated.
        targets = scimba.vmap(target_at)(cells)  # (n_cells, n_q, out_dim)

        def local_rows(theta_loc, vp, idx, f_vals):
            w, x = vp.mesh._local_weights_points(idx)
            b_test = vp.test_basis(idx, x)  # (n_quad, nb_basis, out_dim)
            # The trial basis is evaluated inside _apply_op.
            u_post = scimba.vmap(
                lambda pt: VariablesFE._apply_op(vp, theta_loc, idx, pt)
            )(x)
            return scimba.xp.einsum("q,qv,qi->iv", w, u_post - f_vals, b_test[:, :, 0])

        def scatter(local):  # (n_cells, nb_basis, out_dim) -> flat
            return (
                scimba.at(scimba.xp.zeros((n_nodes, out_dim)))[connectivity.ravel()]
                .add(local.reshape(-1, out_dim))
                .ravel()
            )

        def residual(theta_flat, vp, f_all):
            theta = theta_flat.reshape(n_nodes, out_dim)
            local = scimba.vmap(
                lambda i, fv: local_rows(theta[connectivity[i]], vp, i, fv)
            )(cells, f_all)
            return scatter(local)

        def element_jacobians(theta_flat, vp, f_all):
            theta = theta_flat.reshape(n_nodes, out_dim)
            # (n_cells, nb_basis, out_dim, nb_basis, out_dim) = d res[i,v]/d theta[j,w]
            return scimba.vmap(
                lambda i, fv: scimba.jacrev(local_rows)(
                    theta[connectivity[i]], vp, i, fv
                )
            )(cells, f_all)

        n_dofs = n_nodes * out_dim
        nb_basis = connectivity.shape[1]
        # Global index of every (cell, local function, component).
        rows = (connectivity[:, :, None] * out_dim + scimba.xp.arange(out_dim)).reshape(
            mesh.n_cells_total, nb_basis * out_dim
        )

        def solve(blocks, rhs, transpose=False):
            # Matrix-free least squares on the cell blocks (bounded memory, root
            # CLAUDE.md rule 6); a Krylov solve fails here (variables NOTES).
            flat = blocks.reshape(mesh.n_cells_total, nb_basis * out_dim, -1)
            if transpose:
                flat = scimba.xp.swapaxes(flat, 1, 2)

            def product(table):
                def apply(x):
                    local = scimba.xp.einsum("cij,cj->ci", table, x[rows])
                    out = scimba.at(scimba.xp.zeros((n_dofs,), local.dtype))[rows]
                    return out.add(local) + regularisation * x

                return apply

            tol = 1e-14 * scimba.xp.maximum(scimba.xp.linalg.norm(rhs), 1e-300)
            return linear_solve(
                "cgls",
                product(flat),
                rhs,
                tol,
                None,
                _PP_CGLS_ITERATIONS * n_dofs,
                rmatvec=product(scimba.xp.swapaxes(flat, 1, 2)),
            )[0]

        @scimba.custom_vjp
        def newton(theta0, vp, f_all):
            def keep_going(state):
                step, _, norm = state
                return (step < n_iter) & (norm > tol)

            def body(state):
                step, theta_flat, _ = state
                r = residual(theta_flat, vp, f_all)
                norm = scimba.xp.linalg.norm(r)
                delta = solve(element_jacobians(theta_flat, vp, f_all), r)
                theta_flat = scimba.xp.where(norm > tol, theta_flat - delta, theta_flat)
                return step + 1, theta_flat, norm

            _, theta_flat, _ = scimba.lax.while_loop(
                keep_going, body, (0, theta0, scimba.xp.inf)
            )
            return theta_flat

        def newton_fwd(theta0, vp, f_all):
            theta_star = newton(theta0, vp, f_all)
            return theta_star, (theta_star, vp, f_all)

        def newton_bwd(saved, g):
            # From F(theta*, p) = 0: the cotangent of p is -F_p^T J^-T g.
            theta_star, vp, f_all = saved
            blocks = element_jacobians(theta_star, vp, f_all)
            lam = solve(blocks, -g, transpose=True)
            _, pullback = scimba.vjp(
                lambda p, fa: residual(theta_star, p, fa), vp, f_all
            )
            g_vp, g_f = pullback(lam)
            # The fitted DOFs do not depend on the Newton starting point.
            return scimba.xp.zeros_like(theta_star), g_vp, g_f

        newton.defvjp(newton_fwd, newton_bwd)

        # Non-zero init: avoids a singular Jacobian for PP with PP'(0)=0 (e.g. w^2)
        theta_flat = newton(
            0.1 * scimba.xp.ones(n_nodes * out_dim), variables_pytree, targets
        )
        return theta_flat.reshape(n_nodes, out_dim)


# ── Tensor spaces (section x factor): factor by factor ───────────────────────


def _factorised_tensor(variables: Any) -> bool:
    """A Galerkin tensor space whose cell tables factor (``tensor_assembly``)."""
    from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly

    return variables._test_basis is None and tensor_assembly.applies_to_space(variables)


def _factor_tables(variables: Any) -> tuple:
    """Weights and values of both factors on all their cells."""
    from scimba_jax.linear_approximation.galerkin.fem.tensor_assembly import (
        factor_tables,
    )

    basis = variables.trial_basis

    def tables(factor):
        cells = scimba.xp.arange(factor.mesh.n_cells_total)
        w, x, phi, _ = scimba.vmap(lambda c: factor_tables(factor, c))(cells)
        return w, x, phi

    return tables(basis.basis_a), tables(basis.basis_b)


def _tensor_projection(variables: Any, f: Callable) -> scimba.xp.ndarray:
    """The L2 projection on a tensor space, ``(M_a (x) M_b) u = b``."""
    basis = variables.trial_basis
    (w_a, x_a, phi_a), (w_b, x_b, phi_b) = _factor_tables(variables)
    nb_b = int(basis.basis_b.nb_basis)
    n_cb = int(w_b.shape[0])

    def cell_rhs(cell):
        k_a, k_b = basis._split_cell(cell)
        n_qa, n_qb = w_a.shape[1], w_b.shape[1]
        points = scimba.xp.concatenate(
            [
                scimba.xp.broadcast_to(
                    x_a[k_a][:, None, :], (n_qa, n_qb, x_a.shape[-1])
                ),
                scimba.xp.broadcast_to(
                    x_b[k_b][None, :, :], (n_qa, n_qb, x_b.shape[-1])
                ),
            ],
            axis=-1,
        ).reshape(n_qa * n_qb, -1)
        values = f(points).reshape(n_qa, n_qb)
        weighted = values * (w_a[k_a][:, None] * w_b[k_b][None, :])
        return (phi_a[k_a].T @ weighted @ phi_b[k_b]).reshape(-1)

    rows = scimba.vmap(cell_rhs)(scimba.xp.arange(variables.mesh.n_cells_total))
    n_dofs = int(variables.dofsl.shape[0])
    rhs = scimba.at(scimba.xp.zeros(n_dofs))[variables.connectivity.ravel()].add(
        rows.reshape(-1)
    )
    # DOF (k * n_cb + c_b) * nb_b + j: rows are the section's DOFs
    section = variables._dof_map._section_variables()
    mass_a = scimba.xp.einsum("cq,cqi,cqj->cij", w_a, phi_a, phi_a)
    n_a = int(section.n_nodes_total)
    x = solve_consistent(
        mass_a, section.connectivity, n_a, rhs.reshape(n_a, -1), symmetric=True
    )
    mass_b = scimba.xp.einsum("cq,cqi,cqj->cij", w_b, phi_b, phi_b)
    factor_of = getattr(variables._dof_map, "_factor_variables", None)
    if factor_of is not None:
        # both factors glued (GluedTensorDofMap, DOF g_a * N_b + g_b): the
        # factor's mass is assembled and solved on its own numbering too
        factor = factor_of()
        n_b = int(factor.n_nodes_total)
        x = solve_consistent(
            mass_b, factor.connectivity, n_b, x.reshape(n_a, n_b).T, symmetric=True
        )
        return x.T.reshape(n_dofs, 1)
    # the second factor's functions are not glued: one block per cell
    x = scimba.xp.einsum(
        "cij,kcj->kci", scimba.xp.linalg.inv(mass_b), x.reshape(-1, n_cb, nb_b)
    )
    return x.reshape(n_dofs, 1)


def _tensor_evaluate_quad(variables: Any) -> scimba.xp.ndarray:
    """The field at every cell's quadrature points, ``phi_a theta phi_b^T``."""
    basis = variables.trial_basis
    (_, _, phi_a), (_, _, phi_b) = _factor_tables(variables)
    nb_a, nb_b = int(basis.basis_a.nb_basis), int(basis.basis_b.nb_basis)

    def cell_values(cell):
        k_a, k_b = basis._split_cell(cell)
        theta = variables.dofsl[variables.connectivity[cell]][:, 0].reshape(nb_a, nb_b)
        return (phi_a[k_a] @ theta @ phi_b[k_b].T).reshape(-1, 1)

    return scimba.vmap(cell_values)(scimba.xp.arange(variables.mesh.n_cells_total))
