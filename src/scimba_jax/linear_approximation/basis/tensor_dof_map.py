"""The DOF table of a tensor basis: the section's gluing times the factor's modes."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.dof_map import (
    DofMap,
    DofTable,
    LagrangeDofMap,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


class _ProjectedDatum(ScimbaPytree):
    """``x -> sum_q c_q g(x, z_q)``: a datum projected on one factor function.

    A pytree whose method is stable (``value``), the owner of a bound datum
    (``Dirichlet.value``) and the weights children: the section's cached
    datum trace (``hermite_bezier._cached_datum``) serves every mode.

    Args:
        owner: The datum's owner when it is a bound method, else ``None``.
        func: The datum's function (unbound when ``owner`` is given).
        points: ``(n_q, dim_b)`` the factor's quadrature points.
        coefficients: ``(n_q,)`` the projection weights.
    """

    def __init__(self, owner: Any, func: Any, points: Any, coefficients: Any):
        self.owner = owner
        self.func = func
        self.points = points
        self.coefficients = coefficients

    def value(self, x: Any) -> Any:
        """The projected datum at a section point.

        Args:
            x: ``(dim_a,)``.

        Returns:
            ``(out_dim,)``.
        """

        def at(z):
            point = scimba.xp.concatenate([x, z])
            if self.owner is None:
                return self.func(point)
            return self.func(self.owner, point)

        values = scimba.vmap(at)(self.points)  # (n_q, out_dim)
        return scimba.xp.einsum("q,qa->a", self.coefficients, values)


class TensorDofMap(DofMap):
    """DOFs of ``TensorBasis(basis_a, basis_b)``: section DOFs times factor functions.

    The first factor (the section) is glued by its own map; the second factor's
    functions are global to each of its cells (Fourier modes over one cell
    spanning the period), so they are not glued: DOF ``(k, c_b, j)`` is the
    section DOF ``k``, the second factor's cell ``c_b`` and its function
    ``j``, numbered ``(k * n_cells_b + c_b) * nb_b + j``.

    Boundaries are the section's: ``boundary_dofs(name)`` is the section's
    boundary DOFs with every function of the second factor. Their positions
    are the section nodes with the second factor's coordinates at zero. A
    modal DOF has no point value: :meth:`dirichlet_values` writes the
    datum's L2 projection on the second factor's functions (on each of its
    cells, by its quadrature), through the section's own linear forms (point
    values, or derivatives for a Hermite-Bezier section).

    Use ``tensor_dof_map(section_map)`` for a section glued by another map than
    ``LagrangeDofMap`` (an unstructured section).

    Args:
        basis: A ``TensorBasis``.
    """

    #: How the section is glued.
    section_map: type[DofMap] = LagrangeDofMap

    def build(self) -> DofTable:
        """The product table.

        Returns:
            The global DOF table.
        """
        basis_a, basis_b = self.basis.basis_a, self.basis.basis_b
        table_a = self.section_map(basis_a).build()
        n_cells_b = _cell_count(basis_b.mesh)
        nb_b = int(basis_b.nb_basis)
        conn_a = np.asarray(table_a.connectivity)  # (n_cells_a, nb_a)
        n_cells_a = conn_a.shape[0]
        c_a = np.repeat(np.arange(n_cells_a), n_cells_b)
        c_b = np.tile(np.arange(n_cells_b), n_cells_a)
        j = np.arange(nb_b)
        connectivity = (
            (conn_a[c_a][:, :, None] * n_cells_b + c_b[:, None, None]) * nb_b
            + j[None, None, :]
        ).reshape(n_cells_a * n_cells_b, -1)
        return DofTable(
            connectivity=connectivity,
            signs=None,
            n_dofs_total=int(table_a.n_dofs_total) * n_cells_b * nb_b,
            n_coeff_per_dof=self.basis.out_dim,
        )

    def _section_variables(self) -> Any:
        """Variables on the section, glued by ``section_map`` (for its boundary)."""
        cached = self.__dict__.get("_section_variables_cache")
        if cached is None:
            from scimba_jax.linear_approximation.variables.variables_fe import (
                VariablesFE,
            )

            cached = VariablesFE(
                basis=self.basis.basis_a, nb_variables=1, dof_map=self.section_map
            )
            self.__dict__["_section_variables_cache"] = cached
        return cached

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """The section's boundary DOFs, with every function of the second factor.

        Args:
            name: A boundary name of the section (``"boundary"`` for all).

        Returns:
            Global DOF indices.
        """
        section = np.asarray(self._section_variables().boundary_dofs(name))
        n_cells_b = _cell_count(self.basis.basis_b.mesh)
        nb_b = int(self.basis.basis_b.nb_basis)
        per_node = np.arange(n_cells_b * nb_b)
        return (section[:, None] * n_cells_b * nb_b + per_node[None, :]).reshape(-1)

    def dirichlet_values(self, value_fn: Any, positions: Any, indices: Any) -> Any:
        """The datum's projection on the second factor, read by the section's forms.

        DOF ``(k, c_b, j)`` gets ``L_k[g_j]``, ``g_j(x) = sum_q w_q psi_j(z_q)
        g(x, z_q) / sum_q w_q psi_j(z_q)^2``: the projection of the datum on
        the factor's function ``psi_j`` over its cell ``c_b`` (exact for
        Fourier modes, whose mass is diagonal on the uniform rule), read by
        the section's linear form ``L_k`` (its own ``dirichlet_values``, a
        Hermite-Bezier section's derivatives, or the point value). ``g_j`` is
        a pytree with a stable method, so a cached trace of the datum serves
        every mode and patch.

        Args:
            value_fn: The datum ``g``, a function of one point.
            positions: ``(n_bnd, dim)`` (:meth:`boundary_dof_positions`),
                possibly traced.
            indices: The constrained DOFs (numpy).

        Returns:
            ``(n_bnd, out_dim)``.
        """
        from scimba_jax.linear_approximation.basis.general_bases import basis_values

        basis_b = self.basis.basis_b
        mesh_b = basis_b.mesh
        n_cells_b = _cell_count(mesh_b)
        nb_b = int(basis_b.nb_basis)
        per_node = n_cells_b * nb_b
        idx = np.asarray(indices, dtype=np.int64)
        nodes, cell_b, j = idx // per_node, (idx % per_node) // nb_b, idx % nb_b
        dim_a = int(self.basis.basis_a.mesh.dim)
        section = self._section_variables()
        section_positions = positions[:, :dim_a]
        owner = getattr(value_fn, "__self__", None)
        func = value_fn.__func__ if owner is not None else value_fn
        out = scimba.xp.zeros((idx.size, int(self.basis.out_dim)))
        for c in range(n_cells_b):
            weights, points = mesh_b._local_weights_points(c)
            psi = scimba.vmap(
                lambda z, _c=c: basis_values(basis_b, _c, z, None)[0, :, 0]
            )(points)  # (n_q, nb_b)
            norms = scimba.xp.einsum("q,qj,qj->j", weights, psi, psi)
            for mode in range(nb_b):
                rows = np.flatnonzero((cell_b == c) & (j == mode))
                if rows.size == 0:
                    continue
                datum = _ProjectedDatum(
                    owner, func, points, weights * psi[:, mode] / norms[mode]
                )
                values = section.dirichlet_values(
                    datum.value, section_positions[rows], indices=nodes[rows]
                )
                out = scimba.at(out)[rows].set(values)
        return out

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """The section node of each DOF, the second factor's coordinates at zero.

        The datum is projected on the second factor by :meth:`dirichlet_values`.

        Args:
            bnd_indices: Global DOFs from :meth:`boundary_dofs`.

        Returns:
            Positions, ``(n_bnd, dim_a + dim_b)``.
        """
        per_node = _cell_count(self.basis.basis_b.mesh) * int(
            self.basis.basis_b.nb_basis
        )
        nodes = np.asarray(bnd_indices) // per_node
        section = np.asarray(self._section_variables().boundary_dof_positions(nodes))
        zeros = np.zeros((section.shape[0], int(self.basis.basis_b.mesh.dim)))
        return np.concatenate([section, zeros], axis=1)


@functools.lru_cache(maxsize=None)
def tensor_dof_map(section_map: type[DofMap] = LagrangeDofMap) -> type[DofMap]:
    """``TensorDofMap`` gluing the section with ``section_map`` (one class per map).

    Args:
        section_map: The section's DOF map class.

    Returns:
        A ``TensorDofMap`` subclass, to pass as ``VariablesFE(dof_map=...)``.
    """
    if section_map is LagrangeDofMap:
        return TensorDofMap
    return type(
        f"TensorDofMap[{section_map.__name__}]",
        (TensorDofMap,),
        {"section_map": section_map},
    )


class GluedTensorDofMap(DofMap):
    """DOFs of ``TensorBasis(basis_a, basis_b)`` with BOTH factors glued.

    Global DOF ``g_a * N_b + g_b``, ``g_a`` the section's DOF (glued by
    ``section_map``), ``g_b`` the factor's (glued by ``factor_map``): the
    tensor product of two continuous spaces, e.g. a 3D Hermite-Bezier space
    as a 2D one times a 1D one, which the sum-factorised assembly
    (``galerkin/fem/tensor_assembly.py``) reads factor by factor. A DOF is
    the product of the factors' linear forms: on a side of the section it is
    constrained when its section form is, on a side of the factor when its
    factor form is. Its datum is the derivative ``d^(q_a, q_b) g`` at the
    product of the factors' positions (``q = 0`` for a nodal factor).

    Use ``glued_tensor_dof_map(section_map, factor_map)``.

    Args:
        basis: A ``TensorBasis``.
    """

    #: How each factor is glued.
    section_map: type[DofMap] = LagrangeDofMap
    factor_map: type[DofMap] = LagrangeDofMap

    def _factor_spaces(self) -> tuple:
        """Variables on each factor, glued by its map (numbering, boundaries)."""
        cached = self.__dict__.get("_factor_spaces_cache")
        if cached is None:
            from scimba_jax.linear_approximation.variables.variables_fe import (
                VariablesFE,
            )

            cached = (
                VariablesFE(
                    basis=self.basis.basis_a, nb_variables=1, dof_map=self.section_map
                ),
                VariablesFE(
                    basis=self.basis.basis_b, nb_variables=1, dof_map=self.factor_map
                ),
            )
            self.__dict__["_factor_spaces_cache"] = cached
        return cached

    def _section_variables(self) -> Any:
        """The section's space (what ``FactorTransfer`` reads)."""
        return self._factor_spaces()[0]

    def _factor_variables(self) -> Any:
        """The second factor's space."""
        return self._factor_spaces()[1]

    @property
    def _n_b(self) -> int:
        return int(self._factor_spaces()[1].n_nodes_total)

    def build(self) -> DofTable:
        """The product table.

        Returns:
            The global DOF table.
        """
        space_a, space_b = self._factor_spaces()
        conn_a = np.asarray(space_a._connectivity_static.array)
        conn_b = np.asarray(space_b._connectivity_static.array)
        n_b = int(space_b.n_nodes_total)
        connectivity = (
            conn_a[:, None, :, None] * n_b + conn_b[None, :, None, :]
        ).reshape(conn_a.shape[0] * conn_b.shape[0], -1)
        return DofTable(
            connectivity=connectivity,
            signs=None,
            n_dofs_total=int(space_a.n_nodes_total) * n_b,
            n_coeff_per_dof=self.basis.out_dim,
        )

    def boundary_dofs(self, name: str = "boundary") -> np.ndarray:
        """Section-side DOFs times every factor DOF, and the converse.

        Args:
            name: ``"boundary"``/``"all"``, or a side of the product (axes of
                the section first).

        Returns:
            Sorted global DOF indices.
        """
        from scimba_jax.linear_approximation.meshes.mesh import side_name, side_to_axis

        space_a, space_b = self._factor_spaces()
        n_a, n_b = int(space_a.n_nodes_total), int(space_b.n_nodes_total)
        all_a, all_b = np.arange(n_a), np.arange(n_b)

        def product(rows, cols):
            return (np.asarray(rows)[:, None] * n_b + np.asarray(cols)[None, :]).ravel()

        if name in ("boundary", "all"):
            parts = [
                product(space_a.boundary_dofs("boundary"), all_b),
                product(all_a, space_b.boundary_dofs("boundary")),
            ]
            return np.unique(np.concatenate(parts))
        axis, is_max = side_to_axis(name)
        dim_a = int(self.basis.basis_a.mesh.dim)
        if axis < dim_a:
            return np.unique(
                product(space_a.boundary_dofs(side_name(axis, is_max)), all_b)
            )
        return np.unique(
            product(all_a, space_b.boundary_dofs(side_name(axis - dim_a, is_max)))
        )

    def boundary_dof_positions(self, bnd_indices: np.ndarray) -> np.ndarray:
        """The product of the factors' positions of each DOF.

        Args:
            bnd_indices: Global DOFs.

        Returns:
            Positions, ``(n, dim_a + dim_b)``.
        """
        space_a, space_b = self._factor_spaces()
        idx = np.asarray(bnd_indices, dtype=np.int64)
        return np.concatenate(
            [
                np.asarray(space_a.boundary_dof_positions(idx // self._n_b)),
                np.asarray(space_b.boundary_dof_positions(idx % self._n_b)),
            ],
            axis=1,
        )

    def multi_indices(self, dofs: Any) -> np.ndarray:
        """Derivative orders of each DOF: the section's, then the factor's.

        Args:
            dofs: Global DOF indices.

        Returns:
            ``(len(dofs), dim_a + dim_b)``; zeros on a nodal factor.
        """
        idx = np.asarray(dofs, dtype=np.int64)
        parts = []
        for space, local in zip(
            self._factor_spaces(), (idx // self._n_b, idx % self._n_b)
        ):
            dof_map = space._dof_map
            if hasattr(dof_map, "multi_indices"):
                parts.append(dof_map.multi_indices(local))
            else:
                parts.append(
                    np.zeros((len(local), int(space.mesh.dim)), dtype=np.int64)
                )
        return np.concatenate(parts, axis=1)

    def _slots_and_orders(self, dofs: Any) -> tuple:
        """Flat derivative slot of each DOF over both factors, and the orders."""
        idx = np.asarray(dofs)
        slots, orders = 0, ()
        for space, local in zip(
            self._factor_spaces(), (idx // self._n_b, idx % self._n_b)
        ):
            dof_map = space._dof_map
            axis_orders = getattr(
                dof_map, "derivative_orders", (0,) * int(space.mesh.dim)
            )
            width = 1
            for o in axis_orders:
                width *= int(o) + 1
            local_slots = (
                dof_map.derivative_slots(local)
                if hasattr(dof_map, "derivative_slots")
                else 0 * local
            )
            slots = slots * width + local_slots
            orders = orders + tuple(axis_orders)
        return slots, orders

    def dirichlet_values(self, value_fn: Any, positions: Any, indices: Any) -> Any:
        """``d^(q_a, q_b) g`` at each constrained DOF's position.

        Args:
            value_fn: The datum ``g``, a function of one point.
            positions: ``(n_bnd, dim)``, possibly traced.
            indices: The constrained DOFs (numpy).

        Returns:
            ``(n_bnd, out_dim)``.
        """
        from scimba_jax.linear_approximation.basis.hermite_bezier import (
            _derivatives_at,
        )

        slots, orders = self._slots_and_orders(indices)
        return _derivatives_at(value_fn, positions, slots, orders, self.basis.out_dim)


@functools.lru_cache(maxsize=None)
def glued_tensor_dof_map(
    section_map: type[DofMap] = LagrangeDofMap,
    factor_map: type[DofMap] = LagrangeDofMap,
) -> type[DofMap]:
    """``GluedTensorDofMap`` with these factor maps (one class per pair).

    Args:
        section_map: The first factor's DOF map class.
        factor_map: The second factor's.

    Returns:
        A ``GluedTensorDofMap`` subclass, to pass as ``VariablesFE(dof_map=...)``.
    """
    return type(
        f"GluedTensorDofMap[{section_map.__name__}, {factor_map.__name__}]",
        (GluedTensorDofMap,),
        {"section_map": section_map, "factor_map": factor_map},
    )


def _cell_count(mesh: Any) -> int:
    """All the cells of a mesh, structured (``prod(n_cells)``) or not."""
    return int(np.prod(np.atleast_1d(mesh.n_cells)))
