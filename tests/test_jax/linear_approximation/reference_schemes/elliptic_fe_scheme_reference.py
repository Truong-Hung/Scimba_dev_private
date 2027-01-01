"""Reference (per-(cell, test j)) assembly for the CG-FEM scheme.

EllipticFEschemeReference is the historical assembly kept for reference and
regression checks. The default EllipticFEschemeMonoSpace now uses the faster
cell-batched assembly (jacfwd over a test-coefficient field); this class
overrides it back with one local term per (cell, test function j) — the u
side re-evaluated nb_basis times per cell. Values are identical to machine
precision (see tests/.../test_solve_laplacian_fem.py).
"""

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (
    EllipticFEschemeMonoSpace,
    _lift_dirichlet,
)


class EllipticFEschemeReference(EllipticFEschemeMonoSpace):
    """CG-FEM scheme with the historical per-(cell, j) assembly."""

    #: It replaces the whole assembly: the fast volume engine would be
    #: prepared for nothing.
    DEFAULT_ASSEMBLY = "general"

    #: The historical assembly predates the nonlocal boundary operators.
    SUPPORTS_NONLOCAL_BOUNDARY = False

    @staticmethod
    def _assembly_scheme_pure(scheme_pytree, dofsl):
        mesh = scheme_pytree.variables.mesh
        n_basis = scheme_pytree.order
        connectivity = scheme_pytree.variables.connectivity
        n_nodes = scheme_pytree.variables.n_nodes_total
        out_dim = scheme_pytree.out_dim

        # vmap over all (cell, local_basis) pairs
        g_vol = scimba.xp.arange(mesh.n_cells_total * n_basis)
        b_all, l_all = scimba.vmap(
            lambda g: EllipticFEschemeMonoSpace._assembly_local_volume_terms_pure(
                scheme_pytree, _lift_dirichlet(scheme_pytree, dofsl), g
            )
        )(g_vol)

        cell_indices = g_vol // n_basis
        local_indices = g_vol % n_basis
        global_node_indices = connectivity[cell_indices, local_indices]

        res = scimba.xp.zeros((n_nodes, out_dim))
        res = scimba.at(res)[global_node_indices].add(b_all - l_all)

        for _constraint in scheme_pytree.pde.dirichlet_conditions():
            bnd_indices = scheme_pytree._boundary_node_indices
            bnd_positions = scheme_pytree._boundary_node_positions
            bnd_vals = scimba.vmap(_constraint.value)(bnd_positions)
            res = scimba.at(res)[bnd_indices].set(dofsl[bnd_indices] - bnd_vals)

        return scimba.xp.reshape(res, (-1,))

    @staticmethod
    def _jacobian_scheme(scheme_pytree, dofsl):
        var = scheme_pytree.variables
        mesh = var.mesh
        n_basis = scheme_pytree.order
        out_dim = scheme_pytree.out_dim
        n_nodes = var.n_nodes_total
        n_dof = n_nodes * out_dim

        def vol_term(d, g):
            # Lift inside the differentiated function: the constrained
            # columns then vanish on their own, keeping J symmetric.
            b, lin = EllipticFEschemeMonoSpace._assembly_local_volume_terms_pure(
                scheme_pytree, _lift_dirichlet(scheme_pytree, d), g
            )
            return b - lin

        g_vol = scimba.xp.arange(mesh.n_cells_total * n_basis)
        jac_vol = scimba.vmap(lambda g: scimba.jacrev(vol_term)(dofsl, g))(g_vol)

        node_idx = var.connectivity[g_vol // n_basis, g_vol % n_basis]
        J = scimba.xp.zeros((n_nodes, out_dim, n_nodes, out_dim))
        J = scimba.at(J)[node_idx].add(jac_vol)

        for _constraint in scheme_pytree.pde.dirichlet_conditions():
            bnd = scimba.xp.asarray(scheme_pytree._boundary_node_indices)
            v_idx = scimba.xp.arange(out_dim)
            rows = scimba.xp.zeros((bnd.shape[0], out_dim, n_nodes, out_dim))
            rows = scimba.at(rows)[
                scimba.xp.arange(bnd.shape[0])[:, None],
                v_idx[None, :],
                bnd[:, None],
                v_idx[None, :],
            ].set(1.0)
            J = scimba.at(J)[bnd].set(rows)

        return J.reshape(n_dof, n_dof)

    @staticmethod
    def _jacobian_vector_product(scheme_pytree, dofsl, v):
        var = scheme_pytree.variables
        mesh = var.mesh
        n_basis = scheme_pytree.order
        out_dim = scheme_pytree.out_dim
        n_nodes = var.n_nodes_total
        v_shaped = v.reshape(dofsl.shape)

        def vol_term(d, g):
            # Lift inside the differentiated function: the constrained
            # columns then vanish on their own, keeping J symmetric.
            b, lin = EllipticFEschemeMonoSpace._assembly_local_volume_terms_pure(
                scheme_pytree, _lift_dirichlet(scheme_pytree, d), g
            )
            return b - lin

        g_vol = scimba.xp.arange(mesh.n_cells_total * n_basis)
        jvp_vol = scimba.vmap(
            lambda g: scimba.jvp(lambda d: vol_term(d, g), (dofsl,), (v_shaped,))[1]
        )(g_vol)

        node_idx = var.connectivity[g_vol // n_basis, g_vol % n_basis]
        jv = scimba.xp.zeros((n_nodes, out_dim))
        jv = scimba.at(jv)[node_idx].add(jvp_vol)

        for _constraint in scheme_pytree.pde.dirichlet_conditions():
            bnd = scimba.xp.asarray(scheme_pytree._boundary_node_indices)
            jv = scimba.at(jv)[bnd].set(v_shaped[bnd])

        return jv.reshape(-1)
