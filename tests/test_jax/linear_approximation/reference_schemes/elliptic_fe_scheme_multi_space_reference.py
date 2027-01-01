"""Reference (per-(cell, test j)) assembly for the multi-space CG-FEM scheme.

EllipticFEschemeMultipleSpacesReference is the historical assembly kept for
reference and regression checks. The default EllipticFEscheme
now uses the faster cell-batched assembly (jacfwd over a test-coefficient
field); this class overrides it back with one local term per (equation, cell,
test j). Values are identical to machine precision (see
tests/.../test_multi_space_fem.py).
"""

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    EllipticFEscheme,
    _lift_dirichlet,
)


class EllipticFEschemeMultipleSpacesReference(EllipticFEscheme):
    """Multi-space CG-FEM with the historical per-(cell, j) assembly."""

    #: It replaces the whole assembly: the fast volume engine would be
    #: prepared for nothing.
    DEFAULT_ASSEMBLY = "general"

    @staticmethod
    def _assembly_scheme_pure(scheme_pytree, dofsl_flat):
        dofsl_list = scheme_pytree._split_dofs(dofsl_flat)
        # Same lifted state as the batched assembly (see _lift_dirichlet); the
        # constrained rows below keep reading the original DOFs.
        dofsl_lift = _lift_dirichlet(scheme_pytree, dofsl_list)
        residuals = []

        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            var_s = scheme_pytree.variables_list[space_s]
            mesh_s = var_s.mesh
            n_basis = var_s.trial_basis.nb_basis
            out_dim_s = scheme_pytree.out_dims[space_s]
            n_nodes = var_s.n_nodes_total

            g_vol = scimba.xp.arange(mesh_s.n_cells_total * n_basis)
            b_all, l_all = scimba.vmap(
                lambda g,
                eq_idx=eq_idx: EllipticFEscheme._assembly_local_volume_terms_pure(  # noqa: E501
                    scheme_pytree, dofsl_lift, eq_idx, g
                )
            )(g_vol)

            global_node_indices = var_s.connectivity[g_vol // n_basis, g_vol % n_basis]
            res_eq = scimba.xp.zeros((n_nodes, out_dim_s))
            res_eq = scimba.at(res_eq)[global_node_indices].add(b_all - l_all)

            for key in scheme_pytree._dirichlet_keys(space_s):
                cond = scheme_pytree.pde.boundary_conditions[key]
                bnd_indices, bnd_positions = scheme_pytree._bnd_nodes[space_s][key]
                bnd_vals = scimba.vmap(cond.value)(bnd_positions)
                res_eq = scimba.at(res_eq)[bnd_indices].set(
                    dofsl_list[space_s][bnd_indices] - bnd_vals
                )

            residuals.append(res_eq.reshape(-1))

        return scimba.xp.concatenate(residuals)

    @staticmethod
    def _jacobian_scheme(scheme_pytree, dofsl_flat):
        n_dof_total = dofsl_flat.shape[0]
        offsets_flat = EllipticFEscheme._space_flat_offsets(scheme_pytree)
        jac_blocks = []

        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            var_s = scheme_pytree.variables_list[space_s]
            mesh_s = var_s.mesh
            n_basis = var_s.trial_basis.nb_basis
            out_dim_s = scheme_pytree.out_dims[space_s]
            n_nodes = var_s.n_nodes_total

            def vol_term(d_flat, g, eq_idx=eq_idx):
                # Lift inside the differentiated function so the constrained
                # columns vanish on their own, keeping J symmetric.
                dofsl_list = _lift_dirichlet(
                    scheme_pytree, scheme_pytree._split_dofs(d_flat)
                )
                b, lin = EllipticFEscheme._assembly_local_volume_terms_pure(
                    scheme_pytree, dofsl_list, eq_idx, g
                )
                return b - lin

            g_vol = scimba.xp.arange(mesh_s.n_cells_total * n_basis)
            jac_vol = scimba.vmap(lambda g: scimba.jacrev(vol_term)(dofsl_flat, g))(
                g_vol
            )

            global_node_indices = var_s.connectivity[g_vol // n_basis, g_vol % n_basis]
            J_eq = scimba.xp.zeros((n_nodes, out_dim_s, n_dof_total))
            J_eq = scimba.at(J_eq)[global_node_indices].add(jac_vol)

            for key in scheme_pytree._dirichlet_keys(space_s):
                bnd = scimba.xp.asarray(scheme_pytree._bnd_nodes[space_s][key][0])
                off_s = offsets_flat[space_s]
                v_idx = scimba.xp.arange(out_dim_s)
                flat_dof = off_s + bnd[:, None] * out_dim_s + v_idx[None, :]
                rows = scimba.xp.zeros((bnd.shape[0], out_dim_s, n_dof_total))
                rows = scimba.at(rows)[
                    scimba.xp.arange(bnd.shape[0])[:, None], v_idx[None, :], flat_dof
                ].set(1.0)
                J_eq = scimba.at(J_eq)[bnd].set(rows)

            jac_blocks.append(J_eq.reshape(n_nodes * out_dim_s, n_dof_total))

        return scimba.xp.concatenate(jac_blocks, axis=0)

    @staticmethod
    def _jacobian_vector_product(scheme_pytree, dofsl_flat, v_flat):
        v_flat = v_flat.reshape(-1)
        jvp_blocks = []

        for eq_idx in range(scheme_pytree.n_equations):
            space_s = scheme_pytree.equation_spaces[eq_idx]
            var_s = scheme_pytree.variables_list[space_s]
            mesh_s = var_s.mesh
            n_basis = var_s.trial_basis.nb_basis
            out_dim_s = scheme_pytree.out_dims[space_s]
            n_nodes = var_s.n_nodes_total

            def vol_term(d_flat, g, eq_idx=eq_idx):
                # Lift inside the differentiated function so the constrained
                # columns vanish on their own, keeping J symmetric.
                dofsl_list = _lift_dirichlet(
                    scheme_pytree, scheme_pytree._split_dofs(d_flat)
                )
                b, lin = EllipticFEscheme._assembly_local_volume_terms_pure(
                    scheme_pytree, dofsl_list, eq_idx, g
                )
                return b - lin

            g_vol = scimba.xp.arange(mesh_s.n_cells_total * n_basis)
            jvp_vol = scimba.vmap(
                lambda g: scimba.jvp(
                    lambda d: vol_term(d, g), (dofsl_flat,), (v_flat,)
                )[1]
            )(g_vol)

            global_node_indices = var_s.connectivity[g_vol // n_basis, g_vol % n_basis]
            jv_eq = scimba.xp.zeros((n_nodes, out_dim_s))
            jv_eq = scimba.at(jv_eq)[global_node_indices].add(jvp_vol)

            for key in scheme_pytree._dirichlet_keys(space_s):
                bnd = scimba.xp.asarray(scheme_pytree._bnd_nodes[space_s][key][0])
                v_list = scheme_pytree._split_dofs(v_flat)
                jv_eq = scimba.at(jv_eq)[bnd].set(v_list[space_s][bnd])

            jvp_blocks.append(jv_eq.reshape(-1))

        return scimba.xp.concatenate(jvp_blocks)
