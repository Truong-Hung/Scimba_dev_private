from benchopt import BaseSolver

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.error_analysis import (
    h1_seminorm_error,
    l2_error,
    linf_error,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)


class Solver(BaseSolver):
    name = "EllipticFEScheme"
    parameters = {
        "quad_order": [3],
        "basis_order": [1],
        "n_cells": [32],
    }

    def set_objective(
        self,
        pde,
        u_exact_fn,
        dirichlet_bc,
        physical_dim,
        out_dim,
        mapping_id,
        args_for_init,
        args_for_run,
    ):
        self.pde = pde
        self.u_exact_fn = u_exact_fn
        self.dirichlet_bc = dirichlet_bc
        self.physical_dim = physical_dim
        self.out_dim = out_dim
        self.mapping_id = mapping_id
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def run(self, stop_val=None, **kwargs):
        # Build the assembler with current parameters
        m = Mesh(
            dim=self.physical_dim,
            n_cells=(self.n_cells, self.n_cells),
            ref_quad=UnitSquareTensorized(dim=self.physical_dim, order=self.quad_order),
            mapping=Mapping(mappings=[self.mapping_id]),
        )
        variables = lagrange_space(m, self.basis_order, self.out_dim, by_logical=False)

        weak_model = AbstractPhysicalWeakModel.from_weak_form(
            self.pde, dirichlet=self.dirichlet_bc
        )

        assembler = EllipticFEscheme(weak_model, variables)

        # Solve with matrix-free CG (always max_iter=1 for run_once strategy)
        assembler = EllipticFEscheme.solve(
            assembler, matrix_free=True, max_iter=1, tol=1e-10
        )
        scimba.block_until_ready(assembler.variables.dofsl)

        self.assembler = assembler

    def get_result(self):
        l2 = float(l2_error(self.assembler, self.u_exact_fn, relative=True))
        h1 = float(h1_seminorm_error(self.assembler, self.u_exact_fn, relative=True))
        linf = float(linf_error(self.assembler, self.u_exact_fn, relative=True))
        return dict(l2=l2, h1=h1, linf=linf)
