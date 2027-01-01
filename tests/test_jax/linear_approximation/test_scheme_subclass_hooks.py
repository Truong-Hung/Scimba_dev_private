"""A subclass of the elliptic schemes overrides hooks of the residual assembly.

``_assembly_scheme_pure`` used to call the hooks of the base class by name
(``cls = EllipticFEscheme``), so an override of ``_finish_residual`` or
``_boundary_rows_scaled`` was silently ignored.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


def _model():
    form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: xp.zeros(1)
    )


class _ShiftedFE(EllipticFEscheme):
    @staticmethod
    def _finish_residual(scheme_pytree, dofsl_list, lifted, eq_idx, res):
        base = EllipticFEscheme._finish_residual(
            scheme_pytree, dofsl_list, lifted, eq_idx, res
        )
        return base + 1.0


class _ShiftedDG(EllipticDGscheme):
    @staticmethod
    def _boundary_rows_scaled(scheme_pytree, dofsl_list, eq_idx, measures, res):
        base = EllipticDGscheme._boundary_rows_scaled(
            scheme_pytree, dofsl_list, eq_idx, measures, res
        )
        return base + 1.0


def _fe_space():
    return lagrange_space(cartesian_mesh((3, 3), quad_order=4), 1, by_logical=False)


def _dg_space():
    mesh = cartesian_mesh((3, 3), quad_order=3)
    basis = AnalyticBasis(
        nb_basis=4,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=1, out_dim=1),
    )
    return VariablesDG(basis, nb_variables=1)


def test_fe_subclass_finish_residual_is_used():
    space = _fe_space()
    base = EllipticFEscheme(_model(), space)
    sub = _ShiftedFE(_model(), space)
    dofs = 0.1 * scimba.random.normal(scimba.random.key(0), (space.n_nodes_total, 1))
    r0 = np.asarray(type(base)._assembly_scheme_pure(base, dofs))
    r1 = np.asarray(type(sub)._assembly_scheme_pure(sub, dofs))
    assert np.allclose(r1 - r0, 1.0)


def test_dg_subclass_boundary_rows_are_used():
    space = _dg_space()
    base = EllipticDGscheme(_model(), space, SIPGFlux(4.0))
    sub = _ShiftedDG(_model(), space, SIPGFlux(4.0))
    dofs = 0.1 * scimba.random.normal(scimba.random.key(0), space.dofsl.shape)
    r0 = np.asarray(type(base)._assembly_scheme_pure(base, dofs))
    r1 = np.asarray(type(sub)._assembly_scheme_pure(sub, dofs))
    assert np.allclose(r1 - r0, 1.0)
