"""Sum-factorised volume rows of a tensor basis (``galerkin/fem/tensor_assembly``).

The factorised rows against the cell-by-cell path (``assembly="general"``,
the oracle), on a structured and an unstructured section x Fourier modes,
with a coefficient that depends on phi (the modes couple); and the
matrix-free solve they serve against the dense one.
"""

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.fourier_basis import (
    fourier_basis,
    periodic_angle_mesh,
)
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.basis.tensor_dof_map import tensor_dof_map
from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)

jax.config.update("jax_enable_x64", True)

ORDER, N_MODES = 2, 3


def _space(kind):
    if kind == "structured":
        section = cartesian_mesh((2, 2), quad_order=ORDER + 2, bounds=[(1, 2), (0, 1)])
        dof_map = LagrangeDofMap
    else:
        section = UnstructuredMesh.from_macro_mesh(
            macro_mesh_ogrid_disk(radius=0.5, inner=0.25, n=1, order=2),
            UnitSquareTensorized(dim=2, order=ORDER + 2),
        )
        dof_map = UnstructuredNodalDofMap
    angle = periodic_angle_mesh(3 * N_MODES + 1)
    lagrange = lagrange_basis(section, ORDER, value_equal=True)
    mesh = tensor_mesh(section, angle)
    basis = TensorBasis(lagrange, fourier_basis(angle, tuple(range(N_MODES + 1))), mesh)
    return VariablesFE(basis=basis, nb_variables=1, dof_map=tensor_dof_map(dof_map))


def _pde():
    """A phi-dependent, anisotropic coefficient and reaction: the modes couple."""

    def a(x):
        k = scimba.xp.diag(scimba.xp.asarray([2.0 + x[0], 1.5, 1.0])) * (
            1.0 + 0.3 * scimba.xp.sin(x[2])
        )
        return k + 0.2 * scimba.xp.cos(x[2]) * scimba.xp.ones((3, 3))

    form = EllipticWeakForm(
        dim=3,
        A=a,
        c=lambda x: 1.0 + 0.5 * scimba.xp.cos(x[2]),
        f=lambda x: scimba.xp.exp(x[1]) * scimba.xp.cos(2 * x[2]),
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )


def test_the_matrix_free_solve_is_the_dense_one():
    """CG on the factorised JVPs against the general path's solve."""
    variables = _space("unstructured")
    # blocks by default; jvp asked for (no element matrices of the product)
    assert EllipticFEscheme(_pde(), variables).linearization == "blocks"
    factorised = EllipticFEscheme(_pde(), variables, linearization="jvp")
    factorised = EllipticFEscheme.solve(
        factorised, solver=LinearKrylov(tol=1e-12, cg_solver="gmres")
    )
    # the engine's tables of the product basis were never built
    assert factorised._fast_plan is None
    got = np.asarray(factorised.variables.dofsl).copy()

    variables = _space("unstructured")
    dense = EllipticFEscheme.solve(
        EllipticFEscheme(_pde(), variables, assembly="general")
    )
    want = np.asarray(dense.variables.dofsl)
    np.testing.assert_allclose(got, want, atol=1e-9 * np.abs(want).max())


def test_a_known_field_on_a_copy_of_the_space_is_read_factorised():
    """A time scheme's stages live on a copy of the space (another basis
    object): recognised by value, else they took the dense cell-by-cell path
    (35 s a step at 201 modes); a space with other modes is not."""
    import copy

    variables = _space("structured")
    twin = copy.deepcopy(variables)
    assert twin.trial_basis is not variables.trial_basis
    assert tensor_assembly._same_space(twin, variables)
    other = VariablesFE(
        basis=TensorBasis(
            variables.trial_basis.basis_a,
            fourier_basis(variables.trial_basis.basis_b.mesh, (0, 1)),
            variables.mesh,
        ),
        nb_variables=1,
        dof_map=tensor_dof_map(LagrangeDofMap),
    )
    assert not tensor_assembly._same_space(other, variables)


def _glued_product(kind):
    """Lagrange x Lagrange, both glued: a 2D section (unstructured) x a 1D
    mesh, or a 1D x 1D product."""
    from scimba_jax.linear_approximation.basis.tensor_dof_map import (
        glued_tensor_dof_map,
    )

    factor = cartesian_mesh((2,), quad_order=ORDER + 2, bounds=[(0.0, 2.0)])
    if kind == "2d x 1d":
        section = UnstructuredMesh.from_macro_mesh(
            macro_mesh_ogrid_disk(radius=0.5, inner=0.25, n=1, order=2),
            UnitSquareTensorized(dim=2, order=ORDER + 2),
        )
        section_map, dim_a = UnstructuredNodalDofMap, 2
    else:
        section = cartesian_mesh((2,), quad_order=ORDER + 2, bounds=[(1.0, 2.0)])
        section_map, dim_a = LagrangeDofMap, 1
    basis = TensorBasis(
        lagrange_basis(section, ORDER, value_equal=True),
        lagrange_basis(factor, ORDER, value_equal=True),
        tensor_mesh(section, factor),
    )
    return VariablesFE(
        basis=basis,
        nb_variables=1,
        dof_map=glued_tensor_dof_map(section_map, LagrangeDofMap),
    ), dim_a + 1


def _all_coordinates_pde(dim):
    """An anisotropic coefficient and a reaction of every coordinate."""

    def a(x):
        s = scimba.xp.sum(x)
        k = scimba.xp.eye(dim) * (2.0 + scimba.xp.sin(s))
        return k + 0.2 * scimba.xp.cos(x[-1] + x[0]) * scimba.xp.ones((dim, dim))

    form = EllipticWeakForm(
        dim=dim,
        A=a,
        c=lambda x: 1.0 + 0.5 * scimba.xp.cos(scimba.xp.sum(x)),
        f=lambda x: scimba.xp.exp(x[0]) * scimba.xp.cos(2 * x[-1]),
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: x[:1] * x[-1:]
    )


def _blocks(scheme, dofs):
    blocks, residual = EllipticFEscheme.element_matrices_and_residual(scheme, dofs)
    return np.asarray(scimba.tree_util.tree_leaves(blocks)[0]), np.asarray(residual)
