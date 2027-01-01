"""``reference_taylor_order``: the same element matrices, tables shared across cells.

The option replaces the reference polynomial by its Taylor expansion about the
unit Gauss point; the assembly reads value and gradient there (a Laplacian) or
the Hessian too, and both must come out equal to the plain evaluation to
rounding. A Q2 Laplacian on a 3x3 unstructured grid is the smallest case that
exercises the unit-cell path (a Cartesian mesh never takes it).
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)


def _grid(n_cells, order):
    side = n_cells * order + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    # A gentle distortion, so that J^-1 differs from cell to cell.
    nodes = nodes + 0.03 * np.sin(2 * np.pi * nodes[:, ::-1]) * (nodes * (1 - nodes))
    cells = [
        [
            (r * order + a) * side + (c * order + b)
            for a, b in itertools.product(range(order + 1), repeat=2)
        ]
        for r in range(n_cells)
        for c in range(n_cells)
    ]
    return UnstructuredMesh(
        nodes=nodes,
        cells=np.array(cells),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        order=order,
    )


def _scheme(order, taylor):
    mesh = _grid(3, order)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order, 1),
        local_basis_by_logical=lambda y, i, m: local_lagrange_basis_by_logical(
            y, i, m, order, 1
        ),
        basis_type="scalar",
        reference_taylor_order=taylor,
    )
    pde = LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1) * (1.0 + x[0]))
    variables = VariablesFE(
        basis=basis, nb_variables=1, dof_map=UnstructuredLagrangeDofMap
    )
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            pde, dirichlet=lambda x: scimba.xp.zeros(1)
        ),
        variables,
    )


@pytest.mark.parametrize("order, taylor", [(1, 1), (2, 2)])
def test_the_taylor_tables_give_the_same_element_matrices(order, taylor):
    """Same blocks and residual (1e-14 measured: another association); the
    option survives a pytree round trip; an unknown order is refused."""
    plain, option = _scheme(order, None), _scheme(order, taylor)
    dofsl = scimba.random.normal(scimba.random.key(0), plain.variables.dofsl.shape)
    assemble = scimba.jit(EllipticFEscheme.element_matrices_and_residual)
    blocks, residual = assemble(plain, dofsl)
    blocks_t, residual_t = assemble(option, dofsl)
    assert float(scimba.xp.abs(blocks - blocks_t).max()) < 1e-11
    assert float(scimba.xp.abs(residual - residual_t).max()) < 1e-11

    leaves, treedef = scimba.tree_util.tree_flatten(option)
    back = scimba.tree_util.tree_unflatten(treedef, leaves)
    assert back.variables.trial_basis.reference_taylor_order == taylor
    with pytest.raises(ValueError):
        _scheme(1, 3)
