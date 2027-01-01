"""Slow runs moved from tests/test_jax/linear_approximation/test_hermite_bezier_tensor.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_hermite_bezier_tensor import _MODEL, _tensor, xp

from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.galerkin.fem import (
    sum_factorisation,
    tensor_assembly,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.transfer.factor import KroneckerTransfer
from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE


def bench_the_factorised_space_solves_like_the_plain_one():
    plain = EllipticFEscheme(
        _MODEL,
        VariablesFE(
            basis=hermite_bezier_basis(cartesian_mesh((2, 2, 2), quad_order=4), 1),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        ),
    )
    tensor = EllipticFEscheme(_MODEL, _tensor(2))
    assert tensor_assembly.applies(tensor)
    # HB x HB is a 3D HB tensor space: the d-axis sum factorisation serves it
    assert sum_factorisation.applies(tensor)
    points = xp.asarray(np.random.default_rng(0).uniform(size=(20, 3)))
    values = [
        np.asarray(
            EllipticFEscheme.solve(s, solver=LinearSolve()).variables.evaluate(points)
        )
        for s in (plain, tensor)
    ]
    # measured 1e-14: the same discrete solution, numbered differently
    assert np.max(np.abs(values[0] - values[1])) < 1e-11


def bench_the_kronecker_prolongation_is_the_embedding():
    coarse, fine = _tensor(1), _tensor(2)
    transfer = transfer_between(
        type("S", (), {"variables": coarse})(), type("S", (), {"variables": fine})()
    )
    assert isinstance(transfer, KroneckerTransfer)
    rng = np.random.default_rng(1)
    dofs = xp.asarray(rng.normal(size=coarse.dofsl.shape))
    points = xp.asarray(rng.uniform(size=(30, 3)))
    coarse.dofsl = dofs
    fine.dofsl = transfer.prolong(dofs)
    gap = xp.max(xp.abs(coarse.evaluate(points) - fine.evaluate(points)))
    assert float(gap) < 1e-12
    assert float(xp.max(xp.abs(transfer.restrict_primal(fine.dofsl) - dofs))) == 0.0
    # the cell-local matrices reproduce the global prolongation
    local, parent = transfer.local_prolongation()
    theta = dofs[coarse.connectivity[np.asarray(parent)]]
    expected = fine.dofsl[fine.connectivity]
    got = xp.einsum("cij,cjv->civ", local[:, 0], theta)
    assert float(xp.max(xp.abs(got - expected))) < 1e-12
