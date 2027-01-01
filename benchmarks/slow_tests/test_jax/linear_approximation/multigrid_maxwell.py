"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_multigrid_maxwell import (
    ORDER,
    PARAMS,
    _intensity,
    _medium_scheme,
    _nedelec_basis,
    _objective,
    _potential,
    _preconditioner,
    finite_differences,
    hierarchy,
)

import scimba
from scimba_jax.linear_approximation.basis.derham import (
    discrete_gradient,
    local_discrete_gradient,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.transfer.vector_element import (
    NestedVectorElementTransfer,
)
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)


@pytest.mark.parametrize(
    "name, adjoint",
    [
        ("multigrid", "complex_symmetric"),
        ("oras", "transpose"),
        ("two-level", "transpose"),  # (two-level, complex_symmetric): the batch test
    ],
)
def bench_the_gradient_through_a_preconditioned_solve(
    hierarchy, finite_differences, name, adjoint
):
    """Implicit differentiation agrees with finite differences to 1e-5.

    Measured 2.2e-7 for every case (the differences' truncation). Before the
    fixes, through the ``"transpose"`` adjoint: the Schwarz operators applied
    untransposed gave a gradient 16 times off (ORAS) and 4 times off (two
    levels); with ``M^T``, the hybrid two-level transpose (its projections
    swapped) was still 53 % off. The multigrid applied untransposed stays at
    7e-3 (no transpose of its cycle: its route is ``"complex_symmetric"``).
    """
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    fine = hierarchy.levels[-1].scheme
    params = scimba.xp.asarray(PARAMS)
    solver = LinearKrylov(
        tol=1e-12,
        cg_solver="fgmres:50" if name == "multigrid" else "bicgstab",
        preconditioner=_preconditioner(name, hierarchy, _medium_scheme(fine, params)),
        max_iter_linear=500,
        adjoint=adjoint,
    )
    gradient = np.asarray(scimba.grad(_objective(fine, solver))(params))
    gap = np.abs(gradient - finite_differences).max()
    assert gap < 1e-5 * np.abs(finite_differences).max(), (gradient, gap)


def bench_a_batch_of_gradients_through_a_two_level_schwarz(
    hierarchy, finite_differences
):
    """The two-level ORAS set up on each member (unstructured mesh, inside the
    trace): the member at ``PARAMS`` has the finite-difference gradient, the
    members do not see each other, new values compile nothing.

    Measured 4e-14 against a loop of single solves, 5 BiCGStab iterations per
    member (the loop is not rerun here: one more compiled program)."""
    from test_jax.linear_approximation.test_per_solve_compliance import (
        _compilations,
        _jax_only,
    )

    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov

    _jax_only()
    fine = hierarchy.levels[-1].scheme
    solver = LinearKrylov(
        tol=1e-12,
        cg_solver="bicgstab",
        preconditioner=_preconditioner("two-level", hierarchy),
        max_iter_linear=500,
        adjoint="complex_symmetric",
    )

    def total(items):
        dofs, _ = EllipticFEscheme.solve_pure_batch(
            lambda _shared, params: _medium_scheme(fine, params),
            None,
            items,
            solver=solver,
        )
        return sum(_intensity(fine, dofs[b]) for b in range(dofs.shape[0]))

    batched = scimba.jit(scimba.grad(total))
    items = scimba.xp.asarray([[0.8, 0.5], [0.3, -0.2]])
    _intensity(fine, fine._initial_dofs())  # the probes located outside the jit
    gradients = np.asarray(batched(items))
    gap = np.abs(gradients[0] - finite_differences).max()
    assert gap < 1e-5 * np.abs(finite_differences).max(), (gradients, gap)
    others = scimba.xp.asarray([[0.5, 0.1], [0.3, -0.2]])  # member 0 changed only
    regrad, count = _compilations(lambda: scimba.block_until_ready(batched(others)))
    assert count == 0, f"{count} compilations for new parameter values"
    np.testing.assert_allclose(
        np.asarray(regrad)[1], gradients[1], rtol=1e-9, atol=1e-12
    )


def bench_the_nested_nedelec_prolongation_is_exact(hierarchy):
    """A coarse field IS a fine field: read at points of every fine cell, the
    prolonged DOFs give the coarse values (curved cells, two fields)."""
    transfer = hierarchy.transfers[0]
    assert isinstance(transfer, NestedVectorElementTransfer)
    coarse, fine = transfer.coarse, transfer.fine
    dofs = scimba.xp.asarray(np.random.default_rng(0).normal(size=coarse.dofsl.shape))
    prolonged = transfer.prolong(dofs)

    unit = scimba.xp.asarray(np.random.default_rng(1).uniform(0.05, 0.95, size=(3, 2)))
    slot = transfer.slot  # child 2a+b of its parent

    def gap(cell):
        _, points = fine.mesh._local_weights_points(cell, (unit, scimba.xp.ones(3) / 3))
        corner = scimba.xp.array([slot[cell] // 2, slot[cell] % 2], dtype=float)
        in_parent = (corner + unit) / 2.0
        parent = int(transfer.parent[cell])
        after = scimba.vmap(
            lambda x, y: fine.local_expansion_pure(fine, prolonged, cell, x, y)
        )(points, unit)
        before = scimba.vmap(
            lambda x, y: coarse.local_expansion_pure(coarse, dofs, parent, x, y)
        )(points, in_parent)
        return float(scimba.xp.abs(after - before).max())

    # Measured 1.8e-13 on a finer mesh of the same domain.
    assert max(gap(cell) for cell in range(0, fine.mesh.n_cells_total, 17)) < 1e-11
    back = transfer.restrict_primal(prolonged)
    assert float(scimba.xp.abs(back - dofs).max()) < 1e-11


def bench_the_local_gradient_is_the_dense_one():
    """Fitted cell by cell and kept sparse: the dense oracle, and grad (not rot)."""
    mesh = cartesian_mesh(n_cells=(3, 3), quad_order=2 * ORDER + 4)
    vector = VariablesVectorElement(basis=_nedelec_basis(mesh), nb_variables=2)
    potential = _potential(mesh, dof_map=None)
    sparse, rotate = local_discrete_gradient(potential, vector)
    dense, rotate_dense = discrete_gradient(potential, vector)
    assert rotate is False and rotate_dense is False
    assert np.abs(sparse.todense() - dense).max() < 1e-10
