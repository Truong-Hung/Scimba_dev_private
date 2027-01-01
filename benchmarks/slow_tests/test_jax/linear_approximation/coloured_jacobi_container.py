"""Slow runs moved from tests/test_jax/linear_approximation/test_coloured_jacobi_container.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_coloured_jacobi_container import (
    _container,
    _dense_diagonal,
)

import scimba
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    coloured_jacobi,
    per_solve,
)
from scimba_jax.utils.scimba_pytree import stack_pytrees


def bench_per_solve_jacobi_on_a_container_vmap_equals_loop():
    """Each member preconditioned by its own diagonal; vmap equals the loop."""
    mus = [0.5, 8.0]
    preconditioner = per_solve(coloured_jacobi(_container(1.0)))
    solver = LinearKrylov(tol=1e-11, preconditioner=preconditioner, max_iter_linear=400)
    schemes = [_container(mu) for mu in mus]

    def solve(scheme):
        dofs, report = BlockStructuredDGscheme.solve_pure(scheme, solver=solver)
        return dofs, report.n_linear

    batched, its = scimba.jit(scimba.vmap(solve))(stack_pytrees(*schemes))
    for k, scheme in enumerate(schemes):
        one, its_one = scimba.jit(solve)(scheme)
        np.testing.assert_allclose(
            np.asarray(batched[k]), np.asarray(one), rtol=1e-9, atol=1e-12
        )
        assert int(np.asarray(its)[k]) == int(np.asarray(its_one))

    # the diagonal each member builds inside the vmap is its own true one
    reference = coloured_jacobi(_container(1.0))
    jvp = type(schemes[0])._make_jvp_base_fn()

    def diagonal(scheme):
        dofs = scheme._initial_dofs()
        return (
            1.0
            / reference.on_scheme(
                scheme, dofs, None, lambda d, v: jvp(scheme, d, v)
            ).inverse
        )

    diagonals = scimba.jit(scimba.vmap(diagonal))(stack_pytrees(*schemes))
    for k, scheme in enumerate(schemes):
        np.testing.assert_allclose(
            np.asarray(diagonals[k]), _dense_diagonal(scheme), rtol=1e-10
        )
