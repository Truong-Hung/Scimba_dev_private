import numpy as np
from test_jax.linear_approximation.test_phifem_scheme import (
    REFERENCE_H1_ERROR,
    REFERENCE_L2_ERROR,
    REFERENCE_SOLUTION,
    _phi,
    _source,
    _space,
    _u_exact,
)

from scimba_jax.linear_approximation.phi_fem.phifem_scheme import PhiFEMscheme
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)


def bench_the_krylov_solution_is_the_dense_one():
    scheme = PhiFEMscheme(LaplacianWeakForm(dim=2, f=_source), _space(6), _phi)
    solver = LinearKrylov(tol=1e-12, cg_solver="bicgstab", max_iter_linear=2000)
    dofsl, report = PhiFEMscheme.solve_pure(scheme, solver=solver)
    assert bool(report.converged)
    assert float(np.abs(np.asarray(dofsl)[:, 0] - REFERENCE_SOLUTION.ravel()).max()) < 1e-8
    scheme.variables.dofsl = dofsl
    assert abs(scheme.l2_error(_u_exact) - REFERENCE_L2_ERROR) < 1e-9
    assert abs(scheme.h1_seminorm_error(_u_exact) - REFERENCE_H1_ERROR) < 1e-9
