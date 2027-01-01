"""Nonlinear solve strategies shared by the Galerkin and collocation schemes."""

from scimba_jax.linear_approximation.solvers.base import (
    AbstractNonlinearSolver,
    SolveReport,
    make_report,
    solve_batch_with_implicit_diff,
    solve_with_implicit_diff,
)
from scimba_jax.linear_approximation.solvers.continuation import (
    ContinuationPath,
    natural_continuation,
)
from scimba_jax.linear_approximation.solvers.helmholtz import (
    csl_multigrid,
    shifted_laplacian_preconditioner,
    shifted_laplacian_solver,
)
from scimba_jax.linear_approximation.solvers.line_search import (
    LINE_SEARCHES,
    apply_line_search,
)
from scimba_jax.linear_approximation.solvers.newton import (
    GaugedNewtonSolver,
    LinearKrylov,
    LinearSolve,
    NewtonKrylov,
    NewtonSolver,
)
from scimba_jax.linear_approximation.solvers.shifted import (
    Lifting,
    multigrid_factory,
    pencil,
    positive_part,
    solve_shifted,
    spline_asp_factory,
)

__all__ = [
    "ContinuationPath",
    "natural_continuation",
    "Lifting",
    "csl_multigrid",
    "multigrid_factory",
    "pencil",
    "positive_part",
    "solve_shifted",
    "spline_asp_factory",
    "AbstractNonlinearSolver",
    "SolveReport",
    "make_report",
    "solve_batch_with_implicit_diff",
    "solve_with_implicit_diff",
    "LINE_SEARCHES",
    "apply_line_search",
    "GaugedNewtonSolver",
    "LinearKrylov",
    "LinearSolve",
    "NewtonSolver",
    "NewtonKrylov",
    "shifted_laplacian_preconditioner",
    "shifted_laplacian_solver",
]
