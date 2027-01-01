"""Shifted-Laplacian preconditioning for Helmholtz: the objective.

Two media -- homogeneous at k = 100, and a k = 40 inclusion in a k = 20
background -- the ``Dataset``; BiCGSTAB alone or preconditioned by one
multigrid V-cycle on the complex shifted Laplacian, for one source or a
``vmap`` batch of them -- the ``Solver``. The value benchopt tracks is the
final BiCGSTAB residual (the worst over the batch); the iteration count,
convergence, DOFs and number of sources travel next to it. benchopt's time
-- setup (the coarse LU included), compilation and solve -- is the column
where the rows compare; divide it by ``n_sources`` for the batched rows. See
``benchmark_utils/helmholtz.py``.
"""

from benchopt import BaseObjective


class Objective(BaseObjective):
    name = "helmholtz_shifted_laplacian"
    sampling_strategy = "run_once"

    def set_data(self, case, n_cells, k, k_inclusion):
        self.case = case
        self.n_cells = n_cells
        self.k = k
        self.k_inclusion = k_inclusion

    def get_objective(self):
        return dict(
            case=self.case, n_cells=self.n_cells, k=self.k, k_inclusion=self.k_inclusion
        )

    def evaluate_result(self, residual, n_linear, converged, n_dofs, n_sources):
        return dict(
            value=residual,
            n_linear=n_linear,
            converged=converged,
            n_dofs=n_dofs,
            n_sources=n_sources,
        )

    def get_one_result(self):
        return dict(residual=1.0, n_linear=0, converged=False, n_dofs=0, n_sources=1)
