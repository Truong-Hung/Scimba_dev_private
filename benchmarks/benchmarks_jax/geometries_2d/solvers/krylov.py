"""Matrix-free CG on one geometry, with one preconditioner: a row of the table.

``family`` is what the former ``benchmark_splines_2d`` example switched:
``"bspline"`` is the B-spline basis of maximal regularity ``C^{p-1}`` (far
fewer DOFs than the nodal space at the same degree, and a multigrid transfer
by knot insertion rather than nodal injection); ``"lagrange"`` the Q_p nodal
basis. A tensor spline needs a grid topology, so the unstructured geometry is
skipped for it; the cell-block preconditioners exist for a broken space only,
so they are skipped for CG-FEM.

⚠ In DG the "spline" is the same broken Q_p space as Lagrange written in a
Bernstein-like local basis (same DOF count, same error), and that basis
changes what a POINT smoother sees: measured on the square at 2 000 DOFs,
``mg-jacobi`` needs 16 iterations on Lagrange and hits the 300 cap on the
spline basis, while the cell-block smoother -- invariant under a change of
local basis -- gives 13 against 14, and ``block`` alone 229 against 233. A
row that stalls there is reading the smoother, not the multigrid.
"""

import gc

from benchmark_utils import geometries
from benchopt import BaseSolver

from scimba_jax.linear_approximation.error_analysis import l2_error


class Solver(BaseSolver):
    name = "Krylov"
    parameters = {
        "method": ["fem", "dg"],
        "family": ["lagrange", "bspline"],
        "order": [2],
        "precond": list(geometries.DEFAULT_PRECONDITIONERS),
    }

    def skip(self, case, build, target_dofs):
        if self.family == "bspline" and "unstructured" in case:
            return True, "a tensor B-spline basis needs a grid topology"
        if self.method == "fem" and self.precond in geometries.DG_ONLY:
            return True, "cell blocks exist for a broken space only"
        if self.method == "dg" and "C0" in case:
            return True, "a broken space has no DOFs to share between patches"
        if self.precond not in geometries.PRECONDITIONERS:
            return True, f"unknown preconditioner {self.precond!r}"
        return False, None

    def set_objective(self, case, build, target_dofs):
        self.case = case
        self.build = build
        self.target_dofs = target_dofs

    def run(self, _stop_val=None):
        # The family is the module constant every builder reads, exactly as the
        # former splines driver set it; one solver runs at a time.
        geometries.FAMILY = self.family
        # `size_for` memoises the cells-to-DOFs fit by (geometry, method,
        # order, target): a spline space has fewer DOFs than the nodal one at
        # the same cells, so the fit must not survive a change of family.
        geometries.size_for.cache_clear()
        n_levels = geometries.levels_for(self.target_dofs)
        granularity = 2 ** (n_levels - 1) if self.precond in geometries.SMOOTHERS else 1
        n = geometries.size_for(
            self.build, self.method, self.order, self.target_dofs, granularity
        )
        self.n_levels = n_levels
        # `measure` is the row of the former table: cold caches, the setup
        # (mesh, hierarchy, whatever the preconditioner factorises), a first
        # solve (compilation included) and a second one (arithmetic alone).
        self.result, scheme = geometries.measure(
            self.build,
            n,
            self.method,
            self.order,
            self.precond,
            n_levels,
            keep_scheme=True,
        )
        self.l2 = self._relative_l2(scheme)
        del scheme
        gc.collect()

    def _relative_l2(self, scheme):
        """``||u_h - u|| / ||u||`` over the whole domain, patch by patch.

        A container's patches each hold their DOFs after ``_store_dofs``; the
        library's ``l2_error`` works on one patch, so the squares are summed.
        """
        u_exact = geometries.u_square if "square" in self.case else geometries.u_disk
        error_sq = norm_sq = 0.0
        for patch in getattr(scheme, "schemes", [scheme]):
            absolute = float(l2_error(patch, u_exact, relative=False))
            relative = float(l2_error(patch, u_exact, relative=True))
            error_sq += absolute**2
            norm_sq += (absolute / relative) ** 2
        return (error_sq / norm_sq) ** 0.5

    def get_result(self):
        r = self.result
        return dict(
            l2=self.l2,
            n_dofs=r["n_dofs"],
            n_levels=self.n_levels if self.precond in geometries.SMOOTHERS else 1,
            n_iter=r["n_iter"],
            residual=r["residual"],
            capped=r["capped"],
            setup=r["setup"],
            compile=r["first"] - r["second"],
            solve=r["second"],
        )
