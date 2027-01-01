"""Matrix-free Krylov on one 3D geometry, one space, one preconditioner.

``space`` keeps the degree in its name (``lagrange-Q2``, ``rt-1``...).
Combinations that make no sense, or that the library does not build yet, are
skipped with their reason: the static ones by ``geometries3d.invalid``, the
others by building the row at small sizes and catching ``NotImplementedError``
(e.g. RT / Nedelec through the block-structured container while it is being
written). CG for every space, MINRES / FGMRES for Stokes.
"""

import gc

from benchmark_utils import geometries3d
from benchopt import BaseSolver


class Solver(BaseSolver):
    name = "Krylov"
    parameters = {
        "space": list(geometries3d.SPACES),
        "precond": list(geometries3d.PRECONDITIONERS),
    }

    def skip(self, case, kind, target_dofs):
        reason = geometries3d.invalid(kind, self.space, self.precond)
        if reason is not None:
            return True, reason
        try:
            geometries3d.dof_polynomial(kind, self.space)
        except NotImplementedError as error:
            return True, f"not supported by the library yet: {error}"
        return False, None

    def set_objective(self, case, kind, target_dofs):
        self.case = case
        self.kind = kind
        self.target_dofs = target_dofs

    def run(self, _stop_val=None):
        # The same granularity for every preconditioner of a row: all of them
        # solve the same discrete problem (see the module docstring).
        self.n_levels = geometries3d.levels_for(self.target_dofs)
        n = geometries3d.size_for(
            self.kind, self.space, self.target_dofs, 2 ** (self.n_levels - 1)
        )
        self.result, scheme = geometries3d.measure(
            self.kind, n, self.space, self.precond, self.n_levels
        )
        self.l2 = geometries3d.relative_l2(scheme, self.space)
        del scheme
        gc.collect()

    def get_result(self):
        r = self.result
        return dict(
            l2=self.l2,
            n_dofs=r["n_dofs"],
            n_levels=self.n_levels if self.precond.startswith("mg-") else 1,
            n_iter=r["n_iter"],
            residual=r["residual"],
            capped=r["capped"],
            setup=r["setup"],
            compile=r["first"] - r["second"],
            solve=r["second"],
        )
