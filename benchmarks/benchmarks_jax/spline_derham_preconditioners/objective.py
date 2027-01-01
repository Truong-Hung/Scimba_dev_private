"""Preconditioners of the spline H(curl) / H(div) Hodge-Laplacians: the objective.

A multipatch spline layout (one curved patch, the O-grid disk, the
T-junction), a degree, a fine cell count, a grading and a member -- the
``Dataset``; a preconditioner of ``curl curl + mass`` (``grad div + mass``)
used in PCG to a relative ``1e-8`` -- the ``Solver``: the auxiliary space
preconditioner (``asp``), the multigrid with the AFW spline stars
(``afw-stars``), the per-patch mass solves of the CONGA Hodge (``hodge``:
PCG on the broken weighted masses with the weight-adjusted Kronecker
inverse), or no solve at all (``mass-inverse``: the conditioning of the
spline mass and of its patchwise Kronecker inverse). The value benchopt
tracks is the PCG iteration count; the criterion is that it does not grow
with ``n_fine`` (flat in ``h``). Times, compiled programs and peak memory
travel next to it. See ``benchmark_utils/spline_derham.py``.
"""

from benchopt import BaseObjective

#: Every column a solver reports (NaN where it does not apply).
COLUMNS = (
    "its",
    "n_dofs",
    "setup_s",
    "solve_s",
    "compiles_setup",
    "compiles_total",
    "peak_rss_mb",
    "kappa_1d_bspline",
    "kappa_1d_dspline",
    "kappa_1d_normalised",
    "inverse_residual_1d",
    "kappa_mass",
    "kappa_jacobi",
    "kappa_parametric",
    "kappa_scaled",
    "its_h1",
    "its_hcurl",
    "its_hdiv",
    "its_l2",
)


class Objective(BaseObjective):
    name = "spline_derham_preconditioners"
    sampling_strategy = "run_once"

    def set_data(self, layout, p, n_fine, grading, kind, tau=1.0):
        self.layout = layout
        self.tau = tau
        self.p = p
        self.n_fine = n_fine
        self.grading = grading
        self.kind = kind

    def get_objective(self):
        return dict(
            layout=self.layout,
            p=self.p,
            n_fine=self.n_fine,
            grading=self.grading,
            kind=self.kind,
            tau=self.tau,
        )

    def evaluate_result(self, **row):
        out = {name: float(row.get(name, float("nan"))) for name in COLUMNS}
        out["value"] = out["its"]
        return out

    def get_one_result(self):
        return {"its": 0.0}
