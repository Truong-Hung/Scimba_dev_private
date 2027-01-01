from benchopt import BaseSolver

import scimba
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)

#: Number of points on which the error against the exact solution is measured.
N_EVAL = 300


class Solver(BaseSolver):
    name = "KernelCollocation"
    parameters = {
        "n_points": [2000],
        # False: dense QR/lstsq solve. True: matrix-free Newton-Krylov (CGLS).
        "matrix_free": [False, True],
    }

    def set_objective(self, pde, u_exact_fn, bounds, args_for_init, args_for_run):
        self.pde = pde
        self.u_exact_fn = u_exact_fn
        self.bounds = bounds
        self.args_for_init = args_for_init
        self.args_for_run = args_for_run

    def _build_scheme(self) -> EllipticCollocationScheme:
        lo, hi = self.bounds
        spacing = (hi - lo) / (self.n_points - 1)
        sigma = 1.0 * spacing  # kernel width tied to spacing -> flat conditioning
        x_centers = scimba.xp.linspace(lo, hi, self.n_points).reshape(-1, 1)
        x_centers_bc = scimba.xp.array([[lo], [hi]])

        basis = KernelBasis(
            dim=1,
            output_dim=1,
            kernel_function=GaussianKernel(sigma=sigma),
            centers=x_centers,
            basis_type="scalar",
        )
        variables = CollocationVariables(basis=basis, nb_variables=1)
        return EllipticCollocationScheme(
            pde=self.pde,
            variables=variables,
            collocation_points=x_centers,
            bc_collocation_points=x_centers_bc,
        )

    def run(self, stop_val=None, **kwargs):
        # The scheme is rebuilt inside the timed region, as in the fem
        # benchmark. No warm_up: measured at 2000 points, the first solve costs
        # 1.46s against 1.32s once compiled (dense) and exactly the same for
        # CGLS, and a rebuilt scheme does not recompile -- the median over
        # repetitions absorbs what little is left.
        scheme = self._build_scheme()
        if self.matrix_free:
            scheme = EllipticCollocationScheme.solve(
                scheme, max_iter=1, matrix_free=True, cg_solver="cgls", tol=1e-10
            )
        else:
            scheme = EllipticCollocationScheme.solve(scheme, max_iter=1)
        scimba.block_until_ready(scheme.variables.dofsl)
        self.scheme = scheme

    def get_result(self):
        lo, hi = self.bounds
        x_eval = scimba.xp.linspace(lo, hi, N_EVAL).reshape(-1, 1)
        u_num = scimba.vmap(lambda x: self.scheme.variables.evaluate(x))(x_eval)[:, 0]
        u_ref = scimba.vmap(self.u_exact_fn)(x_eval[:, 0])
        err = u_num - u_ref
        l2 = float(scimba.xp.linalg.norm(err) / scimba.xp.linalg.norm(u_ref))
        linf = float(
            scimba.xp.max(scimba.xp.abs(err)) / scimba.xp.max(scimba.xp.abs(u_ref))
        )
        return dict(l2=l2, linf=linf)
