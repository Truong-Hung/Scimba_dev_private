"""Newton-Krylov + multigrid on the quasi-linear FEM problem, JAX or torch.

    -div((1 + lam u^2) grad u) = 50 sin(pi x) sin(pi y),  u = 0 on the sides

The ``newton-mg`` strategy of ``benchmarks/benchmarks_jax/nonlinear_solvers``
(CG-FEM Lagrange Q2, lam = 10, 3 levels, damped Jacobi 0.6, nu = 2 + 2,
relinearised every step, BiCGSTAB, tol 1e-9), written against ``scimba.*``.

Environment:
    SCIMBA_BACKEND        jax | torch
    SCIMBA_TORCH_COMPILE  off | on (torch)
    SCIMBA_TORCH_DEVICE   cpu | cuda | auto (torch; JAX picks its own device)
    N_CELLS               fine grid per direction (default 16)
    N_LEVELS              multigrid levels (default 3)
    REPEAT                solves after the first one, on the same objects (default 2)

Prints the build time, the first solve (compilation included), the median of
the next solves, the Newton and Krylov counts and ||F|| recomputed outside.
"""

import os
import statistics
import time

import scimba

scimba.set_backend(os.environ.get("SCIMBA_BACKEND", "jax"))

from scimba_jax.linear_approximation.basis.analytic_bases import (  # noqa: E402
    LocalBasis,
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap  # noqa: E402
from scimba_jax.linear_approximation.basis.general_bases import (  # noqa: E402
    AnalyticBasis,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E402
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (  # noqa: E402
    cartesian_mesh,
)
from scimba_jax.linear_approximation.solvers.multigrid import (  # noqa: E402
    MG,
    newton_krylov_relinearised,
)
from scimba_jax.linear_approximation.solvers.smoothers import (  # noqa: E402
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (  # noqa: E402
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import (  # noqa: E402
    VariablesFE,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (  # noqa: E402
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E402, E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (  # noqa: E402
    Dirichlet,
)

DIM, ORDER, LAM, TOL, MAX_OUTER = 2, 2, 10.0, 1e-9, 30
N_CELLS = int(os.environ.get("N_CELLS", "16"))
N_LEVELS = int(os.environ.get("N_LEVELS", "3"))
REPEAT = int(os.environ.get("REPEAT", "2"))


# Module-level functions, not lambdas: equal schemes then share their programs.
def source(x):
    return 50.0 * scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])


def diffusion(x, u):
    return (1.0 + LAM * u * u) * scimba.xp.eye(DIM)


def zero(x):
    return scimba.xp.zeros(1)


def make_scheme(n_cells):
    n_cells = tuple(n_cells) if not isinstance(n_cells, int) else (n_cells,) * DIM
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=2 * ORDER + 2)
    basis = AnalyticBasis(
        nb_basis=(ORDER + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        local_basis=LocalBasis(local_lagrange_basis, order=ORDER, out_dim=1),
        basis_type="scalar",
    )
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", NLEllipticWeakForm(dim=DIM, A=diffusion, f=source))
    model.add_boundary_condition("boundary", Dirichlet(zero))
    return EllipticFEscheme(
        model, VariablesFE(basis=basis, nb_variables=1, dof_map=LagrangeDofMap)
    )


def solve(scheme, mg):
    dofsl, n_newton, n_krylov, _ = newton_krylov_relinearised(
        scheme, scheme._initial_dofs(), mg, tol=TOL, max_iter=MAX_OUTER, every=1
    )
    scimba.block_until_ready(dofsl)
    return dofsl, n_newton, n_krylov


def residual_norm(scheme, dofsl):
    assembly_fn = type(scheme)._make_assembly_fn()
    return float(scimba.xp.linalg.norm(assembly_fn(scheme, dofsl)))


t0 = time.perf_counter()
scheme = make_scheme(N_CELLS)
hierarchy = build_hierarchy_structured(make_scheme, (N_CELLS, N_CELLS), N_LEVELS)
mg = MG(hierarchy, DampedJacobiSmoother(omega=0.6), nu_pre=2, nu_post=2)
build = time.perf_counter() - t0

t0 = time.perf_counter()
dofsl, n_newton, n_krylov = solve(scheme, mg)
first = time.perf_counter() - t0

steady = []
for _ in range(REPEAT):
    t0 = time.perf_counter()
    solve(scheme, mg)
    steady.append(time.perf_counter() - t0)

tag = scimba.get_backend()
if tag == "torch":
    tag += "-" + scimba.get_torch_compile()
print(
    f"RESULT {tag:10s} {scimba.default_backend():3s} n={N_CELLS:<4d} ndof={int(scimba.xp.size(dofsl)):<7d} "
    f"build {build:6.2f} s  first {first:7.2f} s  "
    f"steady {statistics.median(steady) if steady else float('nan'):7.3f} s  "
    f"newton {n_newton}  krylov {n_krylov}  ||F|| {residual_norm(scheme, dofsl):.2e}",
    flush=True,
)
