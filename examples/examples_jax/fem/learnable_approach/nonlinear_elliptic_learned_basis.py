r"""Nonlinear elliptic problem in 3D, continuous FEM with a learned basis multiplier.

    -eps Laplace(u) + b . grad(u) + u^3 = f   in (0, 1)^3,    u = 0 on the boundary,

with ``eps = 0.05``, ``b = (1, 1, 1)`` and the manufactured solution

    u(x) = A prod_i x_i (1 - exp(-(1 - x_i) / eps)),

which has a corner layer of width ``eps`` at ``(1, 1, 1)``. ``A = 2``, so the
cubic reaction is not a small perturbation (``u^3`` reaches 8): Newton takes
several steps from zero.

The basis is ``phi_k(x) = m_theta(x) L_k(x)``: the Q2 Lagrange functions of a
coarse mesh (4^3 cells, 729 DOFs), multiplied by one network ``m_theta =
exp(A_m tanh N_theta)``, shared by the whole domain
(``PatchwiseParametricBasis``). The sparsity and the DOF count are the
classical ones. Every loss evaluation solves the nonlinear Galerkin system by
Newton (``GalerkinEllipticApproximationSpace``), the loss is the strong
residual of the PDE at sampled points, and the gradient reaches ``theta`` by
implicit differentiation at the Newton root, ``du/dtheta = -(dF/du)^-1
dF/dtheta``. The optimiser is dense ENG.

Compared, each in a fresh process (set-up and compilation included):

* the learned basis on the coarse mesh (3 seeds, the lowest training loss kept);
* the classical Q2 FEM on 24^3 and 32^3 cells, Newton-Krylov (FGMRES, the
  operator is not symmetric) preconditioned by geometric multigrid set up again
  on every Newton Jacobian (the reference), and by Jacobi. 32^3 peaks at about
  13 GB (0.35 MB per cell, measured).

The script then extrapolates, from the measured rate of the two finest
classical meshes and their measured memory per cell, the mesh, DOFs, memory
and time the classical FEM would need to reach the learned error.

Why ``eps = 0.05`` and not the 2D value 0.02 (measured, 4^3 cells, 300 ENG
epochs): a 4^3 cell is 0.25 wide, 12 layer widths at ``eps = 0.02``; the one
network multiplier then plateaus at an L2 error of 1.2e-2 (seed 1) or falls
into a wrong minimum, 4.3e-1, worse than the classical 3.6e-1 (seed 0). On
6^3 cells ``eps = 0.02`` trains (1.8e-1 -> 2.2e-3 in 100 epochs) but costs
270 s per seed, 13 minutes for three seeds. At ``eps = 0.05`` the 4^3 basis
trains for every seed, about 80 s each.

Coarsest multigrid level (measured, Krylov iterations per Newton step): at
``eps = 0.05`` every coarsening works, down to 2^3 cells (16^3 fine level: 5.5
with an 8^3 coarsest level, 6.5 with 4^3, 7 with 2^3); 4^3 is kept, the fastest.
At ``eps = 0.02`` the cycle needs a coarsest level of at least 6 cells per
direction (24^3: 7 with 6^3, 27 with 3^3; 16^3: 7 with 8^3, 23 with 4^3), less
than the 16 cells the same problem needs in 2D. A coarsest level with many
cells costs its dense factorisation (24^3 down to 12^3: 70 s and 10 GB).
"""

from __future__ import annotations

import concurrent.futures
import functools
import multiprocessing
import resource
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov, NewtonSolver
from scimba_jax.linear_approximation.solvers.preconditioners import (
    coloured_jacobi,
    per_solve,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    GalerkinEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)

# ── The problem ──────────────────────────────────────────────────────────────

DIM = 3
#: Layer width; 0.02 (the 2D value) does not train on 4^3 cells, see the module docstring.
EPS = 0.05
AMPLITUDE = 2.0
B = (1.0, 1.0, 1.0)
ORDER = 2


def u_exact(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The manufactured solution, a corner layer of width ``EPS`` at ``(1, 1, 1)``.

    Args:
        x: A point, ``(3,)``.

    Returns:
        ``u(x)``, shape ``()``.
    """
    return AMPLITUDE * scimba.xp.prod(x * (1.0 - scimba.xp.exp(-(1.0 - x) / EPS)))


def source(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``f = -eps Laplace(u) + b . grad(u) + u^3``, by automatic differentiation.

    Args:
        x: A point, ``(3,)``.

    Returns:
        ``f(x)``, shape ``()``.
    """
    laplacian = scimba.xp.trace(scimba.hessian(u_exact)(x))
    advection = scimba.xp.dot(scimba.xp.asarray(B), scimba.grad(u_exact)(x))
    return -EPS * laplacian + advection + u_exact(x) ** 3


def u_exact_fn(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """:func:`u_exact` with the ``(1,)`` shape ``l2_error`` expects."""
    return u_exact(x)[None]


@functools.lru_cache(maxsize=None)
def weak_model() -> AbstractPhysicalWeakModel:
    """The weak form, ``A = eps I``, ``b`` constant, ``c(u) = u^2``; built once.

    Built once so that every scheme carries the same closures: they sit in the
    scheme's static data, and a new closure would mean a new compilation.

    Returns:
        The model, homogeneous Dirichlet on every side.
    """
    form = NLEllipticWeakForm(
        dim=DIM,
        A=lambda x, u: EPS * scimba.xp.eye(DIM),
        b=lambda x, u: scimba.xp.asarray(B),
        c=lambda x, u: u[0] * u[0],
        f=source,
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )


class NonlinearResidual(InteriorResidual):
    """The strong residual ``-eps Laplace(u) + b . grad(u) + u^3 - f``."""

    def construct_residual(self, *vars: ParamScalarFunction) -> ParamScalarFunction:
        """The left-hand side of the PDE applied to ``u``.

        Args:
            *vars: The solution ``u``.

        Returns:
            ``-eps Laplace(u) + b . grad(u) + u^3``.
        """
        u = vars[0]
        b = scimba.xp.asarray(B)
        return -EPS * u.laplacian("x") + u.advection("x", lambda x: b) + u**3


class NonlinearModel(AbstractPhysicalModel):
    """The PDE as the training loss sees it: the interior residual only.

    The Dirichlet condition holds exactly (it is imposed on the DOFs), so no
    boundary residual is sampled.

    Args:
        domain: The unit cube.
    """

    def __init__(self, domain: HypercubeND):
        super().__init__(main_domain=domain)
        self.physical_residuals = {
            domain.get_label(): NonlinearResidual(
                domain=domain, model_type="x_dofsl", f_rhs=lambda x: source(x)[None]
            )
        }


# ── The spaces ──────────────────────────────────────────────────────────────

_IDENTITY = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def build_mesh(n_cells: int) -> Mesh:
    """The ``n_cells^3`` Cartesian mesh of the unit cube.

    Args:
        n_cells: Cells per direction.

    Returns:
        The mesh.
    """
    return Mesh(
        dim=DIM,
        n_cells=[n_cells] * DIM,
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * ORDER + 2),
        mapping=_IDENTITY,
    )


def lagrange(y, i, mesh):
    """The Q2 Lagrange functions of a cell."""
    return local_lagrange_basis(y, i, mesh, order=ORDER, out_dim=1)


def classical_scheme(n_cells: int) -> EllipticFEscheme:
    """The classical Q2 FEM scheme on ``n_cells^3`` cells.

    Args:
        n_cells: Cells per direction.

    Returns:
        The scheme.
    """
    variables = lagrange_space(build_mesh(n_cells), ORDER, by_logical=False)
    return EllipticFEscheme(weak_model(), variables)


#: Amplitude of the multiplier, ``m = exp(MULT_AMP tanh N)``: bounded and positive.
MULT_AMP = 6.0


def enriched(u, y, i, mesh):
    """``m_theta(x) L_k(x)``, ``u`` the network output at ``x``."""
    return lagrange(y, i, mesh) * scimba.xp.exp(MULT_AMP * scimba.xp.tanh(u[0]))


def learned_scheme(net: MLP, n_cells: int) -> EllipticFEscheme:
    """The same scheme, its Lagrange functions multiplied by the network.

    Args:
        net: The network ``N_theta``, ``R^3 -> R``.
        n_cells: Cells per direction.

    Returns:
        The scheme.
    """
    basis = PatchwiseParametricBasis(
        nb_basis=(ORDER + 1) ** DIM,
        out_dim=1,
        mesh=build_mesh(n_cells),
        patchwise_parametric_function=net,
        local_basis=enriched,
        basis_type="scalar",
        use_local_coords=False,
    )
    return EllipticFEscheme(weak_model(), VariablesFE(basis=basis, nb_variables=1))


# ── Solvers ─────────────────────────────────────────────────────────────────

TOL = 1e-8
#: Fewest cells per direction of the coarsest multigrid level (measured, module docstring).
COARSEST = 4


def multigrid_levels(n_cells: int, coarsest: int = COARSEST) -> int:
    """Number of levels when halving ``n_cells`` while it stays even and >= ``coarsest``.

    Args:
        n_cells: Cells per direction of the finest level.
        coarsest: Fewest cells per direction allowed on the coarsest level.

    Returns:
        The number of levels, the finest included, at least 2.
    """
    n_levels = 1
    while n_cells % 2 == 0 and n_cells // 2 >= coarsest:
        n_levels, n_cells = n_levels + 1, n_cells // 2
    return max(n_levels, 2)


def multigrid_solver(n_cells: int, coarsest: int = COARSEST) -> NewtonKrylov:
    """Newton-Krylov (FGMRES), preconditioned by multigrid set up on each Jacobian.

    ``per_solve`` with ``rebuild_preconditioner=True``: at every Newton step the
    cycle is set up again on that step's element matrices (finest level) and
    their Galerkin projections (coarse levels), so it follows the
    linearisation of ``u^3``.

    Args:
        n_cells: Cells per direction of the finest level.
        coarsest: Fewest cells per direction of the coarsest level.

    Returns:
        The solver.
    """
    hierarchy = build_hierarchy_structured(
        lambda counts: classical_scheme(int(counts[0])),
        (n_cells,) * DIM,
        multigrid_levels(n_cells, coarsest),
        coarse_blocks="galerkin",
    )
    cycle = MG(hierarchy, DampedJacobiSmoother(omega=0.6), setup=False)
    return NewtonKrylov(
        tol=TOL,
        cg_solver="fgmres:30",
        preconditioner=per_solve(cycle),
        rebuild_preconditioner=True,
        max_iter_linear=500,
    )


def jacobi_solver(scheme: EllipticFEscheme) -> NewtonKrylov:
    """Newton-Krylov (FGMRES), Jacobi on the diagonal of each Newton Jacobian.

    Args:
        scheme: The scheme (its colouring is computed once).

    Returns:
        The solver.
    """
    return NewtonKrylov(
        tol=TOL,
        cg_solver="fgmres:30",
        preconditioner=coloured_jacobi(scheme, per_solve=True),
        rebuild_preconditioner=True,
        max_iter_linear=5000,
    )


def direct_solver() -> NewtonSolver:
    """Newton with the assembled Jacobian and a dense LU (small systems)."""
    return NewtonSolver(max_iter=30, tol=TOL)


# ── Training ────────────────────────────────────────────────────────────────

N_CELLS_LEARNED = 4
HIDDEN = [8, 10, 8]
N_EPOCHS = 60
N_COLLOC = 4000
SEEDS = (0, 1, 2)
#: ENG damping; 1e-3 stalls on this problem (measured), 1e-2 does not.
ENG_REGULARIZATION = 2.5e-3
#: Points of the ENG line-search grid, steps 1 to 2^-4: each is a Newton solve,
#: and the default 10 (down to 2^-9) costs 42 ms per epoch against 30, same errors.
ENG_LINE_SEARCH_STEPS = 6


def training_solver() -> NewtonSolver:
    """The Newton solve inside the loss: assembled Jacobian, dense LU, warm-started.

    Measured on the 2D version of this problem (8x8 cells, 289 DOFs, 100 to
    300 epochs, same seeds): Newton-Krylov (BiCGSTAB or GMRES, Jacobi) gives the same training
    at 94 to 114 ms per epoch against 50 ms for the LU; a loose tolerance
    (1e-6) changes nothing; Eisenstat-Walker forcing makes Newton diverge as
    the basis changes; one warm Newton step per epoch stalls (biased gradient)
    and two are 20 % faster with the same final error. A warm start with a
    tolerance keeps the iteration count adaptive (5 steps cold, about 2 warm)
    and the gradient exact at the root.

    Returns:
        The solver.
    """
    return NewtonSolver(max_iter=30, tol=1e-8)


def build_net(key) -> MLP:
    """The network ``N_theta``, its last layer zero: ``m = 1``, the classical space.

    Args:
        key: PRNG key of the initialisation.

    Returns:
        The network.
    """
    net = MLP(in_size=DIM, out_size=1, hidden_sizes=HIDDEN, key=key)
    last = net.layers[-1]
    last.weight = scimba.xp.zeros_like(last.weight)
    last.bias = scimba.xp.zeros_like(last.bias)
    return net


def learned_space(net: MLP) -> GalerkinEllipticApproximationSpace:
    """The space whose DOFs are the Newton root of the learned scheme.

    Args:
        net: The network of the multiplier.

    Returns:
        The space, each solve starting where the previous step ended.
    """
    return GalerkinEllipticApproximationSpace(
        dims={"x": DIM, "dofsl": 1},
        list_assemblers=[learned_scheme(net, N_CELLS_LEARNED)],
        model_type="x_dofsl",
        newton_kwargs={"solver": training_solver()},
        warm_start=True,
    )


def train(seed: int) -> tuple[GalerkinEllipticApproximationSpace, float, int]:
    """Train the multiplier by ENG, the loss being the strong residual.

    Args:
        seed: Seed of the network and of the collocation points.

    Returns:
        ``(space of the best loss, best loss, number of trained parameters)``.
    """
    key, net_key = scimba.random.split(scimba.random.key(seed))
    space = learned_space(build_net(net_key))
    domain = HypercubeND([(0.0, 1.0)] * DIM, is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain)], bc=False)
    projector = Projector(
        NonlinearModel(domain),
        space,
        sampler,
        optimizer="ENG",
        matrix_regularization=ENG_REGULARIZATION,
        nb_max_steps=ENG_LINE_SEARCH_STEPS,
    )
    one_step = projector.build_one_step_optim(N_COLLOC, persistent=True)
    optimizer = projector.optimizer
    best_space, best_loss = space, np.inf
    for _ in range(N_EPOCHS):
        loss, space, key, optimizer = one_step(space, key, optimizer)
        loss = float(loss["total"])
        if loss < best_loss:
            best_space, best_loss = space, loss
    return best_space, best_loss, int(optimizer.n_theta)


# ── Measurements, each in a fresh process ─────────────────────────────────────


def peak_memory_mb() -> float:
    """Peak resident memory of this process, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def relative_error(scheme: EllipticFEscheme) -> float:
    """Relative L2 error of a solved scheme against the exact solution."""
    return float(l2_error(assembler=scheme, u_exact_fn=u_exact_fn, relative=True))


def measure_learned(seed: int) -> dict:
    """Train one seed, then solve tightly on the trained basis.

    Args:
        seed: The seed.

    Returns:
        The row of the table.
    """
    t0 = time.perf_counter()
    space, loss, n_theta = train(seed)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    solved, report = EllipticFEscheme.solve(
        space.assemblers[0], solver=direct_solver(), return_report=True
    )
    scimba.block_until_ready(solved.variables.dofsl)
    t_solve = time.perf_counter() - t0
    return {
        "method": f"learned basis, seed {seed}",
        "n_cells": N_CELLS_LEARNED,
        "n_dofs": solved.variables.ndof_linear,
        "error": relative_error(solved),
        "t_setup": t_train,
        "t_solve": t_solve,
        "newton": int(report.n_iter),
        "krylov": 0,
        "memory": peak_memory_mb(),
        "loss": loss,
        "n_theta": n_theta,
    }


def measure_classical(n_cells: int, method: str) -> dict:
    """Solve the classical Q2 FEM, set-up and solve timed separately.

    Args:
        n_cells: Cells per direction.
        method: ``"LU"``, ``"MG"`` or ``"Jacobi"``.

    Returns:
        The row of the table.
    """
    t0 = time.perf_counter()
    scheme = classical_scheme(n_cells)
    if method == "LU":
        solver = direct_solver()
    elif method == "MG":
        solver = multigrid_solver(n_cells)
    else:
        solver = jacobi_solver(scheme)
    t_setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    solved, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
    scimba.block_until_ready(solved.variables.dofsl)
    t_solve = time.perf_counter() - t0
    if not bool(report.converged):
        print(f"  [warning] {method} at {n_cells} cells did not converge", flush=True)
    return {
        "method": f"classical, Newton + {method}",
        "n_cells": n_cells,
        "n_dofs": solved.variables.ndof_linear,
        "error": relative_error(solved),
        "t_setup": t_setup,
        "t_solve": t_solve,
        "newton": int(report.n_iter),
        "krylov": int(report.n_linear),
        "memory": peak_memory_mb(),
    }


def in_fresh_process(fn: Callable, *args: Any) -> Any:
    """``fn(*args)`` in a new Python process: it pays its own set-up and compilation.

    Args:
        fn: A module-level function.
        *args: Its arguments.

    Returns:
        What ``fn`` returns.
    """
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=context) as pool:
        return pool.submit(fn, *args).result()


def print_row(row: dict) -> None:
    """One line of the comparison table."""
    krylov = (
        f"{row['krylov'] / max(row['newton'], 1):6.1f}" if row["krylov"] else "     -"
    )
    print(
        f"{row['method']:28s} {row['n_cells']:4d}^3 {row['n_dofs']:7d} "
        f"{row['error']:9.2e} {row['t_setup']:7.1f} {row['t_solve']:7.2f} "
        f"{row['newton']:3d} {krylov} {row['memory']:7.0f}",
        flush=True,
    )


#: Classical meshes of the reference (32^3 peaks at about 13 GB).
CLASSICAL_CELLS = (24, 32)


def total_time(row: dict) -> float:
    """Set-up plus solve of a row, in s."""
    return row["t_setup"] + row["t_solve"]


def extrapolate(coarse: dict, fine: dict, target_error: float) -> dict:
    """What the classical FEM would need to reach ``target_error``.

    The error follows ``h^p``, the memory is affine in the number of cells and
    the time a power of it, each fitted on the two measured rows.

    Args:
        coarse: A measured classical row.
        fine: A finer one, same solver.
        target_error: The error to reach.

    Returns:
        ``{"rate", "n_cells", "n_dofs", "memory", "mb_per_cell", "time"}``.
    """
    n0, n1 = coarse["n_cells"], fine["n_cells"]
    rate = np.log(coarse["error"] / fine["error"]) / np.log(n1 / n0)
    n_cells = n1 * (fine["error"] / target_error) ** (1.0 / rate)
    mb_per_cell = (fine["memory"] - coarse["memory"]) / (n1**DIM - n0**DIM)
    t_exponent = np.log(total_time(fine) / total_time(coarse)) / np.log(
        n1**DIM / n0**DIM
    )
    return {
        "rate": rate,
        "n_cells": n_cells,
        "n_dofs": (ORDER * n_cells + 1) ** DIM,
        "memory": fine["memory"] + mb_per_cell * (n_cells**DIM - n1**DIM),
        "mb_per_cell": mb_per_cell,
        "time": total_time(fine) * (n_cells / n1) ** (DIM * t_exponent),
    }


def main() -> None:
    """Learned basis against classical FEM, every row measured cold."""
    print(__doc__.splitlines()[0])
    print(
        f"eps = {EPS}, Q{ORDER}, learned basis on {N_CELLS_LEARNED}^3 cells, "
        f"MLP {HIDDEN}, {N_EPOCHS} ENG epochs, {N_COLLOC} points"
    )
    print(
        "time: set-up (training for the learned basis) and solve, in s, "
        "compilation included; Krylov: iterations per Newton step; memory: "
        "peak of the process, MB\n"
    )
    header = (
        f"{'method':28s} {'mesh':>6s} {'DOFs':>7s} {'L2 error':>9s} "
        f"{'set-up':>7s} {'solve':>7s} {'Nwt':>3s} {'Krylov':>6s} {'memory':>7s}"
    )
    print(header)
    print("-" * len(header))
    learned = []
    for seed in SEEDS:
        row = in_fresh_process(measure_learned, seed)
        learned.append(row)
        print_row(row)
    print(
        f"  (trained parameters: {learned[0]['n_theta']}; best training losses: "
        + ", ".join(f"{r['loss']:.1e}" for r in learned)
        + ")"
    )
    rows = []
    for n_cells in CLASSICAL_CELLS:
        for method in ("MG", "Jacobi"):
            rows.append(in_fresh_process(measure_classical, n_cells, method))
            print_row(rows[-1])

    # The seed kept is the one of the lowest training loss: no reference needed.
    best = min(learned, key=lambda r: r["loss"])
    t_learned = total_time(best)
    print()
    multigrid = [r for r in rows if r["method"].endswith("MG")]
    matching = [r for r in rows if r["error"] <= best["error"]]
    if matching:
        ref = min(matching, key=total_time)
        print(
            f"Equal error: the classical FEM needs {ref['n_cells']}^3 cells "
            f"({ref['n_dofs']} DOFs, {ref['method']}), {total_time(ref):.1f} s, "
            f"{ref['memory']:.0f} MB."
        )
    else:
        ext = extrapolate(multigrid[-2], multigrid[-1], best["error"])
        print(
            f"Equal error: no measured classical mesh reaches {best['error']:.1e}. "
            f"Extrapolated from the multigrid rows at {multigrid[-2]['n_cells']}^3 "
            f"and {multigrid[-1]['n_cells']}^3 (rate h^{ext['rate']:.1f}, "
            f"{ext['mb_per_cell']:.2f} MB per cell): {ext['n_cells']:.0f}^3 cells, "
            f"{ext['n_dofs']:.2e} DOFs, about {ext['memory'] / 1e3:.0f} GB and "
            f"{ext['time']:.0f} s."
        )
    in_time = [r for r in rows if total_time(r) <= t_learned]
    if in_time:
        fast = min(in_time, key=lambda r: r["error"])
        print(
            f"Equal time ({t_learned:.0f} s): the classical FEM reaches "
            f"{fast['error']:.1e} ({fast['n_cells']}^3 cells, {fast['method']}, "
            f"{total_time(fast):.1f} s, {fast['memory']:.0f} MB)."
        )
        if fast["error"] > best["error"]:
            print(
                "In that time no classical mesh that fits here reaches the "
                "learned error."
            )
        else:
            print(
                "For one solve of this problem the classical multigrid is the "
                "faster route. The trained basis can pay only if it is reused "
                "(not measured here) or when the fine mesh does not fit in memory."
            )
    print(
        f"Memory: the learned basis peaks at {best['memory'] / 1e3:.1f} GB "
        f"(training included), the finest classical mesh measured at "
        f"{max(r['memory'] for r in rows) / 1e3:.1f} GB."
    )


if __name__ == "__main__":
    main()
