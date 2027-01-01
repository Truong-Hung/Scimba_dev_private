r"""Degrees of freedom and time to reach a given error, from dimension 1 to 5.

The same regression, :math:`u(x) = \sin(\sum_i x_i)` on :math:`[0, 1]^d`
(``TARGET="sin_sum"``) or :math:`\prod_i \sin(\pi x_i)` (``TARGET="prod_sin"``),
is approximated by three methods:

* a finite element space :math:`\mathbb{Q}_p` (p = 2 and 3) on :math:`n^d` cells,
  with the exact :math:`L^2` projection: the global mass matrix is assembled and
  inverted by a direct factorization (dense Cholesky, sparse LU beyond 20 000 dofs);
* a Gaussian radial basis function interpolation on :math:`N` Halton centres,
  by a direct solve of the collocation (Gram) matrix;
* a multilayer perceptron fitted by energy natural gradient (ENG).

No PDE is involved: the question is the size of the approximation space and the
time needed to reach a relative :math:`L^2` error of ``1e-3`` (and ``1e-4``).

For each (method, dimension) the script looks for the smallest configuration
that reaches the target, then measures it again from a cold start:

1. **Search** (untimed): sizes are tried in increasing order and the first one
   under the target is kept. FEM: the number of cells per axis ``n``. RBF: the
   number of centres ``N``, each with the best of a few bandwidths. PINN: the
   width of two hidden layers, each with 1000, 2000 and 4000 collocation points, trained in chunks of 20 epochs and stopped
   as soon as the target is met.
2. **Timing**: the kept configuration is run again after ``scimba.clear_caches()``.
   The time includes compilation and excludes the error evaluation. For the
   network it is the training time for the number of epochs the search needed.

The error is the relative :math:`L^2` error on the same fixed Monte-Carlo test
points for the three methods. A method that cannot reach the target within the
budget (memory, degrees of freedom or time) is recorded as such.

Run:  ``python curse_of_dimensionality.py``. Environment variables:
``DIMS`` (default ``1,2,3,4,5``), ``TARGET``, ``METHODS`` (default
``fem2,fem3,rbf,pinn``; also ``pinn10x4``), ``TOLS`` (default ``1e-3,1e-4``),
``PLOT_ONLY`` (redraw the figures from the CSV). A run replaces only the rows of
its (method, dimension) pairs in the CSV.
"""

from __future__ import annotations

import csv
import functools
import math
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as sparse_linalg
from scipy.stats import qmc

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.function_approximator.function_approximator import (
    FunctionApproximator,
)

HERE = Path(__file__).resolve().parent
DIMS = tuple(int(d) for d in os.environ.get("DIMS", "1,2,3,4,5").split(","))
TARGET = os.environ.get("TARGET", "sin_sum")
METHODS = tuple(os.environ.get("METHODS", "fem2,fem3,rbf,pinn").split(","))
TOLS = tuple(float(t) for t in os.environ.get("TOLS", "1e-3,1e-4").split(","))
N_TEST = 20000

# Budgets: a method that needs more is recorded as "budget".
MAX_FEM_DOFS = 2_000_000
MAX_FEM_GB = float(
    os.environ.get("MAX_FEM_GB", "4.0")
)  # estimated peak of the cell-local mass assembly
MAX_RBF_CENTRES = 8192
MAX_PINN_PARAMS = 6000
SEARCH_SECONDS = 900.0  # per (method, dimension)

FEM_CELLS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
RBF_CENTRES = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
RBF_SIGMAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0)
PINN_WIDTHS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96)  # two hidden layers each
FIXED_HIDDEN = (10, 10, 10, 10)  # the fixed network "pinn10x4"
PINN_COLLOC = (1000, 2000, 4000)  # collocation points per epoch
PINN_CHUNK, PINN_MAX_EPOCHS = 20, 400


def u_sin_sum(x):
    """``sin(sum_i x_i)`` on points of shape ``(..., d)``, shape ``(..., 1)``."""
    return scimba.xp.sin(scimba.xp.sum(x, axis=-1, keepdims=True))


def u_prod_sin(x):
    """``prod_i sin(pi x_i)`` on points of shape ``(..., d)``, shape ``(..., 1)``."""
    return scimba.xp.prod(scimba.xp.sin(scimba.xp.pi * x), axis=-1, keepdims=True)


FRONT_STEEPNESS = 20.0  # the front is about 0.2 wide, whatever the dimension


def u_sin_front(x):
    """``sin(sum_i x_i) * sigmoid(k (x . n2 - c))``, shape ``(..., 1)``.

    ``n2`` is the unit vector of alternating signs, a direction other than the
    diagonal of the sine (for ``d = 1`` it is the same direction); ``c`` centres
    the front in the cube.
    """
    dim = x.shape[-1]
    signs = scimba.xp.where(scimba.xp.arange(dim) % 2 == 0, 1.0, -1.0)
    n2 = signs / scimba.xp.sqrt(dim)
    centre = 0.5 * scimba.xp.sum(n2)
    front = scimba.nn.sigmoid(FRONT_STEEPNESS * (x @ n2 - centre))[..., None]
    return u_sin_sum(x) * front


U_EXACT = {"sin_sum": u_sin_sum, "prod_sin": u_prod_sin, "sin_front": u_sin_front}[
    TARGET
]


def relative_error(prediction, truth):
    """Relative L2 error on the test points (Monte-Carlo estimate)."""
    return float(
        scimba.xp.linalg.norm(prediction - truth) / scimba.xp.linalg.norm(truth)
    )


def test_points(dim):
    """The fixed uniform test points of one dimension, shared by all methods."""
    key = scimba.random.key(12345 + dim)
    return scimba.random.uniform(key, (N_TEST, dim))


# ══════════════════════════════════════════════════════════════════════════════
# Finite elements: exact L2 projection on Q_p, n^d cells
# ══════════════════════════════════════════════════════════════════════════════

_IDENTITY = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def fem_variables(dim, n_cells, order):
    """The ``Q_order`` space on the cartesian mesh of ``n_cells`` cells per axis."""
    mesh = Mesh(
        dim=dim,
        n_cells=[n_cells] * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=2 * order + 2),
        mapping=_IDENTITY,
    )
    return lagrange_space(mesh, order, by_logical=False)


def fem_memory_gb(dim, n_cells, order):
    """A rough peak of the cell-local mass assembly, ``cells x quad x basis``."""
    n_quad = (math.ceil((2 * order + 2 + 1) / 2)) ** dim
    return 8.0 * 4 * n_cells**dim * n_quad * (order + 1) ** dim / 1e9


@scimba.jit
def _local_system(variables):
    """The cell-local masses ``(c, b, b)`` and right-hand sides ``(c, b, 1)``."""
    return VariablesFE._local_mass_and_rhs(variables, U_EXACT)


DENSE_MAX = 20000  # a dense Cholesky factorization up to this many dofs


def fem_direct_solve(variables):
    """Assemble the global mass matrix and invert it with a direct factorization.

    Dense Cholesky when the matrix is small enough, sparse LU otherwise.

    Args:
        variables: The finite element space.

    Returns:
        The dofs, ``(n_nodes, 1)``.
    """
    mass_locals, rhs_locals = _local_system(variables)
    connectivity = np.asarray(variables.connectivity)
    n_nodes = int(variables.n_nodes_total)
    rows = np.repeat(connectivity[:, :, None], connectivity.shape[1], axis=2)
    cols = np.repeat(connectivity[:, None, :], connectivity.shape[1], axis=1)
    mass = sparse.coo_matrix(
        (np.asarray(mass_locals).ravel(), (rows.ravel(), cols.ravel())),
        shape=(n_nodes, n_nodes),
    ).tocsc()
    rhs = np.bincount(
        connectivity.ravel(), weights=np.asarray(rhs_locals).ravel(), minlength=n_nodes
    )
    if n_nodes <= DENSE_MAX:
        factor = linalg.cho_factor(mass.toarray(), overwrite_a=True)
        solution = linalg.cho_solve(factor, rhs)
    else:
        solution = sparse_linalg.splu(mass).solve(rhs)
    return scimba.xp.asarray(solution)[:, None]


def _one(x):
    """The reaction coefficient ``c = 1`` of the mass form."""
    return scimba.xp.ones(())


def _source(x):
    """The target as a scalar source ``x -> u(x)`` of one point."""
    return U_EXACT(x)[0]


@functools.lru_cache(maxsize=None)
def _mass_model(dim):
    """The weak model of the projection, ``(u, v) = (f, v)``."""
    return AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim, c=_one, f=_source)
    )


def fem_mg_solve(dim, n_cells, order):
    """Conjugate gradient on the mass matrix, preconditioned by a multigrid cycle.

    Returns ``None`` when the mesh cannot be coarsened (``n_cells`` odd or 1) or
    when the hierarchy does not fit in memory (see below).
    """
    # Measured: the setup of the hierarchy is killed by the system (memory) at
    # Q3 in dimension 4 with 2 cells per axis, where the direct and the Jacobi
    # solves take under 1 GB. It is not tried from there on.
    if order >= 3 and dim >= 4:
        return None
    n_levels, cells = 1, n_cells
    while cells % 2 == 0 and cells // 2 >= 1 and cells > 1:
        n_levels, cells = n_levels + 1, cells // 2
    if n_levels < 2:
        return None
    model = _mass_model(dim)

    def scheme_of(counts):
        counts = int(np.atleast_1d(counts)[0])
        return EllipticFEscheme(model, fem_variables(dim, counts, order))

    scheme = scheme_of(n_cells)
    preconditioner = MG(
        build_hierarchy_structured(scheme_of, (n_cells,) * dim, n_levels),
        DampedJacobiSmoother(omega=0.6),
        nu_pre=2,
        nu_post=2,
    )
    solver = LinearKrylov(
        tol=1e-10, cg_solver="fcg", preconditioner=preconditioner, max_iter_linear=200
    )
    return EllipticFEscheme.solve(scheme, solver=solver).variables


FEM_SOLVERS = ("direct", "jacobi", "mg")
DIRECT_MAX_DOFS = 40000  # beyond, the factorization is not tried


def fem_run(dim, n_cells, order, x_test, u_test, timed=False, solver="direct"):
    """Project ``u`` on ``Q_order``; the error, the dofs and the projection time.

    The solver inverts the mass matrix: ``"direct"`` assembles it and factorizes
    it, ``"jacobi"`` is the conjugate gradient preconditioned by the diagonal
    (the infrastructure's ``mass="cg"`` projection), ``"mg"`` the conjugate
    gradient preconditioned by one multigrid cycle. The time includes the
    cell-local masses and the setup of the solver; ``None`` for the time when the
    solver does not apply.
    """
    if timed:
        scimba.clear_caches()
    start = time.perf_counter()
    if solver == "mg":
        variables = fem_mg_solve(dim, n_cells, order)
        if variables is None:
            return float("nan"), 0, None
    else:
        variables = fem_variables(dim, n_cells, order)
        if solver == "jacobi":
            variables.project_jit(U_EXACT)
        elif variables.n_nodes_total > DIRECT_MAX_DOFS:
            return float("nan"), 0, None
        else:
            variables.dofsl = fem_direct_solve(variables)
    scimba.block_until_ready(variables.dofsl)
    seconds = time.perf_counter() - start
    error = relative_error(variables.evaluate(x_test), u_test)
    return error, int(variables.ndof_linear), seconds


def fem_fastest(dim, n_cells, order, x_test, u_test):
    """The fastest cold solver among those that apply, and every time.

    Returns:
        ``(error, dofs, seconds, name, all_times)``.
    """
    results = {}
    for solver in FEM_SOLVERS:
        error, dofs, seconds = fem_run(
            dim, n_cells, order, x_test, u_test, timed=True, solver=solver
        )
        if seconds is not None:
            results[solver] = (error, dofs, seconds)
    best = min(results, key=lambda name: results[name][2])
    error, dofs, seconds = results[best]
    times = ", ".join(f"{name} {r[2]:.2f}s" for name, r in results.items())
    return error, dofs, seconds, best, times


def search_fem(dim, order, x_test, u_test, tols):
    """Smallest ``n`` per tolerance; ``{tol: (n, error, dofs) or reason}``."""
    found, started = {}, time.perf_counter()
    for n in FEM_CELLS:
        dofs = (order * n + 1) ** dim
        if dofs > MAX_FEM_DOFS or fem_memory_gb(dim, n, order) > MAX_FEM_GB:
            reason = "budget"
            break
        if time.perf_counter() - started > SEARCH_SECONDS:
            reason = "time"
            break
        error, dofs, _ = fem_run(dim, n, order, x_test, u_test, solver="jacobi")
        print(f"    fem Q{order} n={n:3d} dofs={dofs:9d} error={error:.2e}", flush=True)
        for tol in tols:
            if tol not in found and error <= tol:
                found[tol] = (n, error, dofs)
        if len(found) == len(tols):
            return found
    else:
        reason = "budget"
    return {tol: found.get(tol, reason) for tol in tols}


# ══════════════════════════════════════════════════════════════════════════════
# Radial basis functions: Gaussian interpolation on Halton centres
# ══════════════════════════════════════════════════════════════════════════════


@scimba.jit
def _rbf_fit(centres, sigma, values):
    """The coefficients of the Gaussian interpolant (a dense solve)."""
    kernel = GaussianKernel(sigma)
    # Row blocks: the intermediates of a large Gram matrix stay small.
    gram = scimba.lax.map(
        lambda x: scimba.vmap(lambda y: kernel(x, y))(centres), centres, batch_size=256
    )
    diagonal = scimba.xp.arange(centres.shape[0])
    gram = scimba.at(gram)[diagonal, diagonal].add(1e-10)
    return scimba.xp.linalg.solve(gram, values)


@scimba.jit
def _rbf_evaluate(centres, sigma, coefficients, points):
    """The interpolant at ``points``."""
    kernel = GaussianKernel(sigma)
    return scimba.lax.map(
        lambda x: scimba.vmap(lambda y: kernel(x, y))(centres) @ coefficients,
        points,
        batch_size=256,
    )


def rbf_centres(dim, n_centres):
    """``n_centres`` Halton points of the unit cube."""
    return scimba.xp.asarray(qmc.Halton(d=dim, scramble=False).random(n_centres))


def rbf_run(dim, n_centres, sigma, x_test, u_test, timed=False):
    """Fit and evaluate one interpolant; the error and the fit time."""
    if timed:
        scimba.clear_caches()
    centres = rbf_centres(dim, n_centres)
    values = U_EXACT(centres)
    start = time.perf_counter()
    coefficients = _rbf_fit(centres, scimba.xp.asarray(sigma), values)
    scimba.block_until_ready(coefficients)
    seconds = time.perf_counter() - start
    prediction = _rbf_evaluate(centres, scimba.xp.asarray(sigma), coefficients, x_test)
    return relative_error(prediction, u_test), seconds


def search_rbf(dim, x_test, u_test, tols):
    """Smallest ``N`` (best bandwidth) per tolerance."""
    found, started, reason = {}, time.perf_counter(), "budget"
    for n_centres in RBF_CENTRES:
        if n_centres > MAX_RBF_CENTRES:
            break
        if time.perf_counter() - started > SEARCH_SECONDS:
            reason = "time"
            break
        best = min(
            (rbf_run(dim, n_centres, s, x_test, u_test)[0], s) for s in RBF_SIGMAS
        )
        error, sigma = best
        print(f"    rbf N={n_centres:5d} sigma={sigma} error={error:.2e}", flush=True)
        for tol in tols:
            if tol not in found and error <= tol:
                found[tol] = (n_centres, sigma, error)
        if len(found) == len(tols):
            return found
    return {tol: found.get(tol, reason) for tol in tols}


# ══════════════════════════════════════════════════════════════════════════════
# Network: an MLP fitted by energy natural gradient
# ══════════════════════════════════════════════════════════════════════════════


def pinn_setup(dim, hidden, key):
    """The projector of the regression ``u_theta = u``, with an MLP of ``hidden`` layers."""
    domain = HypercubeND([(0.0, 1.0)] * dim, is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(domain)], model_type="x", bc=False)
    network = MLP(in_size=dim, out_size=1, hidden_sizes=list(hidden), key=key)
    model = FunctionApproximator(
        main_domain=domain, size=1, model_type="x", f_rhs=U_EXACT
    )
    space = ApproximationSpace({"x": 1}, [(network, "vec", 1)], model_type="x")
    return Projector(model, space, sampler, optimizer="ENG"), space


def pinn_error(projector, x_test, u_test):
    """The relative error of the current network on the test points."""
    network = projector.space.models[0]
    return relative_error(scimba.vmap(network)(x_test), u_test)


def pinn_train(dim, hidden, n_colloc, n_epochs, x_test, u_test, chunk, tols, timed):
    """Train in chunks; the error after each, or one timed run of ``n_epochs``.

    Args:
        dim: Dimension.
        hidden: Sizes of the hidden layers.
        n_colloc: Collocation points per epoch.
        n_epochs: Epochs to run (the cap when searching, the exact count when timed).
        x_test: Test points.
        u_test: Reference values at the test points.
        chunk: Epochs per chunk when searching; ignored when timed.
        tols: Tolerances, to stop as soon as the smallest one is met.
        timed: Whether to run ``n_epochs`` in one call from a cold start.

    Returns:
        ``(history, n_params, seconds)``: ``history`` lists ``(epochs, error, loss)``.
    """
    key = scimba.random.key(0)
    key, net_key = scimba.random.split(key)
    if timed:
        scimba.clear_caches()
    projector, space = pinn_setup(dim, hidden, net_key)
    n_params = int(space.ndof)
    if timed:
        start = time.perf_counter()
        key, projector = projector.project(key, space, n_epochs, n_colloc)
        scimba.block_until_ready(projector.space.models[0])
        return [], n_params, time.perf_counter() - start
    history, done = [], 0
    while done < n_epochs:
        key, projector = projector.project(
            key, projector.space, chunk, n_colloc, tqdm_leave=False
        )
        done += chunk
        loss = float(projector.best_loss["total"])
        history.append((done, pinn_error(projector, x_test, u_test), loss))
        if history[-1][1] <= min(tols):
            break
    return history, n_params, 0.0


def mlp_params(dim, hidden):
    """The number of parameters of an MLP ``dim -> hidden -> 1``."""
    sizes = (dim, *hidden, 1)
    return sum((m + 1) * n for m, n in zip(sizes[:-1], sizes[1:]))


def search_pinn(dim, x_test, u_test, tols, architectures):
    """Smallest architecture per tolerance, with every point count that reaches it.

    Every number of collocation points of ``PINN_COLLOC`` is tried on an
    architecture. The candidates of a
    tolerance are the ``(n_colloc, n_params, epochs, error)`` that reached it; the
    timing step keeps the fastest.
    """
    found, started, reason = {}, time.perf_counter(), "budget"
    for hidden in architectures:
        n_params = mlp_params(dim, hidden)
        if n_params > MAX_PINN_PARAMS:
            break
        candidates = {}
        for n_colloc in PINN_COLLOC:
            if time.perf_counter() - started > SEARCH_SECONDS:
                return {tol: found.get(tol, "time") for tol in tols}
            history, n_params, _ = pinn_train(
                dim, hidden, n_colloc, PINN_MAX_EPOCHS, x_test, u_test,
                PINN_CHUNK, tols, timed=False,
            )  # fmt: skip
            best = min(entry[1] for entry in history)
            print(
                f"    pinn hidden={hidden} params={n_params:5d} colloc={n_colloc:6d} "
                f"error={best:.2e} loss={history[-1][2]:.1e} ({history[-1][0]} epochs)",
                flush=True,
            )
            for tol in tols:
                reached = [(entry[0], entry[1]) for entry in history if entry[1] <= tol]
                if reached:
                    epochs, error = reached[0]
                    candidates.setdefault(tol, []).append(
                        (n_colloc, n_params, epochs, error)
                    )
        for tol, options in candidates.items():
            found.setdefault(tol, (hidden, options))
        if len(found) == len(tols):
            return found
    return {tol: found.get(tol, reason) for tol in tols}


# ══════════════════════════════════════════════════════════════════════════════
# Driver
# ══════════════════════════════════════════════════════════════════════════════

FIELDS = [
    "target",
    "method",
    "dim",
    "tol",
    "status",
    "dofs",
    "seconds",
    "error",
    "detail",
]


def measure(method, dim, tols, x_test, u_test):
    """The rows of one (method, dimension): search, then the cold timing."""
    rows = []
    if method.startswith("fem"):
        order = int(method[3])
        found = search_fem(dim, order, x_test, u_test, tols)
    elif method == "rbf":
        found = search_rbf(dim, x_test, u_test, tols)
    elif method == "pinn10x4":
        found = search_pinn(dim, x_test, u_test, tols, [FIXED_HIDDEN])
    else:
        found = search_pinn(dim, x_test, u_test, tols, [(w, w) for w in PINN_WIDTHS])
    for tol, result in found.items():
        row = {"target": TARGET, "method": method, "dim": dim, "tol": tol}
        if isinstance(result, str):
            rows.append({**row, "status": result})
            continue
        if method.startswith("fem"):
            n, _, dofs = result
            error, dofs, seconds, best, times = fem_fastest(
                dim, n, order, x_test, u_test
            )
            detail = f"n={n} fastest={best} ({times})"
        elif method == "rbf":
            n_centres, sigma, _ = result
            error, seconds = rbf_run(dim, n_centres, sigma, x_test, u_test, timed=True)
            dofs, detail = n_centres, f"sigma={sigma}"
        else:
            hidden, options = result
            dofs = options[0][1]
            timings = []
            for n_colloc, _, n_epochs, _ in options:
                _, _, seconds = pinn_train(
                    dim, hidden, n_colloc, n_epochs, x_test, u_test, 0, tols, timed=True
                )
                timings.append((seconds, n_colloc, n_epochs))
            seconds, n_colloc, n_epochs = min(timings)
            error = float("nan")
            every = ", ".join(f"{c} pts/{e} ep/{t:.2f}s" for t, c, e in timings)
            detail = (
                f"hidden={hidden} colloc={n_colloc} epochs={n_epochs} (all: {every})"
            )
        rows.append(
            {**row, "status": "ok", "dofs": dofs, "seconds": seconds,
             "error": error, "detail": detail}
        )  # fmt: skip
        print(
            f"  -> {method} d={dim} tol={tol:g}: dofs={dofs} {seconds:.1f}s {detail}",
            flush=True,
        )
    return rows


def load_rows(path, drop):
    """The rows of an earlier run, except those of the (method, dim) run again."""
    if not path.exists():
        return []
    with open(path, newline="") as file:
        old = list(csv.DictReader(file))
    for row in old:
        row["dim"], row["tol"] = int(row["dim"]), float(row["tol"])
    return [row for row in old if (row["method"], row["dim"]) not in drop]


# ══════════════════════════════════════════════════════════════════════════════
# Table mode: what each method reaches in a time budget, one row per dimension
# ══════════════════════════════════════════════════════════════════════════════

TABLE_TOL = float(os.environ.get("TABLE_TOL", "1e-3"))
TABLE_BUDGET = float(os.environ.get("TABLE_BUDGET", "150"))  # seconds, cold start
RBF_TABLE_CENTRES = (*RBF_CENTRES, 12000, 16000, 20000, 24000)
RBF_SWEEP_UP_TO = 4096  # the bandwidth is chosen up to here, then kept


def table_fem(dim, x_test, u_test):
    """``Q_3`` on ``n^d`` cells until the target, or until the budget is out.

    The solver is the fastest of the direct inversion and the Jacobi conjugate
    gradient. The row is the last configuration run (the one that reached the
    target, or the largest within the budget).
    """
    last, previous_time = None, 0.0
    for n in FEM_CELLS:
        dofs = (3 * n + 1) ** dim
        if dofs > MAX_FEM_DOFS or fem_memory_gb(dim, n, 3) > MAX_FEM_GB:
            break
        if (
            previous_time * (dofs / max(last[1], 1)) ** 1.3 > TABLE_BUDGET
            if last
            else False
        ):
            break
        results = {}
        for solver in ("direct", "jacobi"):
            error, ndofs, seconds = fem_run(
                dim, n, 3, x_test, u_test, timed=True, solver=solver
            )
            if seconds is not None:
                results[solver] = (error, ndofs, seconds)
        best = min(results, key=lambda name: results[name][2])
        error, ndofs, seconds = results[best]
        last, previous_time = (error, ndofs, seconds, f"n={n} {best}"), seconds
        print(
            f"    fem Q3 n={n} dofs={ndofs} error={error:.2e} {seconds:.1f}s",
            flush=True,
        )
        if error <= TABLE_TOL:
            break
    return last


def table_rbf(dim, x_test, u_test):
    """Gaussian RBF with more and more centres, until the target or the budget."""
    sigma, last, previous = None, None, None
    for n_centres in RBF_TABLE_CENTRES:
        if previous and previous[1] * (n_centres / previous[0]) ** 3 > TABLE_BUDGET:
            break
        if n_centres <= RBF_SWEEP_UP_TO:
            sigma = min(
                (rbf_run(dim, n_centres, s, x_test, u_test)[0], s) for s in RBF_SIGMAS
            )[1]
        error, seconds = rbf_run(dim, n_centres, sigma, x_test, u_test, timed=True)
        last, previous = (
            (error, n_centres, seconds, f"N={n_centres} sigma={sigma}"),
            (
                n_centres,
                seconds,
            ),
        )
        print(
            f"    rbf N={n_centres} sigma={sigma} error={error:.2e} {seconds:.1f}s",
            flush=True,
        )
        if error <= TABLE_TOL:
            break
    return last[0], last[1], last[2], last[3]


def table_pinn(dim, x_test, u_test):
    """The 10x4 network: the fastest configuration that reaches the target.

    If none does, the one with the smallest error, trained for its best epoch.
    """
    candidates = []
    for n_colloc in PINN_COLLOC:
        history, n_params, _ = pinn_train(
            dim, FIXED_HIDDEN, n_colloc, PINN_MAX_EPOCHS, x_test, u_test,
            PINN_CHUNK, (TABLE_TOL,), timed=False,
        )  # fmt: skip
        reached = [h for h in history if h[1] <= TABLE_TOL]
        epochs, error = (
            (reached[0][:2])
            if reached
            else min(((h[0], h[1]) for h in history), key=lambda pair: pair[1])
        )
        candidates.append((bool(reached), n_colloc, epochs, error, n_params))
    pool = [c for c in candidates if c[0]] or [min(candidates, key=lambda c: c[3])]
    timed = []
    for _, n_colloc, epochs, error, n_params in pool:
        _, _, seconds = pinn_train(
            dim,
            FIXED_HIDDEN,
            n_colloc,
            epochs,
            x_test,
            u_test,
            0,
            (TABLE_TOL,),
            timed=True,
        )
        timed.append((seconds, n_colloc, epochs, error, n_params))
    seconds, n_colloc, epochs, error, n_params = min(timed)
    print(
        f"    mlp colloc={n_colloc} epochs={epochs} error={error:.2e} {seconds:.1f}s",
        flush=True,
    )
    return error, n_params, seconds, f"colloc={n_colloc} epochs={epochs}"


def main_table():
    """One row per (dimension, method): error, dofs and cold time within a budget."""
    path = HERE / f"curse_of_dimensionality_table_{TARGET}.csv"
    fields = ["target", "dim", "method", "dofs", "error", "seconds", "detail"]
    rows = []
    for dim in DIMS:
        x_test = test_points(dim)
        u_test = U_EXACT(x_test)
        for method, run in (
            ("fem3", table_fem),
            ("rbf", table_rbf),
            ("mlp10x4", table_pinn),
        ):
            print(f"d={dim} {method}", flush=True)
            error, dofs, seconds, detail = run(dim, x_test, u_test)
            rows.append(
                {"target": TARGET, "dim": dim, "method": method, "dofs": dofs,
                 "error": error, "seconds": seconds, "detail": detail}
            )  # fmt: skip
            with open(path, "w", newline="") as file:
                writer = csv.DictWriter(file, fields)
                writer.writeheader()
                writer.writerows(rows)
    print(f"table: {path}")


def main():
    """Run every (method, dimension), write the CSV and the figure."""
    path = HERE / f"curse_of_dimensionality_{TARGET}.csv"
    if os.environ.get("PLOT_ONLY"):
        plot(load_rows(path, drop=set()))
        return
    rows = load_rows(path, drop={(m, d) for m in METHODS for d in DIMS})
    for dim in DIMS:
        x_test = test_points(dim)
        u_test = U_EXACT(x_test)
        for method in METHODS:
            print(f"d={dim} {method}", flush=True)
            rows += measure(method, dim, TOLS, x_test, u_test)
            with open(path, "w", newline="") as file:
                writer = csv.DictWriter(file, FIELDS)
                writer.writeheader()
                writer.writerows(rows)
    plot(rows)


STYLE = {
    "fem2": ("FEM $\\mathbb{Q}_2$ (fastest solver)", "tab:blue", "o"),
    "fem3": ("FEM $\\mathbb{Q}_3$ (fastest solver)", "tab:cyan", "s"),
    "rbf": ("Gaussian RBF", "tab:green", "^"),
    "pinn": ("MLP + ENG", "tab:red", "D"),
    "pinn10x4": ("MLP 10x4 + ENG", "tab:purple", "v"),
}


def plot(rows):
    """Two curves per tolerance: degrees of freedom and time against dimension."""
    for tol in TOLS:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for method in STYLE:
            label, colour, marker = STYLE[method]
            ok = [r for r in rows if r["method"] == method and r["tol"] == tol]
            if not ok:
                continue
            reached = [r for r in ok if r["status"] == "ok"]
            for axis, key in zip(axes, ("dofs", "seconds")):
                axis.plot(
                    [r["dim"] for r in reached], [float(r[key]) for r in reached],
                    marker=marker, color=colour, label=label,
                )  # fmt: skip
                missed = [r["dim"] for r in ok if r["status"] != "ok"]
                if missed:
                    axis.plot(
                        missed, [axis.get_ylim()[1]] * len(missed), "x", color=colour
                    )
        for axis, title in zip(axes, ("degrees of freedom", "time (s), cold start")):
            axis.set_yscale("log")
            axis.set_xlabel("dimension $d$")
            axis.set_ylabel(title)
            axis.set_xticks(sorted({r["dim"] for r in rows}))
            axis.grid(alpha=0.3)
        axes[0].legend()
        figure.suptitle(
            f"relative $L^2$ error {tol:g}, target {TARGET} (x: not reached)"
        )
        figure.tight_layout()
        figure.savefig(HERE / f"curse_of_dimensionality_{TARGET}_{tol:g}.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    if os.environ.get("MODE") == "table":
        main_table()
    else:
        main()
