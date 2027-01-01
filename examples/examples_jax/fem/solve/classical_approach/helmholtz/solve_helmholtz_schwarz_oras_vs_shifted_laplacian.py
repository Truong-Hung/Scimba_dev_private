"""Helmholtz at increasing frequency: optimised Schwarz against the shifted Laplacian.

    Delta u + k^2 u = f   in (0, 1)^2,   d_n u - i k u = 0 on every side,

``u = (u_Re, u_Im)``, a Gaussian source of width ``0.6 / k`` (fixed in
wavelengths, so that it radiates alike at every k), Q1 at 2 k cells per side
(about 12 points per wavelength). BiCGStab to 1e-8 with each preconditioner:

- none;
- ``shifted_laplacian_solver``: a multigrid cycle on ``Delta + k^2 + 2 i k``
  (complex shifted Laplacian, Erlangga, Oosterlee and Vuik), its coarsest
  level at most 80 x 80 cells and solved by a dense LU (two levels up to
  k = 80, three at k = 160);
- RAS: ``Schwarz(Subdomains(...), combine="restricted")``, Dirichlet local
  problems;
- ORAS: the same with the impedance condition on the artificial boundary,
  ``transmission=complex_robin(0, -k)`` (``d_n u - i k u``, the Sommerfeld
  condition), additive and multiplicative;
- ORAS built on the shifted operator (``model=``).

Subdomains: 4 x 4 and 8 x 8 boxes up to k = 40, then 20 x 20 cells each
(8 x 8 at k = 80, 16 x 16 at k = 160), one cell of overlap, dense local
inverses (``local_solver="complex_inverse"``: the blocks are complex
matrices in real form, their inverses kept as two real halves). One level:
the count grows with the number of subdomains (no coarse space). Each
Schwarz is set up once (``freeze``), outside the solves.

Measured (CPU, BiCGStab iterations to 1e-8; "> n": stopped unconverged, at
the cap or at a BiCGStab breakdown):

    k    DOFs      none    CSL-MG   RAS     ORAS   ORAS mult   ORAS on shifted
    4 x 4 subdomains
    20     3 362   > 2000    7      358      19       10            20
    40    13 122   > 2000    9      > 500    22       11            23
    8 x 8 subdomains
    20     3 362                    > 500    50       19            48
    40    13 122                    > 500    46       22            46
    80    51 842   > 1337   13      > 394    52       24            51
    16 x 16 subdomains
    160  206 082   > 2000   > 200   > 500   188       54           185

RAS sits at the edge of stagnation: its counts move with the rounding (399
or 358 on 4 x 4 at k = 20, from one local inverse to another).

Times, in seconds: set-up (``freeze``, or the multigrid's construction; the
first Schwarz of a k also compiles its local problems), compilation (first
solve less the second) and solve (the second solve):

    k     method             set-up   compile   solve
    80    CSL-MG             9.77     0.60      2.36
          ORAS 8 x 8         1.71     0.00      0.37
          ORAS mult 8 x 8    0.71     0.74      0.42
    160   CSL-MG (3 levels)  10.81    1.00      36.8 (unconverged)
          ORAS 16 x 16       3.60     0.00      4.68
          ORAS mult 16 x 16  2.79     0.93      3.34

The frozen Schwarz methods of the same shapes share one executable: RAS
compiles the solve, ORAS and ORAS on the shifted operator reuse it.

What it says:

- Dirichlet local problems do not work for Helmholtz: they are close to
  resonance and carry no outgoing wave across the interfaces; RAS stalls.
- The impedance transmission is what makes the decomposition work, at a
  count nearly independent of k for a fixed decomposition (46 - 52 on 8 x 8
  from k = 20 to 80); it grows with the number of subdomains (one level:
  188 on 16 x 16).
- The multiplicative sweep divides the additive count by 2 to 3.5.
- Building ORAS on the shifted operator changes nothing here.
- The shifted Laplacian is the best while its coarse level is half the fine
  grid, a direct solve of a problem that still resolves the waves (7, 9,
  13 iterations); that dense solve is what its set-up costs (10 s at
  k = 80). At k = 160 the coarse level that a dense LU allows (80 x 80
  cells) no longer resolves the waves and the cycle stalls; the two-level
  one would factor a dense 51 842 x 51 842 matrix (21.5 GB). The Schwarz
  set-up stays local (3.6 s at k = 160, most of it the 256 complex
  inversions). A coarse space for the Schwarz
  methods (a wave-resolving coarse grid, or GenEO on the impedance
  problems) is the next lever.

Figures: ``helmholtz_schwarz_k<k>.png``, ``Re u`` at each frequency (the
ORAS mult solution), the colour range clipped at the 99th percentile (the
source peak would flatten the waves).

Run: ``python solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py``.
"""

# %%
import time
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers import shifted_laplacian_solver
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.schwarz import (
    Schwarz,
    Subdomains,
    complex_robin,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Sommerfeld

jax.config.update("jax_enable_x64", True)

WAVE_NUMBERS = (20.0, 40.0, 80.0, 160.0)
SOURCE_CENTRE = scimba.xp.asarray([0.3, 0.4])
#: The source's width in wavelengths, ``k sigma`` (0.03 at k = 20): a fixed
#: width would radiate ``exp(-k^2 sigma^2 / 2)`` of its amplitude, 1e-5 at
#: k = 160 for sigma = 0.03.
SOURCE_K_WIDTH = 0.6
TOL = 1e-8
MAX_ITER = 500
#: Cells per side of a subdomain at the two highest frequencies: the dense
#: local blocks stay at about 1 000 DOFs (4 x 4 boxes at k = 160 would hold
#: 14 000 each, 24 GB of blocks).
CELLS_PER_SUBDOMAIN = 20
#: The coarsest CSL level kept at 80 x 80 cells (its dense LU, 1.4 GB).
COARSEST_CELLS = 80
HERE = Path(__file__).parent


class GaussianSource:
    """A real Gaussian source ``[f_Re, f_Im]`` of width ``sigma``.

    Equal by value: a new one per scheme would recompile the solve.
    """

    def __init__(self, sigma):
        self.sigma = float(sigma)

    def __eq__(self, other):
        return isinstance(other, GaussianSource) and other.sigma == self.sigma

    def __hash__(self):
        return hash((GaussianSource, self.sigma))

    def __call__(self, x):
        r2 = scimba.xp.sum((x - SOURCE_CENTRE) ** 2)
        bump = scimba.xp.exp(-r2 / (2 * self.sigma**2)) / (
            2 * scimba.xp.pi * self.sigma**2
        )
        return scimba.xp.array([bump, 0.0])


def make_factory(k):
    """``(n_cells, shift) -> scheme``: the problem (shift 0) or the shifted one."""

    def factory(n_cells, shift=0.0):
        n = n_cells[0] if isinstance(n_cells, tuple) else n_cells
        mesh = cartesian_mesh((n, n), quad_order=3)
        variables = lagrange_space(mesh, 1, 2, basis_type="vec", by_logical=False)
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form(
            "main",
            HelmholtzWeakForm(
                dim=2, kappa=k**2, f=GaussianSource(SOURCE_K_WIDTH / k), kappa_im=shift
            ),
        )
        for side in ("west", "east", "south", "north"):
            model.add_boundary_condition(side, Sommerfeld(k))
        return EllipticFEscheme(model, variables)

    return factory


def krylov(preconditioner=None, max_iter=MAX_ITER):
    return LinearKrylov(
        tol=TOL,
        cg_solver="bicgstab",
        preconditioner=preconditioner,
        max_iter_linear=max_iter,
    )


def run(factory, n, solver):
    """``(count, first, warm, solved)``: the first solve compiles, the second
    one is the cost of the method."""
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        solved, report = EllipticFEscheme.solve(
            factory((n, n)), solver=solver, return_report=True
        )
        scimba.block_until_ready(solved.variables.dofsl)
        timings.append(time.perf_counter() - start)
    count = int(report.n_linear)
    count = str(count) if bool(report.converged) else f"> {count}"
    return count, timings[0], timings[1], solved


def save_field(solved, n, k):
    """``Re u`` at the nodes, one figure per frequency."""
    grid = np.linspace(0.0, 1.0, n + 1)
    xx, yy = np.meshgrid(grid, grid)
    points = scimba.xp.asarray(np.stack([xx.ravel(), yy.ravel()], 1))
    values = np.asarray(solved.variables.evaluate(points))[:, 0].reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(4.2, 3.6), constrained_layout=True)
    # the source peak would flatten the waves: clip at the 99th percentile
    limit = np.percentile(np.abs(values), 99)
    image = ax.pcolormesh(
        xx, yy, values, shading="auto", cmap="RdBu_r", vmin=-limit, vmax=limit
    )
    ax.set_aspect("equal")
    ax.set_title(rf"$\mathrm{{Re}}\,u$, $k = {k:g}$, {n} x {n} Q1", fontsize=9)
    plt.colorbar(image, ax=ax, shrink=0.85)
    path = HERE / f"helmholtz_schwarz_k{k:g}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def frozen(schwarz, scheme):
    """A Schwarz set up once, outside the solves, and the time it took."""
    start = time.perf_counter()
    preconditioner = schwarz.freeze(scheme)
    # the whole preconditioner: the coarse LU is asynchronous too
    scimba.block_until_ready(preconditioner)
    return preconditioner, time.perf_counter() - start


if __name__ == "__main__":
    for k in WAVE_NUMBERS:
        n = int(round(2 * k))
        factory = make_factory(k)
        impedance = complex_robin(0.0, -k)
        scheme = factory((n, n))
        print(f"\nk = {k:g}, {n} x {n} Q1, {2 * (n + 1) ** 2} DOFs")
        print(f"  {'':<26} {'iterations':>12} {'setup':>8} {'compile':>8} {'solve':>8}")

        def report(label, solver, setup=0.0):
            count, first, warm, solved = run(factory, n, solver)
            # compile: the first call less the second (same shapes, same
            # executable); solve: the second call, iterations only
            print(
                f"  {label:<26} {count:>12} {setup:7.2f}s {max(first - warm, 0):7.2f}s "
                f"{warm:7.2f}s",
                flush=True,
            )
            return solved

        report("none", krylov(max_iter=2000))
        start = time.perf_counter()
        n_levels = max(2, 1 + int(round(np.log2(n / COARSEST_CELLS))))
        csl = shifted_laplacian_solver(
            factory,
            (n, n),
            shift=2 * k,
            tol=TOL,
            # a coarse level that no longer resolves the waves (more than two
            # levels here): the cycle stalls, 200 iterations show it
            max_iter=MAX_ITER if n_levels == 2 else 200,
            n_levels=n_levels,
            omega=0.5,
        )
        report("CSL-MG", csl, time.perf_counter() - start)
        if k < 80:
            decompositions = (4, 8)
        else:
            decompositions = (n // CELLS_PER_SUBDOMAIN,)
        for parts in decompositions:
            boxes = Subdomains(parts=(parts, parts), overlap=1)
            # the local blocks are complex matrices in real form: their
            # inverses kept as (Re, Im) halves, the same operator at half the
            # memory an application reads
            dense = dict(local_solver="complex_inverse")
            cases = [
                ("RAS", Schwarz(boxes, combine="restricted", **dense), scheme),
                (
                    "ORAS",
                    Schwarz(
                        boxes, combine="restricted", transmission=impedance, **dense
                    ),
                    scheme,
                ),
                (
                    "ORAS mult",
                    Schwarz(
                        boxes, combine="multiplicative", transmission=impedance, **dense
                    ),
                    scheme,
                ),
                (
                    "ORAS on shifted",
                    Schwarz(
                        boxes,
                        combine="restricted",
                        transmission=impedance,
                        model=factory((n, n), shift=2 * k),
                        **dense,
                    ),
                    scheme,
                ),
            ]
            for label, schwarz, target in cases:
                preconditioner, setup = frozen(schwarz, target)
                solved = report(
                    f"{label} {parts}x{parts}", krylov(preconditioner), setup
                )
                if label == "ORAS mult":
                    # converged at every k (the CSL-MG is not at k = 160)
                    reference = solved
                del preconditioner
        print(f"  saved {save_field(reference, n, k).name}")
