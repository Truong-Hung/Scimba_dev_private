"""Linear ROM of a DG advection-diffusion problem: Galerkin against LSPG.

Problem:

    -div(0.05 grad u) + b . grad u = 1   in Omega = (0, 1)^2,
    u = 0 on the boundary (weakly, through the numerical flux),
    b = s (cos theta, sin theta).

Parameters: the angle theta in [0, pi] and the speed s in [0.2, 1]
(uniform). The upwind flux 1/2 |b . n| is affine in (s cos theta,
s sin theta, s |cos theta|) on a Cartesian mesh, so the face tangents are
affine too (detected, 3 terms per face kind).
Discretisation: DG P1 on 20x20 cells (1600 DOFs), SIPG (sigma = 6) plus upwind
flux, the setting of ``tests/test_jax/rom``.

Reduced models on the same POD basis: Galerkin (test space Phi) and LSPG
(minimises ||R(Phi a)||_{M^{-1}}, M the L2 mass, by the reduced normal
equations from offline Gram tensors). The residual norm of both is read
online from the same tensors.

Checks (PASS/FAIL lines): ``detect`` (linear, affine on cells, interior and
boundary faces), the LSPG residual norm is never above the Galerkin one
(every r, every test parameter), both errors decrease with r and a full
basis reproduces the FOM with both projections.

Run (about 1 min on two CPU threads):
``python examples/examples_jax/rom/validation/dg_advection_diffusion.py``.
"""

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    SIPGFlux,
    SumFlux,
    UpwindFlux,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import BlockJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

DIM = 2
LOW, HIGH = [0.0, 0.2], [np.pi, 1.0]
N_TRAIN, N_TEST = 32, 10
RANKS = [1, 2, 4, 8, 12, 16, 24]

CHECKS = []


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def p1_space(n_cells):
    """DG P1 on ``n_cells``."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=3)
    return VariablesDG(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


SPACE = p1_space((20, 20))
FLUX = SumFlux([SIPGFlux(sigma=6.0), UpwindFlux()])


class Velocity(ScimbaPytree):
    """``s (cos theta, sin theta)``, ``mu = (theta, s)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[1] * scimba.xp.array(
            [scimba.xp.cos(self.mu[0]), scimba.xp.sin(self.mu[0])]
        )


def _diffusion(x):
    return 0.05 * scimba.xp.eye(DIM)


def _one(x):
    return scimba.xp.ones(())


def _zero1(x):
    return scimba.xp.zeros(1)


def build(_shared, mu):
    """The DG scheme of ``mu = (theta, s)`` (not solved)."""
    return scheme_on(SPACE, mu)


def scheme_on(space, mu):
    """The DG scheme of ``mu = (theta, s)`` on ``space``."""
    form = EllipticWeakForm(dim=DIM, A=_diffusion, b=Velocity(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticDGscheme(model, space, FLUX)


def fom_preconditioner():
    """A DG multigrid V-cycle set up in each solve on that parameter's scheme.

    P1 on 20x20, 10x10 and 5x5 cells, rediscretised coarse levels (each
    discretises the solved velocity), cell block-Jacobi smoother; the
    hierarchy is built once for its structure only.
    """
    reference = scimba.xp.asarray([0.5 * np.pi, 0.6])
    hierarchy = build_hierarchy_structured(
        lambda n: scheme_on(SPACE if n == (20, 20) else p1_space(n), reference),
        (20, 20),
        3,
        coarse_blocks="rediscretised",
    )
    return per_solve(MG(hierarchy, BlockJacobiSmoother(), setup=False))


def uniform(seed, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 2)))


def rom_error(rom, basis, mus, reference):
    """Largest relative L2 error of the reduced solutions over ``mus``."""
    full = rom.field(rom.solve_batch(mus), mus).dofs()
    ip = basis.full_inner_product()
    errors = ip.norm(full.T - reference.full()) / ip.norm(reference.full())
    return float(np.max(np.asarray(errors)))


def residual_norms(rom, mus):
    """``||R(Phi a(mu))||_{M^{-1}}`` at the model's own solution, every ``mu``."""
    a = rom.solve_batch(mus)
    return np.asarray(scimba.vmap(rom.residual_norm)(a, mus))


def main():
    t_start = time.perf_counter()
    # Matrix-free FOM solver (Krylov); a dense LinearSolve does not scale to 20x20.
    # BiCGStab (3 times faster than GMRES with restart 30 on a batch, measured)
    # with a DG multigrid set up in each solve on that parameter's scheme.
    solver = LinearKrylov(
        tol=1e-12, cg_solver="bicgstab", preconditioner=fom_preconditioner()
    )
    problem = ParametricProblem(build, solver=solver)
    train_mus, test_mus = uniform(8, N_TRAIN), uniform(9, N_TEST)

    structure = detect(problem, train_mus)
    print("== detect ==")
    for k in structure.kinds:
        if k.n_varying:
            s = " ".join(f"{v:.0e}" for v in k.singular_values[:5])
            print(f"{k.kind + '/' + k.part:<22} rank {k.rank}  affine {k.affine}: {s}")
    kinds = [k for k in structure.kinds if k.part == "D" and k.n_varying]
    check(
        "detect",
        structure.linear
        and structure.affine
        and {k.kind for k in kinds} == {"cells", "interior_faces", "boundary_faces"},
        "linear, affine on cells ("
        + ", ".join(f"{k.kind} {k.rank}" for k in kinds)
        + " terms)",
    )

    train = problem.snapshots(train_mus)
    test = problem.snapshots(test_mus)
    pod = POD(r=max(RANKS), space=SPACE).build(train)
    s = np.asarray(pod.singular_values)
    print("\nPOD s_i / s_0:", " ".join(f"{v:.1e}" for v in (s / s[0])[:16]))

    print(
        "\n== max relative L2 error and mean residual norm over 10 test parameters =="
    )
    print(
        f"{'r':>4}{'Galerkin':>11}{'LSPG':>11}{'projection':>12}"
        f"{'res. Gal.':>12}{'res. LSPG':>12}"
    )
    rows, lspg_below = [], True
    for r in RANKS:
        basis = pod.truncate(r)
        roms = {
            p: LinearROM.build(
                problem,
                basis,
                train_mus,
                projection=p,
                structure=structure,
                residual_norm=True,
            )
            for p in ("galerkin", "lspg")
        }
        errors = {p: rom_error(rom, basis, test_mus, test) for p, rom in roms.items()}
        norms = {p: residual_norms(rom, test_mus) for p, rom in roms.items()}
        lspg_below &= bool(np.all(norms["lspg"] <= norms["galerkin"] * (1 + 1e-10)))
        proj = float(np.max(np.asarray(basis.projection_error(test.values, True))))
        rows.append((r, errors["galerkin"], errors["lspg"], proj))
        print(
            f"{r:>4}{errors['galerkin']:>11.2e}{errors['lspg']:>11.2e}{proj:>12.2e}"
            f"{norms['galerkin'].mean():>12.2e}{norms['lspg'].mean():>12.2e}"
        )
    rows = np.asarray(rows)
    check(
        "LSPG residual <= Galerkin residual",
        lspg_below,
        f"every r and every test parameter ({len(RANKS) * N_TEST} pairs)",
    )
    check(
        "errors decrease with r",
        rows[-1, 1] < 0.05 * rows[0, 1] and rows[-1, 2] < 0.05 * rows[0, 2],
        f"Galerkin {rows[0, 1]:.1e} to {rows[-1, 1]:.1e}, LSPG {rows[0, 2]:.1e} "
        f"to {rows[-1, 2]:.1e}",
    )

    n = int(SPACE.dofsl.size)
    full = POD(r=n, space=SPACE).build(scimba.xp.eye(n))
    worst = 0.0
    for p in ("galerkin", "lspg"):
        rom = LinearROM.build(
            problem, full, train_mus, projection=p, structure=structure
        )
        worst = max(worst, rom_error(rom, full, test_mus, test))
    # Measured 9.3e-11 at 20x20 against the BiCGStab FOM (tol 1e-12; 9.2e-11
    # with GMRES); 7.4e-13 at 8x8 against a dense LinearSolve: the margin to
    # 1e-10 is small here.
    check("r = all DOFs reproduces the FOM", worst < 1e-10, f"r = {n}: {worst:.1e}")

    print(f"\ntotal time {time.perf_counter() - t_start:.0f} s")
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
