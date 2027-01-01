"""Linear ROM of a Stokes channel: without and with supremizers.

Problem (the channel of ``tests/test_jax/rom``):

    -nu Delta u + grad p = f,  div u = 0   in Omega = (0, 1)^2,
    u = (U 4 y (1 - y), 0) on the west side (inflow),
    u = 0 on the south and north sides, (nu grad u - p I) n = 0 on the east side,
    f = (0, 5 exp(-((x - c)^2 + (y - 1/2)^2) / 0.02)) (an upward bump).

Parameters: mu = (nu, U, c) in [0.5, 2] x [0.5, 2] x [0.2, 0.8] (uniform).
The viscosity enters the operator (affine, 1 term), the inflow the lifting,
the bump position the right-hand side. The bump is not affine in c, but
its values at the quadrature points of this mesh span, over the training
set, a space of small dimension to round-off: ``detect`` reports that rank
(verified on a held-out parameter) and the right-hand side interpolation
takes those terms.
Discretisation: Taylor-Hood Q2/Q1 on 20x10 cells (1722 velocity and 231
pressure DOFs).

Reduced bases: one block per space, POD of the velocity and of the pressure
snapshots (energy product of the velocity block for the inf-sup constant).
A plain pair (r_u, r_p) is compared with the same pair enriched with the
supremizers ``X^{-1} B^T psi`` of the pressure modes (their components added
to the shared velocity basis).

Checks (PASS/FAIL lines): ``detect`` (linear, parametric lifting, D affine
with 1 term, N with many), the reduced inf-sup constant beta_r of the enriched pair stays away
from zero for every pair while the plain one collapses, and the enriched
ROM error is below the plain one and close to its projection error.

Run (about 1 min on two CPU threads):
``python examples/examples_jax/rom/validation/stokes_supremizers.py``.
"""

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.schur import (
    BlockSchurPreconditioner,
    ChebyshevInverse,
    MultigridInverse,
    ScaledInverse,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.supremizer import inf_sup_constant, supremizer_enrichment
from scimba_jax.utils.scimba_pytree import ScimbaPytree

DIM = 2
LOW, HIGH = [0.5, 0.5, 0.2], [2.0, 2.0, 0.8]
N_TRAIN, N_TEST = 24, 8
PAIRS = [(2, 4), (4, 4), (6, 6), (8, 8)]

CHECKS = []


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


MESH = cartesian_mesh(n_cells=(20, 10), quad_order=4)
VELOCITY = lagrange_space(MESH, 2, DIM, "field", by_logical=False)
PRESSURE = lagrange_space(MESH, 1, by_logical=False)


class Inflow(ScimbaPytree):
    """``(U 4 y (1 - y), 0)``."""

    def __init__(self, amplitude):
        self.amplitude = scimba.xp.asarray(amplitude)

    def __call__(self, x):
        return scimba.xp.array([self.amplitude * 4.0 * x[1] * (1.0 - x[1]), 0.0])


class Bump(ScimbaPytree):
    """An upward body force centred at ``(c, 1/2)``: not affine in ``c``."""

    def __init__(self, centre):
        self.centre = scimba.xp.asarray(centre)

    def __call__(self, x):
        d0, d1 = x[0] - self.centre, x[1] - 0.5
        return scimba.xp.array([0.0, 5.0 * scimba.xp.exp(-(d0 * d0 + d1 * d1) / 0.02)])


def _zero2(x):
    return scimba.xp.zeros(DIM)


def build(_shared, mu):
    """The Stokes channel of ``mu = (nu, U, c)`` (not solved)."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", StokesWeakForm(dim=DIM, f=Bump(mu[2]), viscosity=mu[0]))
    model.add_boundary_condition("0/west", Dirichlet(Inflow(mu[1])))
    model.add_boundary_condition("0/south", Dirichlet(_zero2))
    model.add_boundary_condition("0/north", Dirichlet(_zero2))
    model.add_boundary_condition("0/east", Neumann(_zero2))
    return EllipticSaddleScheme(model, [VELOCITY, PRESSURE])


# The FOM preconditioner: block-diagonal diag(nu K, M_p / nu) for MINRES, set
# up in each solve on that mu's scheme (per_solve): the velocity block by one
# multigrid V-cycle on that mu's velocity block (read off the solved operator,
# Galerkin coarse level), the Schur complement by the pressure mass times that
# mu's viscosity (eight Chebyshev steps). The velocity-only scheme gives the
# multigrid its structure (space, Dirichlet sides).
NU_REF = 1.0


def _velocity_scheme(n_cells):
    """The velocity space alone at nu = NU_REF: the multigrid's structure."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=4)
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", VectorLaplacianWeakForm(dim=DIM, viscosity=NU_REF))
    for side in ("west", "south", "north"):
        model.add_boundary_condition(side, Dirichlet(_zero2))
    model.add_boundary_condition("east", Neumann(_zero2))
    space = lagrange_space(mesh, 2, DIM, "field", by_logical=False)
    return EllipticFEscheme(model, space)


def _viscosity(scheme):
    return scheme.pde.weak_forms["main"].viscosity


def block_preconditioner():
    """``diag((nu K)^-1, nu M_p^-1)`` of each solved scheme."""
    hierarchy = build_hierarchy_structured(_velocity_scheme, (20, 10), 2)
    smoother = DampedJacobiSmoother(omega=2.0 / 3.0)
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2, setup=False)
    mass_model = AbstractPhysicalWeakModel.from_weak_form(MassWeakForm(dim=DIM))
    mass = ChebyshevInverse(EllipticFEscheme(mass_model, PRESSURE), degree=8)
    inverses = {
        0: MultigridInverse(mg, component=0),
        1: ScaledInverse(mass, _viscosity),
    }
    return per_solve(BlockSchurPreconditioner([0, 1], inverses, mode="jacobi"))


def uniform(seed, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 3)))


def rom_errors(rom, basis, mus, reference):
    """Largest relative L2 errors (velocity, pressure) over ``mus``."""
    full = rom.field(rom.solve_batch(mus), mus).dofs().T
    split = np.cumsum([0] + list(reference.sizes))
    out = []
    for i in range(2):
        ip = basis.block(i).full_inner_product()
        sl = slice(split[i], split[i + 1])
        exact = reference.full()[sl]
        out.append(
            float(np.max(np.asarray(ip.norm(full[sl] - exact) / ip.norm(exact))))
        )
    return out


def main():
    t_start = time.perf_counter()
    # Matrix-free FOM solver (Krylov); a dense LinearSolve does not scale to 20x20.
    # MINRES: 92 iterations on average with the block preconditioner, 2204
    # without (measured on 8 parameters).
    solver = LinearKrylov(
        tol=1e-12,
        cg_solver="minres",
        max_iter_linear=20000,
        preconditioner=block_preconditioner(),
    )
    problem = ParametricProblem(build, solver=solver)
    train_mus, test_mus = uniform(10, N_TRAIN), uniform(11, N_TEST)

    structure = detect(problem, train_mus)
    print("== detect ==")
    print(
        f"linear {structure.linear}, mu in operator {structure.operator_parametric}, "
        f"in right-hand side {structure.rhs_parametric}, in lifting "
        f"{structure.lifting_parametric}"
    )
    for k in structure.kinds:
        if k.n_varying:
            s = " ".join(f"{v:.0e}" for v in k.singular_values[:6])
            print(
                f"{k.kind + '/' + k.part:<20} rank {k.rank:>3}  affine {k.affine}: {s}"
            )
    rank_n = structure.kind("cells", "N").rank
    check(
        "detect",
        structure.linear
        and structure.lifting_parametric
        and structure.kind("cells", "D").affine
        and structure.kind("cells", "D").rank == 1
        and rank_n >= 10,
        f"linear; viscosity: 1 operator term; inflow: lifting; bump: {rank_n} "
        "right-hand side terms",
    )

    train = problem.snapshots(train_mus)
    test = problem.snapshots(test_mus)
    energy = InnerProduct.energy(build(None, train_mus[0]), space=0)
    print(f"\n== {N_TRAIN} training, {N_TEST} test parameters ==")
    print(
        f"{'pair':>8}{'basis':>13}{'n_u':>5}{'beta_r':>10}{'err u':>10}"
        f"{'err p':>10}{'proj u':>10}{'proj p':>10}"
    )
    results = {}
    for ranks in PAIRS:
        basis = POD(r=ranks, space=[VELOCITY, PRESSURE]).build(train)
        enriched = supremizer_enrichment(
            problem, basis, train_mus[:1], inner_product=energy
        )
        for name, b in (("plain", basis), ("supremizers", enriched)):
            rom, report = LinearROM.build(
                problem, b, train_mus, structure=structure, return_report=True
            )
            e_u, e_p = rom_errors(rom, b, test_mus, test)
            p_u, p_p = (
                float(np.max(np.asarray(e)))
                for e in b.block_errors(test.values, relative=True)
            )
            beta = min(
                float(inf_sup_constant(rom, mu, velocity_product=energy))
                for mu in test_mus[:3]
            )
            results[(ranks, name)] = (beta, e_u, e_p, p_u, p_p)
            print(
                f"{str(ranks):>8}{name:>13}{b.ranks[0]:>5}{beta:>10.2e}{e_u:>10.2e}"
                f"{e_p:>10.2e}{p_u:>10.2e}{p_p:>10.2e}"
            )
    print(
        f"interpolation terms: D {report['terms_D']}, N {report['terms_N']}, "
        f"exact {all(report['exact'].values())}"
    )
    betas_sup = [results[(p, "supremizers")][0] for p in PAIRS]
    betas_plain = [results[(p, "plain")][0] for p in PAIRS]
    check(
        "supremizers stabilise",
        min(betas_sup) > 0.1 and betas_plain[0] < 1e-2,
        f"beta_r with supremizers {min(betas_sup):.2f} to {max(betas_sup):.2f}; "
        f"plain {betas_plain[0]:.1e} for {PAIRS[0]}",
    )
    better = all(
        max(results[(p, "supremizers")][1:3]) < max(results[(p, "plain")][1:3])
        for p in PAIRS
    )
    check("enriched ROM more accurate than the plain one", better, "for every pair")
    worst = max(
        max(
            results[(p, "supremizers")][1] / results[(p, "supremizers")][3],
            results[(p, "supremizers")][2] / results[(p, "supremizers")][4],
        )
        for p in PAIRS
    )
    check(
        "enriched ROM close to its projection",
        worst < 5.0,
        f"ratio ROM / projection at most {worst:.2f} (velocity and pressure)",
    )

    print(f"\ntotal time {time.perf_counter() - t_start:.0f} s")
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
