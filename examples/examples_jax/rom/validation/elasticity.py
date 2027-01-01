"""Linear ROM of plane linear elasticity: shared against monolithic bases.

Problem (a cantilever under gravity and an end traction):

    -div sigma(u) = f,  sigma = 2 mu_L eps(u) + lambda_L tr(eps(u)) I,
    u = 0 on the west side, sigma n = (0.2, -1) on the east side,
    sigma n = 0 on the south and north sides, f = (0, -0.5).

Parameters: Young's modulus E in [1, 10] and Poisson's ratio nu in
[0.05, 0.45] (uniform); mu_L = E / (2 (1 + nu)),
lambda_L = E nu / ((1 + nu) (1 - 2 nu)).
Discretisation: Q1 Lagrange "field" space on 20x20 cells (882 DOFs, 840 free).

Two reduced bases with the same number n of reduced unknowns:

- shared (the default for a "vec" space): one scalar basis of r modes for
  both components, u_c = Phi a_c, n = 2 r;
- monolithic (``structure="monolithic"``): n vector modes.

Checks (PASS/FAIL lines): ``detect`` finds the affine structure (2 terms:
mu_L and lambda_L); the Galerkin solution of each basis is the best one of
its span in the energy norm of each parameter (ROM error <= error of the L2
projection, in that norm) and stays within a small factor of the
projection error in L2; the monolithic basis is the better one on the
training set at equal n (Eckart-Young); a full basis reproduces the FOM.

The snapshot set has a small numerical rank (u depends on 1 / E times a
smooth function of nu): the monolithic POD has only that many nonzero
modes, and a larger n is not built (``LinearROM.build`` refuses zero modes).

Run (about 30 s on two CPU threads):
``python examples/examples_jax/rom/validation/elasticity.py``.
"""

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem

DIM = 2
LOW, HIGH = [1.0, 0.05], [10.0, 0.45]
N_TRAIN, N_TEST = 20, 10
SHARED_RANKS = [1, 2, 3, 4, 6]  # n = 2 r reduced unknowns

CHECKS = []


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def q1_space(n_cells):
    """Q1 vector Lagrange on ``n_cells``."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=3)
    return lagrange_space(mesh, 1, DIM, basis_type="field", by_logical=False)


SPACE = q1_space((20, 20))


def _zero2(x):
    return scimba.xp.zeros(DIM)


def _traction(x):
    return scimba.xp.array([0.2, -1.0])


def _gravity(x):
    return scimba.xp.array([0.0, -0.5])


def build(_shared, mu):
    """The elasticity scheme of ``mu = (E, nu)`` (not solved)."""
    return scheme_on(SPACE, mu)


def scheme_on(space, mu):
    """The elasticity scheme of ``mu = (E, nu)`` on ``space``."""
    young, nu = mu[0], mu[1]
    form = LinearElasticityWeakForm(
        dim=DIM,
        f=_gravity,
        mu=young / (2.0 * (1.0 + nu)),
        lam=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
    )
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("interior", form)
    model.add_boundary_condition("west", Dirichlet(_zero2))
    model.add_boundary_condition("east", Neumann(_traction))
    model.add_boundary_condition("south", Neumann(_zero2))
    model.add_boundary_condition("north", Neumann(_zero2))
    return EllipticFEscheme(model, space)


def fom_preconditioner():
    """A multigrid V-cycle set up in each solve on that parameter's scheme.

    Q1 on 20x20, 10x10 and 5x5 cells, Galerkin coarse operators; the
    hierarchy is built once (at E = 5, nu = 0.25) for its structure only.
    """
    reference = scimba.xp.asarray([5.0, 0.25])
    hierarchy = build_hierarchy_structured(
        lambda n: scheme_on(SPACE if n == (20, 20) else q1_space(n), reference),
        (20, 20),
        3,
    )
    return per_solve(MG(hierarchy, setup=False))


def uniform(seed, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 2)))


def rom_error(rom, basis, mus, reference):
    """Largest relative L2 error of the reduced solutions over ``mus``."""
    full = rom.field(rom.solve_batch(mus), mus).dofs()
    ip = basis.full_inner_product()
    errors = ip.norm(full.T - reference.full()) / ip.norm(reference.full())
    return float(np.max(np.asarray(errors)))


def projection_error(basis, values):
    return float(np.max(np.asarray(basis.projection_error(values, True))))


def energy_ratio(rom, basis, mus, reference, energies):
    """Largest ``||u - u_rom||_mu / ||u - P u||_mu`` (energy norm of each ``mu``)."""
    full = rom.field(rom.solve_batch(mus), mus).dofs()
    projected = basis.project(reference.values).T + reference.lifting.T
    exact = reference.full().T
    return max(
        float(e.norm(full[j] - exact[j]) / e.norm(projected[j] - exact[j]))
        for j, e in enumerate(energies)
    )


def main():
    t_start = time.perf_counter()
    # Matrix-free FOM solver (Krylov); a dense LinearSolve does not scale to 20x20.
    # CG with a multigrid set up in each solve on that parameter's scheme.
    solver = LinearKrylov(tol=1e-12, preconditioner=fom_preconditioner())
    problem = ParametricProblem(build, solver=solver)
    train_mus, test_mus = uniform(0, N_TRAIN), uniform(1, N_TEST)

    structure = detect(problem, train_mus)
    print("== detect ==")
    for k in structure.kinds:
        held = "-" if k.holdout_error is None else f"{k.holdout_error:.1e}"
        print(
            f"{k.kind + '/' + k.part:<20} moving {k.n_varying:>6}/{k.size:<6} "
            f"rank {k.rank}  affine {k.affine}  held-out {held}"
        )
    check(
        "detect",
        structure.linear
        and structure.affine
        and structure.kind("cells", "D").rank == 2
        and not structure.rhs_parametric,
        "linear, affine, 2 operator terms (mu_L, lambda_L), fixed right-hand side",
    )

    train = problem.snapshots(train_mus)
    test = problem.snapshots(test_mus)
    shared = POD(r=max(SHARED_RANKS), space=SPACE).build(train)
    mono = POD(r=2 * max(SHARED_RANKS), space=SPACE, structure="monolithic").build(
        train
    )
    print(
        f"\nshared basis: kind {shared.kind}, modes {tuple(shared.modes.shape)}; "
        f"monolithic: kind {mono.kind}, modes {tuple(mono.modes.shape)}"
    )

    # nonzero modes of the monolithic POD (the others are set to zero)
    norms = np.linalg.norm(np.asarray(mono.modes), axis=0)
    mono_rank = int(np.sum(norms > 1e-12 * norms.max()))
    s = np.asarray(mono.singular_values)
    print("monolithic s_i / s_0:", " ".join(f"{v:.1e}" for v in (s / s[0])[:12]))
    print(f"monolithic numerical rank: {mono_rank}")

    energies = [InnerProduct.energy(build(None, mu)) for mu in test_mus]
    print("\n== Galerkin LinearROM, max relative L2 error over 10 test parameters ==")
    print("(E ratio: max over mu of ||u - u_rom||_mu / ||u - P u||_mu, energy norm)")
    print(
        f"{'n':>4}{'shared ROM':>12}{'shared proj.':>14}{'E ratio':>9}"
        f"{'mono ROM':>11}{'mono proj.':>12}{'E ratio':>9}{'train s/m':>11}"
    )
    rows = []
    for r in SHARED_RANKS:
        n = 2 * r
        b_s = shared.truncate(r)
        rom_s = LinearROM.build(problem, b_s, train_mus, structure=structure)
        assert rom_s.n_reduced == n
        e_s = rom_error(rom_s, b_s, test_mus, test)
        p_s = projection_error(b_s, test.values)
        q_s = energy_ratio(rom_s, b_s, test_mus, test, energies)
        t_s = float(scimba.xp.sum(b_s.projection_error(train.values) ** 2))
        if n <= mono_rank:
            b_m = mono.truncate(n)
            rom_m = LinearROM.build(problem, b_m, train_mus, structure=structure)
            e_m = rom_error(rom_m, b_m, test_mus, test)
            p_m = projection_error(b_m, test.values)
            q_m = energy_ratio(rom_m, b_m, test_mus, test, energies)
            # energy of the training set left out of each span (Eckart-Young)
            t_m = float(scimba.xp.sum(b_m.projection_error(train.values) ** 2))
            mono_cols = f"{e_m:>11.2e}{p_m:>12.2e}{q_m:>9.3f}{t_s / t_m:>11.1e}"
        else:
            e_m = p_m = q_m = t_m = np.nan
            mono_cols = f"{'(n > rank: not built)':>43}"
        rows.append((n, e_s, p_s, q_s, e_m, p_m, q_m, t_s, t_m))
        print(f"{n:>4}{e_s:>12.2e}{p_s:>14.2e}{q_s:>9.3f}" + mono_cols)
    rows = np.asarray(rows)
    built = ~np.isnan(rows[:, 4])
    check(
        "Galerkin optimal in the energy norm",
        np.nanmax(rows[:, [3, 6]]) <= 1.0 + 1e-8,
        f"energy ratio at most {np.nanmax(rows[:, [3, 6]]):.3f} (both bases)",
    )
    ratio = np.nanmax(
        np.concatenate([rows[:, 1] / rows[:, 2], rows[:, 4] / rows[:, 5]])
    )
    # nu up to 0.45: the L2 constant of the Galerkin projection grows with
    # lambda / mu; measured at most 6.2 (20x20), threshold 10
    check(
        "ROM error close to the projection error in L2",
        ratio < 10.0,
        f"ratio ROM / projection at most {ratio:.2f}",
    )
    check(
        "monolithic optimal on the training set at equal n",
        np.all(rows[built, 8] <= rows[built, 7] * (1 + 1e-9)),
        "training energy left out: monolithic <= shared for every n built",
    )
    check(
        "errors decrease with n",
        np.all(np.diff(rows[:, 1]) < 0) and np.all(np.diff(rows[built, 4]) < 0),
        f"shared {rows[0, 1]:.1e} to {rows[-1, 1]:.1e}, monolithic "
        f"{rows[0, 4]:.1e} to {rows[built, 4][-1]:.1e}",
    )

    free = np.asarray(problem.free(test_mus[0]))
    n_free = int(free.sum())
    full = POD(r=n_free, space=SPACE, structure="monolithic").build(
        scimba.xp.asarray(np.diag(free))
    )
    rom = LinearROM.build(problem, full, train_mus, structure=structure)
    e_full = rom_error(rom, full, test_mus, test)
    check(
        "r = all free DOFs reproduces the FOM",
        e_full < 1e-10,
        f"n = {n_free}: {e_full:.1e}",
    )

    print(f"\ntotal time {time.perf_counter() - t_start:.0f} s")
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
