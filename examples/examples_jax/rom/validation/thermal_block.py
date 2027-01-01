"""Linear ROM of the thermal block: detection, POD, Galerkin, weak greedy.

Problem (the classical thermal block, 3x3 subdomains):

    -div(mu_b grad u) = 0   in Omega = (0, 1)^2,  mu_b on the block b,
    mu grad u . n = 1        on the south side (incoming flux),
    u = 0                    on the north side,
    mu grad u . n = 0        on the east and west sides.

Parameters: the 9 conductivities mu_b in [0.1, 10], log-uniform.
Discretisation: Q2 Lagrange on 20x20 cells (1681 DOFs, 1640 free).

What it shows and checks (PASS/FAIL lines):

1. ``detect``: linear in u, mu in the operator only, affine (9 terms in the
   cells' tangent, verified on a held-out parameter);
2. POD decay of the training snapshots;
3. Galerkin ``LinearROM`` error against the projection error of the basis,
   for r = 1 ... 24: in the energy norm of each parameter the Galerkin
   solution is the best approximation in the span (ROM error <= error of
   the L2 projection), in L2 it is within a small factor;
4. a full basis (r = all free DOFs) reproduces the FOM;
5. online time of the reduced solve against the FOM solve;
6. a weak greedy basis (FOM residual estimator, dual L2 norm) against POD.

Run (about 1 min on two CPU threads):
``python examples/examples_jax/rom/validation/thermal_block.py``.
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
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.rom.basis import POD, WeakGreedy
from scimba_jax.rom.detect import detect
from scimba_jax.rom.inner_product import InnerProduct
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

DIM = 2
N_BLOCKS = 3
N_TRAIN, N_TEST = 60, 20
RANKS = [1, 2, 4, 8, 12, 16, 24]

CHECKS = []


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


# ----------------------------------------------------------------------
# The parametric problem
# ----------------------------------------------------------------------
def q2_space(n_cells):
    """Q2 Lagrange on ``n_cells``."""
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=5)
    return lagrange_space(mesh, 2, by_logical=False)


SPACE = q2_space((20, 20))


class BlockConductivity(ScimbaPytree):
    """``mu_b I`` on the block ``b`` of the 3x3 partition (``mu`` a leaf)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        cell = scimba.xp.clip(scimba.xp.floor(N_BLOCKS * x), 0, N_BLOCKS - 1)
        b = cell.astype(int)
        return self.mu[b[0] + N_BLOCKS * b[1]] * scimba.xp.eye(DIM)


def _zero(x):
    return scimba.xp.zeros(())


def _zero1(x):
    return scimba.xp.zeros(1)


def _flux(x):
    return scimba.xp.ones(1)


def build(_shared, mu):
    """The thermal block scheme of one parameter (not solved)."""
    return scheme_on(SPACE, mu)


def scheme_on(space, mu):
    """The thermal block scheme of one parameter on ``space``."""
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main", EllipticWeakForm(dim=DIM, A=BlockConductivity(mu), f=_zero)
    )
    model.add_boundary_condition("north", Dirichlet(_zero1))
    model.add_boundary_condition("south", Neumann(_flux))
    model.add_boundary_condition("east", Neumann(_zero1))
    model.add_boundary_condition("west", Neumann(_zero1))
    return EllipticFEscheme(model, space)


def fom_preconditioner():
    """A multigrid V-cycle set up in each solve on that parameter's scheme.

    Q2 on 20x20, 10x10 and 5x5 cells, Galerkin coarse operators; the
    hierarchy is built once (at mu = 1) for its structure only.
    """
    reference = scimba.xp.ones(N_BLOCKS**2)
    hierarchy = build_hierarchy_structured(
        lambda n: scheme_on(SPACE if n == (20, 20) else q2_space(n), reference),
        (20, 20),
        3,
    )
    return per_solve(MG(hierarchy, setup=False))


def log_uniform(seed, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(10.0 ** rng.uniform(-1.0, 1.0, (n, N_BLOCKS**2)))


def rom_error(rom, basis, mus, reference):
    """Largest relative L2 error of the reduced solutions over ``mus``."""
    a = rom.solve_batch(mus)
    full = rom.field(a, mus).dofs()
    ip = basis.full_inner_product()
    errors = ip.norm(full.T - reference.full()) / ip.norm(reference.full())
    return float(np.max(np.asarray(errors)))


def projection_error(basis, reference):
    return float(np.max(np.asarray(basis.projection_error(reference.values, True))))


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
    # CG with a multigrid set up in each solve on that parameter's scheme
    # (measured iterations in rom/NOTES.md: Jacobi of one scheme, of each
    # scheme, multigrid of each scheme).
    solver = LinearKrylov(tol=1e-12, preconditioner=fom_preconditioner())
    problem = ParametricProblem(build, solver=solver)
    train_mus, test_mus = log_uniform(0, N_TRAIN), log_uniform(1, N_TEST)

    # 1. detection ------------------------------------------------------
    structure = detect(problem, train_mus)
    print("== detect ==")
    print(
        f"linear {structure.linear}, mu in operator {structure.operator_parametric}, "
        f"in right-hand side {structure.rhs_parametric}, in lifting "
        f"{structure.lifting_parametric}, affine {structure.affine}"
    )
    print(f"{'kind/part':<22}{'entries':>9}{'moving':>9}{'rank':>6}  affine  held-out")
    for k in structure.kinds:
        held = "-" if k.holdout_error is None else f"{k.holdout_error:.1e}"
        print(
            f"{k.kind + '/' + k.part:<22}{k.size:>9}{k.n_varying:>9}{k.rank:>6}"
            f"  {str(k.affine):<6}  {held}"
        )
    print(f"largest exact check: {max(structure.checks.values()):.1e}")
    cells_d = structure.kind("cells", "D")
    check(
        "detect",
        structure.linear
        and structure.operator_parametric
        and not structure.rhs_parametric
        and structure.affine
        and cells_d.rank == N_BLOCKS**2,
        f"linear, affine, {cells_d.rank} operator terms (one per block), "
        f"held-out {cells_d.holdout_error:.1e}",
    )

    # 2. snapshots and POD ----------------------------------------------
    start = time.perf_counter()
    train = problem.snapshots(train_mus, with_residuals=True)
    test = problem.snapshots(test_mus)
    t_snap = time.perf_counter() - start
    pod = POD(r=max(RANKS), space=SPACE).build(train)
    s = np.asarray(pod.singular_values)
    print(f"\n== POD ({N_TRAIN} training snapshots, {t_snap:.1f} s) ==")
    print("s_i / s_0:", " ".join(f"{v:.1e}" for v in (s / s[0])[: max(RANKS)]))

    # 3. Galerkin ROM against the projection ------------------------------
    print("\n== Galerkin LinearROM, max relative L2 error over 20 test parameters ==")
    print("(energy ratio: max over mu of ||u - u_rom||_mu / ||u - P u||_mu)")
    print(f"{'r':>4}{'ROM':>11}{'projection':>12}{'L2 ratio':>10}{'energy ratio':>14}")
    energies = [InnerProduct.energy(build(None, mu)) for mu in test_mus]
    errors, projections, e_ratios = [], [], []
    for r in RANKS:
        basis = pod.truncate(r)
        rom = LinearROM.build(problem, basis, train_mus, structure=structure)
        errors.append(rom_error(rom, basis, test_mus, test))
        projections.append(projection_error(basis, test))
        e_ratios.append(energy_ratio(rom, basis, test_mus, test, energies))
        print(
            f"{r:>4}{errors[-1]:>11.2e}{projections[-1]:>12.2e}"
            f"{errors[-1] / projections[-1]:>10.2f}{e_ratios[-1]:>14.3f}"
        )
    ratios = np.asarray(errors) / np.asarray(projections)
    check(
        "ROM error decreases with r",
        np.all(np.diff(errors) < 0),
        f"{errors[0]:.1e} (r=1) to {errors[-1]:.1e} (r={RANKS[-1]})",
    )
    check(
        "Galerkin optimal in the energy norm",
        max(e_ratios) <= 1.0 + 1e-8,
        f"energy ratio at most {max(e_ratios):.3f}",
    )
    # In L2 the ratio is a constant of the contrast (mu_max / mu_min up to
    # 100 here): measured at most 5.4 (20x20), threshold 10.
    check(
        "ROM error close to the projection error in L2",
        ratios.max() < 10.0,
        f"ratio ROM / projection at most {ratios.max():.2f}",
    )

    # 4. full basis -----------------------------------------------------
    free = np.asarray(problem.free(test_mus[0]))
    n_free = int(free.sum())
    full_basis = POD(r=n_free, space=SPACE).build(scimba.xp.asarray(np.diag(free)))
    full_rom = LinearROM.build(problem, full_basis, train_mus, structure=structure)
    e_full = rom_error(full_rom, full_basis, test_mus, test)
    check(
        "r = all free DOFs reproduces the FOM",
        e_full < 1e-10,
        f"r = {n_free}: error {e_full:.1e}",
    )

    # 5. online time ----------------------------------------------------
    rom = LinearROM.build(problem, pod.truncate(16), train_mus, structure=structure)
    fom_one = scimba.jit(lambda p, mu: p.solve(mu)[0])
    fom_batch = scimba.jit(lambda p, mus: p.solve_batch(mus)[0])
    fom_one(problem, test_mus[0]).block_until_ready()
    fom_batch(problem, test_mus).block_until_ready()
    rom.solve_pure(test_mus[0])[0].block_until_ready()
    rom.solve_batch(test_mus).block_until_ready()

    def best(fn, n=5):
        times = []
        for _ in range(n):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        return min(times)

    t_fom = best(lambda: fom_one(problem, test_mus[1]).block_until_ready())
    t_rom = best(lambda: rom.solve_pure(test_mus[1])[0].block_until_ready())
    t_fom_b = best(lambda: fom_batch(problem, test_mus).block_until_ready())
    t_rom_b = best(lambda: rom.solve_batch(test_mus).block_until_ready())
    print(f"\n== online time (r = 16, N = {SPACE.dofsl.size}, compiled, best of 5) ==")
    print(f"{'':<22}{'FOM':>10}{'ROM':>10}{'speed-up':>10}")
    print(
        f"{'one solve [ms]':<22}{1e3 * t_fom:>10.2f}{1e3 * t_rom:>10.3f}{t_fom / t_rom:>10.0f}"
    )
    print(
        f"{'batch of 20 [ms]':<22}{1e3 * t_fom_b:>10.2f}{1e3 * t_rom_b:>10.3f}"
        f"{t_fom_b / t_rom_b:>10.0f}"
    )
    # One reduced solve costs the m magic cells plus a 16 x 16 system, a few
    # 0.1 ms of dispatch on CPU, whatever N; the FOM grows with N.
    check(
        "ROM batch faster than FOM batch",
        t_rom_b < t_fom_b,
        f"speed-up {t_fom_b / t_rom_b:.0f} on 20 parameters",
    )

    # 6. weak greedy against POD ------------------------------------------
    greedy_ranks = [r for r in RANKS if r <= 16]
    greedy = WeakGreedy(r=max(greedy_ranks), space=SPACE).build(
        train, residuals=train.residual
    )
    print("\n== weak greedy (FOM residual estimator) against POD, test errors ==")
    print(f"{'r':>4}{'greedy ROM':>12}{'greedy proj.':>14}{'POD ROM':>10}")
    g_errors = []
    for i, r in enumerate(greedy_ranks):
        basis = greedy.truncate(r)
        rom = LinearROM.build(problem, basis, train_mus, structure=structure)
        g_errors.append(rom_error(rom, basis, test_mus, test))
        print(
            f"{r:>4}{g_errors[-1]:>12.2e}{projection_error(basis, test):>14.2e}"
            f"{errors[i]:>10.2e}"
        )
    picks = np.asarray(greedy.selected).tolist()
    print(f"greedy picks (training indices): {picks}")
    check(
        "weak greedy ROM error decreases with r",
        np.all(np.diff(g_errors) < 0),
        f"{g_errors[0]:.1e} to {g_errors[-1]:.1e}, {len(set(picks))} distinct picks",
    )
    check(
        "weak greedy within a factor 5 of POD",
        g_errors[-1] < 5.0 * errors[len(greedy_ranks) - 1],
        f"r = {greedy_ranks[-1]}: greedy {g_errors[-1]:.1e}, "
        f"POD {errors[len(greedy_ranks) - 1]:.1e}",
    )

    print(f"\ntotal time {time.perf_counter() - t_start:.0f} s")
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
