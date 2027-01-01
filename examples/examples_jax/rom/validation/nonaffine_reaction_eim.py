"""Linear ROM with a non-affine coefficient: operator EIM with m terms.

Problem:

    -div(K grad u) + c(x; mu) u = 1   in Omega = (0, 1)^2,
    u = 0 on the boundary,   K = (1 + 0.3 y) I,
    c(x; mu) = 1 / sqrt((x - mu_0)^2 + (y - mu_1)^2),

the coefficient of the classical EIM benchmark (Grepl, Maday, Nguyen and
Patera, M2AN 41, 2007). Parameters: mu in [-1, -0.01]^2 (uniform): the
singularity approaches the corner (0, 0).
The reaction coefficient is not affine in mu: the pointwise tangent of the
cells is interpolated by an empirical interpolation (POD of the training
tangents, DEIM points) with m terms,
``D(mu) ~ D^0 + sum_{q <= m} theta_q(mu) Xi_q``, theta read online at the m
magic points (m cells evaluated).
Discretisation: Q1 Lagrange on 20x20 cells (441 DOFs, 361 free).

A smooth coefficient such as exp(mu (x + y)), mu in [0, 3], is not a good
test of the interpolation here: its tangents over 20 training parameters (measured on 8x8 cells)
have a spectrum at round-off (1e-10) after 9 terms, so ``detect`` finds it
numerically affine (9 exact terms, verified on a held-out parameter).

The reference of the hyper-reduction is the Galerkin ROM on the exact
operator (``reduced_galerkin_solve``: the reduced system projected from the
scheme's own residual, no interpolation). Its distance to the FOM is the
basis error; the distance of the EIM ROM to it is the interpolation error.

The same reduced model with an empirical quadrature (ECSW,
``hyper_reduction=EmpiricalQuadrature(n_entities=...)``): a weighted subset of
the cells, the weights from a nonnegative least-squares fit of the reduced
operator and right-hand side over the training parameters.

Checks (PASS/FAIL lines): ``detect`` finds the problem linear and the cells'
tangent not affine; the interpolation error decreases with m for every r;
at the largest m it is far below the basis error, so the ROM error is the
exact-operator ROM error; the ECSW error decreases with the number of
sampled cells.

Run (about 1 min on two CPU threads):
``python examples/examples_jax/rom/validation/nonaffine_reaction_eim.py``.
"""

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.hyperreduction import EmpiricalQuadrature, OperatorEIM
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.rom.reduced_solve import reduced_galerkin_solve
from scimba_jax.utils.scimba_pytree import ScimbaPytree

DIM = 2
LOW, HIGH = [-1.0, -1.0], [-0.01, -0.01]
N_TRAIN, N_TEST = 40, 10
RANKS = [2, 4, 8, 12]
TERMS = [1, 2, 4, 8, 12, 16, 24, 32]
ECSW_RANK = 8
ECSW_ENTITIES = [16, 32, 64, 128, 256]

CHECKS = []


def check(name, ok, detail):
    """Print and record one validation line."""
    CHECKS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


SPACE = lagrange_space(
    cartesian_mesh(n_cells=(20, 20), quad_order=3), 1, by_logical=False
)


class SingularReaction(ScimbaPytree):
    """``1 / |x - mu|``: not affine in ``mu``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d0, d1 = x[0] - self.mu[0], x[1] - self.mu[1]
        return 1.0 / scimba.xp.sqrt(d0 * d0 + d1 * d1)


def _diffusion(x):
    return scimba.xp.eye(DIM) * (1.0 + 0.3 * x[1])


def _one(x):
    return scimba.xp.ones(())


def _zero1(x):
    return scimba.xp.zeros(1)


def build(_shared, mu):
    """The scheme of ``mu`` (not solved)."""
    form = EllipticWeakForm(dim=DIM, A=_diffusion, c=SingularReaction(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticFEscheme(model, SPACE)


def uniform(seed, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 2)))


def main():
    t_start = time.perf_counter()
    # Matrix-free FOM solver (Krylov); a dense LinearSolve does not scale to 20x20.
    solver = LinearKrylov(
        tol=1e-12,
        preconditioner=coloured_jacobi(build(None, scimba.xp.asarray([-0.5, -0.5]))),
    )
    problem = ParametricProblem(build, solver=solver)
    train_mus, test_mus = uniform(0, N_TRAIN), uniform(1, N_TEST)

    structure = detect(problem, train_mus)
    cells_d = structure.kind("cells", "D")
    print("== detect ==")
    print(
        f"linear {structure.linear}, mu in operator {structure.operator_parametric}, "
        f"in right-hand side {structure.rhs_parametric}, affine {structure.affine}"
    )
    print(
        "cells/D singular values s_i / s_0:",
        " ".join(f"{v:.1e}" for v in cells_d.singular_values[:12]),
    )
    check(
        "detect",
        structure.linear and structure.operator_parametric and not cells_d.affine,
        "linear in u, operator parametric, cells' tangent not affine",
    )

    train = problem.snapshots(train_mus)
    test = problem.snapshots(test_mus)
    pod = POD(r=max(RANKS), space=SPACE).build(train)
    ip = pod.full_inner_product()
    exact = test.full()

    def relative(full, reference):
        return float(np.max(np.asarray(ip.norm(full - reference) / ip.norm(reference))))

    print("\n== max relative L2 errors over 10 test parameters ==")
    print("ROM: the EIM model against the FOM; EIM: against the exact-operator ROM")
    header = f"{'r':>3}{'exact-op ROM':>14}" + "".join(
        f"{'m=' + str(m):>10}" for m in TERMS
    )
    tables = {"ROM": [], "EIM": []}
    references = {}
    for r in RANKS:
        basis = pod.truncate(r)
        ref = scimba.xp.stack(
            [reduced_galerkin_solve(basis, build(None, mu)).dofs() for mu in test_mus],
            axis=1,
        )
        references[r] = relative(ref, exact)
        row_rom, row_eim = [], []
        for m in TERMS:
            rom = LinearROM.build(
                problem,
                basis,
                train_mus,
                structure=structure,
                hyper_reduction=OperatorEIM(m=m),
            )
            full = rom.field(rom.solve_batch(test_mus), test_mus).dofs().T
            row_rom.append(relative(full, exact))
            row_eim.append(relative(full, ref))
        tables["ROM"].append(row_rom)
        tables["EIM"].append(row_eim)
    for name, table in tables.items():
        print(f"\n[{name}]")
        print(header)
        for r, row in zip(RANKS, table):
            print(f"{r:>3}{references[r]:>14.2e}" + "".join(f"{v:>10.2e}" for v in row))

    eim = np.asarray(tables["EIM"])
    rom_err = np.asarray(tables["ROM"])
    decreasing = all(np.all(np.diff(row) < 0) for row in eim)
    check(
        "EIM error decreases with m",
        decreasing and np.all(eim[:, -1] < 1e-6 * eim[:, 0]),
        f"every r; m=1: {eim[:, 0].max():.1e}, m={TERMS[-1]}: {eim[:, -1].max():.1e}",
    )
    refs = np.asarray([references[r] for r in RANKS])
    gap = np.max(np.abs(rom_err[:, -1] - refs) / refs)
    check(
        "large m gives the exact-operator ROM",
        np.all(eim[:, -1] < 0.1 * refs) and gap < 1e-3,
        f"m={TERMS[-1]}: EIM error below 0.1 x the basis error for every r, "
        f"ROM errors equal to {gap:.1e} relative",
    )

    # The empirical quadrature (ECSW): a weighted subset of the cells, the
    # weights from the NNLS fit of the reduced operator and right-hand side
    # over the training parameters. Cost: one entity program per sampled cell
    # (the EIM above: one per magic point).
    r = ECSW_RANK
    basis = pod.truncate(r)
    ref = scimba.xp.stack(
        [reduced_galerkin_solve(basis, build(None, mu)).dofs() for mu in test_mus],
        axis=1,
    )
    row = []
    for n_entities in ECSW_ENTITIES:
        rom = LinearROM.build(
            problem,
            basis,
            train_mus,
            structure=structure,
            hyper_reduction=EmpiricalQuadrature(n_entities=n_entities, tol=1e-12),
        )
        full = rom.field(rom.solve_batch(test_mus), test_mus).dofs().T
        row.append(relative(full, ref))
    print(f"\n[ECSW against the exact-operator ROM, r = {r}]")
    print("".join(f"{'cells=' + str(n):>12}" for n in ECSW_ENTITIES))
    print("".join(f"{v:>12.2e}" for v in row))
    check(
        "ECSW converges to the exact-operator ROM",
        row[-1] < 1e-3 * row[0],
        f"{ECSW_ENTITIES[0]} cells: {row[0]:.1e}, {ECSW_ENTITIES[-1]} cells: "
        f"{row[-1]:.1e} (EIM m={TERMS[-1]}: {eim[RANKS.index(r), -1]:.1e})",
    )

    print(f"\ntotal time {time.perf_counter() - t_start:.0f} s")
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
