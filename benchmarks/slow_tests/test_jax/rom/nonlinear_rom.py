"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.rom.test_nonlinear_rom import (
    DG,
    FEM_FINE,
    Case,
    _intermediate_dims,
    _relative,
    build,
    build_dg,
    fem,
    fem_reference,
)

import scimba
from scimba_jax.rom.hyperreduction import (
    EmpiricalQuadrature,
    NonlinearTermDEIM,
    ResidualDEIM,
)


def bench_full_hyper_reductions_are_the_unreduced_rom(fem, fem_reference):
    """ECSW, every entity weight 1; DEIM at the full rank of the residual."""
    rom, _ = fem.rom(EmpiricalQuadrature(full=True))
    a = rom.solve_batch(fem.test)
    ecsw = _relative(a, fem_reference)
    rom, report = fem.rom(ResidualDEIM(m=None, tol=0.0))
    deim = _relative(rom.solve_batch(fem.test), fem_reference)
    print(
        f"\n[full] ECSW {ecsw:.1e}, DEIM {report['magic_dofs']} magic DOFs {deim:.1e}"
    )
    # Measured 3e-14 and 9e-8: the 48 residual snapshots span 31 of the 35
    # free DOFs, so the test residuals are interpolated, not reproduced.
    assert ecsw < 1e-12
    assert deim < 1e-6


def bench_accuracy_against_r(fem):
    """Slow check: accuracy against r."""
    errors = []
    for r in (2, 8):
        basis = fem.full_basis.truncate(r)
        rom, _ = fem.rom(ResidualDEIM(m=2 * r), basis=basis)
        errors.append(
            (
                fem.error(rom.solve_batch(fem.test), basis),
                fem.error(fem.reference(basis), basis),
            )
        )
    print("\n[r] (DEIM m = 2r, unreduced):", [f"{a:.1e}/{b:.1e}" for a, b in errors])
    # Measured at r = 2, 4, 8: 1.9e-2/1.7e-2, 2.9e-3/2.8e-3, 2.8e-4/2.7e-4.
    assert errors[1][0] < 0.05 * errors[0][0]
    for hyper, unreduced in errors:
        assert hyper < 2.0 * unreduced


def bench_online_program_has_no_full_size_value():
    """Q1 12x12 (N = 169): the online system computes nothing of size N."""
    case = Case(build, FEM_FINE, r=4, n_train=8, n_test=1)
    n = int(case.snapshots.values.shape[0])
    for hyper in (EmpiricalQuadrature(n_entities=8, tol=0.0), ResidualDEIM(m=8)):
        rom, report = case.rom(hyper)
        dims = _intermediate_dims(rom, case.test[0])
        print(f"\n[online] {report['hyper_reduction']}: largest dim {max(dims)}")
        assert n not in dims


@pytest.mark.parametrize("which", ["ecsw-galerkin", "deim-lspg"])
def bench_gradient_against_finite_differences(fem, which):
    """Slow check: gradient against finite differences."""
    if which == "ecsw-galerkin":
        rom, _ = fem.rom(EmpiricalQuadrature(n_entities=12))
    else:
        rom, _ = fem.rom(ResidualDEIM(m=8), projection="lspg")

    def output(mu):
        a, _ = rom.solve_pure(mu)
        return scimba.xp.sum(a * a) + a[0]

    mu = fem.test[0]
    grad = np.asarray(scimba.grad(output)(mu))
    h = 1e-6
    fd = np.array(
        [
            (float(output(mu.at[i].add(h))) - float(output(mu.at[i].add(-h)))) / (2 * h)
            for i in range(3)
        ]
    )
    rel = np.max(np.abs(grad - fd)) / np.max(np.abs(fd))
    print(f"\n[gradient {which}] {grad} fd {fd} relative {rel:.1e}")
    # Measured 1e-10 (ECSW) and 1e-9 (LSPG, exact adjoint).
    assert rel < 1e-6


def bench_dg_nonlinear():
    """Slow check: dg nonlinear."""
    case = Case(build_dg, DG, r=3, n_train=8, n_test=1)
    reference = case.reference()
    out = {}
    for name, hyper in (
        ("full", EmpiricalQuadrature(full=True)),
        ("deim", ResidualDEIM(m=8, method="qdeim")),
    ):
        rom, report = case.rom(hyper)
        out[name] = (
            report["entities"],
            _relative(rom.solve_batch(case.test), reference),
        )
    print("\n[dg]", out, f"unreduced error {case.error(reference):.1e}")
    # Measured: full 9e-16, ECSW 4.7e-4, Q-DEIM 1.1e-3. The ECSW accuracy on DG
    # is no longer checked here (time budget; ECSW is tested on FEM above).
    assert out["full"][1] < 1e-9
    assert out["deim"][1] < 3e-2
    assert set(out["deim"][0]) >= {"cells", "interior_faces"}


def bench_accuracy_against_sampled_entities(fem, fem_reference):
    rows = []
    for n_ent in (6, 24):
        rom, report = fem.rom(EmpiricalQuadrature(n_entities=n_ent, tol=0.0))
        a = rom.solve_batch(fem.test)
        rows.append(("ECSW", report["entity_programs"], _relative(a, fem_reference)))
    for m in (6, 24):
        rom, report = fem.rom(ResidualDEIM(m=m))
        a = rom.solve_batch(fem.test)
        rows.append(("DEIM", report["entity_programs"], _relative(a, fem_reference)))
    print("\n[sample size] (method, entities, distance to the unreduced ROM)")
    for row in rows:
        print(f"  {row[0]} {row[1]:3d} {row[2]:.1e}")
    ecsw = [r[2] for r in rows if r[0] == "ECSW"]
    deim = [r[2] for r in rows if r[0] == "DEIM"]
    # Two sizes (the study over sizes is a benchmark). Measured at the sizes
    # 6 / 12 / 24: ECSW 1.5, 5.7e-2, 2.9e-3; DEIM 8.7e-4, 2.2e-4, 3.6e-6.
    assert ecsw[1] < 0.1 * ecsw[0] and ecsw[1] < 1e-2
    assert deim[1] < 0.1 * deim[0] and deim[1] < 1e-2


@pytest.mark.parametrize(
    "name, make, bound",
    [
        # m < n is allowed when the linear part is exact (measured 1.8e-2).
        ("term m=3", lambda: NonlinearTermDEIM(m=3), 0.1),
        # Measured 5.9e-4 (oversampled) and 2.8e-5 / 3.4e-5 (nonlinear term):
        # thresholds with a margin of about 10.
        ("oversampled m=6 p=12", lambda: ResidualDEIM(m=6, n_points=12), 5e-3),
        ("term m=12", lambda: NonlinearTermDEIM(m=12), 3e-4),
        (
            "term+proj m=12",
            lambda: NonlinearTermDEIM(m=12, snapshots="solutions+projected"),
            3e-4,
        ),
    ],
)
def bench_oversampled_and_nonlinear_term_deim(fem, fem_reference, name, make, bound):
    """Gappy POD points (n_points > m) and the classical nonlinear-term DEIM."""
    rom, _ = fem.rom(make())
    a, solve = rom.solve_batch(fem.test, return_report=True)
    assert bool(solve.converged.all()), name
    assert _relative(a, fem_reference) < bound
