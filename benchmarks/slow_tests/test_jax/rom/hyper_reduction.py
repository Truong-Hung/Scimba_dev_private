"""Slow runs moved from tests/test_jax/rom/test_hyper_reduction.py (each took more than 10 s)."""

import numpy as np
import pytest
from test_jax.rom.test_hyper_reduction import (
    LIFTED_RANGE,
    LIFTED_SPACE,
    EmpiricalQuadrature,
    LinearROM,
    _exact_operator_rom,
    _relative,
    _uniform,
    build_lifted,
    pytest,
    singular_case,
    thermal_case,
)

import scimba
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.rom.basis import POD
from scimba_jax.rom.detect import detect
from scimba_jax.rom.hyperreduction import OperatorEIM
from scimba_jax.rom.hyperreduction.operator_eim import (
    _flux_vectors,
    _operator_columns,
    build_operator_interpolation,
)
from scimba_jax.rom.linear import LinearROM
from scimba_jax.rom.problem import ParametricProblem, first_item, pointwise_batch


@pytest.mark.parametrize("which", ["singular", "thermal"])
def bench_quadrature_error_against_sampled_entities(which, singular_case, thermal_case):
    """ECSW against the number of entities, next to the operator EIM."""
    case = singular_case if which == "singular" else thermal_case
    problem, mus, test_mus, basis, structure = case
    reference = _exact_operator_rom(problem, basis, test_mus)
    rows = []
    for n_entities in (4, 8, 16, 32):
        rom, report = LinearROM.build(
            problem,
            basis,
            mus,
            structure=structure,
            hyper_reduction=EmpiricalQuadrature(n_entities=n_entities, tol=1e-12),
            return_report=True,
        )
        rows.append(
            (
                "ecsw",
                n_entities,
                report["entity_programs"],
                _relative(rom.solve_batch(test_mus), reference),
            )
        )
    for m in (2, 4, 8) if which == "singular" else (None,):
        rom, report = LinearROM.build(
            problem,
            basis,
            mus,
            structure=structure,
            hyper_reduction=OperatorEIM(m=m),
            return_report=True,
        )
        rows.append(
            (
                "eim",
                m,
                report["entity_programs"],
                _relative(rom.solve_batch(test_mus), reference),
            )
        )
    print(f"\n[{which}] method, size, entity programs, error vs the unreduced ROM")
    for row in rows:
        print(f"  {row[0]:5s} {row[1]!s:>5} {row[2]:5d} {row[3]:.1e}")
    ecsw = [r[3] for r in rows if r[0] == "ecsw"]
    assert ecsw[-1] < 1e-2 * ecsw[0]
    assert ecsw[-1] < 1e-3


@pytest.mark.parametrize("which", ["singular", "lifted"])
def bench_operator_eim_is_the_former_build_bit_for_bit(which, singular_case):
    """Terms, online coefficients and solutions of the build before 2026-10-29."""
    if which == "singular":
        problem, mus, test_mus, basis, structure = singular_case
        m = {("cells", "D"): 8}
    else:
        problem = ParametricProblem(build_lifted, solver=LinearSolve())
        mus, test_mus = _uniform(3, *LIFTED_RANGE, 8), _uniform(4, *LIFTED_RANGE, 3)
        basis = POD(r=3, space=LIFTED_SPACE).build(problem.snapshots(mus))
        structure = detect(problem, mus)
        m = None
    rom = LinearROM.build(
        problem, basis, mus, structure=structure, hyper_reduction=OperatorEIM(m=m)
    )
    hyper = rom.hyper_reduction
    # The former LinearROM.build, step by step.
    batch = pointwise_batch(problem, mus)
    template = first_item(batch)
    interpolation = build_operator_interpolation(template, batch, m, 1e-14)
    scheme, phi = problem.scheme(mus[0]), basis.full_modes()
    free = problem.free(mus[0])
    d_const, d_modes = interpolation.term_tangents(template, "D")
    n_const, n_modes = interpolation.term_tangents(template, "N")
    a_phi = _operator_columns(scheme, d_const, d_modes, phi) * free[None, :, None]
    r_vec = _flux_vectors(scheme, n_const, n_modes) * free[None, :]
    assert np.allclose(
        np.asarray(hyper.a_terms),
        np.asarray(scimba.xp.einsum("na,jnb->jab", phi, a_phi)),
    )
    assert np.allclose(np.asarray(hyper.b_terms), np.asarray(r_vec @ phi))
    # Online: the former coefficients read the lifting on every DOF.
    former = scimba.jit(
        lambda p, mu: (
            interpolation.coefficients(p, mu, "D"),
            interpolation.coefficients(p, mu, "N"),
        )
    )
    now = scimba.jit(lambda h, p, mu: h.coefficients(p, mu))
    for mu in test_mus:
        for a, b in zip(former(problem, mu), now(hyper, problem, mu)):
            assert np.allclose(np.asarray(a), np.asarray(b))
    print(
        f"\n[{which}] {hyper.n_entity_programs()} entity programs, closure "
        f"{hyper.plan.n_cells} cells of {scheme.variables.mesh.n_cells_total}"
    )
