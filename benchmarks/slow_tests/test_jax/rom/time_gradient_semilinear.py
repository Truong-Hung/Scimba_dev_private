"""Slow runs moved from tests/test_jax/rom/test_time_gradient_semilinear.py (each over 5 s); run by hand, not by pytest."""

import pytest  # noqa: F401
from test_jax.rom.test_time_gradient_semilinear import (  # noqa: F401
    AC_DT,
    AC_HIGH,
    AC_LOW,
    RD_DT,
    RD_HIGH,
    RD_LOW,
    EmpiricalQuadrature,
    ImexEulerFlow,
    ReducedModel,
    Rk4Flow,
    TimePOD,
    TimeSnapshots,
    _error,
    _online_flops,
    allen_cahn,
    cases,
    scimba,
)


def bench_allen_cahn_online_cost_does_not_depend_on_the_fom_size():
    stats = {}
    for n_cells in (8, 16):
        problem = cases.allen_cahn(n_cells)
        mus = cases.uniform(0, AC_LOW, AC_HIGH, 6)
        snaps = TimeSnapshots.compute(problem, mus, 0.0, AC_DT, 20, flow=Rk4Flow)
        basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
        rom = ReducedModel.build(
            problem,
            basis,
            snaps,
            structure="gradient_flow",
            time_stride=2,
            hyper_reduction=EmpiricalQuadrature(n_entities=16, tol=1e-6),
        )
        flow = rom.flow(Rk4Flow, AC_DT, structured=True)
        stats[n_cells] = (
            _online_flops(rom, flow, mus, AC_DT, rom.initial_batch(mus)),
            rom.n_entity_programs(),
        )
    (f1, e1), (f2, e2) = stats[8], stats[16]
    assert e1 <= 16 and e2 <= 16
    # per entity: the fit keeps 10 to 16 of them
    assert f2 / e2 < 1.1 * f1 / e1


def bench_allen_cahn_error_falls_with_r(allen_cahn):
    errors, entities = [], []
    for r in (2, 4, 6):
        rom, report = allen_cahn.model(r, "gradient_flow", return_report=True)
        flow = rom.flow(Rk4Flow, allen_cahn.dt, structured=True)
        z = rom.trajectories(
            flow, allen_cahn.test_mus, 0.0, allen_cahn.dt, allen_cahn.steps
        )
        errors.append(_error(rom, allen_cahn.test, z))
        entities.append(report["entity_programs"])
    print(
        "allen-cahn r=2,4,6:",
        " ".join(f"{e:.2e}" for e in errors),
        "entities",
        entities,
    )
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-3


def bench_semilinear_online_cost_does_not_depend_on_the_fom_size():
    stats = {}
    for n_cells in (8, 16):
        problem = cases.reaction_diffusion(n_cells)
        mus = cases.uniform(0, RD_LOW, RD_HIGH, 6)
        snaps = TimeSnapshots.compute(problem, mus, 0.0, RD_DT, 20, flow=Rk4Flow)
        basis = TimePOD(r=4, space=snaps.spaces[0]).build(snaps)
        rom = ReducedModel.build(
            problem,
            basis,
            snaps,
            structure="semilinear",
            hyper_reduction=EmpiricalQuadrature(n_entities=16, tol=1e-6),
        )
        flow = rom.flow(ImexEulerFlow, RD_DT)
        stats[n_cells] = (
            _online_flops(rom, flow, mus, RD_DT, rom.initial_batch(mus)),
            rom.n_entity_programs(),
        )
    (f1, e1), (f2, e2) = stats[8], stats[16]
    assert f2 / e2 < 1.1 * f1 / e1
    z = scimba.xp.zeros(rom.n_reduced)
    t = scimba.xp.asarray([0.0])
    dims = cases.intermediate_dims(
        lambda m, tt, zz, mu: m.field(tt, zz, mu), rom, t, z, mus[0]
    )
    assert int(snaps.spaces[0].dofsl.size) not in dims
