"""Slow runs moved from tests/test_jax/rom/test_manifold_time.py (each over 5 s); run by hand, not by pytest."""

import time

import jax
import pytest
from test_jax.rom.test_manifold_time import (  # noqa: F401
    DT,
    HYPERS,
    Burgers,
    EmpiricalQuadrature,
    ImplicitEulerFlow,
    ReducedTimeScheme,
    Rk4Flow,
    burgers,
)

from scimba_jax.rom.hyperreduction.operator_eim import l2_product


from test_jax.rom.test_manifold_time import (PODClosureManifold, ReducedModel, TimePOD, TimeSnapshots, np, sc, scimba)  # noqa: F401

@pytest.mark.parametrize("name", list(HYPERS))
def bench_disguised_linear_manifold_is_the_pod_rom(burgers, name):
    make, projection, extra = HYPERS[name]
    kw = {}
    if extra == "metric":
        kw["residual_metric"] = l2_product((burgers.train.spaces[0],))
    pod = burgers.build(make(), projection=projection, **kw)
    man = burgers.build(make(), burgers.disguised(), projection, **kw)
    gaps = {}
    if projection == "galerkin":
        for flow, options in ((Rk4Flow, {}), (ImplicitEulerFlow, {"newton_iter": 2})):
            za = pod.trajectories(pod.flow(flow, DT, **options), burgers.mus, 0, DT, 20)
            zb = man.trajectories(man.flow(flow, DT, **options), burgers.mus, 0, DT, 20)
            gaps[flow.__name__] = burgers.gap(pod, za, man, zb)
    for scheme in ("implicit_euler", "bdf2"):
        za = ReducedTimeScheme(pod, DT, projection, 2, scheme)
        zb = ReducedTimeScheme(man, DT, projection, 2, scheme)
        gaps[scheme] = burgers.gap(
            pod,
            za.trajectories(burgers.mus, 0.0, 20),
            man,
            zb.trajectories(burgers.mus, 0.0, 20),
        )
    print(f"{name}: disguised linear vs POD {gaps}")
    assert max(gaps.values()) < 1e-12


def bench_online_cost_does_not_depend_on_the_fom_size():
    stats = {}
    for n_cells in (32, 256):
        case = Burgers(n_cells, 20)
        rom = case.build(EmpiricalQuadrature(n_entities=12), case.nonlinear())
        z0 = rom.initial_batch(case.mus)
        step = ReducedTimeScheme(rom, DT, n_iter=2)
        run = lambda: jax.block_until_ready(  # noqa: E731
            step.trajectories(case.mus, 0.0, 100, z0=z0)
        )
        run()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        stats[n_cells] = (min(times), rom.n_entity_programs())
    (t1, e1), (t2, e2) = stats[32], stats[256]
    print(f"online cost: N=33 {t1 * 1e3:.2f} ms, N=257 {t2 * 1e3:.2f} ms")
    assert e1 == e2
    assert t2 < 2.0 * t1


def bench_gradient_flow_on_a_closure_manifold():
    low, high, dt, steps = [0.1, 0.6], [0.3, 1.2], 0.005, 30
    problem = sc.allen_cahn(6)
    train = TimeSnapshots.compute(
        problem, sc.uniform(0, low, high, 4), 0.0, dt, steps, flow=Rk4Flow
    )
    mus = sc.uniform(1, low, high, 2)
    big = TimePOD(r=10, space=train.spaces[0]).build(train)
    closure = PODClosureManifold.fit(big, 3, train.to_snapshots("time_parameter"))
    rom, report = ReducedModel.build(
        problem,
        None,
        train,
        manifold=closure,
        structure="gradient_flow",
        time_stride=2,
        return_report=True,
    )
    space = rom.vector_field_space()
    field = space.create_variables()[0]
    z = scimba.xp.asarray([0.3, -0.2, 0.1])
    t = scimba.xp.asarray([0.01])
    structured = np.asarray(field(space, t, z, mus[0]))
    galerkin = np.asarray(rom.field(t, z, mus[0]))
    gap = np.abs(structured - galerkin).max() / np.abs(galerkin).max()
    traj = rom.trajectories(rom.flow(Rk4Flow, dt), mus, 0.0, dt, steps)
    energies = scimba.jit(
        lambda m, zz, ms: scimba.vmap(
            lambda tr, mu: scimba.vmap(lambda s: m.energy(t, s, mu)[0])(tr)
        )(zz, ms)
    )(rom, traj, mus)
    rise = float(np.diff(np.asarray(energies), axis=1).max())
    print(
        f"gradient flow on a manifold: structured vs Galerkin {gap:.1e}, "
        f"potential defect {report['potential_defect']:.1e}, largest rise {rise:.1e}"
    )
    assert gap < 1e-12 and report["potential_defect"] < 1e-12
    assert rise < 0.0
