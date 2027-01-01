"""Slow runs moved from tests/test_jax/rom/test_time_hamiltonian.py (each over 5 s); run by hand, not by pytest."""

import time

import jax
from test_jax.rom.test_time_hamiltonian import (  # noqa: F401
    DT,
    VerletFlowSep,
    Wave,
    cases,
)

import scimba


def bench_online_cost_does_not_depend_on_the_fom_size():
    stats = {}
    for n_cells in (32, 64):
        case = Wave(n_cells, steps=40)
        rom = case.model(4)
        flow = rom.flow(VerletFlowSep, DT)
        mus = case.train_mus
        z0 = rom.initial_batch(mus)
        run = lambda: jax.block_until_ready(  # noqa: E731
            rom.trajectories(flow, mus, 0.0, DT, 100, z0=z0)
        )
        run()
        times = []
        for _ in range(4):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        stats[n_cells] = (
            int(case.train.states.shape[-1]),
            min(times),
            rom.n_entity_programs(),
        )
        z = scimba.xp.zeros(rom.n_reduced)
        t = scimba.xp.asarray([0.0])
        dims = cases.intermediate_dims(
            lambda m, tt, zz, mu: m.energy(tt, zz, mu), rom, t, z, mus[0]
        )
        assert stats[n_cells][0] not in dims
    (n1, t1, e1), (n2, t2, e2) = stats[32], stats[64]
    print(
        f"hamiltonian online cost: N={n1} {t1 * 1e3:.2f} ms, N={n2} {t2 * 1e3:.2f} ms, "
        f"entities {e1}/{e2}"
    )
    assert e1 <= 24 and e2 <= 24
    assert t2 < 2.0 * t1
