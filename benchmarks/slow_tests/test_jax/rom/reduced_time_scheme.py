"""Slow runs moved from tests/test_jax/rom/test_reduced_time_scheme.py (each over 5 s); run by hand, not by pytest."""

import time

import jax
from test_jax.rom.test_reduced_time_scheme import (  # noqa: F401
    DT,
    Burgers,
    ReducedTimeScheme,
    ResidualDEIM,
)

import scimba
from tests.test_jax.helpers import rom_structure_cases as cases


def bench_online_cost_does_not_depend_on_the_fom_size():
    stats = {}
    for n_cells in (32, 64):
        case = Burgers(n_cells)
        rom = case.rom(5, "lspg", ResidualDEIM(oversampling=2.0))
        scheme = ReducedTimeScheme(rom, DT, "lspg", 1)
        z0 = rom.initial_batch(case.train_mus)
        run = lambda: jax.block_until_ready(  # noqa: E731
            scheme.trajectories(case.train_mus, 0.0, 100, z0=z0)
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
            lambda s, tt, zz, mu: s(tt, zz, mu), scheme, t, z, case.train_mus[0]
        )
        assert stats[n_cells][0] not in dims
    (n1, t1, e1), (n2, t2, e2) = stats[32], stats[64]
    print(
        f"LSPG scheme online cost: N={n1} {t1 * 1e3:.2f} ms, N={n2} {t2 * 1e3:.2f} ms, "
        f"entities {e1}/{e2}"
    )
    assert t2 < 2.0 * t1
