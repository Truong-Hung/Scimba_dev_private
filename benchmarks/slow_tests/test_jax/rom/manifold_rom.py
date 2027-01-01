"""Slow runs moved from tests/test_jax/rom/test_manifold_rom.py (each over 5 s); run by hand, not by pytest."""

import time

import pytest
from test_jax.rom.test_manifold_rom import (  # noqa: F401
    HYPERS,
    Case,
    EmpiricalQuadrature,
    _intermediate_dims,
    case,
    cases,
    scimba,
)


@pytest.mark.parametrize("which", list(HYPERS))
def bench_quadratic_beats_linear_at_equal_r_on_unseen_mu(case, which):
    make, projection = HYPERS[which]
    rows = []
    for r in (4, 5, 6):
        linear, _ = case.rom(make(), projection, basis=case.full.truncate(r))
        quad, report = case.rom(make(), projection, manifold=case.manifold(r))
        rows.append((r, case.error(linear), case.error(quad)))
    print(f"{which} (r, linear, quadratic): " + str(rows))
    for r, lin, quad in rows:
        assert quad < 0.5 * lin, (r, lin, quad)
    quads = [q for _, _, q in rows]
    assert quads == sorted(quads, reverse=True)  # the error falls with r
    assert quads[0] < 0.1


def bench_online_cost_does_not_depend_on_the_fom_size():
    out = {}
    for n_cells in (200, 800):
        c = Case(n_cells)
        rom, report = c.rom(EmpiricalQuadrature(n_entities=60), manifold=c.manifold())
        mus = cases.uniform(7, 16)
        scimba.block_until_ready(rom.solve_batch(mus))  # compile
        rounds = []
        for _ in range(5):  # best of five: the machine is shared
            start = time.perf_counter()
            for _ in range(10):
                scimba.block_until_ready(rom.solve_batch(mus))
            rounds.append((time.perf_counter() - start) / 10)
        out[n_cells] = (
            min(rounds),
            report["entity_programs"],
            max(_intermediate_dims(rom, c.test[0])),
            c.error(rom),
        )
    (t1, e1, d1, err1), (t2, e2, d2, err2) = out[200], out[800]
    print(
        f"N=201: {t1 * 1e3:.2f} ms, {e1} entities, largest dim {d1}, error {err1:.2e}; "
        f"N=801: {t2 * 1e3:.2f} ms, {e2} entities, largest dim {d2}, error {err2:.2e}"
    )
    assert d1 < 201 and d2 < 201  # no online array of the full size
    assert t2 < 3.0 * t1
