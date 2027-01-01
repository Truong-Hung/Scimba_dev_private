"""Slow runs moved from tests/test_jax/rom/test_feature_manifold.py (each over 5 s); run by hand, not by pytest."""

from test_jax.rom.test_feature_manifold import (  # noqa: F401
    EmpiricalQuadrature,
    _intermediate_dims,
    _time_solves,
    build,
    cases,
    fc,
    full_mlp,
)


def bench_online_cost_independent_of_N_with_decode_at_and_O_N_without():
    out = {}
    for n_cells in (200, 800):
        c = fc.FeatureCase(n_cells)
        m = full_mlp(c, last=c.basis.modes)
        mus = cases.uniform(7, 16)
        sampled, rep = build(c, m, EmpiricalQuadrature(n_entities=60))
        full, rep_full = build(c, m, "none")
        out[n_cells] = (
            _time_solves(sampled, mus),
            rep["entity_programs"],
            max(_intermediate_dims(sampled, c.test[0])),
            c.error(sampled),
            _time_solves(full, mus),
            max(_intermediate_dims(full, c.test[0])),
            rep["online_cost"],
            rep_full["online_cost"],
        )
    a, b = out[200], out[800]
    print(
        f"decode_at, N=201: {a[0] * 1e3:.2f} ms ({a[1]} entities, largest dim {a[2]}, "
        f"error {a[3]:.2e}); N=801: {b[0] * 1e3:.2f} ms ({b[1]} entities, largest dim "
        f"{b[2]}, error {b[3]:.2e})"
    )
    print(
        f"full decode, N=201: {a[4] * 1e3:.2f} ms (largest dim {a[5]}); "
        f"N=801: {b[4] * 1e3:.2f} ms (largest dim {b[5]})"
    )
    print("reports:", a[6], "|", a[7])
    assert a[2] < 201 and b[2] < 201  # no online array of the full size
    assert b[0] < 3.0 * a[0]
    assert a[5] >= 201 and b[5] >= 801  # the full decode builds full-size arrays
    assert b[4] > 1.5 * a[4]  # and its cost grows with N
    assert a[7].startswith("O(N)") and b[7].startswith("O(N)")
    assert "independent of N" in a[6]
