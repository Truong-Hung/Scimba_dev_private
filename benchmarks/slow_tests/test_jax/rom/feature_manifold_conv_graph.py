"""Slow runs moved from tests/test_jax/rom/test_feature_manifold_conv_graph.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.rom.test_feature_manifold_conv_graph import (  # noqa: F401
    Case2D,
    EmpiricalQuadrature,
    NonlinearROM,
    R,
    _closure_gap,
    _intermediate_dims,
    _key,
    _spaces_cartesian,
    _time_solves,
    case2d,
    cases1d,
    conv_autoencoder,
    copy,
    g,
    graph_autoencoder,
)

import scimba


from test_jax.rom.test_feature_manifold_conv_graph import (graph_cartesian, graph_unstructured, pytest, ManifoldTangent, ResidualDEIM, _tangent_gap, _z, masked_rows)  # noqa: F401

def bench_conv_hyper_reduction_by_the_closure_is_exact_for_every_entity(case2d):
    m = conv_autoencoder(
        case2d.problem.shared, R, _key(2), free=case2d.free, base_channels=4
    )
    worst = _closure_gap(case2d, m)
    print(f"conv 2D, ECSW(full) on the closure: F, J vs unreduced J^T R {worst:.1e}")
    assert worst < 1e-9


def bench_conv_sampled_galerkin_solve_is_the_full_decode_solve(case2d):
    """The sampled (every entity) and the full-decode ROMs follow one Newton path."""
    m = conv_autoencoder(
        case2d.problem.shared, R, _key(2), free=case2d.free, base_channels=4
    )
    out = {}
    for name, hyper in (("full", "none"), ("ecsw", EmpiricalQuadrature(full=True))):
        rom, report = case2d.build(m, hyper, "galerkin", proxy_rank=8)
        out[name] = (np.asarray(rom.solve_batch(case2d.test)), report)
        assert np.isfinite(out[name][0]).all()
    a, b = out["full"][0], out["ecsw"][0]
    gap = np.abs(a - b).max() / max(np.abs(a).max(), 1e-30)
    print(f"conv galerkin: sampled(full=True) vs full decode, z gap {gap:.1e}")
    assert gap < 1e-6
    assert "independent of N" in out["ecsw"][1]["online_cost"]
    assert out["full"][1]["online_cost"].startswith("O(N)")


def bench_conv_vmap_equals_loop_and_no_recompilation(case2d):
    m = conv_autoencoder(
        case2d.problem.shared, R, _key(2), free=case2d.free, base_channels=4
    )
    rom, _ = case2d.build(m, EmpiricalQuadrature(n_entities=60), proxy_rank=8)
    batch = np.asarray(rom.solve_batch(case2d.test))
    loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in case2d.test])
    gap = np.abs(batch - loop).max()
    print(f"conv: vmap vs loop {gap:.2e}")
    assert gap < 1e-12

    def again():
        rom.solve_batch(g.uniform(5, 3))
        rom.solve_pure(g.uniform(6, 1)[0])
        # other values of the same architecture: the same program
        other = conv_autoencoder(
            case2d.problem.shared, R, _key(77), free=case2d.free, base_channels=4
        )
        rom.manifold = copy.copy(m)
        rom.manifold.phi = other.phi
        rom.__dict__.pop("_scimba_online", None)
        rom.solve_batch(g.uniform(5, 3))

    assert scimba.count_compilations(again, match="_solve") == 0


def bench_conv_online_cost_independent_of_N_with_decode_at_and_O_N_without():
    out = {}
    for n_cells in (200, 800):
        problem = cases1d.pulse(n_cells)
        train = cases1d.grid(8)
        m = conv_autoencoder(
            problem.shared, R, _key(0), free=problem.free(train[0]), base_channels=4
        )
        snaps = problem.snapshots(train)
        mus = cases1d.uniform(7, 16)

        def build(hyper):
            return NonlinearROM.build(
                problem,
                None,
                train,
                manifold=m,
                snapshots=snaps,
                hyper_reduction=hyper,
                return_report=True,
                proxy_rank=8,
            )

        sampled, rep = build(EmpiricalQuadrature(n_entities=40))
        full, rep_full = build("none")
        out[n_cells] = (
            _time_solves(sampled, mus),
            max(_intermediate_dims(sampled, mus[0])),
            _time_solves(full, mus),
            max(_intermediate_dims(full, mus[0])),
            rep["online_cost"],
            rep_full["online_cost"],
        )
    a, b = out[200], out[800]
    print(
        f"conv decode_at, N=201: {a[0] * 1e3:.2f} ms (largest dim {a[1]}); "
        f"N=801: {b[0] * 1e3:.2f} ms (largest dim {b[1]})"
    )
    print(f"conv full decode, N=201: {a[2] * 1e3:.2f} ms; N=801: {b[2] * 1e3:.2f} ms")
    # the largest online array is the receptive field of the sample (the stem rows):
    # it is bounded by the sample (saturated by the whole coarse grid at N=201)
    # at most (entities x taps) coarse points x width 16, whatever N
    assert b[1] <= 40 * 3 * 16
    assert b[0] < 3.0 * a[0]
    assert a[3] >= 201 and b[3] >= 801
    assert b[2] > 1.5 * a[2]
    assert a[5].startswith("O(N)") and "independent of N" in a[4]


def bench_graph_model_states_the_O_N_cost_and_the_closure_is_exact():
    case = Case2D(16)
    m = graph_autoencoder(
        _spaces_cartesian(), R, _key(3), free=case.free, hidden_channels=4
    )
    worst = _closure_gap(case, m)
    rom, report = case.build(m, EmpiricalQuadrature(n_entities=40), proxy_rank=8)
    print(f"graph ECSW(full): F, J vs unreduced {worst:.1e}; {report['online_cost']}")
    assert worst < 1e-9
    assert report["online_cost"].startswith("O(N)")
    z = np.asarray(rom.solve_batch(case.test))
    assert np.isfinite(z).all()


def bench_graph_vmap_equals_loop_and_the_compile_count_does_not_depend_on_N():
    counts = {}
    for n in (8, 16):
        case = Case2D(n)
        sizes = (n // 4, n // 2, n)
        m = graph_autoencoder(
            _spaces_cartesian(sizes), R, _key(3), free=case.free, hidden_channels=4
        )
        rom, _ = case.build(m, EmpiricalQuadrature(n_entities=30), proxy_rank=8)
        batch = np.asarray(rom.solve_batch(case.test))
        loop = np.stack([np.asarray(rom.solve_pure(mu)[0]) for mu in case.test])
        assert np.abs(batch - loop).max() < 1e-12
        counts[n] = scimba.count_compilations(
            lambda: rom.solve_batch(g.uniform(9, 3)), match="_solve"
        )
    print("graph: compilations of a new-mu online solve", counts)
    assert counts[8] == counts[16] == 0


@pytest.mark.parametrize("which", ["graph_cartesian", "graph_unstructured"])
def bench_graph_manifold_decode_encode_tangent(which, request):
    m = request.getfixturevalue(which)
    assert not m.has_stored_modes and m.n_reduced == R
    z = _z(11)
    u = m.decode(z)
    assert u.shape == (m.n,) and m.encode(u).shape == (R,)
    rel = _tangent_gap(m, z)
    auto = np.abs(
        np.asarray(m.tangent(z).matrix() - ManifoldTangent(m.decode, z).matrix())
    ).max()
    print(f"graph {which}: N={m.n}, tangent vs central differences {rel:.2e}")
    assert rel < 1e-6 and auto < 1e-12
    assert not masked_rows(m.phi.network)  # no receptive-field evaluation: O(N)


def bench_conv_lspg_in_a_metric(case2d):
    from scimba_jax.rom.hyperreduction.operator_eim import l2_product

    m = conv_autoencoder(
        case2d.problem.shared, R, _key(2), free=case2d.free, base_channels=4
    )
    metric = l2_product((case2d.problem.shared,))
    full, _ = case2d.build(m, "none", "lspg", residual_metric=metric)
    assert np.isfinite(np.asarray(full.solve_batch(case2d.test))).all()
    rom, report = case2d.build(
        m, ResidualDEIM(m=12, n_points=20), "lspg", proxy_rank=8, residual_metric=metric
    )
    z = np.asarray(rom.solve_batch(case2d.test))
    print("conv LSPG + ResidualDEIM + residual_metric:", report["online_cost"])
    assert np.isfinite(z).all()
    assert "residual_metric" in report
