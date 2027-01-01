"""Perf guard of the small-ODE paths.

Rule (project, #511): no assertion against a RECORDED value that depends on the
library versions (absolute XLA compile counts, stored seconds). The guards are
invariants measured in the same run: a repeated call with new data of the same
sizes compiles nothing, a recompile costs no more than the first build, the
rollout is as fast as a hand-written ``jit(scan)``. Results are compared with
reference values to ``rtol 1e-12`` (those do not depend on the compiler).

Load-independent parts run always: compile invariants per phase and results
against the reference values. The timing ratio against a hand-written
``jit(scan)`` (same process, so machine independent) runs unless the 1-min load
is above 3 or ``SCIMBA_PERF_TIMING=0``.
"""

import os
import pathlib
import statistics
import sys
import time

import jax
import numpy as np
import pytest

import scimba

jax.config.update("jax_enable_x64", True)

_BENCH = (
    pathlib.Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "benchmarks_jax"
    / "time_operators"
)
sys.path.insert(0, str(_BENCH))
import cases  # noqa: E402

U0 = scimba.xp.array([1.0, 0.0])
MU = scimba.xp.array([1.0])
N = 50

#: Phases of ``cases._c2_phases`` that must NOT compile (same structure, new
#: values); ``n_change`` and ``dt_change`` recompile by design (n and a float dt
#: are static), at most as much as the cold build.
NO_RECOMPILE = ("warm_same", "mu_change", "rebuild_same_flow")
RECOMPILE_BY_DESIGN = ("n_change", "dt_change")


#: final state of the n = 50 rollout (repr of the floats, x64), tolerance 1e-12.
REFERENCE = {
    "rk4": [-0.8097573231891134, -0.5971103514504615],
    "euler": [-0.8610012180894425, -0.6374863916249205],
    "verlet": [-0.809911054100631, -0.5967154195792049],
}


@pytest.mark.parametrize("kind", ["rk4", "verlet"])
def test_compile_invariants_of_a_small_flow(kind):
    got = cases._c2_phases(kind)["compiles"]
    print(kind, got)
    for phase in NO_RECOMPILE:
        assert got.get(phase, 0) == 0, (kind, phase, got)
    for phase in RECOMPILE_BY_DESIGN:
        assert got.get(phase, 0) <= got["cold"], (kind, phase, got)


@pytest.mark.parametrize("kind", ["rk4", "euler", "verlet"])
def test_rollout_equals_the_reference(kind):
    space, call = cases._flow_space(kind)
    traj = np.asarray(call(space, U0, MU, N))
    assert traj.shape == (N + 1, 2)
    if kind in ("rk4", "euler"):  # independent hand-written scan
        hand = np.asarray(cases._hand_scan(kind, N)(U0, MU))
        np.testing.assert_allclose(traj, hand, rtol=1e-12, atol=1e-13)
    if kind in REFERENCE:
        np.testing.assert_allclose(traj[-1], REFERENCE[kind], rtol=1e-12)
    # vmapped batch == looped single rollouts
    batch = scimba.xp.stack([U0, U0 + 0.1])
    got = scimba.vmap(lambda u: call(space, u, MU, N))(batch)
    np.testing.assert_allclose(np.asarray(got[0]), traj, rtol=1e-12, atol=1e-13)


def test_primitive_histogram_is_reported():
    """Diagnostic only: prints the histogram of the rk4 rollout (never fails)."""
    hist = cases._c2_histograms("tiny")["rollout_rk4_n50"]
    print("primitives of the rk4 rollout:", hist)
    assert hist["scan"] == 1  # one loop, whatever the implementation


def _calm():
    """A ratio taken in one process tolerates some load; 3 is the limit."""
    return os.getloadavg()[0] <= 3.0


@pytest.mark.skipif(
    os.environ.get("SCIMBA_PERF_TIMING") == "0" or not _calm(),
    reason="timing ratio: skipped under load > 3 or with SCIMBA_PERF_TIMING=0",
)
def test_rollout_time_vs_hand_scan():
    """Reference 2026-11-05 (load 2.1): ratio 1.02, 1.00, 1.00 (4.0 ms both)."""
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("a timing guard, skipped under pytest-xdist workers")
    n, batch = 1000, 1000
    space, call = cases._flow_space("rk4")
    hand = cases._hand_scan("rk4", n)
    u0 = scimba.xp.tile(U0, (batch, 1))
    api = scimba.jit(scimba.vmap(lambda u: call(space, u, MU, n)))
    ref = scimba.jit(scimba.vmap(lambda u: hand(u, MU)))

    def med(fn):
        scimba.block_until_ready(fn(u0))
        out = []
        for _ in range(7):
            t = time.perf_counter()
            scimba.block_until_ready(fn(u0))
            out.append(time.perf_counter() - t)
        return statistics.median(out)

    ratio = med(api) / med(ref)
    print(f"rollout / hand scan = {ratio:.3f}")
    assert ratio <= 1.10


def test_dynamic_length_compiles_once():
    """``n_max`` path (phase 1b): a new runtime ``n`` never compiles again."""
    from scimba_jax.utils.rollout import rollout

    def step(t, u, mu):
        k1 = cases._pend(u, mu)
        k2 = cases._pend(u + cases.DT / 2 * k1, mu)
        k3 = cases._pend(u + cases.DT / 2 * k2, mu)
        k4 = cases._pend(u + cases.DT * k3, mu)
        return u + cases.DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    with cases.counting() as c:
        c.phase = "first"
        scimba.block_until_ready(
            rollout(step, U0, None, None, scimba.xp.asarray(10), MU, n_max=64)
        )
        c.phase = "other_n"
        for n in (30, 64, 1):
            scimba.block_until_ready(
                rollout(step, U0, None, None, scimba.xp.asarray(n), MU, n_max=64)
            )
    print(dict(c.counts))
    assert c.counts["other_n"] == 0, dict(c.counts)
    static = rollout(step, U0, None, None, 30, MU)
    dynamic = rollout(step, U0, None, None, scimba.xp.asarray(30), MU, n_max=64)
    np.testing.assert_array_equal(np.asarray(dynamic), np.asarray(static))


@pytest.mark.skipif(
    os.environ.get("SCIMBA_PERF_TIMING") == "0" or not _calm(),
    reason="timing ratio: skipped under load > 3 or with SCIMBA_PERF_TIMING=0",
)
def test_dynamic_length_time_vs_static():
    """``n = n_max = 1000`` through ``cond``, 1000 ODEs sharing ``n``, vs static n."""
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip("a timing guard, skipped under pytest-xdist workers")
    from scimba_jax.utils.rollout import rollout_steps

    def step(t, u, mu):
        return u + cases.DT * cases._pend(u, mu)

    n = 1000
    u0 = scimba.xp.tile(U0, (1000, 1))
    static = scimba.jit(scimba.vmap(lambda u: rollout_steps(step, u, n=n, mu=MU)))
    dyn = scimba.jit(
        lambda u, k: scimba.vmap(lambda a: rollout_steps(step, a, n=k, mu=MU, n_max=n))(
            u
        )
    )

    def med(fn, *args):
        scimba.block_until_ready(fn(*args))
        out = []
        for _ in range(7):
            t = time.perf_counter()
            scimba.block_until_ready(fn(*args))
            out.append(time.perf_counter() - t)
        return statistics.median(out)

    ratio = med(dyn, u0, scimba.xp.asarray(n)) / med(static, u0)
    print(f"n_max path / static n = {ratio:.3f}")
    assert ratio <= 1.10
