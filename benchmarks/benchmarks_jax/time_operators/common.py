# ruff: noqa: D102, D103, E501
"""Shared measurements of the time-operator benchmarks (cases C1-C5).

Metrics (plan ``time_no``, section "Benchmarks"):

1. compile counts per phase, with the ``_CompileCounter`` of
   ``tests/test_jax/test_perf_regression.py`` (loaded from there, not copied);
2. compile time = first call after ``jax.clear_caches()`` minus the median warm call;
3. wall time per step excluding the compile (median of ``reps`` calls);
4. peak memory: ``memory_analysis()`` of the compiled executable and ``ru_maxrss``
   of the (fresh) process;
5. the primitive histogram of a jaxpr (the reference for "same program" later).

Timings are only a reference on an idle machine: every record carries the load
average seen at the start and ``timing_is_reference`` (load below ``MAX_LOAD``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Callable

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import jax  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAX_LOAD = 2.0  # 1-min load average above which timings are not a reference


def _load_perf_regression():
    path = ROOT / "tests" / "test_jax" / "test_perf_regression.py"
    spec = importlib.util.spec_from_file_location("_perf_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PR = _load_perf_regression()
counting = _PR._counting  # context manager yielding a _CompileCounter


def load_average() -> float:
    """1-minute load average."""
    return os.getloadavg()[0]


def machine_info() -> dict:
    """Host, load and commit, for the record."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    load = load_average()
    return {
        "host": platform.node(),
        "machine": platform.machine(),
        "commit": commit,
        "jax": jax.__version__,
        "load_1min": round(load, 2),
        "timing_is_reference": load <= MAX_LOAD,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }


def block(x: Any) -> Any:
    """``jax.block_until_ready`` on a pytree."""
    return jax.block_until_ready(x)


def primitive_histogram(fn: Callable, *args: Any) -> dict[str, int]:
    """Count of every primitive of ``jax.make_jaxpr(fn)(*args)``, sub-jaxprs included."""
    counts: Counter = Counter()

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            counts[eqn.primitive.name] += 1
            for value in eqn.params.values():
                for item in value if isinstance(value, (list, tuple)) else [value]:
                    if hasattr(item, "jaxpr"):  # ClosedJaxpr
                        walk(item.jaxpr)
                    elif hasattr(item, "eqns"):  # Jaxpr
                        walk(item)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return dict(sorted(counts.items()))


def memory_of(fn: Callable, *args: Any) -> dict:
    """``memory_analysis()`` of ``jit(fn)`` compiled on ``args`` (bytes)."""
    analysis = jax.jit(fn).lower(*args).compile().memory_analysis()
    return {
        "temp_bytes": int(analysis.temp_size_in_bytes),
        "argument_bytes": int(analysis.argument_size_in_bytes),
        "output_bytes": int(analysis.output_size_in_bytes),
    }


def maxrss_mb() -> float:
    """Peak resident set of this process (MB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def time_calls(fn: Callable, args: tuple, reps: int, warmup: int = 2) -> list[float]:
    """Seconds of ``reps`` calls after ``warmup`` ones, each blocked."""
    for _ in range(warmup):
        block(fn(*args))
    out = []
    for _ in range(reps):
        start = time.perf_counter()
        block(fn(*args))
        out.append(time.perf_counter() - start)
    return out


def measure(
    fn: Callable,
    args: tuple,
    *,
    steps: int,
    per: int = 1,
    reps: int = 5,
    memory_fn: Callable | None = None,
) -> dict:
    """Cold compile count/time, warm time per step, memory of ``fn(*args)``.

    Args:
        fn: the call (python function, may contain its own jit).
        args: its arguments.
        steps: time steps in one call (normalises the wall time).
        per: batch size (also normalises: ``ns_per_item_step``).
        reps: timed calls.
        memory_fn: what to lower for the memory analysis (default ``fn``).

    Returns:
        A JSON-able dict.
    """
    with counting() as counter:
        counter.phase = "cold"
        start = time.perf_counter()
        block(fn(*args))
        cold = time.perf_counter() - start
        counter.phase = "warm"
        warm = time_calls(fn, args, reps)
    med = statistics.median(warm)
    out = {
        "compiles_cold": counter.counts["cold"],
        "compiles_warm": counter.counts["warm"],
        "cold_s": cold,
        "compile_time_s": max(cold - med, 0.0),
        "warm_median_s": med,
        "warm_min_s": min(warm),
        "us_per_step": 1e6 * med / steps,
    }
    if per > 1:
        out["ns_per_item_step"] = 1e9 * med / (steps * per)
    if memory_fn is False:
        return out | {"maxrss_mb": round(maxrss_mb(), 1)}
    try:
        out["memory"] = memory_of(memory_fn or fn, *args)
    except Exception as err:  # a non-jittable call: record why, go on
        out["memory"] = {"error": f"{type(err).__name__}: {err}"[:200]}
    out["maxrss_mb"] = round(maxrss_mb(), 1)
    return out


def run_variants_in_subprocesses(
    script: str, case: str, variants: list[str], size: str
):
    """Run ``script case --variant v --size size`` one fresh process per variant.

    Args:
        script: path of the driver script.
        case: case name.
        variants: variant names.
        size: ``tiny`` or ``full``.

    Returns:
        The list of the JSON records printed by the children.
    """
    results = []
    for variant in variants:
        cmd = [
            "nice",
            "-n",
            "19",
            sys.executable,
            script,
            case,
            "--variant",
            variant,
            "--size",
            size,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        if proc.returncode or not line:
            results.append(
                {"case": case, "variant": variant, "error": proc.stderr[-600:]}
            )
        else:
            results.append(json.loads(line[-1]))
    return results
