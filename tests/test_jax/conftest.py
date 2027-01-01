import importlib.util
import os
from pathlib import Path


def _cheap_cpu_compiles():
    """Lower XLA's CPU backend optimisation level for the test run.

    The suite is compile bound (thousands of small programs, each run a few
    times), so the LLVM optimisation of the generated code costs more than it
    saves. Measured 2026-11-18, six compile-bound files (spline ASP, sum
    factorisation, Schwarz, Galerkin coarse blocks, DSGNAR, spectral
    adapters), ``-n 2``, cold cache, loaded machine: 107 / 115 s at the
    default level, 82 / 85 s at level 0, every test green. Read when the XLA
    backend starts, hence set before anything initialises it. Skipped when a
    GPU plugin is installed (kernel code quality matters there and was not
    measured) and when XLA_FLAGS already chooses a level; opt out with
    SCIMBA_TEST_XLA_OPT_LEVEL=default.
    """
    level = os.environ.get("SCIMBA_TEST_XLA_OPT_LEVEL", "0")
    flags = os.environ.get("XLA_FLAGS", "")
    gpu_plugin = any(
        importlib.util.find_spec(name) is not None
        for name in ("jax_cuda12_plugin", "jax_cuda13_plugin", "jax_rocm60_plugin")
    )
    if level == "default" or gpu_plugin or "xla_backend_optimization_level" in flags:
        return
    os.environ["XLA_FLAGS"] = f"{flags} --xla_backend_optimization_level={level}"


_cheap_cpu_compiles()

import jax  # noqa: E402

import scimba  # noqa: E402


def enable_speedup(cache_dir: Path | None = None):
    if cache_dir is None:
        if "JAX_CACHE_DIR" in os.environ:
            cache_dir = Path(os.environ["JAX_CACHE_DIR"])
        else:
            cache_dir = Path.home() / ".scimba" / "jax_compilation_cache"
    else:
        cache_dir = Path(cache_dir).expanduser()

    # XLA's GPU autotune cache lives in a subdirectory and writes through its
    # tmp/ folder without creating it: on an empty cache (new CI cache key) the
    # xdist workers starting together failed at collection with NOT_FOUND on
    # .../xla_gpu_per_fusion_autotune_cache_dir/tmp/... (CI 2026-11-16).
    (cache_dir / "xla_gpu_per_fusion_autotune_cache_dir" / "tmp").mkdir(
        parents=True, exist_ok=True
    )
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    # Set the minimum compile time to 0 seconds to cache all compilations, regardless
    # of their duration (our test functions compile quickly!)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def pytest_configure(config):
    """Global configuration executed by pytest before test collection."""
    if os.environ.get("SCIMBA_DISABLE_JAX_CACHE", "0").lower() not in ("1", "true"):
        enable_speedup()


_test_count = 0
_CLEAR_CACHES_EVERY = int(os.environ.get("SCIMBA_JAX_CLEAR_CACHES_EVERY", "75"))


def pytest_runtest_teardown(item, nextitem):
    # scimba.jit caches every distinct compiled program for the life of the
    # process; a long-lived xdist worker running thousands of tests across
    # many distinct shapes accumulates them without bound, and LLVM's JIT
    # eventually fails to allocate host memory for the next compile
    # (relevé 2026-09-03, CI GPU runner: "LLVM compilation error: Cannot
    # allocate memory", independent of xdist worker count -- halving it
    # from 6 to 3 didn't change when the crash hit). Dropping the in-memory
    # cache periodically lets that memory go; the on-disk persistent cache
    # above still makes the next lookup a cheap deserialization, not a
    # recompile.
    global _test_count
    _test_count += 1
    if _CLEAR_CACHES_EVERY > 0 and _test_count % _CLEAR_CACHES_EVERY == 0:
        scimba.clear_caches()
