"""JAX implementation of scimba kernel."""

import os
from pathlib import Path
from typing import Any

try:
    import jax
except ImportError as e:
    raise ImportError(
        "scimba_jax requires JAX: install scimba with the jax extra, e.g. "
        "`pip install 'scimba[jax]'`."
    ) from e

import scimba
from scimba_common.version import __version__

SCIMBA_JAX_IS_VERBOSE = False

# allow double precision floating points
jax.config.update("jax_enable_x64", True)
SCIMBA_JAX_DEFAULT_DTYPE = scimba.xp.float64


COMPILATION_CACHE_ENV = "SCIMBA_COMPILATION_CACHE"
COMPILATION_CACHE_DEFAULT_DIR = Path.home() / ".cache" / "scimba" / "jax"
COMPILATION_CACHE_MAX_BYTES = 1 << 30


def enable_compilation_cache(
    path: str | os.PathLike | None = None,
    min_compile_time: float = 0.0,
    max_size: int = COMPILATION_CACHE_MAX_BYTES,
) -> Path:
    """Keep compiled programs on disk so that later runs skip their compilation.

    Set-up heavy runs (flux-aligned C^1 meshes, continuity extraction) compile
    hundreds of small programs; with the cache a second run reuses them, also
    on other meshes since set-up batches are padded to a few shapes. Call it
    before the first computation. Off by default; setting the environment
    variable ``SCIMBA_COMPILATION_CACHE`` to a directory (or to ``1`` for the
    default one) enables it when scimba_jax is imported.

    The budget is enforced HERE, once (:func:`prune_compilation_cache`), and
    not by JAX at every write: JAX's eviction reads the access time of every
    entry of the directory each time it stores a program, a cost that grows
    with the cache and was most of a cold set-up's time (NOTES of
    ``utils``, "Persistent compilation cache").

    Args:
        path: cache directory, ``~/.cache/scimba/jax`` when None.
        min_compile_time: programs compiled faster than this (seconds) are not
            stored; JAX's default of 1 s would skip nearly every set-up program.
        max_size: disk budget in bytes, least recently used entries are evicted
            beyond it when the cache is enabled; -1 for no limit.

    Returns:
        the cache directory.
    """
    directory = Path(path) if path is not None else COMPILATION_CACHE_DEFAULT_DIR
    directory = directory.expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    if max_size >= 0:
        prune_compilation_cache(directory, max_size)
    jax.config.update("jax_compilation_cache_dir", str(directory))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", min_compile_time)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    # No eviction by JAX: it scans the whole directory at every write.
    jax.config.update("jax_compilation_cache_max_size", -1)
    return directory


def prune_compilation_cache(directory: str | os.PathLike, max_size: int) -> int:
    """Remove the least recently used programs of a cache beyond ``max_size`` bytes.

    One pass over the directory. An entry is ``<key>-cache`` (and, if JAX
    evicted before, ``<key>-atime``); its last use is the latest of the file
    times and of the ``-atime`` record.

    Args:
        directory: The cache directory.
        max_size: The budget in bytes.

    Returns:
        The number of programs removed.
    """
    directory = Path(directory)
    entries = []
    total = 0
    for path in directory.glob("*-cache"):
        try:
            stat = path.stat()
        except OSError:
            continue
        used = max(stat.st_atime, stat.st_mtime)
        record = path.with_name(path.name[: -len("-cache")] + "-atime")
        if record.exists():
            try:
                used = max(used, int.from_bytes(record.read_bytes(), "little") / 1e9)
            except OSError:
                pass
        entries.append((used, path, record, stat.st_size))
        total += stat.st_size
    removed = 0
    for _, path, record, size in sorted(entries, key=lambda e: e[0]):
        if total <= max_size:
            break
        for victim in (path, record):
            try:
                victim.unlink()
            except OSError:
                pass
        total -= size
        removed += 1
    return removed


_cache_request = os.environ.get(COMPILATION_CACHE_ENV, "").strip()
if _cache_request and _cache_request.lower() not in ("0", "false", "off"):
    enable_compilation_cache(
        None if _cache_request.lower() in ("1", "true", "on") else _cache_request
    )


def print_jax_setting() -> None:
    """Print jax device and default floating point format."""
    print("Scimba_jax uses device:", scimba.devices())
    print("Scimba_jax uses dtype:", SCIMBA_JAX_DEFAULT_DTYPE)


def get_verbosity() -> bool:
    """Get the verbosity level of scimba.

    Returns:
        the current verbosity.
    """
    return SCIMBA_JAX_IS_VERBOSE


def set_verbosity(verbose: bool) -> None:
    """Set the verbosity level of scimba.

    Args:
        verbose: the wanted verbosity
    """
    global SCIMBA_JAX_IS_VERBOSE
    SCIMBA_JAX_IS_VERBOSE = verbose

    if SCIMBA_JAX_IS_VERBOSE:
        print(f"\n/////////////// Scimba jax {__version__} ////////////////")
        print_jax_setting()
        print("\n")


def get_default_dtype() -> Any:
    """Get the default floating point format.

    Returns:
        the default floating point format.
    """
    return SCIMBA_JAX_DEFAULT_DTYPE


def set_default_dtype(dtype: Any) -> None:
    """Set the default floating point format.

    Args:
        dtype: the default floating point format.

    Raises:
        ValueError: dtype is not known.
    """
    global SCIMBA_JAX_DEFAULT_DTYPE
    if dtype is scimba.xp.float64:
        #  allow double precision floating points
        jax.config.update("jax_enable_x64", True)
        SCIMBA_JAX_DEFAULT_DTYPE = scimba.xp.float64
    elif dtype is scimba.xp.float32:
        jax.config.update("jax_enable_x64", False)
        jax.config.update("jax_default_matmul_precision", "highest")
        SCIMBA_JAX_DEFAULT_DTYPE = scimba.xp.float32
    else:
        raise ValueError(
            "supported input values are either scimba.xp.float32 or scimba.xp.float64"
        )
