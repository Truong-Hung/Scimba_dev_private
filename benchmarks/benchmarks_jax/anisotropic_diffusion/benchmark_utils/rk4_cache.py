"""On-disk cache of the RK4 reference solves of the ``disk_2d`` rows.

The reference is explicit, so its ``dt`` is CFL-bound: on the fine meshes it
takes far more steps than any implicit row, and every row of a mesh reads the
same one. Only the solve is cached; building the mesh, estimating ``dt`` and
building the scheme stay outside. The files live under the benchmark's
``__cache__`` (git-ignored, emptied by ``benchopt clean``).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
from collections.abc import Callable

import numpy as np

CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / "__cache__" / "rk4"


def cached_arrays(key: dict, compute: Callable[[], tuple]) -> tuple:
    """Cache ``compute()``'s array outputs on disk, keyed by ``key``.

    The first call for a given ``key`` runs ``compute()`` and saves its
    return value (a tuple of arrays); every later call with an EQUAL ``key``
    loads them back instead.

    ⚠ ``key`` is the ONLY thing that decides a hit: it must hold every
    parameter the result depends on (mesh, ``dt``, step count, boundary
    value, ...). It is NOT derived from ``compute``'s code, so editing the
    physics without changing ``key`` keeps serving the old result. When in
    doubt, delete :data:`CACHE_DIR` (``benchopt clean``) or bump the
    ``"version"`` field of the key.

    Args:
        key: A JSON-serialisable dict identifying the problem solved.
        compute: ``() -> tuple[array, ...]``, called only on a miss.

    Returns:
        The tuple ``compute()`` returns, as ``numpy.ndarray``, from disk on a
        hit.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key_json = json.dumps(key, sort_keys=True, default=str)
    digest = hashlib.sha256(key_json.encode()).hexdigest()[:16]
    slug = "".join(
        c if c.isalnum() else "_" for c in f"{key.get('case')}_{key.get('mesh')}"
    )
    path = CACHE_DIR / f"{slug}_{digest}.npz"
    meta_path = path.with_suffix(".json")

    if path.exists() and meta_path.exists() and meta_path.read_text() == key_json:
        with np.load(path) as data:
            return tuple(data[f"arr_{i}"] for i in range(len(data.files)))

    start = time.perf_counter()
    arrays = tuple(np.asarray(a) for a in compute())
    np.savez(path, **{f"arr_{i}": a for i, a in enumerate(arrays)})
    meta_path.write_text(key_json)
    print(f"[rk4_cache] RK4 reference in {time.perf_counter() - start:.1f} s")
    return arrays
