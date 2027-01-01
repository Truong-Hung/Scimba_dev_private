"""On-disk cache of the PINN priors of the ``dg_enriched_well_balanced`` rows.

A prior is trained once per problem (a few hundred ENG epochs over the whole
parameter box) and every row of that problem reads the same network, frozen at
its own ``mu``. Only the training is cached: building the untrained
:class:`Projector` (same seed, same architecture) stays outside, and the trained
state is loaded into it with :meth:`Projector.load`, the mechanism the former
2D examples used (``train_prior(..., file_name=...)``). The files live under the
benchmark's ``__cache__/priors`` (git-ignored, emptied by ``benchopt clean``),
next to a JSON file holding the key and the training time, so that a row read
from the cache still reports its offline cost.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
from collections.abc import Callable

import scimba
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector

CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / "__cache__" / "priors"

#: In-process copies: every row of a problem, same process, same object.
_LOADED: dict[str, tuple[Projector, float]] = {}


def cached_prior(
    key: dict,
    build: Callable[[scimba.xp.ndarray], Projector],
    n_epochs: int,
    n_colloc: int,
    seed: int = 0,
) -> tuple[Projector, float]:
    """Train ``build(...)``'s projector, or load it from disk, keyed by ``key``.

    The PRNG sequence is the former examples' ``train_prior``: ``key(seed)``
    is split into the training key and the MLP's initialisation key, then
    ``pinn.project(key, space, n_epochs, n_colloc)``. The returned projector's
    ``key`` is therefore the key those examples continued with (the parametric
    studies drew their bumps from it).

    ⚠ ``key`` is the ONLY thing that decides a hit: it must hold every
    parameter the prior depends on (domain, parameter box, physical constants,
    architecture, epochs, collocation points, optimizer, seed). It is NOT
    derived from ``build``'s code, so editing the physics without changing
    ``key`` keeps serving the old network. When in doubt, delete
    :data:`CACHE_DIR` (``benchopt clean``) or bump the ``"version"`` field.

    Args:
        key: A JSON-serialisable dict identifying the prior.
        build: ``key_mlp -> Projector``, the untrained projector.
        n_epochs: Training epochs, used only on a miss.
        n_colloc: Collocation points per epoch, used only on a miss.
        seed: The ``key`` seed of the former examples (0).

    Returns:
        ``(projector, training time in seconds)``; the time is the one
        measured when the prior was trained, possibly by an earlier run.
    """
    key_json = json.dumps(key, sort_keys=True, default=str)
    if key_json in _LOADED:
        return _LOADED[key_json]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(key_json.encode()).hexdigest()[:16]
    slug = "".join(c if c.isalnum() else "_" for c in str(key.get("problem")))
    name = f"{slug}_{digest}"
    meta_path = CACHE_DIR / f"{name}.json"
    location = dict(path=str(CACHE_DIR.parent), folder_name=CACHE_DIR.name)

    rng = scimba.random.key(seed)
    rng, key_mlp = scimba.random.split(rng)

    pinn = build(key_mlp)

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["key"] == key_json:
            n_loaded, loaded = pinn.load(name, verbose=False, **location)
            if n_loaded > 0:
                _LOADED[key_json] = (loaded, meta["train_time"])
                return _LOADED[key_json]

    start = time.perf_counter()
    rng, pinn = pinn.project(rng, pinn.space, n_epochs, n_colloc)
    scimba.block_until_ready((rng, pinn.best_loss))
    train_time = time.perf_counter() - start
    pinn.save(name, verbose=False, **location)
    meta_path.write_text(json.dumps(dict(key=key_json, train_time=train_time)))
    print(f"[prior_cache] {key.get('problem')} prior trained in {train_time:.1f} s")
    _LOADED[key_json] = (pinn, train_time)
    return _LOADED[key_json]
