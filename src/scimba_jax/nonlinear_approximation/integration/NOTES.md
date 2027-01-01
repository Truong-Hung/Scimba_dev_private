# nonlinear_approximation/integration: design notes

Docstrings say what the samplers do; this file says why.

## One implementation per sampler (2026-10-03)
- Every sampler writes only `build_*_func(n)`, a fixed-size function the
  training loops trace; `sample` / `bc_sample` / `in_sample` run it under
  `jit`, cached per point count and default dtype (`CompiledSampler`). Before,
  each sampler also had an eager `sample` with Python rejection loops and
  boolean masks: the same algorithm twice. Measured on the Navier-Stokes
  cylinder domain (2 000 interior + 500 boundary points, CPU): eager
  788 ms, then 97 ms, then 7 ms (each new mask size recompiled op by op);
  jitted 395 ms of compilation, then 0.4 ms. `integration/` went from 2 391 to
  about 1 480 lines.
- The jit is in `sample`, never in `build_sample_func`: inside a training
  `jit` it would only be inlined. The compiled function captures the sampler
  as it is when first called; `TensorizedSampler.renew_sampler` clears the
  cache, and `DomainSampler` already works on a copy of its domain.
- The random stream changed with this rewrite (same uniform law): `BoxSampler`
  draws `(n, dim)` in one `uniform` instead of one per dimension, the interior
  rejection loop differs, pre-sampled indices go through `get_indexes`.
- Rejection loop: draw `n / (0.9 percent_in)` points of the box, move the
  inside ones first (`argsort`, stable), redraw the whole batch until at least
  `n` are inside. The previous version wrote the new batch with a
  `dynamic_update_slice` of full size, which is clamped to offset 0: it also
  replaced the whole batch, through a `cond`, a per-column `sort_key_val` and
  the slice.
- Bugs removed: boundary pre-sampling with more points asked than pre-sampled
  took indices beyond the pre-sample without the modulo (the gather clamped
  them to the last point; the interior version had the modulo), tested by
  `test_bc_pre_sampling_with_more_points_than_pre_sampled`; `sample_postmap`
  reused the same key at every recursion (`ket` typo) and was used nowhere,
  removed with `apply_map`; `TensorizedSampler` put the variables before the
  domain variable in reverse order when there were two or more.
- `numpy=True` (global numpy RNG, debug) is kept on `UniformParametricSampler`
  only: under `jit` the numpy draw would be a constant.

## `VolumetricSampler` (`monte_carlo.py`)

### Volume estimation: eager, shared across samplers
- The fraction of the bounding box inside the domain is estimated at
  construction by sampling, `is_inside` and a sum. Every
  `VolumetricSampler`/`SurfacicSampler` pays it once (a `Square2D` main
  domain plus its 4 sides means 5 per `DomainSampler`).
- It runs EAGER. It used to be one `jit` of a fresh closure (to cut GPU kernel
  launches), but a fresh closure compiles a new program at every sampler
  built: measured 534 compiles and 43 s (compile + lowering) over a 17-file
  test sample, 8 % of its wall time. Eager, the ~10 ops act on the fixed
  `N_VOLUME_ESTIMATION` shape, so they compile once per process and every
  later sampler reuses them: `test_monte_carlo.py` 43.9 -> 20.8 s,
  `test_projectors.py` 48.8 -> 28.9 s (2026-11-16). A few launches cost far
  less than one compile, on GPU as well.
- `NumpyUniform.sample` draws from the global numpy RNG state, not from
  `key`: not jit-compatible, and a debug-only path, so it stays eager.

## `TensorizedSampler`: `domain_vars`
- Defaults to `["x"]` (the historical convention). Pass another name if the
  domain variable was renamed (for example `["q"]` for a phase-space ODE on a
  bounded domain), or `[]` if no variable needs a `DomainSampler` (an
  unconstrained ODE state space). At most one entry is supported.

## `DataSampler` (`data_sampler.py`)
- `DataResidual.data_args` is stored as numpy on the residual (one copy,
  shared by the whole batch; see `DataResidual`). It enters traced code in the
  sampler, so it becomes `jnp` there, as `BatchedDataSampler` already does for
  its `static_args`.
- A `ScimbaPytree` since 2026-11-20: the data (always `scimba.xp`, numpy
  given included) are its traced leaves, so new data of the same size reuse
  the training of a `Projector` (numerical_solvers notes/projectors.md).
  Before, an opaque object in the projector's aux_data, its data were
  compile-time constants. Built from a residual it also takes
  `data_args_dyn` (a `batchable_args=True` residual lost its inputs).
- `BatchedDataSampler` is unchanged: its `static_args` are constants of the
  batched projectors, its batched data come through the PDEs.

## `TensorizedSampler` is a pytree, the samplers compare by value (2026-11-20)
- A `ScimbaPytree` so that its `data_samplers` are traced through the
  projector; everything else is static. `_compiled_cache` is a transient
  field (a cache, outside the pytree); `renew_sampler` assigns a new list
  rather than changing it in place, so the pytree's caches are dropped.
- Its aux_data holds the samplers of the variables: `SamplerEquality` gives
  them (`CompiledSampler`, `UniformTimeSampler`, `UniformParametricSampler`,
  `UniformVelocitySamplerOnCuboid`, `NumpyUniform`) `==` and `hash` by
  `value_key`, cached in `_scimba_value_key`; a sampler built again alike is
  equal, so a projector built alike shares its treedef. Mutating a sampler
  after its first comparison is unsupported, as after its first `sample`.
- `value_key` skips the `_scimba_*` caches of an instance: a `ScimbaPytree`
  in a sampler (its flatten cache holds `__slots__` wrappers) made the whole
  sampler undescribable.

## Samplers equal by value share their program (2026-11-16)
- `CompiledSampler._compiled` keys a process-wide cache (256 entries, LRU) by
  `value_key(sampler)`: the class and every number of the sampler and its
  domain (arrays by dtype, shape and digest; functions by code object and
  closure values; classes made inside a function by their body). Two
  samplers built identically -- the tests build many -- reuse one compiled
  function instead of tracing and compiling it again. A sampler that cannot
  be described (a traced array, `__slots__`, more than 16 MB of arrays) keeps
  the per-instance cache. The counts are keyed by value too: `1.0` must still
  reach `build_sample_func`, which raises `TypeError`.
- The walk keeps each object alive while it runs: a filtered `__dict__` freed
  during the walk handed its `id` to the next temporary, and two different
  points (`Point1D` low / high) compared equal.
- A compiled function retraces with the sampler as it is at that time (a
  new key type): mutating a sampler after its first `sample` was already
  unsupported, and is now also visible from an equal sampler.
- Measured on the five sampler test files and `test_projectors.py`
  (one process): 130 -> 76 sampler programs, 12.9 -> 7.2 s; all programs
  47.4 -> 39.7 s.
