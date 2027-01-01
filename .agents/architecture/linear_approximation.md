# Linear approximation memory

## Scope

`src/scimba_jax/linear_approximation/` contains meshes, bases, variables,
Galerkin assembly, transfer operators, Krylov/nonlinear solvers, smoothers and
multigrid.

## Architectural invariants

- A hierarchy is ordered **coarsest to finest**.
- A transfer's dual restriction is exactly the transpose of prolongation.
  Primal restriction is distinct and is needed for nonlinear FAS.
- Structured, block-structured, and nested unstructured hierarchies share the
  same `Hierarchy` and `MG`; mesh-specific work belongs in hierarchy builders
  and transfer selection, not in a multigrid cycle branch.
- A block DG interface uses the interior numerical flux. A block CG interface
  uses the Nitsche/SIPG form and needs an explicit penalty choice.
- Physical local cell size is required for mapped-mesh flux penalties. A single
  global `h` is not a valid replacement on a non-uniform mapping.
- The coarse operator factorisation and smoother setup are eager costs. Do not
  rebuild them inside a cycle or inside a Krylov trace.

## Compile-time constraints

- Geometry/topology tables should be created eagerly and passed as dynamic JAX
  leaves when their values can vary without a shape change.
- Avoid one traced residual body per patch, boundary side, or level when the
  operation can be grouped by a shared signature.
- Measure compile time and solve time separately. A faster matvec can still be
  a regression if it creates a larger JAX program.

## Tests to start from

- `tests/test_jax/linear_approximation/test_multigrid.py`
- `tests/test_jax/linear_approximation/test_multigrid_dg.py`
- `tests/test_jax/linear_approximation/test_transfer_*.py`
- `tests/test_jax/linear_approximation/test_block_structured_mesh.py`

## Maintainer input requested

- Accepted Krylov-iteration degradation before refreshing a nonlinear MG setup.
- Benchmark geometries and resolutions that define a meaningful compile-time
  regression.
- Any non-obvious orientation or interface conventions not covered above.
