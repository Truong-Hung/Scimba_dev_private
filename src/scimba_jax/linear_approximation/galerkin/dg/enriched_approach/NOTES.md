# galerkin/dg/enriched_approach: design notes

Docstrings say what a function does; this file says why. See also
`../NOTES.md` for the DG scheme and fluxes.

## enriched_basis.py

### Scope
- Generic mechanism of Franck, Michel-Dansac, Navoret, "Approximately
  well-balanced Discontinuous Galerkin methods using bases enriched with
  Physics-Informed Neural Networks" (arXiv:2310.14754). The prior `g` is a
  PINN approximation of a steady state in the paper; this module knows
  nothing about PINNs or any equation. Scalar (`out_dim=1`) or vector prior
  (one component per unknown, e.g. `(h, q)` of
  `examples_jax/dg/enriched_approach/1d_shallow_water.py`).
- Equation-specific parts (PINN prior, weak form, flux) live in the examples
  (e.g. `examples_jax/dg/enriched_approach/1d_linear_advection.py`); the
  well-balanced comparison machinery lives in `well_balanced_enrichment.py`.
- Unlike the torch implementation, no basis derivative is written by hand:
  `AnalyticBasis.derivative` uses `jax.jacobian` on `local_basis`, so with a
  JAX-differentiable prior (a PINN forward pass) the enriched gradient,
  chain rule through `g'` included, comes for free.
- `base_basis="lagrange"` (`local_lagrange_basis`) exists to check, as the
  `basis` parameter of `benchmarks/benchmarks_jax/dg_enriched_well_balanced/`
  does (formerly `1d_shallow_water_bases_and_integrators.py`), whether a
  multiplicative prior behaves the same on nodal Lagrange functions (not O(1)
  away from their node, unlike a normalized Taylor monomial).

### Additive enrichment replaces the last mode, `T_p`
- `T_0` (the constant mode) is the one DG's flux-driven mean-value transport
  relies on most (the FV-like cell average). Replacing it by a prior that is
  near zero somewhere makes the cell's local mass matrix near-singular there.
  Observed on the disk of `benchmarks/benchmarks_jax/dg_enriched_well_balanced/`
  (`shallow_water_2d`, formerly `2d_shallow_water_disk.py`), category
  `"with_prior_mixed"`: a bump-localized prior for a discharge component
  decays like the bump, so far from it the prior is ~0; a replaced `T_0`
  froze the DOFs of every far cell (a singular row), and loosening the linear
  solver's iteration cap made the solve diverge instead of recovering the
  missing transport.
- Replacing the last index leaves `T_0` and every lower-order term an
  ordinary polynomial mode wherever the prior vanishes, at the cost of the
  least dynamically significant mode (order `p` in every direction). With an
  O(1) prior (the module's tests, `examples_jax/dg/enriched_approach/
  {1d_linear_advection, 1d_shallow_water}.py`) any slot represents `g`
  exactly, so the choice costs nothing.

### A constant prior component stays polynomial (2026-10-25)
- An additive enrichment by a constant prior (shallow water: the discharge
  prior `q = Q0`) puts a multiple of `T_0` in the last slot: the local basis
  `{1, ..., Q0}` is rank-deficient and the local mass singular. Measured on
  the SW1D rows of `benchmarks/benchmarks_jax/dg_enriched_well_balanced/`:
  JAX's `linalg.solve` returned finite, non-unique DOFs (the solution right,
  the top mode `T_p` lost for nothing), torch NaN DOFs from the first
  projection, vmapped or not.
- `make_variables` evaluates the prior on the mesh's quadrature points once
  (`constant_prior_components`: spread <= 1e-12 times max(|g|, 1)) and an
  additive or mixed enrichment keeps `T_p` for those components. The flags
  are arrays and the choice a `where`, so a prior closing over a vmapped
  parameter decides per batch element, with no Python branch on a tracer.
- Chosen by the user over a least-squares projection (cost at every
  projection, minimum-norm DOFs) and over an error (a constant prior is a
  legitimate input: it carries no information beyond `T_0`).

### Mixed enrichment (`mixed_enriched_local_basis`)
- The uniform categories apply one enrichment to every component, which is
  wrong when components differ in whether they can vanish (shallow water:
  depth `h` stays positive, discharge `q` crosses zero). `multiplicative_indices`
  chooses per component; default `()` is additive everywhere, the safe choice.
- Multiplicative only for a component whose prior is known not to cross zero
  anywhere the basis is evaluated, over the whole range of the prior's
  parameters. Scaling `T_0` by a vanishing prior makes every basis function of
  that component zero at that point: the local mass matrix is singular, the
  component's local rank collapses. Additive enrichment has no such failure.
- `dispatch_local_basis` exists so a caller comparing categories (e.g. the
  `shallow_water_2d` rows of the benchmark, `"no_prior"` against
  `"with_prior_mixed"`) dispatches in one place.

### `make_variables` takes a built mesh
- Mesh shape (dimension, cell counts, mapping) is caller-specific (1D
  identity, 2D affine box, unstructured disk), as for every other
  `make_variables` (e.g. `make_dg_variables` of
  `benchmarks/benchmarks_jax/heat_time_convergence`). This function owns only
  the enrichment dispatch and the `AnalyticBasis`/`VariablesDG` wiring.
- With `mesh.wants_unit_cell_points` (unstructured mesh with no closed-form
  inverse, e.g. `UnstructuredMesh`), `local_basis_by_logical` pushes the
  unit-cell point forward through the cell map, as
  `analytic_bases.py:local_taylor_basis_by_logical` does: a Taylor/Lagrange
  basis is written in physical coordinates.

## well_balanced_enrichment.py

### Why this module
- Every example under `examples_jax/dg/enriched_approach/` and the benchmark
  `benchmarks/benchmarks_jax/dg_enriched_well_balanced/` builds DG schemes
  enriched with a steady-state prior, seeds one at that steady state (or a
  small perturbation), advances it and measures the drift (discrete
  C-property). The error metric, the timed solve and the prior freezing were
  duplicated near-verbatim across those examples (`run_category`/`run_case`,
  `make_prior_fn(pinn, ...)`). Training, weak form, bathymetry and flux stay
  in each example.

### `relative_l2_errors_traced`
- Kept `float`-free so it works under `jax.vmap`/`jax.jit`, as the
  `parametric` rows of the benchmark need: `float(...)` raises
  `ConcretizationTypeError` when traced.
- `groups`: one error per physical quantity, e.g. `2d_shallow_water.py`'s
  discharge `Q = (q_x, q_y)` gives one `err_q` from columns `(1, 2)`. Default
  one group per column, what `1d_shallow_water.py`'s `(h, q)` wants.

### `solve`
- Blocks until the result is concrete so the timing measures the solve and
  not async dispatch.

### `make_prior_fn`
- Each example trains a `Projector` over a family of steady states (a bump's
  `(z_max, sigma)`, an advection's `(a, b, u0)`) and freezes it at one member
  per DG solve; each keeps its own `make_prior_fn(pinn, ...)` with named float
  arguments that assembles `mu` and calls this one.
- `postprocess` examples: `1d_shallow_water.py` appends a known constant
  `q0`; `2d_shallow_water.py` and the benchmark's disk reconstruct
  `Q = (x2, -x1) h u` from a predicted `(h, u)`.
