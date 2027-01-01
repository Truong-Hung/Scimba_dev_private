# linear_approximation/finite_volume: design notes

Docstrings say what the code does; this file says why (decisions, traps,
measurements).

## Block-structured finite volumes (`block_finite_volume_scheme.py`)

### Same choices as the Galerkin container
- The finite-volume counterpart of `BlockStructuredScheme`, making the same
  choices deliberately. A finite volume is a DG whose basis is the constant;
  this family exists apart only for the overhead the DG path pays when
  `nb_basis == 1` (basis quadrature, expansion, tensor products of which only
  a scalar remains). Everything else (how a patch flattens its pytree, who
  owns the model, where the interface geometry lives, what is refused rather
  than computed wrong) must read the same on both sides, or the two families
  diverge on questions unrelated to the cost of the basis.
- Patch-local faces and physical boundaries are assembled by each ordinary
  `FiniteVolumeScheme`; the container adds only the macro-interface flux from
  `BlockStructuredMesh.interface_traces`, with the left-plus/right-minus
  convention of an interior face.

### Pytree layout
- No hand-written `tree_flatten`, like the Galerkin container: the generic
  `ScimbaPytree` classification says the right thing. `schemes` carries
  arrays, hence children; `interface_trace` is a pytree whose geometry is in
  `jnp`, hence children too: an execution-time value, a function of the
  patches' mappings, and freezing it in `aux_data` would hide it from any
  derivative through a learned mapping. `block_mesh` and `interface_groups`
  carry only topology, hence `aux_data`.
- `interface_groups` rows are numpy, not a Python list: they index the
  geometry, now a JAX array, and JAX refuses a non-tuple sequence as an index.
  Grouped by patch pair once, outside JIT, so the residual has one `vmap` per
  macro interface rather than one unrolled subgraph per face. Each group also
  carries its left and right cells, gathered once: read row by row at every
  residual they were a Python loop in eager torch, and a numpy scalar index
  that torch.compile turns into a data-dependent integer.
- The explicit time loop compiles on torch as ONE step (`_step`, module level,
  scheme flattened once before the loop): a closure as the scan body was a new
  program per solve, and re-flattening the scheme at every step cost more than
  the compiled step (2026-10-07, rotating Gaussian 64: 1.2 / 1.9 ms per step
  unstructured / blocks, eager 7.0 / 12.7, JAX 0.49 / 0.56).
- `_BlockVariablesFV` is neither stored nor a pytree: the container exposes it
  as a property, so it holds nothing and cannot drift out of sync with the
  patches. Stored in a field, it would keep the schemes of before a pytree
  round trip, and a traced residual would read stale `dofsl`.
- The interface flux must be a separate object from a patch's own: it would
  otherwise sit in the pytree twice and a transformation would give the two
  copies separate leaves (refused at construction).

### Shared model
- One model for the whole container when the patches share it. A pytree knows
  nothing about sharing: given five times, it is flattened five times, and
  five identical parameter blocks make the natural gradient's Gram exactly
  singular. Same mechanics as `BlockStructuredScheme.shared_pde`.
- `_with_model` closes over the model rather than storing it in the patch:
  it is the same for every patch and must be flattened once.
- `model` is a property, outside `vars(self)`: the pytree does not see it, and
  the gradient reaches the model through the only path it should take. It
  reads `shared_model` first: once the container owns it, `schemes[i].model`
  is the copy parked in the patch's `aux_data`, correct but frozen at its
  construction value.

### Interface flux
- First and second order, like an interior face. Second order was missing for
  a long time and nothing raised: in diffusion the term was assembled inside
  each patch and nothing between them, so the blocks were isolated. Measured
  against the equivalent single mesh (the oracle the test file used for
  transport): a 1.75 discrepancy on a `spatial_rhs` of amplitude 2.4 (73 %),
  where transport agrees to 2e-11.
- The face context carries the centre-to-face distances: a two-point flux
  (`TPFADiffusionFlux`) divides by `d_L/a_L + d_R/a_R`, and zero distances made
  the transmissibility infinite.

## Finite-volume scheme (`finite_volume_scheme.py`)

### Why a quadrature for P0, and when it is paid
- Numerical fluxes return a density per unit face measure; the scheme owns
  the physical face quadrature and the conservative left/right scatter. The
  four assembly flags are static choices, so disabled terms disappear from
  the trace (a time discretisation selects its terms through them and then
  uses `spatial_rhs`, the common conversion to a cell-average rate).
- A finite volume needs `|K|`, each face measure and the normal; on a
  straight mesh at constant velocity one point would do. Here the quadrature
  is driven by the geometry, not the basis: faces are curved (degree-8
  Lagrange mapping on the O-grid), so the normal turns along a face,
  `|K| = int det J` is a high-degree polynomial, and `int_f b.n` is a real
  integral even for a constant state. The quadrature is the computation of
  edge lengths, volumes and normals, written as a multi-point rule because
  one point would be wrong on a curved face.
- What matters is when it is paid. It does not depend on the unknown, so:
  in a time loop, `lax.scan` hoists it out of the loop body (on the O-grid,
  an isolated `spatial_rhs` costs 22 us/cell while the same residual inside
  the `scan` costs 0.14 us/cell/step, a factor 150; the loop already has the
  structure of a classical FV code, geometry once, arithmetic per step).
  Outside a loop (a Newton, a Jacobian, an isolated call) it is repaid at
  every call, and that is where storage helps.

### `STORAGE_NEEDS = "all"`
- What the scheme reads: face geometry for the fluxes, volume geometry for
  `|K|` and the source/reaction terms. Same declaration as `EllipticDGscheme`,
  for the same reason (a finite volume is a DG whose basis is the constant
  and reads exactly the same tables). The scheme did not request it while DG
  and CG-FEM did since 2026-08-21: patches came out with
  `stores_faces = False` and nobody noticed, the time loop hiding the
  absence. Without the request, a mesh left unset (`storage=None`)
  precomputes nothing.
- It is a request, not a decision: `request_storage` is monotone and respects
  a mesh explicitly switched off (`storage=False`), which takes the
  recomputed path of `_interior_geometry`. Both give the same result to the
  last digit (verified).
- The gain depends on the geometry and crosses over. O-grid disk (degree-8
  Lagrange mapping, quadrature order 10), macro-mesh untimed, seconds:

  | cells  | no storage: precalc / setup / solve | storage: precalc / setup / solve | total       |
  |--------|-------------------------------------|----------------------------------|-------------|
  | 5 120  | 0.68 / 1.37 / 2.24                  | 4.18 / 0.70 / 0.56               | 4.28 vs 5.44 |
  | 20 480 | 0.65 / 2.51 / 2.80                  | 4.59 / 0.78 / 0.96               | 5.96 vs 6.34 |
  | 46 080 | 0.67 / 4.53 / 4.14                  | 5.48 / 1.01 / 1.53               | 9.34 vs 8.01 |

  The precalculation is flat (4.2 -> 5.5) where recomputation grows with the
  mesh: storage loses on the first two sizes and wins on the third. The 4 to
  5 s are the price of a degree-8 mapping; on a Cartesian mesh the same
  geometry is almost free while the gain is unchanged, hence the default
  declaration, by symmetry with DG and CG-FEM, rather than a per-case
  setting.
- That gain is the unfavourable case: in a time loop `lax.scan` hoists the
  geometry anyway, so storage adds nothing. What it serves is everything that
  calls the residual outside a scan (Newton, Jacobian, implicit step), where
  recomputation is repaid every call: an isolated `spatial_rhs` went from 22
  to 0.13 us/cell, the cost of a loop step.
- `mesh.wants_face_expansion = False` is set before the request, because
  `request_storage` triggers the filling. A finite volume has no basis, hence
  no expansion of `F^-1` to read (only `EllipticDGscheme` reads it). Filling
  them anyway cost 1.61 s of compilation out of the 4.00 s of a five-patch
  container.

### Interior geometry
- `_interior_face_rows` is separate from `_interior_face_flux` so that the
  assembly can hand it geometry read from the mesh tables or computed in one
  batched pass, instead of redoing it face by face inside the `vmap`.
  `_interior_face_flux` (one face computing its own geometry) is what a test
  or an oracle wants.
- `_interior_geometry` reads the stored tables when the mesh has them;
  otherwise it computes them in one batched pass. The previous version called
  the geometry face by face inside the `vmap`, recomputing it fully at every
  residual call; without a time loop to hoist it (a Newton, a Jacobian) that
  was the dominant cost.
- The stored tables are indexed by position in `internal_faces_idx`, like the
  scatter that follows (the convention `_run_storage` documents), and are
  produced by the same two methods as the recomputed branch.

### Model ownership and boundaries
- Same rule as `Galerkin.pde`: N patches sharing one model would flatten it N
  times, and N identical parameter blocks make the natural gradient's Gram
  exactly singular. The container takes it over and sets
  `model_owned_by_parent`; the patch keeps it readable, held out of the
  pytree in a `StaticRef`.
- `boundary_scale` is keyed by name, not position: `model.boundary_conditions`
  is a pytree child, reordered by key on every jit boundary (see
  `EllipticDGscheme`'s `boundary_scale`). `BoundaryScale` fixes the name ->
  position mapping at construction and packs every value into one leaf.
- A `Wall` condition: the physics says what a mirror is (`reflect`); the flux
  then sees an ordinary two-state Riemann problem, like a Dirichlet ghost.
- `EllipticFVScheme` is a naming alias: an elliptic PDE is selected by
  enabling the second-order, source and reaction terms with
  `TPFADiffusionFlux`.

## Fluxes (`flux.py`)
- `FVFaceContext` carries the normal centre-to-face distances: a hyperbolic
  Riemann solver ignores them, a two-point diffusion flux needs them.
- Conservation is independent of the flux: the scheme integrates the returned
  density with its physical face weights, adds it to the left cell and its
  opposite to the right cell.
- `GodunovFlux` delegates to a Riemann flux callable, an exact Godunov solver
  or any approximate one (Rusanov, HLL, HLLC, ...); the evaluated physical
  fluxes and the normal are in the context.
- `TPFADiffusionFlux` is consistent on orthogonal meshes (`A`-orthogonal for
  a tensor coefficient). The scheme exposes the full geometry so that a later
  MPFA can use the same interface. Coupled component diffusion needs a block
  transmissibility and is intentionally left to a specialised flux.
- Neumann: the condition gives `A grad(u).n`; the conservative operator's
  outward flux is `-A grad(u).n`.

## Jacobi preconditioner (`preconditioner.py`)
- Exact point-Jacobi by one JVP per colour of the cell adjacency graph. Cell
  adjacency is static topology, so an indicator of one independent colour
  returns the diagonal at every cell of that colour in one JVP: no dense
  Jacobian, and the cost scales with the stencil colours, not the number of
  cells. Components of a vector state get distinct colours so the result stays
  point-Jacobi rather than a hidden block-Jacobi.

## Steady state by pseudo-time (`steady.py`)
- A steady conservative problem `div F(u) = 0` is reached by marching
  `u_t + div F(u) = 0` until nothing moves. Time accuracy is irrelevant, and a
  single global step (set by the smallest cell) wastes the large ones: on a
  graded airfoil mesh (`h` from 0.01 at the wall to 1.5 in the far field) the
  far cells could take a step 150 times larger.
- Local time stepping gives each cell its own CFL step,
  `dt_K = cfl * sqrt(|K|) / (dim * S_K)`, which is what makes explicit
  first-order Euler usable for a steady flow: the iteration count is set by
  the number of cells across the domain, not by the ratio of the largest to
  the smallest.
- The march reuses `FiniteVolumeScheme.spatial_rhs` (same assembly as the
  time-accurate schemes, fluxes and boundary conditions included) and only
  replaces the scalar `dt` by a per-cell array: the forward Euler stage of
  `TimeDiscreteFVscheme` with a vector step.
- Convergence is measured on the RMS of the density residual,
  `sqrt(mean(rhs_rho^2)) = ||rhs_rho||_2 / sqrt(n_cells)` (`residual_norm` in
  `steady.py`; these notes wrote `/ n_cells` until 2026-10-31), in compiled
  chunks of `report_every` steps.

## Time stepping (`time_discrete_fv_scheme.py`)
- The spatial scheme supplies integrated residuals; `spatial_rhs` divides
  them by cell volume. The stepper uses the same Butcher-tableau bookkeeping
  and compiled `lax.scan` trajectory API as the DG time stepper.
- Only explicit tableaux: an implicit FV stage needs a nonlinear solve of
  `U_i - dt a_ii L(U_i)` and is deliberately not hidden behind an inaccurate
  fixed-point iteration.
- `solve_final`: a scan with a `None` output, `O(n_dofs)` instead of
  `O(nt * n_dofs)` storage, same recurrence (tuple pytree of a block FV mesh
  included), for runs that only need `u(T)`. It was written when the shared
  `solve` always returned every state; since `solve(..., keep_history=False)`
  exists (shared stepper) it does the same and `solve_final` is the FV
  shorthand for it, returning the state alone (kept: callers use it).

## On a surface mesh (cubed sphere, 2026-10-11)
- `FiniteVolumeScheme` runs unchanged on a `ManifoldMesh`: points are ambient
  (the model's `dim` is 3), the edge length element and the left cell's
  co-normal come from the mesh, and `request_storage` is refused (a manifold
  stores nothing), so the geometry is recomputed and hoisted by the `scan`.
  The shallow-water use (ambient momentum, projection on the cell tangent
  planes) lives in `src/scimba_climate_jax/shallow_water/finite_volume.py` of the scimba-climate-dev repository.
- The two cells of an edge do not share a co-normal on the Q2 cubed sphere
  (the surface has a kink there: 2.8e-2 at C4); the scheme uses the left one
  for both sides, which keeps the scatter conservative (mass to 1e-16).
- Local truncation error is O(1) on the cells along the cube edges, where the
  grid lines kink: the divergence of a solid-body rotation from exact cell
  averages, centred face values, measured rms 5.0e-3 / 7.2e-3 / 8.4e-3 at
  C6 / C12 / C24 on those cells against 1.9e-4 / 9.0e-5 / 3.0e-5 inside the
  panels (exact face values: 3.5e-6 / 2.8e-7 / 2.0e-8, so not the geometry).
  The face values are O(h) off there, so the error is the divergence of an
  O(h) flux error, and a first-order scheme still converges at first order.

## Reasons moved from docstrings (2026-11-18)

### time_discrete_fv_scheme.py: `_step`
- On torch the scan of the time loop is a Python loop, so the step is the
  compiled unit. It sits at module level so that one program serves every
  solve (a closure would be a new compilation key), and the scheme is
  flattened once before the loop, following the idiom of
  `projectors._split_static_leaves`: a step does not flatten, hash and
  compare the whole scheme again. On JAX the step is inlined in the scan.
  Measurements: "Pytree layout" above (2026-10-07).

## Reasons moved from private docstrings (2026-11-18)

Moved when the docstrings of private functions became one line (architecture
audit, batch 4); the code did not change.

### time_discrete_fv_scheme.py: `_step`
- BACKEND DIFFERENCE (torch): the compiled unit of the Python time loop;
  inline in the scan on JAX.

## Concept unification (2026-11-18)
- `FVJacobiPreconditioner` probes through `solvers.preconditioners.
  solved_inverse_diagonal(..., eps=)` (one colour per `scan` step), no
  `(n_colours, n_dofs)` probe matrix. The Riemann formulas are shared with DG
  (`galerkin/dg/flux.two_wave_flux`, `rusanov_flux`), bit-identical.

## Second-order MUSCL reconstruction (`reconstruction.py`, 2026-11-29)

### What is reconstructed, and where
- `FiniteVolumeScheme(reconstruction=...)` changes only the two states the
  first-order flux sees: point values `u_K + phi_K grad u_K . (x_q - x_K)` at
  each face quadrature point instead of the cell averages. The diffusive
  flux and the volume terms (reaction, source) keep the cell averages: the
  midpoint value of the cell is already second order for them. The flux is
  single valued per face and scattered as before, so conservation is
  unchanged (round-off, tested on a perturbed unstructured mesh).
- Default `reconstruction=None`: the first-order path is untouched and
  bitwise identical (Sod HLLC/Roe, the 2D explosion and the radial reaction
  case compared array for array before and after the change).
- `x_K` is the true centroid `int_K x / |K|` from the cell quadrature,
  computed at `prepare`. `mesh.cell_centroid` is the image of the reference
  centre, another point on a bilinear or mapped cell: the cell average of a
  linear field is its value at the true centroid only, and with the other
  point the linear-exactness test fails on perturbed quads.

### Gradients: least squares over the face neighbours and the ghosts
- `grad u_K = sum_j C_Kj (u_j - u_K)`, `C = M^+ W D`, weights `1/|d_j|^2`.
  Exact on linear fields on any mesh (Cartesian and perturbed bilinear quads,
  1e-12); the pseudo-inverse covers a cell whose neighbours span fewer than
  `dim` directions. Green-Gauss is not written: it is exact on linear fields
  only on regular meshes.
- `C` is geometry and is computed once on the host in `prepare` (numpy
  `pinv`, batched), with the padded neighbour table (integers, aux_data).
  A padded slot holds the cell itself: zero offset, zero difference, no
  branch.
- Boundary faces are neighbours too, through a GHOST cell mirrored through
  the face centroid (`2 x_f - x_K`): a wall gives the mirror state, a
  transmissive side the cell state, a Dirichlet face `2 g - u_K` (the value
  `g` sits at the face). Without ghosts the first version gave the wall cells
  a one-sided gradient (least squares) or a zero slope (directional
  limiters), and the Rayleigh-Taylor bubble lagged along the wall: at
  50 x 200, the interface in the wall column at 0.53 when the next columns
  were at 0.58 (t = 4.25), the vertical velocity there half the one three
  cells in (t = 0.85), the light fluid never touching the wall. With the
  ghosts every column rises together, as with the first-order scheme. The
  mirror ghost is what makes `v . n` reconstruct to zero at a wall.
- A scalar limiter's range uses `g` itself for a Dirichlet face (not
  `2 g - u_K`, which would widen the range past the data).

### Limiters
- Scalar (any mesh): Barth-Jespersen (`phi = min(1, Delta_max / delta)`,
  strict) and Venkatakrishnan (smooth, `eps^2 = (k h)^3`, k = 0.3 by default;
  overshoots below `eps` pass, measured 1.5e-4 on a step at h = 1/6). One
  `phi` per cell and variable, the minimum over every face point of the
  cell: a reduction over the face slots of the cell since 2026-11-29 (a
  scatter-min over the face sides before; "Performance pass" below).
- The range of a cell must include the cell itself. The first version took
  the max over the neighbour table only, which holds the cell only in a
  padded slot: an interior cell that is a local extremum got `Delta_max < 0`
  and a NEGATIVE `phi`, i.e. a reversed slope (anti-diffusion). Rayleigh-
  Taylor blew up in 7 steps (Sod went to NaN at CFL 0.8 with that version,
  not rerun since); the tests had computed their reference range the same
  way and passed. Fixed by clipping `Delta_max >= 0`,
  `Delta_min <= 0`; a one-cell spike test now guards it.
- Directional (axis-aligned Cartesian cells only, refused elsewhere with a
  message): minmod, MC (monotonized central), van Leer, applied to the
  one-sided slopes to the backward and forward neighbours of each axis
  (host axis tables, ghosts included). On a Cartesian mesh MC is the
  sharpest of the three.
- Default limiter: Barth-Jespersen, the one valid on every mesh.

### Variables and positivity
- `variables="primitive"` reconstructs the model's `to_primitive` (Euler:
  `(rho, v, p)`) and converts back; None picks it when the model defines it.
  On Sod (N = 200, HLLC, MC, SSPRK2, CFL 0.8) the density L1 error was
  3.0e-3 in primitive variables against 3.7e-3 in conserved ones.
- `positivity=True`: a cell with an inadmissible reconstructed face state
  (`pde.admissible`, Euler: `rho > 0` and `p > 0`) takes its average on all
  its faces. No floor, so nothing breaks conservation. It does not make the
  cell means positive by itself: the time step must keep them in range, CFL
  <= 1/2 with SSPRK (a limited MUSCL face value lies between the cell and
  its neighbour).

### Cost (100 x 400 Cartesian, CPU, one right-hand side)
- P0 3.1 ms; MUSCL MC primitive 7.8 ms (face states 3.9 ms of which primitive
  conversions 1.4 ms and the positivity check 0.9 ms); Barth-Jespersen
  15 ms (the scatter-min over face sides, and mostly the batched einsum of
  the least-squares gradient, both gone: "Performance pass"). Two face quadrature points
  (`quad_order=2`) double the face work for nothing on straight faces: the
  Rayleigh-Taylor example uses one (the face midpoint), 22 -> 7 ms per
  SSPRK2 step.
- Compile count independent of the mesh size (tested, 4 x 4 and 7 x 7).

### Time stepping: one evaluation per stage
- `TimeDiscreteFVscheme._solve_stage` read `spatial_rhs(U_j)` again for every
  known stage `j` (Butcher form): Heun 3 evaluations per step instead of 2,
  SSPRK3 6 instead of 3, RK4 10 instead of 4. The step context now keeps
  each stage's rate, keyed by the identity of the stage state (the same
  Python object within one traced step). MUSCL + Heun on 100 x 400: 20 -> 15
  ms per step. Explicit Euler (every first-order example) is unaffected.

## Gravity (`EulerPDE(gravity=...)`)
- A state-dependent source `S(W) = (0, rho g, rho v . g)` fits the existing
  reaction slot (`div F + R = 0`, `R = -S`, `construct_R`), already used by
  the radial Euler geometric source: no new API. `gravity` is a tuple of
  floats (a constant of the model, like `gamma`).
- Not well-balanced. A hydrostatic isothermal column (`p = rho = exp(-g y)`,
  g = 0.1, walls, 2 x n cells) drifts at first order in h for both schemes,
  max |v| at t = 1 for h = 1/8, 1/16, 1/32, 1/64: P0 8.5e-3, 4.7e-3, 2.5e-3,
  1.3e-3; MUSCL 5.4e-3, 2.7e-3, 1.3e-3, 6.6e-4. The imbalance sits in the
  wall cells: the mirror ghost carries the cell pressure, where hydrostatics
  would put `p_K + rho g h / 2` below the wall face. On Rayleigh-Taylor
  (h = 1/400) it is far below the growth of the instability.

## Validation of `--muscl` on the examples (2026-11-29, laptop CPU)
- Sod, N = 200, density L1 against the exact solution, first order (CFL 0.8)
  -> MUSCL MC primitive + SSPRK2 (CFL 0.45): Rusanov 1.56e-2 -> 3.5e-3, HLL
  1.05e-2 -> 2.7e-3, HLLC 9.6e-3 -> 2.6e-3, Roe 9.3e-3 -> 2.4e-3; script
  2.9 -> 3.7 s.
- Cylindrical explosion, 200 x 200, density L1 on the two rows next to the
  x-axis against the radial reference, first order -> MUSCL (Barth-Jespersen,
  primitive, SSPRK2, CFL 0.45): Rusanov 3.1e-2 -> 4.9e-3, HLL 2.2e-2 ->
  3.6e-3, HLLC 1.9e-2 -> 3.3e-3, Roe 1.8e-2 -> 3.1e-3; per flux 0.9-1.4 s ->
  8-12 s. The example's x-axis cut selected no cell (`|y| < h/2` against
  centres at `+-h/2`); now the two rows `|y| < h`.
- Rayleigh-Taylor 100 x 400 to t = 8.5: CFL 0.4, 48 880 steps, 471 s; CFL 0.6
  (the example's default, effective 0.54 with the measured max |v| + c =
  2.08), 32 580 steps, 314 s, same figure, mass to 1e-16. The first-order
  scheme on the same mesh (CFL 0.6) shows no Kelvin-Helmholtz roll-up.

## Performance pass (2026-11-29)

### Instrument
- `benchmarks/perf_tracking/fv_pipeline.py`, one process per case: build
  (mesh + scheme) seconds and compiled programs, the first run of K steps,
  the warm step (best of three runs of K steps; for the NACA march, the body
  of its chunk in a module-level jit), `cold = build + first - K step`, the
  programs a second run and an identical rebuild compile, and the peak memory
  footprint (`/usr/bin/time -l`). Apple M-series laptop CPU, float64, loaded
  machine (two other processes at 100 %), so +-10 % on a step time.

### Baseline (549d13593)

  | case                      | cells  | step ms | cold s | build / first compiles | rebuild | footprint MB |
  |---------------------------|--------|---------|--------|------------------------|---------|--------------|
  | Sod P0 HLLC               | 200    | 0.0047  | 0.51   | 47 / 1                 | 1       | 214          |
  | Sod P0 HLLC               | 2 000  | 0.044   | 0.51   | 47 / 1                 | 1       | 211          |
  | Sod MUSCL MC SSPRK2       | 200    | 0.0195  | 0.82   | 49 / 1                 | 1       | 230          |
  | Sod MUSCL MC SSPRK2       | 2 000  | 0.187   | 0.81   | 49 / 1                 | 1       | 243          |
  | explosion P0 HLLC         | 10 000 | 0.557   | 1.20   | 48 / 1                 | 1       | 251          |
  | explosion P0 HLLC         | 40 000 | 2.21    | 1.28   | 48 / 1                 | 1       | 282          |
  | explosion MUSCL BJ SSPRK2 | 10 000 | 6.93    | 2.26   | 50 / 1                 | 1       | 315          |
  | explosion MUSCL BJ SSPRK2 | 40 000 | 26.8    | 2.45   | 50 / 1                 | 1       | 384          |
  | RT MUSCL MC SSPRK2        | 10 000 | 2.10    | 2.38   | 58 / 1                 | 0       | 302          |
  | RT MUSCL MC SSPRK2        | 40 000 | 6.58    | 2.30   | 58 / 1                 | 0       | 326          |
  | NACA P0 HLLC march        | 12 542 | 0.780   | 2.52   | 30 / 2                 | 2       | 353          |
  | NACA MUSCL Venkat march   | 12 542 | 4.25    | 3.00   | 32 / 2                 | 2       | 398          |
  | NACA P0 HLLC march        | 65 054 | 4.02    | 6.00   | 30 / 2                 | 2       | 1 784        |
  | NACA MUSCL Venkat march   | 65 054 | 24.2    | 6.70   | 32 / 2                 | 2       | 1 762        |

  The NACA cold time includes the Gmsh mesh (1.5 s and 5 s), and its
  footprint is the mesh generation's. The step compiles once and is flat in
  the cell count everywhere. The rebuild compile of Sod and the explosion is
  the examples' Dirichlet `lambda`, a new model per build (RT has walls: 0);
  the two of the NACA march are `march_to_steady_state`'s own closures,
  compiled again at every call. The ~47 build programs are eager operations
  (the projection of the initial state, `VariablesFV.projector`, op by op).

### Where a step goes (one right-hand side, isolated jit)
- Explosion 200 x 200, P0, two face points (160 000 face points): HLLC
  2.17 ms per scan step; with a flux returning `u_l - u_r` 0.44 ms (gathers,
  scatters, geometry, update), with the two physical fluxes `F(u) . n` only
  1.82 ms. The two scatters of the face fluxes cost 0.26 ms and the two
  gathers of the face states 0.25 ms. So at first order the physical model's
  arithmetic is ~80 % of the step and the indexed topology ~20 %.
- That arithmetic is slow because of the layout: `F(u)` on `(n, 4)` states
  (a `vmap` of a per-state function) costs 2.1 ms for 320 000 states, the
  same formula on four `(n,)` component arrays 0.62 ms. Changing it would
  mean writing the physics on component arrays, which the per-state
  `ParamFunction` model does not do: not attempted.
- MUSCL: the least-squares gradient was a batched `einsum("nmd,nmv->nvd")`,
  12 542 x (4 x 2) x (4 x 4): 1.68 ms on XLA CPU, against 0.13 ms written as a
  product and a sum (a batched dot of tiny matrices is a library call per
  batch). On the NACA quick mesh the face states took 4.2 ms of a 4.25 ms
  step; even unlimited, conserved, without positivity, 2.7 ms.

### What changed, block by block
- Face tables (`face_layout.py`, `FVFaceLayout`): host numpy, built once per
  mesh in `FiniteVolumeScheme.__init__`, in the scheme's `aux_data`, equal by
  value (a digest of the tables). On a Cartesian `Mesh` whose face tables
  follow its grid (checked, not assumed: `cartesian_grid` rebuilds the
  expected pairs and compares; boundary groups checked the same way), the
  interior states are two slices of the cell array per axis and the
  accumulation two shifted adds (`pad`); elsewhere gathers and one gather
  per cell from a padded `(face, sign)` table. `FVFaceLayout(mesh,
  structured=False)` forces the indexed form, the oracle of the equivalence
  test. A mesh without `face_neighbors_numpy` keeps the traced
  gather/scatter fallback (`_interior_faces`).
- Accumulation, measured (isolated jit): 40 000 Cartesian cells, shifted
  adds 0.057 ms against 0.32 ms for the gather table and 0.22 ms for two
  scatter-adds; NACA quick mesh, gather table 0.092 ms, two scatter-adds
  0.078 ms, a sorted `segment_sum` 0.130 ms. The gather table is kept on
  unstructured meshes although two scatters are 15 us faster on CPU: its
  sums are deterministic (no two writes meet, so no atomics on a GPU), and
  the difference is below the noise of a step (0.8 ms there).
- Face states, P0: the face rows take states and cell centres instead of
  indices (`_context` no longer gathers `dofsl[cell]` nor evaluates
  `cell_centroid` per face point; the centres are computed once per cell,
  dead code for a Riemann flux). Structured pairs cost 0.25 ms, the same as
  the two gathers (0.19 ms): at first order the topology was never the
  cost.
- Boundary faces: geometry read from the stored face tables (positions in
  `external_faces_idx`) instead of recomputed face by face; inside a scan
  this was hoisted anyway, so it only pays outside a time loop.
- MUSCL (`cell_states`): one pass cell by cell over the face slots. The
  limiter's min, the positivity test and the fallback are reductions over
  the slots of a cell: no scatter-min/max. The face offsets `x_q - x_K` are
  geometry stored once per slot `(n_cells, n_slots, n_q, dim)`. The
  least-squares gradient is a product and a sum. Isolated on RT 100 x 400
  (MC, primitive, positivity): face states 2.2 -> 1.55 ms, of which
  `to_primitive` 0.18, increments 0.38, `to_conserved` on the 160 000 face
  states 0.61 and `admissible` 0.44 (the model functions on `(n, 4)`
  states, see "Where a step goes").
- Steady march: module-level programs (`_march_chunk`,
  `_density_residual`), the scheme an argument; a second march compiles 0
  programs (was 2).
- `UnstructuredMesh._wants_face_expansion` now honours
  `wants_face_expansion` (as `Mesh` did): the FV scheme lowers it, and the
  unstructured mesh compiled and filled the `F^-1` expansion anyway.
- Tried and reverted: `xp.dot` -> `sum(a * b)` in the Euler fluxes and
  primitives, and `F @ n` -> `sum(F * n, -1)` in `_normal_physical_flux`.
  The micro-benchmark of a vmapped dot suggested a small gain; on the steps
  it was 10 to 20 % SLOWER (RT 6.9 -> 7.8-8.4 ms, explosion P0 2.07 ->
  2.3 ms, NACA P0 0.82 -> 0.95 ms). Measure in the step, not in isolation.

### After (649903de8 + tests and mesh flag, same machine and script)

  | case                      | cells  | step ms        | cold s        | build / first compiles | rebuild | footprint MB |
  |---------------------------|--------|----------------|---------------|------------------------|---------|--------------|
  | Sod P0 HLLC               | 200    | 0.0047 -> 0.0032 | 0.51 -> 0.77 | 45 / 1                 | 1       | 192          |
  | Sod P0 HLLC               | 2 000  | 0.044 -> 0.032 | 0.51 -> 0.52  | 45 / 1                 | 1       | 197          |
  | Sod MUSCL MC SSPRK2       | 200    | 0.0195 -> 0.0165 | 0.82 -> 0.97 | 47 / 1                | 1       | 206          |
  | Sod MUSCL MC SSPRK2       | 2 000  | 0.187 -> 0.168 | 0.81 -> 0.94  | 47 / 1                 | 1       | 216          |
  | explosion P0 HLLC         | 10 000 | 0.557 -> 0.595 | 1.20 -> 0.98  | 46 / 1                 | 1       | 234          |
  | explosion P0 HLLC         | 40 000 | 2.21 -> 2.13   | 1.28 -> 0.92  | 46 / 1                 | 1       | 266          |
  | explosion MUSCL BJ SSPRK2 | 10 000 | 6.93 -> 3.15   | 2.26 -> 1.33  | 48 / 1                 | 1       | 292          |
  | explosion MUSCL BJ SSPRK2 | 40 000 | 26.8 -> 14.2   | 2.45 -> 1.28  | 48 / 1                 | 1       | 358          |
  | RT MUSCL MC SSPRK2        | 10 000 | 2.10 -> 1.85   | 2.38 -> 1.66  | 56 / 1                 | 0       | 305          |
  | RT MUSCL MC SSPRK2        | 40 000 | 6.58 -> 6.9 (*) | 2.30 -> 1.51 | 56 / 1                 | 0       | 309          |
  | NACA P0 HLLC march        | 12 542 | 0.780 -> 0.793 | 2.52 -> 1.97  | 28 / 2, second 2 -> 0  | 2       | 355          |
  | NACA MUSCL Venkat march   | 12 542 | 4.25 -> 2.10   | 3.00 -> 2.22  | 30 / 2, second 2 -> 0  | 2       | 367          |
  | NACA P0 HLLC march        | 65 054 | 4.02 -> 4.01   | 6.00 -> 5.71  | 28 / 2, second 2 -> 0  | 2       | 1 776        |
  | NACA MUSCL Venkat march   | 65 054 | 24.2 -> 14.3   | 6.70 -> 6.66  | 30 / 2, second 2 -> 0  | 2       | 1 789        |

  (*) RT 100 x 400 interleaved with the baseline, two runs each: 6.88 / 6.76
  before, 6.90 / 6.96 after (this table's run: 7.41, noise of the loaded
  machine). Unchanged: the MUSCL face states are faster in isolation, the
  step is set by the flux and conversion arithmetic.
- Cold set-up + compilation went down in every 2D case (explosion MUSCL
  2.45 -> 1.28 s, RT 2.30 -> 1.51 s): the step program is smaller (no
  scatter-min/max, no per-side gathers). Sod's cold time is within noise
  (0.5 to 1 s, dominated by the eager projection).
- Compile counts flat in the cell count, a second run 0 everywhere (the
  NACA march included). The remaining rebuild compiles are the examples'
  Dirichlet `lambda`s (a new model per build); with a shared boundary
  function an identical rebuild compiles 0 (tested,
  `test_fv_face_layout.py`).
- Results: against the baseline commit, `spatial_rhs` agrees to 1e-16
  relative (Sod P0/MUSCL exactly, explosion P0 1e-16, MUSCL 7e-16, NACA P0
  3e-16, MUSCL 5e-16, the NACA wall states 2e-16); RT 3.7e-14 relative to
  its max, a nearly hydrostatic residual (gravity against the pressure
  gradient, both O(1)), summation order only.

### Not done (open)
- The physical model arithmetic on `(n, n_variables)` states is now most of
  every step (first order ~80 %, MUSCL: the flux plus `to_conserved` /
  `admissible`). On four `(n,)` component arrays the same Euler flux is
  3.4 times faster on CPU; it would need the physics evaluated on
  component arrays, a change of the model API.
- The ~45 eager programs of a build are the projection of the initial state
  (`VariablesFV.projector`, eager `vmap`); a module-level jit there needs a
  hashable field function (the `initialize` wrapper is a fresh lambda).


## `normal_flux`: F . n without the flux tensor (2026-11-29)

- `ConservationLawPDE.normal_flux(w, n)` (default `flux(w) @ n` through
  `normal_component`), overridden by `EulerPDE` (helper `euler_normal_flux`,
  scalar operations per state, static dimension), `IsentropicEulerPDE`,
  `LinearizedEulerPDE` and `ShallowWaterPDE`. When a PDE overrides it
  (`has_fast_normal_flux`), `FiniteVolumeScheme._context`, the block scheme
  and `HyperbolicFluxDG` fill `FVFaceContext.normal_flux_left/right`; the
  fluxes (`_side_flux`) take the normal flux if present and contract the
  tensor otherwise. `physical_flux_left/right` stay filled, so a custom FV flux
  that reads the tensor keeps working; under `jit` XLA removes the tensor when
  no flux reads it. A user law without the override keeps the tensor route
  unchanged.
- Measured, same machine (loaded, load average 8 to 10, so +-10 %), interleaved
  runs of the baseline and the new code, step ms of `fv_pipeline.py`:

  | case                   | before (2 runs) | after (2 runs) |
  |------------------------|-----------------|----------------|
  | explosion P0 HLLC 40k  | 3.02 / 3.29     | 3.27 / 3.77    |
  | explosion MUSCL BJ 40k | 20.6 / 22.7     | 21.6 / 23.3    |
  | RT MUSCL MC 40k        | 13.5 / 12.9     | 13.5 / 13.9    |
  | NACA P0 HLLC           | 1.57 / 1.58     | 1.56 / 1.71    |
  | NACA MUSCL Venkat      | 4.64 / 4.92     | 3.77 / 4.94    |
  | Sod MUSCL MC 2000      | 0.204 / 0.207   | 0.201 / 0.203  |

  No step gain: every example uses HLLC, whose arithmetic (primitives, star
  states, selects) is the cost, and XLA already merges the primitives the flux
  tensor recomputes. Compile counts are unchanged (build/first/second/rebuild
  identical to the baseline for all cases).
- Isolated flux kernel (jit + vmap of `first_order` on 80 000 random faces,
  best of 15, ms, tensor route vs `normal_flux`; same machine and load):

  | flux     | 1D          | 2D          | 3D          |
  |----------|-------------|-------------|-------------|
  | HLLC     | 0.95 / 0.94 | 2.12 / 2.21 | 2.81 / 2.59 |
  | Roe      | 0.76 / 0.87 | 2.90 / 2.15 | 3.78 / 3.13 |
  | HLL      | 0.59 / 0.83 | 1.92 / 1.61 | 2.76 / 2.44 |
  | Rusanov  | 0.47 / 0.58 | 2.41 / 1.25 | 3.41 / 1.93 |

  The gain is real for Rusanov in 2D and 3D (1.7 to 1.9 times) and 10 to 25 %
  for Roe and HLL; HLLC and 1D are neutral. Results agree to 1.5e-14. To speed
  up HLLC itself the solver arithmetic has to be rewritten (scalar states,
  one `stack`), not the physical flux.


## HLLC in scalars (2026-11-29)

- `EulerHLLCFlux.first_order` rewritten per state on scalars (rho, v_i, p, c,
  u_n once per side; dimension static). One side decides the face (left if
  S_L >= 0 or S* >= 0); its scalars are selected with scalar `where`, the star
  state and the normal flux are built once, `F = F_k + w (U*_k - U_k)` with
  w = S_k in the star region and 0 where the side is supersonic, one `stack`.
  The context normal fluxes are no longer read by HLLC (it needs the chosen side
  only), so XLA drops them. Same API and layout, compile counts unchanged.
- Trap met: `where(left, u_left, u_right)` on the full state vector, with a
  scalar predicate, gave garbage energy (1e17) under `jit` in the FV step (eager
  and the isolated kernel were fine, `debug.print` hid it, XLA O0 kept it). The
  state is selected component by component.
- Root cause (found 2026-11-29): an XLA:CPU buffer-sharing bug (jax/jaxlib
  0.12.0.1, macOS arm64), not `where` and not our code. With one face
  quadrature point the inner vmap adds a size-1 axis: the gathered cell states
  `G = dofsl[inside]` become `f64[nf,1,nvar]` and their components are read
  through `bitcast(G)` `f64[nf,nvar]`. After fusion, one loop fusion takes both
  `G` (read elementwise by the vector `where`) and `bitcast(G)` (read by slices:
  rho, momentum, E) as two operands; buffer assignment checks only the `G`
  operand and writes the output in place over `G`, so later elements read an
  already overwritten rho (garbage, nan). Seen in the buffer-assignment dump:
  the fusion output and `wrapped_gather` share an allocation at offset 0. The
  HLO before optimisation is correct (eager, `eval_jaxpr` and
  `--xla_disable_hlo_passes=fusion` agree); disabling `algsimp`, a barrier on
  `G` or a `debug.print` only move the fusion boundary, O0 still fuses.
- Not HLLC-specific: the shipped `RusanovFlux` (`u_R - u_L` plus components of
  `u_L`) was hit the same way, 0.04 off on the wall cells of a [4, 3] P0 mesh
  with `quad_order=1`, 2D and 3D (jit vs eager; quad_order 2 and MUSCL clean).
- Fix in the schemes, not the fluxes: `FiniteVolumeScheme._quadrature_sum`
  calls the point kernel directly when the face has one quadrature point (no
  size-1 axis); interior, boundary and block-interface faces use it. The
  vector `where` HLLC then passes `test_fv_face_layout`, and every Euler flux
  (HLLC, vector-select HLLC, Roe, Rusanov, HLL) x [5], [4, 3], [3, 3, 2] x
  quad_order 1, 2 x P0, MUSCL x structured or not matches eager to 1e-12.
  Guard: `test_one_point_faces_compile_to_the_eager_residual`. Pure-JAX
  repro (a gather, a reshape, `where(pred, G, right)` minus a flux built from
  slices of the reshape) kept for an upstream report; any kernel that reads
  a whole gathered state and its components under a size-1 axis is exposed.
- Safe denominator `s_k - S*` where w = 0 (the unused star state must not give
  0 * inf).
- Isolated kernel (jit + vmap of `first_order`, 80 000 random faces, best of 15,
  ms; jaxpr eqns / HLO ops), before / after, idle machine:

  | dim | before            | after             |
  |-----|-------------------|-------------------|
  | 1D  | 0.39 (133 / 320)  | 0.46 (148 / 254)  |
  | 2D  | 0.92 (165 / 380)  | 0.59 (217 / 326)  |
  | 3D  | 1.52 (193 / 420)  | 0.59 (281 / 395)  |

  1D is within noise (tiny kernel). Results agree to 2e-14 absolute.
- Step ms of `fv_pipeline.py --no-record`, baseline and new interleaved (2
  reps each, load 4 to 6, so +-5 %), compile counts identical:

  | case        | before        | after         |
  |-------------|---------------|---------------|
  | exp1-200    | 1.71 / 1.72   | 1.02 / 1.04   |
  | exp2-200    | 12.65 / 12.60 | 10.45 / 10.55 |
  | rt-100      | 6.70 / 6.70   | 4.08 / 4.06   |
  | naca1-quick | 0.73 / 0.73   | 0.50 / 0.50   |
  | naca2-quick | 2.05 / 2.03   | 1.78 / 1.91   |
  | sod2-2000   | 0.191 / 0.191 | 0.137 / 0.137 |

## Roe, HLL and Rusanov in scalars (2026-11-29)

- `EulerRoeFlux` rewritten per component on scalars (shared helper
  `_side_scalars`: rho, v_i, p, c, v.n once per side; Roe averages, wave
  strengths, Harten-fixed `|lambda|` as scalars; the dissipation is built
  component by component, one `stack`; the normal fluxes come from the same
  scalars, so the context fluxes are not read). New `EulerHLLFlux` and
  `EulerRusanovFlux` (same fluxes as `HLLFlux(euler_hll_wave_speeds)` and
  `RusanovFlux(euler_wave_speed)`): primitives once per side shared by speeds and
  fluxes; HLL is `a F_L - b F_R + c (U_R - U_L)` with the three coefficients
  selected as scalars (no vector `where`, safe denominator), Rusanov is the
  one-line formula. The generic `HLLFlux`, `RusanovFlux` (non-Euler laws) are
  untouched; the Euler examples use the new classes. Both added to the package
  exports. No vector-valued `where(scalar, u_l, u_r)` anywhere (the HLLC trap).
- Isolated kernel (jit + vmap of `first_order` with the `normal_flux` context,
  80 000 faces, best of 15, ms; jaxpr eqns / HLO ops; load 4 to 6, so +-10 %),
  before = previous solver / generic class, after = new:

  | flux    | 1D            | 2D            | 3D                  |
  |---------|---------------|---------------|---------------------|
  | Roe     | 0.40 / 0.40   | 1.06 / 0.83   | 1.72 / 1.16 (784 -> 655 ops) |
  | HLL     | 0.43 / 0.27   | 1.00 / 0.37   | 1.36 / 0.72 (503 -> 462 ops) |
  | Rusanov | 0.27 / 0.15   | 0.56 / 0.24   | 0.90 / 0.67 (399 -> 282 ops) |

  Roe 1D is neutral (tiny kernel); the Roe gain is 20 to 35 % in 2D and 3D.
  Results agree with the previous solvers to 1e-13 (Roe) and exactly (HLL,
  Rusanov, same operations on scalars).
- Step ms (`FiniteVolumeScheme.solve_final`, same measure as `fv_pipeline.py`,
  scratch driver, baseline = copy of the tree at the previous commit,
  interleaved, 2 reps, compile counts identical 1 / 0), old -> new:

  | case (P0)  | Rusanov       | HLL           | Roe           |
  |------------|---------------|---------------|---------------|
  | exp1-200   | 1.39 -> 0.96  | 1.42 -> 0.99  | 2.68 -> 1.17  |
  | sod1-2000  | 0.021 -> 0.016 | 0.025 -> 0.019 | 0.060 -> 0.026 |

  (the second exp1-200 rep gave 1.33 -> 0.89, 1.98 -> 1.35, 2.74 -> 1.29.)
  The final states of the three fluxes after 50 steps agree with the baseline
  to 6e-16, so the jit-only energy trap did not appear.
