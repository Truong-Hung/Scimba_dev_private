# rom: Bases, greedy, snapshots, reduced solve

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Modules
- `inner_product.py`: `InnerProduct`, the `X` of every orthonormality, norm
  and dual norm.
- `structure.py`: `BlockLayout`, `block_layouts`, `default_inner_product`:
  how a reduced basis follows the structure of the full spaces.
- `basis.py`: `ReducedBasis` (one block), `StructuredReducedBasis` (one block
  per space), the builders (`AbstractBasisBuilder`, `POD`, `StrongGreedy`,
  `WeakGreedy`), `energy_rank`, `greedy_rank`.
- `hyperreduction/collateral.py`: `CollateralReducedBasis`, `CollateralBasis`
  (a `POD` plus the DEIM indices). Moved out of `basis.py` on 2026-10-29
  (user): collateral bases serve hyper-reduction, which gets its own folder
  (phase B adds ECSW, DEIM in the residual, learned H1/H2 there).
- `doc_math/`: HTML mathematical documentation (one page per topic, formulas
  with the function and `file:line` that implement them;
  `docs/scripts/update_doc_math_refs.py`, shared by every doc_math folder,
  refreshes the lines after the code moves; `doc_math/update_line_refs.py`
  is kept as a wrapper of it).
- `field.py`: `ReducedField` (`Phi a + lifting` in the FE/DG space(s)).
- `snapshots.py`: `snapshots(build, mus)`, `Snapshots`, `FOMResidual`.
- `reduced_solve.py`: Galerkin reduced solve on a FOM residual (no hyper-
  reduction): the reference of phase B and the solve of the weak greedy.
- `problem.py`: `ParametricProblem` (phase B1): `build(shared, mu)` and what
  a reduced model reads of it (solves, snapshots, residual, lifting, free
  mask, pointwise data); re-exports `assemble_from_tangents` /
  `assemble_from_flux` (they live in
  `linear_approximation/galerkin/pointwise.py`, generic, next to the schemes).
- `detect.py`: `detect`, `ProblemStructure`, `KindStructure`,
  `DetectionError` (phase B1).
- `hyperreduction/base.py`: `HyperReduction` (the interface every
  hyper-reduction follows: `fit(TrainingData)` offline, `galerkin` /
  `linear_system` / `normal_system` / `residual_norm` online, `online()` the
  light copy) and `TrainingData` (2026-10-29).
- `hyperreduction/operator_eim.py`: the interpolation of the pointwise `D`
  and `N` per entity kind, its online sampling (phase B2), and the
  hyper-reduction object `OperatorEIM` built on it.
- `hyperreduction/quadrature.py`: `EmpiricalQuadrature` (ECSW / EQP), a
  weighted subset of the cells and faces (2026-10-29).
- `utils/nnls.py` (generic, outside `rom/`): `nnls`, Lawson-Hanson with a
  bounded support, traceable.
- `hyperreduction/residual_deim.py`: `ResidualDEIM` (DEIM / Q-DEIM of the
  residual at magic DOFs, nonlinear models) (2026-11-01).
- `hyperreduction/learned.py`: `LearnedCoefficients` (H1),
  `LearnedQuadrature` (H2), `natural_gradient_fit` (2026-11-01).
- `nonlinear.py`: `NonlinearROM` (phase B3, case 3b), `training_states`,
  `ReducedGaussNewton` (2026-11-01).
- `linear.py`: `LinearROM` (phase B2, cases 1/2: linear, affine or
  interpolated in `mu`), Galerkin and LSPG.
- `supremizer.py`: supremizers, block enrichment, reduced inf-sup constant.
- They replaced `pod.py` (`compute_pod_basis`, `lumped_mass_1d`) and
  `prom.py` (`GalerkinROM`, `rom_online_solve`) (user decision Q5).
  `lumped_mass_1d` is `InnerProduct.l2(space, lumped=True)` (row sums, any
  mesh and degree); `GalerkinROM` is `ReducedBasis`; `rom_online_solve` is
  `reduced_galerkin_solve`.

## Bases follow the structure of the full spaces (user rule, 2026-10-28)
- Default: one block per space, each of the space's kind. `"scalar"` (one
  component): one `Phi`. `"shared"` (`k` variables on one scalar basis,
  `VariablesFE`/`VariablesDG` with `nb_variables = k`, "vec" or a Lagrange
  "field"): ONE scalar basis for all components, `u_c = Phi a_c`, `k r`
  reduced unknowns, built from the components of all snapshots pooled
  (`k Ns` columns of length `N / k`). `"field"` (`VariablesVectorElement`,
  RT/Nedelec): modes on the face/edge DOFs, i.e. vector-valued fields,
  orthonormal in the signed vector mass of the space (several `n_fields`
  share the basis like `"shared"`). Several spaces: `Phi = diag(Phi_1, ...)`,
  a `StructuredReducedBasis`, each block with its own `r` (or tol) and `X`.
- Overrides: `structure="monolithic"` (one block of vector modes over the
  whole flat vector, of one space or of all; the product is the space's full
  mass, `block_diagonal` of the masses for several spaces) or a per-space
  tuple (`("monolithic", "auto")`); per-block `r`, `tol`, `inner_product`
  (an `InnerProduct`, `"l2"`, `"lumped"`, `"identity"`).
- Layout: the full DOFs are the spaces one after the other, each `dofsl` in
  C order (node-major, component-minor), the multi-space schemes' own flat
  layout (`_dof_splits`). The reduced unknowns are the blocks one after the
  other; inside a shared block they are component-major (`a_c` contiguous).
  `full_modes()` is the `(N, n_reduced)` matrix (`Phi (x) I_k` per block,
  block-diagonal across blocks), used by the reduced Galerkin solve and the
  weak-greedy estimator.
- One block returns a `ReducedBasis` (the former single-space API is the
  one-block case, unchanged), several a `StructuredReducedBasis` (blocks as
  children; kinds, components and sizes static in each block). Both answer
  `coefficients`, `reconstruct`, `project`, `projection_error`,
  `block_errors`, `truncate` (an int or one per block), `gram`,
  `full_modes`, `full_inner_product`, `n`, `n_reduced`, `ranks`, `spaces`.
- A shared block refuses an inner product of the whole vector space (size
  `N`, e.g. an elasticity energy): orthonormality of shared scalar modes
  needs a product on one component (`InnerProduct.l2(space, component=True)`);
  an energy product goes with `structure="monolithic"` on that space
  (`InnerProduct.energy(scheme, space=i)` keeps the diagonal block of space
  `i`). `component=True` on a DG space checks (eagerly) that the components
  have the same mass; a different one raises instead of using component 0.
- Measured on the elasticity case (Q1 4x4, E, nu): at the same number of
  reduced unknowns the monolithic POD is better (Eckart-Young: it is the
  optimal `2r`-dim space; the shared one is a `2r`-dim space), e.g. 2
  unknowns: 3.3e-01 shared against 7.6e-04 monolithic; 12 unknowns: 4.8e-05
  against 1.4e-08. The shared basis keeps the component structure (rotation
  and component-wise operators act per component) and costs `k` times less
  in modes. Both are offered; the default is the user's rule.

## Greedy over several blocks
- The selection is global: the error of a snapshot is that of the whole set
  of blocks (`sqrt(sum_b ||e_b||^2)` strong, the given estimator weak). At
  each pick every block that has not reached its size adds ONE mode from the
  picked snapshot: its component with the largest residual (one column for
  a one-component block, so a single block reproduces the former greedy
  exactly). Blocks stop growing at their own `r_b`.
- A picked snapshot is masked only when every block is one-component and
  grows at that step (then it lies in the span); otherwise its remaining
  components (or blocks) may make it the worst again, and it can be picked
  again. Static condition: no traced branch.
- `tol` for a greedy is one value for all blocks (the error is global); a
  per-block tol or a mix of `r` and `tol` is refused.
- WeakGreedy with FOM residuals on a multi-space saddle problem (Stokes)
  needs a stable reduced pair (supremizers, phase B); with a callable
  estimator it works on any structure (tested: the joint projection error
  as estimator gives the strong greedy's picks).

## Inner product (`inner_product.py`)
- Default `X`: the consistent L2 mass of the space (user decision Q2). A
  builder with neither `inner_product` nor `space` is refused (loud), except
  `CollateralBasis` (Euclidean default: its snapshots are often values at
  points, with no space).
- Masses come from the variables' own cell masses
  (`VariablesFE._local_mass_and_rhs`, `VariablesDG._local_mass_matrices`) and
  `variables/mass.py` (matvec, consistent CG solve, lumping): nothing new is
  assembled. DOF layout: the space's `dofsl` flattened in C order, so a
  vector field gets the scalar mass on each component.
- `energy(scheme)`: `(J + J^T) / 2` from the scheme's element matrices and
  `coo_from_blocks`, the COO kept with its rows/cols as `StaticTable`
  (topology in the aux_data), the values children. Solved by Jacobi CG under
  `custom_linear_solve`. Not checked to be positive definite.
- Petrov-Galerkin spaces are refused: their mass is not symmetric.
- Vector elements: the signed vector mass `s_i s_j int phi_i . phi_j` from
  `VariablesVectorElement._local_mass_and_rhs` (extracted from its L2
  projector, which now calls it: one code path), as an `"fe_mass"` product
  with the space's connectivity. No lumping (row sums of a signed vector mass
  are not positive in general): refused.
- `"block"` kind: `diag(X_1 (x) I_k1, ...)` on concatenated vectors, block
  `b` read as node-major `(n_b, k_b)`; serves the multi-space monolithic
  default, the full product of a shared block and of a structured basis.

## POD (`basis.py`)
- `method="auto"`: SVD of `X^{1/2} S` for a diagonal `X` (exact root,
  accurate to eps on small singular values); method of snapshots (eigh of
  `S^T X S`) otherwise, since `X^{1/2}` of a mass is not available
  matrix-free. `method="svd"` with a non-diagonal `X` uses a dense Cholesky
  of `X` (`InnerProduct.dense`: `N` products, small `N` only).
- The method of snapshots squares the condition number: a singular value
  below `sqrt(eps) s_0` is noise and its mode is set to zero
  (`SNAPSHOT_FLOOR`) instead of being divided by noise. The kept modes get two
  Newton-Schulz steps `Phi <- Phi (3 I - Phi^T X Phi) / 2`: the Gram defect
  `O(eps / s_i^2)` drops to round-off, the ordering is kept (a re-orthogonali-
  sation by Cholesky would fail on a zero mode, one by eigh would mix modes).
- Snapshot weights (`weights=`, a quadrature in the parameter) scale the
  columns by `sqrt(w)`.

## Static size `r` (user decision Q1)
- `r` is given, or `tol` is turned into `r` EAGERLY: `build` does it outside
  any trace; under `jit`/`vmap` it raises and asks for `with_rank` first.
  `with_rank` on a batch `(B, N, Ns)` takes the largest `r` of the batch.
- POD `tol` = relative discarded energy `sum_{i>r} s_i^2 / sum s_i^2`.
  Greedy `tol` = largest error after `r` picks relative to the first one.
- Everything else (snapshots, weights, inner-product values) is a child: same
  sizes, new values, one compilation (tested by compile counts). `build` is
  pure: `scimba.vmap(builder.build)(sets)` gives one basis per set (local
  ROMs); its outputs carry the (unbatched) inner product broadcast B times.

## Greedy
- Strong greedy is column-pivoted modified Gram-Schmidt in `X`: the residual
  `R = S - Q Q^T X S` and `X R` are updated together, so after the first
  product `X S` no further product with `X` is needed (the reorthogonalisation
  pass against `Q` also reuses the stored `X Q`). `errors[k]` is the largest
  error before pick `k`. If `r` exceeds the rank, the extra modes are zero
  (no division by zero) and their errors are 0: the rank rule never asks for
  them.
- The greedy loops are unrolled in Python (`r` static and small): each step
  has the exact basis size, no padding or masks, and the weak greedy's
  estimator sees an honest `r_k`-mode basis. Compile time grows with `r`.
- Weak greedy: the candidates are the given snapshot columns (fixed-size set;
  the snapshots of all candidates are computed beforehand by `snapshots`). The
  estimate from FOM residuals is `||R_j(Phi a_j)||_{X'}` at the Galerkin
  reduced solution (`n_newton` reduced Newton steps from 0, exact for linear
  problems). A callable `estimator(basis) -> (Ns,)` replaces it.
- `selected` and the DEIM `indices` are data-dependent integers: children
  (they are batched by `vmap`), whereas their NUMBER is static.

## DEIM (`hyperreduction/collateral.py`, `CollateralBasis`)
- POD of the coefficient snapshots, then the DEIM magic indices (greedy on the
  interpolation residual, nested), `B = Xi[P, :]` and its LU, stored with the
  basis. `truncate(m)` keeps the first `m` indices (nested) and refactorises.
- Per block like POD. In a shared block the indices are nodes of the scalar
  modes and every component is sampled there (`sample` gives `(m, k)`).
  `matrix()` stays `B` on a collateral basis (`full_modes()` is the modes
  matrix of every basis).

## Snapshots and lifting (`snapshots.py`, user decision Q3)
- `snapshots(build, mus)` is one `Galerkin.solve_pure_batch`. The parameter
  must be a LEAF of the scheme (a `jnp` field, a `dynamic()` float, a pytree
  coefficient): `solve_pure_batch` closure-converts `build`, so a lambda
  capturing `mu` would be baked into the treedef.
- Dirichlet by lifting, generic through the public `Galerkin.field`:
  `field(0).dofsl` is the lifting (Dirichlet data on the constrained FEM DOFs,
  zero in DG where the data enter weakly), `field(1) - field(0)` is 0 on the
  constrained DOFs and 1 elsewhere. The snapshots are `(u - lifting) * free`:
  EXACTLY zero on the constrained DOFs. The lifting is per parameter (columns),
  so parametric boundary data are covered. `ReducedField` adds it back.
- Multi-space schemes: `field()` returns one variables per space; the
  lifting and the free mask are made per space and concatenated in the
  scheme's flat layout. `Snapshots.spaces`, `.sizes`, `.blocks(full=False)`
  give the per-space snapshot blocks. Measured on the Stokes channel: the
  parametric inflow is lifted on the velocity, the pressure lifting is 0.
- Vector-element FEM schemes could not be built under a trace (so not
  batched): `_entity_midpoints` and the Bspline Greville positions called the
  jitted mapping, which returns a tracer inside `solve_pure_batch`'s
  closure conversion; and `check_strong_constraint` (g = 0 check) branched
  on a traced value. Both now run under `ensure_compile_time_eval` (as
  `VariablesFE.boundary_dof_positions` already did); a datum depending on
  traced values cannot be checked and is refused.
- `FOMResidual(j, u)` rebuilds scheme `j` and evaluates its residual at
  `lifting_j + u`; vmappable over `j`.
- Stationary only for now; an unsteady variant would add a time axis to the
  snapshot columns and nothing here prevents it.

## Reduced Galerkin solve (`reduced_solve.py`)
- Test space `Phi` (no `X`): for a stationary problem the reduced system is
  the variational one with test functions `Phi`; `X` only defines the basis
  and the projector `Phi Phi^T X`. Same as the former `rom_online_solve`.
- `J Phi` comes from the residual's linearisation applied to the `r` modes
  (vmap of one `linearize`): no assembled `N x N` Jacobian. One step from 0 is
  exact for an affine residual (`R(u) = K u - f`, `K = dR/du`, `f = -R(0)`).

## Realistic cases (`tests/test_jax/rom/test_structured_basis.py`, 2026-10-28)
Max out-of-sample relative projection error (L2 consistent mass):
- thermal block, Q2 4x4, 2x2 blocks, mu log-uniform in [0.1, 10]^4, 30
  training: POD r=1/2/4/8/12: 1.8e-1, 1.0e-1, 3.5e-2, 1.7e-2, 2.0e-3;
  weak greedy on FOM residuals r=1/2/4/8: 2.7e-1, 1.5e-1, 6.8e-2, 3.7e-2.
- elasticity, Q1 4x4, E in [1, 10], nu in [0.05, 0.45], 12 training: shared
  r=1/2/3/6 (2r unknowns): 3.3e-1, 1.1e-2, 3.1e-3, 4.8e-5; monolithic with
  2r modes: 7.6e-4, 3.8e-6, 1.4e-8, 1.4e-8.
- curl-curl + two-zone reaction, Nedelec 4x4, 3 parameters, 16 training:
  r=1/2/4/8: 7.8e-1, 3.3e-1, 5.1e-2, 1.5e-4.
- Stokes channel, Taylor-Hood Q2/Q1 4x2, (viscosity, inflow, bump), 16
  training: velocity r=1/2/4/6: 1.8e-2, 9.5e-3, 4.4e-3, 1.2e-3; pressure
  r=1/2/3/4: 2.4e-2, 1.5e-2, 3.8e-3, 7.5e-4; monolithic r=2/4/8/10: 1.6e-2,
  4.0e-3, 2.6e-4, 7.1e-5.
- DG P1 4x4 advection-diffusion, velocity angle and speed, 16 training:
  r=1/2/4/8: 3.3e-1, 2.0e-1, 9.7e-2, 2.3e-2.
