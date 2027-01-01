# Patches and Schwarz: one framework for smoothers, DD preconditioners and solvers (plan, 2026-10-23)

Asked for: a generic Schwarz class serving as a multigrid smoother (small
patches), a domain-decomposition preconditioner (one and two levels, then
optimised transmission conditions), a block solver inside block
preconditioners, and a solver on its own. Sequential first; the parallel
layer comes later through the DD. The existing Schwarz smoothers and the
Navier-Stokes FAS smoother are rewritten on it: one implementation.

Comes after `fourier_toroidal_plan.md` (the mode patches use its phi basis).

## What exists (survey of 2026-10-23)

- `SchwarzSmoother` (`solvers/smoothers.py:1411`) is already a generic
  overlapping Schwarz, `sum_b R_b^T (R_b A R_b^T)^-1 R_b`:
  - blocks from a rule `scheme -> tuple[np.ndarray]`, padded to a width
    (`idx (n_blocks, width)`, scratch slot `n_dofs`, `mask`), uncovered DOFs
    as damped singletons, blocks coloured (`_overlap_colours`);
  - local matrices from `matvec.coo()` (pure indexing) or by probing colours,
    dense inverses (numpy eager, `xp` traced), weights folded in;
  - apply = gather, einsum, `at[idx].add`; multiplicative sweep over colours
    (Python loop up to 8 colours, else `lax.scan`), additive otherwise;
  - `nonlinear=True`: the multiplicative Vanka of the Navier-Stokes FAS
    (`solve_lid_driven_cavity_fas_2d.py`);
  - topology cached on `(rule, coupling, class, n_cells, n_dofs)`.
  Missing: partition of unity / RAS, transpose, a coarse space, transmission
  conditions, the closure / interior DOF rule, local solvers other than a
  dense inverse, size groups (all blocks padded to the widest).
- Block rules: `face_patches`, `interface_patches`, `vanka_patches`,
  `vanka_star_patches` (vertex stars, the node -> cells table inline),
  `cell_patches`, `line_patches` / `cell_lines` (Cartesian only).
- Preconditioners: `BlockJacobiPreconditioner` (DG cell blocks from
  `element_matrices`), `ColouredJacobi`, `ColouredGaussSeidel`,
  `MultiSpaceBlockJacobiPreconditioner`; colouring and adjacency helpers
  (`greedy_colours`, `coupling_edges`, `_cell_dofs`, `_face_neighbours`,
  `_patch_dof_tables`).
- `schur.py`: `AbstractBlockInverse` (`relinearised`, `apply`) with
  `DenseInverse`, `CellBlockJacobiInverse`, `MultigridInverse` (an inner MG:
  the "InnerMG" local solver), `BlockSchurPreconditioner` (component / space
  blocks, not spatial patches).
- `MG` (`solvers/multigrid.py`): smoothers through `AbstractSmoother`
  (`setup -> SmootherState`, `smooth`, `smooth_and_residual`), a geometric
  `Hierarchy` with transfers (the geometric coarse space), `MG.solve` (a
  stationary solver).
- Containers: `BlockStructuredScheme` (`schemes`, `traces`, `split`,
  `element_matrices`, `coo_from_blocks`), `ConformingBlockStructuredFEscheme`
  (`patch_to_global`, `patch_signs`).
- Labels: `CellGroups.label_cells` / `cell_groups`, gmsh physical groups ->
  `cell_groups`. No METIS / graph partitioner; no vertex -> cells table but
  the one inside `vanka_star_patches`.
- Preconditioner contract: `build(scheme, dofsl, residual_fn, jvp_fn[,
  operator]) -> r -> M^-1 r`; the adjoint Krylov applies the preconditioner
  UNtransposed (exact for a symmetric `M` only). No `apply_transpose`.
- No Arnold-Falk-Winther smoother (Hiptmair was enough so far), no DD coarse
  space, no high-contrast DD test, no many-subdomain Poisson example.

## The framework (`solvers/schwarz/`)

1. **`PatchSet`** = `SpatialPatches` x `ModePatches` (the mode factor
   optional). Static topology (numpy, `aux_data`), geometry as pytree leaves.
   - `SpatialPatches`: patch -> cells `(n_patch, c_max)` + mask, overlap
     allowed. Constructors by mesh kind:
     - Cartesian `Mesh`: index boxes (`n_sub` per direction), `overlap=k`
       cell layers; lines (today's `line_patches`);
     - block-structured: the blocks are the patches, `overlap=k` layers
       across the traces;
     - unstructured: `from_labels(labels, overlap=k)` (gmsh `cell_groups`;
       a partitioner, see question 1);
     - any mesh: `from_cells` (one cell; DG block Jacobi), `from_faces`
       (today's face patches), `from_vertex_stars` (AFW, and Vanka stars).
   - `ModePatches` (Fourier in phi): `from_modes(groups)`; a phi mesh ->
     `from_cells` in 1D.
   - DOFs from the cell -> DOF connectivity with a rule: `"closure"` (every
     DOF of the cells: DD, DG) or `"interior"` (DOFs supported inside the
     patch, i.e. whose multiplicity in the patch equals their global one:
     Dirichlet on the artificial boundary; CG, RT, Nedelec, C1 splines).
     Signs carried for RT / Nedelec.
   - Stored: `dofs (n_patch, m_max)` padded + mask, grouped by size (one
     padded array per size group, for vmap), partition of unity `D_i`
     (`1 / multiplicity` by default), colours.
   - `restrict(r) -> r_loc` (`R_i`), `prolong(z_loc, weighted=False)`
     (`R_i^T` or `R_i^T D_i`), by scatter-add.
2. **`LocalOperator`**: `extract(A, patches)`, the blocks `R_i A R_i^T`, dense
   batched from the COO lookup (small patches) or by local assembly on the
   patch cells (subdomains). Transmission on the artificial boundary:
   `None` (Dirichlet, the plain extraction) | `Robin(p)` | `Impedance(k)` |
   `DGFlux` (the last three need the local problem re-assembled on the patch
   with that boundary term: the patch as a sub-scheme). Modal variant: the
   (n, n) blocks linearised about the phi-averaged (n = 0) coefficients,
   block-diagonal in modes (the JOREK-like preconditioner).
3. **`LocalSolver`**: `setup(A_loc) -> state`, `apply(state, r_loc)`:
   `DenseInverse` (today), `DenseLU` (vmap `lu_factor` / `lu_solve`),
   `InnerMG` (`MultigridInverse`), later a sparse local solve.
4. **`CoarseSpace`** (optional): `None` | `Geometric(P)` (from a `Hierarchy`
   transfer) | `GenEO(tau, nev)` (later). Setup: `Z`, `E = Z^T A Z`
   factorised; `apply(r) = Z E^-1 Z^T r`.
5. **`Schwarz`**: `patches, local_op, local_solver, coarse`;
   `combine = "additive" | "restricted" (RAS / ORAS) | "multiplicative"`
   (`lax.scan` over colours, vmap inside a colour); damping `omega`;
   `coarse_mode = "additive" | "hybrid"` (`M^-1 = Q + (I - QA) M_1^-1 (I -
   AQ)`, `Q = Z E^-1 Z^T`); `apply(r)`, `apply_transpose(r)`, `smooth(x, b,
   A, nu)` (linear and nonlinear, the FAS Vanka). It implements the three
   existing contracts: `AbstractPreconditioner.build`, `AbstractSmoother`
   (`setup` / `smooth`) and `AbstractBlockInverse` (inside
   `BlockSchurPreconditioner`), plus `solve(b, x0, tol, max_iter)` (the
   stationary iteration, as `MG.solve`).
6. **Adjoint**: `NewtonKrylov.adjoint_solve` uses `apply_transpose` when the
   preconditioner has one (RAS and multiplicative are not symmetric).

Constraints: static topology; `stop_gradient` on the whole setup (patches,
factorisations, coarse space); only `p`, `omega` (and weights) stay
differentiable; heterogeneous patch sizes grouped by size.

## Steps

1. `PatchSet` with the Cartesian, block-structured, cell, face, line and
   vertex-star constructors, the two DOF rules, partition of unity, colours,
   restrict / prolong. Tests: covering, multiplicities, interior vs closure on
   CG Q1/Q2, DG, RT.
2. `LocalOperator` (Dirichlet extraction) + `DenseInverse` / `DenseLU` +
   `Schwarz` additive / restricted / multiplicative, `apply_transpose`, as a
   preconditioner and a solver.
3. Migration: `SchwarzSmoother`, the block rules and the FAS Vanka become
   `Schwarz` configurations; every existing Schwarz test and the FAS cavity
   with the same iterations / rates (the NOTES numbers: Poisson SIPG Q1
   V(2,2) face 0.116, cell 0.027; vanka-star 0.224 / 0.051). Then the old
   code goes.
4. `Geometric` coarse space, additive and hybrid. Validation 1: Poisson,
   AS / RAS one level, iterations growing with the number of subdomains, then
   flat with the coarse space.
5. AFW vertex-star smoother in MG / FAS on a grad-div RT block. Validation 2:
   convergence independent of gamma.
6. Validation 3: high-contrast interface elliptic (the bench GenEO will need).
7. Optimised Schwarz: `Robin(p)` / `Impedance(k)` / `DGFlux` transmission
   (patch sub-schemes), ORAS; `p` differentiable.
8. Mode patches and the modal local operator on the Fourier space.
   Validation 4: block Jacobi over modes (JOREK-like) on a reduced MHD case
   with few modes.
9. Later: `GenEO`, the sparse local solver, the parallel DD layer.

## Decisions (user, 2026-10-23)

Validated as proposed: gmsh labels first, a built-in recursive coordinate
bisection, `pymetis` optional; dense local solves first, sparse later;
transmission conditions after the one/two-level DD and the AFW smoother.
The patches of a block-structured mesh are its blocks, a Cartesian mesh is
split by index boxes, only unstructured meshes use labels / a partitioner.
The existing Schwarz smoothers and the Navier-Stokes FAS smoother are
rewritten on the framework.

## Questions asked

1. Unstructured partitioning: add `pymetis` as an optional dependency, or a
   built-in recursive coordinate bisection as the fallback when no labels are
   given? Proposed: labels first (gmsh), RCB built in, METIS optional.
2. Large subdomains: dense local blocks first (fine up to a few thousand
   DOFs per patch), the sparse local solve later (step 9). Agreed?
3. Transmission conditions (step 7) after the one/two-level DD and the AFW
   smoother, in that order?

## Fourier modes as patches (user, 2026-10-23)

The mode-block preconditioner of the section x Fourier space (JOREK-like) is
a case of this framework, not a special PC: `ModePatches` (one patch per
mode group, no overlap, table from `TensorDofMap`), `LocalOperator` = exact
restriction or a model weak form (phi-averaged coefficients; the same API as
the reduced-MHD Schur model form), `LocalSolver` = LU or MG per mode (both
options tested, unlike JOREK's LU only). Specialised for performance only:
block extraction `A0 + n A1 + n^2 A2` from three section matrices, solves
batched with `vmap` over n (same sparsity). Composable with spatial patches
(`SpatialPatches x ModePatches`). Built right after the framework, as its
first non-spatial case.

## Progress
- 2026-10-23, steps 1-3 (partly): `solvers/schwarz/` with `PatchSet`,
  `Subdomains` (Cartesian boxes, labels, coordinate bisection, container
  blocks; closure / interior; overlap by face layers), the Dirichlet
  extraction and `DenseInverse` / `DenseLU`, `Schwarz` additive / restricted
  / multiplicative as smoother, preconditioner (with transpose) and solver.
  `SchwarzSmoother` is now a configuration of `Schwarz` (old code removed,
  its tests unchanged). Tests: `test_schwarz.py`. FAS cavity identical to
  the code before (cycles, residuals, gaps to Ghia).
- 2026-10-23, step 4: `GeometricCoarse`, additive and hybrid. Validation 1:
  64^2 Poisson on 4^2 / 8^2 / 16^2 subdomains, one level 30, 36, 45 CG
  iterations, two levels 19, 15, 13.
- 2026-10-23, step 5: `VertexStars` (AFW), `sweep_colours="coupling"`.
  Validation 2: RT0 grad-div, V(2, 2), rate 0.007 (gamma 1) / 0.009 (gamma
  1e4) multiplicative, 0.24 additive, against Jacobi 0.88.
- 2026-10-23, step 6: high-contrast bench (channels across the interfaces):
  two levels 16 -> 28 iterations from contrast 1 to 1e6, one level 22 -> 48.
- 2026-10-23, step 7: local Neumann / Robin problems (`neumann.py`), ORAS
  (`transmission=p`, owners of the non-overlapping split). Stationary 4 x 4
  overlap 1: RAS 129 sweeps, ORAS 60.
- 2026-10-23, GenEO (`GenEOCoarse`): channel bench 18 -> 21 CG iterations
  from contrast 1 to 1e6 (geometric 16 -> 28).
- 2026-10-23, step 8: `ModePatches`, `ModeBlocks` (fast extraction, LU or MG
  per mode, a phi-averaged model), `FactorTransfer`, `ModeJacobi`.
  Axisymmetric: LU exact (1 iteration), MG 5; coupled modes: LU 7, model 6,
  MG 6 (none 105); flat in h and N. Next (user): Helmholtz examples at
  higher frequency (ORAS with impedance transmission, the shifted
  Laplacian).
- 2026-10-24, algebraic coarse spaces: `NicolaidesCoarse`, `GDSWCoarse`
  (and RGDSW, `reduced=True`). 64^2 on 4^2 / 8^2 / 16^2: GDSW 20 / 16 / 14,
  Nicolaides 27 / 22 / 15 (one level 30 / 36 / 45). Channel bench 1 -> 1e6:
  GDSW 16 -> 17 (one channel per edge), 16 -> 47 with two channels through
  an edge (GenEO 18 -> 22). Tests: `test_schwarz_coarse_spaces.py`.
- (superseded) Next: high contrast
  (step 6), ORAS (step 7), then the Fourier mode patches (step 8) with LU or
  MG per mode.
