# solvers/schwarz: design notes

The plan is notes/schwarz_dd_plan.md. One framework for the Schwarz
smoothers, the domain-decomposition preconditioners and the stationary
Schwarz solver (2026-10-23).

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Layout, subdomains, merged blocks, banded solver, width classes, strips](notes/layout_and_subdomains.md)

- Layout
- Migration of `SchwarzSmoother`
- Subdomains
- Combinations and contracts
- Merged blocks as subdomains (`Subdomains(merge=...)`, 2026-10-31)
- Banded local solver (`BandedLU`, 2026-11-06)
- Sparse local solves (`local_solver="sparse"`, the bytes rule of `"auto"`, 2026-11-26)
- Oversized sweep colours split (`_colour_groups`, 2026-11-08)
- GDSW subdomains by size (`Subdomains(cells_per_part=...)`, 2026-11-09)
- Width classes (`_width_classes`, 2026-11-10)
- Strips of thin cells (`strips.py`, 2026-11-10)
- Strips of thin cells on a spline container (`container_cells`, 2026-11-15, spline de Rham P5)

### [Coarse spaces: AFW, GenEO, Nicolaides, GDSW](notes/coarse_spaces_and_geneo.md)

- Coarse space (`coarse.py`, 2026-10-23)
- Arnold-Falk-Winther: vertex stars (`VertexStars`, 2026-10-23)
- GenEO (`GenEOCoarse`, 2026-10-23)
- GenEO on patch blocks; H_k-GenEO (2026-10-24)
- Algebraic coarse spaces: Nicolaides, GDSW (`coarse.py`, 2026-10-24)
- Local Neumann problems on conforming containers: GenEO (2026-10-30)
- GDSW extensions by banded solves (2026-11-12)

### [ORAS, Neumann/Robin problems, Helmholtz and Maxwell](notes/oras_neumann_robin.md)

- Local Neumann / Robin problems and ORAS (`neumann.py`, 2026-10-23)
- Helmholtz: ORAS with the impedance transmission (2026-10-23)
- Where an ORAS solve goes, and the Krylov method (2026-10-24)
- Maxwell scattering: ORAS against the shifted-Laplacian multigrid (2026-10-24)
- Maxwell: two levels, and the gradient through the solve (2026-10-30)
- Neumann / Robin problems on a DG space (2026-10-24)
- Vector elements: Neumann / Robin problems, ORAS, GenEO (2026-10-24)
- ORAS on conforming containers, and the overlap across patches (2026-10-31)
- Frequency blocks (`frequencies.py`, 2026-11-12)
- Frequency blocks: the tangent by JVP (2026-11-18)
- A transmission that varies over a batch (`with_transmission_scale`, 2026-11-27)

### [Sweep colours, stars, symmetric sweeps](notes/sweeps_and_colours.md)

- Sweep colours (`sweep_colours`, 2026-10-23)
- High contrast (validation 3, 2026-10-23)
- A sweep from zero (2026-10-24)
- Stars of a rule (multiplicative sweep, 2026-11-09)
- Sweep by colour groups (`SweepGroups`, 2026-11-09)
- The patch products under a vmap of right-hand sides (2026-11-27)
- Symmetric sweep as a CG preconditioner (2026-11-12)

### [Performance traps, caches, memory, torch, batching](notes/performance_memory_and_torch.md)

- Performance traps met (2026-10-23)
- Frozen preconditioner and setup cost (`FrozenSchwarz`, 2026-10-23)
- One layout of the factors, one executable per shape (2026-10-23)
- Restricted: only the owned rows of each inverse (2026-10-24)
- Built per solve: the operator's triplets, no probing (2026-10-23)
- Cost of an application, and `precision` (2026-10-23)
- Bounded caches (2026-10-24)
- Torch: row-major factors, and the solve as one compiled site (2026-10-24)
- Compiled torch: two failures of `test_schwarz.py` (2026-10-26)
- In a batch of solves (2026-10-29)
- Set-up memory: chunks of patches, no copies, release between rows (2026-10-30)
- Adaptive chunk budget (2026-11-01, user decision)
- Dense blocks from triplets, by rows (2026-10-31)
- Compile of the cycle: indices in bounds, rows beside the factors (2026-11-10)

### [Examples, open items, HB spaces, spline stars](notes/examples_status_and_extensions.md)

- Toroidal modes as patches (`modes.py`, 2026-10-23)
- Example: the channel bench (2026-10-24)
- Example: scattering in an unstructured annulus (2026-10-24)
- Not done yet
- Hermite-Bezier spaces (2026-10-26)
- Spline AFW stars (`SplineSupportStars`, 2026-11-13, spline de Rham P3)

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18

## Post-smoothing of a non-symmetric operator (2026-11-22)

The post-smoothing sweep reverses the colours with the SAME local solves.
14c472300 (2026-10-31) also transposed them (`A_ii^-T`) while keeping the
residual of `A`: identical for a symmetric `A` (`A_ii^-T = A_ii^-1`), but for a
non-symmetric one it is no smoother of `A`. The FAS cavity (Vanka star,
nonlinear) diverged at Re = 300 (nan in 4 cycles, 11 cycles at 0.35 before),
the Newton-Krylov cavity stalled at Re 200-400 (FGMRES at its cap); found by
bisection. The transposed backward sweep stays where it belongs: `M^-T`
(applied with `A^T`) and the CG `symmetric` operator.

## The interior rule counted the whole table per star (2026-11-26)

`dofs_of_cells(..., "interior")` recomputed how many cells hold each DOF over
the WHOLE table for every star (a `np.unique` of all `(cell, dof)` pairs): a
set-up quadratic in the cells. Linear MHD at `k = 1`, JET 12 x 128 (1885 cells,
1952 stars, 45 504 DOFs): 31 s of the 37 s of `VertexStars`; the wall (3278
cells) about 95 s of 122. The callers with many cell sets now compute
`cells_per_dof(table)` once: 37 -> 6 s. Of the 6 s, `coo_operator` summed the
duplicates of an 11M-entry COO twice (a sort, 2 s each): it goes through the
CSR (a flag check when canonical), once per `schwarz_inverse`.
`MatrixLevel` did the same sort (`coo_matrix(csr).sum_duplicates()`, a CSR's COO is
not flagged canonical): 7 s of the 18.6 s of the mode multigrid's set-up at
123 136 DOFs (circular, `k = 1`, r32, three levels). Both go through
`transfer.sparse.canonical_coo`.

## The mode multigrid on JET: p-steps and a sparse coarse LU (2026-11-26)

On a mesh with no coarser level (JET 12 x 128 at refinement 1) the linear MHD caller puts the degrees `0..k-1`
of the coarsest mesh below it (`(n, 1)` tables, reference-frame vector transfers): the coarsest level is
then the `k = 0` velocity, 11 682 (separatrix) to 19 868 (wall) unknowns: a dense LU 1.1 to 3.2 GB per
mode. `MG(coarse="sparse")` factors the coarsest CSR by SuperLU (host callback, JAX only, no refresh). Test:
the same cycle as `coarse="lu"` to 1e-10. Separatrix, modes 0 and 1: 14 / 14 then 14 / 13 iterations
(one-level stars 23 / 22), a step of both modes 1.52 s, footprint peak 2.6 GB.

## Next step: local residuals for a non-symmetric operator (not done, 2026-11-26)

`symmetric_rows` refuses an operator that is not symmetric to 1e-13, and the sweep then reads a full residual
per colour (11 products per application of a symmetric sweep on 6 colours). Linear MHD gets around it by
building its preconditioners on `(A + A^T) / 2` (`transfer.sparse.symmetric_part`, the same iterations at a
skew of 1e-6 to 1e-8). A genuinely non-symmetric operator (equilibrium flows, Hall) needs the general path:
`patch_rows` from the rows of `A` for the forward and backward sweeps of `M^-1`, and from the rows of `A^T`
(the columns of `A`) only where `M^-T` is applied (the adjoint sweep), `symmetric_rows` becoming "the CSR and,
when not symmetric, its transpose". Cost: a second rows table only for adjoint solves.
