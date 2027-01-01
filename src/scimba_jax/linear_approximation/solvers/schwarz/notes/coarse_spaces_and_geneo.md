# solvers/schwarz: Coarse spaces: AFW, GenEO, Nicolaides, GDSW

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Coarse space (`coarse.py`, 2026-10-23)
- `GeometricCoarse(coarse_space)`: `Z = P` from the multigrid transfers
  (`transfer_between_spaces`: nested Cartesian, nested tables, splines,
  vector elements), `E = P^T A P` by `vmap` over the coarse unit vectors
  (the Galerkin product, Dirichlet rows included), dense LU. Small by design.
- `coarse_mode`: `"additive"` (`Q + M_1^-1`) or `"hybrid"` (`Q + (I - Q A)
  M_1^-1 (I - A Q)`, the default), with their transposes. Read by `build`
  only: as a multigrid smoother the coarse levels are the multigrid's, and
  `solve` stays one-level.
- Measured (Q1 Poisson, rough source, CG to 1e-8, overlap 1, one coarse cell
  per subdomain): 32^2 on 2^2 / 4^2 / 8^2 subdomains, one level 17, 22, 25,
  additive 17, 17, 17, hybrid 16, 16, 14 (two coarse cells per subdomain:
  15, 16, 16 and 14, 14, 12); 64^2 on 4^2 / 8^2 / 16^2, CG alone 118, one
  level 30, 36, 45, hybrid 19, 15, 13. Validation 1 of the plan.

## Arnold-Falk-Winther: vertex stars (`VertexStars`, 2026-10-23)
- One patch per mesh vertex, the cells around it (`cell_vertices`: corner
  nodes of an unstructured mesh, the vertex grid of a Cartesian one), DOFs
  by the interior rule: the faces (RT) touching the vertex.
- The constrained DOFs are dropped (`constrained="drop"`, default) and solved
  as exact singletons (weight 1: their rows are the identity). A boundary
  face has one cell, so the interior rule put it in the stars of all four
  vertices of that cell (multiplicity 4 against 2 for a free face); the
  space of the theory has them eliminated. `constrained_dofs` reads them
  through `level_from_scheme(...).constrained` (a property: called, it
  raised a `TypeError` an `except` hid, and nothing was dropped).
- Validation 2 (RT0 on 8 x 8, two Galerkin levels, V(2, 2), `(u, v) + gamma
  (div u, div v)`, `HdivWeakForm(gamma=...)` added): gamma = 1 / 1e4,
  point Jacobi 0.881 / 0.886, Hiptmair 0.310 / 0.311, stars additive
  `omega = 0.3` 0.240 / 0.242 (0.252 at 16 x 16), stars multiplicative with
  coupling colours 0.007 / 0.009 (0.018 at 16 x 16). Uniform in gamma.
  (2026-10-31: with the symmetric cycle, post-sweep reversed and
  transposed, the multiplicative rate is 0.041 / 0.042 at 8 x 8, still
  uniform in gamma; solvers NOTES, "Symmetric V-cycle".)
- Additive `omega`: `lambda_max(M^-1 A)` is the number of stars a star
  overlaps (about 5 on quads, measured 3.9), not the multiplicity 2:
  `omega = 0.5` leaves the top modes undamped (0.65), 0.3 is the measured
  best of 0.2 / 0.25 / 0.3.

## GenEO (`GenEOCoarse`, 2026-10-23)
- Per subdomain `A_i^N v = lambda D_i A_i D_i v` (Neumann from
  `local_problems`, Dirichlet from the extraction, `D_i` the multiplicity
  partition), on the free slots: padding and constrained slots get
  `lambda = 1e12` (never chosen; a chosen padding slot would give a zero
  column and a singular `E`). Traceable: `B = L L^T` and `eigh(L^-1 A
  L^-T)`, there is no generalized `eigh` to trace. `nev` is static; `tau`
  zeroes the columns above it and puts a 1 on their diagonal of `E`.
- Spectrum at contrast 1e6 (`state.eigenvalues`): 1, 6 or 8 near-zero
  eigenvalues per subdomain (one per channel piece, the constant of a
  floating one), then a gap to 0.4 - 0.8. Small negative values (-3e-4)
  appear: the Cholesky of `D A D` at contrast 1e6.
- Validation 3 (the channel bench, CG iterations, contrast 1 / 1e2 / 1e4 /
  1e6): geometric 16 / 25 / 28 / 28; GenEO nev = 2: 15 / 22 / 32 / 41,
  nev = 4: 13 / 21 / 29 / 38 (too few: below the channel count), nev = 8:
  12 / 15 / 17 / 20, nev = 10: 12 / 15 / 15 / 17, nev = 12 with tau = 0.5:
  18 / 18 / 18 / 21. Robust once nev covers the gap.
- Dense: `Z` is `(n_dofs, n_sub * nev)` and `E` dense; fine for the tens of
  subdomains of a sequential run, not for a distributed one.

## GenEO on patch blocks; H_k-GenEO (2026-10-24)
- `GenEOCoarse` stores `Z` by subdomain blocks (`_block_state`, the form
  Nicolaides and GDSW introduced) and gets `E` by the sparse product. When
  the pencils are concrete (`freeze`) they are solved in numpy, the `nev`
  smallest pairs only (`scipy.linalg.eigh(..., subset_by_index)`), in
  threads; traced, the Cholesky transform as before. The eigenvalues
  diagnostic goes to the device (a numpy array in the treedef recompiled
  the solve for every new set of values). Rough Poisson 256^2, 16 x 16,
  nev = 4: freeze 5.6 -> 2.1 s, one application 26.9 -> 5.4 ms (the dense
  `Z` was 66k x 1024), warm solve 0.98 -> 0.05 s, 15 iterations either
  way. Channel example: set-up 1.7 -> 0.56 s at contrast 1, solve 8.5 ->
  4.7 ms (the geometric one's).
- `HGenEOCoarse(patches, left, right, nev, tau)` (Dolean, Fry, Graham,
  Langer 2024): `(a - k^2 m)^N v = lambda D (a + k^2 m)^N D v`, both read
  from schemes without boundary terms (`left`, `right`), their symmetric
  parts (a boundary impedance is skew in real form), the pencil flipped if
  `right` is negative. Real eigenvalues, in pairs in real form.
- Measured with ORAS (impedance, complex inverses), FGMRES(30) to 1e-8,
  Helmholtz of the example: k = 20, 4 x 4: one level 34; H-GenEO keeping
  only the negative eigenvalues (8 per subdomain) 108 (worse); tau = 0.5:
  43; tau = 1.0 with 48 vectors per subdomain (768 coarse vectors for 3 362
  DOFs): 27; a wave-resolving geometric coarse grid 20 x 20: 22. k = 40,
  8 x 8: one level 79, H-GenEO 48 per subdomain 75, geometric n/2 29, n/4
  47. With Dirichlet AS it is worse still (360 one level, > 1000 hybrid).
  The paper analyses additive Schwarz with Dirichlet local solves, two
  nested decompositions and a coarse space growing with k; with ORAS the
  wave-resolving geometric space is the better lever at these sizes. Kept
  as an option; not used by the example.

## Algebraic coarse spaces: Nicolaides, GDSW (`coarse.py`, 2026-10-24)
- `NicolaidesCoarse(patches)`: `Z[:, i] = D_i R_i^T 1`, `D_i` the
  multiplicity partition of the rule's patches (the preconditioner's own:
  grown, closure DOFs), the constrained DOFs zero. One column per
  (subdomain, component); `dof_components` reads `flat % width` per space
  (the layout of `_space_cell_dofs`). `Z` depends on the decomposition only.
- `GDSWCoarse(patches)`: on the seeds (the non-overlapping split; the
  overlap of the rule does not enter). Interface: the free DOFs held by the
  cells of two seeds or more. Classes: one seed set, split into parts
  connected through the cells (scipy `connected_components`), so two
  subdomains touching along two separate pieces give two classes. Per class
  and component the indicator on the interface, extended by `Z_I = -A_II^-1
  A_IG Z_G`: per seed its closure block (`dense_blocks_from_coo`, else
  probed), the rows outside the interior replaced by identity rows, and one
  batched solve with the seed's columns as right-hand sides
  (`numpy_solve`, threads from 64 wide) gives the extension and keeps
  `Z_G`. Exact for an element-assembled continuous space (an interior DOF
  couples only inside its seed's closure); a DG space has no shared DOF and
  is refused.
- `reduced=True` (RGDSW, option 1 of Dohrmann and Widlund): coarse nodes are
  the classes whose seed set no ADJACENT class (sharing a cell) strictly
  contains, taken by decreasing set size; any other class gets `1 / n` from
  each of its `n` adjacent nodes of larger sets, or becomes a node if it has
  none. On boxes: the cross points, `1 / 2` on an edge between two of them,
  1 on an edge running to the Dirichlet boundary. Adjacency rather than
  inclusion alone keeps far nodes out on unstructured partitions.
- `Z` by patch blocks (`CoarseState(blocks=(idx, cols, values))`, `Z = sum_b
  R_b^T Z_b C_b`, a dense `(width, k)` block per patch; for GDSW the seed's
  extensions, an interface row weighted `1 / count` in each closure holding
  it so that the blocks sum to `Z`): one gather, one batched product and one
  scatter each way. As COO triplets (a scatter-add of about `8 n_dofs`
  entries) one hybrid application at 256^2 / 16 x 16 took 7.55 ms, 4.83 ms
  with the blocks (geometric 4.15, one level 2.64); warm solve 0.16 -> 0.10 s.
- `E = Z^T A Z`: concrete, with the operator's triplets (`freeze`), a scipy
  sparse product: 64 ms at 705 coarse DOFs against 419 ms (warm) for the
  jitted vmap over the coarse unit vectors (`_galerkin_columns`). Otherwise
  (built inside the solve, or no triplets) coloured probes: `E`'s pattern
  from those of `Z` and `A`, a distance-2 colouring of its columns (no row
  of `E` meets two columns of a colour), so `Z^T A Z 1_c` holds every column
  of colour `c` on its pattern: 68 probes for 161 GDSW columns on 8 x 8, a
  count set by the local structure. Built per solve at 256^2: GDSW warm 0.92
  -> 0.57 s (geometric 0.55, a vmap over its 289 coarse DOFs).
- Compilations of a set-up: one per coarse dimension (the LU of `E`).
  `scimba.xp.asarray` of a numpy array compiles a small program per shape
  and dtype on JAX 0.11 (`jit(stage)`, 3 to 4 ms each); `scimba.device_put`
  compiles nothing (0.05 ms): the blocks and `E` go through it. The
  framework's `_device` and `_data` still use `xp.asarray`.
- Caches: `_ALGEBRAIC` (GDSW topology, by the bytes of the cell table, the
  seeds, the constrained DOFs and the components; the closure table outlives
  the set-up, so `coo_lookup` finds its cache) and `_PROBES` (colourings, by
  the bytes of the patterns). Equal by value (rule, `reduced`): a second
  identical object compiles nothing, frozen or built (compile log).
- Validation 1 (Q1 Poisson, rough source, CG to 1e-8, AS overlap 1, hybrid):
  32^2 on 2^2 / 4^2 / 8^2: one level 17 / 22 / 25, geometric 16 / 16 / 14,
  Nicolaides 17 / 20 / 16, GDSW 16 / 16 / 14, RGDSW 17 / 18 / 15, GenEO
  (nev = 4) 13 / 13 / 11; coarse dimensions on 8^2: 81, 64, 161, 49, 256.
  64^2 on 4^2 / 8^2 / 16^2: one level 30 / 36 / 45, geometric 19 / 15 / 13,
  Nicolaides 27 / 22 / 15, GDSW 20 / 16 / 14, RGDSW 23 / 19 / 15, GenEO 16 /
  13 / 11. 256^2 on 16^2: 95, 17, 31, 19, 25, 15. Same counts under torch.
- Cost at 256^2 / 16 x 16 (CPU, freeze warm, one hybrid application, warm
  solve): one level 0.20 s, 2.64 ms, 0.30 s; geometric 0.35 s, 4.15 ms, 0.08
  s; Nicolaides 0.30 s, 4.09 ms, 0.14 s; GDSW 0.30 s, 4.83 ms, 0.10 s; RGDSW
  0.29 s, 4.16 ms, 0.11 s; GenEO nev = 4 5.6 s, 26.9 ms, 0.98 s (its dense
  `Z`, 66k x 1024). Built per solve (warm): geometric 0.55 s, Nicolaides
  0.49, GDSW 0.57, RGDSW 0.55.
- High contrast, the channel bench (contrast 1 / 1e2 / 1e4 / 1e6): one level
  22 / 36 / 43 / 48, geometric 16 / 25 / 28 / 28, Nicolaides 20 / 25 / 26 /
  26, GDSW 16 / 16 / 16 / 17, RGDSW 18 / 23 / 24 / 24, GenEO (nev = 12, tau
  = 0.5) 18 / 18 / 18 / 21. GDSW is robust there because every edge is
  crossed by one channel at most: the edge function, extended with the
  operator, follows it. RGDSW averages the edges from the vertices and loses
  part of it.
- Two channels through one edge (`test_schwarz_coarse_spaces.py::
  _paired_channels_scheme`: two separated channels in each of the two middle
  rows of subdomains): one level 22 / 39 / 58 / 73, geometric 16 / 29 / 52 /
  67, Nicolaides 20 / 34 / 56 / 74, GDSW 16 / 27 / 38 / 47, RGDSW 18 / 28 /
  46 / 61, GenEO 18 / 18 / 19 / 22. Two channels in every row: one level 94
  at 1e6, geometric 107 and Nicolaides 110 (worse than one level), GDSW 57,
  RGDSW 95, GenEO 24. Trap: the band of `_channels` covers a cell and half of
  each neighbour (the quadrature points), so channels three cells apart touch
  the same node row and act as one (GDSW stayed at 16); four apart leave a
  fully low cell row between them.
- Unstructured (O-grid disk, 1280 Q1 cells, coordinate bisection, frozen),
  4 / 8 / 16 parts: one level 10 / 17 / 22, Nicolaides 11 / 17 / 21, GDSW 11
  / 16 / 17, RGDSW 11 / 16 / 18; on 5 and 8 parts the interface functions sum
  to one and `A Z = 0` inside to 1e-15. Built per solve the bisection fails
  (`Subdomains.seeds` reads the traced mesh nodes, `_cell_centres`), for the
  one-level Schwarz too.
- 3D (Q1 boxes, checked by script, not in the tests): 8^3 on 2^3, 19 classes
  (12 faces, 6 edges, 1 vertex), RGDSW 1; 12^3 on 3^3, 98 (54 + 36 + 8),
  RGDSW 8; interface sums one, `A Z = 0` inside to 1e-16. The counts there
  (one level 17 / 19, GDSW 16 / 19) are too small to tell anything.

## Local Neumann problems on conforming containers: GenEO (2026-10-30)

- `neumann.cell_blocks` on a conforming container (`_container_cell_blocks`):
  each cell's element matrix in the global numbering, `X_c^T A_c X_c`, `X_c`
  the cell's rows of `E_p` placed in the stacked cell table of `Subdomains`
  (padding slots, repeats of the row's first DOF, carry zeros). Through a
  permutation it is the element matrix; through a weighted `E` it spreads
  over the interface DOFs. GenEO's left sides follow; the patches'
  `Subdomains(overlap=0)` Neumann matrices sum to the operator on the free
  DOFs (1e-16, HB and B-splines, C^1 annulus). GenEO on the C^1 annulus,
  sectors as subdomains, overlap 1, nev = 4: 11 iterations (one level 11,
  GDSW 11; four subdomains leave a coarse space little to do), the direct
  solution to 2e-11.
- Before this a container had no local Neumann problems at all (the
  permutation case included: `local_problems` read `scheme.variables.mesh`).
- ORAS (`transmission=p`) on a container was refused: the Robin mass of a
  cut face is assembled on one mesh (`_face_mass`), and a subdomain's cut
  faces lie on several patches. Implemented 2026-10-31 (below).

## GDSW extensions by banded solves (2026-11-12)
- Same campaign: GDSW / RGDSW 64 parts worked at refine 1 / 2 but the refine 3 run was killed at
  7.6 GB right after compiling the solve (one level alone: 4.4 GB); at refine 2, 16 parts took
  4.4 GB against 2.3 GB for 64. The preconditioner is built inside the solve (operator values
  traced), where the GDSW set-up formed every seed's dense closure block (64 x 2049^2 at refine
  3), a second copy with identity rows, and one batched dense solve, all in one XLA program; and
  the coarse probes of `E` all at once. XLA temporary memory of the coarse set-up at refine 3:
  1967 MB, 1758 of them the extensions.
- Now (`coarse._harmonic_extension`, `local.banded_entry_plan` / `banded_entry_solve`): with
  triplets, the entries of each seed's closure (`coo_lookup`), the symmetric system
  `[[A_II, 0], [0, I]] X = [-A_IG Z_G, Z_G]` in reverse Cuthill-McKee order, block tridiagonal
  with the largest half-bandwidth `m` as block size (refine 3: m = 192, n_b = 11, 3 n_b m^2 =
  28 % of w^2), equilibrated, factored by one `scan`, the seeds by `lax.map` batches of about
  `BANDED_ENTRY_BYTES` (256 MB). One code for concrete (one jit) and traced values; structure
  cached with the topology per operator pattern. The probes of `E` go by `lax.map` batches of
  `PROBE_BYTES` (128 MB of fine vectors). Without triplets the old probed dense path remains.
- Equal to the dense path to 1e-15 (Q1 / Q2, GDSW / RGDSW, concrete / traced / one seed per
  batch). XLA temp at refine 3: coarse 1967 -> 196 MB (extensions 1758 -> 157), whole two-level
  build 5077 -> 3295 MB.
- Campaign before -> after (ITER Q2 C0, CG 1e-10, true right-hand side, cold solve including
  compile and set-up, peak = phys_footprint of the process tree; after = both fixes):

  | refine (DOFs) | preconditioner | its | solve s | peak MB |
  |---|---|---|---|---|
  | 1 (13k) | one level | 54 -> 29 | 2.0 -> 1.5 | 621 -> 559 |
  | 1 | GDSW 64 | 20 -> 15 | 2.2 -> 2.2 | 725 -> 361 |
  | 1 | RGDSW 64 | - -> 17 | - -> 2.2 | - -> 671 |
  | 2 (52k) | one level | 165 -> 64 | 12.6 -> 7.9 | 2024 -> 1818 |
  | 2 | GDSW 64 | 39 -> 30 | 7.5 -> 6.8 | 2311 -> 2346 |
  | 2 | RGDSW 64 | 44 -> 32 | 7.5 -> 9.4 | 2250 -> 1996 |
  | 2 | GDSW 16 | 61 -> 43 | 10.7 -> 8.0 | 4409 -> 2495 |
  | 2 | GDSW 256 | 28 -> 24 | 7.0 -> 7.9 | 2231 -> 2003 |
  | 3 (118k) | one level | 5000 (1.35e-6) -> 85 | 544 -> 28.2 | 4423 -> 4604 |
  | 3 | GDSW 64 | killed 7.7 GB -> 33 | - -> 15.6 | 7723 -> 4305 |
  | 3 | RGDSW 64 | killed 7.6 GB -> 36 | - -> 16.9 | 7637 -> 4334 |

  Short runs are sampled every 0.4 s (refine 1 peaks +-200 MB). What remains at refine 3 is the
  one-level part built inside the solve (XLA temp 3.7 GB: the strips' dense inverses, traced
  blocks keep the dense path); freezing the Schwarz outside the solve uses the banded/sparse
  host path (refine 3, one level and GDSW 64 frozen in one script with their CG runs: 2.2 GB
  peak).
