# linear_approximation/solvers: Smoothers on HB, tensor, container, weighted-E spaces; Schwarz scalings

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Multigrid and smoothers on Hermite-Bezier spaces (2026-10-26)

- The cycle is the repo's (`MG`, `build_hierarchy_structured`, Galerkin
  coarse levels through `HermiteBezierTransfer.local_prolongation`); nothing
  HB-specific in `multigrid.py`.
- Point Jacobi on HB: the `h^p` scaling of the basis does not matter to it
  (Jacobi, Chebyshev and Jacobi-preconditioned CG are invariant under a
  diagonal rescaling of the DOFs); plain CG is not, and does not reach 1e-8
  in `n_dofs` iterations. 2D bicubic, V(2,2), damped Jacobi 2/3, MG-CG to
  1e-8: 13 / 17 / 19 / 20 iterations on 2 to 5 levels (coarse 2^2);
  asymptotic V-cycle contraction 0.52 / 0.49 / 0.47 (Chebyshev 0.39, omega
  0.8 0.42): bounded in h, but far from Q1's 0.05. In 3D it is poor: 51
  (Chebyshev, 3 levels, 8^3) to 57 (4 levels, 16^3), and 20 with a degree-4
  Chebyshev fitted down to `0.03 lambda_max`: some oscillatory error lives
  at small eigenvalues of `D^-1 A`.
- `vertex_patches` (one block per vertex, its `(n+1)^dim` DOFs) is exactly
  point Jacobi on a uniform mesh: measured the same counts and rates to
  three digits. By symmetry the value and derivative DOFs of an interior
  vertex do not couple (`H^1` is odd about its vertex), so the vertex block
  is diagonal. Kept as a rule (non-uniform meshes, boundary vertices, the
  Schwarz framework), not as a remedy.
- `cell_closure_patches` (one block per cell, its own DOFs, multiplicative
  Schwarz sweep) is the smoother that works: 3D tricubic V(1,1), MG-CG to
  1e-8, 9 / 10 / 9 iterations on 2 / 3 / 4 levels (4^3 to 16^3 cells). Face
  patches (two cells) give 3 iterations at 2.5x the setup (7.0 s against
  2.8 s at 8^3); the additive variants diverge at omega 0.3 (overlap 2^dim
  per DOF). In 2D the wider `cell_patches` (a cell and its face
  neighbours) gives 1 to 2 iterations.
- Measured 3D Poisson (CPU, 2 threads; setup = hierarchy + smoother + first
  product; MG-CG to 1e-8, warm), JAX:

      space (cells, levels)      DOFs   smoother  setup  product  solve  its
      HB n=1 (8^3, 3)            5832   Cheb      2.1 s  0.30 ms  0.13 s  51
      HB n=1 (8^3, 3)            5832   cell      2.8 s  0.33 ms  0.08 s  10
      HB tensor (8^3, 3)         5832   Cheb      3.5 s  0.73 ms  0.14 s  51
      Q3 (6^3, 2)                6859   Cheb      1.3 s  0.11 ms  0.01 s  10
      Q3 (6^3, 2)                6859   cell      1.5 s  0.11 ms  0.02 s   6
      B-spline p3 C2 (16^3, 3)   6859   Cheb      3.4 s  3.50 ms  1.39 s  78
      B-spline p3 C2 (16^3, 3)   6859   cell     25.3 s  3.51 ms  0.94 s   2
      HB n=1 (16^3, 4)          39304   Cheb      4.5 s  3.51 ms  1.49 s  57
      HB n=1 (16^3, 4)          39304   cell      7.1 s  3.46 ms  0.70 s   9
      HB tensor (16^3, 4)       39304   cell     42.4 s  2.46 ms  0.37 s   9
      Q3 (12^3, 3)              50653   Cheb      2.5 s  1.52 ms  0.09 s  11
      Q3 (12^3, 3)              50653   cell      4.1 s  1.51 ms  0.18 s   6

  The product is the stored-block one except for the tensor space (JVP of
  the factorised rows). Per DOF a C^n space stores more: one vertex (8 DOFs
  in 3D) per 64 x 64 cell block, against 27 for Q3; the maximal-continuity
  B-spline is the extreme case, one DOF per 64 x 64 cell block, which is why
  its product costs at 6859 DOFs what HB's costs at 39 304 (same 4096 blocks)
  and its smoothers are slow to set up. The tensor space's setup is the
  smoother's coloured probing of a matrix-free operator (no stored blocks).
  Torch, 5832 / 6859 DOFs, cell smoother: eager HB 0.83 s / 0.77 ms / 0.25 s,
  HB tensor 16.7 s / 24.8 ms / 7.3 s, Q3 0.50 s / 0.35 ms / 0.06 s, B-spline
  26.2 s / 5.9 ms / 1.8 s; `SCIMBA_TORCH_COMPILE=on` HB 8.4 s / 0.70 ms /
  0.27 s, HB tensor 16.9 s / 25.6 ms / 7.4 s, Q3 9.7 s / 0.38 ms / 0.06 s,
  B-spline 29.4 s / 6.2 ms / 1.9 to 6.3 s (two warm runs). The factorised
  tensor rows are 30x slower under torch than under JAX (not investigated).
  Since 2026-10-31 the tensor space is sum-factorised like the plain one
  (fem NOTES, "A product of one tensor family"): the 30x was the eager
  functorch pullbacks of its element matrices (2.3 s per relinearisation
  on torch at 8^3, 0.03 s now). The 42.4 s set-up of the cell smoother on
  the tensor space at 16^3 (probing a matrix-free operator) is 8.6 s now
  (mostly compilation: the blocks are read off the factorised operator),
  and the default smoother there is the global fast diagonalisation: 3
  MG-CG iterations, 0.05 s solve, 7.7 s set-up (39304 DOFs, 4 levels).


## Smooth tensor spaces: the global fast-diagonalisation smoother (2026-10-27)

- The previous default of smooth spaces (`cell_patch_chebyshev`: Chebyshev
  over the additive strided cell-closure Schwarz, fast-diagonalisation patch
  solves) is bounded in `h` and flat in the degree in 2D, but grows with the
  degree in 3D. Measured (Poisson, MG-CG V(2,2) to 1e-8, random right-hand
  side, CPU 2 threads, JAX), maximal-smoothness B-splines of degree p:

  | case | p = 2 | p = 3 | p = 4 | p = 5 |
  |---|---|---|---|---|
  | 2D box 16^2 .. 64^2 | 11 | 11 | 11 | 11 |
  | 3D box 8^3 | 11 | 14 | 19 | 24 |
  | 3D box 16^3 / 32^3 | 11 / 11 | 15 / 15 | 20 | 24 |
  | 3D shell 8^3 / 16^3 | | 14 / 14 | | 25 |

  and the mapped quintic shell at 16^3 took 15.7 GB, 17.5 s of MG setup and
  1.45 s per solve.
- Diagnosis, dense two-level pairs: the lower end of `lambda(M^-1 A)` on the
  `A`-orthogonal complement of the coarse space, over `lambda_max` (what a
  Chebyshev must reach): 0.056 at p = 5 in 2D, 0.19 / 0.028 / 0.012 at p =
  2 / 3 / 5 in 3D. The worst mode is spread over the domain, not a boundary
  outlier. The loss is a power of the dimension (a stable splitting into
  cell-closure spaces through the B-spline coefficients pays the basis'
  conditioning once per axis). Tried without a real gain (bs5 3D 8^3): every
  stride 1 to 4 (21 / 23 / 24 / 20; 6 gives 65), lower fractions 0.02 / 0.1
  (22 / 26), degree 3 / 4 (17 / 14, twice the products), boxes of 2^3 to
  4^3 cells as patches with dense inverses (25 / 20 / 19 / 14, setup and
  memory growing to 3.8 GB); the multiplicative sweep diverges over the
  overlap colours from p = 5 and needs `(2p+1)^d / s^d` colours over the
  coupling ones (64 at p = 5, s = 3).
- What works is the global fast diagonalisation (Lynch, Rice and Thomas;
  Sangalli and Tani 2016 for IGA): the level's operator modelled by the
  Kronecker sum `c_0 (x)_a M_a + sum_a c_a M_0 (x) .. K_a .. (x) M_{d-1}`
  of its 1D mass and stiffness, inverted on the whole grid (galerkin/fem
  NOTES, "Separable models"). On boxes with a constant diagonal coefficient
  it IS the operator (every Kronecker Galerkin level too): the smoother is
  an exact solve and MG-CG takes 2 iterations whatever `h` and `p`. Elsewhere
  `c` is the mean of the tangent's diagonal (a `"points"` level) or a
  least-squares fit of the dense element matrices (a Galerkin level of a
  `"points"` operator), with the diagonal scaling `S K^-1 S`, `S^2 =
  diag(K) / diag(A)` (Montardini, Sangalli and Tani): the spectrum of
  `M^-1 A` is then bounded by the variation of the coefficient and of the
  geometry, not by `h` or `p` (measured `[0.73, 1.45]` on the bs3 quarter
  annulus at 16^2). The Chebyshev over it smooths, the coarse levels take
  what the model misses at low frequency.
- `FastDiagonalisationSmoother` is the inner preconditioner of a
  `ChebyshevSmoother` (`fast_diagonalisation_chebyshev`, the default of
  smooth spaces through `default_smoother`). A level without a separable
  model (a container, a vector field, a second-order form, Dirichlet on part
  of a side, an indefinite or complex form, a traced setup) takes the
  fallback, the additive strided cell-closure Schwarz of before; the
  Chebyshev interval is chosen per level by the inner smoother
  (`chebyshev_fraction`, `lower_fraction=None`): 0.5 over the fast
  diagonalisation, 0.05 over the Schwarz. Measured over the fast
  diagonalisation (bs5 shell 8^3, rediscretised levels, without scaling):
  0.02 / 0.1 / 0.3 / 0.5 / 0.7 give 18 / 8 / 5 / 4 / 4; with scaling and a
  variable coefficient 0.3 / 0.5 / 0.7 give 4 / 3 / 3.
- Measured with the new default (same bench; `old -> new` iterations, warm
  solve in seconds; the old default is `cell_patch_chebyshev`):

  | case (cells, levels) | p = 2 | p = 3 | p = 4 | p = 5 |
  |---|---|---|---|---|
  | 2D box 16^2 / 32^2 / 64^2 (3 / 4 / 5) | 11 -> 2 | 11 -> 2 | 11 -> 2 | 11 -> 2 |
  | 3D box 8^3 (3) | 11 -> 2 | 14 -> 2 | 19 -> 2 | 24 -> 2 |
  | 3D box 16^3 (4, p >= 4: 3) | 11 -> 2 | 15 -> 2 | 20 -> 2 (0.101 -> 0.003 s) | 24 -> 2 (0.084 -> 0.004 s) |
  | 3D box 32^3 (4) | 11 -> 2 (0.278 -> 0.008 s) | 15 -> 2 (0.142 -> 0.011 s) | | |
  | 2D sector 16^2 / 32^2 / 64^2, new | 3 / 4 / 5 | 3 / 4 / 5 | 4 / 4 / 5 | 4 / 4 / 5 |
  | 2D sector 32^2, old | 11 | 11 | 11 | 11 |
  | 3D shell 8^3 / 16^3 (3), new | 3 / 3 | 3 / 4 | 3 / 4 | 3 / 4 |
  | 3D shell 8^3 / 16^3, old | | 14 / 14 | | 25 / 24 |
  | 3D box, diffusion 1 to 10, 8^3 / 16^3 | | 14 -> 3 / 3 | | 24 -> 3 / 3 |

  The sector is 5 at 128^2 too, and 5 on two levels at 64^2: a function of
  the geometry, saturating. bs3 at 64^3 (300 763 DOFs): 14 -> 2, 0.94 ->
  0.049 s. The quintic shell at 16^3: 1.45 -> 0.23 s, MG setup 17.5 -> 4.1
  s, peak memory 15.7 -> 7.4 GB (the rest is the Galerkin hierarchy of a
  `"points"` operator, `MaterialisingProjector`: fine element matrices and
  the cell prolongations). Hermite-Bezier: 2D box n = 1 / 2 at 32^2 15 -> 2
  / 21 -> 3 (64^2: 2); 3D box n = 1 at 16^3 17 -> 2 (0.119 -> 0.010 s), n =
  2 at 8^3 41 -> 3; parametric frame on the sector n = 1 32^2 / 64^2 15 -> 5
  / 6, n = 2 32^2 7, the shell n = 1 8^3 4. MG setup: 1.0-2.0 s on boxes
  against 0.9-1.3 (one compiled call per level shape), 1.3-4.1 s mapped
  against 0.9-17.5.
- Torch (eager, same bench, old -> new): bs3 box 16^3 15 -> 2 iterations,
  0.251 -> 0.027 s; bs5 box 8^3 24 -> 2, 0.309 -> 0.020 s; bs5 sector 32^2
  (dense fitted levels: torch keeps the fast engine's element matrices on
  mapped cells) 11 -> 4, 0.105 -> 0.039 s; HB n = 1 box 8^3 16 -> 2, 0.212
  -> 0.023 s. MG setup within 0.5 s. The tests pass eager and with
  `SCIMBA_TORCH_COMPILE=on`.
- Lagrange spaces, the fast diagonalisation against the Jacobi Chebyshev
  (iterations, solve): Q1 2D 128^2 2 / 0.005 s against 5 / 0.003 s (Jacobi
  is cheaper: the `N^{3/2}` contractions against a 9-point product), Q1 3D
  32^3 2 / 0.007 against 5 / 0.008, Q2 2D 64^2 2 / 0.005 against 6 / 0.005,
  Q2 3D 16^3 2 / 0.008 against 5 / 0.012, Q3 3D 12^3 2 / 0.012 against 8 /
  0.032, Q3 sector 64^2 5 / 0.029 against 20 / 0.038, Q2 shell 16^3 4 /
  0.022 against 15 / 0.048. Hence the default from degree 2 on a factorised
  scalar plan (`_scalar_tensor_plan`), Jacobi on the levels without a model
  and for Q1, as before elsewhere (vector fields, DG, unstructured meshes).
- Containers (2D, 4 patches of three orientations, HB): `high_continuity`
  did not look into the patches, so a container took the Jacobi Chebyshev:
  n = 2 needed 89 iterations at 8^2 per patch. A container has no global
  tensor grid, so its levels take the fallback: n = 2 10 / 10 / 10 at 8^2 /
  16^2 / 32^2 per patch (0.008 / 0.029 / 0.101 s). At n = 1 Jacobi is the
  better one (8 / 7 / 6 against 9 / 9 / 9 for the cell closures, and
  cheaper): a C^1 container keeps it (`_c1_container`).
- Cost: setup one generalised eigenproblem of size `N_a` per axis and level
  (milliseconds; the fit on a dense level one contraction of its element
  matrices); an application `2 d` dense contractions of the tensor grid
  with `N_a x N_a` eigenvectors, `O(d N^{1 + 1/d})`, and memory `sum_a N_a^2`.
  At 64^3 cubic cells (300 763 DOFs) a solve is 0.049 s against 0.94 s.
- On its own as a preconditioner (`FastDiagonalisationSmoother().setup(...)
  .apply`, the Sangalli-Tani method): exact on a Kronecker box (1
  iteration), 11 on the quintic shell 8^3 (14 without the scaling), 8 on the
  variable coefficient (30 without). The multigrid around it takes 3 and 3,
  at about the same number of fine products: the multigrid is kept as the
  default for its robustness to the coefficient (its coarse levels take the
  low frequencies the model misses).
- Not done, and the limits: (per-patch fast diagonalisation on a
  container: done 2026-10-30, next section); a vector field (componentwise models: the coupling of elasticity is not a
  Kronecker sum) and a second-order form (the biharmonic `K2 (x) M + 2 K1 (x)
  K1 + M (x) K2` has no common eigenbasis) take the fallback; a traced setup
  (`MG.relinearise` in a jit) too, as for the Chebyshev bounds; the
  `O(N^{1/d})` factor of the contractions over a matrix-free product shows on
  Q1 in 2D (above) and would on very fine 3D grids on a CPU.
- Not done: p-multigrid (the transfers in `h` are exact and the counts were
  already flat in `h`: the deficit was the smoother, which coarsening the
  degree does not change; the literature needs ILUT smoothers there, Tielen
  et al.); Hofreither-Takacs subspace-corrected mass smoothers (the fast
  diagonalisation inverts the stiffness itself where they approximate it by
  the mass, and needs the same tensor structure).

## Smoothers through a weighted extraction (2026-10-28, plan S6)

- A cell of a container holds every global DOF its local DOFs read through
  `E_p` (`preconditioners._patch_cell_dofs`: cell-node incidence times the
  pattern of `E_p`, rows padded with their first DOF). The colourings of the
  Jacobian, `coupling_edges`, `cell_closure_patches` and the Schwarz cell
  table read it; on a signed permutation it is the former table, same
  arrays. The diagonal of `E^T A E` comes from the triplets (galerkin fem
  NOTES). `vertex_patches` assumes the HB block numbering (vertex major) and
  is not meant for a weighted `E` (its numbering is the masters').
- Measured, C^1 Poisson on the annulus in four sectors, Dirichlet on both
  circles, MG-CG V(2,2) to 1e-8, random right-hand side, CPU (2 / 3 levels,
  coarse 2 cells per sector side):

  | space | Jacobi 2/3 | Chebyshev | cell-closure Chebyshev | multiplicative cell closures |
  |---|---|---|---|---|
  | parametric HB n = 1 (320 / 1152 DOFs) | 16 / 18 | - / 18 | - / 16 | - / 4 |
  | cubic B-splines C^2 per patch (140 / 396) | 22 / 23 | - / 25 | - / 12 | - / 2 |

  Simply supported plate (`Delta u Delta v`, B-splines, 3 levels to 8
  cells), Jacobi-Chebyshev MG-CG to 1e-12: 45 iterations, the direct
  solution to 1e-8. Timings are dominated by compilation at these sizes (3
  levels, HB: hierarchy 3.7 s, first MG-CG 6.6 s).

## Containers: fast diagonalisation per patch (2026-10-30)

- `patch_fast_diagonalisation.py`, reached through
  `FastDiagonalisationSmoother(patchwise="multiplicative", closure="strips")`
  (the defaults) when a level has no global tensor grid. The global DOFs
  split in two. Patch interiors: a global DOF read by one row of one `E_p`,
  that row with one entry (`+-1` or a frame weight `w`), not Dirichlet. On
  them `A = W A_p[L, L] W`, inverted by the patch's fast diagonalisation
  (its Kronecker model read off factorised blocks or fitted to the dense
  element matrices, held local DOFs decoupled, the diagonal scaling). The
  rest (interface strips, vertices, Dirichlet DOFs) goes to dense blocks,
  one per interface strip (DOFs read by the same set of patches; a vertex
  group joins every strip it touches; above 400 DOFs a strip is cut along a
  breadth-first order into chunks with one layer of overlap), the Dirichlet
  singletons in their own width class. Each part is damped by `1 /
  lambda_max(B_i A)` when that exceeds 1 (12 power iterations at setup),
  and the parts are combined as the symmetric product `B_int, B_Gamma,
  B_int` (two more operator products per application) under the
  Chebyshev, lower fraction 0.5 (`PATCH_FD_CHEBYSHEV_FRACTION`; 0.3 for
  the additive combination).
- Product patches (`E = E_section x F`): the factor axis is taken in the
  factor's global coordinates (`F^T M F`, `F^T K F` in the model), so the
  interior is the section's interior times every factor DOF and a periodic
  seam is solved with the patch. Needs a 3D tensor layout on the product
  patch (tensor B-splines on `tensor_mesh` patches, numbering `l_a n_F +
  l_b`, checked); a `TensorBasis` product (section x Fourier modes) has
  none and takes the fallback.
- Why these choices, measured (dense spectra, cubic B-splines on the C^1
  annulus in four sectors, 8 cells per side). The patch fast
  diagonalisation alone spans `[0.81, 1.31]` of its interior: not the
  limit. Additive closures by cell blocks overlap 16-fold (`lambda_max`
  10.7, MG 13 to 16 iterations, no better than the cell closures).
  Interior and interface as two exact blocks: additive `cond(BA)` 4.7
  (strong coupling of the two-layer interface strip to the interior),
  symmetric multiplicative 1.72; hence the product and the strips. The
  damping: on the polar disk the polar patch's model spans `[0.10, 3.2]`
  of its interior (the 1 / r anisotropy next to the pole) and three strips
  overlap at the pole (`lambda_max(B_Gamma A)` 4.4): undamped, the product
  is not positive and MG-CG diverged.
- Two traps met, fixed in `sum_factorisation._global_fd_data` (both
  smoothers): the held 1D indices were decoupled with eigenvalue `+1`,
  which a free eigenvalue of unit-cell tables (`lambda` spans `(pi /
  n)^2` to 40) can approach, and `eigh` then mixed held and free vectors:
  the inverse was indefinite on the free DOFs (`-9e3` eigenvalue at 16
  cells on the polar patch). Now `-1`, below the free spectrum. And the
  positivity check read the denominator, an eigenbasis array, through the
  held mask of the grid: the held modes are now set to 1 and every other
  denominator is checked. A fitted model is also kept positive (`c_0 >= 0`,
  `c_a >= 1e-3 max c`): the polar fit gives a negative mass term.
- A container with a patch without a model (no tensor layout, held DOFs
  that are not whole lines: physical-frame HB on rotated patches) takes the
  fallback: giving that patch to the closure was measured worse (16 / 21
  against 16 / 19 for the cell closures).
- Measured, Poisson MG-CG V(2,2) to 1e-8, random right-hand side, CPU 2
  threads, JAX, warm solve (cells per sector side, levels from 2 cells):

  | case (fine cells, levels) | DOFs | Jacobi-Chebyshev | cell closures | patchwise |
  |---|---|---|---|---|
  | annulus, cubic B-splines (8, 3) | 396 | 25 / 3.2 ms | 12 / 2.6 ms | 4 / 1.6 ms |
  | annulus, cubic B-splines (32, 5) | 4620 | 26 / 40 ms | 13 / 42 ms | 4 / 20 ms |
  | annulus, parametric HB n=1 (8, 3) | 1152 | 18 / 3.4 ms | 16 / 3.6 ms | 4 / 4.9 ms |
  | annulus, parametric HB n=1 (32, 5) | 16896 | 21 / 58 ms | 18 / 147 ms | 6 / 50 ms |
  | polar disk C^1, HB (8, 3) | 771 | 17 / 2.4 ms | 17 / 3.4 ms | 14 / 6.6 ms |
  | polar disk C^1, HB (32, 5) | 12290 | 57 / 94 ms | 81 / 203 ms | 41 / 261 ms |
  | section x periodic phi spline, 3D (4 x 8 phi, 2) | 1120 | | 13 / 86 ms | 4 / 27 ms |
  | same (8 x 16 phi, 3) | 6336 | | 14 / 559 ms | 4 / 112 ms |

  The additive combination: 5 / 5 (B-splines), 7 (HB at 32), 12 / 36
  (disk), 5 (3D, 2 levels). On the disk the counts grow with the levels
  whatever the smoother (the polar grid, S9); the patchwise one takes the
  fewest iterations and, at 32 cells, the longest solve. The HB annulus at 32 cells: one
  application of the product 0.97 ms against a matvec 0.33 ms (the
  closure 0.04 ms once its blocks are grouped by width: one table padded
  to the widest strip cost 2.0 ms). Setup (hierarchy excluded) 1 to 3 s
  in 2D, mostly compilation; the 3D case at 6336 DOFs peaked at 9.8 GB
  RSS, as the cell-closure run of the same hierarchy (9.1 GB). Profiled
  (2026-10-31, "Memory of a 3D hierarchy" in the fem NOTES): the hierarchy
  holds 0.34 GB of live arrays; the peak was the set-up of the cell
  closures (the container's triplets spread through the weighted rows
  before any sum, then a lookup table of every closure entry), now 4.1 GB
  RSS / 2.5 GB footprint for the whole MG count test.
- Polar disk: why the patchwise smoother loses time (2026-10-31). At 32
  cells (12290 DOFs) its parts are cheap (interior fast diagonalisation
  0.18 ms, the closure strips 0.04 ms, a matvec 0.20 ms: the strips around
  the pole are small, 1 x 3 and 2 x 129); the multiplicative product costs
  two interiors, one closure and two matvecs, so a V-cycle is 6.1 ms
  against 1.7 ms for Jacobi-Chebyshev. The iterations do not pay it back
  because both parts are heavily damped (`omega` 0.31 for the interior,
  the polar patch's model spanning [0.10, 3.2]; 0.24 for the strips that
  meet at the pole). Measured MG-CG V(2,2), warm (its / solve):

  | cells (levels) | DOFs | Jacobi-Chebyshev | patchwise mult. | patchwise add. | cell closures |
  |---|---|---|---|---|---|
  | 8 (3) | 771 | 17 / 2.2 ms | 14 / 6.5 ms | 14 / 3.7 ms | |
  | 16 (4) | 3075 | 27 / 12 ms | 21 / 32 ms | 25 / 20 ms | |
  | 32 (5) | 12290 | 57 / 93 ms | 41 / 243 ms | 52 / 150 ms | 81 / 198 ms |

  Rule: `default_smoother` gives Jacobi-Chebyshev to a container whose
  block mesh has a pole (`_has_pole`, `block_singular_points` on the
  concrete macro-mesh); the patchwise smoother stays the default
  elsewhere (annulus, 3D products: 2 to 5 times faster there). The lever,
  not built: the polar Laplacian is separable with weights in `r`
  (`r u_r v_r + u_t v_t / r`), so a model with axis-weighted 1D matrices
  (eigenvectors in the angle, one small banded solve in `r` per mode)
  would fit the polar patch where the constant Kronecker sum does not.
- Physical-frame HB on the square in four rotated patches (the container of
  `test_hermite_bezier_blocks.py`): two patches have no tensor layout, the
  default keeps Jacobi (n = 1) or the cell closures, as before.
- Batch rule: the topology is numpy, cached by the container's treedef
  (and the closure rule); every value is computed in the trace from the
  level's blocks and triplets (models, eigenvectors, scalings, closure
  inverses, dampings, the frame weights). Tested: vmap of the setup and
  application over a coefficient of one patch equal to the loop, no
  compilation for new values (`test_patch_fast_diagonalisation.py`). The
  topology itself needs a concrete container (tensor layouts): a traced
  container whose plan is not cached returns no state and the level takes
  the fallback.
- Torch: the tests of `test_patch_fast_diagonalisation.py` pass (2D eager
  0.6 GB, the 3D product 2.9 GB).

## Weighted-E refusals reconsidered (2026-10-31)

- Hiptmair on a weighted `E`: kept refused, with this reason. The smoother
  needs the potential space whose gradients span the kernel of the curl
  (div) in the vector space; for Nedelec of degree `k` that is `grad(Q_k)`
  Lagrange, the member of the de Rham complex, glued by permutations. A
  C^1 scalar space glued by a weighted `E` (HB, C^1 splines) is a strict
  subspace of the Lagrange space of its degree on the same mesh (C^1
  inside C^0, the same cell polynomials), so its discrete gradient is
  exact (`G_C1 = G_Qk I`, `I` the inclusion) but spans only part of the
  curl kernel: the auxiliary correction would miss the rest, which is the
  part point smoothers cannot reach. A meaningful Hiptmair over a C^1
  potential needs a smooth H(curl) space (out of the plan's scope).
- `patch_to_global` / `patch_signs` views: kept refused (a row of several
  entries has no single global index); the message points to
  `extraction.patch_matrix`, `row_table`, `apply`.
- `owner` on a masterless frame `E`: implemented. With one factor per axis
  every global DOF is read alone by some row, `c_l = w g_j` (the point by a
  gather, each frame vector by its scaled row): `owner` returns the first
  such row patch by patch (a scaled master, `g_j = c_l / w`). A triangular
  frame (`n >= 2`, lower frame vectors mixed in) keeps the refusal.
- ORAS on a conforming container: implemented (schwarz NOTES).

## Hiptmair on a weighted extraction: refused (2026-10-30)

- `HiptmairSmoother` builds its auxiliary space from the block DOF tables of
  the field and its potential (`block_discrete_derivative`). A weighted `E`
  glues scalar C^k spaces (C^1 gluing, vertex frames), whose smoothers are
  the scalar ones; H(div) / H(curl) elements are glued by signed
  permutations, and smooth H(div) / H(curl) multipatch spaces are out of the
  G^k plan's scope (section 7). The smoother now says so (it used to fail on
  the `patch_to_global` view). The views `patch_to_global` / `patch_signs`
  have no meaning when a local DOF reads several global ones: their message
  points to `extraction.patch_matrix`, `row_table`, `apply`; `owner` (the
  masters) exists for the generic builder's `E`; on a frame `E` it was
  refused here (no determining set, DOFs read back by `left_inverse`).
  Superseded on 2026-10-31 ("Weighted-E refusals reconsidered" above): a
  masterless frame with one factor per axis now has an `owner`, only a
  triangular frame keeps the refusal.

### `ComposedInverse` (2026-11-06)
- A block inverse that is a product, `scale G_1 ... G_n` applied right to
  left: block inverses (relinearised with the system) and fixed linear maps
  (a scalar scheme's `BlockMatvec`). The general form of `PCDInverse`'s
  `M^-1 F A^-1`. First user: the flow Schur complement of the toroidal
  reduced MHD (scimba-plasma-dev, `S_phi^-1 ~ W^-1 M_{R^3} K_{R^3}^-1`),
  where the two scalar blocks of the pair swept by Gauss-Seidel diverged.
- Batches: `parameter_free` as the other inverses; the fixed maps are not
  rebuilt per solve.

## Multiplicity-scaled additive Schwarz (`scaling="multiplicity"`, 2026-11-07)
- `Schwarz(combine="additive", scaling="multiplicity")` applies
  `W (sum_i R_i^T A_i^-1 R_i) W`, `W = diag(m^-1/2)`, `m` the number of
  patches holding each DOF. Symmetric, made at set-up by factoring
  `W_i^-1 A_i W_i^-1` (dense and sparse blocks, any local solver): no cost
  per application. With it, the DOFs held by more patches than a regular
  vertex (`m > 2^dim`: a pole, an extraordinary vertex) are one more block
  (`_with_shared_block`), when it is not wider than the widest block.
- Why: a DOF in many subdomains is counted many times by the additive sum
  (the flux-aligned stacks meet at the C^1 pole: 18 of them on JET),
  `lambda_max(M^-1 A)` was 19.8 and the Chebyshev interval of ratio 20
  smoothed poorly there (the diagnosis above).
- Measured, Chebyshev(2) over stack Schwarz, MG-CG to 1e-10, L2 / H1
  identical to 7 digits:
  - JET g1 r1 / r2 / r3: 15 / 28 / 38 -> 13 / 18 / 22 iterations, solve
    r2 3.9 -> 3.1 s, r3 8.8 -> 6.4 s; ITER g1 r2: 31 -> 15;
  - polar disk, C^1 pole, one subdomain per sector, n = 4 / 8 / 16:
    7 / 7 / 8 -> 6 / 7 / 8, lambda_max 3.30 -> 1.62 (`test_schwarz.py`).
- Not the default: on the suite it changed what other configurations rely
  on. The vertex-star smoother's gamma-uniform factor went 0.35 -> 0.46, a
  GDSW-preconditioned CG 12 -> 18 iterations, the DG additive sweep's
  damping test and the Kronecker fast path (one more patch) no longer hold.
  Opt-in, set by the flux-aligned smoother.
- Tried, not kept: the 18 cap pieces as one Schwarz subdomain (every DOF of
  the pole's support): two-grid factor 0.864 -> 0.465, but a block of
  several thousand DOFs, dense: over 5 GB at JET r2.
- Block size (2026-11-07): `lu_solve` against blocks of 128 / 256 / 512 /
  1024 / 2048 rows, ms per solve (bandwidth bound in brackets):
  n = 1500: 1.23 against 0.51 / 0.50 / 0.55 / 0.69 (0.19);
  n = 5436: 17.2 against 5.24 / 4.45 / 4.49 / 5.08 / 6.89 (2.46);
  n = 9000: 43.6 against 10.8 / 9.57 / 9.72 / 10.7 / 14.1 (6.75).
  The best block does not move with `n` (the cost model: triangular work
  `n B`, `n / B` calls): 256 for every size. Storage `n^2` for any block.

## Star blocks of the singular points (`Schwarz(stars=True)`, 2026-11-08)
- Diagnosis (scratchpad mgdiag/STATUS.md): the growth 13 / 18 / 22 of JET g1 was
  not the stopping criterion (`||b||` 479 / 527 / 668, the absolute 1e-10 is a
  relative 6e-14 at every level), not the coarse correction (a W-cycle and an
  exact coarse solve give the same spectrum, rho(V) 0.79 at r2), not the
  X-points or the wall fill (their share of the error is gone in 3 cycles). On
  a regular multi-patch control (16 x 16 bent pieces, the same machinery) the
  count is flat (11 / 13 / 13, rho 0.44). After 8 V-cycles from a random error
  99.9 % of the energy is in the cap (8 % of the cells), within 0.15 m of the
  axis: the pole's cells have aspect ratio `N / 2 pi` for `N` cells around it
  (41 / 83 / 124 at r1 / r2 / r3), the stacks cut the ring in 18, and one cell
  of overlap carries nothing across a cut through cells that thin. At r1 the
  pole is invisible: the coarse level holds the same (uncoarsened) cap and its
  exact LU solves it. More smoothing (nu 4: 10 / 14 its at r2 / r3) or overlap
  (2: 15 / 21) only dilute it.
- Fix: one more subdomain per cluster of singular DOFs (`m > 2^dim`, the set
  `_with_shared_block` computed): every cell holding one, grown by the rule's
  overlap, closure DOFs (`_star_blocks`; JET: the 2 cell rows around the pole,
  1 to 3 thousand DOFs). Only for `Subdomains` rules, `combine="additive"` and
  `scaling="multiplicity"`; it replaces the extra block of the singular DOFs
  alone. Experiment first (same numbers): the stacks plus one dense block,
  1 row of cap cells +1 layer: r2 18 -> 13, 2 rows r3 22 -> 13; the whole cap
  as the block gave the same.
- NOT scaled by the multiplicity (tried first): the symmetric `W_S A_S^-1 W_S`
  is not a contraction on a block as ill-conditioned as a pole's (cond 4e4 at 8
  cells per sector side), `W_S` (0.23 at the pole, 0.7 next to it) not
  commuting with `A_S`: lambda_max(M^-1 A) went 2.6 -> 13 and the polar-disk
  count grew (12 / 19 / 28 at n = 4 / 8 / 16 with 18 sectors). Unscaled the
  star is an A-orthogonal projection: lambda_max 2.6 -> 3.6 and 13 / 13 / 13.
- A second group, not a bigger patch set: the star (w ~ 1e3 to 3e3 slots, half
  bandwidth w / 2 because of the pole) in the stacks' patch set made `auto`
  take the dense inverses of every stack (27 x 3503^2 x 8 B = 2.6 GB at r2,
  12 GB at r3: killed at 5.7 and 11 GB); and a second `Schwarz` on a partial
  cover turns every uncovered DOF into a singleton padded to the block width.
  So `_apply_patches` takes `sizes = (n_dofs, solver, star solver)` and
  `data = (stacks, stars)` and adds the two groups.
- Solver: `BorderedBandedLU` (local.py), `[[B, C], [C^T, D]]` with `B` the
  interior, banded (RCM half-bandwidth ~50 against 500 for the whole block) and
  `D` the singular DOFs: `BandedLU` on `B`, `W = B^-1 C` and `S^-1` stored,
  `3 w m + w k + k^2` numbers, no `w^2`. Concrete symmetric blocks only;
  traced blocks (a set-up under jit) and non-symmetric ones take the dense
  inverse of the star (`DenseInverse`, a width bounded by two cell rows around
  the point). Checked against the dense solve to 1e-12
  (`test_schwarz_stars.py`).
- Side bug (same day): `BandedLU.ordering` raised on a block without any
  off-diagonal coupling (reverse Cuthill-McKee of an empty graph), seen on
  JET Lagrange Q2; now any order, half-bandwidth 1.
- Where the stars are empty (no DOF in more than `2^dim` subdomains: boxes,
  the three sectors of a disk, the control) nothing changes, bitwise
  (`test_without_a_shared_dof_the_stars_change_nothing`).
- Measured (JET and the other machines of the flux-aligned campaign, the
  stale meshes of scratchpad perf_wall5/meshtest; MG-CG to 1e-10 absolute,
  Chebyshev(2) over stack Schwarz; before = `stars=False`, same code; rho =
  spectral radius of the V-cycle in the A-norm; footprint = `phys_footprint`
  peak of the whole run):

  | case, space | r | its before -> after | rho before -> after | smoothers' set-up s | V-cycle ms | footprint MB |
  |---|---|---|---|---|---|---|
  | jet bspline | 1 | 13 -> 13 | 0.47 -> 0.47 | 2.7 -> 2.9 | 58 -> 59 | 708 -> 688 |
  | jet bspline | 2 | 18 -> 13 | 0.79 -> 0.47 | 4.2 -> 5.0 | 147 -> 151 | 1103 -> 1257 |
  | jet bspline | 3 | 22 -> 13 | 0.87 -> 0.47 | 6.5 -> 7.0 | 321 -> 312 | 1716 -> 1730 |
  | jet lagrange | 1 | 17 -> 14 | 0.69 -> 0.48 | 1.8 -> 2.4 | 82 -> 79 | 794 -> 850 |
  | jet lagrange | 2 | 24 -> 15 | 0.86 -> 0.48 | 3.1 -> 3.9 | 155 -> 161 | 1323 -> 1416 |
  | jet lagrange | 3 | 33 -> 17 | 0.93 -> 0.67 | 4.3 -> 5.0 | 296 -> 269 | 1769 -> 1702 |
  | iter bspline | 2 | 15 -> 14 | 0.64 -> 0.47 | 4.4 -> 4.9 | 157 -> 159 | 1483 -> 1489 |
  | iter bspline | 3 | 21 -> 15 | 0.79 -> 0.47 | 6.4 -> 6.9 | 340 -> 333 | 1783 -> 1826 |
  | jet_c0 bspline | 2 | 17 -> 13 | 0.81 -> 0.47 | 4.1 -> 4.9 | 155 -> 149 | 1211 -> 1258 |
  | jet_c0 bspline | 3 | 22 -> 17 | 0.86 -> 0.65 | 6.8 -> 7.4 | 350 -> 331 | 1789 -> 1837 |
  | mastu bspline | 2 | 19 -> 13 | 0.71 -> 0.47 | 6.0 -> 6.7 | 215 -> 211 | 1594 -> 1815 |

  The V-cycle is not slower (the star is one dense-ish block among 26
  stacks), the smoothers' set-up costs 0.2 to 0.8 s more (the star's extraction
  reuses the stacks' triplets, `_sharing_triplets`; its factor is 0.2 to
  0.4 s, 3135 slots at r3). Polar disk of 36 Lagrange Q2 sectors
  (`test_schwarz_stars.py`): 16 / 19 / 23 -> 14 / 13 / 13 at 4 / 8 / 16 cells.
  Control (16 x 16 bent pieces, no singular DOF): 11 / 13 / 13 and rho
  0.451 / 0.437 / 0.437, unchanged (no star: the code path is the old one).
  MAST-U g1 refine 3 cannot be built here (a continuity-extraction error,
  "no preimage", with and without the stars).
- Default: `stars=True`. It acts only with `scaling="multiplicity"`, an additive
  combination and a `Subdomains` rule, and only where a DOF is held by more
  than `2^dim` subdomains; elsewhere the topology, the factors and the
  application are those of before, bitwise (test). Every measured case with
  such a DOF improves (never worse) and the control is unchanged.
- Remaining defects (diagnosed, not fixed). JET c0 r3: 17 iterations, rho 0.65
  (r2: 13, 0.47); Lagrange Q2 r3: 17, rho 0.67 (r1 / r2: 14 / 15, 0.48). The
  pole is solved (the cap still carries the early transient, which decays
  faster than the asymptotic mode), and the dominant mode of both is the same
  place: 99.6 % (Lagrange) / 98.6 % (c0) of its energy in the wall fill within
  0.25 m of the X-point, pieces `wall_private_t_1` (3 x 3 and 3 x 12 cells) in
  the sub-divertor under it, 7 to 11 mm cells at the wall (the 1 cm target
  strip), aspect 2 to 13, about half of it in the cells of the wall row. A
  local mesh-size contrast (cells 10 to 1000 times smaller than their
  neighbours) rather than a pole or an aspect ratio; B-splines g1 r3 (13
  iterations, rho 0.47) do not see it.

## The global fast diagonalisation as a Krylov preconditioner and a block inverse (2026-11-17)

- `FastDiagonalisationPreconditioner(scheme)` (smoothers.py) sets up the global fast
  diagonalisation of a scheme once (host, eager) and applies it as `r -> M^-1 r`. On a scalar
  tensor space of a structured mesh with a constant diagonal coefficient the stage operator
  `M + a_ii dt K` of a Runge-Kutta step is a Kronecker sum and the inverse is exact: one Krylov
  iteration per stage (spline heat test and example). Built on `stage_scheme(form, space,
  a_ii, dt)`, it serves every stage of a run at fixed `dt` and `a_ii` (SDIRK, explicit RK).
- A mass alone (`a_ii = 0`, explicit stages) has stiffness coefficients 0, fitted at rounding
  level (1e-18, sometimes negative): `global_fast_diagonalisation` now accepts `c_a >= -1e-12
  max|c|` and clips them to 0 (the denominator is then `c_0 > 0`); a bare stored block (a mass) is
  accepted by `_fully_held` and the plans (`_as_block_tuple`).
- `schur.FastDiagonalisationInverse(scheme)`: the same as an `AbstractBlockInverse`, for a
  pressure mass of B-splines in a block Schur preconditioner. Jacobi-Chebyshev on Wathen's
  element bound is loose for quadratic splines: Stokes `(S^{3,1})^2 x S^{2,1}` block diagonal +
  MINRES 88 / 138 / 151 iterations at 8 / 16 / 32 cells with 8 Chebyshev steps, 46 / 52 / 55
  with the exact inverse (FGMRES block triangular 27 / 30 / 30 against 18 / 17 / 17).
- On a multipatch spline container (no global fast diagonalisation): the pressure block is
  `OperatorInverse(PatchMassInverse(pressure, "h1", broken=False), parameter_free=True)`,
  the glued weight-adjusted Kronecker inverse of `spline_hodge` (2026-11-19). `kappa(B M)`
  1.34 (Jacobi 62-67); MINRES 35 / 33 / 35 at 4 / 8 / 16 cells per patch, below the exact
  single-patch inverse's 46-55 (the velocity cycle differs) and against 53 / 57 / 55 for
  16 Chebyshev steps.

## `vertex_patches` removed (2026-11-18)

- No caller in scimba nor the sibling repositories (factorisation audit
  batch A); the sections above that use it are history. `cell_closure_patches`
  is the HB block rule in use.
