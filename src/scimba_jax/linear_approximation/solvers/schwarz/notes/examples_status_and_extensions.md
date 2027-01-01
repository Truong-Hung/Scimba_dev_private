# solvers/schwarz: Examples, open items, HB spaces, spline stars

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Toroidal modes as patches (`modes.py`, 2026-10-23)
- `ModePatches`: one patch per mode group of a section x Fourier space (DOFs
  `k * nb_b + j`, `fourier_functions` reads the modes of the factor), a rule
  for the generic `Schwarz` (the reference). Additive without overlap.
- `ModeBlocks`: the same preconditioner with a fast extraction. The patches
  are coupled through every cell (a tensor cell holds all the modes), so the
  generic probing needs one product per mode-patch slot. Instead: a
  distance-2 colouring of the section nodes (two probed columns never share
  a row) times two classes (const / cos, and sin), all modes in one probe:
  `2 x colours` products whatever the number of modes, exact when the
  operator is block-diagonal in n (or on a model operator). Equal to the
  generic extraction to 1e-13 (structured and unstructured sections).
- Local solvers (the user wanted both options, unlike JOREK's LU): `"lu"`,
  dense per mode (up to a few thousand DOFs per mode); `"mg"`, an `MG` built
  beforehand on a hierarchy of sections x the same modes
  (`transfer/factor.py`: `FactorTransfer`, picked by `transfer_between_spaces`)
  with `ModeJacobi` (the diagonal from the same probing). On a block-diagonal
  operator a cycle is a cycle per mode. The MG cannot be built at the
  preconditioner's `build`: it runs inside the solve's trace (meshes and
  rules there raised).
- `model`: a scheme probed instead of the solved one, the phi-averaged
  coefficients (JOREK's choice).
- Measured (rectangle section Q2 8 x 8, BiCGStab to 1e-10, torus metric and
  an R-phi cross term): axisymmetric, none 33, LU 1 (exact), MG 5;
  `1 + 0.3 sin phi` on the coefficient, none 105, LU on its own blocks 7,
  LU on the phi-averaged model 6, MG 6. 16 x 16: none 67 / 227, LU 1 / 7,
  MG 5 / 6; modes 0..8: none 31 / 129, LU 1 / 8, MG 5 / 6. MG flat in h and
  in N.
- Large sections (2026-10-23): a dense block per mode is `(2 n_nodes)^2`;
  on the JET section (3 367 Q2 nodes) x 201 modes that is 72 GB. The
  `"block_tridiagonal"` local solver (`block_tridiagonal.py`) numbers the
  section nodes by breadth-first levels from a pseudo-peripheral node
  (Cuthill-McKee levels: an edge of the section graph joins the same or
  adjacent levels, so every mode block is block-tridiagonal) and factors
  `S_i = D_i - B_i S_{i-1}^-1 C_{i-1}` level by level, each level at its own
  width (JET: 40 levels, 84 nodes on average, 136 at most; with padding to
  the widest the factors would be 2.6 times larger). 32 MB per mode, 6.5 GB
  at 201 modes in double precision, 3.3 GB in single. The extraction
  scatters the probed entries straight into the level blocks (never the
  dense block). Equal to the dense LU on the same blocks to 2e-17.
- `probe_batch`: the probes go through the operator in batches (the last one
  padded, one compilation); a batched product of a 1.35M-DOF factorised
  operator holds several GB per probe.
- `ModeJacobi` reads the diagonal from the probes (`ModeBlocks.diagonal`);
  it formed the dense blocks to take their diagonal.
- `ModeBlocks.freeze(scheme)` -> `FrozenModeBlocks`, a pytree with the
  factors as children (the configuration static), for the stages of a time
  loop (`TimeDiscreteFEscheme` splits it from the solver, as a frozen
  Schwarz). `precision="float32"` as in `Schwarz`: same counts (1 and 7).
- JET anisotropic diffusion (scimba-plasma-dev,
  `3d_anisotropic_diffusion_tokamak_jet_fourier.py`), 100 SDIRK2 steps, CG
  to 1e-10, frozen block-tridiagonal mode blocks of `M + a_ii dt K`: N = 8,
  26.3 s without, 2.0 + 6.4 s with; N = 32, 310 s with the default solver,
  4.0 + 42.5 s with; the states agree to 3e-12.

## Example: the channel bench (2026-10-24)
- `examples/.../domain_decomposition/solve_high_contrast_schwarz_coarse_spaces.py`:
  CG alone, one level, geometric and GenEO as the contrast grows (1 to
  1e6): 22 -> 48, 16 -> 28, 18 -> 21 iterations. The contrast is a leaf of
  the coefficient (a `ScimbaPytree`): the contrasts share every compiled
  program. Seen there, to do: GenEO's set-up runs op by op the first time
  (1.6 s of compilations at 1 089 DOFs), and its `Z` keeps the columns above
  `tau` as zeros (a GenEO solve costs twice a geometric one).

## Example: scattering in an unstructured annulus (2026-10-24)
- `examples/.../helmholtz/solve_helmholtz_scattering_annulus_schwarz.py`:
  plane wave on a sound-soft hole, Q2 on a GMSH annulus refined once (the
  nested pair gives CSL-MG and `GeometricCoarse` their coarse level),
  coordinate-bisection subdomains, FGMRES(20). On 16 subdomains ORAS 45 /
  51 / 55 at k = 10 / 20 / 40; at a fixed subdomain size in wavelengths
  (4 / 16 / 64) 18 / 51 / 132. GDSW (and RGDSW) make ORAS worse (55 -> 261
  at k = 40, 16 subdomains; unconverged on 64): the interface functions do
  not resolve the waves. The geometric space at 2h (5.5 nodes per
  wavelength) is flat: 16 - 33, 18, 18 - 22; CSL-MG 25 / 21 / 24. Both
  factor a coarse problem a quarter of the fine one (10 236 DOFs at
  k = 40).
- `GeometricCoarse` built `E` by one vmap over all coarse unit vectors:
  `(n_coarse, n_fine)` intermediates, 10 236 x 40 392 doubles = 3.3 GB
  each at k = 40. Now `lax.map` with `batch_size=GALERKIN_CHUNK` (256):
  `(256, n_fine)` at a time, the same `E` (test: 7 columns at a time, a
  remainder included, against one batch). Set-up there 17 - 21 s, 5.1 GB
  peak for the whole script.
- Measuring a freeze: block on the whole `FrozenSchwarz`, not on `.state`:
  the LU of `E` is dispatched asynchronously and otherwise lands in the
  first solve (it read as 18 s of "compilation" at k = 40; the solve
  compiles in 0.9 s).

## Not done yet
- `p` differentiable / optimised automatically, size groups, the AFW
  smoother on Nedelec and in 3D, a block-structured container test.
- Nicolaides and GDSW: the rigid modes of elasticity (the components'
  constants only), a 3D bench, containers.


## Hermite-Bezier spaces (2026-10-26)

- Subdomains are sets of cells and a vertex's derivative DOFs belong to the
  same cells as its value, so the closure and interior rules keep them
  together and an overlap layer of cells is a layer of vertices: nothing to
  change in `patches.py`.
- `constant_mode(scheme)`: per flat DOF its coefficient in the constant
  field (1 on a nodal space; on HB 1 on the value DOFs, 0 on the
  derivatives, read off the map's `multi_indices`). Nicolaides multiplies
  its partition by it; GDSW's interface functions are the class's constant
  (`g_values = mode / count`), and a class of derivative DOFs only (an
  interface vertex whose value a Dirichlet side fixes) gets no column (it
  would be zero, and `E` singular). Measured neutral on the HB bench below
  (Nicolaides 17 / 20 / 21 with it, 18 / 20 / 21 with all ones; GDSW the
  same): kept because the all-ones vector is not the constant of the space.
- `GeometricCoarse` takes a coarse conforming container: the transfer is
  then `transfer_between(coarse, fine)` (`ConformingPatchTransfer`) and the
  shapes the flat vectors of the containers. It used to read
  `scheme.variables`, which a container does not have.
- Measured, 2D bicubic Poisson, CG to 1e-10, overlap 1, AS (hybrid coarse):
  8^2 / 16^2 / 32^2 cells on 2^2 / 4^2 / 8^2 subdomains: one level 17 / 21 /
  31, geometric (one coarse cell per subdomain) 16 / 16 / 15, GDSW 16 / 18 /
  19, Nicolaides 17 / 20 / 21. RAS under BiCGStab and every two-level
  variant give the direct solution to 1e-8 (relative). 4-patch square, the
  patches (three orientations) as subdomains, 4^2 cells each, CG to 1e-10:
  one level 16, geometric 13, GDSW 14.
- Through a weighted extraction (2026-10-28, plan S6): the cell table reads
  `E_p` (solvers NOTES), `constant_mode` is `R` of the patches' local
  constants (plan 3.3; computed under `ensure_compile_time_eval`, GDSW calls
  it inside the solve's trace), the geometric coarse level uses the
  weighted transfer. C^1 annulus in four sectors (parametric bicubic HB, 4
  cells per sector side, the sectors as subdomains, overlap 1, CG to 1e-10):
  one level 11, geometric 13 (coarse 2 cells per side; 15 with 1), GDSW
  11; cubic B-splines 11 / 15 (coarse 1 cell) / 11. All give the direct
  solution to 1e-10 relative.
- ORAS (`transmission=p`) on HB, checked 2026-10-31
  (`test_schwarz_hermite_bezier.py`): the Robin mass of a cut face is the
  trace mass of the C^1 space, derivative DOFs included (`c^T M c = int u^2`
  on the cut boundary of a box for `u = 1` and `u = x`, exact to rounding),
  and the Neumann part is the sum of the cells' element matrices, which for
  a conforming H^1 space without face terms is the local Neumann problem.
  Stationary sweeps to 1e-8, 16^2 bicubic cells, 4 x 4 subdomains: overlap
  2, RAS 49, ORAS (`p = 10`) 42; overlap 1, RAS 77, ORAS diverges (`p = 10`
  and `p = 1`; `p = 40` reaches 1.4e-8 in 400). The same as cubic Lagrange
  `Q3` (overlap 2: 68 / 89; overlap 1: RAS 123, ORAS diverges), while `Q1`
  converges at overlap 1 (60 / 47): the parameter suited to `Q1` does not
  suit a cubic at the minimal overlap, the derivative DOFs are not the
  cause. ORAS-BiCGStab (overlap 2) gives the direct solution.

## Spline AFW stars (`SplineSupportStars`, 2026-11-13, spline de Rham P3)
- On a C^{p-1} spline space the AFW vertex star (4 cells) holds no vector function; the star is the
  support of an H1 B-spline (`(p + 1)^2` cells), interior rule, constrained DOFs dropped. The H1
  numbering is rebuilt from the vector space's meshes (and `spline_derham_extraction` on a
  container, so stars cross interfaces). `layers` grows the stars.
- Measured (PCG to 1e-8, V(2,2), coarsest 4 x 4 per patch, grading 8, 2 / 3 levels), multiplicative
  with coupling colours: one curved patch p = 2 6 / 8, p = 3 11 / 13, p = 5 23 / 43 (point Hiptmair
  10 / 13, 23 / 26, 101 / 142); O-grid uniform p = 2 7 / 8, graded 14 / 21, p = 3 20 / 34; star graded
  p = 2 12 / 17. Additive stars under Chebyshev: 52 / 179 (O-grid p = 2), dropped.
- Not solved: p = 5 on the O-grid, and `layers=1` at p = 5 on one patch, exceeded 4 GB in the setup
  (killed by the guard); the stars themselves are small (max 129 DOFs, 441 stars), so the cost is
  elsewhere in the multiplicative setup (coupling colours or local solver "auto"): to profile.
- `cell_patches` indexes a conforming container in the concatenated local numbering (IndexError on a
  spline container); `cell_closure_patches` reads the extraction and is the one to use.
