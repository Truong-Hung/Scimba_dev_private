# solvers/schwarz: ORAS, Neumann/Robin problems, Helmholtz and Maxwell

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Local Neumann / Robin problems and ORAS (`neumann.py`, 2026-10-23)
- `local_problems`: the element matrices of the patch's own cells
  (`element_matrices`, the lifted residual's: constrained columns already
  zero) scattered into the patch slots, plus `p int_Gamma u v` on the faces
  with one side in the patch (`_local_weights_points_interface`,
  `face_unit_cell_points` of that side), constrained rows set to identity.
  Index structure numpy, values by scatter-adds: the preconditioner is built
  inside the solve's trace (`np.asarray` on the traced blocks raised first).
  `element_matrices` returns the array itself on one space, a nested list on
  several.
- Checked: the Neumann problems of a partition sum to `A` on the free DOFs;
  the Robin mass of the interior box of a 4 x 4 split integrates its
  perimeter (1, to 1e-12).
- `Schwarz(transmission=p, combine="restricted")` is ORAS. The restricted
  partition must be that of the non-overlapping split (`Subdomains.owners`:
  the first SEED holding the DOF), not the first grown patch: with the
  latter the patch 0 owned its whole overlap and the stationary ORAS did not
  converge in 400 sweeps (RAS, more forgiving, did).
- Measured (32 x 32 Q1 Poisson, stationary iteration to 1e-8): 4 x 4
  subdomains, overlap 1: RAS 129, ORAS p = 4 / 10 / 20 / 40: 74 / 60 / 101 /
  153; 8 x 8: RAS 238, ORAS p = 10: 108 (p = 4 diverges); overlap 2: 86 / 49
  and 158 / 90. p = 0 (Neumann) diverges: floating subdomains. Under
  BiCGStab the gain is small (4 x 4 overlap 1: 10 / 8). `p` is explicit;
  the optimised value depends on h, the overlap and H (here about 10).

## Helmholtz: ORAS with the impedance transmission (2026-10-23)
- `transmission` takes an `(out_dim, out_dim)` matrix: `complex_robin(beta_re,
  beta_im)` is `ComplexRobin`'s `-(beta u) v` on `(u_Re, u_Im)`, so the
  impedance condition `d_n u - i k u` of a Helmholtz ORAS is
  `complex_robin(0, -k)` (the `Sommerfeld` condition on the artificial
  boundary). `model=` builds the preconditioner on another operator (the
  shifted Laplacian).
- Measured (`examples/.../helmholtz/solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py`,
  Q1, 2 k cells per side, BiCGStab to 1e-8): RAS (Dirichlet) does not
  converge (local problems near resonance, no outgoing wave); ORAS 19 / 20 on
  4 x 4 and 50 / 44 / 49 on 8 x 8 for k = 20 / 40 / 80 (nearly independent of
  k); multiplicative ORAS 10 / 11 and 19 / 22 / 22; ORAS on the shifted
  operator no better (20 / 21, 50 / 45 / 46); the CSL two-level multigrid
  7 / 9 / 12. Same counts under torch.
- k = 160 (2026-10-23, 206k DOFs, 16 x 16 subdomains of 20 x 20 cells; the
  source width fixed in wavelengths, `0.6 / k`: a fixed width 0.03 radiated
  `exp(-k^2 sigma^2 / 2) = 1e-5` of its amplitude at k = 160 and the counts
  measured with it, 94 / 42, were those of a problem without waves). ORAS
  193, multiplicative 55, ORAS on the shifted operator 187; the CSL cycle
  stalls (its coarsest level, 80 x 80 cells for a dense LU, does not resolve
  the waves; two levels would factor 51 842 DOFs densely, 21.5 GB).
- `local_solver="complex_inverse"` (`local.py`): a complex problem in real
  form, `(u_Re, u_Im)` interleaved per node, has blocks `[[A, -B], [B, A]]`
  and so have their inverses `[[P, -Q], [Q, P]]`. Keeping `P` and `Q` halves
  the entries an application reads, in one batched product with two
  right-hand sides. Checked at set-up (a block that is not a real form
  raises). Measured at k = 160 (ORAS 16 x 16, 1050-DOF patches): one
  application 20.9 -> 11.1 ms (6.1 ms with `precision="float32"`), warm solve
  4.60 -> 2.45 s (1.65 s); multiplicative 3.80 -> 2.62 s (1.66 s). The same
  in complex arithmetic was slower than the real inverse (22.8 ms, and 94 ms
  for a sweep): XLA's batched complex products and LAPACK's complex inverse
  are slower on CPU than the real kernels.
- `precision="float32"` on Helmholtz: additive ORAS 93 -> 107 iterations,
  multiplicative 42 = 42.
- Set-up at k = 160 was 6-7 s, 4.6 s of it inverting 256 blocks of 1050^2:
  `np.linalg.inv` on a stack inverts one block after the other and uses the
  cores poorly (float32 and complex no faster that way). Measured per 256
  blocks: real 4.6 s, real in 12 threads 2.65 s, complex (525^2) 5.6 s, in
  12 threads 1.5 s; JAX's batched inverse 4.3 s (real), 7.7 s (complex);
  scipy's complex-symmetric `sytrf` + `sytri` 27 s, `getrf` + `getri` in a
  Python loop 15 s. Hence `numpy_inverse` (blocks from 64 wide inverted in
  threads, a slice of patches each) and `complex_inverse` inverting `A + i B`
  in complex. The real-form check reads 8 patches (all of them cost 0.5 s;
  the structure is the operator's). `freeze` no longer assembles the
  operator for ORAS (its triplets are not read when every patch has its
  Robin problem and there is no coarse space: 1.7 s). ORAS freeze at k = 160:
  7.1 -> 2.8 s warm (3.6 s for the first one of a mesh, which compiles its
  local problems); at k = 80, 2.6 -> 1.7 s.

## Where an ORAS solve goes, and the Krylov method (2026-10-24)
- One ORAS application at k = 160 (complex, owned rows) is 9.0 ms, 8.8 of
  them the batched product: 948 MB of rows read at about 107 GB/s, the
  memory bandwidth. Gather 0.09 ms, scatter 0.28 ms (a permutation gather
  would be 0.06 ms: not done, 2 %). Only fewer bytes help: `precision=
  "float32"`, or fewer applications.
- BiCGStab applies the preconditioner twice per iteration, FGMRES once.
  With the selective reorthogonalisation (`krylov.py`), FGMRES(20) solves
  ORAS 16 x 16 at k = 160 in 2.64 s against 3.98 s for BiCGStab (221
  applications against 376); at k = 80 they tie (0.33 / 0.32 s); for the
  multiplicative sweep BiCGStab stays ahead (54 iterations against 90).
- Single-precision factors: BiCGStab needs more iterations (188 -> 231
  inverted in single, 223 inverted in double and rounded), FGMRES(20) does
  not (221 in all three). FGMRES with single-precision factors is the cheap
  combination for a high-frequency ORAS.

## Maxwell scattering: ORAS against the shifted-Laplacian multigrid (2026-10-24)
- `examples/.../maxwell/scattering_schwarz_vs_mg.py`, the two cases of
  Fure, Pernet, Sirdey and Tordeux at k0 = 10 pi (Nedelec_2, two fields,
  unstructured gmsh meshes, subdomains by coordinate bisection). The
  transmission is the absorbing condition itself: the scheme's
  `i k0 Y (E_t, w_t)`, `Y = -1`, is `complex_robin(0, +k0)` on the
  tangential trace (with `-k0` the local problems do not absorb and
  nothing converges; checked both). Neumann problems exact on the
  unstructured mesh, whose orientation signs are really +-1.
- Multiplicative ORAS + BiCGStab: disk 15 iterations (8 subdomains) / 51
  (32), L 37 (16) / 89 (32), against 558 / 568 for the multigrid + FGMRES;
  solve 2 to 4 times shorter, set-up comparable. The additive restricted
  ORAS does not get past 8 subdomains (residual reduced by 1 % in 1 500
  iterations; the same with full or owned rows, real or complex inverses:
  not a layout question); RAS (Dirichlet) does not move the residual at
  all (local problems near resonance).

## Maxwell: two levels, and the gradient through the solve (2026-10-30)
- Coarse spaces on `scattering_schwarz_vs_mg.py` (Nedelec_2, two fields,
  gmsh meshes, multiplicative ORAS with BiCGStab, restricted with
  FGMRES(50), hybrid coarse correction unless said). `GeometricCoarse`
  works on Nedelec as it is: `Z = P` is the hierarchy's
  `NestedVectorElementTransfer` (orientation signs included, exact on the
  curved unstructured cells), `E = Z^T A Z` the unshifted operator. The
  composed product of several refinements is `ComposedTransfer`
  (`transfer/base.py`), for a coarse level two refinements down.
- Disk, k0 = 10 pi, 45 960 DOFs, 32 subdomains: one level 51 iterations
  (set-up 11.1 s, solve 3.7 s); coarse on the coarsest level (2 958 DOFs,
  `k0 h` up to 12, the wave not resolved) 63 (6.8 s, 5.5 s); on the middle
  level (11 604 DOFs, the coarsest that resolves it) 29 (5.1 s, 9.1 s); the
  CSL multigrid 558 FGMRES (9.9 s, 9.7 s). The 11 604-wide dense LU is
  applied twice per iteration: fewer iterations, a longer solve, and about
  2 GB more at the set-up (6.0 GB peak footprint for the run).
- The same at half the frequency (k0 = 5 pi, meshes twice coarser: the same
  `k0 h`, 23 328 DOFs, coarse levels 1 512 / 5 904), 4 / 8 / 16 / 32
  subdomains: one level 7 / 12 / 67 / 485; coarse on the coarsest 10 / 14;
  on the middle level 4 / 5 / 84 / 205 (additive coarse mode 9 / 12).
  Restricted (additive) ORAS 23 / 76 / > 1500 / > 1500; with the middle
  coarse level 29 / 786 / > 1500 / > 1500 (additive coarse mode 40 / 372),
  with the coarsest 33 / 75. The coarse space does not rescue the additive
  ORAS. The multigrid: 256.
- GenEO does not apply to curl-curl - k^2: its right-hand side `D A_i D` is
  indefinite and the Cholesky of the pencil fails (`LinAlgError: leading
  minor not positive definite`) on every subdomain.
- H_k-GenEO (`left` = curl-curl - k^2 mass, `right` = curl-curl + k^2
  mass, no boundary term, `tau = 0`) runs but does not help: nev = 8, 4 / 8
  subdomains, multiplicative 8 / 14 (one level 7 / 12), restricted 25 / 79
  (23 / 76); nev = 32 on 8 subdomains 36. Set-up 30 to 110 s (dense
  pencils of several thousand slots). The eigenvalues explain it: all
  between -9.4 and -4.2 (median -9), that is `-1 / d^2` with `d` = 1/2
  or 1/3 the partition weight. They are the gradients `grad phi` (curl
  zero, so `lambda = -(m v, v) / (m D v, D v)`) concentrated in the
  overlap where `D < 1`: the kernel of curl is the whole negative part of
  the pencil, and `nev` vectors of it per subdomain say nothing about the
  slow modes. The same diagnosis as GenEO on H(curl) above (the partition
  of unity breaks the curl-free structure). A coarse space for this
  operator needs an eigenproblem posed on the curl-free complement (or a
  coarse space that resolves the wave, as measured).
- Gradients (`test_multigrid_maxwell.py`, Nedelec_1, k0 = pi, 2 656 DOFs):
  `d sum |E(x_i)|^2 / d(a_eps, a_mu)`, `eps_r` and `mu_r` as
  `ParametricField` (`MaxwellWeakForm` takes callables now, the
  coefficient a `ParamScalarFunction` as in `HelmholtzWeakForm`), by the
  implicit adjoint, against central differences of direct solves: 2.2e-7
  (the differences' truncation) for the CSL multigrid
  (`adjoint="complex_symmetric"`), ORAS and the two-level ORAS (both
  routes). A batch of two members with the two-level ORAS set up on each
  inside the trace: gradients equal to the loop (4e-14), no compilation for
  new values.
- Three bugs found that way. (1) The hybrid transpose had its projections
  swapped, `Q^T + (I - A^T Q^T) M_1^T (I - Q^T A^T)` instead of
  `Q^T + (I - Q^T A^T) M_1^T (I - A^T Q^T)`: `<M x, y> = <x, M^T y>` was 50
  times off (now in `test_the_transpose_is_the_adjoint`), on symmetric
  problems too, since `QA` and `AQ` differ. (2) The `"transpose"` adjoint
  route applied the preconditioner untransposed (solvers NOTES): a
  multiplicative sweep is not symmetric, the `J^T` solve did not converge
  and the gradient was 16 times off, silently. It now applies
  `M.transpose` when the preconditioner has one (a Schwarz operator). The
  multigrid has none and stays 7e-3 off on that route: for a complex
  symmetric problem use `"complex_symmetric"`. (3) A Schwarz set up inside
  a trace on an unstructured mesh could not bisect it (the nodes are
  tracers). The bisection is now cached by the cells and the nodes, and
  recorded as the latest one of its cell table; under a trace that one is
  read back. `Schwarz.prepare(scheme)` computes it on the concrete scheme,
  and `solve_pure` / `solve_pure_batch` call it before the trace (a
  rotated mesh, same cells, still gets its own bisection outside traces).
  The topology cache keys a traced mesh by its cells. Building an
  `EllipticFEscheme` on an unstructured Nedelec space inside a trace (a
  batch's `build`) also failed on the face midpoints of the Dirichlet DOFs:
  they are computed outside the trace now (`dof_map.py`).
- Not differentiated: the preconditioner itself (it is stopped, as it
  should be: the solution does not depend on it). `HGenEOCoarse` and
  `GenEOCoarse` call their rule directly; `prepare` sets it up too, so on
  an unstructured mesh inside a trace they read the cached bisection.

## Neumann / Robin problems on a DG space (2026-10-24)
- A DG cell block holds the `LL` / `RR` of each of its faces and of its
  boundary faces (`element_matrices`); the `LR` / `RL` are the couplings.
  `local_problems` takes away, on each face the subdomain boundary cuts, the
  diagonal block of the side inside (no flux through the artificial
  boundary), and adds the `LR` / `RL` of the faces inside the subdomain.
  The per-face blocks come from `EllipticDGscheme.interior_face_blocks` (the
  face kernel of `element_matrices_and_residual`, factored out), compiled
  once per scheme class (`neumann.dg_face_blocks`). Exact: on a
  non-overlapping partition, the Neumann problems plus the whole 2 x 2 block
  of each face between subdomains sum to `A` (0 to the last bit).
- `cell_blocks` unwrapped a DG `(cells, couplings)` one level too deep (the
  first cell's block): it now descends to the first array.
- GenEO on DG works through the same problems: SIPG Q1, 4 x 4 subdomains,
  CG 19 -> 16 (16^2), 23 -> 17 (32^2).
- ORAS on DG for Laplace changes nothing: the Dirichlet extraction of a DG
  patch already keeps the SIPG penalty `sigma/h int u v` of its cut faces, a
  Robin condition with `p = sigma / h`. Measured (BiCGStab, 4 x 4,
  overlap 1): RAS 11 / 14 (16^2 / 32^2), ORAS p = 30: 13 / 13, p = 10:
  25 / 33, p = 1: 179 / unconverged. ORAS on DG is for a transmission of
  another kind (Helmholtz impedance).

## Vector elements: Neumann / Robin problems, ORAS, GenEO (2026-10-24)
- The element matrices of a vector-element scheme are already in the global
  orientation: the Neumann problems need nothing new (exact: the problems
  of a non-overlapping partition sum to the free rows of `A`, RT and
  Nedelec). The Robin mass pairs a trace (`Schwarz(trace=...)`,
  `local_problems(trace=...)`): `"normal"` `(phi . n)(psi . n)` for
  H(div), `"tangential"` `(phi x n) . (psi x n)` for H(curl), None the whole
  vectors; with the cells' orientation signs. In 2D RT and Nedelec have the
  same DOF layout: the trace cannot be inferred from the element, hence the
  option. RT0 / Nedelec0: the face mass of the own trace has rank one (only
  the face's function has that trace).
- ORAS does not beat RAS on these spaces, as on DG: the closure-rule
  extraction of a patch keeps, on its boundary faces, the outer cell's
  share of the operator (mass and `gamma div^2`, or `curl^2`), a
  Robin-like term already scaled by the operator. Measured (FGMRES(30)):
  RT, 8^2, 2 x 2: RAS 3, ORAS 3 for p >= 40; RT, 16^2, 4 x 4, gamma = 1:
  RAS 14, ORAS 29-32 for p = 16 to 256 (BiCGStab); Nedelec 8^2, 2 x 2: RAS
  11, ORAS tangential 13 (p = 4 to 64), whole vectors 15-16. BiCGStab
  breaks down on the Nedelec ORAS (FGMRES does not).
- GenEO on H(div) / H(curl) makes the additive Schwarz worse: RT 16^2,
  4 x 4: AS 16, AS + GenEO (nev = 8, any tau) 26 (14 -> 28 at gamma =
  1000); Nedelec 17 -> 27. The algebraic partition of unity `D` on face
  DOFs breaks the divergence-free (curl-free) structure: `D v` of a
  divergence-free `v` is not, so `D A D` picks up `gamma |div(D v)|^2`
  and the smallest eigenvalues fall to 0.007 on vectors living on the
  patch boundary faces (where `D = 1/2`), not on slow modes. GenEO for
  these spaces needs eigenproblems adapted to the complex (left as is).
  The one-level additive Schwarz with overlap is already robust in gamma
  there (14 - 16 from gamma = 1 to 1000).

## ORAS on conforming containers, and the overlap across patches (2026-10-31)

- `_container_cut_masses`: the cut faces of a subdomain are the interior
  faces of each patch mesh with one side inside, and the interface faces
  (`block_mesh.interface_topology`, the faces being boundary faces of each
  patch mesh, `pairs[:, 1]` / `pairs[:, 3]`) with one side inside. Each
  mass is computed on the inside cell's own patch (`_face_mass`, side
  `"interior"` on a patch boundary face: the patch's face quadrature,
  traceable, no trace geometry) and spread through the cell's rows of
  `E_p`, `X_c^T M X_c` (`_container_spread`, shared with the cell blocks).
  Checked: the four C^1 annulus sectors (HB and B-splines) without overlap,
  the Robin mass of the space's constant is the cut length 2 to rounding;
  ORAS-BiCGStab gives the direct solution.
- Bug found on the way: `Subdomains(overlap=k)` did not grow across the
  patches of a conforming container (`_cell_graph` read `traces`, which
  only a weakly glued container keeps), so every "overlap 1" on a
  container was overlap 0. Now the interface topology joins the patches'
  cells. C^1 annulus, 8 cells per sector side, sector cells 64 / 80 / 96
  for overlap 0 / 1 / 2. BiCGStab to 1e-10, four sectors, RAS / ORAS (p =
  10, 40): HB overlap 1 4 / 5 / 6, overlap 2 3 / 3 / 4; B-splines overlap 1
  3 / 12 / 12, overlap 2 3 / 6 / 6: with four subdomains RAS leaves the
  transmission nothing to gain.

## Frequency blocks (`frequencies.py`, 2026-11-12)
- Section x periodic factor (Fourier modes, or Lagrange on uniform periodic
  cells), angle-independent tangent: `A = sum_t S_t (x) F_t`, `t` the four
  pairs (trial, test) of angle derivatives. `S_t` per section cell from the
  pointwise flux of the fast assembly differenced on the unit jets (zero
  known jets), averaged over the factor's points (exact when axisymmetric,
  the phi-averaged tangent otherwise: JOREK's blocks); `F_t` the factor's 1D
  matrices on the host. Checked against the assembled operator to 4e-16
  (unit test) and 1.6e-15 / 7.6e-16 (JET A / B, refine 1).
- `Q`: the grouping by mode (k = 2) or the real DFT along the orbits of the
  cell shift (read from the factor connectivity; k = 2 p, frequencies
  0..M/2; at 0 and M/2 the sines vanish and those slots are masked, carrying
  the mean mass so the blocks stay definite). Applied by gather or
  `xp.fft.rfft`/`irfft` (both backends). The set-up checks `Q^T F_t Q`
  block-diagonal (1e-10) and refuses otherwise. Cross terms `b_R b_phi`,
  `b_Z b_phi` are in `F_10`: block-circulant like the rest, so they couple
  the cos and sin of one frequency only.
- Mass normalisation `T_l = F_00(l)^-1/2` per group: without it a periodic Q2
  factor's vertex / mid-edge mass symbol (eigenvalues 0.24..0.91 at M = 4)
  made Jacobi diverge on the zero frequency of JET A (contraction 1.91) and
  the cell smoother too (9.2); with it 0.027 on every frequency.
- Two inner solvers:
  - `shared=False`: a k-component section MG (template
    `FrequencyTemplateForm`, Galerkin levels) set up once; per frequency the
    finest blocks `sum_t S_t (x) G_t(l)` and `MG.refreshed`'s body in a
    `lax.map` (cast to `precision` inside it; integer tables equal across
    frequencies kept once), cycles in one `vmap` (lax.map: B16 1.83 s a
    stage solve, vmap 1.58). Exact with converged cycles (1 CG iteration).
    Memory: Schwarz states grow as k^2 x frequencies; JET refine 1 cell
    blocks (`CellStrips(1, halo=0)`, the overlap in length kept): ~160 MB a
    frequency in double for k = 2, 0.56 GB for k = 4. B N = 16 refine 1 fits
    (3.3 GB peak, float32); B N = 8 refine 2 (7.0 GB) and A 32 (9.5 GB) not.
  - `shared=True`: ONE scalar MG refreshed on `S_00` (the angle-free part,
    the same for every slot after the normalisation), each frequency runs
    `cycles` Richardson steps on its own operator (applied from the shared
    `S_t` and the k x k symbols), the cycle rotated along the eigenvectors of
    `G_11(l)` and divided by `1 + lambda rho`, `rho = tr S_11 / tr S_00`
    (else the intra-cell slots of a Lagrange factor, lambda ~ h_phi^-2,
    are solved as angle-free: A32 contraction 0.41..0.95 without, 0.35..0.62
    with). Nothing per frequency in memory. Mass-dominated operators only
    (unit reaction: the steps diverge).
- Smoothers tried on JET B N = 2, refine 1, k = 2, one V(2, 2) cycle (outer CG
  iterations, smoother MB for 3 frequencies, double): `CellStrips()` 2 / 1161;
  `CellStrips(1, halo=0)` 3 / 484; the same without the overlap in length 15
  / 141 (the thin cells need it); damped Jacobi 36 (nu 2), 26 (nu 4);
  Chebyshev-Jacobi deg 3: 29, deg 6: 21, lower fraction 0.1: 23. Point
  smoothers cost about 10 fine products a cycle for 20-30 iterations: slower
  than the 3D Jacobi CG (one product an iteration, ~100 iterations).
- Coarse level: `MG(coarse="smoother")` (solvers NOTES), the Q1 LU was 313 MB
  a frequency at k = 2.
- JET 3D anisotropic diffusion (scimba-plasma-dev example, SDIRK2 stage, CG
  1e-10, 10 steps, float32 values; doc_math page 7 has the table): B16
  refine 1 per-frequency 3 its 1.47 s/step 3.2 GB, shared 8 its 1.93 s/step
  2.0 GB, mode Jacobi 104 its 3.06 s/step, set-up 16-22 s against 75 s; B
  refine 2 shared 7 (N = 8) and 8 (N = 16) its, 3.6 / 6.6 s/step, 3.1 / 4.0
  GB (Jacobi ~200 its, does not fit); A32 refine 1 shared 7 its but 2.25
  s/step against 1.29 for 93 Jacobi its on stored blocks (an iteration is
  17 x 4 scalar section cycles, ~23 Jacobi iterations). States equal to the
  Jacobi runs to 1e-7.
- Per frequency (`contraction(3)`; ten iterations in float32 sit on the
  rounding floor, 0.2): the refreshed MG 0.004-0.005 on every n = 0..16 at
  refine 1 (the near-resonant surfaces included: the stage mass regularises
  `(b_p . grad + i n b_phi / R)^2`); shared: 0.014 at n = 0 to 0.136 (N = 8)
  / 0.288 (N = 16) at refine 2, degrading with n only (n^2 is a scalar
  shift there); A shared 0.12-0.16 (A16 r1), 0.13-0.18 (A16 r2): flat in h.
- Angle-dependent coefficients (a (2, 1) helical harmonic eps on the flux,
  plasma `helical_field_aligned_tensor`), phi-averaged blocks, stage its B8
  / A16: eps 0, 1e-3: 3 / 7 (Jacobi 104 / 94); 1e-2: 7 / 7 (105 / 102);
  1e-1: 21 / 13 (155 / 115). The section MGs keep their rates; the growth is
  the coupling the averaged blocks drop.
- Open: A gains no time at refine 1 (the shared cycle per slot is the cost;
  a k = 2 complex form of the DFT pairs would halve the slots); the
  per-frequency MG is the better solver but its Schwarz states (k^2 x
  frequencies) do not fit at refine 2; a dt held as a static float in the
  stage scheme makes a new dt retrace `section_operators` (1 compile; the
  refresh itself compiles nothing).

## Frequency blocks: the tangent by JVP (2026-11-18)

- `_section_operators_body` took `D` as `N(e_J) - N(0)` over the unit jets:
  exact for a form affine in the jet only. On `(1 + u^2) K grad u . grad v +
  (1 + u^2) u v` it read twice the zero-state tangent `K grad u . grad v +
  u v` (7e-3 of the largest entry of `S_t` on a 2 x 2 Q2 section x modes
  0..2; `test_assembly_engine_issues.py`). It now calls the fast engine's
  `_point_tangents` at the zero jet (forward-mode JVPs, the engine's own
  tangent, `jacfwd` on torch): the tangent at the zero state, known fields
  at zero as before. Affine forms unchanged (the frequency tests, 4e-16
  against the assembled operator, pass).

## A transmission that varies over a batch (`with_transmission_scale`, 2026-11-27)

- The impedance `complex_robin(0, -k)` of a Helmholtz ORAS depends on the
  frequency, and the transmission matrix sits in the Schwarz's static key
  (`_eq_key`): one program per `k`, and no batch over frequencies (the FWI of
  scimba-waves solves its frequencies in one vmap). The Robin masses are
  linear in the transmission, so `Schwarz(transmission=complex_robin(0, -1))
  .with_transmission_scale(k)` keeps the unit static and `k` a leaf
  (`local_problems(..., robin_scale=)` multiplies the cut-face masses,
  conforming containers too). `_apply_config` drops it with the
  transmission (the application does not read it). Tested: the vmap over two
  scales equals the loop over `transmission=p s`, a new scale compiles
  nothing.
