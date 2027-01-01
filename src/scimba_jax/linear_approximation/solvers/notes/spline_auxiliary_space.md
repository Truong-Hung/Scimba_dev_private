# Spline auxiliary space preconditioner (`spline_auxiliary_space.py`, 2026-11-14)

Goal (plan `notes/spline_derham_aligned_plan.md` 2.7, P4): iteration counts of
the spline H(curl) / H(div) Hodge-Laplacians (`curl curl + mass`,
`grad div + mass`) flat in `h` on the multipatch flux-aligned spaces, mono-
and multipatch, uniform and graded, p = 2, 3, 5. The AFW spline stars
(`SplineSupportStars`) as an MG smoother are flat at p = 2 but grow at p = 5
(16 / 36 / 50 at n = 8 / 16 / 32, one patch).

## What is built

- `SplineVectorInterpolation` (`Pi`): the commuting projection `Pi_1` of a
  vector H1 spline field, through the covariant (`J^T z`) or contravariant
  (`|det J| J^-1 z`) pull-back, patch by patch, averaged across interfaces
  (`R_avg`). One block per (patch, component), turned so the histopolated axis
  is axis 0, padded to one shape: one mapped program whatever the patches.
  The B-spline rows are `p + 1` shifted gathers, the 1D inverses dense
  (`n x n` per axis, bounded by the patch's own DOFs). `Pi^T` is written out
  (scatter-adds), both backends. Checked against a dense numpy oracle to 5e-16
  (curved patch, T-junction), and `Pi` reproduces `Pi_1` of a constant field on
  bilinear patches (4e-15).
- `SplineMassInverse` (`B_M`): `R_avg blockdiag(D^-1 M_hat^-1 D^-1) R_avg^T`,
  `M_hat = M_0 (x) M_1` the parametric 1D Grams of the component's factors
  (B-splines, D-splines on reduced axes), `D^2 = diag(int w_cc phi^2) /
  diag(M_hat)` with `w_cc` the diagonal of the mass weight (`|det J| J^-1 J^-T`
  for H(curl), `J^T J / |det J|` for H(div)). Exact on an affine patch with a
  diagonal Jacobian (2e-15).
- `spline_derivative`: the sequence's global `D` (`V0 -> V1`) with the
  boundary H1 columns dropped.
- `SplineAuxiliarySpace`: `S, D B_0 D^T, Pi B_vec Pi^T` combined additively or
  multiplicatively (default, symmetric order `S, D, Pi, D, S`). `B_0` and
  `B_vec` are one V(2, 2) of the existing spline H1 multigrid (Chebyshev over
  cell closures) on H1 containers, `tau K0` (equals `D^T A D`
  exactly) and `alpha K0 + tau M0` per Cartesian component (vmapped over the
  two components). Second pass: `B_vec` is the `SlipVectorCycle` on the slip
  space (section "Corners"), the H1 coarse levels are Galerkin. `S^-1` = degree-3 Chebyshev of `S0 A` on
  `[lambda / 30, 1.1 lambda]`, `lambda` by 30 power steps at set-up (measured
  98-99 % of the true `lambda_max` from n = 16 to 64: the estimate is not a
  cause of growth). `S0` = `B_M` (default) or the inverse diagonal.
- `spline_auxiliary_space(layout, p, kind, n_fine, levels, container)` builds
  it from a layout (`n -> block mesh`).

## Decisions

- **Multiplicative, not additive.** Same structure, about half the iterations
  (curved p = 2: 7/8/10/13 against 15/17/20/25 at n = 8..64, Jacobi base).
- **Mass base by default.** Measured on the one-patch curved layout and the
  O-grid (PCG, relative 1e-8, H(curl)):

  | layout, p | Jacobi-Chebyshev n = 8/16/32(/64) | mass-Chebyshev |
  |---|---|---|
  | one patch, p = 2 | 7/8/10/13 | 11/13/16 (n=16/32/64 with bound x1.5: 14/16/18) |
  | one patch, p = 5 | 12/17/21/24 | 15/17/19/20 |
  | O-grid, p = 2 | 8/9/10 | 10/11/11 |
  | O-grid, p = 5 | 15/20/24 | 11/13 (n = 32: over 4 GB) |

  The Jacobi base is cheaper at p = 2 but loses at p = 5 in both `h` and
  `p`: the diagonal of a C^{p-1} spline operator is a poor model of the mass
  (`kappa(D^-1 M)` 7.8 / 21 / 171 in 1D, 35 / 245 / 14600 for the 2D H(curl)
  mass, p = 2 / 3 / 5), while `B_M` is p-robust (below).
- **A diagonal local scaling of `B_M`** (`s B_M s`, `s = sqrt(diag M / diag A)`)
  gains 1-2 iterations (curved p = 2 12/15/17, p = 5 14/16) and needs the
  operator's diagonal: not kept in the first pass. Kept in the second
  (`"scaled-mass"`, factory default): with the slip space it is what keeps
  graded meshes flat (section "Corners").
- **Chebyshev degree 6 or ratio 100** changes 1-2 iterations: degree 3, ratio
  30 kept.

## Conditioning (benchopt family, `mass-inverse` rows, n = 8)

| p | 1D B-spline | 1D D-spline | 1D diag-normalised | 2D H(curl) mass | Jacobi-scaled | `B_M M` one patch | `B_M M` O-grid (unscaled) |
|---|---|---|---|---|---|---|---|
| 2 | 10.4 (graded 26.7) | 4.3 (16.1) | 7.8 | 68 (graded 635) | 35 | 3.65 | 3.87 (20.3) |
| 3 | 27.2 (43.7) | 14.7 (51.8) | 21.1 | 573 (3356) | 245 | 3.72 | 5.02 (24.1) |
| 5 | 206 (223) | 160 (581) | 171 | 45150 (176400) | 14620 | 3.77 | 6.85 (30.0) |

The dense 1D inverse is accurate to 2e-16 / 9e-16 / 4e-15 (`max |M M^-1 - I|`,
p = 2 / 3 / 5): no need for a banded solve at these sizes. The weight scaling
`D` matters on the O-grid's curved transition patches (30 -> 6.8 at p = 5); no
outlier mode needed a boundary correction (Hofreither-Takacs) for the mass.

## Results of the first pass, `(H1_0)^2` (benchopt family `benchmarks_jax/spline_derham_preconditioners`)

H(curl), multiplicative ASP with the mass base, against the multigrid with the
multiplicative AFW stars (V(2, 2), same coarsest 4 x 4 per patch), PCG to a
relative 1e-8; iterations at n = 8 / 16 / 32:

| layout | p | ASP | stars |
|---|---|---|---|
| one patch, uniform | 2 | 11/13/16 | 5/5/5 |
| | 3 | 12/15/16 | 8/10/11 |
| | 5 | 15/17/19 (n = 64: 20) | 16/36/50 |
| one patch, graded 8 | 2 | 13/17/19 | 5/7/9 |
| | 3 | 14/18/19 | 10/12/12 |
| | 5 | 16/20/21 | 22/39/53 |
| O-grid, uniform | 2 | 10/11/11 | 6/6/7 |
| | 3 | 11/11/11 | 10/12/13 |
| | 5 | 11/13/(over 4 GB) | 24/47/(over 4 GB) |

One patch uniform, n = 64: p = 2 17, p = 5 20. H(div) (2D: the turned
H(curl)), ASP at n = 8 / 16 / 32: one patch uniform p = 2 11/12/15, p = 3
12/15/16, p = 5 15/17/19; graded p = 2 13/16/19, p = 3 15/17/20, p = 5
17/20/22; O-grid p = 2 10/11/11, p = 3 11/11/11, p = 5 11/13; stars H(div) one
patch uniform p = 2 5/5/5, p = 3 8/10/11, p = 5 16/35/50. Set-up 3.5-15 s per
case in a fresh process, solve 0.9-4.4 s; compiled programs at set-up 74 / 89
/ 104 / 134 (p = 2, n = 8 / 16 / 32 / 64): they grow with the number of levels
of the two H1 hierarchies (one set per level shape), against rule 1 of the
perf rules (second pass: section "Set-up compile count").

## Results after the slip space (factory defaults: slip frames, `"scaled-mass"`, Galerkin H1 coarse levels)

PCG to a relative 1e-8, n = 8 / 16 / 32 (/ 64), before = the first pass
(`(H1_0)^2`, `"mass"`); H(curl) unless said:

| layout | p | before | after |
|---|---|---|---|
| unit square | 2 | 9 / 11 / 13 / 15 | 7 / 7 / 8 / 8 |
| | 3 | 10 / 12 / 14 / 16 | 6 / 8 / 8 / 8 |
| | 5 | | 8 / 8 / 9 |
| curved patch | 2 | 11 / 13 / 16 / 17 | 7 / 8 / 8 / 8 |
| | 3 | 12 / 15 / 16 | 7 / 8 / 8 |
| | 5 | 15 / 17 / 19 / 20 | 8 / 9 / 9 |
| curved, graded 8 | 2 | 13 / 17 / 19 | 8 / 9 / 9 / 9 |
| | 3 | 14 / 18 / 19 | 8 / 9 / 9 |
| | 5 | 16 / 20 / 21 | 9 / 10 / 10 |
| H(div) curved | 2 | 11 / 12 / 15 | 7 / 8 / 8 / 8 |
| H(div) curved, graded 8 | 2 | 13 / 16 / 19 | 8 / 9 / 9 / 9 |
| | 5 | 17 / 20 / 22 | 9 / 10 / 10 |
| T-junction | 2 | 12 / 14 / 15 (`(H1_0)^2`, scaled mass) | 7 / 8 / 8 |
| | 3 | | 8 / 8 / 8 |
| T-junction, graded 8 | 2 | | 8 / 9 / 9 (H(div) 8 / 9 / 9) |
| O-grid | 2 | 10 / 11 / 11 | 10 / 11 / 11 (`(H1_0)^2` scaled: 10 / 10 / 10) |
| | 3 | 11 / 11 / 11 | 10 / 11 / 11 |
| | 5 | 11 / 13 | 11 / 12 |
| O-grid, graded 8 | 2 | | 11 / 12 / 12 (H(div) the same) |

The `"mass"` base with the slip space (before the scaling): square p = 2
7 / 8 / 8 / 8, curved 7 / 8 / 9 / 9, curved p = 5 8 / 8 / 8, graded 8
p = 2 7 / 9 / 11 / 13 (the growth the scaling removes). p = 5 O-grid at
n = 32 is still missing (fine container assembly above 4 GB, unchanged).

## Corners: the slip auxiliary space (2026-11-14, second pass)

**Cause.** The vector auxiliary space was `(H1_0)^2`: both Cartesian
components held on the boundary, while a field of `V1_0` only has its
tangential (H(curl)) or normal (H(div)) trace held. The other component of a
boundary field then has to come from the gradient part `grad phi`,
`phi in H1_0`, through `d_n phi`. On a smooth boundary that lifting is
stable (the O-grid was flat); at a corner the two normal traces must match
in an `H^{1/2}_{00}`-like sense, and the discrete decomposition loses a
factor growing with `1/h`. Measured with a dense numpy oracle (exact
auxiliary solves, Galerkin-free: the auxiliary operators rediscretised as in
the module, exact mass inverse as `S0`, multiplicative, condition number of
`B A`), H(curl) p = 2, n = 4 / 8 / 16 (/ 24):

| layout | `(H1_0)^2` | slip | slip, `S0 = s M^-1 s` |
|---|---|---|---|
| unit square | 1.82 / 2.08 / 2.27 / 2.36 | 1.01 / 1.02 / 1.03 / 1.03 | |
| curved patch | 2.39 / 2.85 / 3.22 | 1.02 / 1.06 / 1.11 | |
| curved, graded 8 | 2.48 / 3.13 / 3.55 | 1.05 / 1.47 / 2.71 | 1.09 / 1.13 / 1.13 |
| curved, p = 3 | 2.54 / 2.95 | 1.04 / 1.12 | |
| O-grid (no corner) | 2.05 / 2.68 / 3.35 | 2.12 / 2.85 / 3.60 | (Jacobi `S0`: 1.67 / 1.80 / 1.88) |

H(div) on the square gives the same numbers (the 2D quarter turn).
Ruled out on the way: an extra space of boundary-layer normal functions
`n_b phi_b` on top of `(H1_0)^2` (exact solve: 1.52 / 1.90 / 2.15 on the
square, the truncation costs `h^-1 ||z_n||^2` on the boundary), and the
natural `(H1)^2` with `Pi` truncated to the free DOFs (diverges: the dropped
tangential trace makes `Pi` unbounded, `lambda_max` grows like `h^-1`).

**Fix.** `slip_frames`: per H1 DOF a projector `Q_i` (identity inside;
`d d^T` on the boundary, `d` the unit normal for H(curl), tangent for
H(div), from the patch map at the DOF's Greville point; 0 where two boundary
sides meet with non-parallel tangents, `|t1 x t2| > 1e-8`, i.e. the corners
of the domain, not the patch junctions of a smooth side). The vector space is
`Q (V0)^2`. Its cycle (`SlipVectorCycle`) reuses everything of the scalar
H1 multigrid with natural conditions: level operator `Q (V_k x I) Q`,
transfers `Q P_k Q` per component, smoother a degree-`nu` Chebyshev of the
framed inner Schwarz `Q (S_k x I) Q` with its own bound per level (one
program for all levels), dense inverse of the framed coarsest operator
(`2 n_coarse`, bounded). The frames couple the two components on the
boundary nodes only, so no vector container and no new basis kind were
needed. `Pi` now reads every H1 DOF (the frames select the space).

**Smoother scaling.** With the slip space the remaining growth on graded
meshes is the smoother: `B_M` scaled by one global `lambda_max` damps the
large cells too weakly (curved, graded 8, p = 2: 7 / 9 / 11 / 13). The local
scaling `s B_M s`, `s = sqrt(diag M / diag A)` (`"scaled-mass"`, the
operator's diagonal by coloured probing, `diag M` from the patch blocks of
`SplineMassInverse`), makes it flat (8 / 9 / 9 / 9); it is the factory's
default now. The first pass had measured it only on `(H1_0)^2`, where it
gained 1-2 iterations and was not kept.

Literature: not checked in this pass (Kolev-Vassilevski AMS, El
Akri-Jbilou-Ratnani arXiv 2303.08375, the regular decompositions of
Hiptmair-Pechstein): the cause above is what the measurements show, and the
`H^{1/2}_{00}` reading is a hypothesis consistent with them (flat on the
smooth O-grid boundary, growing only on domains with corners).

## Set-up compile count against the levels (2026-11-14, second pass)

Rule 1 of the perf rules: the compiled programs must not grow with the
levels. Measured on the curved patch, p = 2, fine 8 cells, cold (2 / 3
levels): 51 / 69 before (+18 per level), 31 / 37 after the changes below,
39 / 44 once the smoother reads the diagonal (`"scaled-mass"`), +5 per level.
What was per level and what was done:

- eager `zeros` / `arange` at set-up (container `_initial_dofs`, mesh
  `stores_volumes`, `ConformingPatchTransfer` examples) and the random start
  of `ChebyshevSmoother`'s power iteration (draw, norm, divide): one program
  per size each. Now host numpy or drawn inside the jitted power iteration
  (the same values).
- the eager `_map_jets` of the patch maps (frames, `Pi`, mass scaling):
  primitive by primitive per point count. Now `_jacobian_at` (jitted) on
  points padded to power-of-two buckets, and the frames of all levels in one
  call per patch.
- the coarse H1 levels rediscretised: container preparation per level (sum
  factorisation tables, probes, space tables: 9 programs). Now Galerkin
  (`COARSE_BLOCKS = "galerkin"`): the coarse containers are never assembled;
  iterations unchanged (curved p = 2: 7 / 8 either way).
- the slip cycle's bounds: one program for all levels (`_slip_bounds`).

Left per level (+5, all in the H1 infrastructure, guarded at 6 by
`test_the_set_up_compiles_as_many_programs_whatever_the_levels`): the stored
volume geometry of each coarse patch mesh (2: the layout builds its meshes
with storage), the Galerkin projection of each level (1), the power
iteration of the H1 Chebyshev smoother of each hierarchy (2). The module's
own set-up (frames, `Pi`, mass inverse, slip cycle, bounds) compiles the same
programs whatever the levels (8 / 8, asserted). The benchopt row
(`compiles_setup`, fresh process, curved p = 2, fine container included):
74 / 89 / 104 / 134 before, 63 / 68 / 73 / 93 after at n = 8 / 16 / 32 / 64.
The jump at 64 (+20, not +5) is the fine H1 containers taking the zero
pattern probing of `fast_assembly` (`_jitted_probe_draw` and its eager
`_split_trial` stacking, 14 programs) at that size only: cell-count
dependent, FE infrastructure, open. Removing the last five per level needs
the MG set-up to bound all levels in one program and the coarse meshes to
skip their geometry under Galerkin: MG / mesh changes, not done here.

## Open

- (Closed by the second pass, kept for the record.) **Not flat on a single
  patch (a domain with corners)**: +1 to +3 per
  doubling, decreasing (curved, mass base: p = 2 11/13/16/17, p = 5
  15/17/19/20 at n = 8..64; affine unit square, mass base: p = 2 9/11/13/15,
  p = 3 10/12/14/16). What it is not, measured with exact auxiliary solves
  (numpy oracle, curved p = 2, multiplicative, n = 8/16/32): the H1 cycles
  (same growth exact), the eigenvalue estimate (98-99 % of the true one), the
  Kronecker approximation of the mass (exact `M^-1` base 10/13/16, the same as
  `B_M`), the smoother's strength (symmetric Gauss-Seidel 5/8/11, Jacobi
  Chebyshev 7/8/10: every smoother grows by the same amount). The O-grid
  (five patches, smooth boundary, no domain corner) is flat with every
  smoother (8/8/9 Jacobi, 10/10/11 mass, exact solves, n = 4/8/16). With
  natural conditions the single patch grows less (Jacobi base 10/11/12 at
  n = 16/32/64 against 8/10/13). The lead is the splitting at the corners of
  the domain with the tangential condition on both sides (the auxiliary space
  `(H1_0)^2` and `Pi` there); the per-component scaling `D` is not the cause
  (the affine square, where `B_M` is exact, grows the same).
- **Memory**: the O-grid p = 5 n = 32 case (13k DOFs) is missing for both
  methods because the fine H(curl) container's assembly passes 4 GB, not the
  preconditioner. Measured (`phys_footprint`, one process): n = 16: container
  292 MB, first matvec 448 MB, `Pi` 312 MB, mass inverse 320 MB, scalar H1
  hierarchy + MG 400 / 478 MB, vector 547 / 499 MB, ASP and PCG 596 MB; n = 32:
  container built 1653 MB, then the first operator assembly (the linearised
  blocks of the p = 5 vector family) above 5 GB. Container memory at p = 5 is
  the item to fix (rule 6), outside this module.
- **Set-up time**: 2-8 s per case in a fresh process after the second pass
  (first pass 4-15 s); in one long process the O-grid p = 5 had reached
  80-200 s. To profile.
- The values (pull-back weights, `D`, the bound) are computed on the host at
  construction: a new geometry rebuilds the preconditioner; the refresh in one
  jit (MG refresh rule) is not written.
- 3D (ADS for H(div), AMS for H(curl)) not done: the multipatch sequence is 2D.

## Masses and Hodge operators (`spline_hodge.py`, 2026-11-14, plan P4)

What is built (doc_math solvers page 10):

- `HodgeWeakForm` (physical_models/classical_weakform) for every member;
  `spline_mass(seq, kind, weight, broken)`: the glued mass is the container,
  the broken one the same patch schemes with `broken_extraction` (identity
  gathers, the numbering of `seq.E[kind]`'s rows). `SplineDeRham.container`
  takes an `extraction=` for it (default unchanged).
- Mixed mass `M_{curl,div}[w] = K T`: `T` the quarter turn (signed
  permutation per patch, `w = s (-v_1, v_0)` from `J^-T = R J R^T / det J`),
  `K` the H(curl) container of `TurnedMassWeakForm` (`w (u_1 v_0 - u_0 v_1)`,
  skew). Chosen over a two-space assembly: one existing container, no new
  scheme. `(V0, V2)` (scalar spaces of different degrees) not built: no
  operator of the plan reads it.
- `PatchMassInverse`: `blockdiag(D M_hat^-1 D)`, `D^2 = int w g_cc phi^2 /
  diag M_hat`, broken (CONGA) or glued (`R_avg`). Not a subclass of
  `SplineMassInverse` (that one stays bit-identical for the ASP): same field
  names so `_mass_apply` serves both. Structure host once (1D inverses, the
  Gauss grid per block with `phi^2` weights, `g_cc`, the physical points);
  `refreshed(weight)` recomputes `D` in one jit (`ParametricField` traced, a
  plain function or number static).
- `SplineHodge(seq, weight, conforming)`: `dual_derivative(s, t, v)`
  (`(M_s^pw)^-1 (D^pw P_s)^T M_t^pw v`, or `M_s^-1 D^T M_t v`),
  `div_to_curl(b)` (`P_curl (M_curl^pw)^-1 M_{curl,div}^pw P_div b`, or
  `M_curl^-1 M_{curl,div} b`), each inverse a `cg_lax` with the
  `PatchMassInverse`. `with_weight_params(params)`: the leaf indices of the
  weight's parameters are found once on the host (`weight_leaves`, the
  identity of a shared leaf is lost at a jit boundary), then replaced; the
  `D` of every inverse refreshed. Traceable: a batch of weights is one `vmap`.

Measured (affine T-junction, 2 x 2 cells per patch, p = 2; the tests):

- `c^T M_k[w] c = int w |f|^2` for constants, `w = 1, R`: 1e-13; glue 1e-14;
  `T^T M_curl T = M_div` below 1e-14; `K + K^T` below 1e-15.
- `kappa(B M[R])` broken: H1 1.22, H(curl) / H(div) 1.23, L2 1.13 (`w = 1`:
  exact, `|B M - I|` < 1e-11, the metric is diagonal).
- Hodge of a constant field: exact to 1e-10, 8 PCG iterations, CONGA and
  conforming; dual derivatives adjoint to 1e-9 relative.
- vmap over two weights: equal to two set-ups to 1e-9, a second batch of
  values 0 compiles.
- On a non-affine map (the warped T-junction of the multipatch tests) a
  constant field is not in `V1` (the covariant pull-back of a constant is
  not a polynomial): the constant checks are written on affine maps only.

Per-patch PCG counts of the CONGA mass solves (benchopt `hodge` rows, relative
1e-8, random right-hand side, broken masses with the weight-adjusted Kronecker
inverse), H1 / H(curl) / H(div) / L2 at n = 8, 16, 32 (largest of the three):

| layout | p | w = 1 | w = R (x + 2 off the axis) |
|---|---|---|---|
| unit square | 2, 3, 5 | 1 / 1 / 1 / 1 (exact) | 3-5 / 3-5 / 3-5 / 3-4 |
| curved patch | 2 | 4 / 17 / 17 / 4 | 4 / 17 / 17 / 4 |
| | 3 | 4 / 18 / 17 / 4 | 5 / 18 / 17 / 4 |
| | 5 | 5 / 18 / 18 / 5 | 6 / 18 / 18 / 4 |
| T-junction (warped) | 2 | 4 / 10 / 10 / 4 | 4 / 10 / 10 / 4 |
| | 3 | 4 / 10 / 10 / 4 | 5 / 11 / 10 / 4 |
| | 5 (n = 8/16) | | 5 / 11 / 11 / 5 |
| O-grid | 2 | 5,4,4 / 16,18,20 / 16,18,20 / 5,4,4 | 5,5,4 / 17,18,20 / 17,18,20 / 5,4,4 |
| | 3 | | 6,5,4 / 18,20,20 / 19,20,20 / 5,5,4 |
| | 5 (n = 8/16) | | 7,6 / 21,22 / 21,22 / 7,5 |
Flat in `h` and `p` on the square, the curved patch and the T-junction; the
O-grid's vector members grow mildly (16 / 18 / 20 at p = 2, 21 / 22 at p = 5;
its four transition patches are the most sheared maps). The scalar members
take 3-7 iterations; the vector members 10-22 on curved maps, because the Kronecker blocks are one per
COMPONENT and drop the off-diagonal metric term `(J^-1 J^-T)_{01}` that
couples the two components of a patch (the curved patch's map shears). A
2 x 2 block per DOF pair (the metric's off-diagonal through the same
diagonal scaling) would be the next step if these solves matter; the counts
do not grow, so it is not done. Set-up compiles 16 / 18 / 24 (p = 2 / 3 / 5)
on one patch, 29 / 32 on the T-junction, the same at n = 8, 16 and 32. The
T-junction p = 5 at n = 32 passed 4 GB (the p = 5 vector container
assembly, the known memory item, not the Hodge code).

## Coefficient robustness: `alpha curl curl + tau M`, tau / alpha = 1e-4 .. 1e4 (2026-11-14/15, plan P4)

**Scaling rule (checked, unchanged).** The factory already follows
Hiptmair-Xu for `A = alpha K + tau M`: `B_0` is a cycle on `tau K0`
(`D^T A D = tau K0` exactly), `B_vec` a cycle on `alpha K0 + tau M0` per
component (`auxiliary_forms(alpha, tau)`), and the smoother base `s B_M s`
with `s = sqrt(diag M / diag A)` reads the operator's own diagonal, so it is
local in `tau / alpha` (it tends to `B_M / tau` for a mass-dominated operator
and rescales the large cells otherwise). Nothing else in the preconditioner
depends on the coefficients, and no change was needed. The benchopt datasets
take `tau` (`run_tau` target; `alpha = 1`), the unit tests assert the
counts at `tau = 1e-4` and `1e4` (T-junction, two refinements).

PCG iterations (relative 1e-8, H(curl), factory ASP, multiplicative, fine
`n = 8 / 16 / 32` cells per patch direction, coarsest 4, one process per
case):

| layout | p | tau = 1e-4 | 1e-2 | 1 | 1e2 | 1e4 |
|---|---|---|---|---|---|---|
| unit square | 2 | 7/7/8 | 7/7/8 | 7/7/8 | 7/7/7 | 7/8/8 |
| | 3 | 7/8/8 | 7/8/8 | 6/8/8 | 7/8/8 | 5/7/8 |
| | 5 | 8/9/10 | | 8/8/9 | | 6/7/7 |
| curved patch | 2 | 7/8/8 | 7/8/8 | 7/8/8 | 7/7/8 | 6/8/9 |
| | 3 | 8/8/9 | | 7/8/8 | | 6/7/8 |
| | 5 | 9/9/10 | | 8/9/9 | | 7/8/8 |
| curved, graded 8 | 2 | 8/9/9 (H(div) 8/9/9) | | 8/9/9 | | 7/7/9 (H(div) 7/7/9) |
| | 5 | 9/10/11 | | 9/10/10 | | 8/8/9 |
| T-junction (warped) | 2 | 8/8/8 | 8/8/8 | 7/8/8 | 8/8/8 | 8/8/9 |
| | 3 | 8/9/9 | | 8/8/8 | | 7/8/8 |
| | 5 | 9/10/11 | | 8/9/10 | | 7/9/8 |
| O-grid | 2 | 11/11/11 | 11/11/11 | 10/11/11 | 8/9/9 | 8/8/8 |
| | 3 | 11/12/12 | | 10/11/11 | | 8/8/8 |
| | 5 (n = 8/16) | 12/13 | | 11/12 | | 8/8 |
| O-grid, graded 8 | 2 | 11/13/13 | | 11/12/12 | | 7/8/9 |
| O-grid, H(div) | 2 | 11/11/11 | | 10/11/11 | | 8/8/8 |

Large `tau` on the curved patch, `n = 8 / 16 / 32 / 64`: `tau = 1e3`
7/8/8/8, `1e4` 6/8/9/9, `1e6` 6/6/6/7. At large `tau` the coarse levels sit
in the mass-dominated regime (`tau h^2 >> 1`, few iterations) and the fine
ones leave it as `h` decreases: the counts rise to the `tau = 1` plateau and
stop there (the `1e4` row is flat from 32 to 64), the pre-asymptotic rise
of a bounded count.

Reading: bounded in `tau` over eight decades at p = 2 and 3 (at most +1
between the extreme `tau` and `tau = 1`, flat in `h`). At p = 5, small
`tau` adds +1 per doubling on the domains with corners (square, curved,
graded, T-junction: 9/10/11 at `tau = 1e-4`), while `tau = 1` is +0..1 per
doubling and the O-grid +1 from 8 to 16. Variant study (unit square,
p = 5, tau = 1e-4, n = 8 / 16 / 32; `sweep_nu`-style runs, one process each):

| H1 sweeps `nu` | V1 smoother Chebyshev degree | PCG |
|---|---|---|
| 2 (default) | 3 (default) | 8 / 9 / 10 |
| 4 | 3 | 7 / 8 / 9 |
| 2 | 6 | 5 / 6 / 6 |
| 4 | 6 | 5 / 5 / 5 |

So the growth is the V1 smoother (degree 3 of `s B_M s A` on
`[lambda / 30, 1.1 lambda]`), not the scalar H1 cycle (a first guess,
refuted: doubling `nu` gains one iteration and keeps the growth). With
`tau -> 0` the smoother must damp the high-frequency part of `curl curl`
alone, whose spectrum under the mass-based `S0` widens with p. Degree 6
makes p = 5 flat and lower (5 / 6 / 6) for twice the smoother products.
Not made the default: the first pass measured degree 6 at p = 2 as 1-2
iterations for twice the cost, and a degree rule (for example `3` for
p <= 3, `6` for p = 5) needs the full layout x tau sweep at p = 5 first;
`spline_auxiliary_space(chebyshev_degree=6)` is the option today
(decision for the user).

## The flux-aligned meshes: strips in the H1 cycles, set-up programs (2026-11-16, plan P5)

Layouts: plasma `FluxAlignedMesh.to_derham()` on JET and ITER (14 patches,
segment interfaces, O-grid core, cells of aspect 30-110 in the SOL and the
X-point layer); benchmark family plasma `benchmarks/spline_derham_flux`
(`benchmark_utils/flux_derham.py MACHINE P REFINES KINDS SMOOTHER`). PCG to
`1e-10` (Poisson, Dirichlet) or a relative `1e-8` (H(curl) / H(div), random
right-hand side); `n` cells per knot span per direction; coarsest level the
knot spans; Galerkin coarse levels.

**A measurement error first.** The rows of 2026-11-15 labelled "strips" were
cell closures: the script's command line did not pass the smoother (fixed,
plasma 28884bf). Every strips number below is from 2026-11-16.

H1 multigrid V(2, 2), Poisson, iterations at `n = 2 / 4 / 8`:

| machine, p | cell closures (Chebyshev) | `CellStrips` multiplicative |
|---|---|---|
| JET, 2 | 34 / 50 / 70 | 4 / 5 / 5 |
| JET, 3 | 38 / 53 / 68 | 4 / 4 / (n = 8 over 4 GB before the set-up fixes) |
| ITER, 2 | 36 / 53 / 71 | 4 / 5 / 6 |
| ITER, 3 | 40 / 52 / 68 | (4) / 4 / |

Strip variants, JET p = 2 (`n = 2 / 4`): default `CellStrips` 4 / 5,
`max_cells = 32` 4 / 4, axis-0 strips 6, no halo 5, per-patch lines of 32
cells in both directions (the removed `PatchLines`) 12 / 15, one direction
only 16-27. The strips go through the segment interfaces; the per-patch
lines stop at them, which is where they lose.

ASP (factory defaults, its two H1 cycles with the given smoother; the
vector cycle needs a Chebyshev smoother, so "strips" is Chebyshev over the
additive strips with multiplicity scaling), JET p = 2, `n = 2 / 4`:

| member | H1 cycles on cell closures | on strips |
|---|---|---|
| H(curl) | 26 / 41 | 16 / 16 |
| H(div) | 27 / 42 | 16 / 16 |

Flat with the strips. The remaining 16 (against 7-11 on the synthetic
layouts) is not studied yet; the multiplicative strips cannot enter the
vector cycle (`SlipVectorCycle` smooths with a Chebyshev of a framed
additive inner smoother).

**Set-up and compiled programs** (JET p = 2, strips, one cold process per
row, rows of the benchmark):

| row | before: set-up s / programs | first pass | second pass |
|---|---|---|---|
| H1 MG, n = 2 | 38 / 145 | 8.6 / 76 | 5.0 / 55 |
| H1 MG, n = 4 | 42 / 185 | 9.3 / 81 | 6.1 / 56 |
| H1 MG, n = 8 | 60 / 244 | 13.0 / 85 | 11.0 / 60 |
| ASP H(curl), n = 2 | 45 / 246 (220 s / 262 the day before) | 23 / 172 | 12.5 / 82 |
| ASP H(curl), n = 4 | 64 / 291 | 28 / 176 | 17.3 / 85 |

Iterations unchanged (4 / 5 / 5, 16 / 16). Cold solve (the compilation of
the PCG + multigrid program): H1 3.1 / 5.0 / 7.0 s, ASP 3.3 / 8.0 s.

What it was, measured by compile sites (`jax_log_compiles` with the stack)
and cProfile:

- the V1 container's cell geometry (`cell_family.cell_points`) evaluated the
  reparametrised map `F o phi` traced as a whole, one program per patch
  shape: 99 s of the 114 s container. Now
  `ReparametrisedMapping._chained_jets`: `phi` is affine per cell with a
  diagonal Jacobian, `d^a (F o phi) = prod phi'^a (d^a F)(phi(y))`, the
  base field's jets on the host through its padded program (equal to 1e-15);
- the ASP's own Jacobians (`_jacobians`, Hodge `_map_grid`,
  `orientation_signs`) read the patch maps padded (`padded_fields`): 2 map
  shapes on JET instead of 14;
- the stored volume geometry of every patch mesh and level
  (`_volume_geometry_batched`, `_stored_volume_weights_and_centroids`, the
  mesh as argument: 2 programs per mesh) now from the map's jets on the host
  (`mesh._host_volume_geometry`, equal to 3e-16), which also fills the cell
  family's geometry cache;
- `utils/padded_batch.padded_call`: set-up batches in chunks of
  `MAXIMUM = MINIMUM = 256` points (one program whatever the size; first
  pass 4096 with the buckets below it). A bicubic field's first jets: 0.11 s
  to compile each length, 0.34 us per point in chunks of 256 against 0.21 us
  in chunks of 4096; `FieldSpace.jets` and `mapped_points` use it;
- second pass: the ASP's Jacobians from the field map's first jets (the
  programs the cell geometry compiled; `jacfwd` of the map was 2 s), the
  sum-factorisation probe's physical points through `mapped_points` and its
  axis tables only when read, the vector-element variables' zeros and ones
  on the host, their Dirichlet datum check on padded lengths;
- eager operations that compiled once per size, now on the host:
  `ExtractionOperator.left_inverse`, `gather_global`, the indexing of a
  concrete jets result (`mapped_points` of a reparametrised map,
  `FieldSpace.evaluate`), the zero-pattern split of `fast_assembly`, the
  spline prolongation's broadcast.

Still per level: the Galerkin projection (`projection._project_all`, 1)
and, in the ASP's Chebyshev cycles, the power iterations (2). One-time at
JET n = 8: the zero-pattern probing of `fast_assembly` (3). Guards:
`test_the_set_up_and_solve_compile_as_many_programs_at_two_refinements`
(H1 MG solve and ASP set-up, fine 4 then 8: equal counts) and
`test_the_set_up_compiles_as_many_programs_whatever_the_patch_shapes`.

**Solve.** Warm, the cycle is cheap: JET p = 2, `n = 4` (18 404 DOFs) 0.11 s
for 5 iterations, 17 ms per V-cycle, 0.5 ms per matvec; `n = 8` (70 344) 0.4
to 0.5 s for 5 iterations, 56-72 ms per V-cycle, 1.7 ms per matvec (the
Lagrange cell-list chain: 0.068 s per iteration at JET r3). The cold
`solve_s` of the rows (3.5 / 5.1 / 8.0 s) is the compilation of the PCG +
multigrid program (multiplicative sweeps by colour groups, `SweepGroups`,
unrolled per colour, one copy per level). Remaining set-up time at `n = 8`
(13 s): the containers of the four levels (about 3 s each: the fast-assembly
plan, `_probe_form` 3.7 s on the finest, and the cell geometry). Memory at
`n = 8`: 3.6-4.0 GB peak footprint (H1, p = 2); p = 3 at `n = 8` passed 4 GB
before these changes.

## The V1 smoother's Chebyshev degree at p = 5, small tau (2026-11-16)

Sweep on every synthetic layout (benchopt `run_degree`, CLI
`benchmark_utils/spline_derham.py LAYOUT KIND P N GRADING TAU DEGREE`, one
process per case), H(curl), factory ASP, `tau = 1e-4` unless said, PCG
iterations at fine `n = 8 / 16 / 32`:

| layout | p | degree 3 (default) | degree 6 |
|---|---|---|---|
| unit square | 5 | 8 / 9 / 10 | 5 / 6 / 6 |
| curved patch | 5 | 9 / 9 / 10 | 6 / 7 / 9 |
| curved, `tau = 1` | 5 | 8 / 9 / 9 | 6 / 7 / 8 |
| curved, graded 8 | 5 | 9 / 10 / 11 | 6 / 8 / 9 |
| T-junction | 5 | 9 / 10 / 11 | 6 / 7 / 8 |
| O-grid (n = 8 / 16) | 5 | 12 / 13 | 11 / 12 |
| unit square | 4 | 7 / 8 / 9 | 4 / 5 / 5 |
| T-junction | 4 | 8 / 9 / 10 | 5 / 6 / 6 |
| curved patch | 2 | 7 / 8 / 8 | 5 / 6 / 6 |

Degree 6 lowers every count by 2-3 but does not make p = 5 flat: the curved
patch, the graded patch and the T-junction still gain about one iteration
per doubling (only the affine square is flat, as in the first study). The
solve time is the same or higher (twice the smoother products: curved p = 5
n = 32 1.9 s against 2.2 s, T-junction 3.6 s against 4.1 s). Decision: the
degree rule (3 up to p = 3, 6 from p = 4) is NOT adopted; the default stays
3 and `chebyshev_degree=6` remains an option. The growth at p = 5 and small
`tau` on curved maps is then not the smoother's degree alone; open.

## `Pi` grouped by orientation (2026-11-16, P6)

The blocks of `SplineVectorInterpolation` (one per patch and component, turned so that axis 0 is
the histopolated one) were padded to ONE shape. On a layout of long thin patches (JET aligned
region: about 228 x 26 target DOFs per block at p = 2, n = 4) the two components of one patch turn
opposite ways, so every block padded to 228 x 229: 5x the work and the weights' memory. The
blocks are now grouped by orientation (`T0 >= T1` or not), each group padded to its own shape
(`_PiGroup`); a structure group, at most two, whatever the refinement. JET H(curl) p = 2 n = 4
(36k DOFs): `Pi` 94 -> 14 ms, `Pi^T` 126 -> 15 ms, one ASP application 306 -> 134 ms, weights
175 -> 34 MB. A banded form of the 1D inverses (their entries decay geometrically: half-width 20
at 1e-15 for t = 228) was measured slower (slice sums 3x the dense product) and dropped: the
dense 1D inverses were not the cost.

## Memory at n = 8: the set-up H1 cycles on sparse matrices; `Pi` grouped by shape (2026-11-17)

- JET H(curl) p = 2 n = 8 (140k DOFs) was killed at 6.4 GB. The two H1 hierarchies of the ASP
  held their containers' per-quadrature-point tables (about 10x the nonzeros of the matrix) for
  the whole solve. `MG.with_matrix_levels(finest_only=True)` (multigrid.py) reads the finest
  level's operator off its blocks once (`Level.csr`) after the set-up and keeps it as a
  `MatrixLevel` (transfer/sparse.py); the smoother states and coarse factors are kept, the
  Galerkin coarse levels already hold no tables. `MatrixLevel` now keeps the constrained
  (Dirichlet) DOFs of the level it replaces (the cycle zeroes its corrections there, as on the
  scheme level), stores rows of about one length as ELLPACK (a gather and a row sum, no
  scatter) and sorted COO otherwise. A matrix level has no scheme: no relinearise or refresh
  afterwards. One cycle equals the
  scheme cycle to 1e-15 (test).
- `Pi` groups its blocks by their exact shape (no padding): the shapes
  are those of the layout's patches (16 on JET, the same at every refinement). JET n = 4:
  `Pi` 14.4 -> 2.0 ms, `Pi^T` 16.2 -> 2.0 ms. A single sparse matrix for `Pi` was not built: its
  patch blocks are dense (the dense 1D histopolation / collocation inverses, up to 229 x 229 on
  JET), so the assembled matrix would have `T0 T1 S0 S1` entries per block.
- Rows (`benchmarks/spline_shifted_flux`, maxwell below, field), peak = guard phys_footprint:

| n | DOFs | its | set-up s | cold solve s | warm solve s | peak MB, before -> after |
|---|---|---|---|---|---|---|
| 2 | 9 938 | 26 / 26 | 16.8 -> 18.0 | 3.7 -> 2.8 | 0.86 -> 0.95 | 1 321 -> 1 091 |
| 4 | 36 606 | 31 / 31 | 21.4 -> 21.3 | 9.3 -> 8.2 | 4.1 -> 4.5 | 1 897 -> 1 417 |
| 8 | 140 294 | killed / 43 | - / 37.6 | - / 31.2 | - / 26.5 | killed at 6 420 -> 5 890 |

- One ASP application at n = 4 (ms, before -> after): operator 3.6 -> 3.7, V1 smoother
  13.6 -> 14.9, scalar H1 cycle 21.2 -> 25.2, vector H1 cycle 16.7 -> 21.0, `Pi` 14.4 -> 2.1,
  `Pi^T` 16.2 -> 2.0, whole application 130 -> 119. The cycles on matrices are not faster than
  on the containers' tables (the strip smoother dominates them).
- What is left at n = 8: the strip factors of the H1 cycles (dense `99 x 99` per strip, about
  10 KB per DOF and per hierarchy, 177 MB per hierarchy at n = 4) are the largest set-up
  storage; the n = 8 process peaks at 5.9 GB (its own lifetime counter reads 6.1 GB).
- Strip factors in single precision (`Schwarz(..., precision="float32")` in the plasma
  benchmark's `strips()`): iterations unchanged (31 / 43 at n = 4 / 8), warm solve 4.5 -> 3.3 s
  (n = 4) and 26.5 -> 18.3 s (n = 8), the n = 8 process's own peak 6.1 -> 5.9 GB.

## Removed switches (2026-11-18)
- `MATRIX_LEVELS` and `PI_GROUPS` (`"orientation"`, the first grouping kept to
  compare) are gone: nothing set them, and the kept choices are the measured
  winners above (matrix levels once set up; groups by exact shape, the
  orientation padding was 5-12x on JET). Architecture audit, axis 8.
