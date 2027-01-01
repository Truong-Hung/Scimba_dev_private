# mapping: B-spline geometry and G^1 gluing

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## B-spline geometry (`bsplines.py`, `bspline_fitting.py`, 2026-10-12)

### 2026-11-13: the 1D tools moved to `scimba_jax.splines`
- Knot vectors, Greville, the A2.3 kernel (`local_basis`), `basis_entries`,
  `basis_matrix`, Boehm's `insert_knot` and `join_knots` now live in the core
  package `scimba_jax/splines` (its NOTES); `bsplines.py` keeps the curves and
  surfaces and re-exports those names. `bspline_gluing._greville` /
  `_multiplicity`, `field_mapping._restrict` / its Bernstein table and
  `bspline_fitting._gram` became `splines.greville` / `multiplicity`,
  `restrict`, `bernstein_to_monomial`, `gram_matrix`. Same bits (3283 arrays
  compared). The sections below keep their history; read "the module" as the
  pair `bsplines.py` + `splines/`.

### Why a second B-spline module
- `linear_approximation/basis/analytic_bases.py` has B-splines as a
  finite-element basis: open uniform knots only, one per span of a structured
  mesh, evaluated through a Bernstein extraction built with scipy. The
  geometry of a flux-aligned tokamak mesh (Tokamesh, Inria RR-9230) needs
  what that basis does not carry: non-uniform knots (data parametrised by
  arc length), periodic directions (closed flux surfaces), curves and
  tensor-product surfaces as maps, knot insertion, least-squares fitting.
- First user: the C^1 flux-aligned meshes of scimba-plasma-dev (plan in its
  `docs/flux_mesh_plan.md`).

### Evaluation
- Algorithm A2.3 of Piegl and Tiller (basis functions and derivatives on the
  span), vectorised over the parameters: the loops run over the degree, so
  the traced graph grows with `p^2`, not with the number of points. No
  powers (`x ** k`), only products and quotients of knot differences.
- The denominators are differences of knots enclosing the span
  `[t_k, t_(k+1))`, never zero once `_find_span` has picked a non-empty span.
  The span is the right-continuous one (`searchsorted(side="right") - 1`),
  clipped so that `t = 1` falls in the last span: the convention of scipy's
  `BSpline`, which the tests compare against.
- Derivatives above the degree are returned as zeros rather than refused, so
  that a caller asking for `p + 1` derivatives gets the right shape.

- Compiled per call (2026-11-01): `_local_basis_kernel`, `_curve_kernel`
  and `_surface_kernel` are module-level `jit`s, and a concrete call pads its
  parameters, knots and control points to a few lengths
  (`utils/padded_batch.py`). Eager, the basis compiled op by op for every
  new length (0.35 s per new shape, against 0.07 s for the whole kernel):
  1600 compilations in building the JET flux-aligned mesh, 85 -> 58 s for
  the set-up of its C^1 space. Padded knots and control points are never
  read: the span is clipped below `n_basis`, which the kernels take as a
  traced value (one program for every spline of a padded size).
- Padded field spaces (2026-11-01): `FieldSpace.padded` pads every knot
  vector (or breaks) to `bucket(len, 32)` by its last entry and the
  coefficients by zeros, and keeps the true knot counts as a child
  (`knot_counts`): spans (B-spline) and cells (other kinds) are clipped to
  the true counts, so the padding is never read. `FieldSpace.jets` on
  concrete points uses it (with the points padded) in one compiled call,
  and `padded_fields(tree)` pads every `FieldPatchMapping` of a pytree
  (used by the continuity `map_jets`). Without the padding a compiled
  `jets` was worse than eager: the 27 pieces of the JET flux block mesh all
  have different knot vectors (restrictions of the glued surfaces), 27
  programs 2.4 s against 53 eager ops 0.6 s. With it: `map_jets` 12 -> 3
  programs (4 map structures x lengths -> 1 x lengths), set-up 21.9 ->
  19.5 s on JET spline refine 1, E and operator bitwise equal.
  The padded map is kept per patch space (`_padded_map_arg`): rebuilt at
  every call, the tree walk cost 7 s over the 3574 interface calls of the
  HB set-up (32.4 s against 27.8 s kept). A smaller point minimum for
  `map_jets` (32) trades evenly: HB 27.8 -> 26.5 s (its 3574 calls run on
  fewer points), spline 19.5 -> 20.8 s (more programs); kept at 256.

### Periodic directions
- A periodic direction keeps its `n` distinct control points and stores the
  extended knot vector (`n + 2p + 1` knots, `t_p = 0`, `t_(n+p) = 1`, the
  breakpoints repeated with period 1). Evaluation appends the first `p`
  control points (`_wrapped`) and brings `t` back to `[0, 1)`. Storing the
  `n` points rather than `n + p` keeps the seam constraint structural: there
  is no duplicated point that a fit or an optimiser could move apart.
- `clamped` turns a periodic curve into an open one (knot insertion at 0
  and 1 up to multiplicity `p`): what a Bezier extraction or a cut at an
  X-point needs.

### Pytree layout
- Control points and knots are floats, hence children (`scimba.xp` arrays);
  the degree and the periodic flags are Python values, hence aux data.
  Knots as children let a batch of patches with different knots share one
  compilation; `searchsorted` on a traced knot vector is fine.
- `insert_knot`, `basis_matrix` and the fitting are set-up code in `numpy`.
- `insert_knot` takes a `u` within `1e-14` of an existing knot (times the
  parameter length, at least 1) for that knot and raises its multiplicity
  (2026-11-02). The multiplicity was counted with that tolerance but the span
  search was exact: `u = nextafter(1/6, 0)` was searched in the span before
  the knot 1/6 while counted as a repeated knot, the algorithm then mixed
  two spans and the curve moved by 0.46 on a unit curve. A `u` at
  `1e-12` from a knot was always exact (a legitimate near-double knot, which
  evaluation tolerates). The callers' own `isclose(atol=1e-14)` counts agree
  with the snapping tolerance.

### Fitting
- `fit_curve` solves the normal equations with the exact constraints by a
  KKT system (Lagrange multipliers): the end points and end tangents of the
  isolines are what the C^1 gluing imposes, so they must hold exactly, not
  as a heavier weight.
- `fairing` is relative, `mu trace(D^T W D) / trace(E)`, the convention of
  the reconstruction code of scimba-plasma-dev: an absolute weight depends on
  the units and on the number of points. Measured on a noisy `sin(3t)` with
  60 points and 15 cells: 0.1 divides the bending energy by 8 (1137 to 137)
  and brings the curve closer to the truth (0.0294 to 0.0270); 1e-3 changes
  it by 6 %.
- `angle_parametrize` is the parametrisation Tokamesh uses for the closed
  surfaces of the core (polar angle about the magnetic axis), the others the
  classical uniform, chordal and centripetal ones.
- `fit_surface` is sparse (`scipy.sparse`, `splu`): a flux resampled on a
  fine grid has 10^3 to 10^4 control points, too many for a dense normal
  matrix. The thin-plate energy is `E = A + 2B + C`, Kronecker products of
  1D Gram matrices (Tokamesh eq. 26-28), each term scaled by the physical
  lengths of the box (`lengths`) so that it is the energy of the physical
  second derivatives: on a box twice as tall as wide, the parametric energy
  would penalise the vertical curvature four times too little.
- Fairing also fills the cells without data. A fixed-boundary flux is known
  only inside the wall, and the grid of the spline is a box around it.
  Measured on a quadratic-plus-sine field known inside an ellipse, 1e-6 of
  fairing: 7e-6, 1.7e-6, 2.3e-7 inside for 20x30, 40x60, 80x120 cells, the
  fill outside bounded by the field's size, 1 s per fit. Without fairing the
  system is singular and `splu` says so, turned into a `ValueError`.
- `fit_surface_on_grid`: gridded data (an EQDSK flux fills its box) make the
  least-squares fit separable, two 1D solves. Measured on MAST-U's EQDSK
  (8 mm grid, 118 000 control points at the grid's step): 31 s for the
  sparse `fit_surface`, under a second here. The regularisation is each
  direction's bending energy, not the thin-plate one (which does not
  separate): it only has to make the systems regular, a cubic spline on the
  grid's own cells having two more functions per direction than the grid
  has points.
- Trap: `np.einsum("ai,ijd,bj->abd", ...)` without `optimize` runs the
  four-index loop (1.7e10 operations on a 257 x 513 grid, 23 s); two
  successive products take 0.6 s.
- `loft_surface`: the curves and the end cross derivatives share one space in
  `t`, so the conditions hold control point by control point and the system
  is the same small square one in `s` for every column (Tokamesh eq. 58-65,
  any number of elements). It is square on purpose: one curve per
  breakpoint plus the two end derivatives is exactly the dimension of a
  cubic space in `s`; a mismatch is refused rather than solved in the least
  squares sense, which would silently move the imposed curves.
- `join_curves` / `join_knots`: clamped pieces laid end to end with
  multiplicity `p` at each joint, the joined curve `C^0` there. A separatrix
  is one curve with corners at its X-point (two passes for a SOL: leg, core
  loop, leg); the surfaces next to it must live in the same space to be
  lofted with it, and they stay smooth through `JoinConstraint`.
- `JoinConstraint(t, order, ratio)` imposes the right limit equal to `ratio`
  times the left one, a linear condition. `ratio = 1` is `C^1`; measured on
  JET's SOL, `C^1` across a joint between a 7 cm leg and an 8 m loop forced
  the parametric speed to jump tenfold inside one cell and the fitted
  surfaces looped. With the ratio of the two pieces' speeds the direction
  stays continuous (`G^1`), the speed changes.
- `reverse_curve` of a periodic curve: the reversed extended knot vector
  numbers the basis from the other end, so the control points are reversed
  then rolled by `+p` (`P'_m = P_((n + p - 1 - m) mod n)`); rolled by `-p`
  the curve was off by 1.05 on a random test.
- `split_curve`: the cut knot inserted up to multiplicity `p`, then each
  side keeps its control points and its knots rescaled to `[0, 1]`. A
  tokamak leg bounds two patches (the SOL's and the private region's) that
  end at different targets: the shorter is cut from the longer, so the leg
  is the same curve on both sides (two separate fits of the same points
  differed by 0.05 mm on JET).
- `DirectionConstraint(t, normal, order)`: `normal . C^(order)(t) = 0`, the
  direction of a tangent without its length (G^1 between two curves asks no
  more). It couples the coordinates, so the fit then solves one system for
  all of them (`_fit_coupled`, unknown `i * d + k`). Imposing the full
  tangent instead meant guessing the parametric speed; on a tokamak SOL
  surface a wrong guess sent the curve 50 cm off.
- The constraint rows are scaled to unit norm before the solve: a derivative
  row is about 3 / (knot step), 1e4 in refined cells, and the conditioning
  test read that scale as a singular system.

## G^1 gluing (`bspline_gluing.py`, 2026-10-13)

- The interfaces are declared by whoever built the patches (which edge meets
  which, and which way): `edge_interface` only finds the change of parameter
  from the edges' ends (Newton projection). A first version searched every
  pair of edges geometrically: over 10 minutes on 8 patches (eager JAX
  evaluations per pair), fooled by closed edges (two parameters at the seam)
  and by edges a fraction of a millimetre apart. Tokamesh does the same: the
  Reeb graph gives the neighbours.
- T-junctions are cut (`split_junctions`): with one edge a sub-curve of the
  other, the control points next to the junction could not be glued without
  breaking the longer patch's smoothness through it; cut, the junction is a
  vertex and every interface joins two whole edges.
- Exact `G^1` along a whole interface needs one ratio between the two
  sides' cross derivatives (with a ratio per control point the cross product
  of the two derivative splines does not vanish between the control
  points); `glue_g1` uses the bisector of the two sides' directions and the
  geometric mean of their lengths, then one constant per side.
- The ends of an interface are glued too, the control point next to the
  corner moved with every point coincident with it in other patches
  (union-find over the matched edge control points): leaving them, while
  the neighbours took the common ratio, kinked the lines next to the corner
  (measured on ITER: the X-point layer's slit went from 52 to 105 degrees).
  Two ends of a closed interface can be one point: the shift is taken from
  the current position, else it was applied twice.
- Priority: an interface glued first keeps its control points (placed or
  rested on); a later one at the same vertex places its free side from them
  with its ratio, still exact. A periodic seam goes first, so the interfaces
  ending on it follow it.
- Singular vertices (X-points): within `radius` nothing is glued. With a
  radius of a tenth of the X-point layer (1.6 cm on ITER) the unglued control
  points left 10 to 17 degrees up to 10 cm away (each one spans four cells);
  with the X-point alone (and `refine_corners`, five levels), 0.07 degrees at
  most beyond 1 cm on ITER and JET, no fold.
- Decoupled corners and pairs left by count (2026-11-09, plasma "X-point
  corners on the knots"). With the cells on the knots, every level of
  `refine_corners` is a graded row of cells along the whole patch (cap cells
  of aspect 2649 at the axis), and a radius grown against folds left the pair
  next to the corner pair as well: its control point acts on two spans, the
  second cell's edge was kinked (9 to 90 degrees). Of a clamped cubic, the
  point next to the corner on both lines (the "twist" point) is shared by the
  first pairs of the two lines at the corner: the first line places it, the
  second is kinked or folds. `refine_corners(decouple=True)` raises the knot
  ending the corner's span to multiplicity 2 (exact): the first two pairs act
  on that span only, the third one on no other line; `glue_g1(singular_pairs=2)`
  leaves those two by count, so the loss is in the corner's own cell
  (`tests/test_jax/mapping/test_bspline_gluing.py`: G^1 to 1e-4 degrees past
  the span, unchanged in it). No fold at the default radius on JET, ITER,
  MAST-U, with no corner level at all.
- One ratio per line (`chained`, 2026-11-09). Across a regular vertex of
  valence 4 the two cells on each side of a line share the derivative along
  it (C^0 trace), so a C^1 field there needs the same ratio on the two
  interfaces of the line; each interface took its own median (JET's X-point
  slit 0.338 against the core seam's 1 on the rows the seam had placed,
  MAST-U's two ring interfaces 6.8e-6 apart). `chained=True`: an interface
  whose pairs are already placed on both sides by earlier ones takes their
  ratio (the free pairs' constants rescaled, their product kept). Off by
  default: the meshes and layers made before keep their geometry.

## Analysis-suitable G^1 (`analysis_suitable.py`, 2026-11-03)

- Why: at an extraordinary vertex (valence 3, 5, 6...) the constant-ratio
  gluing of `glue_g1` cannot exist (across edge `e_k` it forces `e_(k-1)`
  parallel to `-e_(k+1)`), and curved patches built otherwise (Coons on
  curved edges, moved inner control points) are classified `general` by
  `interface_gluing` and refused by the C^1 builder (probe of track A4:
  defects 6e-4 to 2e-3, `|C E|` 4 to 9 with `gluing="exact"`, or 25 DOFs
  locked). `make_analysis_suitable` moves the coefficients near the
  vertices to the closest analysis-suitable geometry.
- Formulation: per interface `alpha_a = 1 + d s`, `alpha_b` linear, `beta`
  quadratic, the identity `alpha_a N_b - alpha_b N_a - beta T = 0` sampled
  at `p_t + 2` Gauss points per span (exact: degree `p_t + 1`), bilinear in
  (coefficients, data). Plus `beta = alpha_a beta_b - alpha_b beta_a` with
  `beta_a = f s`, `beta_b` linear (three equations bilinear in the data).
  Without them, measured on a 45-patch split star: constraints at 1e-13 and
  the definition's defect at 4e-7, on interfaces where `alpha_b` came out
  nearly proportional to `alpha_a` (a quadratic `beta` not of that form).
  The defect reported (`analysis_suitable_defect`) is measured on the
  definition (four linear functions, nonlinear least squares), not on the
  solver's own form.
- Linear constraints (`C^0` across moved interfaces, fixed traces, frozen
  sides next to patches that stay: trace and normal derivative) are
  eliminated once (`x = x0 + Z w`, `scipy.linalg.null_space`).
- Solver. Phase 1: Gauss-Newton on the constraints, steps of least metric
  norm, backtracking on `|c|^2`; quadratic. Phase 2: SQP with the exact
  Hessian of the Lagrangian (cross terms only: the constraints are
  bilinear), every trial projected back by phase 1 (chord iterations on the
  base point's step map, Newton when the residual stops halving), accepted
  on a decrease of the distance, an adaptive Levenberg weight on the data's
  steps. Measured: the plain SQP (no projection) diverged on the valence-5
  Coons star (residual 1e6); undamped steps along nearly flat data
  directions left the constraints by 1 and needed many projections; a
  proximal weight on the data in the SQP Hessian made it linear and slow.
- Start of the data: `alpha` interpolating `det[N, T]` at the interface's
  ends (Kapl, Sangalli and Takacs), `beta` by linear least squares. The
  definition's own fit put a root of `alpha_a` inside the interface on a
  perturbed star (`d = -2.08`) and the restoration crawled. An interface
  already analysis-suitable keeps its fitted data (else the polynomial
  image moved by 1.6e-12).
- Not convex: the restoration's metric picks the basin. The weight of the
  splitting unknowns `f, q0, q1` is tried at 1e-8 and 1e-2 and the closest
  result kept; measured distances differ by up to 2.5 between weights,
  either way. A minimum can have an interface with `alpha_b` proportional
  to `alpha_a` (lower-degree data): the C^1 space is then larger than the
  bilinear star's (5 bubble 110 / 108 against 108 / 106; vertex ranks still
  `nu + 3` and 6).
- Measured (stars, single bicubic Bezier patches, boundary fixed, relative
  deviation, min scaled Jacobian before / after): 3 Coons 2.9e-4 0.730 /
  0.731, 5 Coons 3.2e-4 0.746 / 0.746, 6 Coons 1.1e-3 0.673 / 0.673,
  3 bubble 4.6e-3 0.713 / 0.711, 5 bubble 3.4e-3 0.912 / 0.920, 6 bubble
  4.2e-3 0.825 / 0.828; defect after 1e-16 to 1e-13; under a second each.
  Spoke curves fixed exactly as well (5 Coons): 5.0e-4.
- Patches of several spans: the data stay linear along each whole macro
  interface (the classifier's requirement). Coons star with a knot at 1/2
  (C^2 or C^1 there): deviation 3.0e-4 / 2.7e-4 (more freedom than one
  span, 3.2e-4), hb1 on 2 x 2 cells then has the bilinear star's space.
- `ring=0` with frozen neighbours is infeasible on a 2 x 2 split star
  (restoration stops at 3e-2): the vertex patches alone are over-determined.
  `ring=1` (default) solves it. Valence 3 split 3 x 3 (27 patches, 12
  moved), the vertex patches' outer sides kept exactly: deviation 1.2e-2,
  SJ 0.730 / 0.768, 2.8 s; kept by a penalty (`soft_weight` 1e4): moved by
  5.9e-5.
- Cost: dense SVDs of the constraint Jacobian (an SVD per Newton step):
  20 moved patches (572 unknowns) 5 s per start. Fine for the patches
  around a few vertices; a tokamak mesh treats each vertex's patches only.
- `polynomial_image(macro, P)`: `P o G` with `G` analysis-suitable keeps
  `G`'s gluing data (`d_n (P o G) = DP d_n G`); with bilinear `G` and `P` of
  total degree 3 the patches are exactly bicubic (defect 2e-16). The exact
  alternative when one chart covers the vertex.
