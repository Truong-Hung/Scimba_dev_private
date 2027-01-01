# linear_approximation/basis: Shared interface, analytic bases, DOF maps, kernels, periodic factor

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Shared interface (`general_bases.py`)
- `GeneralBasis.mesh` is `dynamic()` (a node of the tree whatever it holds).
  A mesh without storage and with an identity mapping has no array leaf, so
  the automatic classification sent it to the `aux_data`, where the rebuilt
  tree shares the object: a scheme built inside a trace (`request_storage`)
  then filled the original mesh with tracers (`UnexpectedTracerError`, two
  `no_hybride`/NO examples). The hand-written flatten it replaced always made
  it a child.
- `dof_layout` is optional: an element whose count identifies it (Q_k, RT_0)
  lets its `DofMap` infer, as it always has. One with interior DOFs (RT_k,
  k >= 1) must declare: no arithmetic on `nb_basis` can tell a face DOF from
  an interior one, and they glue differently.
- Spline fields (`spline_regularity`, `spline_order`, `spline_kind`) are
  declared: `nb_basis` is `(p+1)^dim` whatever the continuity,
  so the DOF count (governed by the continuity) cannot be recovered from it.
  Only the spline DOF maps read them. `spline_order` and `spline_kind` exist
  for the de Rham spaces: a scalar map recovers p from `nb_basis`, a vector
  one cannot (a sum of anisotropic tensor products, `2p(p+1)` in 2D, which
  several `(p, kind)` pairs could produce).
- `basis_values`: two ways in, one contract. Without `x_hat` the basis works
  out its own preimage (closed form on a Cartesian mesh, a Newton solve on an
  unstructured one). With it, the reference element is evaluated directly;
  the result is still a function of `x`, differentiated exactly and without
  a solve. `geom=None` is the only correct answer at a point the storage does
  not hold (a face point, a plotting grid).
- `at_unit_cell_point`: `local_basis(y, i, mesh)` maps a physical point, so on
  a mesh without a closed-form inverse it runs a Newton solve, which on a
  distorted high-order cell can fail to converge and quietly poison the
  assembly. The assembly never needs that search (its points are unit Gauss
  points pushed forward). The two layers stay separate: the mesh expands
  `F^-1` (geometry), `local_basis_by_logical` evaluates the reference element
  (algebra). Without a logical evaluator it raises: optional on a Cartesian
  mesh, required on an unstructured one, and failing beats returning a
  number from a Newton that may not have converged.
- `reference_taylor_order`: the tables (`phi_hat`, gradient, Hessian at the
  reference points) do not depend on the cell, so under the cell `vmap`
  they are loop-invariant and evaluated once per assembly instead of one
  polynomial per cell and point; per cell remains the affine `J^-1 (x - c)`
  and a contraction. Exact in value and every derivative up to that order at
  the quadrature point, the only place the assembly reads it. A weak form
  differentiating more gets exact zeros silently: `2` covers a gradient and
  a Laplacian (the phi-FEM ghost penalty), `1` a gradient only. Measured
  before writing it: the whole basis evaluation (value and gradient) is 4 %
  (Q1), 28 % (Q2), 12 % (Q3) of a Lagrange element assembly on CPU, an upper
  bound on the gain for Lagrange; it is meant for bases with an expensive
  reference evaluation (splines, high order). A Cartesian mesh never takes
  this path.
- `_at_unit_cell_point` (parametric bases): the parametric factor is
  evaluated at the physical point exactly as `__call__` does, so a basis
  means the same on both paths; only the polynomial factor takes the
  logical route. Without it a parametric basis could not be assembled on a
  curved mesh: unstructured meshes and block-structured patches set
  `wants_unit_cell_points`, and `GeneralBasis` has no fallback.
- `use_local_coords`: normalised cell-local coordinates prevent the network
  from learning to zero out specific regions of the domain, which can make
  the DG matrix singular during optimisation.
- Commented-out old `__call__`/`derivative` signatures of
  `CellwiseParametricBasis` were removed on 2026-10-03.

## Analytic bases (`analytic_bases.py`)

### `LocalBasis`: a basis function with its parameters, equal by value
- `AnalyticBasis.local_basis` sits in the `aux_data`. Written as a `lambda`
  (the habit of the examples), it is a new object at each construction and
  compares by identity: two schemes built identically had different treedefs,
  so every rebuilt scheme was compiled again (JAX ~250 ms, torch ~25 s, FEM
  64x64 Q1; diagnosed by walking two schemes in parallel: the `lambda` was the
  only differing entry). `LocalBasis(local_lagrange_basis, order=1, out_dim=1)`
  is equal to any other with the same function and parameters: rebuilt scheme
  then 16 ms (JAX), 7-9 ms (torch), no compilation.
- One generic class (a `functools.partial` with value equality) rather than
  one per element: the same writing for Lagrange, Taylor, B-splines, RT.
  Replaces the private `_LocalBasis` that `inverse/acoustic.py` had written
  for the same reason.
- Comparing `lambda`s automatically (same code, same closure) was rejected:
  the examples' `lambda` reads `order` and `out_dim` as module globals, so a
  changed global would keep the key and reuse a wrong program, silently.

### Powers and graph shape (all bases)
- Never `x ** p` with a traced exponent (what vmapping over exponents does):
  it emits a generic power whose derivative carries `x ** (p - 1)`, infinite
  at 0. For Taylor, `y = 0` whenever a quadrature point lands on the cell
  centre (every odd Gauss rule); for Lagrange and Bernstein, `x_ref = 0` is
  the lower corner of every reference cell (only the mixed derivative
  d/d(mapping) d/dx sees it, so it bites under a dynamic mapping alone).
  Powers are built by repeated multiplication (`y^p = y^(p-1) * y`, all
  directions at once, cheaper than any pow), whose derivative has no
  negative power. `lagrange.multi_indices` stays integer for the same reason
  (`x**0` integer is `ones_like(x)`, `x**0.0` goes through `exp(0*log(x))`
  and gives NaN at the centroid). See the CLAUDE.md trap "Jamais
  d'exposant sous vmap". The RT reference functions use repeated
  multiplication too although their exponents are static Python ints:
  cheaper, and one shared rule.
- 1D factors are built once per direction and combined by successive outer
  products with no gather: that shape lets XLA hoist the basis out of Krylov
  loops and removes the `(order+1)^(dim-1)` redundancy of per-function
  evaluation. C-order ravel (first direction slowest) matches
  `lagrange.multi_indices` / `itertools.product` / `VariablesFE.connectivity`.
- Three traps in the Lagrange graph, each of which cost a debugging session:
  - Masks and gathers: a masked product (`jnp.where` over the excluded node)
    and a static-gather variant blocked loop-invariant code motion, so the
    basis was re-evaluated inside the Krylov loop: 5-10x per CG iteration
    (the masked-product form cost ~5x per CG iteration; the monomial form of
    `_lagrange_monomial_coeffs` has the graph shape of the Taylor basis,
    which XLA hoists).
  - `dot_general`: XLA emits it as a separate, non-fused kernel. It
    accounted for 1024 of the 1454 FLOPs of a Q3 evaluation (the whole of
    DG-Lagrange's excess over DG-Taylor) and is why a V100 was 2x slower
    than an M3 CPU on every Lagrange-based solve (DG-Lagrange and CG-FEM)
    while 2x faster on Taylor. On the V100 the cost per DOF was flat in the
    order (84 / 68 / 88 ns at Q1 / Q2 / Q3) while the arithmetic tripled:
    a kernel bound by anything but its FLOPs.
  - Traced exponents (above). `order` is a Python int, so every loop unrolls
    at trace time.
- The exact monomial conversion of the equispaced Lagrange basis on [0,1] is
  well conditioned for the orders used (k <~ 6).

### The three 1D Lagrange forms (`LAGRANGE_1D_FORMS`, `default_lagrange_form`)
- All three agree to machine precision (checked to 1e-14 in f64 up to Q4,
  identical f32 error) and differ only in the graph handed to XLA. `"dot"`
  was the historical form.
- One DG matvec, 64x64 mesh, M3 CPU (ns per DOF, relative to `dot`):

      order  dot     axpy            product
      Q1     203.5   177.4 (x0.87)   176.3 (x0.87)
      Q2     267.9   225.3 (x0.84)   228.9 (x0.85)
      Q3     285.2   210.7 (x0.74)   403.8 (x1.42)

- `"product"` has the fewest FLOPs (736 vs 1056 vs 1408 for a Q3 evaluation
  at 16 quadrature points), but its prefix and suffix products are two serial
  chains of length k+1 on `(dim,)` arrays, which an M3 CPU handles far worse
  than one vectorised dot: 1.42x slower than `dot` at Q3. Kept because the
  FLOP ranking may win on a GPU (untested there).
- Per-device default, measured both ways beyond noise: CPU prefers `dot` by
  7-16 % at equal DOF count with quadrature matched to the order
  (DG-Lagrange Q1 120^2: 2.32 vs 2.65 s; Q3 60^2: 3.43 vs 4.00; CG-FEM Q3:
  0.94 vs 1.03), and traces faster. GPU prefers `axpy` by 4-6x on a V100
  (CG-FEM Q1 768^2: 7.74 s against 50.9 s): the `dot_general` comes out as a
  separate non-fused kernel and dominated everything. Cost: CPU and GPU runs
  no longer run the same graph, so pass `eval_form` explicitly when
  comparing them. (The `local_lagrange_basis` docstring still called
  `"axpy"` the default; corrected.)
- Under torch the default is `"axpy"` on every device: Inductor leaves the
  `"dot"` contraction as an external, unfused `mm` (`[N, k+1] @ [k+1, k+1]`,
  58 % of the compiled FEM solve); `"axpy"` fuses (28.7 -> 10.6 ms, eager
  unchanged). All three forms read their constants as Python floats
  (`*_tuple` helpers): dynamo traces numpy instead of running it.

### Taylor basis
- Scaled monomials `((x - xc) / h)^p`: unscaled, the p-th function is
  `O(h^p)`, so on a fine mesh the functions differ by many orders of
  magnitude and the matrix is atrocious: measured `cond(J) ~ 4e11`,
  DG-Taylor failing to converge without a preconditioner past Q1 and losing
  four digits to DG-Lagrange at equal DOF count. The span is unchanged, so
  the discrete solution is the same function. `h` comes from
  `Mesh.cell_extent`, so it follows a deformed or learned mapping (see the
  CLAUDE.md trap on the Taylor basis).
- Q_k, not P_k: (dim=2, order=1) gives 4 functions `{1, y-yc, x-xc,
  (x-xc)(y-yc)}` where P1 has 3.
- `local_taylor_basis_by_logical` goes forward: the basis is a Taylor
  expansion about the centroid, written in physical coordinates, so there is
  no reference element. Its caller hands `y = F^-1(x)` from
  `local_inverse_expansion` (exact value and first derivative); composing
  with the exact forward map gives the physical point with a correct
  derivative, where inverting the map inside the basis would go through
  `_QuadMapping.inverse`'s clamp and halve every gradient on a patch
  boundary. Without it a Taylor basis cannot be used on a block-structured
  patch at all (`wants_unit_cell_points` sends the whole assembly, volume
  terms included, through the logical entry point).
- `local_lagrange_basis_by_logical` is the unstructured entry point: the two
  lines reaching the reference cell (inverse mapping,
  `_cell_to_unit_hypercube`) do not run; the caller restores the dependence
  on the physical point.

### B-splines (IGA)
- `bspline_knots`: `r = 0` gives the same space as Lagrange Q_p in another
  basis (the discrete solution must be identical: the sharp test this basis
  is checked with). `r = -1` (fully discontinuous) is refused by default and
  available on request. As the space of a scalar continuous formulation it
  is a trap: every cell's constant is a null mode and the solve returns 1e32
  or NaN instead of raising (measured); the DG path serves that space
  through `DiscontinuousDofMap`. As one factor of a de Rham component it is
  compulsory: H(div) at `p=1` needs `S^{1,0} (x) S^{0,-1}`, the tangential
  jump is exactly that factor, and refusing it would cap the vector spaces at
  `p >= 2`. `allow_discontinuous` is set by the de Rham constructors only.
- Exactly `p + 1` consecutive functions are non-zero on a span whatever the
  regularity, so `nb_basis` matches Q_p and nothing downstream notices; the
  window advances by `p - r` per cell (by `p` for a nodal map), which is the
  DOF map's business (`BSplineDofMap`). Structured meshes only (one knot
  vector per direction presupposes a tensor grid).
- Bezier extraction makes a spline basis fit the existing contract at no
  cost: the Bernstein part is the same on every cell (one traced code), and
  the knot-vector geometry is pushed into `C`, per-cell data, hence a
  gather. Cox-de Boor would branch on the span and trace differently.
  Computed by sampling `p + 1` points per span and inverting the Bernstein
  Vandermonde instead of the recursive algorithm: equivalent, an order of
  magnitude shorter, well conditioned at the degrees in use (p <~ 6), with
  Chebyshev-like sample points for that reason.
- Under torch.compile (2026-10-27): `_bezier_extraction` is a
  `scimba.constant_function` and the span reads `mesh.n_cells_static`.
  Dynamo traced the numpy of the extraction (`np.linspace(0, 1, n + 1)`
  with `n` a traced integer: "Could not extract specialized integer") as soon
  as a compiled FEM site evaluated a spline cell by cell (the general path,
  reached through the block linearisation site of `sum_factorisation.py`).
- `_bernstein_1d` is shape-polymorphic: the anisotropic path calls it once
  per direction at a different degree each time (the isotropic one used to
  call it once for all).
- Anisotropic degrees are what the de Rham sequence is made of:
  differentiating a tensor spline drops the degree in one direction
  (`S^{p,p}` has `S^{p-1,p}` for a partial derivative); an isotropic-only
  space cannot host H(div) or H(curl). Per-direction degrees are all that is
  needed (Bernstein and extraction are already 1D).
- De Rham spaces: from `V = S^{p,r}`, a partial derivative in direction `d`
  drops degree and regularity by one there only, in 2D
  `S^{p,p} --grad--> (S^{p-1,p}, S^{p,p-1}) --rot--> ... --div--> S^{p-1,p-1}`.
  This is the reason to prefer them to RT/Nedelec on a quadrilateral:
  conformity comes from the tensor structure alone (the normal component
  across a face normal to `d` is component `d`, degree `p` and continuity
  `r >= 0` there; the tangential ones carry `r - 1` and may jump). No face
  DOFs, no orientation, no signs, and none of the ways they can go wrong.
  `2p(p+1)` functions in 2D, the count of RT_{p-1}, which checks the space.
- Piola for spline de Rham: getting the transform or the Jacobian wrong gives
  a plausible, smooth, non-conforming basis. Contravariant for H(div),
  covariant for H(curl); neither is "the" pushforward. The Jacobian is the
  mesh mapping's at the logical point (a spline is a global function on the
  logical patch; the unit cell only says which span), whereas RT uses the
  unit-cell-to-physical map. Measured: on the meshes scimba builds today the
  two choices are indistinguishable (identical to every digit), and no test
  can separate them. The unit-cell Jacobian differs by `diag(h) / det
  diag(h)` with `h` the logical cell size; `Mesh` grids the logical patch
  uniformly and `bspline_knots` spaces knots uniformly, so that factor is
  one constant per component. On a 5x7 grid under a graded mapping the two
  bases differed by exactly `(1/h_y, 1/h_x) = (7, 5)` in every cell; a
  constant rescaling leaves the span alone. A curved or graded mapping does
  not separate them (cells non-uniform geometrically, logical grid uniform,
  `DF` in both formulas). A non-uniform knot vector (the "NU" of NURBS, not
  in this module) or a block-structured patch would. The mapping Jacobian is
  kept as the choice that survives that; until non-uniform knots exist the
  claim rests on the derivation alone.

### Raviart-Thomas and Nedelec
- RT is vector-valued: the DOF is a flux through a face, one scalar
  coefficient times one vector function. RT_0 on the reference square:
  `phi_-x = (xr - 1, 0)`, `phi_+x = (xr, 0)`, `phi_-y = (0, yr - 1)`,
  `phi_+y = (0, yr)`, each with unit outward flux through its own face and
  zero normal component on the others: gluing a shared face's DOF glues the
  normal component only.
- The contravariant Piola `(1/det J) J phi_hat` preserves the flux; a naive
  pushforward loses it. `J` is the Jacobian of the composed map `x_ref ->
  cell -> physical`, differentiated so it follows a deformed or learned
  mapping and gradients reach the mapping's parameters; `det J` computed on
  the host would give the right numbers and a silently wrong gradient. The
  logical version only drops the inverse (the Piola already differentiates
  forward).
- `RT_k = Q_{k+1,k} x Q_{k,k+1}`: one degree more in the direction each
  component is normal to, so the normal trace is degree k on every face and
  the divergence lives in Q_k.
- `_rt_coefficients`: no closed form at arbitrary order, so the element is
  defined by its DOFs and inverted (`V[i, j] = sigma_i(S_j)`); invertibility
  is unisolvence, checked by the tests. Legendre weights instead of monomial
  ones because the moments are inverted: monomial gives `cond(V) = 3e5` at
  k=2 and `3e8` at k=3, Legendre `1e4` and `8e5`. Host float64 leaves ten
  digits; the spanning set is still monomial (the remaining growth), the
  thing to change first if k > 3 is wanted. Interior moments: the `2k(k+1)`
  DOFs that belong to no face. The outward normal of the reference cell is
  what `FaceDofMap`'s alternating signs reconcile with the single global
  orientation of a shared face. `C V^T = I`: dropping the transpose still
  returns plausible polynomials of the right space, dual to nothing.
- Nedelec in 2D is RT rotated by a quarter turn, and that is the
  implementation (`N = R phi`, `R(a, b) = (-b, a)`): unit flux through its
  face becomes unit circulation along its edge, so the element is dual to
  the tangential moments with no second construction, glued by the same
  `FaceDofMap` with the same signs. The transform does not rotate: H(curl)
  needs the covariant Piola `J^{-T} phi_hat` (tangential component
  single-valued); the wrong one gives a smooth, plausible, non-conforming
  basis. `nedelec_dof_layout` has its own name so a reader looking for the
  H(curl) element finds it. (The docstrings said "lowest order" and listed
  a `NotImplementedError` for order != 0 that the code does not raise;
  corrected.)

### RT and Nedelec on the hexahedron (2026-10-12)
- One duality construction for every dimension and both elements:
  `_vector_coefficients(order, dim, kind)` builds the spanning set (one tensor
  block of monomials per component, `_vector_span_degrees`) and the DOF matrix
  row by row (`_moment_row`: a component, coordinates fixed at 0 or 1 for the
  entity, shifted Legendre weights on the others). The 2D RT path is this
  function at `dim = 2`; the products are taken in the old order (scale, fixed
  coordinate, integral), so the matrix is the old one bit for bit (checked
  k = 0..3), and so are the evaluated shape functions and the 2D solutions
  (RT_0/RT_1/N_0/N_1 at 32x32: identical `dofsl`).
- RT_k: `Q_{k+1,k,k} x ...`, `(k+1)^(dim-1)` moments per face against the
  outward normal, `dim k (k+1)^(dim-1)` interior (`v_c` against `P_{k-1}` in
  `x_c`, `P_k` elsewhere). Nedelec_k (first kind): `Q_{k,k+1,k+1} x ...`,
  `3(k+1)(k+2)^2` functions: `k+1` per edge, `2k(k+1)` per face, `3k^2(k+1)`
  interior. `cond(V)`: RT 2.6 / 1.3e3 / 7e5 (k = 0, 1, 2), Nedelec 6.9 / 3.9e3 /
  3.8e6; invertible, so unisolvent.
- Evaluation: each component's monomials are an outer product of 1D powers
  (no gather, the Lagrange rule), contracted with that component's block of
  coefficients only. In 2D bitwise equal to the masked full product it
  replaced; in 3D one third of the multiply-adds.
- Nedelec in 3D is NOT RT rotated (there is no quarter turn mapping faces to
  edges), so it has its own DOFs; the 2D element keeps the rotation and its
  `FaceDofMap` signs. A dimension-generic edge construction run in 2D would
  give the same space with other signs and orientations, and would have changed
  every 2D Nedelec basis, its maps and the 2D Maxwell results; the difference
  is the nature of the 2D case (edges are faces), not convenience.
- No normal enters a 3D Nedelec DOF: edge moments of `v_a` along `+e_a`, face
  moments of the tangential components `v_t1`, `v_t2` along `+e_t1`, `+e_t2`.
  On a tensor grid every cell sees each edge and face in the global
  orientation, so `EdgeDofMap` needs no sign at all.
- Piola maps are the 2D formulas, written for any square `J`: contravariant
  `J v / det J`, covariant `v J^-1`. On a uniform Cartesian grid they differ
  only by a constant, so the conformity test runs on a non-affine mapping
  (`(x + 0.2 y^2, y + 0.1 z^2, z)`): swapping them gives a tangential jump of
  0.07 to 0.3 instead of 1e-9.
- The contravariant map divides by `|det J|`, not `det J` (2026-10-12): the
  face shape function then has unit flux out of the PHYSICAL cell, which is
  what the DOF maps' outward pattern assumes. With the signed determinant, a
  reflected cell (`det J < 0`, a hexahedron whose node list is a mirror image,
  legal for `UnstructuredMesh`, whose weights already use `|det J|`) has its
  reference outward flux mapped to an inward one, and two neighbours write
  opposite fluxes into a shared DOF. Measured on a turned box (cells turned by
  any of the 48 cube symmetries): RT_0 / RT_1 projections 0.5 / 0.2 away from
  the plain box, 6e-16 / 1e-15 after. Same space (each reflected cell's shape
  functions change sign), and bitwise the same numbers where `det J > 0` (all
  2D meshes so far: macro-mesh cells are made counter-clockwise): values and
  `jacfwd` of the basis identical on the O-grid disk, a 2D RT_1 grad-div solve
  equal to 8e-13 relative (XLA fusion), 195 ms per solve both ways
  (interleaved A/B, disk n = 16, 10 304 DOFs). Nedelec needs nothing: the
  covariant map carries no determinant, its tangents follow the cell's own
  parametrisation, which the edge orientation of the map already accounts for.
- The spline de Rham H(div) space (`_bspline_derham_from_reference`) divided
  by the signed `det J` until 2026-10-31: on a reflected patch every function
  flipped sign (same span, opposite DOF meaning from RT and from the outward
  flux). It now uses `|det J|` too, so one convention holds for every H(div)
  element (`test_orientation_reversing_mapping.py`).

#### Local numbering (what an unstructured or block-structured map must follow)
- Faces: local face `2 a + s` is normal to axis `a` at `x_a = s`, order
  `(-x, +x, -y, +y, -z, +z)`. Tangential axes `t1 < t2` (the two other axes in
  increasing order).
- Edges (3D): local edge `4 a + 2 s_b + s_c` runs along axis `a` at
  `x_b = s_b`, `x_c = s_c` with `b < c` the two other axes; tangent `+e_a`,
  parameter `x_a`.
- RT_k local order: faces 0..5, each `(k+1)^2` moments `int v.n_out P_i(x_t1)
  P_j(x_t2)`, `i` slowest; then interior, component by component, C order.
- Nedelec_k local order: edges 0..11, each `int v_a P_j(x_a)`, `j = 0..k`; then
  faces 0..5, each `int v_t1 P_i(x_t1) P_j(x_t2)` (`i <= k`, `j <= k-1`) then
  `int v_t2 P_i P_j` (`i <= k-1`, `j <= k`), C order; then interior (`v_c`
  against `P_k` in `x_c`, `P_{k-1}` elsewhere).
- Orientation rules for a map whose cells do not share the global frame:
  - RT face: the outward-normal sign as in 2D (owner `(-1)^(s+1)` pattern,
    neighbour negated), and for k >= 1 the face frame: if the neighbour's
    `(t1, t2)` reaches the owner's by one of the 8 symmetries of the square, a
    swap transposes the `(i, j)` moment grid and a reversed axis multiplies
    moment `(i, j)` by `(-1)^i` (or `(-1)^j`). A signed permutation: the
    permutation goes in the connectivity (which global DOF a local slot
    reads), the parity in the signs.
  - Nedelec edge: reversed tangent multiplies every moment by -1 and the
    reversed parameter moment `j` by `(-1)^j`: `(-1)^(j+1)` in all.
  - Nedelec face: the two tangential blocks are exchanged (and transposed) by a
    swap of `t1`/`t2`; a reversed axis negates the component along it and
    multiplies by the Legendre parity of that axis.

### Plane waves
- `_plane_wave_directions` in 2D spreads directions along the bottom and
  right edges of `[-0.5, 0.5]^2` (half-perimeter, to avoid collinear or
  negated directions).

## DOF maps (`dof_map.py`)

### Nedelec on a surface: covariant Piola `J (J^T J)^-1`
- On a surface cell `J` is `(ambient, 2)`; `local_nedelec_basis_by_logical` maps
  `v_hat` by `J (J^T J)^-1 v_hat`, which is `J^-T v_hat` for a square `J` (that case
  keeps `inv(J)`, so the plane path is unchanged). The field is tangent to the discrete
  surface by construction: measured `|u.n_h| / |u|` 2e-16 on the cubed sphere; against
  the exact sphere's normal it is the Q2 geometry's error, O(h^2), the same for every
  element order. A `"field"` basis has the dimension of the points (ambient).
- L2 projection of a tangent field (reference-coordinate quadrature): order 0
  converges at order 1, order 1 at order 2 (C4, C8, C16 / C4, C8, C12).
- `VariablesVectorElement.project/evaluate` still go through physical points (inverse
  map, point location), refused on a surface: not yet usable there as such.

### Raviart-Thomas on a surface: contravariant Piola `J v_hat / sqrt(det J^T J)` (2026-10-11)
- On a surface cell `J` is `(ambient, 2)` and has no determinant; the density is the
  cell's area element `sqrt(det J^T J)` (positive). With that density the Piola map
  keeps the OUTWARD flux of each cell through each edge, whatever the orientation of the
  cell's parametrisation, which is what `UnstructuredFaceDofMap`'s signs assume (owner
  outward, neighbour negated). A signed density would need an orientation of the
  surface, which a mesh does not carry. The square case keeps `det J` (plane unchanged).
- Measured on the cubed sphere (order 1, tangent field, max error at random points):
  1.0e-2, 2.2e-3, 1.1e-3 at C8, C16, C24 (order 2). A wrong sign on an edge gives an
  O(1) error there, so this also checks the gluing.
- The L2 partner of the compatible pair (DQ1 for RT1) is a Lagrange basis with
  `DiscontinuousDofMap` and plain composition (no Piola, the "rehabilitation" of Bochev
  and Ridzal used by Shipton, Gibson and Cotter 2018 and Kent et al. 2023): `div` of an
  RT field is tested against that space only, so the L2 projection of `div` is implied.
  Same measure: 2.0e-2, 4.3e-3, 1.7e-3.

### `UnstructuredVertexDofMap`: Q1 on the corners of a curved mesh
- The second space of a `Q_p / Q_1` pair on a curved (isoparametric `Q_p`) mesh,
  e.g. a Q1 height under a Q2 velocity on the cubed sphere. The DOFs sit on the cell
  corners (lattice indices `{0, p}^dim`, lexicographic like `local_lagrange_basis`),
  numbered compactly on the corners used; the geometry stays the mesh's own `Q_p`.
  `UnstructuredLagrangeDofMap` refuses this case (isoparametric only).
- Checked on the cubed sphere: `6 n^2 + 2` DOFs, and the projection error of a smooth
  function falls at order 2 (6.6e-2, 1.5e-2, 3.8e-3 at C4, C8, C16).
- `boundary_dofs` (2026-10-12): the corners of the boundary faces in any dimension, named
  sides included, through the same face lookup as the other nodal maps; it was the
  whole boundary of a 2D mesh only.

### Why a separate object
- A basis says what its DOFs are on one cell; a mesh says which cells touch.
  Whether two cells sharing an entity share the DOF on it is a property of
  the discretisation: the same `AnalyticBasis` on `local_lagrange_basis` is
  handed to `VariablesFE` (one shared nodal DOF) and to `VariablesDG` (one
  per cell). Basis keeps the reference cell, mesh the topology, DofMap the
  gluing.
- The result is a plain table of arrays: `VariablesFE` stores its
  fields as when it built them inline, so nothing changes for JAX (no new
  child, no extra indirection in the gathers of a Krylov loop). A map runs
  once, at construction.
- A global DOF is a linear form applied to the field (nodal value, face
  flux, edge circulation). The map owns that form, so it (not the scheme)
  supplies the boundary data of a strong constraint: constraining a flux DOF
  means giving the moment of `g.n` over the face.
- Enriched bases (shape functions learnt by a network) must preserve the
  linear form of each DOF. The intended form does by construction:
  `phi~_i = phi_i + level(x) u(x)` with a level set vanishing on the cell
  boundary adds a bubble, so the trace on every face is that of `phi_i`:
  nodal values, inter-cell continuity and boundary traces untouched, and the
  map unchanged. The failure mode is silent: a plain multiplicative
  `N(x) phi_i(x)` with `N != 1` at the nodes still assembles and solves, but
  its DOFs stop being nodal values, and strong Dirichlet
  (`dofsl[boundary] = g(x_node)`) imposes something else (the CLAUDE.md
  post-processing trap for `Op(u)`).

### Layout and tables
- `DofLayout` replaces guessing. At lowest order a count can be inferred
  (Q_k from `(k+1)^dim`, RT_0 from one per face), and both structured maps
  did. It stops working when an element has DOFs off shared entities: RT_k
  on a quadrilateral has `2(k+1)(k+2)`, `k+1` per face plus `2k(k+1)`
  interior. A face DOF is shared with the neighbour (that sharing makes the
  space conforming), an interior one is not, and only the element can say
  which is which. Counts are resolved for the mesh dimension (`per_face=1`
  for Q_2 means one node per edge in 2D, one per face in 3D, a different
  thing).
- `StaticTable`: the connectivity is topology (an integer table numpy code
  reads: colourings, transfers, COO export; constant between two calls of a
  compiled program), so it lives in the `aux_data`, wrapped like every
  static array. The traced assembly gathers through it with a traced cell
  index (`dofsl[connectivity[cell]]` under `vmap`), which numpy cannot do;
  `device` is the `jnp` view, made once per wrapper (the wrapper survives
  every flatten/unflatten, so once per space). It used to
  be a pytree child, which must not be: an integer leaf makes `jax.grad` of
  anything holding the space refuse ("grad requires real- or complex-valued
  inputs, got int64"), so every FEM inverse problem went through `jax.vjp`
  by hand; and a block-structured container stacked it per patch, which the
  FE container already declined to read ("a function of the cell counts and
  the order"). The rule was always integer = topology = `aux_data`. The
  `jnp` view is built under `ensure_compile_time_eval`: made lazily inside a
  trace, the cached view was a tracer of that trace and leaked into the next
  one ("unexpected tracer").
- `DofTable.signs = None` is more than a default: it lets the nodal case keep
  its gather with no multiply added to a Krylov iteration. Vector elements
  attach one DOF to a shared face or edge oriented once globally, so the two
  neighbours read it with opposite signs.

### Nodal maps
- `LagrangeDofMap`: the node order must match `local_lagrange_basis`'s
  shape functions, or every cell reads its neighbours' DOFs. Q_k is the only
  element served, so the degree comes from the count; another element states
  its layout.
- `UnstructuredLagrangeDofMap` reads the mesh file's connectivity: the file
  already says which cells share which node, so an unstructured mesh costs a
  map and no rewrite of the variables or schemes. Isoparametric only
  (unknowns on the geometric nodes); another degree needs its own node set,
  refused rather than silently mismatched. It renumbers onto used nodes: a
  mesh file routinely carries nodes no element references (leftovers of the
  geometric construction; the O-grid disk keeps its centre point that way).
  Numbering on the raw list gives each orphan an empty row and column, an
  exactly singular matrix with a null mode nobody wrote; the assembly is
  fine and only the solve returns NaN, three steps from the cause. Its
  boundary is the set of faces appearing once: no geometric predicate, no
  tag, correct on any shape.
- `UnstructuredNodalDofMap` builds the numbering, so the element degree is
  free of the mesh degree: a subparametric element (Q2 unknowns on a straight
  Q1 geometry) is the usual configuration away from curved boundaries. It
  also removes a hazard: mixed orders were otherwise reachable only by giving
  each space its own mesh, making the multi-space scheme's `shared_mesh`
  false and sending cross-space terms through `find_cell_index` (the Newton
  inverse), the solve that diverged on JET's divertor notch. The gluing is
  `number_lattice_nodes` (`meshes/unstructured_mesh.py`, see its notes): a
  node is keyed by its entity's global corners and its weights on them, so the
  orientation in which two cells walk a shared edge or face never has to be
  read. That replaced (2026-10-12) a 2D numbering from the face list and
  `faces_right_reversed` (vertices, `k - 1` per edge, `(k - 1)^2` interior),
  which had no 3D counterpart: a hex face can be seen through 8 symmetries and
  the face list gives no edge table at all. The edge ordering was the subtle
  part there (invisible at Q1 and Q2, a midpoint being its own mirror; first
  biting at Q3; GMSH orients quadrilaterals consistently, so a mesh with a
  reversed face has to be built on purpose). The new numbering is checked at
  Q3 on a box whose cells are turned by random cube symmetries (structured
  solution to 5e-15). Numbering order: used vertices (by id, as before), then
  edge, face nodes (by key), then interiors cell by cell (as before); edge DOFs
  are therefore numbered differently from the old 2D map, which nothing pinned.
- Measured in 2D (O-grid disk, 11 520 Q2-geometry cells, best of 3, before ->
  after): `UnstructuredNodalDofMap.build` Q2 13.9 -> 7.1 ms, Q3 14.5 -> 9.6 ms
  (the old one was a Python loop over faces in `_cell_faces_and_orientation`);
  `UnstructuredLagrangeDofMap.boundary_dofs` 7.6 -> 0.1 ms;
  `UnstructuredNodalDofMap.boundary_dofs` 0.2 -> < 0.1 ms (a Python loop over
  boundary faces became one gather). Solve time unchanged (warm solve 0.29 s
  both, noise level).
- Boundary DOFs (all three unstructured nodal maps, any dimension): the nodes
  of the boundary faces, `face_lattice(dim, k)[local_face]` gathered from the
  owning cell, end vertices and edges included (leaving them out frees the
  domain's corners). The faces come from the mesh's own table when it is built
  (`external_faces_idx`, cached with the mesh), else from the cells
  (`boundary_cell_faces`); a named side from `label_boundary`. The 2D code
  sliced `cells.reshape(-1, side, side)`, which on a hex mesh reshaped each
  cell into `side` squares without raising: the 3D Laplacian then solved with
  a wrong Dirichlet set (L2 error 0.42, then 0.91 under refinement).
- `boundary_dof_positions` is one vmapped jitted call (`_cell_points`):
  measured on the unstructured disk at 100 000 DOFs (Q2, four levels), the
  Python loop was 1082 eager calls of the cell map, each re-evaluating a
  Lagrange basis op by op, 8.5 s of an 11 s hierarchy build.
- `_cell_faces_and_orientation` now serves the face map only (2D RT/Nedelec).

### Spline maps
- `BSplineDofMap`: the nodal map shares nodes on a face; this one shares
  functions whose support straddles it, consecutive cells overlapping by
  `r + 1`. Continuity is built into the basis instead of being imposed by
  identifying DOFs: the point of an isogeometric space, and why the map is a window. At
  `r = 0` the window advances by `p`, the overlap is one function per face
  and the space is exactly Lagrange Q_p (same DOF count, same discrete
  solution). `r < 0` is refused upstream (the DG path's space). A
  block-structured patch is fine (one knot vector per block); a genuinely
  unstructured mesh would need T-splines or a subdivision surface.
  `spline_regularity` must be declared: the DOF count depends on it and
  `nb_basis` is `(p+1)^dim` whatever the continuity. The local ordering is
  the C-order tensor product of the basis's outer products.
- Boundary: an open knot vector is interpolatory at the ends, so the first
  and last function of a direction are the only ones alive on that side,
  which lets a spline space take a strong Dirichlet condition at all.
  Greville abscissae (average of the `p` interior knots of the support) are
  the standard convention and make interpolating a Dirichlet datum there
  second-order accurate. It is an interpolation:
  a spline space does not reproduce a general boundary datum exactly.
  Correction 2026-11-04: setting the coefficient to the datum there is the
  Schoenberg quasi-interpolant, second order on the trace, and it is not an
  interpolation. `dirichlet_collocation(indices)` gives the matrix of all
  the functions at those abscissae; the conforming container solves the
  collocation in its glued space with it (fem NOTES, "Dirichlet data
  collocated in the glued space"): order p + 1.
- `BSplineDerhamDofMap`: `BSplineDofMap` applied `dim` times on anisotropic
  degrees, components end to end. That is what the tensor construction
  needs, and the difference is the point: no face DOFs (continuity carried
  by the basis), no signs (the RT map's alternating signs exist because two
  neighbours disagree on which way is out and each normalises on its own
  outward direction; here the global spline in the normal direction is one
  function seen identically from both sides, so the RT sign bug could not
  have happened). It cannot infer the degree: a vector space's count is a
  sum of anisotropic tensor products (`2p(p+1)` in 2D), which several
  `(p, kind)` pairs produce. H(div) boundary DOFs: component `a` on a side
  normal to `a` (continuous in `a`, interpolatory at the ends); H(curl):
  every `c != a`, each with full degree in `a`. Greville points here are a
  place to look at boundary data (see
  `VariablesVectorElement.boundary_dof_positions`; the only caller checks
  that a datum is identically zero). A degree-0 factor has no interior knot,
  so its abscissa degenerates to the span: the span midpoint is used.

### Face maps (RT, Nedelec)
- `FaceDofMap` serves both RT (flux through a face) and Nedelec
  (circulation along it): in 2D edges are faces and the elements are a
  quarter turn apart, so table and signs are the same objects; only
  `local_basis` differs. DOFs live on the DG face numbering (`faces_stride`
  splits faces normal to x from those normal to y). A face carries one global
  orientation (+x for a face normal to x, +y normal to y); shape functions
  are normalised on their cell's outward direction, which agrees for the
  upper face and opposes for the lower, hence `(-1, +1, -1, +1)`: not a
  convention, the price of two neighbours disagreeing on which way is out.
  Without it the two cells write opposite values into the same DOF. Every
  order via `DofLayout`; RT_0 declares nothing and gets one per face (what
  the map did before layouts existed, pinned by the equivalence test). One
  sign per face whatever the moment: on a structured mesh both neighbours
  parametrise the shared face the same way, so only the normal disagrees.
- `FaceDofMap.boundary_dofs` returns DOFs (face indices would differ): identical at lowest
  order, but from `per_face = 2` returning face indices constrains DOF `f`
  instead of `2f` and `2f + 1`, which neither raises nor converges. Same in
  `UnstructuredFaceDofMap` (returning faces would constrain one moment in
  `per_face` and leave the rest free).
- `UnstructuredFaceDofMap` needs two signs where the structured map needs
  one, both because geometry decides less here. Orientation: the structured
  pattern works only because tensor-grid neighbours always meet edges of
  opposite parity (+x against -x); a cell turned by a quarter or half turn
  presents the same parity and the pattern makes them add. Here the owner
  keeps the pattern and the other side takes its negation. Parametrisation:
  two cells may walk a shared edge in opposite directions, and an odd-degree
  face moment changes sign, `(-1)^m` on the reversed side (shifted Legendre:
  `P_m(2(1-t) - 1) = (-1)^m P_m(2t - 1)`); invisible at lowest order (RT_0
  and Nedelec_0 carry the even constant moment). Both found the same way:
  the control (a square grid described as unstructured, which must
  reproduce the Cartesian answer to machine precision) is itself a tensor
  grid, so it made the first rule true by accident and passed at 1e-14 while
  the code was wrong in general. The O-grid disk has 4 turned faces out of
  44, and RT stopped converging there altogether (relative error 1.5, flat
  under refinement). An equivalence test cannot see what its own geometry
  makes true.
- `DiscontinuousDofMap`: the other end of the range, and the reason the
  gluing is a separate object. A discontinuous space in the same machinery
  (connectivity, gathers, scatters) as a continuous one, so a scheme for
  glued DOFs takes it unchanged. A mixed formulation needs it: RT pairs with
  a discontinuous pressure (`div(RT_k)` lands in the broken `P_k`, the
  pairing that gives inf-sup); a continuous pressure would look plausible
  and be the wrong space. Equivalent to `VariablesDG`'s `(n_cells, nb_basis,
  ...)`, laid out flat.

- `UnstructuredFaceDofMap.face_midpoints` evaluates every face at once
  (`vmap` over the faces, then `_cell_points`). Face by face, it was an eager
  `lax.switch` and a cell map per face: 11.2 s of the 13.4 s spent building
  the finest scheme of a 50 000-DOF Nedelec space (736 boundary faces, called
  three times by the scheme), and 21 s of a 27 s example once summed over
  four levels. Same points to the last bit. The trap the nodal maps had
  already met (`boundary_dof_positions` cell by cell).

### Structured 3D: `FaceDofMap` in any dimension, `EdgeDofMap` (2026-10-12)
- `FaceDofMap` is written once for 2D and 3D: the cell's faces come from
  `_structured_cell_faces` (the `Mesh` DG face numbering: faces normal to `a`
  from `faces_stride[a]`, C order on their grid), signs `(-1, +1)` per axis.
  The 2D tables (connectivity, signs, boundary DOFs per side, midpoints) are
  identical to the former 2D-only code (checked on a 3x5 mesh, k = 0, 1, 2).
- `EdgeDofMap` is the 3D Nedelec map: edges, then faces, then interiors. Edge
  numbering: edges along `a` on the grid with `n_a` cells along `a` and nodes
  elsewhere, C order, axis blocks end to end (`_structured_entity_shapes`, the
  face grid's mirror image). A separate class rather than a mode of
  `FaceDofMap`: different entities, no signs, and `VariablesVectorElement`
  picks it from the declared layout (`per_edge > 0`).
- `DofLayout.per_edge` exists because in 3D edges are not faces. Below 3D it
  must stay 0 (`nb_local_dofs` raises): a 2D edge DOF is a face DOF, and
  counting it twice would give a wrong `nb_basis` silently.
- Boundary DOFs carry the constrained trace and nothing else: RT the face
  moments of the side, Nedelec its edges (the four around each boundary face,
  those lying in the side) and its face moments. Checked by zeroing them on a
  random field: `u.n` (RT) or `n x u` (Nedelec) below 1e-12 on that side,
  O(1) on the others.
- Tables are built by vectorised numpy (loops over axes and over the 12 local
  edges only): a whole `EllipticFEscheme` (mesh, space, model) is built in
  0.16 to 0.23 s at 8^3 cells, RT_0 to Nedelec_1.

### Unstructured 3D: `UnstructuredFaceDofMap` in any dimension, `UnstructuredEdgeDofMap` (2026-10-12)
- One construction for every oriented entity (`_moment_symmetries`): an
  entity's moments come in blocks on Legendre index grids, either a normal
  moment (RT, 2D Nedelec) or the moment of one tangential component (3D
  Nedelec, edges included). A cell that sees the entity through the signed
  permutation `(perm, flip)` of the owner's frame (the mesh's
  `faces_right_perm` / `faces_right_flip`, `face_unit_cell_points`
  convention) reads moment `r` of block `b` as the owner's moment `l`,
  `l[perm[k]] = r[k]`, of the block whose component is `perm[comp_b]`, times
  `(-1)^r[k]` on each reversed axis and `-1` if the component's own axis is
  reversed. The permutation goes in the connectivity, the parity in the signs.
  Tables are per symmetry (8 for a face, 2 for an edge or a 2D face, at most
  `per_face` entries each) and applied to all cells by one fancy index
  (`_oriented_block`); no loop over cells or faces.
- An edge is a 1D entity whose only symmetry is reversal: the same function
  gives `(-1)^(j+1)` (tangent reversed, parameter reversed). Edges come from
  the connectivity (`_unstructured_cell_edges`: corner pairs sorted, one
  `dedupe_rows`), oriented from the lower global node id to the higher, the
  convention of `meshes/NOTES.md`. The mesh has no edge table; this helper is
  the only one, kept in `dof_map.py` (the edge DOF map is its only reader).
- Faces keep the owner's frame (the left cell of the face list) rather than
  the "corners sorted by global id" frame: the mesh already stores how the
  right cell sees the left one, and RT needs an owner anyway for the normal
  sign (owner `(-1)^(s+1)`, neighbour negated, as in 2D).
- 2D is the same code at `tangential_dim = 1`: connectivity, signs, boundary
  DOFs and boundary positions of the O-grid disk (RT and Nedelec, k = 0, 1, 2)
  are bitwise those of the former 2D-only code, whose two Python loops over
  faces are gone (table build 8.9 -> 3.7 ms on 2880 cells). 2D assembly and
  solve do not read the map beyond its tables: unchanged.
- `VariablesVectorElement(dof_map=None)` picks the `Unstructured*` maps on an
  `UnstructuredMesh` (and its surface subclass): before, the default on such
  a mesh was the structured map, which cannot run there, so no working call
  changes.
- Validated (`test_vector_elements_3d_unstructured.py`) on the turned box of
  `test_unstructured_3d.py` (every cell turned by one of the 48 cube
  symmetries, nodes relabelled; seed 5 shows all 8 face symmetries at 2^3,
  seeds 0-9 give 5 to 8, checked by the test): projections and solves equal
  the plain box's to 5e-16..9e-13, normal (RT) / tangential (Nedelec) jump
  below 7e-15 across every face of a curved (degree 2, warped) turned box,
  `grad Q_{k+1}` in N_k and `curl N_k` in RT_k to 2e-13, rates k+1.
- Tables at 16^3 cells (tables plus boundary DOFs): RT_0 3 ms, RT_1 5 ms
  (101 376 DOFs), N_0 7 ms, N_1 12 ms (104 544 DOFs). Solve on a turned 8^3
  box (M3 CPU, one Newton step, Jacobi CG to 1e-10, second call): RT_1 242 ms,
  N_1 111 ms, against 224 / 101 ms on the structured 8^3 box (same counts).
- Hexahedral patches (`macro_mesh_box` with rotated frames) read as one
  `UnstructuredMesh` and refined (`unstructured_mesh_hierarchy`) give the
  structured single box to 1e-14 for 2 and 8 patches: the conforming
  multi-patch RT/Nedelec space exists through this route, and since
  2026-10-12 also through `ConformingBlockStructuredFEscheme` (next section),
  which keeps each patch's analytic mapping.

### Block-structured RT and Nedelec (`BlockStructuredVectorDofMap`, 2026-10-12)
- Each patch keeps its structured map (`FaceDofMap` / `EdgeDofMap`) and its
  own signs; the block table adds, per patch DOF, the global DOF and a sign
  (`BlockDofTable.patch_signs`, int8: topology, `aux_data`): the patch reads
  `sign * global`. The permutation of a face's moment grid goes in
  `patch_to_global`, the parity and the normal in the sign, as in the
  unstructured maps.
- Entities are identified on corners, not on the interface orientation code:
  the global vertex ids are the Q1 numbering of `BlockStructuredNodalDofMap`
  (which already merges transitively and refuses non-conforming interfaces),
  an edge or face is keyed by its sorted corner ids (`dedupe_rows`), the first
  patch seeing it owns it, and every other occurrence is matched to the owner
  by `match_symmetries` on the corner lists (the face table's own function,
  factored out of `UnstructuredMesh._match_face_orientations`). This is the
  same `(perm, flip)` the orientation code would give, but it also covers the
  edges shared by four patches (no table of their own on the macro mesh), and
  the convention is by construction that of `_moment_symmetries`.
- RT normal: a patch's face DOF is the flux out of the cell whose far face
  (`s = 1`) it is (the `|det J|` Piola maps the reference outward flux to the
  physical outward one, whatever the sign of `det J`), so across an interface
  the occurrence's sign relative to the owner is `-(2 s_occ - 1)(2 s_own - 1)`.
  No `det J` sign is needed in 3D (Nedelec has no normal, RT uses `|det J|`).
  2D Nedelec is RT rotated, `J^-T R = sign(det J) R J / |det J|`, so its
  gluing would carry `sign(det J_occ) sign(det J_own)`; 2D macro cells are made
  counter-clockwise (`_orient_cells_ccw`), the factor is always 1 and is not
  written.
- Validated (`test_block_structured_vector_elements.py`): rotated 2x1x1 and
  2x2x2 boxes (all eight face orientations) give the single structured box's
  L2 projection to 7e-16..8e-14 and its grad-div / curl-curl solves (global
  lifting of the homogeneous trace) to 2e-16..7e-14, RT_0/RT_1/N_0/N_1;
  normal (RT) / tangential (Nedelec) jumps at every interface quadrature point
  of the warped rotated box 3e-16..4e-15, the free trace 1.2..2.1; 2D: a 3x2
  box of quarter-turned patches matches the single square to 2e-15..1.2e-13,
  and the O-grid disk's jumps are 8e-16 / 6e-16. Signs forced to +1: 0.29.
- Table build (vectorised: two `dedupe_rows`, eight symmetry tests, loops
  over patches only), 2x2x2 patches of 8^3 cells, best of 3: RT_0 7.9 ms, RT_1
  11.5 ms (101 376 DOFs), N_0 6.0 ms, N_1 16.2 ms (104 544 DOFs).

### C^0 block-structured numbering
- `BlockStructuredNodalDofMap` is the strong gluing that
  `BlockStructuredFEscheme` gets weakly by Nitsche: neighbouring patches
  carry the same DOF, the space is continuous by construction, no penalty
  constant to choose, and each patch keeps its analytic mapping and
  Cartesian fast paths (lost by the `MacroMesh -> UnstructuredMesh` route,
  which also glues C^0 but replaces the geometry by its interpolation of
  degree `order`).
- No geometric matching, no tolerance: the macro-mesh says which side faces
  which, and `side_orientation` (the corner nodes the two macro-cells share)
  gives the orientation, in 2D (one possible reversal; the obvious
  `neighbor_reversed` is wrong six times out of eight on the O-grid) and in
  3D (eight orientations of a square face). A side's nodes are reshaped to
  its tangential grid and the right side is read through `align`, the same
  function the face pairing of `BlockStructuredMesh` uses, so nodes and faces
  cannot disagree. Merged nodes coincide because the topology says so.
- Non-conforming interfaces are refused: sharing a DOF between two sides
  refined differently needs a common refinement (a mortar), another method;
  the Nitsche container accepts that case. The test is the shape of the
  aligned node grids (in 3D two sides can have as many nodes and still not
  match).
- Transitive merging is mandatory: an O-grid corner is shared by three
  patches, a box edge by four and a box corner by eight, but interfaces pair
  two at a time, so a corner only appears in `(A,B)` and `(B,C)`; a "this
  node equals that one" table would treat them as independent merges and
  leave several DOFs where one is needed. `_first_of_class` takes the
  connected components of the graph of identified pairs (scipy, one call)
  and the smallest node of each class as its root: the same roots as the
  former Python union-find (union toward the smaller index), so the
  renumbering (`np.unique`, which sorts) and patch 0's local numbering are
  unchanged, bit for bit on the O-grid disk. `owner`, the first node of each
  class, is that root: the per-node Python loop that searched it is gone.
  Measured at n = 32 per patch on the disk: 7.6 ms -> 1.2 ms (plus a one-off
  scipy import).
- `_tensor_side_nodes` uses deliberately the same selection as
  `VariablesFE.boundary_dofs`: both must number nodes alike or a patch reads
  its neighbour's DOFs. `np.where` gives increasing indices, so along a side
  the order is that of the varying coordinates (row-major over the
  tangential axes in 3D), the order a patch enumerates the faces of that
  side, which is what allows reusing the face orientation on nodes.
- `BlockDofTable` maps patch -> DOF: a patch's internal
  connectivity (its `LagrangeDofMap`) is unchanged and local; the table adds
  the only thing C^0 gluing changes. `owner` keeps the first copy of a
  shared node (any would do, they carry the same value; fixing one makes
  reading a global vector back from the patches unique). `n_shared` is for a
  test or a log. Value equality is written by hand: the table sits in a
  container's `aux_data`, compared with `==` at every jit cache lookup, and
  a dataclass's generated `__eq__` compares arrays elementwise and raises
  "truth value of an array is ambiguous" (seen as "Exception raised while
  checking equality of metadata fields" the second time two containers of
  the same shape met the same jit). Same rule as `_HashableArray`.
- The French comments and docstrings of this section were translated on
  2026-10-03.

### Poles in the C^0 numbering (`poles=`, 2026-11-02, branch feat/nodal-poles)
- Problem: a collapsed patch side (a polar disk's centre, the magnetic axis of
  a closed core) is not an interface, so its `q N + 1` nodes stay distinct and
  the field is multivalued at the pole. The radial interfaces between sectors
  only glue the two end nodes of each side, in `m` classes (one per sector
  pair), not one. The plasma repo carried a 20-line post-processing of the
  table (`nodal_table`); the option replaces it.
- `BlockStructuredNodalDofMap(block, order, poles="auto")`. Each pole is a set
  of `(patch, (axis, is_max))` sides; all the nodes on all its sides are added
  to the same graph that holds the interface pairs (one edge from the pole's
  smallest node to each node on its sides), so `_first_of_class` merges them
  transitively with the interface classes, and the numbering, `owner` (the
  root, here the pole's smallest node) and `n_shared` stay those of the
  existing code. No second pass over the table, no renumbering of its own.
- Forms of `poles`: `"auto"` (default), `None`/`False` (nothing merged, the
  previous numbering), or a list whose entries are a `PoleSpec` (or anything
  with `.sides`), a `(point, sides)` pair as in `SingularPoints.poles`, or the
  sides. A `SingularPoints` itself is accepted. A `block_continuity` point list
  can be passed as is: entries without `.sides` (the `VertexSpec`) are
  skipped. An explicit side is checked on its macro corner nodes (numpy, no
  mapping evaluation): corners that are not one point raise `ValueError`.
  Works in 3D for a face collapsed to a point; a side collapsed to a segment
  (a cylinder axis) is not a pole and is not detected.
- Default `"auto"`, decided: detection is exact where it matters (it is the
  detection of the spline path, `block_singular_points`: corners and midpoint
  of a boundary side within `1e-10` of the domain size) and costs nothing on a
  mesh without a pole: a numpy pre-filter on the boundary sides' macro corner
  nodes runs first, and the mappings are evaluated only if some side has
  coincident corners. The old behaviour on a mesh with a pole is a multivalued
  C^0 field, which no caller wants; the default therefore follows the
  geometry. Callers that use the table as a geometric vertex numbering keep
  `poles=None`: `BlockStructuredHermiteDofMap` and `BlockStructuredVectorDofMap`
  (a vertex there carries derivatives or defines face corners, and merging the
  pole copies would make a collapsed face's corners equal) and
  `block_discrete_derivative` (its vector spaces have no pole merge).
- Measured on `macro_mesh_polar_disk` with `m` sectors of `n x n` cells,
  `N = n q`: DOFs `1 + m N^2` against `m N (N + 1)` without, i.e. `m N - 1`
  fewer; all `m (N + 1)` nodes on the collapsed sides are one DOF, the others
  keep their numbering. Poisson `-Delta u = f`, `u = (1 - r^2) sin(x + y/2) +
  0.3 x`, Dirichlet on the circle, 3 sectors, 2 / 4 / 8 cells per side. L2
  errors / rates: Q1 1.2e-1, 3.0e-2, 7.5e-3 (2.0, 2.0); Q2 5.3e-3, 7.2e-4,
  9.1e-5 (2.9, 3.0); Q3 8.0e-4, 5.0e-5, 3.4e-6 (4.0, 3.9). H1 rates Q1 1.0,
  Q2 2.0, Q3 3.0 (full order: `q + 1` and `q`). Without the merge the errors
  are the same to 3 digits at Q3 and within 6 percent at Q1/Q2 (the pole
  nodes are free DOFs that the weak form hardly sees); the gain is the
  single-valued field, not Poisson accuracy: the sectors' values at 1e-6 from
  the centre differ by 4e-2 (Q1) / 1.2e-2 (Q2) without the merge, 2e-6 with
  it, and nonlinear or transported fields need the single value.
- Tests: `test_nodal_poles.py` (count formula Q1-Q3, 3 and 5 sectors; the
  forms agree; explicit partial pole; no pole untouched; container default;
  Dirichlet; convergence).

## Discrete gradient (`derham.py`)

### Why an H(div) multigrid needs it
- In 2-D there are two complexes, a quarter turn apart:
  `H^1 --grad--> H(curl) --curl--> L^2` and `H^1 --rot--> H(div) --div--> L^2`
  with `rot phi = (d_y phi, -d_x phi)`. In both the potential is scalar (in
  2-D the kernel of `div` is the image of the rotation of an `H^1` function).
  Verified rather than cited: the least-squares residual of `grad(Q1)` on
  Nedelec_0 is 2.1e-15, that of `rot(Q1)` on RT_0 is 1.3e-14, and the matrix
  has only `+1` and `-1` entries (the edge/node incidence matrix).
- A pointwise relaxation damps the modes the operator sees strongly. The
  H(div) operator is only `(u, v)` on the kernel of the divergence, without
  the `(div u, div v)` term, so the smoother does almost nothing there and the
  coarse level receives an error that is not smooth. Measured on
  `(u,v) + (div u, div v)` in RT_0 16x16, with `omega` below the stability
  bound: smoothing alone contracts to 0.92 (a good smoother gives 0.1 to 0.3),
  the coarse correction alone amplifies by 72.8, the full cycle by 13, while
  the transfer is exact to 1e-15.
- Hiptmair's remedy: relax also in the potential space, where this kernel is
  an ordinary field that the nodal Laplacian sees well. The discrete gradient
  links the two.

### Dense matrix: the limit of the file
- `G` has exactly two entries per row (start and end node of the edge, `-1`
  and `+1`), so storing it fully costs `n_edges x n_nodes` for `2 n_edges`
  useful values. `local_discrete_gradient` (below) replaces it in Hiptmair,
  and this version is its oracle: it is obtained from the
  real basis functions (by autodiff of the space evaluation, through its true
  dof table), so it cannot get a sign wrong, which a hand derivation can.

### Sampling per cell (`sample_points_per_cell`)
- Global uniform sampling does not scale and fails silently. On a 32x32 grid
  the support of a Q1 function is 4 cells out of 1024, so a global draw of
  3 000 points gives it a dozen, some of them zero. Measured: the incidence
  matrix came out with a continuum of values (-0.9999, -0.9990, -0.9700,
  -0.9107, ...) and 17 empty columns out of 1 089, while the least-squares
  residual stayed small (a badly sampled system is not a badly solved one).
- Per-cell sampling makes the number of equations proportional to the number
  of cells, hence to the unknowns. `per_direction=3` gives 9 points per cell
  in 2-D, enough for the 4 dofs of an RT_0 and the 4 of a Q1.
- `transfer/vector_element.py` imports it, with `_unit_grid` and
  `_values_at`, from here: there was a second, identical copy of the three.
- The module lives in `basis/`: it reads two bases on one mesh and nothing of
  a scheme (no assembly, no weak form); its users are the Hiptmair smoother
  and the vector-element transfers.

### Both complexes are tried (`discrete_gradient`)
- The caller is not asked which complex: an H(div) space needs the rotation,
  an H(curl) space the gradient, and the wrong one gives a `G` whose image is
  not the kernel the smoother must reach. The basis cannot tell:
  `FaceDofMap` serves both with the same table and signs (in 2-D the edges
  are the faces and the two elements are a quarter turn apart), and smelling a
  function name breaks on a rename. The gradient of a nodal function lives in
  one space only, so only one residual is zero: a factor of two in the setup,
  and it cannot be wrong.

### Local and sparse (`local_discrete_gradient`, `SparseIncidence`)
- The replacement the dense section announced. A cell's vector DOFs see the
  gradient of its own nodal functions only, so `G_K` is fitted per cell
  (least squares on the signed vector basis at 16 points of the unit cell) and
  assembled once: an entry is shared by the cells around an edge, all agree,
  so each cell's share is divided by the row's multiplicity. Measured on the
  GMSH disk (220 curved cells, Nedelec_1 and Q2): 3.7e-14 from the dense
  oracle, 0.27 s against 6.9 s. Q2 into Nedelec_1 does not give `+-1`
  entries (moment DOFs), so the incidence test of the dense version does not
  carry over; the comparison with the oracle does.
- The fields of a space share `G`: `SparseIncidence` acts on the node index
  and repeats over the fields, so a two-field Maxwell space needs no
  two-variable potential space.
- A basis without a logical evaluator (the Cartesian test bases) is evaluated
  at the physical point; with one, at the known unit-cell point (an
  unstructured cell map has no closed-form inverse).

### The 3-D complex: grad, curl, div (2026-10-12)
- The refusal "in 3-D the potential of H(div) is H(curl), so this signature no
  longer says the right thing" is answered by generalising the pair, not the
  signature: `discrete_derivative(source, target)` (dense oracle) and
  `local_discrete_derivative(source, target)` fit every derivative that can
  map the pair and keep the one with a zero residual, as the 2-D code already
  did for grad/rot. Candidates come from what the spaces are (nodal or vector
  element, by `dof_layout`) and the dimension: nodal -> vector is grad (and
  rot in 2-D), vector -> vector is curl (3-D only), vector -> broken scalar is
  div (and the scalar curl in 2-D). `discrete_gradient` /
  `local_discrete_gradient` are these restricted to a vector target, with
  `rotate` meaning "the target is H(div)" (rot in 2-D, curl in 3-D), so
  `HiptmairSmoother` serves 3-D RT unchanged once its factory returns `N_k`.
- One per-cell kernel (`_cell_derivatives`) for every operator. A nodal source
  keeps the exact former 2-D computation (jacfwd of the scalar column, rot
  from it); a vector source is differentiated through its Jacobian and signed
  like the target. The 2-D matrices are bitwise identical to the former code
  (RT_0/RT_1/N_0/N_1, dense and local, 5x4 mesh), and so is the H(div) cycle
  rate (0.367568176120835 at 32x32, three levels); setup 0.27-0.33 s cold /
  0.028 s warm before and after (RT_1 with Q2 at 32x32), i.e. noise.
- Averaging the shared rows stays exact for curl and div: the moment of a
  derivative on an entity reads the source on the closure of that entity
  only, and every cell around the entity holds that closure (the commuting
  property of the canonical interpolants).
- Measured on `2 x 3 x 2` (`test_derham_3d.py`): local against dense 1.4e-14,
  6.6e-15, 5.3e-15 (grad, curl, div, k = 0), 7e-14, 4e-14, 1e-11 (k = 1, the
  last on entries up to 648); `curl grad` 2.7e-15 / 1.2e-14, `div curl`
  2.6e-14 / 1.1e-11 (k = 0 / 1). Lowest order gives the incidence matrices:
  two, four and six `+-1` per row (`+-1 / |K|` for the nodal `DQ_0`). Local
  setup 0.15-0.25 s (compilation), dense 1.6-2.9 s.
- grad and curl are exact on a non-affine mapping (the covariant and
  contravariant Piola maps commute with them). div is not, into a broken
  space composed with the cell map: `div(J v / det J) = div_hat v / det J`,
  so the image is `DQ_k / det J`. Measured with `det J = 1 + 0.3 z`: residual
  5e-2 (k = 0), 2e-2 (k = 1), refused with a message naming the cause; the
  former test mapping (`det J = 1`) fits. The `L^2` space that closes the
  complex on curved cells is the one mapped with `1 / det J`: written since
  2026-10-12 as `local_l2_piola_basis` (`_by_logical`), `phi_hat / |det J|`
  ("L2 Piola", option 1 of Shipton, Gibson and Cotter 2018; `|det J|` to match
  the RT map, whose divergence is `div_hat v_hat / |det J|`). An option: the
  composed `DQ_k` stays the default (the shallow-water example on the sphere
  relies on it). On `det J = 1 + 0.3 z`: div fits, local against dense 1e-15
  / 7e-15, `div curl` 4e-15 / 6e-15 (k = 0 / 1). On an affine mesh it is the
  composed space scaled per cell: the mixed Poisson errors are identical
  digit for digit. On a smooth non-affine self-map of the cube
  (`x + 0.3 x (1 - x) (1, -1, 0.5)`), 2 -> 4 cells, both converge alike
  (potential rate 0.80 composed / 0.84 L2 Piola at k = 0, 1.84 / 1.81 at
  k = 1): such cells are affine up to `O(h^2)`, where the composed space loses
  nothing yet; the difference is expected on meshes whose cells stay
  non-affine under refinement, not measured.

### Block containers (`block_discrete_derivative`, `GluedSpace`, 2026-10-12)
- One `local_discrete_derivative` per patch, read through the two block
  numberings with their signs (`u_local = s u_global` on both sides). A target
  DOF on an interface belongs to several patches, each of which computes the
  same full row (the moment of a derivative on an entity reads the source on
  that entity's closure only, which each of those patches holds), so the
  patches' shares are averaged, as the cells' are inside a patch. Checked on
  the warped rotated 2x2x2 box: `G p` read in each patch equals the derivative
  of `p` read in that patch to 3e-15 (curl into RT_1) and 5e-15 (grad into
  N_1).
- `GluedSpace` is the container's space in the global numbering as a
  colouring reads it (`dofsl` zeros, `connectivity` of every patch's cells):
  what `node_block_inverse` needs, no more.
- `concatenated_dof_table` (2026-10-12) is the same table for a weakly glued
  (Nitsche) container: the patches' DOFs end to end, nothing shared, no sign.
  With it `block_discrete_derivative` maps a GLUED potential into the broken
  field unchanged (one holder per target row, so nothing is averaged), which is
  what the Hiptmair smoother of that container needs (solvers NOTES).

## Kernels (`kernel_basis.py`, `kernel_function.py`)
- `KernelBasis.centers` is always a `jnp.ndarray`. `learnable_center_bool`
  declares a role (`trainable(self, flag, field="centers")`) and no longer
  chooses a storage (it used to be `jnp` -> child, numpy -> `aux_data`, i.e.
  a compile-time constant). Frozen centres therefore stay batchable instead
  of being written in the HLO, and two sets of centres stop being two
  treedefs: the case the whole trainable/frozen split was built for.
- `learnable_kernel_bool=False` is a barrier on `kernel_function`: the kernel
  is frozen whole, even if built with `learnable_sigma=True`.
- `GaussianKernel.sigma` and `ExponentialKernel.sigma` are always arrays for
  the same reason: freezing `sigma` as a float would make it a compile-time
  constant, one treedef per value and a non-batchable kernel. (The module
  docstring still described the older float/array split; it was corrected.)
- Matern-3/2 and 5/2 (2026-10-04): written as functions of `d = x - y` with
  `custom_jvp` rules. Autodiff through `sqrt(|d|^2)` gave `nan` gradients and
  Laplacians at `x = y`, i.e. whenever a collocation point is a center, while
  the true values are finite (`grad k = c(r) d`, Laplacian at 0 `-3 dim /
  sigma^2` and `-5 dim / (3 sigma^2)`). A double `where` is not enough: it
  freezes `r` to a constant at 0 and returns a Laplacian of 0. Each rule
  writes the smooth gradient; `e^{-a r}` gets a tangent that vanishes at 0,
  which is exact for every derivative a Laplacian takes (that tangent is
  multiplied by `d`). Third derivatives at 0 are not covered (Matern-3/2 has
  none there anyway). Verified against plain autodiff away from 0 (1e-15) and
  by collocation with points on and off the centers (same errors, decreasing
  as h^2 for 3/2 and h^2.7 for 5/2).
- `second_derivative` was removed from the four collocation bases: no caller,
  the Laplacian goes through ParamFunction derivatives, and no other basis
  family has it. `derivative` stays: it is the shared basis interface.
- `DeepFeatureGaussianKernel`: the log parametrisation of the per-feature
  bandwidths keeps `w` positive under unconstrained gradient descent; the MLP
  is trainable through its own `Linear` layers.

## Random-network bases (`random_network_basis.py`)
- `RandomFeaturesBasis` is a random-feature / extreme-learning-machine
  analogue of a translated kernel (`KernelBasis`): `(W_j, b_j)` drawn once and
  frozen, only the downstream linear coefficients are fit by the collocation
  solve. `RandomFeaturePOUBasis` follows Chen, Chi, E and Yang, "Bridging
  Traditional and Machine Learning-based Algorithms for Solving PDEs: The
  Random Feature Method", arXiv:2207.13380, eqs. (2.5)-(2.8): local
  coordinates `x_tilde_n = (x - x_n) / r_n`, features `phi_nj =
  sigma(k_nj . x_tilde_n + b_nj)`, window `psi_n = prod_k
  pou_window_1d(x_tilde_n[k])`, basis `Psi_nj = psi_n phi_nj`.
- `weight_scale` (2026-10-30) is the paper's `R_m`, the spread of the drawn
  `k_nj` and `b_nj` (normal here, uniform in the paper). With unit weights
  on local coordinates in `[-1.25, 1.25]` a `tanh` feature is close to
  linear, so the frozen features span a low-degree space; sharper layers need
  a larger spread. Both `k` and `b` are scaled, which keeps the distribution
  of the transition points `-b / k`.
- The windows sum to one only where every point has its neighbours: patch
  centres put at the cell centres of a grid leave `psi = 1/2` on the domain
  faces. Measured on the 3D advection-diffusion example
  (`advection_3D_fem_patchwise.py`): relative L2 error near 1 with such
  centres, 2.6e-3 with the grid nodes (boundary included) as centres, same
  number of functions. The caller chooses the centres; the example says it.
- All arrays (centres, radii, `w`, `b`) are always `jnp`: the flags declare a
  role through `trainable`, they no longer choose the placement (`jnp` ->
  child, numpy -> `aux_data`, a compile-time constant). A frozen feature
  block stays batchable instead of being hard-coded in the HLO. (The module
  docstring still said frozen arrays were numpy; corrected.)
- `DeepBasis` exposes a `KernelBasis` shape (`nb_centers`, `centers`,
  `kernel_function(x, y, i)`) because
  `CollocationVariables._classical_evaluate_*_pure` reads those directly (not
  `basis.__call__`), so it plugs into `EllipticCollocationScheme` unchanged.
  `centers` is an unused numpy placeholder kept for its shape.
- `kernel_function` must stay a bound method, never an `__init__` closure: a
  plain callable is classified static `aux_data`, and a closure would freeze
  over the original (untraced) `self.net`, ignoring the weights JAX perturbs
  in a fresh `tree_unflatten`ed copy, making gradients with respect to them
  structurally zero. A method binds `self` to whatever object it is called
  on. Same for the random-feature bases (current `w`/`b`).
- `DeepBasis.derivative` takes row `i` of `jax.jacobian` of the whole network
  output instead of selecting output `i` inside the differentiated closure:
  under `jit` one shared network trace serves every `i`, whether called in a
  Python loop or a `vmap`. With the per-index closure XLA deduplicates only
  under `vmap`; a Python loop re-traced the network once per basis function
  (verified empirically: ~8x more `dot` ops in the compiled HLO for a small
  MLP). The random-feature bases have
  independent `(w_j, b_j)` per function, so a per-index Jacobian is fine.
- `all_values` (both `DeepBasis` and `RandomFeaturePOUBasis`) is the batched
  fast path for `CollocationVariables`: one network evaluation instead of
  `nb_centers`; for the POU basis `psi_n` once per patch, removing the
  `n_features_per_patch`-fold redundancy of vmapping `kernel_function`.

## Cell families of the local bases (2026-11-06)
- `BSplineCells` (`local_bspline_basis_by_logical`) and
  `HermiteBezierCells` (`local_hermite_bezier_parametric_by_logical`):
  the per-cell data and the per-cell evaluation that let every cell of
  every patch go through one kernel (meshes/cell_family.py, meshes NOTES
  "One family of cells"). B-splines: the span's 1D extraction rows
  `(d, p+1, p+1)`, any regularity, the same operations as
  `_bspline_scalar_from_reference`. Parametric HB: the derivative scales
  `h_a^q` `(d, 2(n+1))`, the same products. The physical-frame HB has no
  family (its cell box is read from the map).
- `VariablesPatchSpace.basis_jets` reads the family (`_cell_basis_jets`):
  one program per number of points for every patch (56 programs of
  `_patch_basis_jets` on the JET wall mesh before).

## Periodic Lagrange factor (`PeriodicLagrangeDofMap`, 2026-11-12)

Why a DOF map and not a periodic mesh: the toroidal factor of a section x phi
space is one interval mapped affinely onto ``[0, 2 pi)``; the two ends become
one point only through the numbering (node index modulo ``n k`` along the
periodic axis). A mesh wrapped on itself would put node 0 at ``phi = 0`` in
the last cell, a wrong geometry. ``periodic_lagrange_dof_map(axes)`` is the
factor map of ``glued_tensor_dof_map``; ``TensorBasis``, ``tensor_mesh``,
``tensor_assembly`` (several cells in the factor) and ``KroneckerTransfer``
needed no change. The spline route (``periodic_extraction``) stays the one
for C^k containers. Used by the 3D JET example on the aligned mesh
(plasma ``3d_anisotropic_diffusion_tokamak_jet_aligned.py --kind fem1d``).
Test: ``test_periodic_lagrange_factor.py``.

## Reference tables as one compiled program each (2026-11-16)

- The tensor Lagrange table (`_lagrange_table`, behind `local_lagrange_basis`,
  `local_lagrange_basis_by_logical`, `LagrangeCells` and the unstructured
  reference cell), the Taylor table (`_taylor_table`) and the RT / Nedelec
  reference functions (`_reference_vector_shape_functions`) are module-level
  `jit`s, static on `(order, dim, out_dim, form)` (`(order, kind)`). Called
  eagerly -- under an eager `vmap` or `jacfwd` from an evaluation, a
  projection, a point location -- each of their dozen operations compiled one
  program per batch shape (suite profile: `local_lagrange_basis` 2007,
  `_lagrange_1d_dot` 750, `_reference_vector_shape_functions` 577,
  `local_lagrange_basis_by_logical` 330, `local_taylor_basis` 280 programs).
  Now one program per degree and shape, shared by every mesh; inside a trace
  the call is inlined. The mapping part (`F^-1`, the cell's centre and size)
  stays outside: it reads the mesh. Measured, 11 basis-heavy files:
  4651 -> 3685 programs, 70.7 -> 55.5 s of compilation (RT reference
  182 -> 20, 3D vector elements 978 -> 613, manifold mesh 625 -> 415).

## Dead code removed, DOF map helpers (factorisation audit batch E, 2026-11-18)

- Removed, no caller in scimba nor the sibling repositories:
  `plane_wave_basis` and `_plane_wave_directions` (the section above on the
  directions is history), `_rt_span`, `_rt_coefficients` (one-line wrappers),
  `spline_patch.greville_axis` (superseded by `greville_logical`),
  `PatchSpace.point_map`.
- Kept: `basis/spline_1d.py` (re-exports of `scimba_jax.splines`), imported
  by `test_spline_1d.py` and `test_spline_derham_patch.py`.
- `dof_map.py`: the scalar and de Rham B-spline maps share
  `_window_connectivity`, `_side_dofs`, `_greville_points` (the same numpy
  operations, the same tables); the four face/edge maps (structured and
  unstructured) share `_checked_layout` (dimension, entities and DOF count;
  the messages now name the map by its class). Not merged further: a full
  `BSplineDofMap` = one-component `BSplineDerhamDofMap` would need the scalar
  map's `out_dim` coefficients and its every-side boundary rule in the de Rham
  map; a structured edge map with a signs array costs at assembly.
- `hermite_bezier_cells.subdivision_matrices` reads the 1D rows from
  `transfer.hermite_bezier.hermite_bezier_child_values(1, r)` (slopes divided
  by `r`), bit-identical to the former `_child_rows` (checked r = 2..5).

### `lagrange_basis` / `lagrange_space` (2026-11-18, audit batch G)
- The plain Lagrange construction (`AnalyticBasis` + `local_lagrange_basis`
  + its `_by_logical` twin, optionally in `VariablesFE`) was written by hand
  at about 230 sites of tests, examples and benchmarks. Placed here and not
  next to `spline_multipatch.spline_derham_space` (that file was being edited
  by another agent); built the same way (local imports, returns the
  variables).
- Two kinds of local functions, chosen by `value_equal`, because the fast
  paths tell them apart. `LocalBasis` is equal by value and carries the cell
  family: the sum-factorisation plan, the Kronecker coarsening and the cell
  family batch switch on. A plain function does not. Measured when the
  factory always used `LocalBasis`: `test_navier_stokes_preconditioners`
  (pcd, lsc) then took the Kronecker MG coarsening on the Q2 velocity with a
  `SchwarzSmoother` and failed ("a Kronecker coarsening was handed dense
  element matrices"), and `test_fast_assembly` broke on a
  `SumFactorisedOperator`. Hence the default `value_equal=False` reproduces a
  hand-written `lambda`, and the sites that wrote `LocalBasis` pass
  `value_equal=True`.
- The default plain functions are cached per `(order, out_dim, eval_form)`
  (`_lagrange_closures`): stable identity, so rebuilt spaces share a treedef
  (the closure cache `conforming_multi_space_scheme._LAGRANGE` did the same
  for its patches), where a fresh `lambda` per build compared by identity.

## Near-duplicates unified (2026-11-18)

Root note: `notes/architecture_rationalisation_audit.md`, section
"Near-duplicates: basis, meshes, transfer" (clusters, decisions, what was
kept and why). Every change below is bit-identical on the probes of that
section (tables, signs, dtypes, E matrices, basis values and derivatives).

- **One renumbering for the permutation gluings.** `_merged_classes(n, left,
  right)` (connected components of the identified pairs, classes numbered by
  their first member, which `connected_components` already does) and
  `_glued_table(patch_keys, patch_signs)` (DOFs of equal key are one,
  numbered by first appearance, owner = first copy). A gluing method only
  supplies keys: node pairs and poles (nodal), entity keys and signs
  (RT / Nédélec blocks), `vertex * (n + 1)^dim + q` (HB, whose vertices are
  the Q1 nodal classes), distinct keys (`concatenated_dof_table`); the
  periodic unstructured map reads `_merged_classes` for its pairs. Why keys
  and not E: the containers and `derham.py` still read `BlockDofTable`, and
  converging on `ExtractionOperator` (audit axis 5, steps 2-6) needs files
  not open in this pass. The weighted gluings (SVD continuity, traced
  weights, vertex frames) have no classes to renumber: their global DOFs are
  SVD columns or frames, and their E builder is already the shared one.
- **Moment maps: one parent.** `_MomentDofMap` owns the layout default (RT_0
  for a face map, one moment per edge for an edge map), the table (entity
  blocks, then the private interior block), the boundary DOFs (edges, then
  faces) and their positions (edge or face midpoints); `_StructuredMoments`
  and `_UnstructuredMoments` say where the entities and their midpoints
  are; each map keeps its `_entity_blocks` (the orientation rule). Two
  visible changes: `UnstructuredFaceDofMap` without a declared layout now
  takes RT_0 like `FaceDofMap` (it raised), and
  `UnstructuredFaceDofMap.face_midpoints` takes face indices like
  `FaceDofMap.face_midpoints` (it took DOF indices; no caller anywhere).
- **Side names: `_sides(name, dim)`** for every structured map; a side
  beyond the mesh's dimension raises `KeyError` everywhere (the periodic
  Lagrange map raised `IndexError`).
- **`LagrangeDofMap` is `PeriodicLagrangeDofMap` with no periodic axis**
  (one `_layout`, one `build`); `UnstructuredVertexDofMap` is
  `UnstructuredLagrangeDofMap` on the corner columns (`_CORNERS = True`).
- **One nested dissection** (`continuity._reduce`: by sample place, or by
  graph bisection for a separator above `MAX_SEPARATOR`), one jet loop
  (`_jets`).
- **`ExtractionOperator`**: `_replace(**changes)` instead of four copies of
  the 15-argument constructor; `_factor_axis` for `F` and `F^T` (same
  operations, so the gather and scatter jaxprs are unchanged);
  `_cached_device` for the stacked and joined device tables.
- **Local bases**: `utils/tensor_product.outer_table` is the tensor
  product of 1D factors of every local table (Lagrange, Taylor, B-splines,
  HB, the RT / Nédélec span); `_piola(phi_hat, jac, kind)` is the one Piola
  map (square or surface cell), and the physical RT / Nédélec bases are
  their `_by_logical` at the unit-cell point (`_unit_point`).
- **Point bases**: `KernelBasis`, `DeepBasis`, `RandomFeaturesBasis` and
  `RandomFeaturePOUBasis` share the field-less mixin `_PointBasis`
  (`__call__`, `derivative`, `kernel_function` from `_value(i, x)`). The
  treedefs are unchanged (a mixin has no field). `DeepBasis.derivative` is
  now the gradient of one output instead of row `i` of the full Jacobian:
  same values, one reverse pass instead of `n_basis`.
- Kept apart, with the reason in the audit section: `gather` /
  `gather_groups` (hot path), `patch_pattern` / `patch_matrix`,
  `TensorDofMap` / `GluedTensorDofMap` (duck-typed `_factor_variables`
  dispatch in `variables_fe.py` and `transfer/hierarchy.py`), the Matérn
  JVPs, the physical / logical spline de Rham bases.
