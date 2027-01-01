# mapping: Field mappings and fitting

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Field patch mappings (`field_mapping.py`, 2026-10-26, plan step S1)

- `FieldSpace(kind, degrees, knots, periodic)`: a tensor product of 1D
  factors of one kind, `"bspline"` (any knots, open or periodic, the
  evaluation of `bsplines.py`), `"hermite_bezier"` (breaks, coefficient
  `v (n + 1) + q` = `d^q x / dt^q` at break `v`, `t` the direction's global
  parameter), `"lagrange"` (C^0 Q_p on breaks, equispaced nodes) and
  `"bernstein"` (C^0 Bezier on breaks). Coefficients in C order over the
  directions, `(n_1, ..., n_d, D)`. Reference dimension any (curves are
  `d = 1`). A factor returns the global index and the derivatives of the
  functions alive at each point (`factor(axis, t, n_deriv)`); the tensor
  product is one `einsum` over local gathers (`jets`).
- The piecewise-polynomial kinds evaluate fixed monomial tables (Python
  floats, cached per degree) by Horner's rule: no power, nothing numpy in a
  trace; derivatives in `t` scale by `(1 / h)^q` by repeated
  multiplication, the HB functions by `h^p` (the note's `alpha`).
- Breaks and knots are children (a learned parametrisation, two patches of
  one structure share a treedef); kind, degrees, periodic flags are aux.
- `FieldPatchMapping(space, coefficients)`: a `_QuadMapping` whose forward is
  the field (inverse: the shared projected Newton), `jets(y, k)` the
  parametric derivatives. `from_bspline_surface(surface, box)` restricts a
  `BSplineSurface` to a box by knot insertion (multiplicity `p` at the box
  edges, as `split_curve`): the same map as `SplinePatchMapping(surface,
  box)` to 4.4e-16 on a sub-box. `SplinePatchMapping` and
  `LagrangeQuadMapping` stay as they are (their fast paths); the Lagrange
  kind on one cell is `LagrangeQuadMapping` to 1e-13.
- Measured: each kind reproduces a degree-3 polynomial map to 1e-13; jets
  equal nested `jacfwd` of the forward to 1e-11 (second derivatives); the
  inverse round-trips to 1e-14 on a curved (annulus sector) HB cell.

### HB interpolant, polar disk and star polygon (2026-10-28, plan step S9)

- `FieldPatchMapping.hermite_interpolant(space, mapping)`: the HB field
  whose coefficient at vertex `v` and orders `q` is `d^q F` there (all
  derivative tensors up to `sum n_a` in one compiled call; the map is a
  pytree argument, so the sectors of one function share one compilation).
- `macro_mesh_polar_disk(radius, angles, geometry_cells, order)`: sectors
  that are HB interpolants of the polar map with `r_in = 0`, the side
  `y_0 = 0` collapsed to the centre (one macro node per sector there, all
  at the centre: a single node would make that edge shared by every
  sector). The radial factor is exact, the circle approximated (3e-3 on
  1 x 2 cells of 120 degrees). Isoparametric for an HB solution space on
  nested cells, so C^1 at the pole is exact.
- `macro_mesh_star_polygon(valence, radius, center, rotation)`: a regular
  polygon in `valence` bilinear quadrilaterals (centre, two edge midpoints,
  the polygon vertex between them): an extraordinary vertex of any valence
  with analysis-suitable gluing data.
- `_newton_inverse` at a singular Jacobian (a collapsed side): the step
  is replaced by a move halfway to the centre of the reference cube, and
  the singular matrix by the identity before the solve (test `det^2 <=
  1e-26 prod |column|^2`, polynomial in `J`). Without the second part the
  value was right but `jacrev` through the loop (the basis derivative at a
  physical point) was NaN: the unselected branch's cotangent. A regular
  map never takes the branch; the seed falls back to the centre when it
  is not finite.

## Field fitting (`field_fitting.py`, 2026-10-26, plan step S2)

- `fit_field(spaces, params, targets, extraction, fixed, fit_entries,
  unit)`: least squares of `x_h = B E g` (B the patches' basis at the data's
  reference points, block-diagonal). Unknowns: the free global DOFs `g`
  (some fixed by `fixed`), and optionally entries of `E` (`fit_entries`,
  the factors beta). The residual is affine in the unknowns when no fitted
  entry multiplies a free DOF and no DOF is `unit`: then one dense least
  squares (rank checked, a rank-deficient fit is refused). Otherwise
  Levenberg-Marquardt (`scipy.optimize.least_squares`, analytic Jacobian:
  `d r / d E_ij = B[:, i] g_j`, `d r / d g_j = (B E)[:, j]`, unit DOFs
  parametrised `v / |v|` with the chain `(I - g g^T) / |v|`), started from
  the given entries and the linear fit of the DOFs at those entries.
- Not the KKT and fairing core of `fit_curve` (not factored out): a fit
  through an extraction imposes its constraints structurally (the C^1 E of
  `continuity.py`), and fairing is not needed by the S2 cases. `fit_curve`
  and the separable grid fits stay the B-spline fast paths; a plain
  B-spline `fit_field` equals `fit_curve` to 1e-12.
- The note's curve cases (Guillard and Nkonga), read as decided (Q8): an HB
  chain (`vertex_frame_extraction`, diagonal coupling: each order `p` has
  its own frame vector `X^p_v` shared by the two elements at the vertex,
  scaled by its own beta per element), 41 data points per element at the
  target's parameter `z`. Case 1: the frame directions given (the target's
  unit `d^p X / dz^p` at the vertex), points and betas fitted, linear.
  Case 2: the directions fitted too (unit vectors), Levenberg-Marquardt, 17
  to 56 evaluations. Errors (max / rms of the parametric misfit, geometric
  distance to the curve), elements 3 / 4 / 6:

  | curve | degree | case | max | rms | geometric |
  |---|---|---|---|---|---|
  | X1 | 3 | 1 | 2.2e-2 1.0e-2 2.0e-3 | 1.3e-2 5.1e-3 1.0e-3 | 2.1e-2 1.0e-2 1.8e-3 |
  | X1 | 3 | 2 | 2.6e-2 9.7e-3 1.9e-3 | 1.2e-2 4.6e-3 9.6e-4 | 1.6e-2 7.6e-3 1.6e-3 |
  | X1 | 5 | 1, 2 | below 3e-14 | below 2e-14 | below 3e-14 |
  | X2 | 3 | 1 | 1.8e-2 6.8e-3 1.5e-3 | 1.0e-2 4.3e-3 9.7e-4 | 1.5e-2 6.0e-3 1.4e-3 |
  | X2 | 3 | 2 | 1.5e-2 6.0e-3 1.5e-3 | 7.6e-3 3.3e-3 8.0e-4 | 1.2e-2 5.5e-3 1.3e-3 |
  | X2 | 5 | 1 | 3.3e-4 4.8e-5 3.9e-6 | 1.9e-4 2.9e-5 2.1e-6 | 3.0e-4 4.8e-5 3.9e-6 |
  | X2 | 5 | 2 | 2.2e-4 4.9e-5 3.1e-6 | 1.0e-4 2.2e-5 1.7e-6 | 1.7e-4 4.9e-5 3.0e-6 |

  X1 is a quartic: the quintic chain represents it exactly in both cases
  (the betas take the parametric speed). Rates from 4 to 6 elements: 4.0
  (cubic), 6.5 (quintic X2), the degree plus one. Case 2 is never worse in
  rms (more freedom); its max can be (it minimises the mean). The note's own
  numbers were not available here to compare against.
- A fit through a C^1 extraction (two bicubic HB patches side by side,
  `continuity_extraction` with `order=1`) keeps value and gradient
  continuous across the interface to 1e-12.

## Inverse of a field mapping: a sampled seed (2026-10-31)

- `FieldPatchMapping.seed` (the shared Newton of `_QuadMapping.inverse`) is the better (smaller
  residual) of the corners' bilinear inverse and the nearest image of a
  grid of the reference square (one point per coefficient and direction,
  at most 32). The bilinear seed alone failed on strongly curved patches:
  the pieces of scimba-plasma-dev's flux-aligned mesh that turn by nearly
  a full loop around the core (0.98 off in the reference square after
  Newton, hence an L2 error of 593 from `l2_error`, which evaluates at
  physical points through the inverse), and a 340 degree annulus sector
  in `test_field_mapping.py` (0.92 off, now 1e-14). The grid images do not
  depend on the point, so under `vmap` they are computed once.

## `mapped_points`: padded field maps, and the inverse (2026-11-06)
- The concrete branch also pads the field maps (`padded_fields`, same
  values): the set-up maps the points of 245 patches of different knot
  counts, one program per map shape before (9 + 9 on the JET wall mesh).
- `inverse=True` applies `local_inverse_mapping` the same way; the
  non-conforming interface pairing of `BlockStructuredMesh` uses it (its
  eager inverse Newton compiled one scan per interface: 16). The padded
  map seeds Newton on a grid of its padded coefficient count: same cell
  found (the pairing reads only the cell of each quadrature point).

### `macro_mesh_rectangle` (2026-11-06)
- A structured grid of order-`p` straight quads: what an isoparametric
  `Q_p` space on a rectangle needs (`UnstructuredLagrangeDofMap` refuses a
  `Q2` basis on the order-1 cells of `macro_mesh_rectilinear`). Nodes
  equispaced in tensor order `i (p + 1) + j`, `i` along `x`; the cells are
  `bilinear` mappings. Nested levels through `mesh_hierarchy`.

### `padded_fields` memo (2026-11-07, perf pass 4)
- The same mapping object is padded again by every set-up call
  (`mapped_points` of each patch side and level: 5192 calls, 2.1 s of the
  JET g1 r2 multigrid set-up under cProfile). Kept per object (a weak
  reference, and the identity of its leaves: a mapping rebuilt or given new
  coefficients is padded again), concrete trees only, 4096 entries.

### `many_jets` (2026-11-07, perf pass 5)
- `FieldPatchMapping.jets` of many concrete maps at the same points: padded,
  stacked by padded structure, `JETS_MAPS = 64` maps per call
  (`_stacked_field_jets`, one shape). scimba-plasma-dev's `flux_block_mesh`
  evaluated each piece's Jacobian and corners one call at a time (1060
  pieces on MAST-U over the two calls: 2.7 s under cProfile).
