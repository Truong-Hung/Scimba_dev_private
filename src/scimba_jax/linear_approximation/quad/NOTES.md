# linear_approximation/quad: design notes

Docstrings say what the code does; this file says why.

## Gauss-Lobatto (`gauss_quad.py`, `gauss_lobatto`)
- Numpy ships Gauss-Legendre only, so the rule is built here: interior nodes
  are the roots of `P'_{n-1}`, weights in closed form
  `w_i = 2 / (n (n-1) P_{n-1}(x_i)^2)`, endpoints included.
- Why it is in scimba although it integrates two degrees less exactly than
  Gauss for the same cost (`2n - 3` against `2n - 1`): its points are the
  nodes of a Lagrange basis of degree `n - 1`. A mass matrix assembled with it
  is `M_ij = w_i delta_ij`, diagonal by construction, and inverting a mass
  becomes a divide: mass lumping as a quadrature choice rather than a
  manipulation of an assembled matrix. `rule="lobatto"` puts points on the
  cell boundary, which is what makes a nodal mass diagonal.
- Caveat: the identity holds only if the basis nodes and the quadrature
  points coincide. Scimba's Lagrange basis uses equispaced nodes, which are
  the Lobatto points for `n <= 3` (Q1, Q2) and differ beyond. At Q3 and above
  the matrix is merely nearly diagonal, and taking its diagonal is an
  approximation whose cost has to be measured (lumping rules in
  `variables/mass.py`, see `variables/NOTES.md`).

## Caching and value equality (`_tensorized_quad_arrays`, `UnitSquareTensorized`)
- Meshes are rebuilt many times (convergence sweeps, repeated solves): the
  arrays are memoized per `(dim, order, rule)`, so construction is free after
  the first call and returns the same array objects every time, hence
  identical pytree `aux_data` for identical setups.
- Instances compare and hash equal when `(dim, order, rule)` match. Without
  this, `aux_data` hashing falls back to object identity and every mesh
  rebuild invalidates the JIT caches.
- The uploaded arrays are concrete even when the rule is built inside a trace
  (`constant_table`, under `ensure_compile_time_eval`). Value equality makes a
  rule built in a trace interchangeable with an eager one, so a jitted helper
  traced on the first reuses its trace (and the arrays it read) for the
  second: tracers there leaked into the next eager call
  (`UnexpectedTracerError` in the mesh storage, meshes/NOTES.md, 2026-10-29).

## Uniform rule and per-axis products (`rule="uniform"`, `ProductQuad`, 2026-10-23)
- `rule="uniform"` is the midpoint rule on `[0, 1)`: `order` points at
  `(k + 1/2) / order`, weights `1 / order`. On one cell spanning a period it
  integrates every trigonometric polynomial of degree below `order` exactly
  (the trapezoid rule of a periodic function, shifted). That is the global
  quadrature of the Fourier factor in phi (notes/fourier_toroidal_plan.md):
  `2 N + 1` points for the mass and stiffness of modes up to `N`, more to
  de-alias a coefficient that depends on phi.
- `ProductQuad(quad_a, quad_b)` keeps each factor's rule: volume points are
  the pairs, `a` slowest (the order `tensor_mesh` concatenates coordinates
  in). Faces are the `a` faces times `b`'s volume rule, then `a`'s volume
  rule times the `b` faces, in the face order of the product cell (axis by
  axis, low then high).
- The face arrays must have one shape for all faces, and a section face
  times 7 angle points has more points than a section volume times the two
  angle end points. Faces are padded to the largest count with zero weights
  at a valid point (the face's first point), so every consumer (stored
  geometry, flux kernels) sees a rectangular table and the padding
  contributes nothing.
- Equality is by value on `(type, quad_a, quad_b)`, as for
  `UnitSquareTensorized` (same reason: `ref_quad` sits in the mesh's
  `aux_data`). `order` reports the larger factor order, for consumers that
  read it as a size hint.
- Two equal Gauss rules give exactly `UnitSquareTensorized(dim, order)`
  (points, weights and faces, tested), so the product is a strict
  generalisation.
- Unstructured meshes read the rule of each face type
  (`_face_tangential_points(edge)`, meshes/NOTES.md); they read face 0 for
  every face before, which an anisotropic product breaks.
- Structured meshes still read face 0 in the 1D fast path only, where the
  two faces are points.

## Removed: `montecarlo.py`, `sparse_grids.py` (2026-10-31)
- Both held a module docstring only, while `quad/__init__.py` announced
  Monte Carlo and sparse-grid rules. Nothing imported them; deleted, and the
  package docstring now names what exists (Gauss rules and their variants).

## Gauss-Lobatto nodes are real float64 by construction (2026-11-05)
- `gauss_lobatto` took the interior nodes from `Legendre.roots()`, a general
  eigenvalue solve. On some numpy/LAPACK builds (seen on a Python 3.13 checkout)
  it returns a complex dtype with zero imaginary parts; the complex points then
  reached `mapping.local_jac` ("jacfwd requires real-valued inputs") and made
  `ComplexWarning`s in the face points. It now checks `max|imag| < 1e-10`
  (raises otherwise), keeps `.real`, sorts, and casts to float64. Not
  reproduced with numpy 2.3.2; test: `test_gauss_lobatto_rule_is_real_floating`.

## Reasons moved from docstrings (2026-11-18)

### abstractquad.py: constant_table
- A rule compares by value on its parameters and sits in the mesh's
  `aux_data`: a jitted function traced on one mesh reuses its trace for every
  equal mesh, together with the arrays it read from this rule. A rule built
  inside a trace (a mesh made in a jitted or vmapped function) would otherwise
  hold tracers, and the next eager call on an equal mesh would read them
  (`UnexpectedTracerError`, see "Caching and value equality" above).

### gauss_quad.py: composite_rule
- The richer quadrature of a target that is only piecewise smooth inside a
  cell: `f^n o X`, with `X` the foot of a characteristic, has the cell edges
  of `f^n` inside each cell. The composite rule gives more points that still
  sit in the cell.
