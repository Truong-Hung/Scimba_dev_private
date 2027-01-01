# galerkin/dg: Fluxes, elliptic DG scheme, preconditioners

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Fluxes (`flux.py`)

### Value equality (`_FluxIdentity`)
- A flux lives in the `aux_data` of its scheme (its constants are Python
  floats), and JAX compares the `aux_data` to reuse an executable. Without
  `__eq__`, two `SIPGFlux(sigma=60, h=None)` built separately differ and two
  identical patch containers share no executable. Measured: with
  `BlockStructuredMesh`, one of the only two causes of unequal treedefs
  between containers built identically.
- Falls back to identity when an attribute is not hashable (a future flux
  carrying a dict): never worse than before.

### A flux returns its contribution with the test function included
- `CenteredFlux` used to return the bare average and contributed exactly zero
  to the residual: the assembly recovers each basis function's contribution by
  differentiating with respect to the test coefficients, and a flux that
  ignores `v` differentiates to nothing, with no error.

### Diffusion tensor on a vector field (`_apply_diffusion`)
- `SIPGFlux` and `NIPGFlux` used to write `A @ grad` for every field. On a
  vector field's `(out_dim, dim)` Jacobian this contracts the component axis.
  Harmless when `A` is a multiple of the identity or when `out_dim == dim`
  makes the shapes conform (system diffusion-advection, Gray-Scott), wrong
  otherwise. Fix: contract the last (spatial) axis. The scalar branch is the
  original expression, so scalar callers compile the same graph.
- A per-component diffusivity scales the rows of the Jacobian: a different
  operator, hence `DiagonalSIPGFlux`.

### SIPG penalty
- `sigma = p (p + 1)` is provably coercive on affine cells only. On the O-grid
  disk (`solve_laplacian_unstructured_2d.py`) it leaves negative eigenvalues
  (down to -1.9 at p = 1); `2 p (p + 1)` was clean at every order and
  refinement tried. A stationary solve can still look fine; a time scheme
  re-solves the same operator and amplifies them: 6 implicit Euler steps of
  the heat equation blew up by ~4e6.
- `h=None` (each face's size) is required on mapped, block-structured and
  unstructured meshes: one global `h` is too weak on large cells (coercivity
  lost) and too strong on small ones (conditioning). Factor 39 measured under
  a mapping (see the CLAUDE.md trap on local `h`).
- The penalty is scaled by `n^T <A> n`: a constant penalty does not dominate
  the consistency term of an anisotropic `A`. `NLSIPGFlux` used to be the only
  one doing it; it is now an alias kept for its name.

### Helmholtz (`HelmholtzSIPGFlux`)
- The symmetry term applies `Λ` as the transpose of the consistency term,
  which makes the form complex symmetric (`A^T = A`) and lets the adjoint be a
  forward solve (`LinearKrylov(adjoint="complex_symmetric")`). The first
  version applied `Λ` to the test gradient as to a trial one: consistent but
  5.6 % of `|J|` asymmetric on a PML, and the preconditioned adjoint did not
  converge.
- UWVF jumps (Cessenat and Després 1998): with an interior penalty instead, a
  plane-wave enriched basis was 20 times less accurate.

### Stokes (`StokesDGFlux`)
- Symmetric convention of the volume form (continuity `-(div u, q)`; Hansbo
  and Larson 2002, Cockburn, Kanschat and Schötzau). Velocity degree k,
  pressure k - 1: inf-sup stable with no pressure stabilisation, zero pressure
  block as for Taylor-Hood. Convection: Lesaint-Raviart upwind on the average
  velocity.
- `viscosity` is a `jnp` leaf: a float would sit in the scheme's `aux_data`
  and recompile the whole solve at each Reynolds number.

### Upwinding (`UpwindFlux`)
- scimba writes advection in non-conservative form (`EllipticWeakForm` gives
  `sum_K ∫_K (b.grad u) v`, no face term), so there is no centred flux for a
  penalty to compose with. Integrating the conservative form by parts gives,
  relative to that volume form, `-(b.n) [u] {v}` (consistency) plus
  `1/2 |b.n| [u][v]` (upwind penalty); both live in the class.
- The penalty alone (what the class used to be) is not upwinding and makes
  things worse. Boundary layer `u' - u''/Pe = r`, Pe = 500, Q1, 16 cells:
  SIPG alone L2 4.7e-02, overshoot 1.4e-03; SIPG + penalty only 4.1e-01,
  overshoot 1.20 (amplitude 1.5); SIPG + full term 1.1e-02, overshoot 1e-17.
- On the boundary, the weight `|b.n|/2 - b.n/2` is zero on outflow, which
  `|b.n|` alone cannot express.

### Babuška-Zlámal
- The penalty used to be written through the normals as vectors and
  multiplied componentwise: a `(dim,)` result instead of `(out_dim,)`, correct
  in 1D only.

### Riemann fluxes (`ApproximateRiemannFlux`, LLF, LF)
- Toro sec. 10.3, LeVeque 2002 sec. 12.5 and 15.3. LLF and global LF differ
  only in the wave speeds.
- 1D: the formula assumes the left state at smaller x, so with `nL = -1` the
  states are swapped and the flux negated. This keeps
  `F(uL, uR, n) = -F(uR, uL, -n)` for any state-dependent `S_L`/`S_R`.
- The denominator is guarded against `S_L == S_R == 0`: the branch is never
  selected, but `jnp.where` evaluates it and a 0/0 poisons gradients (same
  family as the `x ** p` under `vmap` trap).
- LLF reduces to exact upwinding when `f'` keeps one sign on `[uL, uR]` (so
  linear advection and Burgers share the class); at a sonic point it adds the
  dissipation that rules out an expansion shock.
- Systems: `dflux_fn` returns one bound (`|velocity| + c` for Euler) shared by
  every component. The `sod` dataset of `benchmarks/benchmarks_jax/dg_hyperbolic`
  does this (`out_dim=3`, `flux=llf`).
- ND: the sign swap is a 1D shortcut, but the LLF closed form
  `{F(u).n} - alpha/2 [u]` needs no swap, so a two-argument `flux_fn(u, n)`
  computes it directly (`2d_shallow_water.py`). `dflux_fn` stays isotropic.

### Finite-volume Riemann solvers in DG (`HyperbolicFluxDG`)
- FV and DG ask the same question of a face; only the states differ (cell
  averages, polynomial traces). The adapter reuses `finite_volume.hyperbolic`
  (Rusanov, HLL, HLLC, Roe, any dimension); the DG-side `HLLFlux`/`HLLCFlux`
  it replaced are gone.

### Composition
- `SumFlux`: one flux per term (penalty for diffusion, upwind for advection);
  each part testable on its own and replaceable by a learned flux.
- `PerSpaceFlux` (2026-10-03, mono/multi merge): one penalty per degree in a
  Taylor-Hood-like pair, where one system flux over-penalises one space or
  under-penalises the other.

### One trace penalised: `HdivSIPGFlux`, `HcurlSIPGFlux` (2026-10-12)
- What a Raviart-Thomas / Nedelec patch needs where it is glued weakly
  (`BlockStructuredFEscheme`): `-{D u}.[T v] - {D v}.[T u] + sigma/h [T u].[T v]`,
  `T` the trace the element is conforming in (`u.n`, `n x u`) and `D` the
  derivative its form integrates by parts (`div`, `curl`). The face term of
  `-grad div u . v` is `-div u (v.n)`, that of `curl curl u . v` is
  `-curl u . (n x v)`; summed over the two sides with the left normal they give
  the averages and jumps above. The other trace is left free, as it is in the
  conforming space: penalising every component (`SIPGFlux`) would be another,
  over-constrained space, and is refused by the container.
- Written as fluxes on the traces, like the nodal Nitsche term this container
  already used, not as `x_n_mu` ParamFunction forms: the interface contract of
  the block container (`interface_flux_rows`) hands a flux the two sides'
  values and Jacobians and the left normal, and nothing in the Galerkin code
  reads `x_n_mu`. The shared skeleton is one class (`_TracePenaltyFlux`), the
  two elements differ only by `_trace` and `_derivative`.
- One row per side (`(1,)`): a vector element has one coefficient per shape
  function. A field whose size is not the normal's (several fields, a nodal
  vector space) is refused at trace time.
- Penalty: `10 (k + 1)^2` gives rates `k + 1` on mapped and rotated patches
  (galerkin/fem NOTES). Without it (`sigma = 0`, consistency terms only), 2D
  at two cells per patch: the glued jump is 15x (RT_0) and 690x (N_0) larger,
  and the N_0 error is 0.49 against 0.065; RT_0 alone still converges there
  (0.064 against 0.058), so the jump, not the error, is the control both share.

### The tangential trace of a viscous term: `TangentialSIPGFlux` (2026-11-18)
- Third case of `_TracePenaltyFlux`, for `nu (grad u, grad v)` on a
  divergence-conforming velocity (the spline H(div) member, Stokes on
  `H(div) x L2`): `T w = w - (w.n) n`, `D w = (grad w) n`. Needed one
  change of the skeleton: `_derivative(jacobian, normal)` (the RT and Nedelec
  cases ignore the normal), and `_scale()` (1, here `nu`) on the three terms,
  so a batch over `nu` reaches the face terms (`viscosity` a `jnp` leaf, as
  `StokesDGFlux`).
- Used on top of a strong gluing (the normal trace shared by `E_hdiv`), so
  `[u] = [u_t]` there; the tangential projection makes `boundary_call` the
  Nitsche term of the tangential trace alone (the FEM boundary uses
  `TangentialNitsche`, its ParamFunction twin, physical_models NOTES).
  A larger sigma worsens the Hiptmair cycle on 3D Nedelec (solvers NOTES).

## The scheme (`elliptic_dg_scheme.py`)

### One scheme, several spaces
- `EllipticDGscheme` is the DG scheme; `EllipticDGschemeMonoSpace` is its
  one-space case, a thin subclass kept for its single-array API (DOFs
  `(n_cells, k, o)`, blocks `(cells, couplings)`, `scheme.variables`). Volume
  terms, interior faces, boundary conditions per side (Dirichlet through the
  flux, Neumann/Robin through their boundary weak form), `boundary_scale`, the
  fast engine and the jet faces are written once, in the general scheme.
- Each space (`VariablesDG`) has its own basis on the same refinement, so
  every variable is read in the current cell. Spaces on different meshes,
  read by point evaluation, were supported until 2026-09-11 and removed
  (`check_same_refinement`).
- Two readings of the state. The weak form receives one function per space
  (the function itself with one space) because the physics is written per
  unknown. The numerical flux receives the whole state at a face, every
  space's trace concatenated, and a test function nonzero on the equation's
  space only, so one formula writes every equation (`StokesDGFlux`). With one
  space it receives that space's trace as before (a scalar's gradient rather
  than a `(1, dim)` Jacobian). The flux of equation `s` is
  `flux.for_space(s)`; `PerSpaceFlux` keeps one penalty per degree.
- Dirichlet is the flux's business: DG has no DOF on the boundary, so the
  data is a ghost state handed to `boundary_call`. It is the system's ghost:
  on a face, each space with a Dirichlet condition there gives its datum, the
  others their interior trace. `StokesDGFlux` writes the continuity row
  against the velocity's datum.

### Cell and face geometry
- `_cell_measure` is taken from the cell's own quadrature weights, which
  already carry the mapping's Jacobian: it tracks a learned mapping with
  nothing extra to update.
- `_cell_size` (`|K|^(1/dim)`) is a cell-wide length for what has no face to
  measure across (artificial viscosity). The interior-penalty fluxes use
  `_face_length`: on a stretched cell `|K|^(1/dim)` is the geometric mean of
  its sides, too long across the thin direction.
- `_face_length = min |K| / |F|`, the height of the cell across the face. It
  is `h` on a square or a cube, as `|K|^(1/dim)` was, and it follows a
  stretched cell: with cells 16 times thinner in x, `|K|^(1/2) = sqrt(hx hy) =
  4 hx` made the penalty on the x-faces four times too weak and SIPG lost
  coercivity. Measured on the learned 2D mapping: a pole of the loss at
  `s_x = -2.45` (1.6e5) that four times sigma removes.
- Between two DIFFERENT cells the penalty is the MEAN of the two inverse
  heights, `h = 2 / (|F|/|K_a| + |F|/|K_b|)` (2026-11-02), not the larger
  one (`min |K| / |F|`, 2026-09-25 to 2026-11-02). Both follow a stretched
  cell (equal on a face between equal cells, so the learned mapping above
  keeps its fix); the coercivity bound of SIPG with the arithmetic average
  `{grad u}` asks for the SUM of the two sides' inverse-trace constants, so
  the mean is enough with `sigma = 10 k (k + 1)`. The larger one penalised
  every interface of the 5-patch O-grid disk where the cells on both sides
  differ (new/old `h` from 0.54 to 2.44 against `|K|^(1/2)`) and raised its
  multigrid count: geometries_2d row 4, Q2, 105 125 DOFs, mg-jacobi, 31
  iterations on 2026-09-22, 38 with `min |K| / |F|`, 31 with the mean
  (28 with the old `|K|^(1/2)`).
- The cell measures (`mesh.cell_measures()`, the mesh's own method since
  2026-10-04, which the DG and `MeshData` each re-implemented) are hoisted
  out of the face loop on purpose. A cell's
  measure costs its full geometry (the mapping's Jacobian at every quadrature
  point) and a face term asks for it twice, once per side, with a traced cell
  index that no common-subexpression pass can share between faces. Measured
  on a 4x4 curved patch at Q2: replacing `h_face` by a constant took the
  interior-face trace from 1.59 s to 1.23 s and the whole assembly from
  2.99 s to 2.45 s.
- `interior_face_geometry`: a face is the same physical point on both sides,
  so an x-dependent field like `A(x, u)` needs an epsilon push into each cell
  to know which side it asks about (`nR = -nL`, so `xR = x - eps nR = x + eps
  nL`). A periodic wrap pair has no such ambiguity, its two sides being
  distinct physical points already. The stored expansion tables are read for
  both sides, which differ (one physical point, two unit-cell coordinates),
  and are indexed by position in `internal_faces_idx` (the same `local_f`).

### `_flux_pair`: one path after the side values
- Every way of obtaining the two sides' values (one basis evaluation shared
  between trial and test, the `ParamFunction` path, the jets of the trace
  tables) shares every line that follows them: the fields, the face length
  and the flux call. A copy in each is how a fast path stops agreeing with the
  slow one.
- Each side's fields are evaluated in its own cell: a coefficient given per
  region (`RegionValue`) is discontinuous across a material interface.

### `_CellDofs`
- A DG term touches the global DOF array in exactly one way, `dofsl[cell]`,
  and that read is the only place it sees the global vector. `_CellDofs`
  answers it from the coefficients of the one or two cells the term is about,
  so a term can be differentiated with respect to those and yield its element
  block directly, instead of a row dense in the global DOF count.
- The index is traced: select, never branch. With one cell there is nothing
  to select; with two the face's cells are distinct, so the select is exact.

### Boundary batches (`boundary_batches`)
- Sides carrying conditions of the same `treedef` (the same traced body) are
  merged into one batch: faces concatenated, each face keeps its own
  `boundary_scale`. A boundary term is a big traced body and the graph grows
  linearly with the number of batches. Measured on a square patch: +3 729
  jaxpr equations per side against 7 893 for the whole interior residual, so
  four Dirichlet sides tripled the compile time for four copies of the same
  code.
- The conditions of an equation are those whose key covers its space; the
  equation must be the one that lives there.
- The per-face scale is a dynamic 0/1 instead of an `if`: two schemes that
  differ by which of their sides is really a boundary must still share a
  traced signature. Looked up by name (`BoundaryScale`).

### Interior faces read by jets (`_face_tables`, `_fast_face_rows_and_blocks`)
- `_face_tables` evaluates the basis as the general face path does (one
  `basis_values` and its `jacfwd` per side and point), once, instead of at
  every assembly. `_jitted_face_tables` is at module level so that its
  identity is stable across constructions.
- The flux reads, per side, every space's value and gradient and the test
  field of the equation's space: with one scalar basis per space,
  `n_spaces (1 + dim)` trial numbers and `1 + dim` test numbers per side. It
  is differentiated with respect to those jets instead of the `2 k` basis
  coefficients the general face path differentiates through (18 in Q2, 32 in
  Q3, and as many pullbacks again for the blocks); the tables contract the
  result. What the flux receives is what the general path gives it, through
  the same `_flux_pair`.
- The four side pairs of one trial space are formed at once as broadcast
  products instead of batched `einsum`s. Measured on the 32^2 shapes (2112
  faces, 3x4 to 3x9 tables): one block costs 0.24-0.40 ms by `einsum` against
  0.08-0.21 ms by broadcast products.
- Eligibility (`_faces_fast_eligible`): for every space one scalar basis for
  trial and test, one component, no post-processing. Anything else keeps the
  general face path. `assembly="auto"` takes the volume terms by the fast
  engine where it applies and the interior faces by jets when eligible; the
  boundary faces always go through the general path.

### Class constants and constructor
- `_JIT_ASSEMBLY = True`: the multi-space assembly is jitted, as it was before
  the Galerkin extraction.
- `STORAGE_NEEDS = "all"`: a DG residual is 69 % faces, and its basis
  evaluation goes through the expansion of `F^-1` there, so it wants every
  stored table. The scheme asks for what it reads (the mesh does not guess);
  the request is monotone (a union), so several spaces on one mesh do not
  starve each other.
- `BLOCK_CHUNK = 1 << 30`: effectively no cap, the batch is set by
  `BLOCK_COLUMNS`.
- `BLOCK_COLUMNS = 600_000` Jacobian columns per batch (cells times their
  local DOFs, a face counting its two cells). A fixed 512 cells or faces per
  batch cost half the assembly once the volume went fast (SIPG Laplacian, Q2
  32^2: 5.0 ms against 2.5 in one batch). Measured in one batch against 512:
  Q2 128^2 46 ms against 75, 283 MB of temporaries against 107; Q3 64^2 29
  against 38 ms, 159 MB against 83.
- `linearization="blocks"` assembles once per linearisation point the cell
  blocks and the couplings of every interior face, per (equation, space)
  pair; `"jvp"` redoes every cell's and face's quadrature at every product.
  Same solution to machine precision.
- `boundary_scale` is a pytree child, so a 0 removes a side's contribution
  without changing the traced signature. One factor per registered boundary
  condition in the model's construction-time order, or a `BoundaryScale`;
  `None` means all ones.
- `__new__`: `EllipticDGscheme(pde, variables)` (the usual case) builds an
  `EllipticDGschemeMonoSpace`, read through DOFs `(n, width)` and one-array
  blocks, which every one-space caller expects. A list (of one space or
  several) builds the general class. Called without arguments (a pytree being
  rebuilt), it changes nothing. `flux_list` is the earlier spelling of
  `flux=PerSpaceFlux(flux_list)`.
- Boundary conditions sit on spaces carrying exactly one equation, and in a
  system either on every space or none: a flux writes every equation against
  the whole ghost state (`StokesDGFlux` reads the velocity's datum in the
  continuity row). A space may receive a datum the flux ignores.

### One basis for trial and test at a face (`_shared_basis`)
- The trial and test spaces are the same object unless the caller asked for
  two, and a face would evaluate that basis for u and for v, on each side,
  plus their Jacobians: JAX does no common-subexpression elimination at trace
  time. Counted on the Q2 square, those eight calls were 920 of the 1853
  equations of one interior face; on a two-space system the boundary blocks
  cost 15 % of the block assembly through the `ParamFunction` path.
- Refused for a Petrov-Galerkin pair, a post-processed space and a
  vector-valued basis, where the shared path would be another computation.
- `_side_values`: every space is read directly through its basis (one
  evaluation and its `jacfwd` per space, one more for a test basis of its
  own), contracted afterwards. The Jacobian is taken of the basis and not of
  the expansions: forward mode through the contraction cost 8 % of run time
  on the 5-patch disk, and the `ParamFunction` route (one function per space,
  each differentiated on its own) cost a two-space Stokes example 12 % of its
  tracing. Only a post-processed space needs that route.
- `_space_functions`: a post-processed space is `Op_s` applied to the
  expansion, handed as a `ParamFunction` and never as a sampled value. Each
  function carries its `freeze("dofsl")` variant for Picard terms.

### Ghost state of a system (`_ghost_masks`, `_ghost_state`)
- Per space `t` other than the equation's: the keys of its Dirichlet
  conditions and a `(n_faces, n_keys)` 0/1 mask, topology computed from the
  face lists.
- When one condition covers every face of the batch (every space Dirichlet
  all around, the usual system), the mask is dropped and the ghost is that
  datum alone, with no `(1 - mask) u_t` term. That term is zero there, but
  autodiff would still differentiate through the other space's trace:
  measured +10 % on the block assembly's compile time of a two-space system.

### Per-term local functions
- The volume forms are evaluated in the cell and not only built there: a
  field that depends on the region (`RegionValue`) is read at that point.
- `_assembly_local_boundary_flux_term_pure` takes every external face against
  the ghost `concat(bc(x) for bc in dirichlet_bc_list)`: the reference reading
  of a Dirichlet system, whatever the sides of its conditions.
- A boundary face's owner is always the left cell: `_build_faces` fills
  `left` first, so `right` is -1 there by construction.
- `_assembly_local_volume_cell_pure`: `jacfwd` over a test-coefficient field.
  Weak forms are linear in the test slot, so the Jacobian in `c` is the
  vector of the per-j integrals, exact, with the trial side computed once per
  quadrature point as the shared primal.

### Paired face flux (`_paired_face_flux_pure`)
- One building block for an ordinary interior face (`idxA`, `idxB` adjacent,
  `xA_quad`/`xB_quad` the same physical point) and a periodic wrap-around pair
  (two genuinely different physical points, no `x_hat`): read each side's
  state, call the flux, `jacfwd` over the concatenated test coefficients,
  split into the two sides' rows. `xA_field` is the epsilon-shifted point on
  an ordinary face.
- The face quadrature is a `vmap` (a scan of the face points was tried: the
  JVP compiled 7.11 s -> 9.20 s on the 5-patch disk, a face carrying 6 points
  where a cell carries 36).

### Boundary faces
- Dirichlet goes through the numerical flux against the system's ghost
  state, which is flux-specific (SIPG and NIPG disagree on a sign). A
  prescribed flux (Neumann, Robin) does not: the boundary integral picks up
  its weak form `a(u, v) - l(v)` on the equation's own space, the same for
  every flux.
- The stored boundary expansion table follows the (increasing) order of
  `external_faces_idx`, while `idf` is a global face index: hence the
  `searchsorted`.
- The cell measure is gathered from the hoisted array instead of recomputed:
  `_cell_measure` is a whole cell's geometry (328 jaxpr equations on a mapped
  patch against a gather).
- `boundary_scale` is applied in `_boundary_rows_scaled` and in every other
  consumer of `boundary_batches` (the Jacobian, the JVP, the blocks).
  Otherwise `J` is not the derivative of `F` as soon as one side is switched
  off, which is precisely the multi-patch case.

### Residual, dense Jacobian, JVP
- The interior-face loop is guarded by `if n_int`: a one-cell mesh has no
  interior face, and `vmap` over an empty range still traces the body.
- `_jacobian_scheme`: each local term is differentiated with respect to the
  full flat DOF vector (a tiny output, a huge input: reverse mode) and
  scattered with the residual's own indices.
- `_jacobian_vector_product` goes through the general local terms, never the
  fast engine: this product is itself differentiated (an adjoint transposes
  it, a preconditioner probes it inside a gradient) and the engine's jets
  refuse a second derivative.

### Blocks (`element_matrices_and_residual`)
- A DG Jacobian has one diagonal block per cell and, per interior face, one
  coupling block in each direction. `cells[eq][t]` holds what a cell's rows
  owe to its own coefficients (volume, its side of every face, its boundary
  faces scaled by `boundary_scale`), `couplings[eq][t]` the
  `(rows, cols, block)` across each face. Each term is the very local term
  the residual assembles, differentiated with respect to the cells'
  coefficients it reads (`_CellDofs` per space); the residual is the primal
  of the same `vjp`.
- The face neighbours are numpy (topology): they do not depend on anything
  traced, and as tracers `coo_from_blocks` could not read them. Seen when a
  multigrid relinearised inside a Newton step then probed its operator: 36
  products per level per step.

### Multigrid coarse levels (`galerkin_projector`)
- Each `(equation, space)` pair is a DG block pair (cell blocks and
  couplings) coarsened by a `DGPairProjector` with the equation's space on the
  left and the read space on the right. The fine blocks must be concrete: the
  couplings' index arrays are the pattern.

### Block products and sparse export
- `block_row_apply` mirrors the FE scheme's `block_row_apply`; there are no
  constrained rows in DG, Dirichlet being imposed weakly. Likewise
  `coo_from_blocks` has no Dirichlet rows (they are in the blocks): each cell
  block gives a diagonal block of the per-cell numbering, each coupling its
  `(rows of cell r, cols of cell c)` rectangle.
- `_linearize_scheme` returns an operator that carries its blocks
  (`BlockMatvec`), so a block preconditioner built at the same point reads
  them instead of tracing the weak form again.

### `interior_face_blocks` (2026-10-24)
- The face kernel of `element_matrices_and_residual` factored out
  (`_interior_face_blocks`, used by both): each interior face's
  `[[LL, LR], [RL, RR]]` before `LL` / `RR` are summed into the cells. What
  a Schwarz subdomain's Neumann problem takes away on the faces its boundary
  cuts (`solvers/schwarz/neumann.py`).

## The one-space scheme (`elliptic_dg_scheme_mono_space.py`)

### What the subclass keeps
- The scheme itself is `EllipticDGscheme`: one space is its first case, and
  every term (volume, interior faces, boundary conditions per side,
  `boundary_scale`, the fast engine, the jet faces) is written there once.
  `EllipticDGschemeMonoSpace` only keeps the single-array API that one space
  allows: DOFs `(n_cells, k, o)`, blocks `(cells, couplings)`,
  `scheme.variables` instead of a list of one, and the local terms in their
  one-array spelling, which the periodic scheme builds on. The face and cell
  geometry helpers are re-exported from the core module.
- `_JIT_ASSEMBLY = False`: a compile-time/run-time trade-off tuned per class,
  and inside a `jit` the engine's jets are differentiated after the trace,
  out of reach of the fallback that catches a `JetOrderError` (see
  `EllipticFEscheme` and the merge traps in `../NOTES.md`).
- `boundary_scale` is keyed by boundary name, never by position:
  `pde.boundary_conditions` is reordered by key on every jit boundary, and a
  positional array would pair the wrong scale with the wrong side. A
  list/tuple is packed into a `BoundaryScale` in the model's
  construction-time order.
- `element_matrices` goes through `type(scheme_pytree)` so that a subclass
  with more face pairs (periodic wraps) contributes its couplings; the
  couplings tuple holds two entries per set of interior faces, which such a
  subclass extends.
- `as_mono_space` serves the machinery that reads a scheme through the
  one-array API (a multi-patch container, a time-stepper) when handed an
  `EllipticDGscheme` on one space: a shallow copy whose class is the
  one-space subclass. No field is added or rebuilt, so nothing is assembled.

### Loop choices, CPU
- The volume quadrature is a `vmap` over the points. `use_scan_quad` (a
  `lax.scan` over them) was removed on 2026-11-18 (architecture audit, axis
  8; user: never seen a gain in practice). The one measured effect was the
  JVP compilation of the 2D geometry benchmark, 6.2 s against 8.3 s on the
  5-patch disk and 11.1 s against 13.6 s on the mixed-refinement row, with an
  unchanged execution on CPU; on a GPU the scan serialised what the vmap runs
  wide.
- `use_scan_cells` (cells and faces by `lax.map`) was removed on 2026-11-18
  (architecture audit, axis 8): on the linearised path it was slower to
  compile and to run than `vmap`, and nothing set it to True. Its only reader
  besides the scheme was the historical per-(cell, j) oracle
  `tests/.../reference_schemes/elliptic_dg_scheme_reference.py` and its test
  `test_dg_cell_assembly.py`, deleted with it.

### Galerkin coarse operator
- A DG prolongation is local by cell, so every fine block lands in one coarse
  block. `P^T A_h P` is not the rediscretised coarse operator: a fine face on
  a coarse face carries `sigma / h_f` where the coarse scheme would write
  `sigma / (2 h_f)`, so `P^T A_h P` is the coarse SIPG operator with the
  penalty doubled on the coarse faces. A DG level imposes nothing strongly,
  hence `fine_scheme` is unused.

## Preconditioners (`preconditioner.py`)
- The preconditioners were written for DG and sat under `galerkin/dg/`, but
  nothing in them is DG-specific: a block-diagonal preconditioner, a
  Chebyshev polynomial and a Gauss-Seidel sweep serve a CG-FEM Jacobian just
  as well, and the multigrid smoothers wrap all three. Keeping them under
  `dg/` would have meant the FEM side importing from the DG package to smooth
  an FEM problem. They now live in
  `scimba_jax.linear_approximation.solvers.preconditioners`; the `dg/` module
  is a compatibility shim for the old import path.

## `StokesDGFlux(h=None)` (2026-10-31)
- User decision: the Stokes flux took a global `h` only, wrong as soon as
  the mesh is mapped, block-structured or unstructured (CLAUDE.md, local
  `h`). `h=None` (now the default) reads `fields["h_face"]` on interior and
  boundary faces, as `SIPGFlux`; a value keeps the global size. On a uniform
  mesh both give the same residual
  (`test_navier_stokes_preconditioners.py::test_dg_stokes_per_face_h_is_the_global_one_on_a_uniform_mesh`).

## Working memory of the block assembly (`BLOCK_BYTES`, 2026-11-27)

- `BLOCK_COLUMNS = 600_000` counted columns whatever they cost: a face of
  DG P3 on two components (64 columns, 8 points a side) holds, per test and
  trial pair, its values at every quadrature point before the sum (the
  `HelmholtzSIPGFlux` terms through `_paired_face_flux_pure`), measured
  26 kB a column. On 48^2 every face was in one batch (4 512 < 9 375) and
  the survey solve of scimba-waves' FWI reference took over 12 GB. As for
  the FE schemes, `BLOCK_BYTES = 256 MB` now bounds a batch with
  `block_column_bytes` (`n_points nb_basis out_dim (dim + 1)` reals a side,
  the face's points the cell's to the `(d-1)/d`; 12 kB estimated). The XLA
  temporaries of that solve (21 shots, one frequency): 16^2 0.97 GB, 32^2
  2.0 GB (was 3.0 GB at 3 shots), 48^2 2.5 GB. Same blocks (tested in
  scimba-waves, `test_the_dg_block_assembly_memory_is_bounded`: a 2 MB budget
  keeps the working memory flat from 4^2 to 8^2, 4.5 x without it).
