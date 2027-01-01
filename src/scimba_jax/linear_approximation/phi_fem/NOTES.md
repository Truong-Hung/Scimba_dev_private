# linear_approximation/phi_fem: design notes

Docstrings say what the code does; this file says why (decisions, traps,
measurements).

## Masked phiFEM Poisson (`masked_poisson.py`)

### Weight instead of selection
- The former dense scheme `PoissonDirichletDirectPhiFEscheme` (deleted, see
  below) assembled on a list of active cells: the natural formulation, and the one thing a traced program cannot use, the
  list's length depending on the level set (52 active cells for a circle of
  radius 0.20, 120 for radius 0.35, on a 32x32 mesh), so `jit` and `vmap`
  refuse.
- Here nothing is selected: every cell is assembled and each contribution is
  multiplied by a weight (one inside, zero outside),
  `K = sum_cells weight_cell * K_local`. The weight enters once, on the
  assembled local blocks, not inside the quadrature: a zero-weight cell
  contributes zero without being treated differently, which keeps the shape
  fixed. `constrain_inactive` does with mask arithmetic what the reference
  scheme does with `K[inactive, :] = 0`, `K[inactive, inactive] = 1` (which
  needs the list of inactive DOFs).
- This is not Allaire's ersatz method. The fictitious-domain trick weakens
  the material (the real equation everywhere with a tiny stiffness outside)
  and pays with `O(h)` accuracy at the interface, the order phiFEM exists to
  recover. Here the formulation is untouched: Dirichlet is still imposed by
  `u = phi * w` (the multiplication by `phi` in `evaluate` is what imposes it
  exactly), and only the choice of cells is softened.
- Hard or smooth weight answer different questions. The hard 0/1 mask
  reproduces the existing scheme exactly (fixed geometry). The smooth weight
  makes the level set learnable: a threshold is a step function of `phi`, so
  its derivative is zero almost everywhere and nothing raises (measured at
  exactly `0.0`).

### Cost
- Every cell is assembled, exterior ones included: on a 32x32 mesh with a
  circle of radius 0.3, 1024 cells instead of 88, about 12x the local work.
  Against it, the whole batch is one compiled program: on the classification
  alone, 128 geometries went from 40 s to 0.9 ms. The trade favours not
  selecting as soon as there is more than one geometry.

### Volume terms only
- The reference scheme adds boundary-face terms and a ghost penalty, which
  stabilise the cut cells; without them the conditioning degrades as a cut
  cell becomes small. `solve_phifem` demonstrates that the solve vectorises
  over geometries and is not a replacement for the full scheme. Porting the
  two face terms is the same exercise: assemble on all faces, weight by the
  ghost and boundary masks that `meshes/levelset_masks` already produces.

## phi-FEM on the Galerkin infrastructure (`phifem_scheme.py`)

### Why a second phi-FEM scheme
The same method as `PoissonDirichletDirectPhiFEscheme` (`u_h = phi w_h`,
`v_h = phi s_h`, the boundary term on the faces where the domain ends,
Burman's ghost penalty on the faces around the cut cells and in their
volume), written as one pure residual `F(scheme, w)` a `Galerkin` solve can
linearise, so that:
- Nothing dense is formed: the reference fills an `(n_nodes, n_nodes)` numpy
  matrix and calls `np.linalg.solve` (13 GB and `O(n^3)` at 40 000 nodes),
  where a Krylov solve on `jax.linearize` costs `O(n x iterations)`.
- The physics is the user's weak form. The reference hard-codes Poisson in
  `einsum`; here the volume term is `pde.weak_form` on the composed
  `ParamFunction`s, so a reaction term or a coefficient is written in the form
  only. The boundary term and the two ghost penalties stay method-specific
  Poisson-type stabilisation, as in the reference (the volume penalty reads
  the Laplacian of the ansatz and the linear form applied to it).
- The level set is a parameter: its leaves, when it is a pytree, travel with
  the scheme, and `solve_with_implicit_diff` gives the gradient of anything
  downstream with respect to them (learnable geometry, which the reference's
  numpy assembly could not offer).
- The shape is fixed: every cell and interior face is assembled and
  multiplied by a 0/1 weight, as in `masked_poisson`, so a batch of level
  sets is one `vmap`, one compiled program. The price is the exterior cells
  assembled for zero: 12x the local work on a 32x32 mesh with a small circle,
  against one program for a batch (128 geometries classified in 0.9 ms
  instead of 40 s).
- The volume term, the Krylov solve, the adjoint and the batching are
  inherited from `EllipticFEschemeMonoSpace`. `DEFAULT_ASSEMBLY = "general"`:
  the scheme replaces the whole assembly, so the fast volume engine would be
  prepared for nothing.

### Classification
- The reference's, with fixed shapes: cells by the sign of `phi` at their
  corners; interior faces by the tags of their neighbours and, where both are
  cut, by the sign of `phi` at the face's endpoints, which decides whether
  the face carries the ghost penalty or is a piece of the boundary. Checked
  against the reference to the last bit of the residual (see the tests).
- Reference tags: a (cut, cut) face is `F_EXTERIOR_ADJ_CUT` when both
  endpoints are outside, `F_INTERIOR_ADJ_CUT` when both are inside, `F_CUT`
  otherwise. Ghost = `F_CUT` or `F_INTERIOR_ADJ_CUT`; boundary =
  `F_EXTERIOR_ADJ_CUT`.
- `face_endpoint_values`: the reference decides a (cut, cut) face by these
  two values (`LevelSetClassifier._phi_at_face_vertices`, numpy). Here the
  endpoints are the two corners of the unit face pushed through the mesh's
  face map and the global mapping (the same physical points).
- The active cell carries the boundary term; between two cut cells the
  reference takes the left one. The mesh normal points from left to right.
- The masks are floats and pytree children: a batch of level sets has one set
  per member, and an integer leaf would make `jax.grad` of the scheme refuse.
  The face and ghost masks stay hard even with smooth `cell_weights`.

### Pytree and construction traps
- `_phi_dynamic` is decided once in the constructor and carried as metadata:
  a flatten that asked `phi` for its leaves would answer differently during
  the backward pass, where JAX unflattens with `object()` sentinels in place
  of arrays, and the custom_vjp's structural check then fails far from here
  (CLAUDE.md, hand-written flattens classifying by value).
- `self.h` is read once: `Mesh.h` is a Python float of the cell counts, which
  a traced mesh cannot give.
- The constructor is not traceable (it inherits the host-side boundary
  geometry of `EllipticFEschemeMonoSpace`): build the scheme once outside and
  derive the batch members with `with_level_set`, which is `jnp` on fixed
  shapes, e.g. `jax.vmap(lambda r: scheme.with_level_set(Circle(r)))`.

### Terms
- Volume ghost penalty, in the residual's `a - l` convention: the reference's
  `G_rhs(v) = -sigma h^2 int f Lap(v)` moves left as `+ sigma h^2 l(Lap v)`,
  `l` being the model's linear form applied to the test Laplacian, so a
  source written in the form is honoured without being read by name.
- Face terms, with `n` the mesh normal (left to right) and
  `d_n u = grad(phi w) . n`: ghost `sigma h int [d_n u] [d_n v]`, jump
  `left - right`, the left rows `+[d_n u] d_n v_L` and the right ones
  `-[d_n u] d_n v_R`; boundary, carried by one side, `-int d_n u v` with `n`
  outward from that side (`n` for the left cell, `-n` for the right).
- Inactive DOFs are pinned to zero by identity rows written as a blend, so
  the operator stays transposable.

### Not here: the block linearisation
- The ghost penalty couples two cells across a face, which the CG-FEM block
  layout (one block per cell, scattered through the connectivity) has no slot
  for; the scheme says `linearization="jvp"` and every product is a JVP.
  Extending `EllipticFEschemeMonoSpace` with face couplings, as DG has, is the
  next step.

## The dense reference scheme, deleted (2026-11-18)
`PoissonDirichletDirectPhiFEscheme` (`poisson_dirichlet_phifem_scheme.py`, 799
lines) assembled a dense numpy `(n_nodes, n_nodes)` matrix on index lists and
called `np.linalg.solve`. `PhiFEMscheme` covers the same Poisson-Dirichlet
problem (residual equal to rounding, 1.1e-16 at the dense solution on 6x6 Q1),
so the dense scheme went (architecture audit, axis 8). Its 6x6 Q1 solution
(13 digits, stored as half rows: it is odd about the middle column) and its
L2 / H1 errors are frozen in `test_phifem_scheme.py`; the slow benchmark
compares the Krylov solve with them. `masked_poisson` now evaluates the basis
and the level set itself (same flat `(cell, point)` vmap, bit-identical eager
and jitted). `error_analysis` lost its dispatch to the dense scheme's own error
methods: `PhiFEMscheme.l2_error` / `h1_seminorm_error` integrate over `Omega_h`.

## The phi-FEM scheme (1.10)
- Scheme (1.10): find `w_h` in `V_h^(k)` such that for all `s_h` in
  `V_h^(k)`, with `u_h = phi * w_h` and `v_h = phi * s_h` (`phi` analytic):

      int_{Omega_h}  grad(u_h).grad(v_h)
    - int_{dOmega_h} du_h/dn * v_h
    + G_h(u_h, v_h)
    =  int_{Omega_h} f_h * v_h + G_h_rhs(v_h)

- Ghost penalties (1.11, 1.12):

      G_h(u, v)  = sigma_D*h   * sum_{E in F_Gamma} int_E [du/dn][dv/dn]
                 + sigma_D*h^2 * sum_{T in T_Gamma} int_T Delta(u)*Delta(v)
      G_h_rhs(v) = -sigma_D*h^2 * sum_{T in T_Gamma} int_T f_h * Delta(v)

- Geometry sets: `Omega_h` = interior + cut cells; `dOmega_h` = faces tagged
  `F_EXTERIOR_ADJ_CUT` (2); `F_Gamma` = faces tagged `F_CUT` (5) or
  `F_INTERIOR_ADJ_CUT` (1); `T_Gamma` = cut cells.
- The ansatz `u_h = phi * w_h` encodes the boundary condition (`phi = 0` on
  Gamma). `phi` is evaluated analytically (JAX autodiff) at the quadrature
  points rather than interpolated into the FEM space.
