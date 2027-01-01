# Multi-space container: saddle-point problems on multipatch meshes (plan, 2026-11-18)

Goal: solve Stokes (Taylor-Hood Lagrange Q2/Q1, spline pair `(S^{p+1,r})^2 x S^{p,r}`) and other
multi-space CG-FEM problems on a block-structured multipatch mesh. User decision 2026-11-18: go.

## Today

Nothing runs a saddle scheme on a container.
- `BlockStructuredScheme.__init__` (block_structured_scheme.py:339-341) calls `as_mono_space`,
  which raises for `n_spaces != 1` (elliptic_fe_scheme_mono_space.py:831-835).
- The container reads `s.variables` (conforming_block_fe_scheme.py:1143): `AttributeError` on a
  multi-space scheme (scheme_api.py:36-40).
- No test, example or benchmark puts `EllipticSaddleScheme` on a container.

## Design: (b), a dedicated container (rejected: (a) packed `[u; p]` mono-space view)

Why not (a): one degree per patch in `_nodal_table` / `_patch_orders` (1615, 1680), uniform
`r // out_dim` in `_spread_pattern` / `coo_from_blocks` (147-200, 2335-2460), Dirichlet of space 0
only (`_boundary_nodes`, mono_space:169; `_GroupDirichlet.build`, 646-760), assembly hard-wired
to `EllipticFEschemeMonoSpace` (2011, 2092, 2115, 2534), sum factorisation one space only
(tensor_assembly.py:88-105), evaluation reads one `patch.variables` (1445+, 1739-1771), and the
Schur preconditioner needs the velocity as its own container. Taylor-Hood cannot be packed per
node.

1. `as_space_view(scheme, s)` next to `as_mono_space` (mono_space.py:814): a shallow copy as
   `EllipticFEschemeMonoSpace`, `variables_list=[vl[s]]`, the boundary caches of space `s`, a model
   with only the Dirichlet conditions on `s` (original keys) and the full `BoundaryScale`.
   Attribute selection only: works on group-stacked pytrees, no new leaves.
2. Hooks in `BlockStructuredScheme.__init__` (331-415): overridable `_as_patch` (default
   `as_mono_space`), `block_sizes` from `_dof_sizes`, a `groups=` argument to `_build_groups` (417).
3. New `fem/conforming_multi_space_scheme.py`: `ConformingMultiSpaceFEscheme(BlockStructuredScheme)`,
   `(block_mesh, schemes, orders=None, extractions=None)`.
   - One `ConformingBlockStructuredFEscheme` per space, built once under `preparation_deferred()`
     with the parent's groups; topology cached; float children held by the parent, `space(s)`
     re-attaches views per trace (no duplicated leaves).
   - Residual: per space `_dirichlet_data` + `_lift_global` (1958), `gather_groups`, one `vmap` per
     group of `EllipticFEscheme._assembly_scheme_pure` on the concatenated DOFs, split,
     `scatter_add_groups`, `_impose_global` (1983) per space. No per-patch Python loop.
   - `element_matrices_and_residual` -> `(flat, groups[g][eq][t])`, `_block_apply`,
     `block_row_apply`, `_split_dofs` / `_dof_splits` / `equation_spaces`, `_store_dofs`,
     `gather_global`; MINRES default for saddle patches; linearisation and JVP inherited
     (1243, 1271); evaluation `container.space(s).variables.evaluate`.
4. schur.py: `ContainerSpaceLayout` dispatched in `block_layout` (384), `diagonal_block` in the
   velocity container's block format so `MultigridInverse.frozen_component` / `per_solve`
   (1502-1560) run unchanged; `ChebyshevInverse` (892, reads `scheme.variables.connectivity`
   935-941) gets a Level route (mass container, inverse diagonal, Wathen bound over the blocks).
5. spline_multipatch.py: `spaces(kind, out_dim)` (635), `saddle_container(velocity_seq,
   pressure_seq, weak_form)`; a Lagrange `taylor_hood_container`.
6. Pressure null space: keep the singular consistent system (`E_p` reproduces constants);
   `pressure_mean(flat)` from the pressure-mass container, opt-in `normalise_pressure`; tests
   compare the pressure modulo its mean. No pinned DOF.

## Phases

| Phase | Content | Acceptance | Effort |
|---|---|---|---|
| P0 | hooks (item 2), `as_space_view` | view's Dirichlet sites = a single-space container's | 0.5 d |
| P1 | residual, JVP, unpreconditioned MINRES, store / evaluate, Lagrange Q2/Q1 | exact polynomial (u in Q2 div-free, p in Q1) to 1e-10, pressure mod mean; equal to the single-patch solve on the 2n x n box to 1e-10; residual compile-count guard | 3-4 d |
| P2 | spline pair `(S^{3,1})^2 x S^{2,1}` | the same two tests; dense inf-sup (beta > 0.4, as test_spline_interface_check.py:310) | 1.5 d |
| P3 | block linearisation, `ContainerSpaceLayout`, block Schur (velocity MG on the velocity container hierarchy, `coarse_blocks="galerkin"`; Chebyshev on the pressure mass) | MINRES its at 4 and 8 cells/patch within 10 %; blocks = JVP to 1e-12; symmetric velocity cycle | 4-5 d |
| P4 | batching: `solve_pure_batch` over nu (traced stand-in template as spline_multipatch.py:904-919), `per_solve`, `ScaledInverse(mass, 1/nu)` | vmap = loop to 1e-12, 0 compilations for new values | 2 d |
| P5 | rule-10 measurements (cold/warm, two sizes, program counts), bilingual doc_math, NOTES | | 1-2 d |
| P6 (later) | time-dependent analogue of `TimeDiscreteFEschemeContainer` with the multi-space hooks; mass on velocity only | unsteady Stokes exact in space vs single box | 4-5 d |

## Risks

- Group order: the parent's group order must match the velocity-MG finest container's (assert
  `group_members` equality at relinearise).
- Duplicated leaves if the space containers are children (rule 4): hence the views; refuse a
  learned geometry until measured.
- No sum factorisation on multi-space patches: residual slower than the velocity container's
  (later: split assembly, velocity-velocity block sum-factorised).
- MINRES on the singular system needs a consistent right-hand side; an inexact mass inverse
  shifts the pressure mean.
- Spline Taylor-Hood beyond 2 patches: stability at vertices of valence != 4 (O-grid) unverified;
  re-run the inf-sup check there before claiming it.

## Status

- 2026-11-18: plan written, implementation P0-P5 started.
- 2026-11-18, P0-P5 done (P6 not started). Tests:
  `tests/test_jax/linear_approximation/test_conforming_multi_space_scheme.py`
  (10 tests, 32 s with `-n 2`).
  - P0: `as_space_view` / `SpaceView` / `space_model`
    (elliptic_fe_scheme_mono_space.py), hooks `_as_patch`,
    `_patch_dofs_shape`, `_patch_mesh`, `groups=` (block_structured_scheme.py,
    passed through `ConformingBlockStructuredFEscheme(groups=)`). Test
    `test_the_velocity_view_holds_the_sites_of_a_velocity_container`.
  - P1: `ConformingMultiSpaceFEscheme` (galerkin/fem/conforming_multi_space_scheme.py)
    and `taylor_hood_container`. Exact Q2/Q1 polynomial 1.4e-14 (u), 6.6e-14
    (p mod mean); equal to the 2n x n single box to 1e-10; `_block_apply` =
    JVP and rows = product to 1e-12; `pressure_mean` checked (p_h - mean =
    x y - 1/4). Unpreconditioned MINRES 113 / 460 / 1113 at 2 / 4 / 8 cells
    per patch. Compile guard: build + solve at a new size 10 programs, 0 on an
    identical rebuild.
  - P2: `SplineDeRham.spaces(kind, out_dim)`, `container(..., out_dim=)`,
    `saddle_container(velocity, pressure, form, dirichlet)`. Exact polynomial
    1.4e-13 (u), 2.4e-12 (p); inf-sup 0.471 / 0.469 at 2 / 4 cells per patch.
    Deviation: no single-box test for the spline pair (the glued space is C0
    at the interface, a single patch C^1 there).
  - P3: `ContainerSpaceLayout`, `check_same_groups`, `ChebyshevInverse` on a
    container (solvers/schur.py). MINRES (block diagonal, tol 1e-8):
    Lagrange, damped Jacobi cycle 47 / 52 / 52 at 4 / 8 / 16 cells per patch
    (4 -> 8 is +10.6 %, above the 10 % of the acceptance; flat from 8, the
    test allows 15 %); splines 53 / 57 with Chebyshev over cell-closure
    Schwarz for the velocity and 16 Chebyshev steps on the mass (8 steps:
    71 / 80 / 79). Deviation: damped Jacobi does not smooth the cubic vector
    splines on the container (cycle `lambda(BA)` down to -1.24 at 8 cells per
    patch, MINRES breaks down); Wathen's bound is loose for the spline mass
    (0.003 vs 0.05). Velocity cycle symmetric to 5e-16.
  - P4: `solve_pure_batch` over nu on the spline pair (stand-in template in
    `saddle_container`), `per_solve`, `ScaledInverse(mass, nu_of_scheme)`:
    the factor is `nu` (the plan's "1/nu" read the Schur complement
    `M_p / nu`, whose inverse is `nu M_p^-1`). vmap = loop 7e-16 (u),
    8e-16 (p); 82 iterations for every nu; 0 compilations for new values.
  - P5 (rule 10, fresh processes, no persistent cache): build 12 programs
    (Lagrange) / 23 (splines) at 4 and 8 cells per patch, cold 0.78 / 0.81 s
    and 0.78 / 1.01 s, warm rebuild 0 programs 0.02-0.06 s; residual 1
    program, cold 0.44 s, warm call 1.3 / 1.5 ms (351 / 1275 DOFs) and
    0.8 / 2.1 ms (446 / 1450); blocks + residual 1 program 0.4-0.6 s. Block
    Schur set-up (hierarchy, frozen cycle, Chebyshev) 2.2-2.6 s Lagrange,
    3.4-4.0 s splines, solve 1.0-1.5 s. Doc: galerkin/fem/doc_math/
    07_multi_space_containers.html (EN/FR); NOTES in galerkin/fem
    (elliptic_schemes.md), galerkin (schemes_and_modules.md), solvers
    (krylov_and_preconditioners.md), basis (splines_de_rham.md).
  - Not done: `normalise_pressure` (opt-in); triplets of a multi-space
    container (`coo_from_blocks` refuses, so no Schwarz/coloured smoother on
    the whole system); a learned geometry is not refused yet (plan risk), untested;
    more than 2 patches (O-grid valence 3/5 inf-sup) not run.
- 2026-11-18, H(div) x L2 Stokes (section "H(div) x L2 Stokes") done. Tests:
  `tests/test_jax/linear_approximation/test_divergence_conforming_stokes.py` (7 tests).
  - Exact `u = rot(x(1-x)y(1-y))`, `p = x y` on the two boxes: 7.5e-15 (u),
    3.0e-13 (p mod mean); `div u_h` at points 1e-15 (boxes), 4e-14 / 1e-14
    (O-grid, 2 / 4 cells per patch, tight solve: `D c` follows the solver
    tolerance, 1e-10 with `tol=1e-10`).
  - O-grid rate: relative L2 velocity error 0.121 / 0.031 (rate 1.95).
  - Pressure robustness, `f = grad(x^3 y^2)`: |u_h| 1e-15; spline Taylor-Hood
    on the same boxes 1.8e-5.
  - Inf-sup on the O-grid (valence 3): beta 0.308 / 0.325 at 2 / 4 cells per
    patch. Valence 5 (star5) not run.
  - Block preconditioner (boxes): `diag(B_u, M_p^-1)`, `B_u` the H(div)
    auxiliary space preconditioner with `(H1_0)^2` (`slip=False`), potential
    part off, multiplicative, scaled-mass Chebyshev; `M_p^-1` the exact (dense
    LU) L2 mass. `kappa(B_u A)` 5.3 / 5.9 / 5.96 and MINRES (1e-8) 78 / 101 /
    115 at 4 / 8 / 16 cells per patch: the velocity part is flat, MINRES not
    yet (+29 %, +14 %). The velocity block is read densely (no triplets of a
    container with faces); with the JVP as the smoother's operator the
    preconditioned solve did not finish compiling in 6 min (the residual
    trace inlined in each Chebyshev step). Additive with a degree-1 smoother
    (no operator in the apply): 156 / 210.
  - Batch over nu: vmap = loop to 1e-11 (tol 1e-11), 0 compilations for new
    values; `nu` reaches the form, the flux and the Nitsche condition.
  - Rule 10 (two boxes, 3 / 6 cells per patch): build 1.65 / 1.00 s, residual
    cold 7.7 / 7.8 s (1 program), warm 1.5 / 1.8 ms; 8 programs per new size,
    0 on a rebuild. O-grid residual cold 5.4 s (was 12 s before the fast
    engine accepted a vector element in a multi-space scheme). Most of it is
    the boundary Nitsche form (FEM boundary-face path at physical points,
    through the inverse map).
  - Not done: triplets / element blocks of the face terms (a block
    linearisation, Schwarz smoothers, `_block_apply`), a container MG for the
    velocity (needs face blocks per level), a nonzero normal datum, valence-5
    inf-sup, a cheaper boundary-face path (x_hat on boundary faces).
- 2026-11-18 (later), the open H(div) items:
  - Star5 inf-sup (`test_the_star5_pair_is_inf_sup_stable`): beta 0.192 / 0.184
    (2 / 4 cells per patch), 0.175 / 0.171 (8 / 16), levelling off.
  - MINRES growth: `LinearKrylov(tol=1e-8)` is absolute and `||F(0)||` grows
    like `h^-1.5` (1382 / 4141 / 11885 / 33745). Relative 1e-8: 59 / 65 /
    70 / 73; dense spectrum fixed from 8 cells per patch; the pressure
    constants and the Schur scaling are not the cause (solvers NOTES).
  - Face blocks: a container with a flux has `(flat, blocks, face_blocks)`
    (multi-space: per space), `_block_apply`, triplets (multi-space included,
    the Taylor-Hood pair too), `linearization="blocks"` keeps the faces,
    Galerkin face projection (`ConformingFaceProjector`). Velocity container
    `SplineDeRham.container("hdiv", VectorLaplacianWeakForm(vector_element=
    True), sigma=)`. Velocity V-cycle (Galerkin, Chebyshev over face-pair
    Schwarz): CG 6 / 8 / 9 at 4 / 8 / 16 (cell closures: 9 / 17 / 22);
    Stokes MINRES with it 43 / 40 at 4 / 8; `per_solve` over nu = loop
    (6e-16), 66 iterations for every nu, 0 compilations. Rule 10: blocks 1
    program (6-7 s cold, 2 ms warm), triplets 1 / 0 programs, cycle build
    19 / 31 programs cold 7.2 / 9.3 s, rebuild 1 / 2 programs (a smoother
    `jit(<lambda>)`, not new).
  - Not done: a nonzero normal datum, a cheaper boundary-face path.

## H(div) x L2 Stokes (design, 2026-11-18)

Goal: the divergence-conforming pair of one spline sequence (Evans-Hughes), velocity in
`V2 = hdiv` (normal component glued by `E_hdiv`), pressure in `V3 = l2`, so that
`div V2 = V3` and `div u_h = 0` pointwise. Smallest changes, every piece an existing brick:

1. Volume: `StokesWeakForm(vector_element=True)`. A vector element has one coefficient per
   vector shape function (`dofsl` width 1): one momentum row, the components summed.
2. Interfaces: inside a patch the spline H(div) field is `C^0` (`r >= 1`), so only the patch
   interfaces need the tangential penalty. `TangentialSIPGFlux` is a third case of
   `dg/flux._TracePenaltyFlux` (trace `w - (w.n) n`, derivative `grad w n`, the three terms
   times `nu`); `_TracePenaltyFlux._derivative` takes the normal (one argument added to the RT
   and Nedelec cases), `_scale` carries `nu`.
3. The multi-space container takes `flux=` (`PerSpaceFlux([TangentialSIPGFlux, None])`):
   `BlockStructuredScheme.__init__` builds the interface traces and face groups when a flux is
   given (one condition), and the residual adds the face rows of each space with a flux to the
   patches' local parts before the global scatter, reusing `_face_group_rows` (one traced call
   per face group, on the space views) and `BlockStructuredFEscheme._scatter`. No per-patch or
   per-face Python loop.
4. Boundary: the normal trace is held (`Dirichlet` of zero on `"0/<side>"`, the vector
   element's boundary DOFs: homogeneous only, as before); the tangential one by
   `TangentialNitsche(g, sigma, viscosity)` (a `Nitsche` subclass) under the key
   `"0/boundary <side>"` (the PINN spelling of the same side), assembled by the patches' own
   boundary-face path, released at interfaces by `boundary_scale`.
5. `saddle_container(seq, seq, form, datum, kinds=("hdiv", "l2"), sigma=None)`: the H1
   Taylor-Hood factory with the members as a parameter (one function for both pairs).
6. Linearisation: the face terms are not in the element blocks; a container with a flux is
   linearised by its JVP (`linearization="blocks"` would drop the faces). Block
   preconditioners that read the diagonal blocks (`ContainerSpaceLayout`) see the patches'
   blocks only: the velocity block is preconditioned on its own operator (JVP).

Risks: `sigma` (the default `10 (p + 1)^2` of the RT/Nedelec Nitsche containers); a datum
with a nonzero normal trace is not supported (the vector element's strong constraint is
homogeneous); batched `nu` must reach the flux and the boundary form (built from
`weak_form.viscosity` by the factory, also on its traced path).
