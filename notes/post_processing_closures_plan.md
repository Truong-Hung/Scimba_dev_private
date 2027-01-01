# Post-processing as a representation: local operators, closures, enrichment, global closures

Plan written 2026-11-20 from a design discussion with the user. Nothing coded yet.
Every name below was checked in the code on that day.

## 0. Summary

One mechanism, two levels.

- **Local** (`u = Op(u_h)`, cell by cell, pointwise): the existing
  `AbstractPostProcessingOp`, generalised. `Op = M_theta o G`: `G` a differential
  operator in the `ParamFunction` algebra, `M_theta` a parametric model applied at the
  point. It covers a change of representation (reduced MHD: `psi -> B = curl psi`), a
  generalised Maxwellian injected with the linear expansion, closures and
  stabilisations seen as a representation of the fine scales (VMS, SUPG under the
  conditions of section 3), and an enrichment `u_h + N_theta(x, mu)`.
- **Global** (`alpha_eff = alpha + G_theta(alpha)`, `G` sees every DOF: U-Net,
  transformer, GNN): a reparametrisation of the unknown, carried by a wrapper scheme
  that overrides the factories of `Galerkin` (residual, JVP, linearisation, blocks,
  adjoint). The finite-element part keeps its local vmaps; the network is only ever
  differentiated alone.

Both compose: `Op_local(sum_j alpha_eff_j phi_j)`. Training end to end goes through
the implicit differentiation of the solve, which exists.

## 1. What exists (checked 2026-11-20)

- `physical_models/abstract_postprocessing_op.py`: `AbstractPostProcessingOp.formula(u)`
  receives the expansion as a `ParamFunction`, returns `Op(u)`; its fields (a network)
  are collected as a weak form's and the `trainable` door decides what learns.
- `galerkin/fem/fast_assembly.py::_space_functions` (and the DG twin
  `elliptic_dg_scheme_mono_space.local_variables`): builds `u` per cell, calls
  `op._eval_formula(u)`, wraps the result with the TRIAL BASIS type
  (`as_param_function(trial_basis, ...)`); the weak form reads it, the test functions
  are the basis's.
- `variables/cell_expansion.py::_apply_op` / `_set_bases`: the evaluation path, and
  the constraint `nb_variables == trial_basis.out_dim` ("a post-processing keeps the
  number of variables").
- Example `examples/examples_jax/dg/learnable_approach/dgelliptic_learnable_post_processing_1d.py`:
  `Op(u) = u + N(u)` learned by the continuous residual through the Newton solve.
- `CLAUDE.md`, section post-processing: the operator receives a `ParamFunction`;
  Dirichlet asymmetry (DG on `Op(u_h)`, FEM on the DOFs, `Op^-1(g)`); start from the
  identity plus a correction.

Three limits, seen in the code: `u` is passed as a SCALAR function of `x` only
(`ParamScalarFunction({"x": dim, "mu": 0}, f_type="x")`: no `mu`, no vector type);
the output takes the trial basis's type and size (no `psi -> B`); nothing passes the
problem's `mu`.

## 2. Local API (generalise, no new base class)

1. **Input**: `u` passed with the type of its space (scalar / vector / field) and
   `f_type="x_mu"`, carrying the problem's `mu` when it has one (needed by an
   enrichment `N(x, mu)`).
2. **Output declared by the operator**: `output_dim`, `output_type`; default = the
   space's (existing operators bit for bit). The assembly wraps with the declared type;
   the `cell_expansion` check reads the operator's input size.
3. **`FeatureOp(features=G, model=M, identity=True)`**, a subclass:
   `formula(u) = u + (M << G(u))` (identity) or `M << G(u)`. `G(u, x, mu)` returns a
   feature vector written in the `ParamFunction` algebra; `M` a network / parametric
   model behind the `trainable` door.

   | case | G | M | identity |
   |---|---|---|---|
   | reduced MHD (`psi -> B`) | `curl psi` | none | False |
   | VMS / SUPG closure | `(u, grad u, R(u))` | `-tau_theta(u) R` | True |
   | enrichment | `(x, mu)` | `N_theta` | True |
   | combination | `(x, mu, u, grad u)` | `N_theta` | True |
   | generalised Maxwellian | the fields in `x` | `M_theta(v; fields)` | False |

4. **Phase space (the Maxwellian)**: DECISION OPEN (see 6). Proposed: no extra output
   variable; the problem lives on the `(x, v)` mesh, the expansion is a basis constant
   in `v` (tensor basis, degree 0 in `v`), the operator reads the whole point and
   returns `M_theta(v; u_h(x))`; the weak form integrates in `(x, v)` with the mesh's
   own quadrature; the test functions are functions of `x`: a moment method in `x`
   closed by the learned Maxwellian. No new mechanism.
5. **Option `orthogonal=True`** on `FeatureOp`: the correction minus its L2 projection
   on the space, cell by cell, so that it learns only the orthogonal part (identifiable
   enrichment). To be measured.
6. **Weak-form guards** (the reduced-MHD trap): the form is the equation of the
   UNKNOWN, tested by the unknown's basis, its terms written with `v = Op(u_h)`;
   - shape check: the form returns the test function's type/size, not `v`'s (error
     naming both);
   - access to the raw expansion from the form (`v.raw`; check first whether it
     exists under another name);
   - the rule in `FeatureOp`'s docstring and the `CLAUDE.md` post-processing section;
   - a reduced-MHD example with a test against the direct computation.

## 3. Closures and stabilisation as a representation (VMS, SUPG)

`u = u_h + u'` with `u' = -tau_theta R(u_h)`, `R = f - L u_h`, Galerkin tested by
`v_h`: for transport, `(a . grad u', v_h) = -(u', a . grad v_h) + boundary terms =
(tau R(u_h), a . grad v_h) + ...`, the SUPG term; with diffusion the adjoint `L*`
appears (ASGS / GLS); on P1, `Delta v_h = 0` per cell and ASGS = SUPG. Conditions:
the boundary terms vanish (the fine scale vanishes on cell boundaries: the bubble
hypothesis; pointwise `-tau R(u_h)` does not, so the equality is the VMS formulation,
not a discrete identity), and the weak form is written integrated by parts
(`(u, a . grad v)`), else `R` must be differentiated (third derivatives of `u_h`,
available through `ParamFunction`). A Petrov-Galerkin coding through the test
functions remains possible later (the same `M o G` brick on the test side).

Enrichment `u_h + N_theta(x, mu)`: (1) at fixed `N` the solve zeroes the DISCRETE
residual for any `N`: `N` is trained by the CONTINUOUS residual at random points (the
learnable example) or by data; (2) identifiability: `orthogonal=True`; (3) cost: `N`
does not depend on `alpha`, a fixed function at the quadrature points, the Jacobian
unchanged; (4) FEM Dirichlet: `N` zero on the boundary (distance function) or the
boundary datum corrected by `N`.

## 4. Global closure `alpha_eff = alpha + G_theta(alpha)`

> **Superseded by section 9 (2026-11-20).** `alpha + G(alpha)` in the same FE
> space is a reparametrisation: `sum alpha_eff phi` is the ordinary FE solution
> whatever `G`. The closure is a FUNCTION outside the space,
> `u = u_h + g_alpha`; the table of factories below keeps its shape.

A wrapper scheme (name to fix, e.g. `ClosedScheme(scheme, closure)`) holding the
original scheme and the network, overriding the factories of `Galerkin`
(`galerkin/galerkin.py`):

| factory | with a global closure |
|---|---|
| residual `_assembly_scheme_pure` | `R(alpha + G(alpha))`, the original residual at `alpha_eff` |
| JVP `_jacobian_vector_product`, linearisation `_linearize_scheme` | `v -> J_R(alpha_eff) (v + JVP_G(alpha; v))`: the original local JVP, the network's JVP alone |
| blocks `element_matrices`, assembled `_jacobian_scheme` | those of `J_R(alpha_eff)`, as a PRECONDITIONER only (the composite is dense) |
| adjoint (`adjoint_solve`) | through the composite, NEVER `J_R^T` alone (the default base path assembles and transposes: wrong here) |
| `d/dtheta` (`solvers/base.py::_solve_bwd`, one VJP of `assembly_fn` w.r.t. the scheme) | nothing to do: the wrapper's residual goes through `G`, the VJP gives `lam^T dR/dalpha_eff dG/dtheta` |

Rules: never `jax.jvp` through "network then assembly"; the finite-element part
keeps its element vmaps and block linearisation; `G` zero at initialisation (identity
start); FEM Dirichlet: the output of `G` masked on the boundary DOFs.

Networks: those of rom M3 (`conv_autoencoder`, `graph_autoencoder`, `GridStateField`
for a tensor DOF numbering, the nodal multigrid hierarchy for a GNN), a transformer on
DOF tokens. It is `FeatureManifold`'s `decode(z) = B phi(z)` with `B` the FE basis and
`phi(alpha) = alpha + G(alpha)`: share networks and tests.

**Order**: (a) the FIXED POINT first (no override at all): outer iteration `k`, solve
`R(alpha + G(alpha_k)) = 0` with the existing solver (`G(alpha_k)` a constant shift of
the DOFs), update `G`; (b) the composite Newton (table above) if (a) does not converge
well enough. Later: the function-space mode (`G(alpha) -> g(x)` tabulated at the
quadrature points once per Newton iteration).

## 5. Validation (no training first)

- Local: `FeatureOp` with `identity` and `M = 0` = the existing path bit for bit;
  `psi -> curl psi` against the direct computation; enrichment by a known `N` = the
  scheme with the shifted source; VMS with a fixed `tau` on P1 transport = SUPG
  assembled by hand.
- Global: `G = 0` = the scheme bit for bit; a known linear `G` = the scheme rewritten
  by hand; fixed point converges to the composite Newton's solution.
- Gradients end to end against finite differences, for every solver path (direct
  Newton, matrix-free Krylov): a transposition error shows at once.
- Then training (Projector / implicit differentiation), and the phase-space case.

## 6. Decisions for the user

1. Phase space: the `(x, v)` mesh with a basis constant in `v` (proposed) rather than
   extra output variables with an operator-carried quadrature.
2. The global closure as a wrapper scheme overriding the `Galerkin` factories
   (proposed, agreed in the discussion) — user-facing entry (`ClosedScheme(...)` or a
   `closure=` on the variables that builds it).
3. `orthogonal=True`: now, or after measuring the enrichment without it.

## 7. Decisions (user, 2026-11-20)

1. Phase space: the `(x, v)` mesh with a basis constant in `v`; no extra output
   variables.
2. Global closure: an explicit wrapper `ClosedScheme(scheme, closure)` (left to us;
   chosen because it is the overriding mechanism itself).
3. `orthogonal=True` on `FeatureOp`: now, with the local part.

Order: local part (section 2, 3, the validations of section 5 for it), then the
global fixed point, then the composite Newton.

## 8. Status: local part (2026-11-20)

Done (sections 2, 3 and the local validations of 5), tests in
`tests/test_jax/linear_approximation/test_feature_op.py`, example
`examples/examples_jax/fem/solve/classical_approach/laplacian/solve_2d_reduced_mhd_flux_function.py`.

- `AbstractPostProcessingOp(output_dim=, output_type=)`, `output_space(basis)`,
  `changes_output()`, `pointwise`; one entry for every site:
  `apply_post_processing` / `wrap_post_processed` (FEM and DG `_space_functions`,
  the jet probes, `CellExpansionVariables._apply_op`). The expansion reaches
  `formula` typed by its space (`as_param_function`); `Op(u)` is wrapped with the
  declared type and carries `.raw` (the expansion). `nb_variables` is checked
  against the operator's output size.
- `FeatureOp(features, model, identity, orthogonal)`: `features(u, x)`, `model` an
  `AbstractApproxSpace` (a field, trainable) or a callable (code).
  `orthogonal=True` subtracts `cell_projection` (variables_dg: the per-cell
  `VariablesDG._cell_mass` / `_cell_rhs` the all-cell projector now vmaps);
  `pointwise=False`, so `layout_of` sends it to the general path.
- Weak-form guard: `check_form_against_test` in `_eval_bilinear_form`, active only
  when a trial function carries `.raw`.
- Refused with a message: a declared output in DG (fluxes), in the projector of
  the variables, on a several-field space; `orthogonal` on unit-cell meshes.

Measured: existing post-processing and plain cases bit for bit (DOF and
evaluation hashes, FEM/DG, fast and general); identity with `M = 0` = the
identity operator bitwise (FEM, DG) and = no operator bitwise (FEM P1); curl
2.8e-17 (general) / 0 (jets) against the Laplacian of `psi`; enrichment 2.8e-17
against the shifted source; VMS 1.1e-16 against SUPG; orthogonal moments 3.4e-18;
gradient through the solve vs central differences 3.7e-10 (dense Newton),
5.5e-9 (Newton-Krylov); reduced-MHD example `|B - B_h|` at order 2.

Open:
- `mu`: Galerkin schemes carry no `mu` (every ParamFunction is `{"x": d, "mu": 0}`,
  `f_type="x"`, fields are functions of `x`); `u` stays `f_type="x"`. An
  enrichment `N(x, mu)` gets `mu` as a field of the operator, as a weak form gets
  its coefficients. A real `mu` argument needs the schemes to carry one.
- Sign in section 3: with `R = f - L u_h` the closure is `u' = +tau R` (then
  `-(u', a v') = -(tau R, a v')` is SUPG); `-tau R` is anti-SUPG.
- Phase space: DONE (follow-up below), `BSplineDofMap` with per-direction
  degrees.
- `DGEllipticApproximationSpace` reads `variable_type` from the trial basis, not
  from the operator's output type.

### 8.1 Follow-ups (2026-11-20)

- `BSplineDofMap`, per-direction degrees: an H1 basis declaring `spline_order`
  (one int per direction, the convention `transfer/spline_derham.py` already
  read) and `spline_regularity` (int or per direction) is glued direction by
  direction; without `spline_order` the degree is read from `nb_basis` as
  before. Degree 0 needs regularity `-1` (one constant per cell along that
  direction); such a direction has no trace DOF: `"boundary"` leaves its sides
  out, naming one of them is refused. `local_bspline_basis` (via
  `_bspline_from_reference`) accepts degree 0 with regularity `-1`, and only
  there. Test: the moment method on the space conforming in `x` (degrees
  `(1, 0)`): DOFs = the conforming P1 projection of `rho`, values 1.1e-16,
  jump at the x interfaces 1.9e-12 at `eps = 1e-12` (the slope times eps;
  broken space 4.6e-2).
- `FeatureOp(pde_fields=("kappa", ...))`: `features(u, x, kappa=...)` receives
  the weak form's own `get_fields()` functions, read through
  `scheme -> scheme.pde.weak_form` (the accessor is the same in FEM and DG,
  `_pde_from_scheme` / `lambda s: s.pde.weak_form`). The live form is injected
  transiently (`_current_weak_form`, by `apply_post_processing(weak_form=)`)
  at the two FEM sites, `FastAssembly._space_functions` (general path) and
  `_point_flux_body` (jets, `post_processing=(op, accessor, weak_form)`); one
  source, no copy of `mu` in the operator. Refused: DG schemes (the faces
  evaluate `Op(u_h)` through the variables, which carry no PDE), the
  variables' own evaluation and projector (RuntimeError), a name the form does
  not have (KeyError listing its fields). The coefficient must be a FIELD of
  the form (a callable, e.g. `ParametricField`, or a space): a bare array
  attribute is not collected by `get_fields`. Test: `N(x, kappa) = 0.3
  kappa^2 sin(pi x)` with `(kappa u', v') = (f, v)` = the shifted-source scheme,
  2.2e-16 per kappa (jets and general), and a `solve_pure_batch` of
  `kappa in (0.5, 2)` = each kappa alone, 4.4e-16.
- Bit for bit (A/B against the working tree minus these changes, separate
  `PYTHONPATH` copy): DOFs and evaluations of plain, enriched, VMS and
  orthogonal FEM (jets and general, P1/P2), DG with and without an operator,
  H1 spline solves `(p, r) = (1,0), (2,1), (3,1)`: one sha256 identical; B-spline
  DOF tables, boundary DOFs, positions and collocations of H1 and L2 members in
  1D/2D/3D identical.
- Open: `Op(u_h)` with `pde_fields` cannot be evaluated by the variables after
  the solve (no PDE there); a scheme-level evaluation would be the place.
  Time-discrete stage forms carry the spatial form as `spatial_weak_form_i`,
  not as `pde.weak_form` fields: not covered.

## 9. Global closure, corrected design (2026-11-20)

Design only, nothing in `src/`. Probes in the session scratchpad (`closure/probe1..4`),
Poisson Q1, Dirichlet 0, `f = 1`, 1D 16 cells and 2D 32x32.

### 9.1 The correction

Section 4 solved `R(alpha + G(alpha)) = 0` in the FE space: whenever
`alpha -> alpha + G(alpha)` is invertible, `u_h` is the plain FE solution and the
network does nothing. The closure is a function OUTSIDE the space (the user's
"representation of the orthogonal of `u_h`"):

    u = u_h + g_alpha,   u_h = sum_j alpha_j phi_j,   g_alpha = G_theta(alpha)
    R_i(alpha) = <F(u_h + g_alpha), phi_i>   (tested by the FE space only)

What it does, measured (probe 1, linear Poisson, `g` fixed): `u_h` absorbs the
part of `g` the space holds, `u_h = u_FE - P_a g` (`P_a` the Ritz projection;
5.9e-16 in 1D, 6.5e-16 in 2D, `|P_a g| = 0.27`), so `u = u_FE + (I - P_a) g`:
on a linear symmetric problem the closure adds fine scales and leaves the
coarse part to the FE solve; it changes `u_h` only through a nonlinear or
non-symmetric `F` (the VMS mechanism of section 3).

Reading of this result (user discussion, 2026-11-20). It holds for ANY `g`,
`g(x)` or `g(u_h, grad u_h, x)` (e.g. `sin(u_h)`, which makes the system
nonlinear): `P_a(u_h + g) = u_FE` always, `u = u_FE + (I - P_a) g`. So the closure
CAN add any fine scale (it is a representation of the orthogonal of `u_h`); only
the resolved part `P_a u` is fixed, and it is already optimal (`u_FE = P_a
u_exact`, Galerkin orthogonality), so `g ~ u_exact` gives `u = u_exact`. The
limit is the TEST space: tested by `V_h` only, the equation sees `P_a(u_h + g)`
and says nothing of `(I - P_a) g`, which is fixed by `G` alone. Hence:
- trained on the FE residual alone, `theta` gets no signal for the fine scales:
  they need a data loss (fine solutions, `u_exact - u_FE`);
- for physics to constrain them, ENRICH the test space with `W`: (1) a VMS
  fine-scale equation tested on `W` (coarse equation on `V_h` unchanged), or
  (2) a residual minimisation on `V_h + W` (LSPG / Petrov-Galerkin), usable as a
  physics loss for `theta` through the Projector. Same `ClosedScheme`
  mechanism; only the test space and the loss change.
  **User decision (2026-11-20): no enriched test space for now, decide later.**
  First version: solve tested on `V_h` only; training losses through the
  Projector: a data loss, and/or the strong residual of `u_h + g` at the
  quadrature points (collocation, sees the fine scales without `W` tests).
  Gains without enrichment: the total solution (`u_FE + (I - P_a) g`, from data),
  and on nonlinear / non-symmetric problems the coarse part too (feedback of `g`).
- On a nonlinear or non-symmetric problem (advection-dominated, Burgers)
  `u_FE != P_a u_exact` and `g` feeds back into the coarse equation: the closure
  then also corrects the resolved part. That is the meaningful training case.

### 9.2 Representation of `g`

| form | who computes `grad g` | cost per residual | assembly | verdict |
|---|---|---|---|---|
| (a) values at quadrature points `(n_cells, n_quad, out)` (+ gradients) | the network, as separate outputs: values and gradients inconsistent | network output only | needs a quadrature index in the form (none today: `CellContext` has `cell_idx`, `x_hat`) | refused: not a function (no evaluation off the quadrature, tied to the rule), breaks the rule "a field is a function" |
| (b) DOFs `gamma` of `g` on a space `W` on the SAME mesh (higher degree, or broken) | the `ParamFunction` algebra, exactly | the expansion of `W` at the quadrature points (measured below) | `known_field(W, gamma)` reads it in the current cell (`CellContext`), FEM fast and general engines; `R` is local in `gamma`: rectangular element blocks `dR_K/dgamma_K` | **proposed first** |
| (c) latent `z = E(alpha)`, `g(x) = D_theta(x, z)` | autodiff of the decoder per point | the decoder at every quadrature point, per residual and per product | `FeatureOp(model=D)` with `z` injected; `dR/dz` dense `N x r` (a rank-`r` update of `J_u`, Woodbury) | later |

A refined mesh as `W` (other cells) loses the cell context: `known_field`
falls back to point location, `O(n_cells)` per point. Refused for now.

Identifiability: the part of `g` in `V_h` is absorbed by `alpha` (9.1). Two
ways to remove it:
- **hierarchical surplus** (recommended first): with `W = Q_{p+1}` nodal on the
  same mesh, the static mask also zeroes the `W` DOFs located at `V_h` nodes;
  `I_h g = 0`, `W = V_h (+) ker I_h`, `g` continuous, pointwise (jet engine).
  The positions come from the spaces on the host at set-up
  (`boundary_dof_positions(idx)` exists on `VariablesFE`; its use with
  interior indices is NOT checked).
- `FeatureOp(orthogonal=True)`'s cell projection (`c - P_K c`): cell-wise
  orthogonal to `P_p(K)`, hence L2-orthogonal to `V_h`; `g` discontinuous and
  `pointwise=False` (general engine).

### 9.3 Plumbing (reuses the local post-processing)

1. `ClosureOp(W, gamma)`, an `AbstractPostProcessingOp` (pointwise, `linear=True`):
   `formula(u) = u + known_field(W, gamma)`. `gamma` is a dynamic child (a new
   `gamma` does not recompile, measured); `W` is held out of the pytree in a
   `StaticRef`. Measured trap: `W` as a plain attribute of the operator gives a
   cotangent with 21 leaves for a primal of 17, and the custom VJP of the solve
   refuses it.
   `known_field` is a method of `AbstractWeakForm` that reads only `self.dim`;
   the operator needs it without a form: move its body to a module function
   (one source) that both call.
2. `ClosedScheme(scheme, closure)`: `scheme` the plain FE scheme whose space
   carries `ClosureOp` (its `gamma` is a slot), `closure` the network `G`
   (trainable, a field) and the static mask. Written on the `GalerkinStage`
   idiom (`galerkin/time_discrete_galerkin_scheme.py`: a pytree that composes
   the inner scheme's `_assembly_scheme_pure` / `_linearize_scheme` through
   `_scheme_linearisation`), as a `Galerkin` subclass so that every factory
   and solve entry is inherited. It overrides:
   - `_assembly_scheme_pure(sp, alpha)`: `gamma = mask * G(alpha)`,
     `inner = with_gamma(sp.scheme, gamma)`, the inner residual;
   - `_linearize_scheme(sp, alpha)`: `(gamma, L_G) = linearize(G)` (the network
     alone), `(R, J_u)` the inner linearisation (blocks), `J_g` the inner
     residual linearised in `gamma` at fixed `alpha`;
     operator `v -> J_u v + J_g (L_G v)`;
   - `_jacobian_vector_product`: the same operator, one product;
   - `_jacobian_scheme`: `J_u + (dR/dgamma)(dG/dalpha)`, dense (tests, small);
   - `_initial_dofs`, `_store_dofs` (stores `alpha` and `gamma* = G(alpha*)` in
     the slot, so the variables evaluate `u_h + g` after the solve), `field`,
     the `pde` property (the inner's), and a `preconditioner_scheme` property
     (the inner scheme: the hook `NewtonKrylov._precond` already reads).
   NOT defined: `element_matrices`, `element_matrices_and_residual`,
   `linearisation_blocks_and_residual`: a consumer of blocks would take `J_u`
   for the Jacobian. Inherited unchanged: `_make_assembly_fn`,
   `_make_jacobian_fn`, `_make_jvp_base_fn`, `_make_linearize_fn`,
   `solve_pure`, `solve_pure_batch`, `solve`, `solve_with_implicit_diff`,
   `_solve_bwd` (one VJP of the closed residual w.r.t. the scheme: it reaches
   `theta` through `G`), the adjoints of `NewtonKrylov` (`linear_transpose` of
   the composite operator) and `NewtonSolver` (the composite dense Jacobian).
   Refused: `operator_source="preconditioner"` (its adjoint would be `J_u^T`),
   and `LinearSolve` / `LinearKrylov` unless `G` is affine (the problem is
   nonlinear in `alpha`).
   Later (not measured): `J_g` as rectangular element blocks
   (`nb_V x nb_W` per cell) instead of a linearised residual.

### 9.4 Solves

(a) **Fixed point** (first). Outer iteration `k`:
1. `gamma_k = mask * G(alpha_k)` (the network once);
2. `alpha_{k+1}` = the plain solve of `with_gamma(scheme, gamma_k)` from
   `alpha_k` (any existing solver: blocks, MG, Schwarz; `gamma_k` a known
   function, like a source);
3. stop when the composite residual `||R(alpha_k, G(alpha_k))||` (it is the
   inner solve's first residual, free) is below the Newton `tol`; report the
   contraction `||alpha_{k+1} - alpha_k|| / ||alpha_k - alpha_{k-1}||`; a
   contraction `>= 1` (or `max_outer` reached) means: use (b).
   The inner tolerance may follow the outer residual (inexact inner solves).
4. Gradient: the loop runs under `stop_gradient`, then one composite
   `solve_pure` from `alpha*` (Newton tests `||F|| > tol` before its first
   step: 0 iteration) provides the implicit differentiation with the
   composite adjoint. The frozen adjoint `J_u^T` alone is wrong: measured
   1.67e-2 against 1.64e-2 (1D) and 8.2e-4 against 3.6e-3 (2D).
   For a linear `F` the fixed point is Newton with the Jacobian `J_u`
   (identical iterates), so its rate is `rho(J_u^-1 J_g L_G)`.
(b) **Composite Newton**: `ClosedScheme.solve_pure` with `NewtonKrylov`
   (GMRES/BiCGSTAB: the composite operator is not symmetric) preconditioned
   by the FE part (`preconditioner_scheme`, e.g. `MG(hierarchy,
   own_operator=True)`).

### 9.5 Dirichlet (FEM)

The FE rows `s (alpha_i - g_D(x_i))` are imposed on the expansion and do not
read `g`; `u = u_h + g` takes the datum iff `g = 0` on the Dirichlet boundary:
the static mask zeroes `W`'s `boundary_dofs("boundary")` (the closure then needs
no `Op^-1(g_D)`). A broken `W` has no boundary DOFs: mask the nodes on boundary
faces, or refuse. `G = 0` is the scheme bit for bit (measured 0.0 in 1D, dense
Newton, against the scheme without operator).

### 9.6 Measured (probes)

- Known `g` (no network) through `ClosureOp` = the shifted-source scheme
  `(grad u, grad v) = (f, v) - (grad g, grad v)`: general engine 1.7e-16 /
  4.2e-16, auto (jets) 0.0, 1D and 2D, dense and Krylov.
- New `gamma`, new `theta`: 0 compilation (solve, gradient).
- Fixed point = composite Newton: 1.7e-13 (1D), 2.7e-12 (2D); with the random
  tanh `G` of the probe, 18 and 22 outer iterations, contraction 0.13-0.41.
- Gradient vs central differences: 3.6e-10 (dense), 2.3e-10 (Krylov) in 1D;
  2.1e-6 in 2D (unpreconditioned BiCGSTAB adjoint, not investigated).
- `vmap` over 4 `theta`: = the loop to 2.8e-12 (solve) and 6.6e-13
  (gradient), 90 ms against 136 ms.
- Costs, 2D 32x32 Q1 (W = Q2), warm: plain solve 0.94 ms; closed solve with
  `g` fixed 2.3 ms (shifted source 1.9 ms: the cost is reading `W`); fixed
  point 42 ms (22 outer, inner CG without preconditioner); composite Newton
  without preconditioner 152 ms (3 Newton, 181 BiCGSTAB), with
  `MG(J_u)` 26 ms (25 BiCGSTAB), its gradient 43 ms; plain solve with the
  same MG 10 ms.

Not checked: sum-factorised / tensor engines with `ClosureOp` (the probe's
plain scheme did not take them either), MG inside the fixed point, a trained
network, the conv networks (`ConvEncoder`/`ConvDecoder` of
`rom/manifold/conv_autoencoder.py`, `grid_layout`, `GridStateField`;
`UNet` needs grids divisible by `2^levels`, which `n + 1` Q1 nodes are not),
evaluation of `u_h + g` by the variables after the solve (`known_field`
without cell context: point location), training through
`DGEllipticApproximationSpace` + `Projector` (it accepts an
`EllipticFEscheme`, `tests/test_jax/linear_approximation/test_galerkin_warm_start.py`).

### 9.7 Decisions for the user

1. Representation (b), `W = Q_{p+1}` on the same mesh, hierarchical surplus
   mask (proposed) or `orthogonal=True` cell projection.
2. Fixed point as a `ClosedScheme.solve_pure(..., closure_iteration=
   "fixed_point" | "newton")` option (proposed: no new solver class) or as an
   `AbstractNonlinearSolver` wrapping an inner solver.
3. `known_field` moved to a module function shared by forms and `ClosureOp`.
4. `J_g` in element blocks now or after the first version.

### 9.8 Status (2026-11-20)

Coded as decided in 9.7 (W = Q_{p+1} with the hierarchical-surplus mask,
`closure_iteration` option, `known_field` a module function, no element
blocks for `J_g`, no enriched test space): `ClosedScheme` in
`galerkin/fem/closed_scheme.py`, `ClosureOp` beside `FeatureOp`. Measurements,
deviations and what remains open: `galerkin/fem/notes/global_closure.md`.
Deviations: the surplus mask matches nodes by position, which needs `W`'s
nodes to contain `V_h`'s (Q2 over Q1; Q3 over Q2 is refused, `surplus=False`
or `W = Q_{2p}`); the 2.1e-6 gradient gap of 9.6 is the truncation error of
the central difference (Richardson: 3e-11 to 1.6e-10 on every path).

### 9.9 Parked for later (user, 2026-11-20)

"Le solveur fermé on le note pour plus tard." Open, in this order when resumed:
1. **Cost of the closed solve, 4-5x the plain FE solve** (23.4 ms vs 5.3 ms, 2D 32x32
   cubic reaction): the network is 0.17 ms; the time is the read of `W` point by point
   (`local_expansion_pure`, 0.31 / 0.61 ms values / gradients vs 0.03 ms by table) and
   the sum-factorised engine refusing a post-processed space. Lever: tabulate `W` in the
   fast plan (`fast_assembly.py::_known_field_points` refuses post-processed spaces;
   that file carries the user's uncommitted `_unfolded_patterns` hunks: stage only our
   own hunks). Expected closed residual ~0.7 ms (from 3.6).
2. **Evaluation after the solve is eager** for every post-processing operator
   (`variables.evaluate`: 118 small programs, 0.98 s first call vs 0.2 ms plain): make
   it jittable (common to `FeatureOp` and `ClosureOp`).
3. **`W = Q_{p+1}` with the surplus mask holds for p = 1 only** (equispaced Q3 nodes do
   not contain Q2's): `W = Q_{2p}` or `surplus=False` for p >= 2.
4. **Training not coded**: `scimba.grad` through `solve_pure` / `solve_pure_batch`
   works; missing a residual whose model is the closed solve, for the `Projector`
   (data loss, and/or strong residual of `u_h + g` at the quadrature points).
5. Element blocks of `J_g` (decision 4), a preconditioner with `prepare(scheme)`
   (Schwarz) receiving the `ClosedScheme`, `W` on another mesh, broken `W`, multi-space.

### 9.10 Training through the Projector (2026-11-20)

Item 4 of 9.9 done: `GalerkinEllipticApproximationSpace` wrapping a
`ClosedScheme`, trained by the `Projector` (data loss, and the strong residual
of `u_h + g` at random points), one branch in the space
(`evaluation_variables`: `u = u_h + G(alpha)` read from the DOFs it is given)
and a `FieldClosure` for `g(x)`. 8 x 8 Q1 / Q2, cubic reaction: `g(x)` by data
8.3e-2 -> 5.2e-3 (Q1 FE 3.4e-2, Q2 FE 2.7e-3), `G(alpha)` 3.4e-2 -> 5.3e-3,
strong residual 1.4e-2 / 1.55e-2. Details:
`galerkin/fem/notes/global_closure.md`, "Training through the Projector".
