# Global closure: `ClosedScheme` (2026-11-20)

Design: `notes/post_processing_closures_plan.md`, section 9 (repository root).
Code: `closed_scheme.py`, `ClosureOp` in
`physical_models/abstract_postprocessing_op.py`, the module function
`known_field` in `physical_models/abstract_weak_form.py`. Tests:
`tests/test_jax/linear_approximation/test_closed_scheme.py`. Example:
`examples/examples_jax/fem/solve/classical_approach/general_elliptic/solve_2d_cubic_reaction_global_closure.py`.

## What it is

`u = u_h + g`, `u_h = sum_j alpha_j phi_j` on `V_h`, `g = sum_k gamma_k psi_k`
on `W` (same mesh, `ClosureOp(W)` as the space's post-processing),
`gamma = mask * G(alpha)`, `G` any pytree callable reading every DOF (a
network). The residual is the FE scheme's at `u_h + g`, tested on `V_h`.

- `ClosureOp(W, gamma)`: `formula(u) = u + known_field(W, gamma, dim)`; `W` in
  a `StaticRef` (as a plain attribute it gave a cotangent with more leaves than
  the primal, refused by the solve's custom VJP: plan 9.3), `gamma` a child.
- `known_field` is now a module function (one body); the method of
  `AbstractWeakForm` calls it with `self.dim`.
- `ClosedScheme(scheme, closure, surplus=True)`, a `Galerkin` on the
  `GalerkinStage` idiom: `_assembly_scheme_pure` writes `gamma` into a shallow
  copy of the scheme (`with_closure_dofs`) and calls the scheme's residual;
  `_linearize_scheme` is `v -> J_u v + J_g (L_G v)`, `J_u` the scheme's own
  linearisation (`_scheme_linearisation`: element blocks), `J_g` the residual
  linearised in `gamma` at `alpha` frozen, `L_G` the network's linearisation
  alone; `_jacobian_scheme` (dense, small cases) is `J_u` plus the `jacfwd` in
  `alpha` of `R(alpha_frozen, G(alpha))`. Every solve entry, the implicit
  differentiation and the Krylov adjoint (`linear_transpose` of the composite
  operator) are inherited.
- Mask (`held_closure_dofs`): `W`'s DOFs at `V_h`'s nodes (hierarchical
  surplus, matched by position, nodal spaces) and on the Dirichlet sides of
  the scheme (`u_h + g` keeps the datum, no `Op^-1(g_D)`). A node of `V_h` that
  is not a node of `W` is refused (`Q3` over `Q2`: equispaced nodes do not
  nest); `surplus=False` keeps the Dirichlet part only. The indices are
  integers in the `aux_data`.

## Solves

`ClosedScheme.solve_pure(..., closure_iteration="newton" | "fixed_point",
inner_solver=None, max_outer=50)`, also through `solve` and
`solve_pure_batch` (vmapped fixed point, then the batched composite solve).

- Fixed point: one jitted program (`_fixed_point_program`, memoised on the
  inner solver's structure, the scheme as an argument), a `while_loop` under
  `stop_gradient`: `gamma_k = G(alpha_k)`, `alpha_{k+1}` = `inner_solver.forward`
  on the scheme with `gamma_k`, stop when `||R(alpha, G(alpha))||` (one
  residual per iteration) is below the composite solver's `tol`, or when the
  contraction `|d_k| / |d_{k-1}|` reaches 1, or at `max_outer`, or on a
  non-finite residual (the last finite iterate is kept). Then the composite
  solve from there: 0 iteration when converged, the composite Newton
  otherwise, and the implicit differentiation either way.
- Inexact inner solves: give `inner_solver=NewtonKrylov(max_iter=1, ...)`, one
  Newton step of the scheme per outer iteration (`alpha_{k+1} = alpha_k -
  J_u^-1 R(alpha_k, G(alpha_k))`); the outer loop stops on the composite
  residual, so the inner solve need not converge. It is the fastest measured
  path (below).
- Refused (`_composite_solver`): `LinearSolve`, `LinearKrylov` and every
  solver other than `NewtonSolver` / `NewtonKrylov` (nonlinear in `alpha`
  through `G`); CG (`"lax"`: the composite Jacobian is not symmetric);
  `adjoint="complex_symmetric"`; `operator_source="preconditioner"` as the
  fixed point's inner solver (stale point). No `element_matrices` on the
  class: a block consumer would take `J_u` for the Jacobian
  (`_make_element_matrices_fn` raises `AttributeError`).
- Preconditioner: `preconditioner_scheme` is the FE scheme.
  `MG(hierarchy, own_operator=True)` (the plain scheme's hierarchy, fixed)
  is the measured choice for the composite Newton; `MG(hierarchy)` smooths
  the finest level with the composite operator (a network JVP and a `J_g`
  product per sweep): 10 Krylov iterations instead of 12, 76 ms instead of 28.
- After `solve`, the space holds `alpha` and its `ClosureOp` holds `G(alpha)`:
  `closed.variables.evaluate(x)` is `u_h + g`.

## Measured (2D, 32 x 32 Q1, W = Q2, CPU, `-Delta u + 3 u^3 = 10`)

Validation:
- `G = 0`: the scheme bit for bit (0.0, dense and Krylov, same iterations).
- Known `g` (`G` constant): = the shifted-source scheme `(f, v) - (grad g,
  grad v)`, 1e-14 (jets and general engines; test).
- Fixed point = composite Newton: 1.4e-15 (dense), 2.4e-13 (Krylov) in 1D;
  1.7e-15 / 2.3e-13 in 2D 8 x 8.
- Gradient vs central differences, 2D 16 x 16: plain central differences
  give 1.4e-6 for EVERY path (dense, BiCGSTAB, GMRES, fixed point), and
  `fd(h)` vs `fd(2h)` differ by 4.2e-6 = 3 x 1.4e-6: the truncation error of
  the difference itself. With a Richardson step `(4 fd(h) - fd(2h)) / 3` the
  agreement is 3e-11 to 1.6e-10 on all paths. The 2.1e-6 of the probe (plan
  9.6) was this, not the adjoint.
- `J_u^T` alone: the gradient differs from the composite one by more than
  1e-3 relative (test), while the custom VJP equals the dense composite
  adjoint to 1e-10.

Performance (warm, ms; Newton tol 1e-10):

| path | ms | Newton / outer | Krylov | programs (1st / new theta) |
|---|---|---|---|---|
| plain FE, Newton-CG, no PC | 4.4 | 4 | 121 | |
| plain FE, Newton-CG + MG | 5.3 | 4 | 17 | |
| composite Newton-BiCGSTAB, no PC | 232 | 4 | 153 | 2 / 0 |
| composite + `MG(own_operator=True)` | 27.7 | 4 | 12 | 1 / 0 |
| composite + `MG` (solver's operator) | 75.9 | 4 | 10 | 1 / 0 |
| composite GMRES + `MG(own_operator)` | 90.9 | 4 | n/a | 1 / 0 |
| fixed point, inner Newton-CG no PC | 50.7 | 6 outer | 428 | 2 / 0 |
| fixed point, inner Newton-CG + MG | 45.8 | 6 outer | 37 | 1 / 0 |
| fixed point, inner 1 Newton step CG + MG | 23.4 | 6 outer | 24 | 1 / 0 |

The fixed point alone is 23.6 ms of the last line; the composite solve that
follows (0 iteration) 2.4 ms.

Where the time goes (one call, jitted): plain residual 0.58 ms; the scheme's
residual with `ClosureOp` 2.6 ms; the closed residual (with `G`) 3.6 ms; `G`
alone 0.17 ms; linearisation + 20 products 1.3 ms plain, 22.5 ms closed (each
`J_g` product is a forward pass through the `W` read). The cost is READING
`W` (`known_field` without tables: `basis_values` and its autodiff at every
quadrature point), not the network. See "Engines" below.

Compilation (fresh process, the hierarchy built first): `ClosedScheme(...)`
0 program; first `solve_pure` (fixed point + composite) 2 programs
(`run_flat` each) + 1 eager scalar add (the report); a new network, a new
`gamma`: 0; `solve` adds `closure_dofs` (1, the stored `gamma`); the gradient
`jit(grad(...))` 1 program, 0 for a new network.

Batch over networks (`solve_pure_batch(lambda c, g: c.with_closure(g),
closed, stacked)`), B = 4, 32 x 32: equal to the loop to 1.1e-16 (solve) and
7e-14 relative (gradient); one program, 0 for new networks; vmap vs loop:
composite Newton 90.5 vs 90.4 ms (x1.00), fixed point 70.3 vs 89.7 ms
(x1.27); gradients x1.09 and x1.15. On CPU the per-member work is already
vectorised over the cells, so the batch gains little.

## Engines

The tensor engine (`tensor_assembly.applies_to_space`) and the
sum-factorisation (`sum_factorisation._components`) refuse a space with a
post-processing: the closed scheme takes the fast (jets) engine, the plain
scheme on a tensor space takes the sum-factorisation. Measured on a
rectilinear 32 x 32 Q1 (`lagrange_space(..., LagrangeDofMap)`): residual
0.18 ms (plain, sum-factorised) against 4.6 ms (closure, jets) and 4.4 ms
(closure, general engine). On the jets engine, `known_field(W, gamma)` is not
read off tables (`FastAssembly._known_field_points` only tabulates the
scheme's own spaces, and refuses post-processed ones), so every quadrature
point evaluates `W`'s basis through `local_expansion_pure` and
differentiates it.

## Open

- The `W` read: tabulate `W` at the quadrature points in the fast plan (a
  `TablePoint` for `W` beside the scheme's spaces, or `g`'s jets at every
  point computed once per residual and handed through `known_jets`, as the
  sum-factorisation does) so that `g` is read like a known field on the same
  space. Measured on 32 x 32, 36 points per cell: `local_expansion_pure` of
  `W` at every point 0.31 ms (values) and 0.61 ms (gradients) alone, against
  0.03 ms for the table product of the values; inside the jets engine the
  read adds 2 ms to a residual of 0.58 ms. A plain Q2 residual costs 0.37 ms,
  so the closed residual should land near 0.7 ms. Not done: it changes
  `fast_assembly.py` (`_known_field_points` refuses post-processed spaces and
  tabulates the scheme's spaces only). Then `J_g` in element blocks (`nb_V x nb_W` per cell,
  decision 4 of the plan), which removes the forward pass per product.
- The variables' evaluation with a post-processing is eager
  (`_local_postprocessing_evaluate`: 118 small programs, 0.98 s the first
  time for 4096 points, 9.8 ms after, against one program and 0.2 ms for the
  plain evaluation). Shared with every post-processing operator.
- Training (decision 5): nothing coded. What exists: `scimba.grad` through
  `solve_pure` / `solve_pure_batch` w.r.t. `G` (tested). What is missing for
  the `Projector`: a residual whose model is the closed solve (`alpha(theta)`
  then `u_h + g` at points), as a data loss (`CollocDataResidual` on
  `u_h + g`) and/or the strong residual of `u_h + g` at the quadrature points;
  `DGEllipticApproximationSpace` accepts an `EllipticFEscheme`
  (`test_galerkin_warm_start.py`), not checked with a `ClosedScheme`.
- Inner tolerance following the outer residual (plan 9.4.3): not coded; the
  one-step inner solve covers the measured case.
- `W` on another mesh (point location), a broken `W` (`orthogonal=True`
  cell projection), a scheme with several spaces: refused or not coded.
- A pytree preconditioner with a `prepare(scheme)` (Schwarz) is prepared on
  the `ClosedScheme` by `Galerkin.solve_pure`, not on the FE scheme: not
  checked.

## Training through the Projector (2026-11-20)

The idiom of the learned bases: the closed solve sits inside a
`GalerkinEllipticApproximationSpace` (= `DGEllipticApproximationSpace`),
the `Projector` trains `G`'s parameters. Example:
`examples/examples_jax/fem/learnable_approach/cubic_reaction_trained_closure.py`;
test: `tests/test_jax/linear_approximation/test_closed_scheme_training.py`.

- One branch: the space evaluated `assembler.variables` at the DOFs it is
  given, so `u` read the `gamma` STORED in the `ClosureOp` (stale, and
  constant in `theta`: wrong value and wrong gradient). A scheme may now
  define `evaluation_variables(dofsl)`; `ClosedScheme`'s writes
  `G(dofsl)` into the operator, so `u = u_h + G(alpha)` depends on `theta`
  directly and through `alpha`, and ENG's chain rule (`_residual_jacobians`:
  the direct Jacobian plus `du/dalpha . dalpha/dtheta`) sees both. Under the
  vmap over the points, `G(alpha)` has unbatched inputs and is computed
  once.
- Nothing else changed: `jac_intermediate_value_theta` takes the forward
  parameter Jacobian of the closed residual (it goes through `G`) and
  `K = dF/dalpha` from `level_from_scheme`, whose level has no blocks here,
  so its columns are probed with the closed JVP (the composite `J`).
  Measured: the ENG Jacobian equals `jacrev` of the values through the solve
  to 7.5e-16 (`g(x)`) and 4.0e-16 (`G(alpha)`).
- `FieldClosure(N, W)`: `G(alpha) = N(x_k)` at `W`'s nodes, a closure of `x`
  alone (the nodal interpolant of a network, masked).

Measured, `-Delta u + 3 u^3 = f`, `u = sin(pi x) sin(pi y) + 0.3 sin(3 pi x)
sin(2 pi y)`, 8 x 8 Q1, `W = Q2`, data loss on 400 values of `u`, ENG,
relative L2 error on a 41 x 41 grid (plain Q1 FE 3.4e-2, plain Q2 FE 2.7e-3):

| closure | loss | untrained | trained | epochs | ms / epoch (warm) |
|---|---|---|---|---|---|
| `g(x)`, MLP 2-16-16-1 (337) | data | 8.3e-2 | 1.47e-2 / 5.2e-3 | 200 / 1000 | 22-25 |
| `G(alpha)`, MLP 81-16-289 (6225), output x 0.01 | data | 3.4e-2 | 5.3e-3 | 50 | 360 |
| `g(x)` | strong residual, 2000 points | 8.3e-2 | 1.42e-2 | 200 | 66 |
| `G(alpha)` | strong residual | 3.4e-2 | 1.55e-2 | 50 | 600 (with compilation) |

- `G(alpha)` on ONE problem learns one `gamma`: 6225 parameters for 400
  data, the loss falls to 1e-6 in the first ENG step and the error stays at
  5.3e-3 (between the data points). Its use is a family of problems
  (parameters, sources), not measured. The 360 ms per epoch follow
  `n_theta = 6225` (forward parameter Jacobian in chunks of 16, the Gram):
  not profiled.
- The strong residual `-Delta(u_h + g) + 3 (u_h + g)^3 - f` at random points
  (no data) also trains: it sees the fine scales, which the Galerkin
  equation tested on `V_h` does not (plan 9.1); `Delta u_h = 0` in each Q1
  cell, so the residual reads `g`'s Laplacian, and the jumps of `grad u_h`
  across the faces are not seen. Error 1.4e-2 to 1.55e-2, between Q1 and
  Q2, short of the data loss.
- Compilation: one training program (`_scan_train`); 0 compilation for a
  further `project` call with the same number of epochs (the number of
  epochs is the scan's length: another count compiles it again, as for
  every space). First `project` call: 6 programs.
- Batches: `EnsemblePINNProjector` over 3 closed spaces (different networks,
  Adam, strong residual) runs, one program; 51 ms per epoch for the 3 against
  3 ms per epoch for one member in `Projector` (its scan): the ensemble steps
  in a Python loop, so it is slower than the loop of single projectors here.

Open: a family of problems for `G(alpha)` (a batch of sources or
coefficients, `solve_pure_batch` inside a batched space); the conv networks
of rom M3 (`UNet` needs `2^levels`-divisible grids, `n + 1` Q1 nodes are
not); a weak (Petrov-Galerkin on `V_h + W`) residual loss.
