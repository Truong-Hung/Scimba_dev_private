# rom: Nonlinear ROM, ECSW, residual DEIM, learned hyper-reduction

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## NonlinearROM (`nonlinear.py`, B3, 2026-11-01)
- Reduced Newton on `Phi^T R(u_g + Phi a) = 0` (Galerkin) or Gauss-Newton on
  `min ||R||_{X^-1}` (LSPG), each iterate from a hyper-reduction
  (`galerkin(problem, mu, a)` / `lspg(problem, mu, a)`), never from the
  whole mesh. The hyper-reduction is an input of `build` (user decision of
  2026-10-29): `EmpiricalQuadrature` (default) or `ResidualDEIM` (user
  decision Q7: both, the user's choice). LSPG with ECSW is refused (the
  `X^-1` norm is not a sum over entities, same as the linear model).
- Training states (a nonlinear residual depends on the state): per training
  parameter the projected snapshot and the first `n_iterates` (3) iterates
  of the unreduced Newton from `a = 0` (`a = 0` included). Projected
  snapshots alone (Farhat's ECSW) leave the first online iterates, far from
  the solution, outside the training set. The snapshots are an argument
  (`snapshots=`; FOM solves of `mus` if None).
- Closure state (`hyperreduction/base.py`, `sampled_modes`): the rows of
  `Phi` on the cells of the sample, per space `(c, k, o, n)`, gathered
  eagerly; online `Phi_c a` and the Dirichlet data of `mu` at the
  constrained nodes of the closure (`sampled_state(..., dofs=...)`, the
  phase B2 machinery). Checked: no intermediate value of the online system
  has a dimension N (jaxpr walk, test); the arguments still include the
  problem's leaves (geometry, `dofsl`), flattened but not computed with.
- The residual is divided by a scale (median reduced residual at `a = 0`
  over the training parameters) so that `NewtonSolver.tol` (1e-12) is
  relative: an absolute tolerance on a reduced residual has no natural
  size. The scale does not change the root nor the gradient.
- LSPG solver `ReducedGaussNewton`: the forward loop is Newton's with the
  Gauss-Newton matrix; the adjoint of `solve_with_implicit_diff` needs the
  exact `dg/da` (the GN matrix misses the second-derivative term when the
  residual is not zero): `jacfwd` of `g`, `n` directions. Gradient vs FD
  5e-10.
- Measured (tests, Q1 6x6, r = 6): ECSW with every cell = unreduced ROM to
  3e-14; vmap = loop 1e-16; no recompilation for new mu or new weights;
  DG P1 4x4 with `NLSIPGFlux` (cells, interior and boundary faces): every
  entity 9e-16, ECSW 24 entities 4.7e-4, Q-DEIM m = 8 1.1e-3 from the
  unreduced ROM.

## ECSW on states (`hyperreduction/quadrature.py`)
- The maps `H_e = d(Phi^T free r(N))/dN_e` and `G_e = d(Phi^T free A(D) Phi)
  /dD_e` do not depend on the state: the linear model's maps serve. The
  nonlinear fit only changes the data (pointwise values at the states) and
  the scaling of the rows: per state, by the gross size
  `||sum_e |c_e|||` and not by the norm of the sum (the reduced residual
  is small near the solution: dividing by it amplified round-off).
- Online `J = sum_e w_e <G_e, D_e>` is the exact derivative of the
  hyper-reduced residual (one assembly code path, its pullbacks).
- `entity_sums` keeps the three-operand einsum: measured 28 us against
  97 to 101 us for `tensordot` / two-operand forms on (24, 8, 8, 81) maps.

## Residual DEIM (`hyperreduction/residual_deim.py`)
- POD of `free * R(u_s)` at the training states; DEIM (`CollateralBasis`)
  or Q-DEIM (pivoted Gram-Schmidt of the rows, equal to SciPy's
  `qr(U^T, pivoting=True)` pivots, test).
- `R_P` exact from the entities whose flux reaches a magic DOF (pullback of
  `S_P^T r(N)` over every entity, nonzero rows): the cells holding it and
  their faces. Its maps `(e, m, ...)` are compressed to the rows each entity
  reaches (`(e, L, ...)` + row indices, scatter-add online): the full maps
  were 4.6 MB read per Newton iterate (0.35 of 0.6 ms per call, Q1 20x20,
  m = 16, n = 8); after, the DEIM call costs what ECSW does at the same
  number of entities (0.55 ms per solve each, best of 300; the median is
  noisy on this shared machine).
- `m >= n` enforced: the Galerkin map `Phi^T U B^-1` has rank <= m
  (m = 4, n = 6: relative errors 1e5). `m <= rank` of the residual
  snapshots enforced (zero modes would make `B` singular).
- Fragility with m close to n: at m = 2n the Galerkin DEIM had spurious
  roots for some parameters (validation case, 2 to 8 of 20 test parameters
  stuck at 30 Newton iterations, errors up to 7); Q-DEIM, Armijo line
  search or 6 training iterates moved the failures around without removing
  them; m = 3n converged everywhere in 6 iterations.
- Oversampled points (user, 2026-11-01): `ResidualDEIM(m, n_points=p)`,
  p >= m. The points are the DEIM (or Q-DEIM) points of the first p POD
  modes, the m coefficients the least-squares fit `B^+ R_P` (`B = U[P, :]`,
  p x m, `pinv` stored; plain DEIM keeps the LU). Measured at r = n = 8
  (validation case, distance to the unreduced ROM / error, all 20 members):
  m = 8 plain 4.6 / 7.7 (2 stuck), m = 8 with 16 points 4.2e-3 / 1.1e-2
  (converged, 9 its), m = 16 plain 2.9 / 12 (2 stuck), m = 16 with 32
  points 9.9e-4 / 2.2e-3, m = 24 with 48 points 2.5e-5 / 8.6e-4. The
  spurious roots are gone at m = n and 2n with p = 2m.

## Why the residual DEIM uses Newton states, and the classical variant (2026-11-01)
- `ResidualDEIM` interpolates the whole residual. At the FOM solutions it is
  zero (free rows), so snapshots there span nothing; its snapshots are the
  training states: the projected snapshots (near the solution manifold, where
  the reduced residual must be accurate) and the unreduced Newton iterates
  from `a = 0` (the states the online Newton visits first).
- `NonlinearTermDEIM` (the classical DEIM of Chaturantabut and Sorensen):
  the residual is split at the lifting, generically through the pointwise
  data: `R(u) = r(N_0) + A(D_0) u + R_nl(u)` (`N_0`, `D_0` at the zero
  DOFs, the problem linearised at the lifting). The linear part is the
  `LinearROM` of that linearisation, hyper-reduced by an `OperatorEIM`
  (exact when affine in mu); `R_nl` is interpolated from its snapshots at
  the FOM solutions (`snapshots="solutions"`, optionally with their
  projections, `"solutions+projected"`), where it does not vanish. Online:
  `R_nl,P(a) = S_P^T (r(N(a)) - r(N_0)) - S_P^T A(D_0) Phi a` from the
  magic entities read at the state and at the lifting (twice the entity
  programs of the residual DEIM for the same entities). Galerkin only.
  No `m >= n` requirement: the reduced Jacobian is `K_0 + Phi^T U B^+ J_nl`,
  `K_0` exact.
- Measured (validation case, r = 8, distance to the unreduced ROM / error,
  max Newton its): m = 2: 3.5e-2 / 4.8e-2, 7; m = 4: 1.2e-2 / 2.0e-2, 7;
  m = 8: 8.7e-4 / 1.7e-3, 6; m = 16: 1.8e-4 / 8.9e-4, 6; m = 24: 3.4e-5 /
  8.6e-4, 6; with the projected snapshots added m = 8: 6.8e-4 / 1.4e-3,
  m = 16: 6.0e-5 / 8.6e-4. Every member converged for every m (m = 2 < n
  included). Test case (Q1 6x6, r = 6, m = 12): 2.8e-5 (3.4e-5 with the
  projections); m = 3: 1.8e-2.
- Defaults (user decision, 2026-11-01): `NonlinearROM.build(hyper_reduction=
  None | "ecsw")` is `EmpiricalQuadrature()` (the overall default);
  `"deim"` is `NonlinearTermDEIM()` for Galerkin and
  `ResidualDEIM(oversampling=2.0)` for LSPG (`n_points = ceil(2 m)`, capped
  by the snapshot rank). `ResidualDEIM(m, n_points=...)` also for problems
  whose linearisation at the lifting is not interpolable.
- Recommendation (accepted): `NonlinearTermDEIM` as the DEIM default: no spurious
  root seen for any m, no `m >= n` constraint, the error close to the
  unreduced ROM from m = 2n. Its costs: a linear part that the operator EIM
  can hyper-reduce (exact here), and the magic entities evaluated twice per
  iterate (the lifting values could be computed once per mu; not done).
  The residual DEIM stays for LSPG (the norm of the whole residual) and for
  problems whose linearisation at the lifting is not interpolable.

- LSPG: `c = B^-1 R_P`, `W = U^T X^-1 U` offline, Gauss-Newton on `c^T W c`.

## Learned hyper-reduction (`hyperreduction/learned.py`)
- H1 `LearnedCoefficients(OperatorEIM)`: network of `mu` for the
  magic-point coefficients (trained on them at the training parameters);
  no entity program online. H2 `LearnedQuadrature(EmpiricalQuadrature)`:
  `w_e(mu) = softplus(c_e + NN_e(mu))`, `c_e` the inverse softplus of the
  NNLS weights; default network with a zero last layer, so before the fit
  it is ECSW (test: same solutions to round-off).
- Trainable leaves: the network's declared ones only (`trainable` rule);
  `n_trainable(hyper) == n_trainable(hyper.model)` tested. Everything else
  of the fitted hyper-reduction is frozen without any declaration.
- Fit (2026-11-20, replaces `natural_gradient_fit`, a hand-written
  Levenberg-Marquardt loop, removed): the `Projector` on a data residual, the
  phase L idiom. `FitSpace` (one variable, the hyper-reduction as its model:
  only its declared leaves move) + `learned_dynamics.data_projector` +
  `project_learned` (`projector_fit`). Each class gives `training_value`:
  H1 `outputs(mu) / scale` against `coefficients / scale`; H2 `C_j w(mu_j)`
  with the sample's scaled columns `C_j` as a second input `c` (the target
  `b_j`). The history starts with the loss of the starting object
  (`learned_losses`); `fit_loss = (start, best)`.
- Optimiser: `SS-BFGS`, 1000 epochs by default (`optimizer=`, `options=` for
  the `Projector`'s settings). ENG was measured first and over-fits these
  small regressions (H1, 30 samples, 456 weights): training loss 1e-8 but
  ROM error 5.6e-4 to 6.1e-4 at 60-200 epochs, worse than the zero network
  (3.5e-4); `matrix_regularization` 1e-3 to 1 or the adaptive Armijo variant
  did not fix it (5e-4 to 1.7e-3). SS-BFGS 1000: 4.5e-5 (2000 epochs
  over-fit again: 1.1e-4); the old LM stopped early at 5.9e-5. H2: ENG 100
  epochs 6.9e-2, 300 6.7e-2, SS-BFGS 1000 5.9e-2 (ECSW 8.5e-2, old LM 6.9e-2).
- Cost (warm, 2nd build): H1 0.54 -> 0.17 s, H2 0.14 -> 0.18 s. Programs at
  the first fit: 3 -> 23 (H1), 2 -> 18 (H2): `_scan_train`, `_draw_sample`,
  `losses_function` (start loss), `as_values`, `stage`, the rest eager ops of
  the `Projector` setup (`numerical_solvers`); 0 for a second fit (42ea696ac),
  4 for another seed (2 before: the default network's creation).
- `OperatorEIM._new` / `EmpiricalQuadrature._new`: the fitted object is
  made by the subclass, so a subclass fits as itself.
- Measured (LM fit, before the Projector): H1 on `1 / |x - mu|` (Q1 6x6, r = 6, m = 8, 30 training): EIM
  4.8e-5, learned (16, 16) 5.9e-5; a (32, 32) network (1416 parameters on
  30 samples) overfits: 5.7e-4. H2 (validation, r = 8, hidden 8): training
  loss -30 to -40 %, test error 2.45e-2 -> 2.16e-2 (24 cells), 1.37e-3 ->
  1.15e-3 (48 cells). The objective is the quadrature misfit; an objective
  on the ROM error through the differentiable solve is not implemented.

## Basis size from a tolerance under jit/vmap (`basis.py`, 2026-11-01)
- `tol` + `r_max` (POD, StrongGreedy, WeakGreedy; refused on
  `CollateralBasis`, whose indices and LU need every mode): `r_max` modes
  (static), the rank traced (`traced_energy_rank`, `traced_greedy_rank`,
  same rules as the eager ones), modes beyond set to zero, `mask` stored on
  each block (`reduced_mask()` gives it on the reduced unknowns, component-
  major, block after block). Existing `r` / eager `tol` unchanged.
- POD masks BEFORE the Newton-Schulz steps: masking after left the kept
  modes polluted by the noise modes through the Gram defect (3e-4 on the
  singular reaction).
- Reduced solves (`LinearROM`, `NonlinearROM`, `reduced_galerkin_
  coefficients`, the training iterates): `K -> m m^T * K + diag(1 - m)`,
  `f -> m * f` (`linear.apply_mask`). The zero-mode check skips masked
  modes. Checked: masked = truncated to 1e-12, masked coefficients exactly
  0; vmap over three snapshot sets of ranks 6, 3, 1 gives those ranks, one
  compilation for new values.

## Nonlinear validation (`examples/examples_jax/rom/validation/nonlinear_diffusion.py`, 2026-11-01)
- Nonlinear diffusion `(1 + mu_0 u^2)`, Q1 20x20, 32/20 parameters, FOM
  Newton + matrix-free BiCGStab (the dense-Jacobian FOM went over 3 GB at
  30x30 under vmap; matrix-free: 850 MB at 40x40, and faster: 94 against
  150 ms for 20 solves at 20x20).
- FOM preconditioner (user, 2026-11-01): `per_solve(MG(hierarchy))` (3
  levels, Galerkin coarse operators of each parameter's scheme) rebuilt at
  every Newton iterate (`rebuild_preconditioner=True`). Mean BiCGStab
  iterations per solve (max) and 20 warm solves: 20x20 none 295 (398) 93 ms,
  coloured Jacobi rebuilt 223 (296) 78 ms, MG once 35 (64) 93 ms, MG rebuilt
  17 (23) 66 ms; 40x40 none 573 (821) 496 ms, Jacobi rebuilt 460 (628)
  421 ms, MG once 36 (68) 340 ms, MG rebuilt 17 (23) 222 ms. Newton 7
  iterations in every case. Errors r = 2/4/8/12: projection 4.3e-2,
  1.3e-2, 8.2e-4, 2.0e-4; unreduced 4.5e-2, 1.4e-2, 8.6e-4, 2.6e-4; ECSW
  8r cells and DEIM 3r within 6 % of the unreduced from r = 4 (a fixed 48
  cells was not enough at r = 12: 1.3e-2).
- Online, 20 solves: 10x10 / 20x20 / 40x40: FOM 21 / 94 / 510 ms
  (unpreconditioned; 22 / 68 / 231 ms with the rebuilt multigrid), ECSW 48
  cells 2.65 / 2.49 / 2.46 ms, DEIM m = 24 2.81 / 3.21 / 3.25 ms; one
  solve 0.44 to 0.53 ms. The timing rows run in their own processes: the
  memory of the other sections is not returned by the allocator (even
  after `clear_caches`) and the 40x40 build (1.8 GB alone) went over 3 GB.
