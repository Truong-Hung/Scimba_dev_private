# linear_approximation/solvers: design notes

Docstrings say what the code does; this file says why it is written that way.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Anderson, line searches, LM, nonlinear-solve layer, Newton](notes/nonlinear_solvers.md)

- Anderson acceleration (`anderson.py`: NOT in the tree as of 2026-11-30, historical note)
- Line searches (`line_search.py`)
- Levenberg-Marquardt (`regularized.py`: NOT in the tree as of 2026-11-30, historical note)
- The nonlinear-solve layer (`base.py`)
- Newton strategies (`newton.py`)
- Relative tolerance of `NewtonKrylov` (`rtol`, 2026-11-27)

### [Krylov, Helmholtz, Schur, preconditioners, mode_jacobi](notes/krylov_and_preconditioners.md)

- Helmholtz, complex shifted Laplacian (`helmholtz.py`)
- Krylov methods (`krylov.py`)
- Block Schur preconditioners (`schur.py`)
- Preconditioners (`preconditioners.py`)
- Smoothers (`smoothers.py`)
- `mode_jacobi`: the mode-probed diagonal as a Krylov preconditioner (2026-11-12)
- Relative tolerance of a linear solve (`LinearKrylov.rtol`, 2026-11-12)
- Block Schur on a multi-space container (`ContainerSpaceLayout`, Chebyshev on a mass container, 2026-11-18)
- The viscous block of an H(div) velocity: the auxiliary space (2026-11-18)
- H(div) Stokes: why MINRES grew (an absolute tolerance), and a velocity multigrid on face-pair Schwarz (2026-11-18)
- Dead preconditioners and patch rules removed, `BlockGaussSeidelSmoother` on the preconditioner, Krylov dispatch table (factorisation audit A-B, 2026-11-18)
- Removed on 2026-11-18 (factorisation audit, user decisions D1-D6)
- What each solve did, through the warm-start channel; `MG(coarse="auto")` (2026-11-27)
- Coarse solve chosen by size (`MG(coarse="auto")` default, 2026-11-30)
- The CSL cycle refreshed on a plan (`RefreshedShiftedLaplacian`, 2026-11-27)


### [Multigrid cycle, set-up, threads, growth with refinement](notes/multigrid_cycle_and_setup.md)

- Multigrid cycle (`multigrid.py`)
- Levels set up in threads (`MG.setup`, 2026-11-07, perf pass 6)
- Coarse solve by blocks (`_blocked_substitution`, 2026-11-07, perf pass 6)
- Set-up memory with the threads (2026-11-07, perf pass 6)
- MG iterations growing with refinement on the flux-aligned meshes (2026-11-07; closed 2026-11-08, see "Star blocks")
- A refresh across geometries: the fast-assembly plan must not follow them (2026-11-10)
- Singular operators: the coarse kernel lifted (`MG(coarse_kernel="constants")`, 2026-11-15)

### [Smoothers on HB, tensor, container, weighted-E spaces; Schwarz scalings](notes/smoothers_on_special_spaces.md)

- Multigrid and smoothers on Hermite-Bezier spaces (2026-10-26)
- Smooth tensor spaces: the global fast-diagonalisation smoother (2026-10-27)
- Smoothers through a weighted extraction (2026-10-28, plan S6)
- Containers: fast diagonalisation per patch (2026-10-30)
- Weighted-E refusals reconsidered (2026-10-31)
- Hiptmair on a weighted extraction: refused (2026-10-30)
- Multiplicity-scaled additive Schwarz (`scaling="multiplicity"`, 2026-11-07)
- Star blocks of the singular points (`Schwarz(stars=True)`, 2026-11-08)

### [Spline auxiliary space preconditioner (Hiptmair-Xu)](notes/spline_auxiliary_space.md)

- `spline_auxiliary_space.py`: Pi from vector H1 splines, Kronecker mass inverse, ASP (2026-11-14)
- second pass: slip frames at the domain corners and the scaled mass base (flat in h on every layout), set-up compiles per level 18 -> 5 (2026-11-14)
- third pass (P4): robustness in the mass coefficient tau / alpha = 1e-4 .. 1e4; `spline_hodge.py`: weighted / axisymmetric / mixed masses, weight-adjusted Kronecker inverse, CONGA and conforming Hodge, a batch of weights in one program (2026-11-14)

### [Shifted operators A + sigma M: one API (`shifted.py`)](notes/shifted_operators.md)

- `solve_shifted(problem, shift, preconditioner)`, pencil, lifting, factories (CSL, Hiptmair, positive part / spline ASP); JET Maxwell and Galbrun (2026-11-16, P6)

### [One solve per mode: product sequences](notes/mode_solvers.md)

- `mode_solvers.py`, `mode_multigrid.py`: matrices with a structure scheme, sparse direct, sums of spaces (2026-11-24)
- Sparse direct: MMD on `A^T + A` by default for a symmetric pattern, and the shared-index trap (2026-11-26)

### [Sparse direct as an XLA FFI call: plan](notes/ffi_sparse_direct_plan.md)

- Phase 0 (2026-11-26): plan and spike (SuperLU + typed FFI, jit/vmap/autodiff, callback vs FFI timings at the JET k = 1 sizes); not implemented

## Preconditioner attributes and the two JVP conventions (2026-11-13)
- `PreconditionerProtocol` (base of `AbstractPreconditioner`) gives
  `wants_operator`, `builds_from_operator`, `sets_up_on_solved_scheme` explicit
  `False` defaults and checks a new class when it is defined: a class
  attribute spelt close to one of `PRECONDITIONER_ATTRIBUTES` (`want_operator`)
  raises `TypeError`; so does a `build` with an `operator` parameter while
  `wants_operator` is False (it would get `operator=None`), or the reverse. The
  solvers still read the flags by `getattr` with defaults, so a duck-typed
  preconditioner (a `ScimbaPytree` frozen object) keeps working, unchecked.
  `transpose` and `symmetric` belong to the built action, not the class.
- `newton.preconditioner_jvp(jvp_fn, scheme)` is the solver-side
  `(scheme, dofsl, v)` bound to the preconditioner-side `(dofsl, v)`; a call
  with the solver's three arguments, or a two-argument function given where
  the solver's is expected, raises a `TypeError` naming both conventions.

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18

## Concept unification (2026-11-18, `notes/concept_inventory_audit.md`)
- One cell-block inversion (`preconditioners.invert_cell_blocks`,
  `apply_cell_inverses`) for the block Jacobi general path and the Schur
  `CellBlockInverse` / `CellBlockJacobiInverse`; the uniform block-Jacobi
  reshape path is unchanged (the 300x of the Krylov notes).
- `solved_inverse_diagonal(..., eps=)` is also the FV Jacobi's probe (a
  `scan` over colours in place of a `(n_colours, n_dofs)` probe matrix).
  Under `jit` the result is bit-identical; called eagerly the old vmapped
  route differed from its own jitted result by 1 ulp, the scan does not.
- `ModeJacobi` is a `DampedJacobiSmoother` with its own diagonal source.
- `transfer/hierarchy.BlockMatvec.inverse_diagonal`: one reader
  (`_read_inverse_diagonal`) for the traced and the jitted routes.
- Value keys: the hand-written `__eq__`/`__hash__` of smoothers, coarse spaces,
  mode rules, strips, frequency configs are `KeyEquality` (`utils`).
- Not merged: the three banded factorisations (host `BandedLU.factor`,
  traced `refresh._banded_factor`, entry plans) already share
  `block_tridiagonal.factor`; what differs is the measured host/traced split
  (3 s vs 8.7 s at r3) and the host chunking that bounds memory.

## Natural-parameter continuation (2026-11-22, `continuation.py`)

Step 1 of the continuation plan (then Ψtc as a Newton strategy, then
pseudo-arclength with the tangent predictor). The solve at one `mu` is the
caller's closure `solve_at(mu, dofsl_init) -> (dofsl, SolveReport)`, so the
loop knows no scheme: the cavity (`navier_stokes(1/Re)` + `solve_pure`) and the
hyperelastic load steps (`solve_nonlinear(t, dofs)`) already had that shape.

- Outer loop in Python on purpose: the step sizes are data-dependent and each
  solve is already one compiled program. Measured on the 16x16 cavity: 18
  compilations at the first Re, 0 at Re 150 and 200 (nu is a dynamic leaf), and
  nu does act (150 -> 200 costs 3 Newton steps, 200 -> 200 none).
- Step rule: double at `n_iter <= target_iters / 2`, x0.7 above `target_iters`,
  halve on a refused solve (not converged or not finite), stop with
  `stopped="min_step"` (no exception) under `min_step`: a fold is a result.
- A step shortened to land on a stop does not shrink the next one.
- No tangent predictor here: it needs the Jacobian and `dF/dmu`, i.e. `mu` as
  a pytree leaf of the scheme; it comes with the arclength step.

## Schwarz smoother in 3D Navier-Stokes: cell closures (2026-11-29)
- Aneurysm FEM reference (`examples/.../navier_stokes/solve_aneurysm_3d.py`,
  Q2/Q1, velocity V-cycle inside `BlockSchurPreconditioner`, rebuilt at every
  Newton step, hence a TRACED Schwarz set-up: one program for all patches,
  no chunks). With the default `face_patches` (two cells, 135 DOFs) the peak
  was 3.1 GB at 13 708 DOFs and 6.3 GB at 27 124 (superlinear);
  `precision="float32"` (2.97), `local_solver="lu"` (2.69) and
  `local_residual=False` (2.72) barely moved it. `cell_closure_patches` (one
  cell, 81 DOFs): 1.45 GB, 154 / 141 FGMRES iterations at Re 50 / 100 against
  148 / 131, twice as fast. 51 764 DOFs: 4.5 GB, 193 / 156. Chebyshev
  smoothing: 1.0 GB but 2063 / 867 iterations.
- Not done: where the face-patch memory goes in the traced set-up (the stored
  factors are 0.2 GB at 13 708 DOFs).
