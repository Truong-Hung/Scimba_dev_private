# Time-dependent ROMs, phase T2 (2026-11-19)

Plan: `notes/rom_time_and_manifold_plan.md` ("T2 status"). Files:
`time_structures.py`, `semilinear.py`, `symplectic.py`, `time_scheme.py`, and the
structure branches of `dynamics.py` / `residual.py`. Tests (`-n 2`, seconds):
`test_time_gradient_semilinear.py` (16 tests, 27 s), `test_time_hamiltonian.py`
(13, 28 s), `test_reduced_time_scheme.py` (11, 18 s), `test_structured_physic_no.py`
(16, 25 s). Cases: `tests/test_jax/helpers/rom_structure_cases.py`. Math page
`doc_math/07`.

## A structured model hands a scalar to `ode_approx`

- The energy / Hamiltonian is the potential of the hyper-reduced Galerkin
  residual: `E_r(z) - E_r(0) = int_0^1 <S g(s z), z> ds` with `g = Phi^T R` from
  the ECSW of phases A and B (`hyper_reduction.galerkin`), `S = I` or `J_r`. It
  needs no new fit and no energy density of the scheme; entity-wise nonnegative
  weights on gradients are the gradient of the weighted energy. Plain autodiff of
  the line integral is the field `S g` when the Gauss rule is exact (polynomial
  `g` of degree <= 2 n_nodes - 1; 3 nodes for the cubic reaction): the model
  checks the symmetry of the Jacobian of `S g` at a training state and refuses a
  residual that is not a gradient (viscous Burgers: 0.56; heat and Allen-Cahn:
  1e-16) and any hyper-reduction but ECSW (or an exact linear one).
- The field of a gradient flow is `-M_r^-1 grad E_r`; the structured space equals
  the Galerkin field to 4.7e-16 (so the plain generic field is the same program
  in value). `J_r g` for the Hamiltonian: `z' = -g = J_r grad H_r`.
- `energy` is a property built from `field` on demand (a stored energy holding
  the field would duplicate every weight in the model's leaves: the July
  `VariablesDG` trap). The flow built by `rom.flow` holds it once.
- The energy is a difference (the constant `E(u_g)` is not in the line integral).

## Traps met

- **Treedef by identity (again).** `GradientFlowVectorFieldSpace` and its two
  siblings keep `E`, `G`, `H`... (`ParamFunction` objects, closures) in the aux
  of the space: every rebuilt flow recompiled `_trajectories_body` (2 compilations
  in the guard). `ReducedGradientFlowSpace` / `ReducedHamiltonianSpace` /
  `ReducedNonCanonicalSpace` hold them in a value-equal wrapper (`_DerivedFunctions`,
  the contract of `_DerivedStep` of `ode_approx`); the outputs are unchanged.
  The ScimbaPytree aux stores such fields inside `aux["unmarked_static"]`.
- **A float in the aux.** `EmpiricalQuadrature.fit_residual` (a Python float for
  the report) differs between two fits on other snapshots: two models sampling
  the same entities had two treedefs. `EmpiricalQuadrature.online()` drops it
  (precedent: `OperatorEIM.online()`). The sampled entities are static: a
  rebuilt model on shifted snapshots is the same program only if the NNLS picks
  the same entities (the test shifts by 1 + 1e-12).
- **Conventions of `theta`.** `LagrangianDegenerateVectorFieldSpace` has the
  canonical potential `theta = q` (1-form on `p`), `DegenerateVariationalIntegratorFlow`
  has `theta = p` (`L = theta . q'` with a nonsingular `d theta / dp`);
  `NonCanonicalHamiltonianVectorFieldSpace` with `phi = (A, 0)` is the opposite
  sign (`-F`). The slot uses the DVI convention: `A(z) = b + gauge a`
  (`gauge a` is a gauge: same field), the field space gets `phi = -[A; 0]`; the
  DVI initial guess inverts `dA/da`, so the gauge must be nonzero for the DVI.
  The DVI step with `time_dependent=True` raises an index error upstream
  (`t_q_p_qm_pm_mu` pullbacks): the DVI is autonomous here.
- **Wave in one mode.** `u_0 = a sin(pi x)` spans one mode for the linear wave
  (rank 1, defect 1.0 of the cotangent lift: a rank-deficient basis): the initial
  data has four modes.
- **FOM with the same flow.** The IMEX / exponential tests compare with a FOM
  advanced by the same IMEX flow (`imex_snapshots`), the wave by RK4 on both sides:
  otherwise the time-scheme gap (1e-3) hides the convergence in `r`.
- **Under a trace.** `rom.flow(...)` is called inside `ReducedPhysicNO`'s
  propagator (a jit): no `np` on a traced leaf (`unit_metric` is a static flag).
- A two-component FE field is a `vec` model of size 2 for `PhysicNO`
  (`ReducedPhysicNO` read `model_size = 1`).

## Measured (CPU, x64)

Allen-Cahn 2D (Q1 8x8, 6 training mu, 3 unseen, RK4 on both sides, ECSW 10 cells):
error 2.6e-3, 1.3e-4, 8.8e-6 at r = 2, 4, 6. Energy at every step of 60: largest
increment -1.3e-5 (explicit Euler and RK4). Online 100 steps x 6 mu: 52 ms (N = 81),
76 ms (N = 289, 16 entities; the energy is a line integral under `grad`).

Reaction-diffusion split (Q1 8x8): IMEX against the IMEX FOM 1.4e-3, 3.7e-6, 2.9e-7
at r = 3, 6, 9; RK4 against the RK4 FOM 1.5e-3, 4.2e-6, 3.6e-7. Exponential flow
without reaction vs `expm`: 5.6e-16 (RK4 at the same dt: 7e-9). With the reaction
both exponential flows are first order against RK4 (1.5e-4 -> 7.5e-5, 5.1e-4 -> 2.6e-4
for dt = 0.01 -> 0.005). Online 1.9 ms (N = 81), 2.3 ms (N = 289).

Wave (P1 32 cells, cubic, 4 training mu, 2 unseen): symplectic defect 4e-16 (cotangent
lift), 7e-16 (complex SVD); monolithic POD 1.6. `|H_r - H_fom| / H` 8e-10 on a
trajectory. Drift of `max |H - H0| / H0`, T = 10, first / last quarter: symplectic
basis + Verlet 1.4e-3 / 1.65e-3 (no growth); symplectic basis + RK4 3.2e-6 / 1.5e-5;
plain POD basis + RK4 4.3e-3 / 1.1e-2 (750x the symplectic one). Error against r
(RK4 both sides) 7.5e-1, 1.4e-2, 9.5e-3 at r = 2, 4, 6 (complex SVD r = 4: 1.4e-2).
Verlet Sep vs NonSep 4.7e-15. Non-canonical with the canonical potential: field
and RK4 trajectories identical (0.0); DVI 1.7e-2 from RK4 (first order, drift
2.2e-2 -> 3.8e-2). Online 117 ms (N = 66), 119 ms (N = 130), 20 entities each.

`ReducedTimeScheme` on Burgers (P1 32 cells): Galerkin vs `ImplicitEulerFlow` with the
same Newton count 5.6e-16 (1 iteration) and 5.6e-17 (5). LSPG one GN per step
3.3e-3, 3.0e-5, 1.3e-5 at r = 3, 6, 9 (Galerkin ECSW 3.3e-3, 2.8e-5, 3.3e-7: the
LSPG floor is the DEIM of the residual); 3 iterations vs 6: 3.9e-16. Online 9.9 ms
(N = 33), 12.3 ms (N = 65) for 100 steps x 8 mu (26 / 35 entities).

Level 2 vs the sum by hand 1.2e-16; 42 of 144 points reproduce the residual at the
training states to 1.4e-8 (and 2e-2 at a random state far from them: the usual
ECSW validity).

Acceptance: vmap = loop 1e-15 or better on every model; 0 compilations for new mu,
dt, t0, weights (and rebuilt models with the same sampled entities); no array of the
FOM size in an online program; the NO wrapping test passes (outside = inside to
1e-16) for the five models.

## Not done / open

- `ReducedTimeScheme`: implicit Euler only (a theta method needs the explicit
  term `Phi^T R(Phi z_n, t_n)` and its LSPG cross terms).
- Level 2 decodes the field in full (O(N)); the masked `decode_at` is phase M.
- The line integral costs `n_nodes` residual evaluations per energy value and its
  autodiff the Hessian-vector products: a `custom_jvp` giving `grad E_r = S g`
  directly would cut the field's cost (one evaluation) but silently drop the
  derivative in `mu` and the leaves; not done. **Resolved 2026-11-20 without
  `custom_jvp`**: the structured spaces read `S g` as a plain function (`EnergyGradient`),
  differentiable in `mu` and the leaves; the energy itself is unchanged (see "API
  frictions 1 and 2" below).
- DVI: autonomous only; `ReducedPhysicNO` refuses it (a window is not a state).
- A time-dependent Dirichlet datum is still refused (T1).
- Optimised DMD, learned slots and the trainable gate: T3.

## API frictions 1 and 2 (user decisions, 2026-11-20)

- **Structured field at the Galerkin cost.** The `ode_approx` spaces built `grad E_r` by
  autodiff of the energy's line integral (`n_nodes` residuals and their derivatives per
  evaluation): Allen-Cahn r = 6, 64 mu x 60 RK4 steps, 44.7 ms against 12.6 ms for the
  Galerkin field, same values to 1e-16. `ReducedGradientFlowSpace` /
  `ReducedHamiltonianSpace` / `ReducedNonCanonicalSpace` now read `grad E_r = S g`
  exactly (`EnergyGradient`, `dE` in `_DERIVED`): 12.6 ms. Exact because `build` certifies
  the symmetric Jacobian of `S g` (`potential_defect`). Test: jaxpr equations of the
  structured field <= 1.3 x the Galerkin field's.
- **`flow(..., structured=None)`**: the default follows the model (structured when it has an
  energy); `structured=False` asks for the Galerkin field. Same values and cost, so the
  default changes no trajectory.
- **`TimeProblem.energy(mu, t, dofs, structure)`**: the FOM energy by the same line integral
  on the free part, `S` = identity (gradient flow) or `J` of node-major `(q, p)` DOFs
  (`grad H = (R_p, -R_q)`, no mass). Equal to the hand-written wave Hamiltonian to 1.5e-14,
  vmapped over mu and states (402 states 3.5 ms warm); its gradient is the free FOM residual
  to 1e-12 (Allen-Cahn). `noncanonical` refused (the FOM declares no vector potential).
  Argument order of `residual(mu, t, dofs)`.
