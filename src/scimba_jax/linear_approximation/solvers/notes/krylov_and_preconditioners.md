# linear_approximation/solvers: Krylov, Helmholtz, Schur, preconditioners, mode_jacobi

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Helmholtz, complex shifted Laplacian (`helmholtz.py`)

- Recipe of Oosterlee, Vuik, Mulder and Plessix, as measured in
  `benchmarks/benchmarks_jax/helmholtz_shifted_laplacian`: BiCGSTAB on
  `Δu + k^2 u = f` preconditioned by one multigrid V-cycle on
  `M = -Δ - (k^2 + i ε)`.
- Additive shift `ε = 2 k` (`O(k)`) instead of the paper's multiplicative
  `β k^2`: at `k = 100` the latter stalls at residual 0.5 whatever the budget,
  the former converges in 35-37 iterations.
- Two levels, damped Jacobi `ω = 0.5`, one pre- and one post-sweep, V-cycle.
  Measured at `k = 100` on 160 x 160 Q1: three levels amplify (the coarsest at
  `kh = 2.5` no longer represents the wave, the cycle multiplies the residual
  by 3 per application), four explode; the literature's large shift
  `β = 0.5` does not save the deep cycle and doubles the Krylov iterations.
  Two levels contract at 0.5-0.7.
- Cost (k = 100, 51 842 dofs): the coarse level (13 122 dofs) is solved
  exactly by a dense LU: 9 s to factorise (asynchronous, paid at the first
  solve), 1.4 GB, 100 ms per back-substitution, which is the whole of a
  V-cycle (the fine matvec is 0.4 ms). A solve is 35 iterations x 2 cycles =
  6 s. The one lever of an order of magnitude is a sparse (banded) coarse
  factorisation, not done. An inexact coarse solve by a fixed number of Krylov
  iterations diverges (a truncated BiCGSTAB is not a fixed operator). A batch
  of right-hand sides amortises the back-substitution: four sources under
  `jax.vmap` cost 6.7 s against 5.9 s for one (see `Galerkin.solve_pure`).
- The user writes one factory `scheme_factory(n_cells, shift)`: the real
  problem at `shift = 0`, the preconditioner's operator at `shift = ε`, i.e.
  `HelmholtzWeakForm(dim, kappa, f, kappa_im=shift)` plus `Sommerfeld(k)`.
  Heterogeneous media pass `shift` as `x -> 2 k(x)`. Example (homogeneous
  benchmark):

  ```python
  def scheme_factory(n_cells, shift=0.0):
      model = AbstractPhysicalWeakModel(dim=2)
      model.add_weak_form("main", HelmholtzWeakForm(2, K**2, f, kappa_im=shift))
      for side in ("west", "east", "south", "north"):
          model.add_boundary_condition(side, Sommerfeld(K))
      return EllipticFEscheme(model, make_variables(n_cells))

  solver = shifted_laplacian_solver(scheme_factory, (N, N), shift=2 * K)
  solved = EllipticFEscheme.solve(scheme_factory((N, N)), solver=solver)
  ```
- On a high-order DG discretisation, `BlockJacobiSmoother` (one block per
  cell) is the smoother that smooths.
- `own_operator=True`: the cycle is on the shifted operator. Handed the
  operator the Krylov solves, the finest sweeps smoothed the indefinite
  problem with the shifted diagonal.
- The Helmholtz form is complex symmetric (`A^T = A`): its adjoint is a
  forward solve, which the same cycle preconditions
  (`LinearKrylov(adjoint="complex_symmetric")`).
- `RelinearisedShiftedLaplacian` is what an inversion calls once per step and
  per frequency (the `refresh` of `FWIApproximationSpace`): hierarchy,
  transfers and smoother rule are kept from the template, only the operators
  are rebuilt at the shifted problem of the current medium
  (`MG.relinearise`, inside the trace). The template is an argument, never
  held: the object sits in a space's static structure, and anything it held
  would be compiled in as constants. It holds only the physics and is compared
  by it, so two refreshes built alike share one executable.

## Krylov methods (`krylov.py`)

- Written against `lax.while_loop` so that they report their iteration count,
  which `jax.scipy`'s do not, and which is the only cheap window into how hard
  a preconditioner works. The tolerance may be traced (the `while_loop`
  condition is evaluated at runtime), so an adaptive inexact-Newton tolerance
  costs no recompilation. Verified: one trace for three tolerances, on all
  three methods.
- The returned residual norm `||b - A x||` costs nothing (the loop carries
  `r`, which it used to discard). It lets a caller report how well the system
  was solved without re-evaluating anything; on a scheme whose assembly is
  expensive to trace, that is one trace instead of two.
- `x0`: what a slow loop hands over (the previous adjoint of a gradient
  iteration, the previous increment of a time step) so the count starts where
  the last solve ended. On an isolated solve it buys nothing, and a guess that
  does not satisfy the constrained rows costs iterations (see
  `TimeDiscreteFEscheme._solve_stage` on lifting a guess).

### PCG: the preconditioner at the top of the body
- The first application is not hoisted out of the loop. Hoisting it is the
  textbook PCG and puts `precond` in the graph twice: free for a diagonal,
  double compilation for a multigrid V-cycle (every level, sweep and coarse
  solve traced again). Measured on a Schwarz V(2,2): 14 s of XLA where 7 s
  does. `beta = 0` on the first pass makes the two forms identical;
  `rz_old = 1` only makes the division exist. `fcg_lax` does the same.

### BiCGStab
- The nonsymmetric counterpart of CG: short recurrences (constant memory),
  valid for any operator (advection, cross-coupling), and it reports a count,
  unlike `jax.scipy`'s GMRES.
- Breakdowns: the recurrence divides by `rho = rhat . r`, `rhat . v`, `omega`
  and `t . t`. Once `r` is (numerically) orthogonal to the shadow residual,
  these are rounding noise around zero, and an exact `0.0` makes the next
  `beta` or `alpha` `0/0`: NaN, which the solve then returns as NaN DOFs.
  Measured on Newton-BiCGSTAB with Eisenstat-Walker forcing (the
  `nonlinear_solvers` benchmark, DG-Taylor Q2 16x16, `lambda = 10`): at the
  11th Newton step, BiCGSTAB iteration 2068, `rho` came out `0.0` on JAX
  (true value about `1e-26` against `||rhat|| ||r|| = 5e-11`); torch got the
  same noise with a nonzero sign and converged. The operators agree to
  `3e-16`; BiCGSTAB amplifies the rounding of the two backends' reductions
  (iterates `2e-14` apart after 11 iterations, 7 % after 30), so the two
  trajectories differ from the second Newton step and only one hit the exact
  zero. Not a semantic difference between the backends, and it predates the
  NaN-on-non-finite-residual rule of `base.py`.
- The guard restarts only on an EXACT zero (`rho`, `omega`, or `rhat . v` at
  the previous step), with `rhat = r` and `p = r`; `rhat . v = 0` skips the
  BiCG half step (`alpha = 0`), `t . t = 0` gives `omega = 0`. A non-breaking
  trajectory is the textbook one bit for bit (torch's benchmark run is
  unchanged, 15 Newton steps, 13 247 BiCGSTAB). A relative threshold
  (`|rho| <= eps ||rhat|| ||r||`) was tried and rejected: it restarts on
  near-breakdowns that the recurrence survives, loses the Krylov space, and
  turned the converging adjoint of `test_gradient_through_the_shifted_
  laplacian_solve[DG-20]` into a NaN (a pivot breakdown 130 iterations after
  its restart). After the fix: JAX converges in 15 Newton steps (13 156
  BiCGSTAB), JAX and torch agree to `5e-8` at `tol = 1e-9` and `1.6e-9` at
  `tol = 1e-11`, which is the solution's own sensitivity (each is `2.4e-9`
  from a Newton-LU reference at `||F|| = 8.5e-13`).
- A pivot breakdown right after a restart (`r . A r = 0`, a skew operator)
  cannot be cured by any restart: the iteration stagnates with a finite `x`
  and reports its true residual, so the caller sees a non-converged solve.

### MINRES
- The short recurrence for a symmetric operator of any signature (a saddle
  point `[[A, B^T], [B, 0]]`), where CG breaks down and BiCGStab pays two
  products per iteration without monotone decrease. It minimises
  `||r||_{M^-1}`, so the residual never grows.
- Two unchecked conditions: the operator must be symmetric (a Stokes form
  written `+(div u, q)` is not, see `StokesWeakForm`) and the preconditioner
  SPD (a block-diagonal `diag(A, -S)`, never the block-triangular one: use
  `fgmres_lax`).
- The recurrence stops on `phibar = ||r||_{M^-1}`, rescaled by
  `||r_0||_2 / ||r_0||_{M^-1}` so that `tol` means the same as for the other
  methods at the first iteration. An estimate of a different norm can stop
  short: measured 1.9e-8 true residual for `tol = 1e-8` on a preconditioned
  Stokes. So the true `||b - A x||_2` is computed after it (one product) and
  MINRES restarts while it exceeds `tol`: the reported residual is the true
  one, and "converged" is reported only when it is.

### FCG (Notay 2000)
- PCG's recurrence assumes a fixed symmetric `M^-1`; a varying one (a
  multigrid in float32 under a float64 Krylov, an inner iteration) slows it
  down or stalls it. FCG orthogonalises explicitly:
  `p_k = z_k - sum_i (z_k . A p_i) / (p_i . A p_i) p_i`. It is PCG again when
  `M^-1` is fixed (`truncation = 1` gives the same iterates up to rounding).
  Cost: `2 * truncation` stored vectors and as many dot products per
  iteration. FCG(1) is usually enough. An empty slot has curvature inf, so its
  coefficient is zero.

### FGMRES (Saad 1993)
- For a nonsymmetric saddle point (Navier-Stokes, or Stokes with a
  block-triangular preconditioner); unlike `jax.scipy`'s GMRES it reports a
  count and requires no transpose rule of the operator. Flexible: the
  directions `z_j = M^-1 v_j` are stored and `x += Z y`, so the preconditioner
  may change (an inner Krylov, a multigrid with a varying cycle count) at the
  price of `m` more vectors. Right preconditioning minimises the true
  residual, so `tol` means what it means for CG.
- Arnoldi by classical Gram-Schmidt: two matrix-vector products with the
  whole basis instead of `j` dependent dot products, which vectorises. The
  second pass (CGS2, as stable as modified Gram-Schmidt) only when the first
  lost precision (2026-10-24, the DGKS criterion: the projected norm below
  `1/sqrt(2)` of the original, a `lax.cond`). Each pass reads the whole
  `(m + 1) x n` basis twice; done always, they cost as much as an ORAS
  application (Helmholtz k = 160, 206k DOFs, m = 50: 4.23 -> 3.36 s, the
  same 211 iterations).
- Unused Hessenberg columns become the identity with a zero right-hand side,
  so one fixed-size triangular solve gives `y = 0` there. One product per
  restart for the true residual: the recurrence's estimate drifts after a
  restart, and `tol` is on the true one.

### CGLS
- Never forms `A^T A`, so the conditioning that matters is `cond(A)`, not
  `cond(A)^2` (the same squaring risk as in the adjoint code of
  `collocation.collocation_solve`). The one method here valid for a
  rectangular operator: a collocation Jacobian generally has more points than
  coefficients. Its residual is the normal-equation one `||A^T(b - A x)||`,
  which coincides with `||A x - b||` only for an exact fit.
- Preconditioning is unsupported: a least-squares normal-equation iteration
  needs a different formulation than `M^-1 r`, and no caller has needed it.

### `linear_solve` dispatch
- `"lax"` (CG) is valid only for an SPD square operator (pure SIPG
  diffusion). With advection or nonsymmetric couplings CG may stall or
  misconverge: use `"gmres"` (robust, memory grows with the restart window)
  or `"bicgstab"` (constant memory). `"minres"` for symmetric indefinite with
  an SPD preconditioner; `"fgmres"` with a block-triangular preconditioner;
  `"fcg"` for SPD under a non-fixed preconditioner (`MG(precision=...)`);
  `"cgls"` for rectangular systems (pass `rmatvec`).
- jax's GMRES exposes neither count nor residual: 0 is returned for the
  count, and the residual `||b - A x||` is measured after the solve (one
  matvec). It used to be a NaN sentinel ("not converged" rather than an
  invented value); since a non-finite residual now gives NaN DOFs (see the
  nonlinear-solve layer), the sentinel turned every GMRES solve into a NaN
  field (2026-10-24), and every GMRES report said "not converged".
- A restart too small makes GMRES stagnate on strongly coupled systems (the
  Krylov subspace is thrown away at each cycle): `"gmres:50"`.

## Block Schur preconditioners (`schur.py`)
- `ScaledInverse(inner, factor)` takes a function `scheme -> factor`
  (2026-10-29): evaluated in `relinearised(..., scheme)`, which
  `BlockSchurPreconditioner.build` calls with the scheme being solved, so a
  batch of Stokes solves gets each viscosity's `nu M_p^-1` (and a velocity
  cycle built once at `nu_0`, rescaled by `nu_0 / nu`). Applying it before
  a relinearisation raises. Measured on the ROM Stokes channel (Taylor-Hood
  20x10, nu in [0.5, 2]): MINRES 2204 iterations without preconditioner,
  93 block-diagonal with the factors of nu = 1, 92 with each nu's.

- The Jacobian of a stiff coupled system (reduced MHD, compressible
  Navier-Stokes, two-fluid plasma) is a block matrix whose off-diagonal blocks
  carry the fast waves (Alfvén, acoustic) an implicit step steps over.
  Chacón & Knoll (JCP 178, 2002) and Philip, Chacón & Pernice (JCP 227, 2008)
  precondition it with its own block LU: eliminate the algebraic constraints
  (`omega = Delta phi`, `J = Delta psi` in reduced MHD) with the inverses of
  the elliptic operators that define them, then reduce the hyperbolic block to
  one variable through a Schur complement
  `P_SI = L - theta^2 dt^2 B (D^-1) B^T`, whose diagonal approximation of the
  eliminated block turns the wave coupling into a parabolic (elliptic,
  multigrid-friendly) operator: the parabolisation.
- The recipe is one block Gauss-Seidel sweep over the components in a
  user-given order; each visit inverts the component's diagonal block with a
  user-supplied inverse, against the residual minus the couplings with the
  increments already computed, read off the solver's own linearised operator
  (no coupling assembled separately). Predictor / Schur / corrector is the
  order `[constraints..., others..., schur, constraints..., others...]`; a
  model without constraints (compressible Navier-Stokes) omits them.
- Two kinds of inverses, which is what makes it affordable: constant ones (a
  Laplacian, a mass matrix) built once (a multigrid hierarchy, a dense
  factorisation) and reused at every Newton step; the Schur complement, whose
  weak form reads the linearisation point, relinearised at every `build`
  (`MG.relinearise` on the finest blocks, coarse levels by Galerkin).
- Layouts: `ComponentLayout`, the components of one nodal space
  `(n_nodes, n_components)` (the current hole's `psi, phi, J, omega`, sharing
  their nodes; a block is a column, a row of `J delta` is read through
  `EllipticFEschemeMonoSpace.block_row_apply`); `SpaceLayout`, the spaces of a
  multi-space scheme (Stokes' Q2 velocity and Q1 pressure on one mesh with two
  numberings; a row of `J delta` is an equation, through the scheme's own
  `block_row_apply`, FEM and DG). Same algebra in both. A saddle point is a
  matter of order and inverses: `diag(A, -S)` is `sweep=[u, p]` with
  `mode="jacobi"`, the upper block-triangular one `sweep=[p, u]`, the block LU
  `sweep=[u, p, u]`, the Schur approximation (pressure mass, PCD, LSC) being
  the inverse given to the pressure.
- A velocity diagonal block stays vector-valued `(n_cells, k, d, k, d)`, what
  a one-space scheme on the velocity space assembles, so a multigrid built on
  that space takes it as its finest operator.
- Measured on the current-hole reduced MHD case (Q2, 6 001 nodes, 24 000
  unknowns, Crank-Nicolson at dt = 1, t = 110): 14 842 BiCGSTAB iterations
  over 8 Newton steps (14.5 s) without preconditioner, 3 iterations in one
  Newton step (0.13 s) with the sweep `[J, omega, phi, psi, J, omega, phi]`,
  one V-cycle per inverse. That sweep is Philip-Chacón-Pernice's block LU with
  `inverses = {J: M^-1, omega: M^-1, phi: K^-1, psi: P_SI^-1}`: the predictor
  eliminates the constraints and the vorticity at `delta_psi = 0`, `psi` is
  solved through the parabolised Schur operator, the corrector re-solves the
  rest with `delta_psi` known.
- The inverse of a mass matrix must be a real one (a V-cycle, Chebyshev): its
  lumped diagonal costs 4x the iterations as soon as the state carries high
  frequencies, `M_lumped^-1 M` having eigenvalues in `[0.3, 2]` at Q2.
- Cost: `len(sweep) - 1` applications of the linearised operator plus the
  inverses; on a Krylov iteration that already pays two operators, a
  seven-visit sweep dominates the cost per iteration, against a 10-1000x cut
  in iterations.
- `mode="jacobi"`: the block-diagonal `diag(D_k)`, SPD when every `D_k` is,
  which MINRES needs on a symmetric saddle point (with `-S` for the pressure).

### `_setup_element_matrices`
- `type(scheme).element_matrices` called outside any trace runs the weak form
  in eager JAX, one compilation per operation: measured 618 of them, 9 s, to
  build the frozen velocity cycle of an 8x8 Stokes problem (above the chunking
  threshold the assembly is a `lax.scan` and escapes it, which is why the cost
  vanished at 32x32 and hid). Going through the class's jitted, memoised
  assembly (`_make_element_matrices_fn`), as the multigrid levels do, a setup
  at a new size compiles once and a rebuild at the same size not at all.

### Inverses
- `ScaledInverse`: the Stokes Schur complement is `S ~ -M_p / nu`, so its
  inverse is `-nu M_p^-1` for a block-triangular or block-LU sweep and
  `+nu M_p^-1` for the block-diagonal one given to MINRES (which must be SPD).
  The mass inverse is the same object in both; sign and viscosity are the
  factor.
- `CellBlockInverse`: a discontinuous space couples no two cells through a
  mass term, so the inverse is exact, local and cheap. The DG Stokes Schur
  approximation then costs a batched matrix-vector product, where the
  continuous pressure mass needs Chebyshev iterations. `mass_of` reads the
  local mass matrices (`VariablesDG._local_mass_matrices`, what the DG
  projection already inverts) without building a scheme: a mass has no face
  term, and a DG scheme would ask for a flux anyway.
- `DGComponentLayout` / `CellBlockJacobiInverse` (2026-10-15): the components
  of ONE DG space, `(n_cells, n_basis, n_components)` (the shallow water state
  `(h, q_x, q_y, q_z)` in one broken space), where `ComponentLayout` reads FEM
  element matrices of a nodal `(n_nodes, n_components)` state. `block_layout`
  picks it from the DOFs' rank (3). Its blocks are DG's `(cells, couplings)`,
  so a row of `J x` adds the face couplings. `CellBlockJacobiInverse` inverts
  the cells of a component's diagonal block at each build: for a DG stage block
  `M + a dt A` it keeps the cell part of `A` that `CellBlockInverse.mass_of`
  (the mass alone) misses. Measured on the shallow water at C12, sweep
  `[q, h]`: 25 iterations, and the longer `[q, h, q]` 40 (the corrector with a
  cell-only momentum inverse does more harm than good at CFL 8).
- `ChebyshevInverse`: for a block spectrally close to its diagonal (a mass), a
  multigrid is wasted and a lumped diagonal is not enough (on the current hole
  4x the iterations, `M_lumped^-1 M` over `[0.3, 2]`). Chebyshev on `D^-1 M`
  converges at a rate fixed by `kappa(D^-1 M)` alone (9 for Q1 in 2D,
  whatever the mesh); a fixed number of steps keeps it linear and SPD, so
  MINRES may use it. Interval from Wathen's element-by-element bound: the
  spectrum of `D^-1 M` lies between the extreme generalised eigenvalues of
  `(M_e, diag(M_e))` over the cells, computed once on the element matrices.
  Valid for SPD element matrices without constrained rows (a pressure mass);
  pass `bounds` otherwise. The three-term recurrence is stable at any degree,
  unlike the product of Richardson steps.
- `with_weak_form_field`: the traceable way to move a field a preconditioner's
  weak form reads (the velocity of `F_p`). The scheme is built once outside
  any trace (its constructor computes host-side boundary geometry, which a
  traced construction cannot: `TracerArrayConversionError` on a Cartesian
  mesh); `copy.copy` plus a leaf is the repository's idiom for a batched or
  relinearised scheme.

### An implicit time stage (`CahouetChabatInverse`, `PCDInverse(fields_of=)`, 2026-11-24)
- The stage block is `M + s (nu K + N)`, `s = a_ii dt`, the couplings `s B`: the
  Schur complement is `-s^2 B F^-1 B^T`. Cahouet-Chabat adds its two limits; the
  PCD keeps the convection, its mass shift `1/s` making `F_p` regular where the
  stationary one is singular (an outflow, with `A_p` zero there). Both read `s` and
  `nu` off the stage being solved, so they follow a batch and another dt.
- Unsteady cylinder 2D-2, developed shedding, 24 092 DOFs, 3 levels, TR-BDF2,
  `||F|| <= 1e-6 dt`, Newton steps and FGMRES iterations per stage, ms per time step
  (2 stages), CPU:

  | solver | dt = period/40 | dt = period/160 |
  |---|---|---|
  | Cahouet-Chabat, Jacobi(0.5) | 2 / 14.4 / 127 | 2 / 8.9 / 101 |
  | PCD, Jacobi(0.5) | 2 / 14.8 / 137 | 2 / 9.5 / 109 |
  | LSC (inner CG on `A_p` multigrid), Jacobi(0.5) | 2 / 8.3 / 173 | 2 / 5.0 / 127 |
  | Cahouet-Chabat, Jacobi(2/3) | 2 / 41.2 / 252 | 2 / 8.2 / 99 |
  | the same, dense coarse LU, Jacobi(0.5) | 2 / 14.3 / 190 | 2 / 8.9 / 158 |
  | Cahouet-Chabat, multiplicative Schwarz (`1e-8`) | 2 / 12.9 / 1051 | 2 / 6.2 / 595 |
  | `A_p` pure Neumann instead of zero on the outlet (2/3) | 2 / 78 / 576 | 2 / 31 / 286 |
  | FAS V(1,1), Vanka stars | 3 cycles / 1263 | 2 cycles / 804 |
  | FAS, Vanka states frozen over 6 steps | 4.3 cycles / 1345 | 2 cycles / 607 |

- The velocity block is mass dominated: `MG(coarse="smoother")` with damped Jacobi.
  On a coarsest level of 5 000 DOFs the dense LU was 300 ms of the 300 ms per
  rebuild; smoothed, the rebuild is 5 ms, so freezing the preconditioner over steps
  gains nothing. Jacobi with 2/3 over-relaxes at a cell Courant number of 4 (41
  iterations against 14 with 0.5).
- `DampedJacobiSmoother(l1=True)` (2026-11-25): the weights `1 / sum_j |a_ij|` (element
  rows, an upper bound of the assembled ones), no constant to choose. With a convection
  the eigenvalues of `D^-1 F` leave the real axis and a fixed weight amplifies above
  some cell Courant number: the Gershgorin bound of the l1 weights never does. FGMRES
  per step (4 Newton steps), Cahouet-Chabat, V(2,2), 6 steps:

  | weight | Re 100, 24k, dt 1/120 | Re 100, dt 1/480 | Re 400, 95k, dt 1/250 |
  |---|---|---|---|
  | 0.5 | 29 | 18 | 170 to 260 |
  | 0.3 | 32 | 25 | 32 |
  | l1 | 38 | 30 | 44 to 47 |

  (At Re 400 and 0.5: LSC 123 to 191, PCD 192 to 304, dense coarse LU identical to the
  smoothed coarsest level: the velocity smoother is the cause. Multiplicative Schwarz
  does not fit in 6 GB there.) The fixed 0.3 is better on these three rows and is a
  constant tuned on them; the example takes 0.5 up to Re 200 and l1 above.
- FAS: the patch set-up is done once per stage (`FASSolver.forward`), not per cycle:
  128 ms against 184 ms per V(1,1) cycle, 19 % of a 3-cycle stage and 41 % of a
  one-cycle stage. `FASSolver(freeze=True)` keeps the template's states
  (`MG.on_model`): faster at the small dt only, the frozen blocks costing a cycle at
  the large one. The multiplicative Vanka sweep (18 colours, each a nonlinear
  residual) is what makes the cycle 10 times dearer than a Newton step of the
  block-preconditioned solver.

### Performance of the unsteady Navier-Stokes stage (2026-11-25)
- Where a step went (24 092 DOFs, dt 1/120, Newton + Cahouet-Chabat, 131 ms, shares of
  isolated pieces): Jacobian blocks and residual 28 %, velocity V-cycles 26 %, Schur 11 %,
  stage residuals 11 %, outer products 6 %, FGMRES 9 %, preconditioner rebuild 5 %,
  coupling 4 %, forces 1.5 %.
- `NewtonKrylov(chord_steps=k)`: up to `k` steps on one linearisation and one
  preconditioner, the first residual read off the linearisation. A step that contracts
  less than `chord_ratio` asks for a fresh one. One linearisation per stage instead of two.
- `forcing="constant"` on top saves nothing: the total Krylov reduction is the same.
- A linear cycle starts from zero: `cycle(None, b)`, `smooth_from_zero*`: the first sweep
  multiplied `A` by zero (5 fine products of a V(2,2), 4 needed).
- V(1,1) and two coarse sweeps give the FGMRES counts of V(2,2) (28.4 and 28.9 per step):
  the velocity block is mass dominated, the Schur complement sets the count.
- float32 cycles: 109 against 102 ms per step with the same counts: the blocks (10 MB)
  fit in the caches and the conversions cost more than the traffic saved.
- FAS (`Schwarz(linear_updates=True)`): `F` once per smoothing and `J` (stored blocks)
  between the sweeps and the colours: 3.00 cycles per stage, as with `F` at each of the 18
  colours. Additive patches weighted by the multiplicity (`omega=0.7`, V(4,4)): 2.0 cycles
  at dt 1/120, 2.1 at 1/480 (multiplicative V(1,1): 3 and 2). The residual at the start of
  a cycle is the one the solver just evaluated, the one of a coarse level is the restricted
  residual. The coarse problem: chord iterations on a kept LU (`coarse_solver="chord"`).
- `FASSolver(freeze="smoothers")` keeps the patch inverses and the coarse factors over a
  chunk of 20 steps and reassembles the levels' Jacobians per stage (19 ms): 2.17 cycles,
  as with everything redone (103 ms: blocks 19, coarse LU 19, level 1 14, level 2 53, of
  which the f32 inverses of 2732 blocks of 63 x 63 are 40). Freezing the Jacobians too costs
  2 more cycles.
- Per step, quiet machine, before -> after: Newton 129.9 -> 71.5 ms (dt 1/120), 103.1 -> 57.3
  (1/480), 417 -> 246 (95 128 DOFs, 1/200), 718 -> 409 (Re 400, l1 weights); FAS 1090 -> 141
  and 792 -> 123. Shares after (Newton, dt 1/120): linearisation and preconditioner set-up
  34 %, FGMRES body (products, Schur, orthogonalisation) 26 %, smoothers 16 %, load, forces
  and prediction 10 %, chord residuals 5 %, copies 8 %. The linearisation (12 ms, a batched
  GEMM) is the bottleneck; sharing one over the two stages would save about 7 %.
- FAS against Newton: 2 times, where it was 8. A stage of FAS is the Jacobians of three
  levels (19 ms) and two cycles of 22 to 26 ms (eight sweeps of 1.1 ms of patches and
  0.5 ms of product, four residuals); the patches (2732 blocks of 63 x 63, 43 MB in
  float32) are intrinsic to Vanka, about 8 times the entries of the operator.
- Of the semi-Lagrangian splines work: the stencil storage and the fast diagonalisation need
  a tensor mesh, the fixed sparse readouts a fixed cloud; the warm start transfers (below),
  the float32 cycles do not pay here.

### PCD (`PCDInverse`)
- Kay, Loghin & Wathen 2002: `B A^-1 B^T` would commute with the
  convection-diffusion operator if it had a counterpart `F_p` on the pressure
  space; assuming it does, `S = -B F^-1 B^T ~ -A_p F_p^-1 M_p`. Three inverses
  per application, two constant (`M_p^-1`, `A_p^-1`, built once), and one
  product by `F_p`, which reads the current velocity and is reassembled at
  every Newton step. With `w = 0` it is `-nu M_p^-1`, the Stokes
  preconditioner. `F_p` and `A_p` are weak forms on the pressure space
  (`PressureConvectionDiffusionWeakForm`), so the preconditioner's physics is
  written like the problem's.
- The pure-Neumann `A_p` of an enclosed flow is singular (constants): give its
  scheme a small mass shift (`delta`); the constant it then amplifies is the
  pressure constant the saddle point leaves free anyway, removed by
  `project_mean`.
- Enclosed flows only, as written. With an outflow the pressure has no free
  constant and `F_p` (pure Neumann) still kills the constants: the
  preconditioner is singular. Measured on the Schäfer-Turek channel at Re = 20
  (5 418 DOFs), spectrum of `S_hat^-1 S`: an eigenvalue at -4e-10, Newton does
  not converge in 20 steps (11 401 FGMRES iterations), where the exact Schur
  complement takes 6 steps and 19 iterations. Elman & Tuminaro's remedy (SIAM
  J. Sci. Comput. 31, 2009: Dirichlet on the outflow for `A_p` and `F_p`,
  Robin on the inflow) needs the identity rows scaled like `F_p`; zeroing the
  argument on them instead, as tried here, leaves those DOFs unseen and the
  preconditioner singular again (-7e-14). LSC reads its boundary behaviour off
  `B` itself (spectrum in [0.098, 2.21], nothing near zero).

### LSC (`LSCInverse`)
- Elman, Howle, Shadid, Shuttleworth & Tuminaro 2006, `D` the diagonal of the
  velocity mass. PCD needs a convection-diffusion operator on the pressure
  space (a weak form to write, boundary conditions to choose); LSC reads `F`,
  `B` and `B^T` off the Jacobian's rows (`block_row_apply`), so it applies to
  any discretisation that assembles blocks, DG included, with nothing more
  written.
- The two solves with `B D^-1 B^T` (a pressure Laplacian in disguise; a Gram
  form once continuity is written `-(div u, q)`, so SPSD) are inner CGs,
  preconditioned by `laplace_inverse`. They stop on a tolerance, so the
  inverse is not a fixed linear map and the outer method must be FGMRES.

### `MultigridInverse`
- A fixed number of cycles keeps the inverse linear, so the outer Krylov may
  stay BiCGSTAB or CG. One V-cycle is what the current-hole measurements used.
- Where the block comes from, cheapest first: `component=k`, the `(k, k)`
  slice of the full system's element matrices (no assembly, and the block is
  the true one, scaled as the stage scales it: the constraint rows of a
  Runge-Kutta stage carry `a_ii*dt`, and inverting the unscaled operator cost
  7 BiCGSTAB iterations per step against 3 on the current hole);
  `scheme_factory`, a weak form assembled here and added to that slice (the
  part of a Schur complement the diagonal block does not contain: the
  elimination's `a eta K`, the parabolisation's `a^2 (B.grad)(B.grad)`);
  neither, a constant block factorised once.
- `frozen_component`: a row whose diagonal block does not depend on the state
  (an algebraic constraint, `J = Delta psi` or `omega = Delta phi`, stage block
  `a M` and `a K`) has nothing to relinearise. The general path cannot know it
  (the assembly sees a weak form, not its linearity) and pays a Galerkin
  coarsening, a coarse factorisation and a diagonal probe per level at every
  step; here the caller says so and the run pays none of it. Built eagerly from
  the system's own element matrices, so the block carries the stage's
  `a_ii dt`.
- It reads the scheme's `stored_blocks` when there are some (an affine problem
  pinned by `pin_affine_operator`, a time-stepper's kept matrix), as `build`
  does for its couplings: the cycle's finest level is then the scheme's own
  block, not a copy assembled here (3D Stokes 16^3: 215 MB less, and the
  3.4 s assembly of this phase moved to the pin, which the solve then skips).
- On a convection-dominated block (the velocity of Navier-Stokes) the smoother
  must be a multiplicative Schwarz, and the cycle is judged as a
  preconditioner, not as an iteration. Measured on the lid-driven cavity, Q2,
  velocity block, Galerkin coarse levels down to 4x4: as a stationary
  iteration the cycle diverges from Re = 400 on (factors 17 and 5 800 per
  cycle at Re = 400 and 1 000, 64x64, Schwarz; 791 and 1e12 with damped
  Jacobi), yet as the preconditioner of a GMRES on that block it takes
  3 / 11 / 30 iterations at Re = 100 / 400 / 1 000, the same at 32x32 and
  64x64 (a few outlying eigenvalues the Krylov method removes). Damped Jacobi
  does not recover (300+ iterations from Re = 400).
- Refuted and removed: rediscretising the coarse levels with an artificial
  viscosity `delta h |u|` (16 / 25-32 iterations at Re = 400 / 1 000, and 8-9
  instead of 3 at Re = 100).

### `BlockSchurPreconditioner.build`
- State-dependent inverses are relinearised inside the solver's trace, which
  is what "recomputed at every Newton step" means for a step in a `lax.scan`;
  constant ones are the objects built at construction.
- The couplings come from element matrices assembled here, not from the
  operator the solver hands over, although it is the same mathematics.
  Measured on the current hole (Q2, 27 364 DOFs, 9 BiCGSTAB iterations per
  step): the solver builds its preconditioner once, at the initial iterate
  under `stop_gradient`, while its Krylov operator is linearised inside the
  Newton body; two assemblies XLA cannot merge across the `stop_gradient`.
  Assembling here leaves one (CSE merges it with the body's at the first
  Newton step, where the points coincide): 375 to 236 ms/step. With the blocks
  in hand each visit reads one row (`block_row_apply`) instead of computing the
  whole product and discarding three quarters: 236 to 213 ms/step, the
  trajectories agreeing to 5e-12 over twenty steps.
- A scheme whose operator is pinned (`stored_blocks`, an iteration matrix kept
  across time steps) hands those blocks over and nothing is assembled.
- Exception: an operator that carries its blocks (`BlockMatvec`, a
  multi-space block linearisation) is read, not re-assembled. The solver hands
  its operator over only where it is linearised at this same point (a linear
  solve, a rebuilt Newton step, the adjoint), so the blocks are exactly these;
  tracing them again cost a third trace of the weak form (the first Stokes
  solve spent 1.5 s of 2.5 s tracing). `stop_gradient` is applied to the
  values only: it turns a numpy leaf into a traced array, and the numpy index
  arrays of a DG block's couplings are topology the smoothers read in numpy
  (traced, they sent the Schwarz smoother back to probing).
- A scheme without blocks (`linearization="jvp"`, a DG container) falls back
  to the solver's operator, or to `jvp_fn`.
- `wants_operator = True`: the solver's own linearised operator for the
  couplings (one trace of the residual, not two).

## Preconditioners (`preconditioners.py`)

- `build_data` returns `(factory, data, sizes)` instead of a closure, when it
  can (`None` is a legitimate answer: a preconditioner whose arrays live behind
  another object's protocol has nothing to hand over yet). A smoother built on
  it then carries its arrays as pytree children instead of capturing them,
  which lets a multigrid travel as a `jit` argument and its executable be
  reused across linearisation points. The factories are module-level and hold
  no array: built at setup, the same closure carried the inverted block into
  the graph as a constant, which kept a multigrid from being handed to a `jit`
  as an argument.

### `BlockJacobiPreconditioner`
- `uniform_mesh` is `None` by default (2026-11-30: decided from the scheme:
  replicate when no functional field or batch forbids it); `True` is a request
  that warns when overridden (functional field, batch, container); `False`
  forces per-cell. Before, the default `True` was silently overridden.
- Two strategies: replicate computes one block (central cell) and
  replicates it, exact on a uniform Cartesian mesh; `uniform_mesh=False` uses
  `lax.map` over every cell, O(1) memory. `linear_pde=True`: the diagonal
  block does not depend on the DOFs and is evaluated at zero, which removes
  the dependence on `dofsl` and shrinks the compiled XLA graph.
- A scheme that linearises in blocks is not probed (same rule as
  `coloured_jacobi`): a DG Jacobian's diagonal blocks are the `cells` of
  `element_matrices_and_residual`, one exact block per cell, boundary faces
  included. The general path obtained each by `jacfwd` of the full residual
  restricted to one cell under `lax.map` (`O(cells x residual)`). Measured on
  DG-SIPG Q2 24x24 (576 cells, 5 184 DOFs): 1.6 to 1.8 s warm against 6.1 ms
  reading the blocks, inverted blocks equal to 6.8e-14. Blocks come, in order,
  from the caller (a multigrid level's `BlockMatvec` carries them), from
  `jvp_fn` when it is such an operator, or from one class-memoised jitted
  assembly. A CG-FEM block is a different object (its cells overlap) and is
  not read here.
- The replicated block (read from blocks) is an interior cell
  (`_central_cell`), so it carries no boundary flux, which the replication
  assumes.
- The probing path (`_build_uniform` / `_build_general`: `jacfwd` of the local
  terms, or of the full residual restricted to one cell) was removed on
  2026-11-18 (architecture audit, axis 8): with the probing disabled, 972
  tests of the preconditioners, smoothers, ROM and neural operators passed,
  only a container test that forces its own (kept) probing failed. Blocks are
  now read whatever the scheme's `linearization`; a scheme with no cell blocks
  is refused. Its history (the `n_cells // 2` boundary cell, the bound-method
  identity bug) is in the git history.
- On a block-structured container (2026-10-29): `_build_container`, one
  exact block per cell of every patch over the container's global DOF layout
  (`_container_cell_table`, the S6 `_patch_cell_dofs` stacked in patch order,
  narrower cells padded with the scratch slot and an identity block). The
  blocks are read from the container's `coo_from_blocks` (interface faces and
  glue included) when it has element matrices, else probed with `jvp_fn` on a
  distance-1 colouring of the cell graph (`schwarz.patches._cell_graph`, the
  traces as edges): a diagonal block needs only that a cell's face neighbours
  have other colours. `uniform_mesh` is ignored there. Before, both paths read
  `scheme.variables.mesh`, which a container does not have:
  `AttributeError: 'BlockStructuredDGscheme' object has no attribute 'mesh'`
  at multigrid construction (benchmark rows `mg-block` and `mg-blockgs` on the
  patched disks, on `develop` and `double_backend`). No `mesh` property was
  added to the container: it is not one mesh. Overlapping cells (a continuous
  container) raise. `BlockGaussSeidelSmoother`'s colour masks use the same
  table and graph. Measured, MG V(2,2)-preconditioned CG to 1e-8, Q1 SIPG,
  two patches against the same cells as one mesh: 12/12 (2 x 4 x 4 cells, 2
  levels), 13/14 (3 levels), 13/14 and 15/16 (2 x 8 x 8), 16/15 and 17/19
  (2 x 16 x 16). Blocks equal the dense diagonal inverses to 1e-16 on both
  paths (`test_block_jacobi_container.py`).
- `A_inv` is cached per `(n_cells, n_basis, out_dim, cell_rep)` to avoid
  recompiling the `jacfwd` at every `build()`. Only a concrete block is cached:
  built inside a trace it is a tracer of that trace, and storing it leaks it
  into the next call, which JAX rejects. Inside a jit the block is rebuilt per
  trace (once per compilation, not per solve).

### `MultiSpaceBlockJacobiPreconditioner`
- Field split: for each equation k (on space `s = equation_spaces[k]`), the
  cell block `d res_k[cell] / d dofs_s[cell]` (volume + adjacent SIPG faces).
  Cross-space blocks are ignored, which is the definition of a field split:
  the preconditioning degrades under strong cross coupling but remains the
  right starting point. `equation_spaces` must be the identity, which aligns
  the rows of equation k with the columns of space k.
- `uniform_mesh=True` (one interior block inverted and replicated) is valid
  only for a translation-invariant local basis (cell-centred Taylor, local
  Legendre) on a uniform Cartesian mesh with identity mapping.
  `uniform_mesh=False` (one block per cell, boundary SIPG penalty included,
  `lax.map`) is required for a basis of global modes restricted to cells
  (tensor Fourier): the block varies between cells, and the replicated block
  becomes nearly singular where the modes vanish (near the boundary), making
  the Krylov diverge (verified). `linear_pde=True` evaluates at zero DOFs,
  consistent with the cache.
- Zero dummy boundary conditions: the derivative of the boundary flux with
  respect to the DOFs (the only thing that enters the block) does not depend
  on the Dirichlet value (the flux is affine, the condition enters the
  right-hand side only).

### Randomized Nyström and Chebyshev polynomial
- `RandomizedNystromPreconditioner` (Frangella et al., "Randomized Nyström
  Preconditioner", 2023): rank-k approximation of `J` from k JVPs, inverted by
  Woodbury, O(nk) memory. Assumes `J` SPD (elliptic SIPG). Efficient for fast
  spectral decay (RBF kernels, covariance matrices, low effective rank
  operators). For the DG Laplacian on a uniform mesh the spectrum is
  polynomial (`λ_k ~ k/n`) and the effective rank O(n): block Jacobi is
  better. `mu` must be of the order of the (k+1)-th eigenvalue of `J`; too
  small amplifies the uncovered modes by `1/mu`.
- `ChebyshevPreconditioner`: `degree` Richardson iterations with optimal steps
  (Chebyshev roots on `[lam_min, lam_max]`), A SPD with spectrum in that
  interval. Cost per application: `degree` JVPs, no dense storage.

### `BlockGaussSeidelPreconditioner`
- A real cell-block Gauss-Seidel since 2026-11-01 (user decision). It was
  damped block Jacobi sweeps `x <- x + omega A_kk^-1 (v - J x)` (`omega = 0.5`
  for positive definiteness: undamped, `2 M^-1 - M^-1 J M^-1` needs the
  spectrum of `M^-1 J` in (0, 2), which SIPG's face terms violate), and its
  `build_data`, the one a smoother reads, returned the block diagonal alone:
  `PreconditionerSmoother(BlockGaussSeidelPreconditioner())` was a block
  Jacobi with no sweep (V(2,2) MG-CG on SIPG Q1: 13 iterations at 8 x 4
  cells, 18 at 16 x 8, the same as `BlockJacobiSmoother(omega=1)`).
- `build_data` now wraps the block-Jacobi data (guards included) with the
  cell colour masks of `BlockGaussSeidelSmoother`; its action is the
  block-diagonal inverse when called and carries `sweep(u, b, nu, residual,
  omega, reverse)`, the colour-by-colour iteration
  (`block_gauss_seidel_sweeps`, shared with the smoother). `PreconditionerSmoother`
  runs `sweep` in `smooth` (forward) and in `post_smooth` (colours in reverse,
  the adjoint, so the V-cycle is symmetric); a preconditioner that declares
  `sweeps = True` is not fused by `smooth_and_residual`
  (`AbstractSmoother._fuses_residual`).
- As a preconditioner, `build` gives `n_sweeps` times (forward sweep, backward
  sweep) from zero: symmetric positive definite (the pair `S_b S_f` is
  self-adjoint in the `A` inner product), so CG-safe at `omega = 1`; the
  defaults are now `n_sweeps = 1`, `omega = 1`. Cost per application:
  `2 n_sweeps * n_colours` JVPs (4 on a Cartesian mesh), against `n_sweeps`
  before. Without `jvp_fn` it falls back to the block diagonal.
- Measured (2026-11-01, `test_block_gauss_seidel_preconditioner.py`, SIPG Q1
  Laplacian, `uniform_mesh=False`, tolerance 1e-8):

  | | 8 x 4 cells | 16 x 8 cells |
  |---|---|---|
  | CG + block Jacobi | 31 | 77 |
  | CG + old multi-sweep (2 sweeps, 0.5) | 23 | 49 |
  | CG + new symmetric GS (1 pair, 1.0) | 20 | 40 |
  | CG + new symmetric GS (2 pairs, 0.5) | 19 | 38 |
  | MG-CG V(2,2), `PreconditionerSmoother(block Jacobi)`, omega 1 / 0.8 | 13 / 12 | 18 / 16 |
  | MG-CG V(2,2), `PreconditionerSmoother(GS)`, before | 13 | 18 |
  | MG-CG V(2,2), `PreconditionerSmoother(GS)`, now | 10 | 14 |
  | MG-CG V(2,2), `BlockGaussSeidelSmoother` | 10 | 14 |

  The adapter now reproduces the colour smoother (same counts); the 2- and
  3-level hierarchies are those of the table below.
- `_build_fn` returns `(factory, data, sizes)` rather than a closure (so a
  smoother built on it carries its arrays as children); `build` recomposes the
  action.
- `build` goes through `build_data` (2026-10-31, user decision), as block
  Jacobi: it called `_build_fn` directly, so it never read the blocks off a
  block linearisation, and `uniform_mesh=True` replicated one cell's block
  on a functional-field coefficient (no guard). Test in
  `test_per_solve_compliance.py`.

### Point Jacobi by colouring (`coloured_jacobi`, `ColouredJacobi`)
- Promoted from the geometry bench
  (`benchmarks/benchmarks_jax/geometries_2d`), where it was written and
  measured. It is here because the multigrid smoothers need a diagonal that
  exists in CG-FEM as well as in DG: the block preconditioners above assume
  DG's private per-cell blocks, and a CG-FEM cell shares its nodes
  (`_cell_dofs` is the one place the two methods differ).
  `_space_cell_dofs` works from a space because a multi-space scheme has no
  singular `variables`.
- Probing `J` with the indicator of one colour returns, at each DOF of that
  colour, exactly its diagonal entry (same-coloured DOFs are not coupled). The
  exact diagonal costs one matvec per colour, a number set by the stencil (18
  to 36 on the six benchmark geometries), not by the mesh size.
- Probed at the point given: zero is neutral only for a linear problem. On a
  nonlinear one the diagonal depends on the iterate, and a smoother sweeping
  `J(u_k)` with `D(0)^-1` does not smooth: measured on
  `-div((1+10u^2) grad u)`, the mismatch makes the Krylov plateau where it
  converges in 59 iterations when both are taken at the same point. The
  docstring already promised "per linearisation point" while the code froze
  zero.
- `matvec` matters as soon as the cycle does not apply the scheme's operator:
  a Galerkin coarse level sweeps `P^T A_h P`, and a smoother that probes the
  scheme has the diagonal of one operator and the sweeps of another, which
  does not smooth (RT_0 32x32, three levels: the cycle amplified by 2.8e+06).
  The colouring stays taken on the scheme: it is topological, and the Galerkin
  operator does not couple further than the one it comes from.
- A scheme that linearises in blocks is not probed: its blocks are assembled
  (by the class-memoised jitted function a hierarchy's levels use, so the
  executable is shared) and the diagonal read off them. The probing compiled a
  second program of the whole residual (`vmap` of the JVP over 18 to 36
  colours; for a container a `jax.jvp` through the entire assembly): 2.9 s at
  46 080 DOFs on the 5-patch disk against 0.17 s of colouring, for a diagonal
  the blocks already contain. An operator that carries its blocks
  (`BlockMatvec`) hands its diagonal over (entries with `row == col`, summed):
  no probe, no colouring, nothing to compile.
- The colouring is still computed eagerly in that case and memoised on the
  mesh: a multigrid rebuilt inside a jitted Newton step
  (`newton_krylov_relinearised`) gets no triplets there (a traced connectivity
  has no numpy pattern) and falls back on probing, which needs the colours and
  can only find them in this cache (it cannot colour a tracer). Warming it here
  kept that path alive once the eager setup stopped probing. The blocks and
  residual assembled here are handed to a solve at `point`
  (`ColouredJacobi.finest_linearisation`, same contract as
  `MG.finest_linearisation`, for `LinearKrylov(operator_source=
  "preconditioner")`), so it assembles nothing the setup already did.
- One vmapped call for the probes: an unjitted operator per colour would
  re-trace the whole residual per colour.
- Two probing routes, unequal for the cache. Without `matvec`,
  `_probed_columns` (named, module level) is keyed on `(jvp_fn, structure,
  shapes)`, so two identical levels or two successive hierarchies on the same
  geometry reuse the executable. With a `matvec` (the Galerkin operator of an
  intermediate level) it is a closure, a new function at each call, and the
  cache cannot hit: the probing recompiles fully (0.94 s CG-FEM, 1.76 s DG) at
  each multigrid build. Lifting it requires taking the closure out of the key,
  i.e. passing the level as an argument.
- `_probed_columns` is a named module-level function, not a `jax.jit` around a
  fresh `lambda` (as it was). Measured on a five-patch container, two levels:
  the cache could never hit (a rebuilt `lambda` is a different function for
  JAX, so two levels of identical shapes, or two successive hierarchies,
  recompiled the probing each time; the top item of the multigrid, 0.96 s
  CG-FEM and 1.78 s DG for two compilations), and the profile could not name
  it (`jax_log_compiles` showed `jit(<lambda>)`, so one could not tell two
  levels, legitimate, from two cache misses, a defect). `jvp_fn` is static: it
  comes from `_make_jvp_base_fn()`, memoised per class, so its identity is
  stable and hashable.
- `ColouredJacobi`'s diagonal is built outside any `jax.jit` and arrives as a
  plain array. Building it inside (where a solver's `_precond` hook naturally
  calls it) had two costs: the `(n_colours, n_dofs)` probe matrix becomes a
  constant of the solve's graph and XLA constant-folds the gather that reads
  it (36 colours, 50 000 DOFs: 1.8 M entries folded, "Constant folding an
  instruction is taking > 1s"; the compile column doubled, 4.7 s to 9.6 s on
  the patched disk); and `self.inverse` would be cached as a tracer of that
  trace, which JAX forbids reusing (it survived only because the runner is
  memoised and never re-entered the build).

- Colours on demand (2026-11-02). When the diagonal is read off the level's
  blocks, the colouring is only the fallback of `on_scheme` for an operator
  that cannot hand its diagonal over; it is now computed on first read of
  `ColouredJacobi.colours` (a zero-argument callable kept until then,
  resolved under `ensure_compile_time_eval`). The greedy colouring of a
  CG-FEM level is host work, 1.28 s for the three smoothed levels of the
  5-patch disk at 105 125 Q2 DOFs (mg-jacobi): with it on demand that case's
  set-up is back to the 2026-09-22 figure (4.7 s, no compilation cache).

### The diagonal of each solve (`SolveColouredJacobi`, `coloured_jacobi(per_solve=True)`, 2026-10-29)
- For a batch of parametric solves (`Galerkin.solve_pure_batch`, the ROM
  snapshots): `build` receives the traced scheme of each parameter and the
  solver's own operator (`wants_operator`), so each solve gets its own
  diagonal. Read off the operator's blocks when it is a `BlockMatvec`
  (`inverse_diagonal`, the FEM schemes linearise in blocks): nothing probed;
  otherwise probed with the JVP, one colour per `scan` step from the colours
  computed once at setup (never the `(n_colours, n_dofs)` constant of the
  `ColouredJacobi` trap above).
- Correction (2026-10-31): until then `BlockMatvec.inverse_diagonal`
  returned None whenever the blocks were traced, i.e. in every solve, so the
  sentence above was not true: the per-solve diagonal was always probed.
  It now reads the traced blocks (`diagonal_from_blocks`, CG-FEM; else the
  triplets when their pattern is concrete). A block-structured container,
  whose triplets need concrete glue, is still probed.
- `ColouredJacobi.on_scheme` without colours probed with ONE colour (the
  all-ones vector): row sums of `J`, not its diagonal. That was every
  container (`coloured_jacobi` kept colours only for a scheme with
  `variables.mesh`). The container's colouring is now kept
  (`cached_colours` handles containers), and a template built without
  colours probes each DOF on its own, the only colouring valid without the
  pattern. Test: `test_coloured_jacobi_container.py` (container diagonal
  under jit and under vmap equals the dense one, vmap equals loop).
- Measured on the ROM thermal block (Q2 20x20, nine conductivities in
  [0.1, 10]): CG 669 iterations on average with the diagonal of one scheme,
  239 with each scheme's; a batch of 20 solves 0.22 s to 0.07 s. The first
  call compiles about 1.2 s more. No gain when the parameter scales the
  diagonal uniformly (elasticity in E, a small reaction).

### A preconditioner per equation (`per_solve`, `PerSolve`, `on_scheme`, 2026-10-29)
- User goal: in a batch of parametric solves (`solve_pure_batch`, the ROM
  FOM), every member is preconditioned by the preconditioner of ITS scheme,
  set up inside the batched program; one generic mechanism, no flag per
  preconditioner (CLAUDE.md "Solveurs : tout se batche").
- The protocol is one method, `AbstractPreconditioner.on_scheme(scheme,
  dofsl, operator, jvp_fn)`: the traceable setup on the solved scheme,
  reusing from `self` what does not depend on its values (colourings,
  hierarchy, transfers, sizes). `per_solve(pc)` wraps `pc` in `PerSolve`,
  whose `build` (called by the Krylov strategies in each solve with the
  traced scheme and the solver's operator) calls `on_scheme` then `build`.
  `PerSolve` is a pytree whose template is a child: the multigrid's arrays
  are arguments of the solve, so new parameter values recompile nothing
  (tested: 0 compilations).
- Who implements what. Natively per solve (`sets_up_on_solved_scheme`,
  `per_solve` returns them unchanged): block Jacobi (DG, multi-space),
  Chebyshev and Nystrom polynomials, `SolveColouredJacobi`, the block Schur
  sweep (it relinearises its inverses on the solved blocks). With an
  `on_scheme`: `MG` (`relinearise` on the solver's blocks, `scheme=` the
  solved one for the finest level, `coarse_model=` it for the rediscretised
  levels), `ColouredJacobi`, `ColouredGaussSeidel` (the solved diagonal,
  read off the blocks or probed by colours in a `scan`,
  `solved_inverse_diagonal`). Refused loudly: anything else (`TypeError`), a
  FAS cycle (a nonlinear solver: `FASSolver`), a cycle on its own operator
  without `operator_of`, a block Schur with a frozen inverse that cannot be
  rebuilt (`per_solve_refusal`; see "Batch compliance of the remaining
  pieces" below for what is rebuilt since).
- Rediscretised coarse levels follow the solved parameters through
  `transfer.hierarchy.with_model_of`: the coarse scheme keeps its space and
  tables and takes the solved scheme's `pde`. Checked: same weak forms and
  boundary keys, no stored operator, no container-owned model; otherwise
  Galerkin coarse levels are the answer. Measured equal to the multigrid
  built on that parameter's own schemes (`test_per_solve_preconditioners`).
- `MG(..., setup=False)`: the template is never applied, so its smoother
  states and coarse factors are not built (0.54 s of 1.3 s on the ROM thermal
  block); applying it raises.
- Traps met on the way, fixed: `ChebyshevSmoother._estimate_lambda_max` ran
  `float()` on the power iteration (`ConcretizationTypeError` in a traced
  setup) and its bounds were Python floats in the state's `aux_data`, so
  every relinearised cycle was a new program: now an array (child), the
  power iteration inline when traced. `BlockJacobiPreconditioner` and
  `MultiSpaceBlockJacobiPreconditioner` keep a block cache keyed on SIZES:
  a block built eagerly on a reference scheme was reused for every solved
  scheme, and the multi-space one cached a TRACED block (a leak into the
  next trace). The caches are bypassed when the scheme or the point is
  traced.
- Measured at test size (8x8, three parameters with contrasts up to 1e4):
  CG iterations per member equal to the multigrid built on each parameter
  alone (Q1 Galerkin 5/6/6, Q1 rediscretised 5/6/7, Q2 6/10/10); the
  multigrid of the first parameter 5/136/351 and 6/800/800 (its Chebyshev
  bounds are another operator's: the reference cycle is no longer a
  convergent preconditioner); a ParametricField conductivity 5/7/7 against
  5/800/89; DG advection-diffusion (kappa 1, 0.01, 0.1) BiCGStab 7/8/8
  against 7/51/22 and 52/47/50 without; Stokes (nu 1, 0.01, 30) MINRES
  52/49/53 against 52/73/75 with the blocks of nu = 1. Example sizes and
  times: rom/NOTES.md.

### Batch compliance of the remaining pieces (2026-10-29)
- User request: every solver and preconditioner batches (CLAUDE.md,
  "tout se batche"); what `per_solve` refused or got silently wrong is now
  rebuilt per member or refused loudly. Tests:
  `test_per_solve_compliance.py` (vmap equal to the loop, 0 compilations
  for new values, iterations against the preconditioner of the first
  member).
- FAS: a FAS cycle is a nonlinear solver, so it batches as one:
  `FASSolver(MG(..., fas=True, setup=False))` is an
  `AbstractNonlinearSolver` whose `forward` sets the cycle up on the solved
  scheme (`MG.on_scheme`: finest level the solved scheme, rediscretised
  levels its model, smoother states redone) and cycles in a `while_loop`.
  Its field is named `preconditioner` so that the solve layer hands the
  template to the compiled solve as an argument (no recompilation).
  Adjoint: unpreconditioned GMRES on `J^T`. `per_solve(fas_mg)` refuses
  (`MG.per_solve_refusal`). Measured (Q1 6x6, two levels, (a, s) of `(1 + a
  u^2)`, `s sin sin`): 8/8/8 cycles, equal to each member's FAS alone, equal
  to Newton. A FAS frozen on one member would solve THAT member's problem
  (its finest residual): that was a wrong solution, not a slow one.
  `(a, s) = (10, 50)` diverges from zero alone as in the batch.
- A cycle on its own operator (CSL): `MG(..., own_operator=True,
  operator_of=f)`, `f: solved scheme -> the scheme the cycle runs on`;
  `on_scheme` sets the cycle up on `f(scheme)`. `shifted_laplacian_
  preconditioner` passes `WithShift(shift)` (the solved Helmholtz form with
  `kappa_im = shift`). Measured (Q1 16x16, k = 8, a lens of contrast -0.5 to
  3): BiCGStab 8/8/8 against 8/13/8 with the cycle of the first medium.
- Frozen block inverses: `AbstractBlockInverse.follows_solved_scheme`
  (its `relinearised` rebuilds it from the solved scheme or blocks),
  `parameter_free` (declared independent of the batch's parameters),
  `batch_refusal()` and `per_solve()`. `ChebyshevInverse`, `DenseInverse`,
  `CellBlockInverse` take `scheme_of` (solved scheme -> the block's scheme,
  rebuilt in each solve; Chebyshev bounds are now arrays, computed traced);
  `CellBlockInverse.mass_of` is parameter free; a frozen component
  (`MultigridInverse.frozen_component`) is turned by `per_solve` into a
  cycle on the solved block (`assemble_blocks`: its element matrices are
  assembled when the solver hands none). A `ScaledInverse` whose factor is
  read off the scheme declares the dependence (the Stokes `nu M_p^-1`).
  Anything else is refused by `per_solve` (`BlockSchurPreconditioner.
  per_solve_refusal`) and by `build` inside a batch whose blocks vary.
  Measured: `DenseInverse(scheme_of=identity)` 1/1/1 CG against 1/59/27
  frozen; Stokes MINRES Chebyshev on `M_p / nu` 52/49/53, equal to `nu
  M_p^-1` (Jacobi-Chebyshev is scale invariant) and to the rebuilt frozen
  component, against 52/74/75 with the blocks of nu = 1.
- A frozen multigrid or Schwarz in a batch: `refuse_frozen_in_batch` (cheap,
  structural): the operator's blocks are batched (`scimba.is_batched`: a
  vmap tracer of more than one member) and the preconditioner's leaves are
  not, so it was set up once on another operator. `MG(...,
  shared_in_batch=True)` and `Schwarz.freeze(..., shared_in_batch=True)`
  declare a deliberate reference. Only an operator carrying blocks is
  checked (a JVP says nothing), and a grouped batch (one preconditioner per
  group, batched itself) passes. Measured on the ParametricField thermal
  block: CG 5/7/7 per member against 5/800/89 shared.
- Uniform block Jacobi: `uniform_mesh=True` replicated the centre cell's
  block, exact only for coefficients constant in space. Now one block per
  cell when the model holds a functional field (`has_functional_field`,
  structural: `ParametricField`, `AbstractFunctionalField`), and, with
  assembled cell blocks (DG `linearization="blocks"`), inside a batch
  (only the inversions are added). A plain callable that varies in space
  stays the caller's promise. Measured (DG 8x8, ParametricField bump of
  amplitude 0/50/5): BiCGStab 48/48/50 against 48/263/84 replicated (52/190/79
  without preconditioner); jvp linearisation 48/48/50 against 55/205/110.
- Schwarz: `Schwarz.build` already set the patches up on the solved
  operator, traced (vmap equal to the loop, 0 compilations): RAS, the
  multiplicative sweep on vertex stars, ORAS, with geometric, GDSW and GenEO
  coarse spaces. It now says so (`sets_up_on_solved_scheme`, `per_solve`
  returns it); with a fixed `model` it refuses (`per_solve_refusal`, and
  inside a batch whose blocks vary). Measured (Q1 16x16, 4x4 subdomains,
  ParametricField): RAS 8/10/9 against 8/138/59 frozen on the first member,
  RAS + GDSW 6/6/6 against 6/800/192, RAS + GenEO 5/6/6 against 5/800/264.
  H_k-GenEO's `left`/`right` forms are fixed schemes: its `Z` does not follow
  the batch (E = Z^T A Z does); documented, not refused (a coarse basis of
  another medium is still a valid coarse space).

### Colourings (`greedy_colours`, `cached_colours`, `multi_space_colours`)
- `cached_colours` (the coloured Jacobi's) colours a scheme declaring
  `JACOBIAN_COUPLES_FACES = False` (CG-FEM) on "share a cell" only, from the
  pattern of `C^T C`, and the others (DG, phi-FEM, anything undeclared, a
  container with interface traces) on `coupling_edges` as before. A valid
  colouring probes the same diagonal bit for bit, so only cost changes: the
  face pairs of a 3D Q2 vector space were 7 GB and 6 s of a coloured-Jacobi
  setup that did not even probe (galerkin/fem NOTES, "3D saddle points").
  Gauss-Seidel and Schwarz order their sweeps by `coupling_edges` and are not
  touched.
- Greedy over a CSR: the graph has tens of millions of entries at 50 000 DOFs
  and a Python adjacency list of sets would cost more than the solve. The CSR
  is built through scipy with duplicates merged: a stable `argsort` of the edge
  list was 1.9 s of the 2.8 s on a 100 000-dof B-spline square (23.6 M edges,
  81 pairs per cell), 0.67 s now, and the greedy loop reads 4.4 M neighbours
  instead of 47 M. The colours are the same (they depend on each DOF's set of
  neighbours, not their order).
- `coupling_edges`: same cell (always coupled), face-adjacent cells (interior
  flux for DG, shared nodes for CG-FEM, already covered by the cell), and
  either side of a patch interface (the only coupling that crosses a block of
  the container's DOF vector). Patches map through a translation table, not an
  offset: weakly glued patches follow each other in the vector (`arange +
  offset`), but C0 containers share DOFs, two patches naming the same index.
- `cached_colours`: the colouring is topological (what the Jacobian can
  couple: same cell, adjacent cells, across a patch interface; neither basis,
  learned weights nor linearisation point), so it is memoised. It used to be
  redone at every preconditioner construction, i.e. at every step of
  `newton_krylov_relinearised`, seven times on the documented trajectory, for
  an unchanged graph. The key holds the mesh, which became possible only once
  `Mesh` got value equality: before, a cache on the mesh missed silently
  (reading "memoised" while paying full price).
- No safe key for a multi-space scheme (its spaces may carry different meshes,
  and an approximate key would confuse two problems), nor for a container (no
  single mesh, and it exposes none): computed without memoising rather than
  inventing a key that would confuse two geometries. Measured by forgetting it:
  three multi-patch tests failed with `'BlockStructuredFEscheme' object has no
  attribute 'mesh'`.
- `multi_space_colours` is disjoint between spaces: two DOFs of different
  spaces never share a colour. Probing by colour assumes same-coloured DOFs
  are not coupled; the cross coupling of a multi-space scheme goes through
  evaluating one space at a quadrature point of another space's cell, whose
  graph nobody can enumerate cheaply (on different meshes any cell may touch
  any other). Disjoint colours make the guarantee independent of how spaces
  couple. Cost: the sum of the colour counts instead of the maximum, about a
  factor `n_spaces` on the smoother setup (one matvec pass per colour), the
  price of a guarantee that cannot be wrong. When all spaces share the same
  mesh the cross graph is enumerable (cell K against cell K) and the
  optimisation becomes easy: the place to come back to if the setup weighs.

### `ColouredGaussSeidel`
- One sweep visits the colours in turn; DOFs of one colour are not coupled,
  so they update together, and each colour sees the previous ones updated: a
  genuine multiplicative Gauss-Seidel.
- Symmetric by default, and it has to be: CG requires an SPD preconditioner;
  a forward-only sweep is not symmetric, and fed to CG it gives a method that
  does not converge to what it should while looking as though it might.
  Forward then backward is the textbook SGS splitting
  `M = (D+L) D^-1 (D+U)`, applied as `M^-1 = (D+U)^-1 D (D+L)^-1` (this line
  wrote `(D+L) D^-1 (D+U)^-1`, a mix of the two, until 2026-10-31).
- Expensive, structurally: matrix-free, a colour cannot be updated without a
  matvec, so one application costs `2 * n_colours - 1` matvecs against one
  for Jacobi, and the colour count is set by the stencil (18 to 36 on the
  benchmark geometries). Gauss-Seidel is cheap when the matrix is assembled and
  a row can be read; here it is not. That is why sweeping pays in a multigrid
  smoother and not in a Krylov preconditioner. Same setup as
  `coloured_jacobi` (one matvec per colour); the price differs per
  application.
- The sweep is a `scan` over the colour index, not an unrolled loop over
  stored masks: unrolled, the graph carries `2 * n_colours` copies of the
  residual (72 traces of a container's residual, far more to compile than the
  iterations save); and the mask is rebuilt from a `(n_dofs,)` colour array
  rather than gathered from a stored `(n_colours, n_dofs)` one (29 MB of graph
  constant at 100 000 DOFs, the `ColouredJacobi` trap). The first colour sees
  `x = 0` and `J 0 = 0`: written in closed form.
- Hashable by identity: the strategy holding it sits in the `nondiff_argnums`
  of a `custom_vjp`, which hashes it; arrays are not hashable, and two
  preconditioners built from the same scheme are two objects.

## Smoothers (`smoothers.py`)

- A smoother is its own abstraction rather than a reuse of
  `AbstractPreconditioner`: a preconditioner answers `v -> M^-1 v`, a smoother
  starts from an iterate and applies `nu` sweeps; and FAS needs nonlinear
  smoothers (sweeps on `F(u) = b` that never linearise), which no
  `v -> M^-1 v` signature can express. The operator is not duplicated: every
  linear smoother wraps a preconditioner from next door (`BlockJacobi`,
  `Chebyshev`, coloured point Jacobi).
- One signature, two regimes: `R` is `v -> J v` in a classical cycle and
  `u -> F(u)` under FAS; nothing else differs, since two smoother hierarchies
  would have meant two cycles.
- `matvec` and `residual_fn` arrive flat and already bound to their
  linearisation point. The framework has two JVP conventions in circulation
  (`(scheme, dofsl, v)` on the solver side, `(dofsl, v)` on the preconditioner
  side); a smoother that guessed would be a bug waiting for the first scheme
  that disagreed.
- What distinguishes two smoothers is `M^-1`, not the iteration around it, so
  the sweep is shared; a smoother whose sweep differs (multiplicative
  Gauss-Seidel over colours) overrides `smooth`.

### Pytree layout (`SmootherState`, module-level factories)
- `SmootherState` used to carry `apply` and `residual` as two callable fields.
  That made a multigrid impossible to hand to a `jit`: the states had to be
  captured, and capturing turned every array they close over into a
  compile-time constant (for a Schwarz smoother, an estimated 97 MB of dense
  inverses per level). Same pattern as `transfer.hierarchy.Level` now: the
  data is a child, and the action is rebuilt on demand by a module-level
  factory in the `aux_data` (`_scale_apply`, `_hiptmair_apply`,
  `_schwarz_apply`). A closure made from `self` inside a trace closes over
  tracers, which is wanted: the rule is "no closures made at setup out of
  concrete data", not "no closures".
- `make_apply=None` is the not-yet-converted path: `data` is the callable and
  stays in `aux_data`, capturing what it captured before.
  `PreconditionerSmoother` and `BlockGaussSeidelSmoother` are still there,
  their arrays living inside a preconditioner object with its own build
  protocol.
- `extra` holds what the smoother measured about this level (spectral
  bounds): the smoother is one object shared by every level, and caching it on
  `self` would apply the finest level's numbers to the coarsest.
- `sizes` holds the integer sizes (sizes, block counts), static: traced, an
  `n_dofs` breaks the `scatter` that uses it as its output shape. Same frontier
  as everywhere in the framework: floats in children, structural integers in
  `aux_data`. `with_extra` replaces the `NamedTuple._replace` the class used
  to inherit.
- The residual is no longer stored in the state: it was captured at setup from
  a concrete level, which is how the whole geometry of the level became
  constant. The cycle supplies it, taken from its hierarchy, so it is traced
  when the hierarchy crosses a `jit`.
- `AbstractSmoother` is a pytree with every field static: a relaxation weight
  is the most natural thing in this file to want to learn, and an object that
  is not a pytree cannot carry a dynamic leaf at all. A learned subclass
  declares its own dynamic `omega`, and should bound it: a bare learned scalar
  barely moves, a sigmoid-bounded one does.
- Value equality (`_identity_key`: type and static settings; what a level
  measured lives in its state). Without it a smoother in the `aux_data` of an
  `MG` compares by identity, two identically built cycles have different
  treedefs and no executable is ever shared. Measured: two `MG` built with the
  same arguments had different treedefs for this reason alone, which forbade
  refreshing a preconditioner without recompiling everything (exactly what a
  pytree preconditioner is meant to avoid). The rule already applied to
  `Mesh.ref_quad`, `MacroMesh`, `BlockStructuredMesh` and the fluxes.
  `SchwarzSmoother` adds its rule and coupling to the key: without them a line
  smoother and a face smoother compared equal (same type, same omega), so two
  multigrids differing only by their Schwarz blocks had the same treedef and
  could share an executable built for the other.
- `SchwarzSmoother.setup` builds the state with keyword arguments: the order
  used to be `(apply, residual, extra)` and is now `(data, make_apply,
  extra)`. Passed positionally, `matvec` landed in `make_apply` and
  `state.apply` returned `matvec(additive)`; the error spoke of `.reshape` on
  a function, three frames down.
- `residual` (the level's operator) and `r` (the residual vector) used to have
  the same name, before the operator stopped being stored in the state;
  confusing them gives a recursion or sweep that runs without raising
  (`ChebyshevSmoother._recursion`, `SchwarzSmoother._visits`).

### `share_trace` (`jax.checkpoint`)
- Used for what it caches, not what it recomputes: it traces its function once
  per abstract signature and every call site references that jaxpr instead of
  inlining a copy. A V-cycle calls the level's operator (a full residual, the
  most expensive thing traced) from pre- and post-smoothing. Measured on a
  3-level V(2,2), DG-SIPG Q2, 9 216 DOFs, one jitted cycle:

  | share_trace | compile | cycle    | result                  |
  |-------------|---------|----------|-------------------------|
  | False       | 2.49 s  | 10.90 ms | `||u|| = 647.4429683927` |
  | True        | 1.20 s  | 10.71 ms | `||u|| = 647.4429683927` |

  Half the compilation, same arithmetic to ten digits, no run-time cost. It is
  still a `jax.checkpoint`: differentiating through a cycle would recompute the
  residual in the backward pass. Nothing does today (the solve's gradient goes
  through `solve_with_implicit_diff`'s adjoint); this is the switch to turn off
  the day something does.

### `smooth_and_residual` (fused residual)
- The cycle smooths, then restricts `b - A u`. Asked separately, the residual
  is in the graph twice. Measured on a V(2,2): cycle compilation follows
  `(1 + 3 (L-1)) T`, `T` one trace of the residual, the 3 being pre-sweep, this
  residual, post-sweep; folding it into the sweep takes the 3 to a 2. The fused
  form runs `nu + 1` passes and neutralises the last update.
- A knob rather than a rule: the last pass still evaluates `M^-1 r` and
  throws it away, free for a diagonal and not for a block solve; an expensive
  `apply` should use `fuse_residual=False` and pay in compilation instead.
- A subclass that overrides `smooth` is not fused (the check is on the method,
  not a flag someone must remember): fusing a sweep this class did not write
  would silently smooth with the wrong iteration. Such a subclass writes its own
  fused version (`SchwarzSmoother`) or keeps two operators.

### `PreconditionerSmoother`
- The adapter that makes the block-Jacobi, block-Gauss-Seidel and Chebyshev
  preconditioners available to a cycle without new arithmetic. It converts:
  the cycle speaks flat vectors, the preconditioners expect `residual_fn(dofsl)`
  and `jvp_fn(dofsl, v)` in the scheme's own shape. Passing the flat versions
  does not raise: the block preconditioner reshapes whatever it gets, computes
  blocks from nonsense and gives a smoother that diverges (measured, a DG
  V-cycle at rate 512). So with a real scheme the shaped functions are rebuilt
  here.
- The blocks are read from `matvec` before the shaped operators replace it: a
  level linearising in blocks hands a `BlockMatvec`, whose blocks a block
  preconditioner reads instead of probing (only one that declares
  `reads_blocks` gets them; the wrapper takes any object).
- `build_data` first: when the preconditioner can return its data, the state
  carries it as children and the multigrid becomes passable as an argument;
  `None` keeps the closure as before. `getattr` rather than a direct call: the
  wrapper accepts any preconditioner, including one that does not inherit the
  base class (its test says so).

### `DampedJacobiSmoother`
- The exact diagonal by colouring (`coloured_jacobi`): a few matvecs whatever
  the mesh, in CG-FEM as in DG. One diagonal per level, built in
  `build_inverse` (called once per level, eagerly, outside any trace; see
  `ColouredJacobi` on what building it in a jit costs): the smoother is shared
  by the whole hierarchy, and the finest diagonal applied on a coarser level is
  a shape error at best and a wrong preconditioner at worst.
- `omega = 2/3` is the 1-D optimum: it damps the top third of the spectrum
  hardest, the part the coarse grid cannot see.
- `dofsl` matters as soon as the problem is nonlinear: smoothing `J(u_k)` with
  `D(0)^-1` makes the Krylov plateau. `matvec` is not always the scheme's
  operator: a Galerkin coarse level sweeps `P^T A_h P`, and probing the scheme
  would give the diagonal of one operator for the sweeps of another.

### `HiptmairSmoother` (H(div), H(curl))
- Without it a multigrid on RT or Nédélec does not converge, and it is not a
  matter of tuning. Point relaxation damps the modes the operator sees
  strongly; the H(div) operator does not see the kernel of the divergence,
  where it reduces to the mass term. Measured on `(u,v) + (div u, div v)` in
  RT_0 16x16, `omega` already below the stability bound: point smoothing alone
  contracts at 0.92 (a good smoother does 0.1 to 0.3), the coarse correction
  alone amplifies by 72.8, the full cycle by 13, while the transfer is exact to
  1e-15. The transfer is not what needs fixing. The remedy relaxes also in the
  potential space, where the kernel is an ordinary field a nodal Laplacian sees
  well, and comes back through the discrete gradient.
- The potential space is a factory, not an object, for the same reason as
  `DampedJacobiSmoother`'s diagonal.
- `omega`: `2/3` is the right default only for a Laplacian; the bound is
  `omega < 2 / lambda_max(D^-1 A)`, measured at 0.505 on H(div), and above it
  the smoother amplifies. `omega_aux` is relative because `smooth` multiplies
  the whole by `omega` (the auxiliary correction is `omega * omega_aux`);
  putting `self.omega` in the action too would apply it twice and damp by
  `omega^2`, which looks like a too-soft smoother and is only a factor too many.
- The form is additive: `M^-1` stays linear in `r` and independent of `A`, so
  `smooth` (which computes `b - A u` outside) can use it as is. A
  multiplicative form would need `A` inside the application.
- The diagonal of `G^T J G` is probed by colouring, not assembled: assembling
  would cost `n_nodes` matvecs, which a smoother setup cannot pay. The nodal
  graph is a superset of the auxiliary operator's (two nodes coupled by
  `G^T J G` share a cell or a face), and a colouring finer than necessary is
  safe (the converse would be wrong).

- Time-harmonic Maxwell (`MaxwellWeakForm(shift=...)`, Nedelec_1 with two
  fields Re/Im, PEC obstacle, impedance wall), on a nested GMSH hierarchy of
  the disk in the square. Two corrections were needed, each found by
  simulating the iteration matrices densely (two levels, 4 480 DOFs) after the
  cycle diverged by 1e3 per cycle:
  - The potential obeys the field's strong condition. The operator's
    constrained columns (PEC edges) are eliminated, so the gradient of a nodal
    function sitting on the wall is not curl-free as the operator sees it:
    `|A G| / |A|` was 0.75 (it is `O(k0^2 h^2)` for a true gradient), the
    auxiliary diagonal had both signs (-214 to +5 425) and Hiptmair amplified
    (rho(S) = 3.17). Columns of `G` touching a constrained row are dropped
    (`SparseIncidence.without_columns_touching`): `|A G| / |A|` = 0.019, the
    auxiliary diagonal is all negative (-k0^2 times a mass). The H(div) tests
    pass unchanged (why they converged without it is not measured).
  - The fields of a node are relaxed together (`node_block_inverse`, one
    `(n_fields, n_fields)` block per node, read off the same coloured probes,
    one field at a time). On the auxiliary space the impedance wall adds
    `i k0 Y (d_t phi, d_t psi)`, of order `k0 / h`, against a real diagonal of
    order `-k0^2`: with the real part alone, `D_a^-1 A_a` had imaginary parts
    up to 12.5 (the shift alone gives 0.5 times the real part); with the 2x2
    blocks, 0.15. The two-grid rate went from 79 to 0.74 (`omega = 0.35`,
    `omega_aux = 1`). On the field space the blocks change nothing at
    `k0 = pi`, but at `4 pi` (`k0 h = 2.5` on the fine level of two) the real
    diagonal `K_ii - k0^2 M_ii` crosses zero while the complex one keeps its
    shifted imaginary part: the scalar Jacobi multiplied the error by 1e12
    per cycle, the blocks give a contracting cycle (3 levels, shift 1).
- `omega`: `max |lambda(D^-1 A)|` = 5.7 on Nedelec_1 there, hence
  `omega < 0.35`.
- The colouring of the node blocks is on the cells only (two nodes of one cell
  never share a colour): a conforming operator couples nothing else, and
  `_space_edges` numbers flat DOFs (node times component), not nodes.
- Measured as a preconditioner of FGMRES on the unshifted problem (disk,
  3 levels, h 0.4 -> 0.1, 17 664 DOFs, Galerkin coarse levels, tol 1e-8):
  43 iterations at `k0 = pi` (shift 0.5), 51 at `2 pi`, 102 at `4 pi`
  (shift 0.5) and 133 (shift 1), about 2.5 s each against 2.8 s for the dense
  solve, and 1e-10 from it. The cycle alone does not contract at `4 pi` with
  shift 0.5 but preconditions better than shift 1, whose cycle contracts at
  0.5: closer to the true operator matters more than contracting. `jax`'s
  `gmres` reports no count; `fgmres` does.
- At the paper's frequency, `k0 = 10 pi` (4 levels, h 0.4 -> 0.05, so
  `k0 h` from 12.6 down to 1.6, 70 144 DOFs): 343 iterations, 7.6 s, with one
  shift of 0.5 on Galerkin coarse levels. A hierarchical shift (rediscretised
  coarse levels, larger shifts below) does worse: 568 iterations for
  (1, 1, 0.5, 0.5), 645 for (2, 1, 0.5, 0.5), coarse first. Not tried: a
  hierarchical shift with Galerkin levels, which would need the shift as a
  separate term of the blocks (Galerkin levels inherit the finest one's).
- ⚠ The measurements above ran on a domain whose outer "square" was a
  closed spline through its four corners (`macro_mesh_from_loops` smooths a
  point-cloud loop unless `smooth=False`). On the true square, with the
  paper's graded mesh (1/30 to 1/15), the examples measure: disk 204
  iterations (50 592 DOFs, 4 to 6 s), L-shape 253 iterations (90 688 DOFs,
  6.9 s).
- Higher orders, disk at `k0 = 10 pi` against Mie (exact data / paper's
  condition): Nedelec_1 204 iterations, 5.5e-2 / 6.3e-2; Nedelec_2 (113 520
  DOFs, `omega = 0.35`) 435 iterations, 18 s, 3.3e-3 / 3.2e-2; Nedelec_3
  (201 536 DOFs) not converged in 1 500 iterations (157 s), 1.9e-3 / 3.2e-2.
  With the paper's first-order absorbing condition the error stops at 3.2e-2
  from order 2 on: the truncation dominates. Point relaxation weakens with
  the order: two levels at `k0 = pi`, the cycle contracts at 0.44 (order 1),
  0.54 (order 2) and 0.74 (order 3, where `omega = 0.35` amplifies and 0.2 is
  the best of 0.35 / 0.2 / 0.1 / 0.05). The discretisation itself is fine at
  order 3 (dense, h = 0.4, `k0 = pi`: 2.0e-2, 2.8e-3, 8.3e-4 for orders 1, 2,
  3). A smoother for high order (cell or vertex patches) is not tried.
- 3D (structured hexahedra, 2026-10-12). Nothing in the smoother changed: the
  potential factory returns `Q_{k+1}` under Nedelec and `N_k` under RT (in 3D
  the kernel of the divergence is the image of the curl, and Hiptmair's
  auxiliary space for H(div) is H(curl)), and `local_discrete_gradient` gives
  grad or curl (`basis/derham.py`). The auxiliary operator `C^T A C` on `N_k`
  is singular (gradients); point relaxation on it is still well defined (the
  diagonal is positive) and the kernel component never reaches the field,
  since it is multiplied by `C`. Arnold-Falk-Winther vertex patches were not
  needed. `omega = 0.25`, `omega_aux = 1`, V(2,2), Galerkin coarse levels,
  `u.n = 0` / `n x u = 0` on the whole boundary:

  | space | 4^3 (2 lev.) | 8^3 (2 / 3) | 16^3 (2 / 3) | point Jacobi | PCG iters 8^3, 16^3 |
  |---|---|---|---|---|---|
  | RT_0 (`u - grad div u`) | 0.309 | 0.304 / 0.309 | 0.296 / 0.302 | 0.89 / 0.92 / 0.94 | 10-11, 11 |
  | Nedelec_0 (`curl curl u + u`) | 0.323 | 0.346 / 0.348 | 0.357 / 0.359 | 0.80 / 0.86 / 0.88 | 10-11, 9-10 |
  | RT_1 | 0.536 | 0.534 / 0.539 | | 0.94 / 0.95 | 17-18 |
  | Nedelec_1 | 0.524 | 0.533 / 0.541 | | 0.88 / 0.90 | 15-16 |

  Flat in the mesh size and in the number of levels; the order-1 rate is the
  2D trend (point relaxation weakens with the order). Setup of the smoother
  on a 13 000-DOF level: 1.4-2.3 s, of which the local discrete derivative is
  0.15-0.25 s (mostly its compilation); a cycle 0.03-0.07 s once compiled.
  One outlier not chased: Nedelec_0 at 4^3 on two levels takes 19 PCG
  iterations for a cycle rate of 0.32 (8 on three levels).
- Nitsche block container (`BlockStructuredFEscheme`, RT / Nedelec patches
  glued by an interior penalty on one trace, 2026-10-12). The field is broken
  across the interfaces, the potential is glued: `block_discrete_derivative`
  with the concatenated table as target (`concatenated_dof_table`) and the C0
  table of the potential. A glued potential's gradient (curl in 3D RT) has no
  jump in the penalised trace, so it is the kernel the operator leaves alone;
  a broken potential (each patch its own, tried by swapping the source table)
  also spans it but adds stiff jump modes: 3D N_0 0.774 against 0.645.
  The face terms couple cells of two patches, which the cell colouring of
  `node_block_inverse` does not see: the auxiliary probes are coloured on the
  graph of `G^T J G` itself (`_sandwich_colours`, from `G`'s pattern and
  `coupling_edges`), an exact superset by construction.
  Measured, V(2,2), `omega = 0.25`, `omega_aux = 1`, Galerkin coarse levels,
  rotated patches (2D 2x2 square, 3D 2x2x2 box), one -> two cells per patch,
  against the C0 container on the same cells:

  | space | Nitsche | C0 | point Jacobi |
  |---|---|---|---|
  | 2D RT_0 / N_0 | 0.298 | 0.314 | 0.89 |
  | 2D RT_1 / N_1 | 0.391 | 0.420 | 0.90 |
  | 3D RT_0 | 0.337 | 0.316 | 0.90 |
  | 3D RT_1 | 0.547 | 0.544 | 0.93 |
  | 3D N_0 | 0.645 | 0.326 | 0.80 |
  | 3D N_1 | 0.718 | 0.535 | 0.86 |

  Flat in h and levels (3D, 4 cells per patch, 2 / 3 levels: RT_0 0.317 /
  0.329, N_0 0.644 / 0.653). Open: the 3D Nedelec cycle contracts about half
  as fast as the C0 one, and worsens with the penalty (N_0, `sigma` 3 / 10 / 30: 0.47 / 0.65 / 0.74), and
  a smaller `omega` does not help (0.15: 0.70). The likely cause is the point
  relaxation of interface copies coupled by a penalty that dominates their
  diagonal (an inner-line edge has four copies); a block relaxation of each
  entity's copies is the next thing to try, not done.
- 3D unstructured hexahedra (2026-10-12): nothing changed, as expected. The
  turned box (every cell turned by a cube symmetry, nodes relabelled) refined
  by `unstructured_mesh_hierarchy`, Galerkin coarse levels, same settings:
  RT_0 0.305 (2^3 -> 4^3) / 0.310 (three levels, 8^3) / 0.302 (4^3 -> 16^3),
  N_0 0.322 / 0.337 / 0.361, RT_1 0.519, N_1 0.531; warped degree-2 cells
  0.348 (RT_0), 0.374 (N_0), 0.548 (RT_1), 0.561 (N_1). Point Jacobi 0.79 to
  0.95. `MeshHierarchy.children_of` gives the 8 children in the `4a + 2b + c`
  order (tested on the turned box against the parents' octants).
- C0 block containers (2026-10-12): the factory still takes a mesh and is
  called once per patch; the potential is glued like the field
  (`block_discrete_derivative`), the node blocks are coloured on the glued
  cells (`GluedSpace`), and the constrained columns are the container's
  `_boundary_node_indices`. Rotated 2x2x2 box: RT_0 0.309 (2 cells per patch,
  two levels; 4 per patch three levels 0.309; 8 per patch 0.304, 13 056
  DOFs, PCG 11), N_0 0.325 / 0.346 / 0.357 (PCG 20 on two levels, the outlier
  above, 10-11 otherwise), RT_1 0.540, N_1 0.525; warped patches 0.314 /
  0.350. 2D (3x2 quarter-turned square, 8 cells per patch, three levels,
  `omega = 0.25`): RT_0 0.412 against 0.422 on the single 24x16 mesh; O-grid
  disk 0.560. Setup of the smoother on 8 patches: 2.2-4.5 s (eight per-patch
  derivatives, compilation dominated).

### `ChebyshevSmoother`
- Damped Jacobi applies the same factor to every eigenvalue and is limited by
  the largest: where the spectrum is stretched (an interface penalty in
  `sigma/h`, a stretch that grows with refinement) the stable `omega` leaves
  almost no damping. A Chebyshev polynomial fitted to an interval damps the
  whole upper part whatever its extent: the smoother for Nitsche-glued
  containers and, presumably, SIPG.
- Bounds per level, at that level's setup, by a power iteration on `M^-1 A`,
  stored in the state. The upper bound is inflated by `safety` (a polynomial
  whose interval misses part of the spectrum amplifies it); the lower bound is
  a fraction of it (the smooth end is the coarse grid's job). `nu` is the
  degree: `nu` matvecs, as for `nu` Jacobi sweeps, spent on a better
  polynomial.
- A diagonal passed at construction is a single-level convenience (the
  caller's, not the level's). The probed path uses `matvec` and `dofsl`, as
  Jacobi does: without them it re-probed the scheme's JVP at zero, one more
  trace of the residual per level even when the operator carried its blocks,
  and a diagonal at the wrong point on a nonlinear problem.
- The spectral estimate is eager (it must return a number), so it uses the
  setup's concrete operator, the only place where it is still the right one.
  It is jitted with a `scan`: called plainly it traced the whole residual once
  per iteration, minutes of setup on a patch container for twenty matvecs.
  The jitted function is module level (`_power_norm_jit`) and takes the
  state and the operator as pytree arguments when they are pytrees of
  arrays (`SmootherState`, `BlockMatvec`): a fresh closure made their
  arrays constants of a new program at every set-up (1.6 s and 1.5 GB of
  resident memory per build on the 3D C^1 spline product level of 6336
  DOFs with its 4096 closure inverses; 0.3 s, then no compilation, now). A
  plain function as the operator keeps the closure.
- Fused residual is off by default here. The recursion carries the residual,
  so on paper fusing is free; measured, it is not. Square DG-SIPG Q2, 9 216
  DOFs, V(2,2), one jitted cycle:

  | smoother            | compile | cycle                    |
  |---------------------|---------|--------------------------|
  | Chebyshev, fused    | -24 %   | 15.0 ms                  |
  | Chebyshev, separate | ref.    | 9.5 ms (+58 % for fused) |
  | damped Jacobi, fused| -33 %   | 11.2 ms (+9 %)           |
  | Schwarz face, fused | -27 %   | 19.6 ms (+7 %)           |

  Same matvec count, half again the time: the extra pass keeps a four-array
  carry inside the loop where the separate residual is a plain matvec XLA can
  fuse with its surroundings. `fuse_residual=True` remains for runs where
  compilation dominates (on a small mesh, by a factor of a hundred).
- Nonlinear is refused: a polynomial in the operator needs an operator, which
  the FAS regime does not have.

### Symmetric V-cycle with multiplicative smoothers (2026-10-31)
- User decision. Block Gauss-Seidel by colours and the multiplicative
  Schwarz sweep ran the same colour order before and after the coarse
  correction: `M^-1` of the cycle was not symmetric (dense check: 0.72 and
  0.27 of `|M^-1|` off symmetry on a SIPG Laplacian), yet these notes
  report CG counts with them. `AbstractSmoother.post_smooth` (default:
  `smooth`, right for Jacobi, polynomial and additive smoothers) is what
  the cycle calls after the correction; `BlockGaussSeidelSmoother` sweeps
  the colours in reverse, `Schwarz(combine="multiplicative")` in reverse
  with the transposed local solves (`M^-T`, the adjoint). Test:
  `test_symmetric_vcycle.py`.
- Re-measured with the symmetric cycle: container block Gauss-Seidel
  MG-CG 10 / 10 (patches / one mesh; 10 / 11 before); multiplicative cell
  closures MG-CG, HB 3 levels 4, B-splines 2 / 3 levels 2 / 2 (unchanged,
  the table below); RT0 vertex stars, coupling colours, V(2, 2) rate 0.041
  / 0.042 (gamma 1 / 1e4) against 0.007 / 0.009 with the same-order
  post-sweep: the non-symmetric cycle contracts faster as a stationary
  iteration but is not a CG preconditioner. Counts elsewhere in these notes
  that used a multiplicative smoother inside CG predate the change and were
  not re-measured unless stated.

### `BlockGaussSeidelSmoother`
- Kanschat's conclusion for interior-penalty DG: inverting the cell matrices
  and sweeping (a cell sees its neighbours updated) are both necessary and
  neither sufficient. Block Jacobi has the first only: a rate flat in `h` but a
  poor constant.
- The sweep is by colour: cells of one colour share no face, so updates are
  independent and vectorise; colours are visited in turn. A genuine
  multiplicative Gauss-Seidel; two matvecs per sweep on a Cartesian mesh (a
  checkerboard). Masks are stacked so the sweep is a scan: a Python loop puts
  one copy of the residual per colour in the graph (cheap here with two
  colours, the same fix as Schwarz's, where it is not cheap).
- `BlockGaussSeidelPreconditioner` was not one until 2026-11-01: its docstring
  said "damped Jacobi iterations" and its code applied the same block-diagonal
  operator to a global residual. It now sweeps by colours like this smoother
  (see its section above).
- For advection-dominated problems the ordering must follow the flow
  (downwind); a colouring is orderless and loses that robustness. This is the
  elliptic-limit smoother.
- The cell colouring is memoised on the geometry: topological, independent of
  the basis and the linearisation point. Rebuilt at each construction, it was
  redone seven times per relinearised Newton trajectory.

### `BlockJacobiSmoother`
- Stronger than the point smoother at the same cost per sweep, the natural DG
  default (a cell owns its DOFs). DG only, structurally: CG-FEM cell blocks
  overlap, and inverting them is additive Schwarz with overlap; use
  `DampedJacobiSmoother` there.
- `uniform_mesh=False` by default, unlike the wrapped preconditioner: boundary
  cells carry the Dirichlet flux terms and their blocks differ. Measured on
  Poisson SIPG: the replicated operator is 53 % away from the true
  block-diagonal inverse and the V-cycle diverges (rate 21); the general path
  reproduces it to 1.2e-16. A preconditioner may trade accuracy for speed; a
  smoother wrong at the boundary poisons the cycle.
- It needs damping: `omega = 1` gives 0.60 and gets worse with refinement,
  `omega = 0.8` gives 0.52 and stays flat.

### Schwarz block rules
- `face_patches` answers what every diagonal smoother failed at, one rule for
  both open questions: a block Jacobi stops at the cell, so whatever couples
  two cells (the SIPG `sigma/h` penalty, a container's Nitsche term) is left to
  the off-diagonal part the smoother never sees. A block cut around a face
  contains it. A patch interface is a face like any other (its two sides in two
  blocks of the DOF vector, `traces` naming the cells). Blocks overlap (a cell
  belongs to as many blocks as it has faces): Schwarz rather than a bigger
  block Jacobi.
- `interface_patches`: what survives a cycle on a Nitsche container is the
  interface mode (2.4e-2 there against 9.8e-3 elsewhere, with `b = 0`), so a
  dense block on every interior face buys accuracy where nothing was wrong.
  Measured on the two-patch square: face patches take 14 sweep colours in
  CG-FEM (shared nodes, far more overlap than in DG) and 402 s of cycles
  against 30 s for damped Jacobi, for a rate 70 times better: right diagnosis,
  wrong bill. Interface blocks only, every other DOF a singleton (its Jacobi
  entry): "damped Jacobi in the volume, exact across the interface", a handful
  of colours. On a mono-domain mesh it would degenerate to a point Jacobi
  silently, hence the error.
- `vanka_patches`: measured on Taylor-Hood 4x4, the Stokes pressure diagonal is
  exactly zero on its 25 DOFs (no `p q` term), so `coloured_jacobi` returns
  `inf` there: point Jacobi is not a smoother at all. The classical remedy:
  small indefinite but invertible blocks, a cell's velocities and pressure
  together (Vanka 1986), swept multiplicatively and, in FAS, on the nonlinear
  residual (the classical stationary Navier-Stokes multigrid smoother). No
  renumbering: interleaving the variables would make blocks contiguous but
  destroy the block-diagonal structure of `MultiSpaceTransfer` (contiguous
  per-space slices). It assumes the spaces share the mesh (Taylor-Hood, mixed
  Darcy); on two meshes, cell K of one space and cell K of another do not
  overlap, and a block missing a coupling smooths another operator silently,
  so it is refused.
- `vanka_star_patches` checks one refinement (`check_same_refinement`), not one
  mesh object: a scheme rebuilt from its pytree (a FAS cycle set up inside a
  solve) has one copy of the mesh per space.
- `vanka_star_patches` (vertex-star Vanka, Manservisi 2006; Adler et al.
  2016): around each node of the centre space (the pressure, last by
  convention), that node's unknown and every unknown of the other spaces in
  the cells sharing it. Stokes cavity, Q2/Q1, spectral radius of the two-grid
  cycle with an exact coarse solve (pressure mean projected out):

  | blocks                      | omega | nu | 16 -> 8 | 32 -> 16 |
  |-----------------------------|-------|----|---------|----------|
  | star, centre pressure only  | 0.7   | 2  | 0.224   | 0.225    |
  | star, centre pressure only  | 0.7   | 4  | 0.051   | 0.051    |
  | star, all its pressures     | 0.7   | 2  | 0.357   | 0.607    |
  | cell (`vanka_patches`)      | 0.7   | 2  | 1.02 at 8 -> 4 |   |

  Flat in h with one pressure per block, degrading with all the star's
  pressures (which looked better at 8 -> 4, 0.021, a mesh too coarse to tell);
  the slow mode of the wider block is a pressure mode on the boundary nodes,
  where the velocities are prescribed. The cell block suits a discontinuous
  pressure (Q2/P1disc, the DG pair), whose pressures a cell owns; on a
  continuous one it diverges. `omega = 1` amplifies (0.54 to 1.4): the overlap
  wants damping.
- `cell_patches`: five cells in the interior of a 2-D Cartesian mesh against
  two for `face_patches`. Stronger per sweep, dearer at setup (the dense
  inverse is cubic in the block size, more than twice as big): the one to
  reach for when face patches are not enough.
- `line_patches`: for an anisotropic operator. When the coupling is much
  stronger along one direction, a point or cell smoother damps the error across
  and leaves it along, and wider compact blocks do not help (the error is
  smooth over their extent). A block spanning the line of strong coupling
  contains it. The PML asked for it: its tensor is `diag(s2/s1, s1/s2)`, the
  coupling along a layer growing like `|sigma / k0|`, 22 at the lowest
  frequency of the camembert FWI, where cell-block Jacobi took 227 iterations
  and face / cell Schwarz did not converge in 600. With `SchwarzSmoother` the
  multiplicative sweep is alternating line relaxation: lines of one direction
  are disjoint (one colour), the two directions overlap (two colours). Measured
  there, one CSL solve at f = 0.5: 12 iterations in DG Q2, 7 in FEM Q2 (point
  Jacobi: no convergence in 600).

### `SchwarzSmoother`
- Moved (2026-10-23): it is now a configuration of `solvers/schwarz/Schwarz`
  (see solvers/schwarz/NOTES.md); the measurements below were taken on the
  old code and the tests that pin them pass unchanged on the new one.
- The smoother the two open questions of the plan converge on. On a patch
  container the experiment was unambiguous: with `b = 0` and twelve cycles the
  surviving error lives on the interface (2.4e-2 there against 9.8e-3
  elsewhere), because every smoother tried was diagonal or cell-diagonal and
  the coupling between the two sides is entirely off-diagonal. SIPG has the
  same `sigma/h` penalty and the same symptom. A block spanning a face contains
  the coupling.
- Local operators are extracted, not guessed from a stencil: the smoother sees
  only the level's `matvec` (works on any differentiable scheme) and the
  extraction is exact (a test checks against a dense assembly).
- Additive: one residual, every block applied, one matvec per sweep, needs
  damping since the overlap counts a shared DOF once per block. Multiplicative
  (default): colour by colour, one matvec per colour; Kanschat's conclusion for
  interior-penalty DG is that the sweep is not optional.
- Measured on Poisson SIPG, Q1, V(2,2):

  | levels | dofs | block Jacobi | block GS | Schwarz face | Schwarz cell |
  |--------|------|--------------|----------|--------------|--------------|
  | 2      | 256  | 0.524        | 0.354    | 0.116        | 0.027        |
  | 3      | 1024 | 0.530        | 0.381    | 0.122        | 0.040        |
  | matvecs/sweep | | 1          | 2        | 4            | 7            |
  | CG + MG, iterations | | 24   | 18       | 10           | 7            |

  The rate is flat in h and finally in the regime of a continuous Laplacian,
  which no cell-blocked smoother reached (Kanschat's remaining third, and the
  answer to the "blocks around a vertex" question the DG table left open). But
  the four smoothers land within a factor 1.4 in matvecs to 1e-10 (143 / 177 /
  171 / 178 as a standalone solver). Schwarz buys iterations, not matvecs: a
  third of the cycles, synchronisations and Krylov vectors. Worth having (what
  a coarse level too big to factorise, or a distributed run, is limited by),
  but not a threefold speed-up on one CPU; reporting it as one would cost a day
  to whoever measures next.
- The blocks are a rule, not a list: the smoother is shared by every level and
  index arrays belong to the level they were built on.
- Additive `omega`: a DOF sits in as many blocks as it has faces, so the sum
  overshoots by that factor. On face patches `omega = 1` diverges at rate 679
  and the window is narrow (0.64 / 0.43 / 0.61 at omega = 0.1 / 0.25 / 0.3),
  never better than the block Jacobi it costs the same as. The additive mode is
  for a parallel machine, not for a rate.
- `coupling` must not understate the coupling: a missing pair lets two coupled
  blocks be probed together, and the extracted block is wrong by the forgotten
  entry.
- `diagonal_damping`: two populations, two dampings; one knob for both was a
  measured bug. A real block is inverted exactly (wants `omega = 1`); a
  singleton is a Jacobi entry, and undamped Jacobi diverges on a Nitsche
  container (rate 8.06 at omega = 1, in the plan; 2026-10-12: that
  divergence came from the container's undeclared Dirichlet rows, 0.51 once
  they are declared, see `galerkin/fem/NOTES.md`; the numbers below predate
  it). With the interface-only
  rule, `omega = 1` gives 1.87 (divergent) and the compromise `omega = 2/3`
  gives 0.237, no better per matvec than plain Jacobi (0.467 at half the
  matvecs), the damping spoiling the exact blocks to save the diagonal ones.
- `nonlinear`: a block Newton-Gauss-Seidel with lagged local Jacobians (each
  block inverted from `J` at the level's linearisation point, which
  `MG.relinearise` moves to the restricted iterate every cycle). The
  multiplicative sweep recomputes the residual at every colour anyway; only
  which operator it evaluates changes. Exact local Newton solves would be the
  fully nonlinear variant; with the Jacobian refreshed every cycle the lagged
  one converges to the same fixed point.

### Schwarz setup cost
- The topology (which DOFs form a block, padding, colours) reads mesh and
  connectivity, concrete only eagerly: under `MG.relinearise` inside a compiled
  Newton step the scheme is a pytree of tracers. Computed once at the first
  eager setup (`_SCHWARZ_TOPOLOGY`), read back under the trace; only the block
  entries are probed again, tracers flowing through.
- The probing colouring is cached separately (`_SCHWARZ_PROBING`) and only on
  the probing path: as part of the topology it cost +0.2 s of setup on a
  CG-FEM level, paid by the COO path too.
- Two colourings (`_overlap_colours` for the sweep, `_probe_colours` for the
  extraction). Visiting several blocks in one step is additive within the step,
  exact as long as they share no DOF; probing several at once needs them
  uncoupled, which is stronger (otherwise one block's probe leaks into
  another's column and the extracted block is quietly wrong, in a way that still
  converges on a small problem). Measured on Poisson SIPG, face patches take
  10 uncoupled colours against 4 disjoint ones; the finer colouring smooths
  better (0.078 per V(2,2) against 0.116) but costs 2.5 times the matvecs per
  sweep, so per matvec it is worse (0.938 against 0.874): the cheap one is the
  default.
- `_probe_colours` expands the edge list block pair by block pair in chunks
  (at 50 000 DOFs `coupling_edges` has tens of millions of entries, and a DOF
  in four blocks turns each into sixteen pairs). Pairs are deduplicated as one
  encoded integer: `np.unique(pairs, axis=0)` lexsorts a structured view of
  sixteen million rows and took 8.6 s of the 16.9 s a Schwarz smoother spent
  setting up on a 36 864-DOF square.
- 2026-11-14: `probe_colours` reads the coupled patch pairs as the pattern of
  `P^T A P` (scipy, `P` the DOF-to-patch incidence) instead of expanding every
  edge into `K^2` pairs (`K` patches per DOF). Same pairs, so the colours are
  bit-identical (checked on curved p = 2, T-junction p = 3, O-grid p = 5).
  The expansion grows like `p^4` with spline AFW stars (a DOF lies in tens of
  B-spline supports): O-grid H(curl) p = 5, 1 464 DOFs, K = 30, set-up peak
  3.65 GB -> 0.63 GB, colouring 1.48 s -> 0.095 s. This was the "p = 5 stars
  exceed 4 GB" of the spline plan P3 (the dense star blocks themselves are
  below 0.2 GB padded).
- With COO triplets (`matvec.coo()`), each block's dense matrix is the sum of
  the triplets whose row and column fall in it: pure indexing, no probe, no
  colouring, nothing to compile. `_dense_blocks_from_coo` sums the triplets
  into unique sorted keys `row * n + col` once, then each block asks for its
  `width^2` pairs by `searchsorted` (linear in `n_blocks * width^2` and `nnz`).
  The first version expanded every triplet into every (row block, column block)
  pair: fine for disjoint DG cells, but a CG-FEM Q2 node sits in 4 to 9
  overlapping patches, the expansion was `nnz x 4 x 4` (150 M numpy entries at
  100 000 DOFs) and the setup cost 12 to 16 s where the probing it replaced
  cost 3.
- `_coo_lookup` is stored, not recomputed: it depends on the pattern and the
  blocks, never the values, and it was the whole Python cost of a Schwarz
  setup (0.95 s of the 1.3 s per rebuild of the Vanka-star FAS on the 64x64
  cavity, paid again at every Reynolds number of a continuation and at every
  trace). Price: `n_blocks * width^2` int32 + bool, ~55 MB for the 4 225 stars
  of that level. A hit is checked against the pattern itself (`keys`). Keyed by
  `id(idx)`, `idx` being the array cached in `_SCHWARZ_TOPOLOGY` (alive for the
  process, so its id is stable).
- Inverses in NumPy, handed to JAX once inverted: `jnp.linalg.inv` compiles a
  batched XLA LU for a shape that occurs once per level per hierarchy.
  Measured: 0.31 s for (8064, 18, 18) and 0.16 s for (2000, 45, 45) against
  0.02 s and 0.05 s in NumPy, the difference being compilation. Under a jit
  (relinearisation) the inverse is part of the traced step instead.
- `_group_by_colour` works in numpy: its three gathers used to be eager JAX
  ops, one XLA compilation each per shape (36 compilations, 0.49 s for a
  smoother setup whose probing had just been removed).
- Probing one colour at a time is a memory bound: all probes at once is
  `(n_colours, width, n_dofs)`, 320 MB at 20 colours, 20-wide blocks and
  100 000 DOFs (and as much of responses). The batch is always `width`, so the
  residual is traced once (a short last batch would be a second shape and a
  second trace).
- Padded blocks inverted on their own slots (2026-11-05): a stack of
  patches of different sizes is padded to the widest with an identity;
  `numpy_inverse` inverted every block at that width. On JET's wall mesh
  (scimba-plasma-dev, q3 r1, refine 2, Schwarz on the stacks of pieces) the
  finest level had 25 blocks padded to 3 351, a median of 1 017 real slots.
  Now each block is inverted on its non-identity slots
  (`_non_identity_slots`), by Cholesky (`dpotrf` + `dpotri`, 0.33 against
  0.60 s at 3 311) when symmetric to 1e-13 and positive definite, by LU
  otherwise: the two levels' factors 11.1 -> 6.3 s, 27 iterations either
  way, the inverses equal to rounding (test: 1e-12 against the full LU).

### Schwarz sweep layout (`_visits`)
- Few colours (lines of a Cartesian mesh: 2 in DG, 4 in CG-FEM): a Python loop
  over the colours inside a scan over sweeps, so each colour's blocks are a
  static slice. Read through a traced colour index they were a dynamic slice
  XLA materialised at every visit (14 inverses of 342 x 342, 13 MB, 9 times per
  V-cycle: on the camembert FWI, dynamic slices and copies took more time than
  the products). Many colours (a Nitsche container has 16): one scan over every
  visit, because unrolled the graph carries one copy of the residual per colour
  (175 s of XLA on an 845-DOF container at two levels, for milliseconds of
  arithmetic). Threshold: `UNROLL_COLOURS = 8`.
- The fused residual is computed once after the sweeps and is genuinely free
  here (the multiplicative sweep recomputes the residual at every colour, so
  the fused form costs the matvec the cycle would have paid). It used to be one
  more visit whose block correction was multiplied by zero, a block solve
  computed to be thrown away.


### Sweep by colour groups (`SweepGroups`, local residuals, 2026-11-09)
- Profile of one warm V-cycle, Lagrange Q2 on the JET g1 cell list (plasma,
  `CellColumns(apart=True)`, Galerkin levels, ratio-2 chain Q1 r1 -> Q2 r1
  -> Q2 r2, V(2, 2), 52k DOFs): 121 ms, of which 97 ms on the finest level's
  4 sweeps (14 colour groups and the star step each, ~116 sequential steps
  per cycle). A step was a full operator application (0.62 ms) and the
  colour's dense inverses, `(14, 231, 131, 131)` stacked, read at 1.85 ms;
  gather and scatter 0.06 ms, the star 0.14 ms, the coarse LU 3.2 ms. Nine
  iterations of it were the whole warm solve (1.1 s).
- Three costs, measured apart (M3 Pro, XLA CPU): (1) a slice of the stacked
  factors, static or traced, is copied and its product runs on one thread:
  1.8 ms per colour against 0.4 ms when each colour is its own array (the
  2026-10 note above, "a static slice", held for small blocks: at 32 MB a
  colour it does not); (2) `einsum("bij,bj->bi")` is a loop over the batch,
  a product and a sum is one threaded reduction: 0.81 against 0.39 ms at
  `w = 131` (but not at `w = 9`, nor transposed at `w = 1000`: hence
  `batched_matvec` uses it for `16 <= w <= 512` only, and only in the new
  path: in the stacked sweep it made the forward sweep twice as slow); (3) one
  operator application per colour, 15 per sweep.
- `SweepGroups`: per colour `(idx, D_i A_i^-1, rows)`, the colour's patches
  only, padded to its own widest patch (the stacked layout padded every colour
  to the most populous one: 3234 slots for 1839 patches), unrolled over the
  colours. The weights `D_i` are folded into the inverses' rows: multiplied
  after the reduction, XLA fused the product into the scatter and the
  forward sweep took 15.8 ms against 7.9 for the adjoint; folded, both 7.5.
- Local residuals: `rows` are the operator's rows at every slot
  (`local.patch_rows`, padded to the length `k` that minimises `n k + 4 x
  spilled`, the longer rows spilling into an overflow added by a scatter: a
  pole's row, read by hundreds of cells, costs its length once, not at every
  slot), so a colour reads `b_i - A_{i,:} u` by one gather instead of `b - A
  u`. Only where exact and cheaper: a linear sweep, concrete triplets of a
  symmetric operator (the rows then serve the adjoint sweep of `build`, which
  runs on `A^T`; checked in linear time on the canonical CSR), dense inverses
  (not the banded LU's widths, not Kronecker), and a cost (entries) below one
  operator application per colour. The sweep then smooths the operator it was
  set up on, whatever operator the caller hands (a Newton with a frozen cycle:
  the lagged operator, consistently); the fused final residual and the star
  step still use the caller's.
- Without local rows (no triplets, nonlinear, not symmetric), colours up to
  `UNROLL_COLOURS` take the groups with the full residual; beyond, and for
  traced set-ups, banded, LU and Kronecker solvers, the stacked layout stays
  (the 175 s compile of a 16-colour unrolled container came from a full
  operator per colour; a local colour is a gather, a reduction and a scatter).
- Measured (frozen meshes, warm solve = third solve, CG 1e-10; before -> after;
  `s/it` the warm solve over the iterations; cold = mesh to solution; the
  compile counts and iterations unchanged everywhere):

  | case | DOFs | its | warm solve s | s/it | cold s | footprint MB |
  |------|------|-----|--------------|------|--------|--------------|
  | Lagrange g1 r2 | 52k | 9 | 1.33 -> 0.44 | 0.148 -> 0.049 | 5.6 -> 5.8 | 955 -> 770 |
  | Lagrange g1 r3 | 117k | 21 | 6.00 -> 1.43 | 0.286 -> 0.068 | 12.5 -> 8.6 | 1457 -> 1193 |
  | Lagrange c0 r2 | 56k | 10 | 1.67 -> 0.49 | 0.167 -> 0.049 | 6.8 -> 5.9 | 1085 -> 864 |
  | Lagrange c0 r3 | 125k | 15 | 4.59 -> 1.15 | 0.306 -> 0.077 | 12.3 -> 8.5 | 1666 -> 1281 |
  | Lagrange g1 chain r4 | 208k | 22 | 14.0 -> 2.91 | 0.638 -> 0.132 | 24.4 -> 15.7 | 2796 -> 1947 |
  | HB g1 r2 | 53k | 18 | 1.51 -> 0.66 | 0.084 -> 0.037 | 10.6 -> 8.4 | 915 -> 849 |
  | HB g1 r3 | 119k | 16 | 2.95 -> 1.04 | 0.184 -> 0.065 | 17.5 -> 13.9 | 1335 -> 1117 |

  The V-cycle at r2: 121 -> 49 ms (finest sweep 24.6 -> 8.7 ms, 0.62 ms a
  colour: the local residual and the product about 0.3 ms each, the scatter
  0.07). The per-iteration cost now grows with the DOFs (0.049 / 0.068 /
  0.132 s at 52k / 117k / 208k; r3 is a ratio-3 step, the chain r4 a
  four-level one). Compiles: 47 (57 for the chain) before and after; the
  guard of `test_cell_maps.py` 58 / 21 / 21 both ways. Set-up: the plan's
  symmetry test and rows 0.4 s at HB r3 (the CSR made from the sorted unique
  keys directly, the transpose compared on the same pattern).

### Fused local residuals (`local.gather_in_bounds`, `local.row_sum`, 2026-11-09)
- Profile of the warm solve after the colour groups (JET g1 Q2 r3, 117k DOFs):
  solve = its x (V-cycle + one fine product) within 0.5 %, so the CG loop
  costs nothing measurable; the V-cycle is 72 ms, 83 % of it in the finest
  level's 4 sweeps. A sweep reads 518 MB of inverses and 148 MB of local
  rows in 15 ms (44 GB/s), against 92 GB/s for one fused multiply-sum
  streaming 518 MB on this machine (M3 Pro). The sweep is therefore about
  twice its bandwidth floor (~7.3 ms), and the flop count is not the limit.
- In a big colour (473 patches of 131 slots): the dense product 0.73 ms
  (86 GB/s, at the floor), the local residual 0.55 ms (floor ~0.2), the
  scatter 0.12 ms. XLA:CPU gives a plain sum to YNNPACK, which does not fuse
  its producer: the gathered `u[cols]` (12 MB) is written and read back, and
  jnp indexing (which wraps negative indices) copies the index array to
  another layout at every call. A bare `lax.gather` (in-bounds mode) and a
  reduction whose combiner is not a recognised add (`a - (-b)`, the same
  value) keep XLA's own loop, fused with the gather: 0.545 -> 0.178 ms, same
  values to 1e-14 (the order of the sum). Its derivative is the plain sum
  (`custom_jvp`), which JAX can transpose. Torch keeps the plain expression.
- Tried, not kept: `XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=`
  (no YNN) halves the residual but makes the dense product 5x slower (3.7
  ms); `mode="clip"`, `promise_in_bounds` through jnp, unrolled sums over the
  row length, a `dot` with ones (0.40 ms): all slower than the fused loop.
  Scatter-add with `unique_indices`, or the update as a gather over every
  DOF, measured the same as the plain scatter.
- Symmetric storage of the inverses (`A_i^-1` is symmetric, `D_i` 0/1 on
  the slots): not viable with XLA. A tile used in both directions (`T x` and
  `T^T y` in one program) costs 0.415 ms against 0.193 for one, so XLA reads
  it twice (no multi-output fusion of the two reductions). Packed tiles (2 x 2,
  33 or 44 wide, 64-68 % of the bytes) took 2.4-3.5 ms against 0.84 for the
  full block. Consecutive steps never read the same colour (`c0..c13`
  twice, the adjoint in reverse, the coarse correction between the last pre-
  and the first post-step), so no read can be shared without changing the
  order.
- Measured (warm, frozen meshes, two alternating runs, minimum V-cycle):
  g1 r3 73-78 -> 58-63 ms, chain r4 146-148 -> 117-123 ms, HB r3 58 -> 53-59
  ms (short rows); warm solve r3 1.56-1.70 -> 1.31-1.39 s, chain r4 3.34-3.37
  -> 2.64-2.83 s, HB r3 unchanged. Iterations equal, iterates within 6e-13.

### Set-up memory of the sweep (`_pad_identity`, `DenseInverse.factor(overwrite)`, 2026-11-09)
- The plain host set-up of the JET Q2 chain r4 died above 3.3 GB. At the
  default chunk budget a whole level is one chunk (r3: 3955 blocks of 131,
  543 MB), and every step made a new copy: the identity padding
  (`local + eye * pad`), the equilibration (`local * s_i * s_j`: two
  temporaries), the inverse, its rescaling (two more): about five times the
  blocks at once.
- Now in place on the fresh arrays: the padding adds on the diagonal (a view
  of a cached array, probed or Kronecker blocks, is still copied), the
  scaling and rescaling multiply in place (`overwrite=True` from
  `_factor_groups`, which drops the blocks), the same products in the same
  order, so the same bits. Narrow stacks (`w < THREADED_WIDTH`) are inverted
  in one part per thread (numpy releases the GIL in LAPACK; each part is the
  same LAPACK call per block, the same bits): 300 blocks of 131 in 48 ->
  20 ms.
- Measured (cold, frozen meshes, Laplace, footprint of the process tree):
  r3 peak 1766 -> 1397 MB, Schwarz set-up 3.21 -> 2.36 s; chain r4 peak above
  3.18 GB (killed) -> 2357 MB, Schwarz set-up 5.1 s. Iterations and warm solve
  unchanged (21 / 22 its).

### Structure and values: the refresh (`MG.refresh_plan`, `MG.refreshed`, 2026-11-09)
- Why: an implicit time step (MHD) changes the operator's values at every
  step, never its pattern. `MG.relinearise` redid the whole set-up: the
  Galerkin products on the device, then on the host the Schwarz extraction
  (COO lookup, dense blocks), numpy inverses, the local rows, the stars'
  banded factors, and the coarse LU. A set-up traced inside a solve
  (`per_solve`) gives the stacked layout without local rows, a slower
  cycle of another treedef.
- Split: `refresh_plan()` reads the structure once on the host, per smoothed
  level `smoother.refresh_plan(scheme, matvec, state)`; for the sweep by
  colour groups (`schwarz/refresh.py`, `LayoutPlan`): the COO-to-CSR segment
  of every triplet, per colour the CSR positions of the rows at the slots
  `(n, w, k)`, each entry's column slot in its patch (int16), the overflow,
  the padding and the weights `D_i`; for the stars the bordered solver's
  slot tables and banded order. `refreshed(plan, scheme | fine_blocks)` is
  one module-level jit (`_refreshed`, the cycle and the plan as arguments):
  the finest blocks (assembled from `scheme` when not given), the Galerkin
  projections, per level `smoother.refresh(plan, state, ...)`, and
  `_equilibrated_lu` of the coarse operator. The local blocks are scattered
  from the refreshed rows (no dense position table: the rows' positions and
  slots are a third of the inverses' bytes), inverted equilibrated on the
  device (`DenseInverse.factor`'s traced branch), the stars factored by
  `block_tridiagonal.factor` in the set-up's order (`_bordered_factor`, the
  algebra of `BorderedBandedLU.factor` on dense blocks).
- The result has the cycle's treedef (checked at trace time, raises
  otherwise), so a solve compiled with the old cycle takes the new one, and a
  refresh with new values compiles nothing. Default for other smoothers:
  `refresh` is `setup` on the new operator (array operations for Jacobi,
  Chebyshev); the treedef check catches a layout change.
- Every smoother since the second pass (see "The refresh of every smoother"
  below); refused at `refresh_plan`, before any solve: a rediscretised
  level, FAS, Robin local problems, Kronecker patch solves.
- Nonsymmetric and block operators: the local rows serve the adjoint
  sweep because the operator is symmetric (`symmetric_rows` at set-up): a
  refreshed operator is assumed to keep the set-up's symmetry. For a
  nonsymmetric operator the plan would add the CSR transpose permutation
  (the rows of `A^T` are `csr[transpose]`), the adjoint sweep reading those;
  the inverses are LU already (the transpose is applied by the transposed
  product); the stars' bordered solver would keep its multipliers and the
  `A_{B,I}` block separately (it uses `C^T`). A Petrov-Galerkin `R A P`
  coarse level is a projector of its own, refreshed by the same call, and
  the coarse factor is an LU already. A block (container) operator goes
  through the same COO triplets on the global DOFs: nothing in the plan is
  scalar-specific. GMRES then takes the cycle as it is.
- Memory (r3, `memory_analysis` of the compiled refresh): returning the
  whole cycle wrote the hierarchy out again, meshes included (1.13 GB of
  outputs): only the levels' blocks (and residual), the states and the coarse
  factors leave the jit, the cycle is rebuilt around them. `in_place=True`
  donates the old states and factors; unread, they were pruned (62 MB
  aliased): `keep_unused=True` makes each new array reuse the buffer of the
  old one of its shape (879 of 901 MB). The colours are refreshed in order
  (`optimization_barrier`): side by side XLA held every colour's inversion
  workspace (530 against 211 MB of temporaries), at some speed (r2 0.33 ->
  0.46 s). The local blocks are scattered at their own width (an outside
  column adds a zero at slot 0), with no `w + 1` copy cropped afterwards. The
  stars never make their dense `w x w` block (3169 wide at r3): each entry
  of their rows is sent to its place among the banded blocks, `C` or `D`.
- `XLA:CPU` inverts a stack one block after the other on one thread (an LU
  and two triangular solves per block: 400 of the 470 ms of a refresh at r2).
  Cutting each stack in one part per core: warm -15 %, compilation x2 (4.8 ->
  8.3 s at r2): not kept.
- Measured (JET g1 Q2, heat step `M/dt + K(t)`, a moving conductivity bump,
  `ParametricField`; warm = three refreshes with new values; today = `relinearise`):

  | | r2 (52k) | r3 (117k) |
  |-|-|-|
  | today, warm | 0.98-1.37 s | 1.95-2.45 s |
  | refreshed, warm | 0.46-0.51 s | 0.80-0.87 s |
  | first refresh (compile) | 4.8 s | 7.1 s |
  | plan (once) | 0.73 s | 1.6 s |
  | gap to fresh (values, solution) | 1.3e-13, 1.6e-13 | 3.0e-13, 2.9e-13 |
  | CG its fresh / refreshed | 8 / 8 | 20 / 20 |
  | peak footprint | 1.4-1.5 GB | 2.7 GB |

  Compilations: 1 for the first refresh, 0 after; a solve compiled with the
  old cycle runs the refreshed one with 0. Not used for the cold set-up: the
  plan plus one compilation (8.7 s at r3) is longer than the host set-up
  (~3 s).
- Plan tables must be device arrays when the `LayoutPlan` fields are set: a
  numpy table there is static (`aux_data`), so a constant of the compiled
  refresh. Found at r4: 71 constants (the COO segments and every colour's
  `(n, w, k)` tables), 248 MB of HLO text at r3 (0.57 MB once they are
  children), and the compilation of the r4 refresh ran out of memory. The
  stars' rows are padded by the cost model (`row_cost`) and their entries
  kept flat (CSR position, place in the factor): padded to the longest row
  (a pole's) the table grew as the square of the star's width. The places of
  the colours' entries in their blocks are plan tables too, not iotas.
- Tried for the refresh's temporaries (`memory_analysis`, r3): the colours'
  inversions in chunks (a `lax.map`, or static chunks in order) and the
  levels in order: 1160 / 678 / 681 MB against 677 MB without; not kept.
  The JET chain r4 refresh still went above 4 GB (state 1.2 GB for the finest
  level, temporaries 850 MB for it alone, base 2.5 GB with the plan): not
  measured.
- A scheme built anew for new values can differ from the cycle's in static
  data that nothing reads (`VariablesFE.ndof` counts the leaves of a mesh
  whose caches have grown since), which would recompile the refresh and every
  solve: `refreshed` reads the new scheme's leaves on the cycle's finest
  scheme structure (and refuses another number of leaves).


### The refresh of every smoother (2026-11-09, second pass)
- User requirement: every multigrid and preconditioner refreshes (structure
  once on the host, values in one program, in place, equal to a fresh set-up
  to rounding). Scope set by the user: Galerkin coarse levels only.
- What already existed and is reused (no parallel path): `relinearise` /
  `_relinearised_hierarchy` (the values path: finest blocks, Galerkin
  projections, smoother states, coarse LU; transfers, projectors, schemes
  kept), the Galerkin projectors (pattern read once, einsum and scatter on
  traced blocks), the stored linearisation (`BlockMatvec`: static COO
  pattern, traced `coo()` and `diagonal_from_blocks`), the traced set-ups
  made for `per_solve` (coloured Jacobi on cached colours, Chebyshev bounds
  as arrays, block Jacobi without its caches, the patchwise fast
  diagonalisation: `PatchPlan` on the host, `setup_data` traceable), the
  coarse `_equilibrated_lu` (a jit). Transfers are geometric (no AMG): no
  value in them.
- One interface: `AbstractSmoother.refresh_plan(scheme, matvec, state)`
  (host, once, its tables device children) and `refresh(plan, state,
  scheme, dofsl, matvec)` (traceable, the set-up's layout). Default: no
  plan, `setup` on the new operator, right for a smoother whose set-up is
  array operations with the same layout traced and concrete. A wrapper
  delegates: `ChebyshevSmoother` refreshes its `inner` then its bounds
  (`_bounded`, shared with `setup`), `FastDiagonalisationSmoother` its
  global plan, the patchwise set-up or its `fallback`.
- Audit (8x8, a moving conductivity bump, scratchpad `mgrefresh/audit*.py`),
  before this pass: refreshed already through the default (gap <= 3e-16,
  0 compilations) Jacobi, Chebyshev, block Jacobi, the Schwarz sweep by
  colour groups and its stars, the cell-closure Chebyshev, cell lists,
  containers with the patchwise fast diagonalisation, float32, three levels
  W. Failed, now fixed:
  - the global fast diagonalisation (default of Q2 Lagrange, Hermite-Bezier,
    B-splines): `BlockMatvec.global_fast_diagonalisation` gives None when
    traced (positivity checks on values), the state fell back to another
    layout. Now `GlobalFDPlan` (`sum_factorisation.global_fd_plan`: the held
    lines, the grid order, a fitted model's 1D tables and cells, read by
    `EllipticFEscheme.global_fast_diagonalisation_plan`) and
    `global_fd_refresh` (the model, `_global_fd_data`). The positivity
    checks are not redone at a refresh (no branch on values): the operator
    is assumed to keep the set-up's stiffness along every axis.
    `_fully_held` and `_held_lines` are shared with the eager path;
    `fitted_plan` with `fitted_separable_model`.
  - `BlockGaussSeidelSmoother`: its eager set-up returned a closure (a new
    treedef per set-up), the traced one data. It now goes through
    `build_data`, as `BlockJacobiSmoother` does: the same numbers.
  - `HiptmairSmoother`: the set-up rebuilt the discrete gradient from the
    mesh (host, `float()` of a traced value). Split into `_structure` (the
    gradient, the colours, `NodeColours`) and `_values` (the node blocks,
    `probed_node_blocks`, numpy probe tables at a set-up and device ones in
    a refresh); the plan is the colours, the gradient is the state's.
  - the Schwarz layouts other than the sweep by colour groups (additive
    flat, restricted owned rows, colours stacked when the groups do not
    apply) and the LU and banded local solvers: `schwarz/refresh.py` now has
    one `LayoutPlan` (the former `SweepPlan` is its `groups` case) and one
    `refresh_layout`. Every patch's block is scattered from the rows
    (`_rows_plan`, `_scatter_plan`, `_blocks`, as for the groups), factored
    by the local solver's traced `factor`, then put in the stored layout
    (`take_rows` with the owned slots, `take` of the colour table). The
    banded LU shares the stars' algebra: `_banded_plan` (the stars' plan
    with an empty border) and `_banded_factor` (the interior of
    `_bordered_factor`). An entry outside the band is a structural zero (the
    set-up's order read the nonzeros: eliminated Dirichlet couplings,
    measured all zero on Q1); it is dropped, and a nonzero one raises.
  - `ModeJacobi` returned a closure: now `(_scale_apply, inverse)`. The
    Fourier hierarchies (`FactorTransfer`) have no Galerkin projector, so no
    refresh (rediscretised only).
- `MG.refresh_plan` raises for a rediscretised level (its operator is its
  own model's, not the projection of the new finest blocks; it used to be
  passed the new model by `with_model_of`, silently stale for a container)
  and for FAS. `MG.refreshed` no longer touches rediscretised schemes.
- Outside a cycle: `FrozenSchwarz.refreshed(plan, operator, in_place)`
  (plan from the full `Schwarz.refresh_plan`; no coarse space, no model)
  and `MultigridInverse.refresh_plan/refreshed` (the cycle's). The Krylov
  preconditioners that set themselves up in each solve (block Jacobi,
  `SolveColouredJacobi`, Chebyshev, `Schwarz.build`, Schur sweeps) need
  none: that set-up is their refresh.
- Still refused: Robin (`transmission`) local problems (assembled from the
  cells, not from `A`), Kronecker patch solves (`patch_fast_diagonalisation`
  is eager), a banded LU of multiplicity-scaled blocks, a frozen Schwarz
  with a coarse space (GDSW, GenEO: their set-up is traced but its layout
  was not checked). Nonsymmetric: as above (CSR transpose permutation for
  the adjoint rows); the dense, LU and banded factors are general already.
- Tests: `test_multigrid_refresh.py`, one case per smoother family (17
  cases: action gap to a fresh set-up < 1e-12, same treedef, 0 compilations
  for new values), in place, a solve with 0 compilations and the same
  iterations, the refusal of a rediscretised level, `FrozenSchwarz`, a cell
  list and a container. Measured gaps 0 to 8e-16 (float32: below 1e-7).

## `mode_jacobi`: the mode-probed diagonal as a Krylov preconditioner (2026-11-12)

The 3D JET example on the flux-aligned section (3169 Q2 cells) x Fourier
modes: ``coloured_jacobi`` read off stored element matrices took 4 GB at
N = 8 (the matrices are ``(9 (2N + 1))^2`` a cell), and on a matrix-free
scheme it probes one product per local function and colour, batched at
once: above 10 GB within 6 s at N = 8. ``mode_jacobi`` takes the diagonal
from ``ModeBlocks.diagonal`` (``2 x colours`` products in batches of
``probe_batch``) and returns a ``ColouredJacobi``; same diagonal, same CG
count (``test_mode_jacobi_is_the_coloured_jacobi``).

## Relative tolerance of a linear solve (`LinearKrylov.rtol`, 2026-11-12)
- `LinearKrylov(tol, rtol)` stops at `max(tol, rtol ||b||)`, `b = J u0 - F(u0)`
  the right-hand side of the linear problem (one product): independent of
  the starting point, so a better guess does not tighten it. For a time
  stage the natural scale is the local error: SDIRK2 at `dt = 1e-2` on JET
  A32 (T = 0.1), time error (dt against dt / 2) 1.9e-4 at the comparison
  points; `rtol = 1e-2 dt^2` leaves 3.2e-5 from the tight solve (6 times
  below, 6 iterations a stage), `1e-3 dt^2` 2.4e-6 (80 times below, 7
  iterations): the example's rule is `1e-3 dt^p`, p the order.

## Eager `cg_lax` / `fgmres_lax`: left as they are (2026-11-17)

Full-suite profile (2026-11-16): the eager `while_loop` of `cg_lax` compiled
58 programs (17.6 s), `fgmres_lax` 15 (5.2 s), plus ~70 single-operation
programs around them (`zeros_like`, `dot`, `sqrt`, ~3 s). All but a handful
come from tests that call the solvers eagerly with a fresh `lambda` over a
5x5 matrix; the library callers (`newton_krylov_relinearised`, Schur, ROM,
spline Hodge, homogenisation) already run them inside a `jit`. A module-level
`jit` with the operator as a static argument would only fold the ~70 small
programs into the `while` (a fresh closure is a new key either way), would
embed the arrays a closure captures as HLO constants (the eager `while_loop`
passes them as arguments), and would keep each closure and what it captures
alive in the `jit` cache. Not worth it; a caller that wants one program per
operator passes a stable callable inside its own `jit`.

## Block Schur on a multi-space container (2026-11-18)

- `ContainerSpaceLayout` (`block_layout` dispatches on
  `multi_space_container`): the diagonal block `(k, k)` is handed over in the
  format of space `k`'s conforming container, `(flat_k, groups[g][k][k])`,
  so `MultigridInverse.frozen_component` and `per_solve` run a cycle on the
  velocity container hierarchy unchanged. `check_same_groups` refuses a cycle
  whose finest container groups the patches otherwise (the plan's risk "group
  order").
- `ChebyshevInverse` on a one-space container (a pressure mass on patches):
  the diagonal from its triplets (`coo_from_blocks`, rows == cols, positions
  numpy), Wathen's bound over every patch's elements, products by the
  container's `_block_apply` on flat vectors.
- Measured MINRES (two patches, block diagonal, tol 1e-8): Lagrange Q2/Q1
  with a damped Jacobi V-cycle 47 / 52 / 52 at 4 / 8 / 16 cells per patch;
  spline pair with Chebyshev over cell-closure Schwarz 71 / 80 / 79 (mass
  Chebyshev 8 steps), 53 / 57 (16 steps). Damped Jacobi (omega 2/3) is not a
  smoother of the cubic vector splines on these patches: `lambda(B A)` of the
  cycle reaches -1.24 at 8 cells per patch and MINRES breaks down. Wathen's
  element bound for the spline mass is 0.003 where `lambda_min(D^-1 M)` is
  0.05. Batch over the viscosity: `ScaledInverse(mass, nu_of_scheme)` (the
  Schur complement is `M_p / nu`, so its inverse is scaled by `nu`), 82
  iterations for every `nu`, vmap equal to the loop to 1e-15.

## The viscous block of an H(div) velocity: the auxiliary space (2026-11-18)

- Divergence-conforming Stokes (`saddle_container(..., kinds=("hdiv",
  "l2"))`): the velocity block is an interior penalty vector Laplacian on the
  spline H(div) member. `spline_auxiliary_space` with `slip=False` (the
  `(H1_0)^2` vector splines: the tangential trace is penalised, so held) and
  the potential part switched off (a stub `scalar_mg`: `D B_0 D^T` targets
  the grad-div kernel, absent here, and `(tau K0)^-1` does not scale like
  the viscous block on rotational fields) gives `kappa(B A)` 5.3 / 5.9 /
  5.96 at 4 / 8 / 16 cells per patch (multiplicative, scaled-mass Chebyshev
  of degree 3). The smoother needs the operator: read densely in the test
  (the JVP of the whole residual in each Chebyshev step made a program that
  did not finish compiling in 6 min). MINRES with the exact L2 mass: 78 /
  101 / 115. Measurements: notes/multi_space_container_plan.md, Status.

## Dead code removed, smoother merges (factorisation audit batches A-B, 2026-11-18)

- Removed, no caller in scimba nor in the four sibling repositories:
  `RandomizedNystromPreconditioner`, `ChebyshevPreconditioner`,
  `MultiSpaceBlockJacobiPreconditioner` (and their re-export in
  `galerkin/dg/preconditioner.py`), and the Schwarz block rules
  `interface_patches`, `vanka_patches`, `vertex_patches`. The sections above
  that describe or measure them are history. `line_patches` stays
  (scimba-waves-fwi). The Chebyshev smoother and `ChebyshevInverse` keep the
  three-term recurrence.
- `krylov.linear_solve` dispatches through a `{name: (method, option keyword,
  default)}` table (`_KRYLOV_METHODS`); `gmres` (jax, no count) and `cgls`
  (needs `rmatvec`) keep their own branch. An unknown name, or a `:k` option
  on a method without one, still raises the same `ValueError`.
- `shifted._krylov` is `scimba.jit(_krylov_closure)`: the closure path (a
  preconditioner that is not a pytree) runs the same function eagerly.
- `BlockGaussSeidelSmoother` is a `PreconditionerSmoother` around
  `BlockGaussSeidelPreconditioner(uniform_mesh=False)`: same sweeps
  (`block_gauss_seidel_sweeps`), forward then reverse colours. The
  preconditioner is a property built on access and NOT a field: an object
  field lands in the `aux_data` and compares by identity, so two equal
  smoothers would have different treedefs (measured: two
  `BlockJacobiSmoother()` do). The smoother's own fields stay `omega`,
  `linear_pde`, `nonlinear`, the treedef is unchanged.
- `face_patches` and `cell_patches` read one `_patch_faces` (cell DOFs per
  patch with running offsets, interior faces then traces). They were NOT
  moved onto `schwarz/patches._cell_table/_cell_graph`: those number a
  conforming container through `patch_to_global`/`E` and add its interface
  faces, which changes the blocks (and the multiplicative sweep order) of
  the default `Schwarz` on such containers.
- `_cut_masses` (one space) was NOT folded into `_container_cut_masses`:
  the first returns `(face, side)` codes for the cut faces only and takes a
  `trace`, the second computes every interior face of every patch and spreads
  it through `E`; one through the other would compute every face on a mono
  mesh.

## Removed on 2026-11-18 (factorisation audit, user decisions D1-D6)

- `ColouredGaussSeidel` / `coloured_gauss_seidel` (D1): matrix-free, a
  symmetric sweep costs `2C - 1` matvecs for `C` colours (35 to 71 per Krylov
  iteration on the 2D geometries benchmark, 33 s against 3 to 5 for every
  other row). Sweeping pays inside a multigrid smoother (`Schwarz`, block
  Gauss-Seidel), which stay. Its only user was the benchmark's `gs` row.
- `AndersonNewton` (`anderson.py`) and `LevenbergMarquardt` (`regularized.py`)
  (D2): no caller outside `test_nonfinite_residual`, which keeps the Newton
  strategies.
- `schwarz.HGenEOCoarse` (D3): one test only; the GenEO and GDSW coarse
  spaces stay.
- `DiagonalSmoother` (D5): it was `PreconditionerSmoother(ColouredJacobi(1/d))`;
  the smoother tests build that directly. `cell_lines` stays (used by
  `line_patches` now); `schur.DiagonalInverse` is in a file another agent
  edits (not done).
- `SchwarzSmoother` and the `smoothers.__getattr__` shim (D6): every caller
  (8 tests, 6 examples, 6 benchmarks) now writes `Schwarz(patches=...,
  combine=...)`; `blocks=` became `patches=`, `multiplicative=False`
  `combine="additive"`. No sibling repository imported it.

## H(div) Stokes: why MINRES grew, and a velocity multigrid (2026-11-18)

- The growth 78 / 101 / 115 (4 / 8 / 16 cells per patch) of the block
  preconditioner `diag(B_u, M_p^-1)` was the tolerance, not the
  preconditioner. `LinearKrylov(tol=1e-8)` is absolute, and the right-hand
  side grows like `h^-1.5` (`||F(0)||` 1382 / 4141 / 11885 / 33745 at 4 /
  8 / 16 / 32: the Piola-scaled H(div) basis): the solve asked 7e-12 /
  2e-12 / 8e-13 relative. Relative `1e-8`: 59 / 65 / 70 / 73, the
  increments 6 / 5 / 3 level off. Dense checks: the spectrum of the
  preconditioned operator is fixed from 8 cells per patch (negative
  `[-0.618, -0.0498]`, positive `[0.68, 3.7]`, `beta^2` 0.0514 at 4 and 8);
  the pressure constants are not the cause (the exact `M_p^-1` projected on
  the mean-free space gives the same counts, 56 / 57 / 63 with scipy's
  MINRES at relative 1e-8); scaling the pressure block by 2 or 1/2 moves the
  counts by 5 % without changing their trend. The test now asks `1e-8`
  relative to the initial residual. `LinearKrylov(rtol=)` now reports
  `converged` and `report.tol` against the effective `max(tol, rtol ||b||)`
  (2026-11-30).
- A velocity multigrid on the H(div) container hierarchy (the face blocks
  are in the element blocks: galerkin/fem NOTES "Interface flux in the
  element blocks"): Galerkin coarse levels, Chebyshev over additive
  Schwarz. Cell-closure blocks do not smooth it: CG 9 / 17 / 22 at 4 / 8 /
  16 cells per patch, `lambda(B A)` 0.03 on `n / 2` modes, the tangential
  component on the two sides of a patch interface. The tangential penalty
  `sigma / h [u_t] [v_t]` couples the two cells of an interface face, and a
  cell's block holds one side only: on a mode continuous across the
  interface its local matrix carries the full penalty, `sigma` (90) times
  the true energy. Blocks holding both cells of a face (`face_patches`):
  6 / 8 / 9; with the face neighbours of every cell (`cell_patches`) 4 / 5 /
  6. More sweeps, a W-cycle or another Chebyshev interval did not change the
  cell-closure counts (9 / 17). `smoothers._patch_faces` reads a conforming
  container's cells through its extraction (it read the patches' own
  numbering, out of range on a weighted `E`).
- MINRES on Stokes with `diag(V-cycle on the velocity block, M_p^-1)`
  (`MultigridInverse.frozen_component`, the diagonal block with its face
  blocks): 43 / 40 at 4 / 8 cells per patch (the auxiliary space: 59 / 65).
  `per_solve` over `nu`: the cycle is rebuilt on each member's block (its
  face blocks projected under the trace), vmap = loop to 6e-16, 66
  iterations for every `nu`, 0 compilations for new values.
- Rule 10, velocity cycle build (hierarchy, Galerkin face projection,
  Schwarz and Chebyshev set-up): 19 / 31 programs, cold 7.2 / 9.3 s at 4 /
  8 cells per patch (2 / 3 levels); a rebuild 1 / 2 programs, 0.2 / 0.5 s
  (a `jit(<lambda>)` of the Chebyshev bound, smoothers.py, not new).

## Near-duplicates merged (2026-11-18)
- `preconditioners._jit_face_block(..., side)` for the former `_L` / `_R`
  copies (the side is static: as many programs as before).
- `schwarz.patches._CellStars.__call__` shared by `SplineSupportStars` and
  `VertexStars`; their `cells` and `vanka_star_patches` group cells by value
  through `utils.host_graph.members_of` (argsort + searchsorted, one copy).
- `patch_fast_diagonalisation._masked_fit` is
  `sum_factorisation.kronecker_sum_fit` with a mask plus the positivity clamp;
  `held_grid_lines` is shared too.

## What each solve did, through the warm-start channel (2026-11-27, FWI)

- `solve_batch_with_implicit_diff(..., stats_init=zeros (B, ..., 6))`: the
  cotangent of `stats_init` is, per member, the forward iterations, initial
  and final residuals, and the same for the adjoint (`base.SOLVE_STATS`). It
  rides the channel the warm starts already use (the cotangents of
  `dofsl_init` and `adjoint_init` are the solution and the adjoint), so a
  `Projector.project_persistent_state` reads them in the state it already
  returns, per member and with no host callback inside the solves (a
  `jax.debug.callback` under the vmap of members is unrolled and not ordered).
- The forward initial residual costs one residual per solve (only when
  asked); the adjoint's, one product (`adjoint_solve_report(...,
  with_report=True)`, `NewtonKrylov` and `LinearKrylov`; the base class
  reports NaN).
- `MG(coarse="auto")`: `"sparse"` where the factor is made and refreshed in a
  jit (scimba-native, CPU), `"lu"` otherwise. Superseded on 2026-11-30 (next
  section): the choice is by size and `"auto"` is the default.
- `shifted_laplacian_preconditioner(coarse=...)` passes it to the `MG`.

## Coarse solve chosen by size (`MG(coarse="auto")` default, 2026-11-30)

- Incident: a Helmholtz CSL cycle with a 120^2 Q1 coarse level (two real
  components, ~29k DOFs) took 134 s of set-up and ~12 GB in the dense coarse
  LU, the default of the time.
- Rule (`multigrid.auto_coarse`): dense while `8 n^2 <= DENSE_COARSE_BYTES`
  (32 MB, `n <= 2048`); above, `BorderedSparseLU` when
  `sparse_direct.refreshable` (scimba-native, CPU, the level gives its
  triplets); otherwise dense up to `DENSE_LU_COPIES * 8 n^2 <=
  DENSE_COARSE_LIMIT` (3 copies, 2 GB, `n <~ 9460`) and a `ValueError` beyond
  with the memory and the fixes. Explicit `"lu"` / `"sparse"` unchanged.
- FAS (same day, second commit): the rule picks the linear solves of the
  coarse nonlinear solve. `coarse="sparse"` with `coarse_solver` a
  `NewtonSolver` (no line search) or `GaugedNewtonSolver`: `MG._coarse_sparse_newton`,
  each step `structure.refreshed(level.relinearised(u).matvec.coo()[0])`
  inside the `while_loop` (the pattern analysed once at build, no compilation
  per step), the gauge as the border `[[J, k], [k^T, 0]]` of the dense
  `GaugedNewtonSolver` step; `"chord"`: the set-up's factor applied, bordered
  by `coarse_kernel`. Another coarse solver (`NewtonKrylov`, a line search)
  keeps its own solves; `"auto"` then stays `"lu"` and guards only a solver
  that assembles a dense Jacobian. Tested: Newton, chord and the gauged Q2/Q1
  cavity equal the dense path to 1e-10. The lid-driven cavity's 16^2
  coarsest level (2 467 DOFs) now takes the sparse LU with scimba-native.
- Measured (2D Q1 Laplacian coarse level, M-series CPU, warm set-up / one
  apply): n = 1024 dense 0.018 s / 0.54 ms, sparse 0.011 s / 0.09 ms;
  n = 2116 dense 0.044 s / 1.7 ms, sparse 0.006 s / 0.10 ms; n = 4096 dense
  0.45 s / 4.5 ms, sparse 0.015 s / 0.18 ms; n = 8281 dense 3.0 s / 12 ms and
  +1.6 GB peak (2.9 copies of 0.55 GB), sparse 0.022 s / 0.31 ms; n = 20164
  sparse 0.066 s / 1.0 ms. Script: a dense `_equilibrated_lu(_coarse_matrix)`
  against `SparseLU.of_operator(level.matvec)` on `level_from_scheme`.
- In a trace: the analysis of a pattern made during a trace was released
  with the trace's Python objects before the program ran ("unknown
  analysis" under `per_solve` + `vmap`). The cycle built on the host now
  analyses the pattern once (`BorderedSparseLU.structure_of`, the
  `coarse_structure` child) and hands it to the cycles made from it
  (`relinearise`, `on_scheme`, `per_solve`), which only factor values on it;
  `"auto"` takes the sparse LU in a trace only with such a structure.
  Tested: vmap of `per_solve` equals the loop, gradient equal to the dense
  coarse LU's.
- `coarse_kernel="constants"` with the sparse LU factors the bordered
  `[[A_0, Z], [Z^T, 0]]` (`Z` the per-component mean vectors): before, the
  sparse path factored the singular `A_0`.

## The CSL cycle refreshed on a plan (`RefreshedShiftedLaplacian`, 2026-11-27)

- `RelinearisedShiftedLaplacian` sets the cycle up again inside the trace
  of each rebuild (a vmap over frequencies in the FWI), where a Schwarz
  smoother can only store dense inverses of its patches: the banded and
  sparse factors need concrete blocks. Line patches of DG P3 48^2 are
  1 536 wide: 2 x 48 x 1 536^2 doubles (1.8 GB), cubic in the cells per
  side, and XLA broadcast them over the shots in the solve.
  `RefreshedShiftedLaplacian.prepare(template, medium, omega)` sets the
  cycle up once on the host at a medium (the banded LU of the lines,
  `local_solver="banded"`: 3.6 x the storage for 4 x the DOFs, against 8 x),
  reads its `refresh_plan`, and each call is `MG.refreshed(plan, scheme)`
  (structure kept, values in one program; the frequency enters as an
  array in `prepare`, so the leaves match). Same solutions as the
  relinearised cycle to 1e-13 (scimba-waves tests). The media refreshed
  must have the structure of the one prepared at.
- Open: a banded plan's host orders do not compare by value, so two
  prepared templates compile two programs (one per FWI stage, as the
  frequency count already does). Open too: the refreshed cycle of dense
  line inverses applies 20 % slower than the relinearised one on the
  camembert (0.82 against 0.68 s an objective+gradient; not traced to its
  layout yet), so scimba-waves refreshes only a banded smoother.
