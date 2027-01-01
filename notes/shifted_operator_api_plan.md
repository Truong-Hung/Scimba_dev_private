# One shifted-operator API for H1 / H(curl) / H(div) (P6 design note, 2026-11-16)

User decisions of 2026-11-16 (brief P6): one API for `A + sigma M`, `sigma = -omega^2 + i eps`,
independent of the discretisation (Lagrange / Nedelec / RT or spline de Rham). It receives the
problem (weak form + BCs), the shift and a preconditioner factory, nothing else. Old calls keep
working. Chebyshev degree stays 3 by default.

## 1. Signature (new module `linear_approximation/solvers/shifted.py`)

```python
u, report = solve_shifted(problem, shift, preconditioner, eps=0.0,
                          krylov=None, tol=1e-8, max_iter=500)
```

- `problem: sigma -> scheme | ShiftedSystem`: the discrete `A + sigma M` with its boundary
  conditions (`sigma` real, or complex when the discretisation holds `E_re + i E_im`).
  A scheme is read as `J x = -F(0)` (`system_of(scheme)`: any linear scheme, mono-domain or
  container), so the problem is just "build my scheme at this shift".
- `shift`: `sigma` of the solved operator (`-omega^2`, or complex for a lossy medium).
- `preconditioner: (problem, sigma_pc) -> AbstractPreconditioner | (r -> e)`, called once with
  `sigma_pc = shift + 1j * eps` (`eps = 0`: the shift itself). The factory decides what it
  inverts.
- `krylov`: `None` picks MINRES for a real problem with a symmetric preconditioner (the
  positive-part case), BiCGSTAB otherwise; any name of `krylov.linear_solve`.
- `report`: iterations, residual, the preconditioner (to reuse).

Two helpers build problems without reassembly for every shift:

- `ShiftedSystem(matvec, rhs, finish, n_dofs)`: a flat linear system; `finish(x)` returns the
  DOFs (adds the lifting back).
- `pencil(stiffness, mass, lifting=None)`: `sigma -> K + sigma M` from two linear schemes
  assembled ONCE (any discretisation). The source sits in the stiffness scheme. A batch over
  `omega` is then a loop over a traced scalar: nothing reassembled, nothing recompiled.
- `Lifting(held, values)`: inhomogeneous essential data by lifting. The schemes are built with
  NATURAL conditions; the solved operator is `free A free + held` and the right-hand side
  `free (b - A g)`, `g` the lifting (zero off `held`). One assembly, no special Dirichlet path.

## 2. How each discretisation plugs in

| discretisation | problem(sigma) | factory | inside the MG |
|---|---|---|---|
| Lagrange H1 Helmholtz (CSL) | `scheme_factory(n, kappa=-Re sigma, kappa_im=-Im sigma)` | `csl_multigrid(scheme_factory, n_cells, ...)`: the existing two-level CSL V-cycle on `problem(sigma_pc)`, smoother and hierarchy builder now passable | point Jacobi (as today) or any smoother |
| Nedelec H(curl) Maxwell | `MaxwellWeakForm(k0, shift=s)` scheme (two fields Re/Im) | `multigrid_factory(lambda sigma: MG(hierarchy(sigma), HiptmairSmoother(...), own_operator=True))` | Re/Im coupled: `node_block_inverse` (impedance walls) |
| spline H(curl) / H(div) (de Rham, multipatch, JET) | `pencil(K, M, lifting)` with `HodgeWeakForm(alpha=1 or c^2(x), tau=None)` and the vector mass | `spline_asp_factory(layout, p, kind, n, levels, alpha)`: the ASP built on the POSITIVE part `A + abs(sigma) M`, reused as is | strips / closures H1 cycles, Chebyshev 3 |
| spline H1 | `pencil(K0, M0, lifting)` | `positive_part(any H1 MG factory)` | `CellStrips` |

`positive_part(factory)` turns any SPD factory into one for the shifted operator by building it
at `abs(sigma)`: the default for splines (a few more Krylov iterations than a Re/Im-coupled
smoother, MINRES since `A + sigma M` is real symmetric indefinite for real `omega`). The ASP's two
H1 hierarchies are built once per (layout, alpha, tau_ref) and shared across the shifts: a new
`omega` re-measures only the smoother bound (one jitted power iteration, same program).

Inhomogeneous vector data on the spline spaces (step 2): `SplineDeRham.boundary_lifting(kind, f)`
returns `Lifting(boundary_dofs(kind), Pi_k f restricted there)`. The commuting projection is a
local, trace-preserving projection: on the boundary DOFs it is the histopolation of `n x E`
(H(curl)) or `u . n` (H(div)) on the boundary edges (interior DOFs are discarded), so the error
keeps the order of `Pi_k`.

## 3. What changes in helmholtz.py

- `shifted_laplacian_preconditioner(..., hierarchy_builder=build_hierarchy_structured)`: the
  hierarchy is no longer hard-wired (the smoother already was a keyword). Defaults unchanged, so
  every existing call, test, example and benchmark is bit-identical.
- New `csl_multigrid(scheme_factory, n_cells, eps_of=None, **kwargs)`: the factory form of the
  same cycle for `solve_shifted`. `shifted_laplacian_solver`, `WithShift`,
  `RelinearisedShiftedLaplacian` unchanged.

## 4. Backward compatibility

Nothing removed or renamed. `MaxwellWeakForm(shift=...)`, `MG(operator_of=...)`,
`node_block_inverse`, `spline_auxiliary_space(...)` keep their signatures. `spline_auxiliary_space`
gains optional `matvec=` / `diagonal=` (the operator need not be a container: the pencil's
`K + abs(sigma) M`).

## 5. Tests (unit, each < 5 s where possible)

1. Lagrange Q1 Helmholtz: `solve_shifted` + `csl_multigrid` = `shifted_laplacian_solver`
   (same iterations, same solution).
2. Nedelec shifted Maxwell (gmsh hierarchy of `test_multigrid_maxwell.py`): via the API equals the
   old `scheme.solve(LinearKrylov(preconditioner=MG))` path.
3. Spline H(curl) / H(div) on a synthetic curved patch: lifting reproduces `Pi_k u*` on the
   boundary, the manufactured shifted problem converges, a second `omega` compiles 0 programs.

## 6. Open (not in P6)

Re/Im-coupled relaxation for splines (impedance walls on spline spaces), the ASP with coefficient
FIELDS in its auxiliary forms (the Galbrun `c^2(psi)` uses its mean in the auxiliary cycles).

## 7. Status (2026-11-16 evening)

- Steps 1-3 DONE (1718b54fe, b5615456c): `solve_shifted`, `pencil`, `Lifting`, factories, spline
  boundary lifting, ASP auxiliary cycle weighted by a coefficient field, doc_math page 11.
- Found on JET and fixed: `pencil(matrices=True)` keeps K and M as sparse matrices on one pattern,
  K + sigma M one product (8512d5d3b); `pencil` takes scheme builders, one container alive at a
  time (eb7df1114, set-up peak p = 2 n = 8 7.2 -> 5.9 GB); the ASP's `Pi` grouped by orientation
  (707cf05aa, one ASP apply 306 -> 130 ms at 36k DOFs); page 11 updated (453fb1e68).
- Step 4 DONE except n = 8 (plasma a11e732, `benchmarks/spline_shifted_flux`, example
  `examples/time_harmonic/jet_time_harmonic.py`, plasma doc_math page 13): Maxwell H(curl) and
  Galbrun H(div) on JET, u* = grad phi + rot psi, lifted data, omega below / above the first
  resonance. Curl curl: 1366 zero eigenvalues = dim grad H1_0 (no spurious mode). L2 rates 2.4
  (p = 2), 3.9 (p = 3) at n = 2 -> 4. MINRES 26-31 below, 42-50 above; positive part alone 13-15;
  a new omega 0 programs. Galbrun c^2(psi), r = 10 / 100: field weighting 36 / 55 its below
  (n = 4) against 90 / 333 with the mean.
- Open: p = 2 n = 8 passes 6 GB in the first solve (H1 fine levels of the ASP as sparse matrices
  after set-up: needs constrained DOFs on `MatrixLevel`); `Pi` / `Pi^T` cost two H1 cycles per ASP
  apply; no point evaluation on vector spline containers; Re/Im-coupled relaxation for splines and
  impedance walls (section 6); the eigenvalue convergence study (`shifted_flux.py maxwell eigen`)
  not run.
