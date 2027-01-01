# Shifted operators `A + sigma M` (`shifted.py`)

## One API for every discretisation (2026-11-16, P6)

User decision 2026-11-16: one solve for `A + sigma M`, `sigma = -omega^2 + i eps`, independent of
the discretisation; it receives the problem, the shift and a preconditioner factory. Design note:
`notes/shifted_operator_api_plan.md` (repo root). Doc: doc_math page 11.

- Why a factory `(problem, sigma_pc)` and not a preconditioner: the CSL cycle is built on ANOTHER
  operator than the solved one (`sigma + i eps`), the spline ASP on the positive part
  `A + |sigma| M`. The factory sees the problem, so it can rebuild at whatever shift it wants;
  the solve stays ignorant of the discretisation.
- Why the problem is `sigma -> scheme | ShiftedSystem`: a scheme covers the old paths (Lagrange
  two-field Helmholtz, Nedelec two-field Maxwell) with nothing new to write (read as
  `J x = -F(0)`, one Newton step of a linear problem); `pencil(K, M, lifting)` covers the real
  spline spaces, with K and M assembled once and `sigma` a traced leaf of the pytree
  `ShiftedSystem`. Measured: a second omega on the curved spline patch compiles 0 programs
  (test `test_the_spline_shifted_problem_with_lifted_data`).
- Why MINRES by default for the positive part: `A + sigma M` is real symmetric indefinite for real
  omega, the positive-part preconditioner symmetric positive definite (the ASP's multiplicative
  form is the symmetric product S D Pi D S). BiCGSTAB otherwise (complex two-field systems, CSL
  is not symmetric positive).
- Why `csl_multigrid` takes `|Im sigma_pc|`: `HelmholtzWeakForm` writes `Laplacian + kappa +
  i kappa_im`, so `A + sigma M` with `A = -Laplacian` means `kappa_im = -Im sigma`; the CSL damping
  must have the sign of the outgoing condition (`kappa_im = 2 k > 0` in the existing solver), so
  the factory takes the magnitude and the caller's sign of `eps` does not matter.
- Lifting: the vector spline containers impose only homogeneous traces
  (`VariablesVectorElement.dirichlet_values` refuses data: a face DOF is a moment). The lifting
  assembles with natural conditions and solves `free A free + held` (symmetric). The held values
  are the commuting projection's (`SplineDeRham.boundary_lifting`): on a boundary DOF they read only
  the trace. Measured on the curved patch p = 2 (H(curl), omega^2 = 5): L2 error 1.5e-2 / 3.4e-3 /
  8.4e-4 (n = 4 / 8 / 16, rate 2.1), H(div) the same; MINRES 16 / 16 / 16.
- Equality with the old paths: Lagrange Q1 Helmholtz (k = 10, 16 x 16) API = `shifted_laplacian_
  solver` (7 BiCGSTAB its both at the same absolute tolerance); Nedelec shifted Maxwell API = the
  `LinearKrylov(preconditioner=MG)` path (tests).
- The ASP factory shares the two H1 hierarchies across shifts (built at the first `|sigma|` or
  `tau_ref`): the vector auxiliary cycle on `alpha K0 + tau M0` keeps the reference tau; only the
  operator, its diagonal (combination of the stored diagonals of K and M, `_DIAGONALS`) and the
  Chebyshev bound change.
- `pencil(..., matrices=True)` (default, 2026-11-16): `K` and `M` become `MatrixLevel`s on their
  union pattern (explicit zeros kept), and `K x + sigma M x` is one gather and one sorted segment
  sum. Why: the spline containers' blocks are per-quadrature-point tables, and the first product
  of the block form (rhs of the lifting) peaked at +1 GB on JET H(curl) p = 2 n = 4 (footprint
  2.1 -> 1.1 GB). The product itself costs the same (3.6 ms at 36k DOFs, 1.08M nonzeros).
