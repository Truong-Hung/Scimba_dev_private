# solvers/schwarz: Sweep colours, stars, symmetric sweeps

Themed part of the design notes of this folder (index: `../NOTES.md`). Sections are verbatim, in chronological order.

## Sweep colours (`sweep_colours`, 2026-10-23)
- `"overlap"` (default, the historical one): two patches of a colour share no
  DOF, but may be coupled through `A`, so a colour is a block Jacobi. On the
  RT stars that halves the sweep: 3 colours, 0.40 at 8 x 8 and 0.75 at
  16 x 16 (degrading with h). `"coupling"` (the probing colouring): two
  patches of a colour share no coupling, a true Gauss-Seidel over patches:
  11 colours, 0.018 at 16 x 16. Per matvec 0.976 against 0.913.
- On SIPG face patches the overlap colours stay the better choice per
  matvec: 4 colours 0.116 against 10 colours 0.078 (0.874 against 0.938 per
  matvec); cells: 7 colours 0.027, 8 colours 0.024. Hence the default.

## High contrast (validation 3, 2026-10-23)
- `-div(kappa grad u) = f` on 32 x 32 Q1, 4 x 4 subdomains, overlap 1,
  `kappa` = contrast on one-cell channels across the interfaces
  (`test_schwarz.py::_channels`). CG iterations to 1e-8, contrast 1 / 1e2 /
  1e4 / 1e6: CG alone 60 / 285 / 979 / 1728, one level 22 / 36 / 43 / 48,
  two levels (geometric) 16 / 25 / 28 / 28.
- Horizontal stripes aligned with the subdomain rows are not a hard case
  (two levels 16 / 21 / 21 / 22): the channels must cross the interfaces.
- The geometric coarse space is not robust (+75 %): the bench GenEO (a
  spectral coarse space from local generalized eigenproblems) will be
  measured on.

## A sweep from zero (2026-10-24)
- As a preconditioner the multiplicative sweep starts from zero: its first
  residual is the right-hand side, one operator application saved per sweep
  (4 colours at k = 160: 15.75 -> 14.97 ms, the same operator).

## Stars of a rule (multiplicative sweep, 2026-11-09)
- A patch rule may define `stars(scheme) -> (blocks, border)`; `Schwarz._topology` then keeps them
  as `patchset.stars` (multiplicative combination, when the `Subdomains` stars do not apply) and
  `_setup` adds their bordered banded LU to the state (`sizes` of length 3). `_sweep` does one more
  step after the colours (first in the adjoint sweep, transposed solve). Additive and restricted
  paths unchanged; a rule without `stars` is unchanged.
- Why: plasma `CellColumns(apart=True)` takes the pole's DOF out of its strips (it forced one sweep
  colour per strip around the axis: 67 -> 13 groups, JET g1 Q2) and gives it back as one star (the
  cap cells at the axis grown by the halo). Without the star the slow mode sat at the pole (99.7%
  of its energy), contraction 0.78; with it 0.20. JET Q2 its r1 / r2 / r3 / chain r4: g1 9 / 9 / 21
  / 22, c0 11 / 10 / 15 / 15; r3 solve 22.9 -> 7.8 s, Schwarz set-up 10.7 -> 4.1 s. Compiles +4
  (the star solver), constant in the size. doc_math page 5, section 5.

## Sweep by colour groups (`SweepGroups`, 2026-11-09)
- The multiplicative sweep's default layout for dense inverses: one array set
  per colour (no slice of a stacked array, each colour at its own width, the
  weights folded into the inverses) and, for a concrete symmetric operator,
  local residuals read off its rows (`local.patch_rows`, `local_residual=True`).
  `_colour_groups` (above) still serves the stacked layout: traced set-ups,
  banded / LU / Kronecker solvers, and non-local sweeps beyond
  `UNROLL_COLOURS`. Measurements, cost model and traps: solvers NOTES, "Sweep
  by colour groups". JET Q2 r3 warm solve 6.0 -> 1.4 s (21 its), same
  iterations and compile counts.

## Symmetric sweep as a CG preconditioner (2026-11-12)
- Showcase campaign (ITER aligned mesh to the wall, Lagrange Q2 C0, Schwarz alone as the CG
  preconditioner, `CellColumns(apart=True)`, multiplicative, `local_solver="auto"`): one level
  54 / 165 its at refine 1 / 2, and at refine 3 (118k DOFs) CG stalled at 1.35e-6 after 5000
  its (tol 1e-10, 544 s) with an L2 error already equal to the multigrid's.
- Cause, measured: `build` applied ONE forward sweep, `F`, which is not symmetric:
  `|<F x, y> - <x, F y>| / |<F x, y>|` = 2.5 % at refine 1 (0.4 % with GDSW), `<x, F x>` > 0.
  CG with a non-symmetric preconditioner loses the conjugacy of its directions. The local solves
  are not involved: the symmetrised operator below is symmetric to 1e-13.
- Fix: `SchwarzOperator.symmetric`, the forward sweep then the adjoint one from its result,
  `S = F + B (I - A F)` (`B` the existing backward sweep, colours reversed and local solves
  transposed; `S = F + F^T - F^T A F` for a symmetric `A`, the V-cycle's pre/post pair; `S^T` is
  the same construction on `A^T`). With a coarse space the hybrid correction wraps `S`.
  `krylov.preconditioner_for` hands it to CG (`"lax"`) and MINRES, in `linear_solve` and in the
  adjoint solve; BiCGStab / GMRES / FGMRES / FCG keep `F` (half the cost). MG smoother unchanged.
- Frozen (host set-up), refine 3, random right-hand side, CG 1e-10: asymmetry of `F` 4.6 %
  (GDSW 0.7 %), `S` 1.9e-13; one level `F` 400 its unconverged (4.6e-7), `S` 78; GDSW `F` 53,
  `S` 30.
- Additive instead (refine 1, random right-hand side, CG 1e-10): one level 131 its, with the
  multiplicity scaling 142; with GDSW 53 / 59; symmetric multiplicative 26 (GDSW 14), forward 81
  (GDSW 23).

## The patch products under a vmap of right-hand sides (2026-11-27)

- `batched_matvec` writes `data[i] @ r[i]` for `16 <= w <= 512` as a product
  and a sum (one fused reduction, faster than XLA's batched matrix-vector
  product, 2026-11-09). Under a `vmap` of the right-hand sides alone (the
  shots of one frequency in scimba-waves' FWI share the cycle), the product
  broadcasts `data` to every member, and in the large programs XLA
  materialised it: one objective+gradient of the FEM Q2 32^2 survey (21
  shots) had 1 GB of XLA temporaries per frequency (9.1 GB for 9), the DG P3
  reference `f64[shots, lines, w, w]` (scimba-waves NOTES). A
  `jax.custom_batching.custom_vmap` rule now contracts a batched `r` with an
  unbatched `data` as one `einsum` (`bij,sbj->sbi`, a matrix of right-hand
  sides per patch: no copy of `data`); a batched `data` keeps the product per
  member. The 9-frequency objective+gradient: 9.1 -> 2.3 GB of temporaries,
  the camembert's 0.68 s unchanged. Small programs fused the product without
  a copy before as after (the scimba test checks the values and the bound;
  the waves test `test_the_shots_do_not_copy_the_line_inverses` fails
  without the rule: 11.5 MB a shot).
