# navier_stokes_preconditioners

Steady Navier-Stokes by Newton with FGMRES, block preconditioners of the Schur
complement (`mass`, `pcd`, `lsc`) and the velocity smoother (`schwarz`,
`jacobi`). Results are appended below, see "Recording results" in
`benchmarks/README.md`.

## Results

Numbers copied from the docstring of `benchmark_utils/navier_stokes.py`
("Measured in the former example (CPU)"). Date, machine and commit were not
recorded with them (former example
`compare_navier_stokes_preconditioners_2d.py`), backend `jax`; to be re-measured
with `make run_test` and appended with the full columns. Cells are
Newton steps / FGMRES iterations / time.

| date | machine | backend / precision | commit | command | row | cavity, Re 100 -> 400, 32x32 | cylinder 2D-1, Re 20, 20 282 DOFs |
|---|---|---|---|---|---|---|---|
| n/r | CPU | jax, n/r | n/r | former example | mass | 9 / 2 744 / 50.0 s | 5 / 2 062 / 90.8 s |
| n/r | CPU | jax, n/r | n/r | former example | pcd | 9 / 1 079 / 26.7 s | NO CONVERGENCE (20 / 11 461) |
| n/r | CPU | jax, n/r | n/r | former example | lsc | 9 / 393 / 16.1 s | 5 / 88 / 15.1 s |
| n/r | CPU | jax, n/r | n/r | former example | lsc, jacobi | NO CONVERGENCE (24 / 12 099) | 5 / 99 / 12.7 s |
| n/r | CPU | jax, n/r | n/r | former example | lsc, lu | 11 / 3 729 / 122.1 s | 5 / 80 / 17.6 s |

Accuracy: gap to Ghia 4.0e-3 and C_D within 4.4e-5 of the reference in every
converged row (the preconditioner changes the cost, not the solution).
