# helmholtz_shifted_laplacian

Helmholtz `Delta u + k^2 u = f` by BiCGSTAB alone or preconditioned by one
multigrid V-cycle on the complex shifted Laplacian (`shifted_laplacian_solver`,
`eps = 2 k(x)`). Datasets `homogeneous`, `heterogeneous`. Results are appended
below, see "Recording results" in `benchmarks/README.md`.

## Results

Numbers copied from the docstring of `benchmark_utils/helmholtz.py`
("Measured in the former examples (CPU)"). Date, machine and commit were not
recorded with them (former examples `compare_helmholtz_shifted_laplacian_precond*`),
backend `jax`; the table is to be re-measured with `make run_test` and
appended with the full columns.

| date | machine | backend / precision | commit | command | row | homogeneous, k = 100, 160^2 | heterogeneous 20/40, 64^2 |
|---|---|---|---|---|---|---|---|
| n/r | CPU | jax, n/r | n/r | former examples | BiCGSTAB alone | no convergence | diverges (residual 30.6) |
| n/r | CPU | jax, n/r | n/r | former examples | CSL + MG, eps = 2k | 35-37 iter., ~6 s | 10 iter., 2.7e-9 |
| n/r | CPU | jax, n/r | n/r | former examples | CSL + MG, 4 sources | 6.7 s against 5.9 s for one | n/a |

Accuracy: the heterogeneous solution agreed with a dense direct solve to 1.4e-9,
the batched ones with the single solves to 5e-9. The lessons (additive O(k)
shift, two levels) are in the docstring.
