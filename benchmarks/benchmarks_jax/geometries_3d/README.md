# geometries_3d

Large 3D Laplacian: CG preconditioned by a V(2,2) multigrid of damped Jacobi on
Galerkin coarse levels, coarsest level by sparse LU (`coarse="sparse"`).
Script: `large_laplacian.py` (see its docstring). Results are appended below,
see "Recording results" in `benchmarks/README.md`.

## Results

Machine for all rows: Apple M3 Mac, 36 GB, CPU. Backend `jax`, float64. Commit
`75e846c96`. Run on 2026-11-27 (numbers from the docstring of
`large_laplacian.py` and the 3D Laplacian reference).

| date | space | n | DOFs | levels | set-up (s) | 1st solve (s) | solve (s) | CG its | rel. L2 error | peak memory | command |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-27 | Q3 | 44 | 2 352 637 | 3 | 3.4 | 2.4 | 0.71 | 6 | 8.5e-9 | 8.2 GB | `python large_laplacian.py --space lagrange-Q3 --n 44 --levels 3 --coarse sparse` |
| 2026-11-27 | Q3 | 40 | 1 771 561 | 4 | 3.0 | n/r | 0.49 | 6 | n/r | 2.7 GB | `python large_laplacian.py --space lagrange-Q3 --n 40 --levels 4 --coarse sparse` |
| 2026-11-27 | Q1 | 128 | 2 146 689 | 4 | 8.8 | n/r | 0.40 | 4 | 9.7e-5 | n/r | `python large_laplacian.py --n 128 --levels 4 --coarse sparse` |

n/r: not recorded. The command lines are the ones of the docstring with the
options of the row; the run itself was a session run, not a `make` target.
