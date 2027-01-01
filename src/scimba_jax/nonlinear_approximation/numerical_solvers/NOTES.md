# nonlinear_approximation/numerical_solvers: design notes

Docstrings say what the projectors and solvers do; this file says why.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Projectors, partition, evaluator, cleanups](notes/projectors.md)

- `Projector` (`projectors.py`)
- Partition of the parameters (`partition_parameters.py`)
- `Evaluator` (`evaluators.py`)
- Unknown options are refused (`Projector.__init__`, 2026-10-03)
- Right-hand side of the wrong size (`Evaluator.evaluate_rhs_physical_residual`, 2026-10-03)
- Cleanup of 2026-10-04
- Projectors built alike, new data: no recompilation (2026-11-20)
- Persistent warm state across calls, and trial points chained (2026-11-27, FWI)

### [Batched and multi-time projectors](notes/batched_and_multitime_projectors.md)

- Batched projectors (`batched_projectors.py`, 2026-11-04)
- `DiscreteBatchedProjector` (`discrete_batched_projectors.py`, ex `NOProjector`)
- `ContinuousBatchedProjector` (`continuous_batched_projectors.py`, ex `PhysicNOProjector`)
- Forward or reverse mode for the rows (`rows_jacobian`, 2026-11-29)
- `MultiTimeProjector` (`multi_time_projector.py`)
- `MultiTimeProjectorScan` (`multi_time_projector_scan.py`): experimental

### [Ensemble PINNs, discrete PINNs](notes/pinns_and_semi_lagrangian.md)

- `EnsemblePINNProjector` (`ensemble_projectors.py`)
- `DiscretePINN` (`discrete_pinns.py`)
