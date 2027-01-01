# nonlinear_approximation/approximation_spaces: design notes

Docstrings say what a space does; this file says why it is written that way.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Galerkin, collocation, interpolation spaces](notes/galerkin_and_collocation_spaces.md)

- `approximation_spaces.py`
- `collocation_approximation_spaces.py`
- Time-dependent collocation (`time_discrete_collocation_approximation_spaces.py`)
- `d dofs / d theta` of a Galerkin space: implicit, not `jacrev` (2026-10-08)
- `d dofs / d theta` of a collocation space (2026-10-08)
- `interpolation_approximation_spaces.py` (2026-11-06)
- Container location (2026-11-06)
- `DGProjectionApproximationSpace(project_function=None)` (2026-11-10)
- Interpolation spaces on cell lists with poles (2026-11-16)

### [Density flows, FBPINNs, ODE flows, shock fitting](notes/flows_and_fbpinns.md)

- Density flows (`densityflow_approximation_spaces.py`, `densityflowfields_approximation_spaces.py`, `densityflowbilevel_approximation_spaces.py`)
- FBPINNs (`finite_basis_approximation_spaces.py`)
- Discrete-ODE flows (`flow_approximation_spaces.py`)
- Shock fitting (`shock_fitting_approximation_spaces.py`, 2026-10-17)
- Density flows fitted on data (`densityflow_approximation_spaces.py`, 2026-11-12)
- Sub-flows fitted on whole trajectories (`densityflow_subflows.py`, 2026-11-18; adaptive windows)
- Sub-flow fit as a projection (`_project_sub_flow`, 2026-11-18)
- Fuse-PINN nodal overlap windows (`nodal_overlap_windows.py`, 2026-11-21)
