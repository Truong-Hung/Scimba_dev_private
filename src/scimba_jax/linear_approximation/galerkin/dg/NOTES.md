# galerkin/dg: design notes

Decisions, measurements, traps and refuted leads behind the DG code. Docstrings
say what a function does; this file says why it is written that way. Add an
entry when a choice cost a debugging session or a measurement.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Fluxes, elliptic DG scheme, preconditioners](notes/fluxes_and_elliptic_scheme.md)

- Fluxes (`flux.py`)
- The scheme (`elliptic_dg_scheme.py`)
- The one-space scheme (`elliptic_dg_scheme_mono_space.py`)
- Preconditioners (`preconditioner.py`)
- `StokesDGFlux(h=None)` (2026-10-31)
- Working memory of the block assembly (`BLOCK_BYTES`, 2026-11-27)

### [Block, time, periodic DG, artificial viscosity, interface flux](notes/other_dg_schemes.md)

- block_structured_dg_scheme.py
- time_discrete_dg_scheme.py
- periodic_dg_scheme.py
- artificial_viscosity.py
- limiters.py (positivity limiter, `limiter=`, 2026-11-28; closed-form pressure crossing)
- Profile of the 2D Euler examples; Riemann Q1 with viscosity and limiter (2026-11-28)
- interface_flux.py

## NIPG penalty scaled by n^T {A} n; missing flux fields named (2026-11-13)
- `NIPGFlux` penalised with `sigma/h` while `SIPGFlux` uses
  `sigma/h * n^T {A} n` (interior and boundary), so the two differed for an
  anisotropic `A`. NIPG now has the same factor. For `A = I` the factor is 1:
  every existing NIPG test and example (guide test `theta=-1` against NIPG,
  A = I) is unchanged, no expected value moved; only an anisotropic NIPG
  problem changes, towards the SIPG penalty. Tests:
  `test_nipg_flux_penalty.py`.
- The fluxes read `fields["A"]`, `fields["D"]`, `fields["h_face"]` through
  `_field`, whose `KeyError` names the missing field, where it comes from and
  the fields present (`A` from the model's `get_fields()`, `h_face` from the DG
  assembly).

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18
