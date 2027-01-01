# nonlinear_approximation/optimizers: design notes

Docstrings say what the optimizers do; this file says why.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Core and native optimizers, line search, schedules](notes/core_and_native_optimizers.md)

- Core optimizers (`optimizers.py`)
- Native optimizers (`native_optimizers.py`)
- Strong-Wolfe line search (`line_search.py`)
- Learning-rate schedules (`schedules.py`)
- `train_pytree` (2026-11-12)
- float32 parameters and the exponential floor (2026-11-24)
- L-BFGS resumed from another run; a zero step stores no pair (2026-11-27)

### [DSGNAR, ANaGRAM, RATATAM, losses, ENG systems](notes/natural_gradient_family.md)

- DSGNAR (`dsgnar.py`)
- ANaGRAM (`anagram.py`)
- RATATAM (`ratatam.py`)
- Losses (`losses.py`)
- One least-squares system for ENG and ANaGRAM (`scaled_system`, 2026-10-03)
- Matrix-free ENG on the shared system (2026-10-04)
- MFENG never ran its conjugate gradient (fixed 2026-10-08)
