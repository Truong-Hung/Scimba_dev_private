# linear_approximation/basis: design notes

Docstrings say what the code does; this file says why it is written that way.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Shared interface, analytic bases, DOF maps, kernels, periodic factor](notes/interface_and_analytic_bases.md)

- Shared interface (`general_bases.py`)
- Analytic bases (`analytic_bases.py`)
- DOF maps (`dof_map.py`)
- Discrete gradient (`derham.py`)
- Kernels (`kernel_basis.py`, `kernel_function.py`)
- Random-network bases (`random_network_basis.py`)
- Cell families of the local bases (2026-11-06)
- Periodic Lagrange factor (`PeriodicLagrangeDofMap`, 2026-11-12)
- Reference tables as one compiled program each (2026-11-16)
- `lagrange_basis` / `lagrange_space` factories (2026-11-18)
- Near-duplicates unified: one renumbering, moment maps, point bases (2026-11-18)

### [Fourier modes, products with the toroidal direction, tensor factors](notes/fourier_and_products.md)

- Section x Fourier modes (`fourier_basis.py`, `tensor_dof_map.py`, 2026-10-23)
- Products: a C^1 section x the toroidal direction (2026-10-29, plan step S7)
- 1D factors of the tensor bases (`tensor_factors.py`, 2026-10-26)
- S7 options: polar disk x Fourier, frame E x Fourier (2026-10-30)
- FE product sequence: section x periodic factor, moment projections (2026-11-24)

### [Hermite-Bezier, extraction, continuity, vertex frames, poles](notes/hermite_bezier_elements.md)

- Hermite-Bezier C^n elements (`hermite_bezier.py`, 2026-10-26)
- Extraction operator (`extraction.py`, 2026-10-26, plan step S0)
- Continuity constraints and the generic builder (`continuity.py`, 2026-10-26, S3)
- Singular points (`singular_points.py`, 2026-10-28, plan step S9)
- Vertex frames (`vertex_extraction.py`, 2026-10-26)
- Boundary DOF positions under a trace (2026-10-28)
- Refining a vertex-frame mesh (2026-10-30, plan 2.7)
- C^1 pole of the vertex-frame HB elements (`poles=`, 2026-11-03, branch feat/hb-pole)
- Constraint rows in few calls (`continuity.py`, 2026-11-07, perf pass 4)
- "Same curve" tolerance of the interface matching (`SAME_CURVE_TOL`, 2026-11-08)
- HB on a cell list (`hermite_bezier_cells.py`, 2026-11-08)

### [Differentiable geometry through a weighted E](notes/differentiable_geometry.md)

- Differentiable geometry through a weighted E (2026-10-31, plan Q5)
- Traced weights of the generic builder (`traced_continuity.py`, 2026-10-31, Q5)
- Dirichlet data of parametric HB through a map: Taylor arithmetic (2026-10-31)

### [Spline de Rham (1D, patch, multipatch, rationalisation)](notes/splines_de_rham.md)

- Spline de Rham, 1D layer and single-patch gaps (`spline_1d.py`, 2026-11-13, phase P1)
- One non-uniform patch (`spline_patch.py`, `mapping/reparametrised.py`, 2026-11-13, phase P2)
- Multipatch spline de Rham (`spline_multipatch.py`, 2026-11-13, phase P3)
- Spline rationalisation (2026-11-13): the 1D pieces live in `scimba_jax.splines`
- One program for every patch: dynamic breaks and the cell family (2026-11-14, P3 item 6)
- Vector H1 member and the spline Stokes pair (`saddle_container`, 2026-11-18), and the H(div) x L2 pair
- Valence-5 inf-sup, the H(div) velocity container (`sigma=`), levels by break removal (2026-11-18)
- 3D toroidal product `ToroidalSplineDeRham` and the frequency cycles (2026-11-18, P7)

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18
