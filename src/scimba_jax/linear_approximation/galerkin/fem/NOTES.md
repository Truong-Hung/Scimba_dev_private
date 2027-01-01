# galerkin/fem: design notes

Decisions, measurements, traps and refuted leads behind the CG-FEM code.
Docstrings say what a function does; this file says why. See also
`../NOTES.md` for what FE and DG share.

## Index (split into `notes/`)

This file is the index of the design notes. The full text lives in themed files under `notes/`; sections are verbatim and in chronological order within each file. New decisions go to the themed file that fits (or a new one), then one line below.

Current state: read the latest dated section of the theme you touch. Open items: search `notes/` for "Not done", "Open" or "TODO".

### [Elliptic FE, saddle, mono-space, block, container, time schemes, HB](notes/elliptic_schemes.md)

- The scheme (`elliptic_fe_scheme.py`)
- elliptic_saddle_scheme.py
- elliptic_fe_scheme_mono_space.py
- block_structured_fe_scheme.py
- conforming_block_fe_scheme.py
- time_discrete_fe_scheme.py
- Hermite-Bezier spaces in the FE schemes (2026-10-26)
- Multi-space container (`conforming_multi_space_scheme.py`, 2026-11-18)
- Interface flux in the element blocks: face blocks and triplets (2026-11-18)
  - Face terms on a multi-space container: H(div) x L2 Stokes (2026-11-18)

### [Fast assembly, sum factorisation, set-up programs, plans](notes/assembly_and_factorisation.md)

- fast_assembly.py
- tensor_assembly.py: sum-factorised rows of a tensor basis (2026-10-23)
- `_concrete_copy`: numpy stand-ins (2026-10-04)
- sum_factorisation.py: factorised operators of tensor spaces (2026-10-26)
- The plan prepared outside the trace (2026-10-29)
- Fast diagonalisation data: held indices at eigenvalue -1 (2026-10-30)
- Order-2 forms in 3D: factorised or element matrices (2026-10-30)
- Memory of a 3D hierarchy (2026-10-31)
- A product of one tensor family is sum-factorised (2026-10-31)
- Set-up programs per patch shape, removed (2026-11-06)
- Set-up programs independent of the level (2026-11-07, perf pass 4)
- Stable plans' probe shared by the container (`_shared_kept`, 2026-11-07, perf pass 4)
- Declared linear operator: no copies of the element blocks (2026-11-12)
- Element matrices of a tensor space (`factorised_blocks_and_rows`, 2026-11-12)
- Componentwise forms on a vector element (`_point_flux_body`, 2026-11-14)
- Audit issues of the assembly engines, checked (zero patterns keyed by the points, tensor fallback, 2026-11-18)
- `N_s` in forward mode when the test jet is short (`_point_flux_body`, 2026-11-28)
- Tried for DG systems: interior faces by jets (2026-11-28, not kept)

### [Dirichlet data, lifting, boundary forms, geometry](notes/dirichlet_data_and_containers.md)

- Nonlocal boundary terms through a weighted extraction (2026-10-30)
- `with_geometry` with new maps (2026-10-31)
- Container Dirichlet data: once per residual (2026-10-31)
- Container Dirichlet data, batched (2026-10-31)
- `galerkin_projector`: Dirichlet blends composed (2026-10-31)
- Boundary forms: `h = |K| / |F|`, as DG (2026-10-31)
- Dirichlet data collocated in the glued space (2026-11-04)
- Dirichlet lifting program size and the JAX version (2026-11-05)
- Mono-patch Dirichlet data collocated (2026-11-05)

### [Periodic homogenisation](notes/periodic_homogenisation.md)

- Mandel stiffness from the residual (2026-11-14); the case module removed, the study is the octet-truss example on the user API (2026-11-21)
- Batched six-strain solve, two-level multigrid with P1 on the split tetrahedra (2026-11-15)

### [Global closure](notes/global_closure.md)

- `ClosedScheme`: `u = u_h + g`, `g` on `W` (`ClosureOp`), `gamma = mask * G(alpha)`; fixed point then composite Newton, costs and engines (2026-11-20)

### [Reasons moved from private docstrings](notes/private_docstring_reasons.md)

- One section per function, 2026-11-18

### Batched element product (`utils/batched_bricks.element_apply`, merged 2026-11-29)

- `_block_apply` of a mono-space scheme with ONE plain per-cell block goes through `element_apply`, a
  `custom_vmap` brick (block path when only the vector is batched; JAX only, the plain product on torch;
  `batched_bricks.ENABLED = False` restores the former path). Merged from `exp/vmap-block-mg` (2026-11-21).
- `SumFactorisedOperator` and `StencilBlock` blocks keep their own products: the experiment predated
  `StencilBlock`, and sending one to the brick failed (`'StencilBlock' object has no attribute 'size'`,
  8 tests in 5 files) until the dispatch excluded it.
