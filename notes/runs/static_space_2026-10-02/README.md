# Measurement scripts of the fast Galerkin path (`EllipticFEscheme_fast`)

Results and conclusions: `notes/static_space_plan.md`, section 14. All scripts compare
`EllipticFEscheme` (general path) with `EllipticFEscheme_fast`; run them from the repository
root unless stated otherwise.

Prototypes (pure JAX, before the library code):

- `dce.py`, `probe_sys.py`, `jetprobe.py`, `jetprobe_bench.py`: jet probes, extraction of the
  pointwise flux, structure of D.
- `scimba_probe.py`: the probe through the real scimba weak forms.
- `blocks.py`, `learned_basis.py`: block contractions by field, learned basis.

Benchmarks of the library code:

- `first_bench.py`, `general_bench.py`, `solve_bench.py`: assembly and solves, 2D Q1/Q2.
- `bench_nd.py DIM ORDER N`: assembly and CG solve on Q_k, uniform and stretched meshes.
- `bench_multisource.py ORDER N`: several right-hand sides on one operator.
- `bench_apply.py`, `bench_apply_meshes.py`, `bench_matfree.py`: cost of one operator
  application, measured in a compiled loop (blocks, routing gather, ELL, float32, shared block,
  matrix-free).
- `mg_bench.py`, `mg_setup_split.py`: run from `benchmarks/benchmarks_jax/geometries_2d`
  (multigrid-preconditioned solves, setup breakdown).
- `csl_bench.py`: run from `benchmarks/benchmarks_jax/helmholtz_shifted_laplacian`.
- `bench_multispace.py N`: multi-space Taylor-Hood assembly (Stokes, Navier-Stokes).
- `ns_cavity_bench.py general|fast`: lid-driven cavity, Newton-Krylov with the block Schur
  preconditioner rebuilt at every Newton step.
- `mhd_bench.py`, `mhd_profile.py`, `mhd_full.py`: reduced MHD current hole (200 steps, profile
  of the setup, full run with the time of every chunk).
- `bench_vector_elements.py N`: Raviart-Thomas and Nedelec (orders 0 and 1) assembly.
- `bench_fe_projector.py`: FE classical projector, former dense mass solve against the
  matrix-free Jacobi-PCG (iterations, gap, time, XLA temporary memory), 2D Q1/Q2 at 32² and 128².
