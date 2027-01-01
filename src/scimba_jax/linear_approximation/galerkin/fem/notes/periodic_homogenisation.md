# Periodic homogenisation of linear elasticity

## No library module since 2026-11-21

`periodic_homogenisation.py` (`homogenise_elasticity`, its batched PCG
`_batched_pcg`, `_scheme`, `_multigrid`) is gone: a case lives in its example
(`examples_jax/fem/solve/classical_approach/elasticity/solve_3d_homogenisation_octet_truss.py`,
user API only), the model in `physical_models`. The general pieces stayed:
`mandel_basis` and `isotropic_mandel_stiffness` in
`physical_models/classical_weakform/linear_elasticity_weak_form.py`,
`mesh_node_dofs` in `basis/dof_map.py` (next to the periodic DOF maps). The
tests (`test_periodic_homogenisation.py`) and the benchmark
(`benchmarks_jax/homogenisation/benchmark_utils/octet.py`) solve the six cell
problems as the example does (`solve_pure_batch`, `LinearKrylov` + MG or
Jacobi). Same C_hom and iterations (0.0781 / 24 on the 0.15 mesh). The tests'
tolerance has an absolute floor 1e-14: a homogeneous cell has no load (1e-17)
and the report must say converged. The notes below are the history of the
removed module.

## `periodic_homogenisation.py` (2026-11-14, removed 2026-11-21)

- **Why the residual, not an integral.** `C_ab = (|Omega_s| E_a:C:E_b + g_a . u_b) / |Y|`
  with `g_a = R(0)` the scheme's residual of the strain `E_a` (the load of
  `LinearElasticityWeakForm(macro_strain=E_a)` is `-sigma(E_a):eps(v)`; the
  bilinear form is symmetric, so `int sigma(u_b):E_a = g_a . u_b`). No
  post-processing quadrature, so the same code serves any space that has
  `assembly_scheme()`. Checked exactly: homogeneous cell gives `C` to 1e-9,
  a solid slab stacked with void gives the closed form to 1e-8 (tests).
- **Nothing is pinned.** The periodic operator has the three translations in
  its kernel; the load is orthogonal to them, CG converges on the consistent
  system, and `eps(u)` ignores the translation. A pin would only add a
  Dirichlet row for nothing. (The multigrid's coarse LU lifts the kernel, see
  "Kernel" below.)
- **One compile for all strains (2026-11-20, 3db270dbc).** The strain was a
  numpy constant in the weak form (`aux_data`): six strains, six programs
  (about 4 s cold on the 3^3-cell box; 0.8 s each on the octet truss). It is
  now a traceable `xp` leaf of `LinearElasticityWeakForm` (`_macro_stress`):
  one program for the six, and a batch of strains under `vmap`. The example
  solves the six cell problems with the user API in one `solve_pure_batch`
  (`LinearKrylov` + the two-level MG): 1.40 s against 1.57 s for the batched
  PCG of `homogenise_elasticity` (`_batched_pcg`, kept for the tests and the
  benchmark), same C_hom and iterations.
- **Periodic DOF map by position, not by Gmsh's pairing.**
  `PeriodicUnstructuredNodalDofMap` (`basis/dof_map.py`) places the DOFs, wraps
  the periodic axes and merges the DOFs within `merge_tolerance` (1e-5 of the
  extent) by a k-d tree and connected components. Trap met: the twin nodes of
  an OCC-made periodic mesh are 3e-7 apart (the geometry tolerance), so a
  1e-8 tolerance silently leaves some faces unglued (a floppy, wrong cell
  with no error). Any mesh that has matching nodes on opposite faces works,
  not only Gmsh's.
- **Fluctuations returned (2026-11-14).** `info["solutions"]` holds the six
  periodic fluctuations `(6, n_dofs)` and `info["node_dof"]` the mesh corner
  node -> global DOF table, read from the DOF map's `DofTable.connectivity`
  (no re-pairing); twin nodes of opposite faces map to one DOF. Used by the
  octet-truss example's `--vtu` output.
- **Octet truss, measured (2026-11-14, `benchmarks_jax/homogenisation`, radii
  0.1 / 0.05, Q1 hexahedra).** EasyFEA Homog5 (TETRA4, 11112 cells): C11
  0.0798, C12 0.0339, C44 0.0669.

  | mesh_size | hexahedra | DOFs | C11 | C12 | C44 | CG its | s |
  |---|---|---|---|---|---|---|---|
  | 0.15 | 14016 | 55704 | 0.07814 | 0.03360 | 0.06585 | 3714 | 43 |
  | 0.12 | 19888 | 78204 | 0.07779 | 0.03344 | 0.06534 | 2533 | 44 |
  | 0.10 | 21336 | 84108 | 0.07848 | 0.03382 | 0.06594 | 2532 | 45 |
  | 0.07 | 35324 | 134742 | 0.07849 | 0.03396 | 0.06603 | 2670 | 74 |

  Finest against EasyFEA: C11 -1.6 %, C12 +0.2 %, C44 -1.3 %. Peak 2.9 GB for
  the 0.07 mesh; 0.05 (68k hexahedra) exceeded 5 GB (six element-matrix sets
  and CG state), not run. The radii are the ones of microgen's
  `test_octet.dat`; a single radius 0.1 gives C11 0.143 (twice too stiff), which
  is how the two-radius reading of that file was confirmed.
- **Multigrid, and why this route (2026-11-15).** The tet -> hex mesh has no
  coarser mesh that it refines, and none can be made by refining a gmsh mesh:
  the struts set the size (the two-radius cell meshes in about 10k hexahedra
  at any `mesh_size` from 0.3 down to 0.15, with `Algorithm3D=4`; the default
  Delaunay leaves the corner (1,1,1) unmeshed above 0.15, and the order-2 mesh
  fails gmsh's periodic high-order pairing). A nested hierarchy would then put
  10k hexahedra on its coarsest level. What is nested in the solved space is P1
  on the tetrahedra the mesh was split from: an affine field is in isoparametric
  Q1 on any trilinear hexahedron. So the coarse level is that P1 space
  (`transfer/sparse.py`: `simplex_coarse_transfer`, `galerkin_matrix_level`,
  `MatrixLevel`), the operator `P^T A P` (host scipy), about 1/16 of the DOFs,
  factorised densely by the `MG`. Gmsh smooths the split nodes after `refine`
  (centroids moved by up to 9e-3 at 0.3), so the parent tetrahedron is found
  topologically (the hexahedron's tet-vertex corner, then the deepest of the
  nearby tetrahedra holding it) and `P` takes clipped barycentric coordinates
  of the actual positions: nested to that smoothing, which the cycle does not
  notice.
- **Kernel.** The coarse P1 operator keeps the three translations in its
  kernel (P1 reproduces constants). `MG(coarse_kernel="constants")` factorises
  `A_0 + s Z Z^T`; the restricted residual is orthogonal to `Z` (`P Z_c` is a
  fine translation), so the coarse solve is exact on it with zero mean. The
  fine level stays singular and consistent, CG handles it as before.
- **Six strains, one solve.** `_batched_pcg` vmaps `cg_lax` over the six
  loads with one operator (the finest level's blocks) and one cycle; the stop
  is `||r_a|| <= rtol max_b ||b_b||`: with a per-member scale a load that
  vanishes by symmetry (in-plane shear of the slab test, 1e-17) asked for a
  residual below round-off and ran to the cap.
- **Smoother.** Chebyshev-Jacobi, degree 3, interval down to 0.1 of
  `lambda_max` (0.15 mesh, 6 strains): degree 2/0.3 35-38 iterations, 2/0.1
  29-31, 3/0.3 29-31, 3/0.1 23-25, 4/0.1 21-23; the solve time is flat at
  3.4-3.7 s from degree 2 on, 3/0.1 is the cheapest.
- **Limit.** Two levels: the coarse level grows with the mesh and is a dense
  LU (rule 6). At 0.07 it has about 9k DOFs (0.65 GB); the 0.05 mesh would
  need a third level (a coarser tetrahedral mesh, not nested, or an algebraic
  coarsening), not done.
- **Nested hierarchies too.** A `MeshHierarchy` given as `mesh`
  (`unstructured_mesh_hierarchy` of a coarse cell) gives the geometric cycle
  through `build_hierarchy_nested` (Galerkin levels): the tests' structured
  cells use it.

## `gmsh_hex_octet_truss` (meshes, 2026-11-14)

See `meshes/NOTES.md`, "Gmsh files".
