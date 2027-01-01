# Fourier modes in the toroidal direction (plan, 2026-10-23)

Asked for: tokamaks without a full 3D mesh. A 2D poloidal mesh in (R, Z), FE
or DG bases on it, Fourier modes as the basis in the toroidal angle phi, and
a global quadrature in phi. Validated on the tokamak cases of
scimba-plasma-dev. This is also the space the mode-block (JOREK-like)
preconditioner of the Schwarz plan works on (`schwarz_dd_plan.md`, test 4).

## Principle

The space is a tensor product: one cell in phi, a global basis there,

    u_h(R, Z, phi) = sum_i sum_m  u_{i,m}  w_i(R, Z) f_m(phi),
    f = (1, cos phi, sin phi, ..., cos N phi, sin N phi)     (real modes)

and a quadrature that is the product of the section's rule and a uniform
rule of M >= 2N + 1 points in phi (exact for the trigonometric products the
forms meet up to degree 2N; M is a parameter, so a non-linear or
phi-dependent coefficient can be over-integrated, i.e. de-aliased).

Nothing in the schemes changes: they read values and gradients of a basis at
quadrature points and integrate. Written once on the existing tensor
machinery (`tensor_mesh`, `TensorBasis`, the generic assembly), so FEM and DG
both get it. The fast paths (mode decoupling, FFT in phi) come after, as
specialisations, only where measured to matter.

Coordinates: computational (R, Z, phi) with an identity product map, the
metric in the weak forms (Laplacian: `A = diag(R, R, 1/R)`, measure `R`).
`torus_map` stays the 3D reference to compare against, not the way in.

## What exists (survey of 2026-10-23)

- `tensor_mesh(mesh_a, mesh_b, ...)` (`meshes/tensor_mesh.py:324`): product
  meshes, structured x structured and unstructured x anything; ONE quadrature
  rule for every axis (`UnitSquareTensorized(dim, order=max(orders))`).
- `TensorBasis` (`basis/tensor_basis.py`): `phi_i(x) psi_j(v)`, scalar
  factors (DG projection only).
- `AnalyticBasis` / `LocalBasis` with `local_basis(coords, i, mesh, ...)`;
  `plane_wave_basis` is the template of a trigonometric local basis.
- Schemes: `EllipticFEscheme` / `EllipticDGscheme` read `basis_values`,
  `mesh._local_weights_points`, AD gradients: basis-agnostic.
- FE needs a `DofMap.build() -> DofTable(connectivity, signs, n_dofs, ...)`
  plus `boundary_dofs(name)` / `boundary_dof_positions`.
- Plasma: `meshes/torus.py` (`toroidal_angle`, `torus_map`,
  `circular_tokamak`, `jet_tokamak`: full 3D references), `wall_mesh`,
  `equilibrium/galerkin.py` (`A = I/R`), `diffaniso_tokamak.py` (3D
  anisotropic diffusion along B, strong form, PINNs), reduced MHD (2D, n = 0).

Gaps:
1. `TensorBasis` splits the cell index with `unravel_index` over `n_cells`;
   an unstructured section reports `n_cells = [n_total]` and raises. Use the
   flat split `divmod(c, n_b)` (the `_unstructured_product` ordering).
2. `TensorBasis` is written with `jax`/`jnp`: to the `scimba` hat.
3. No Fourier basis, no uniform periodic quadrature, no per-axis product rule.
4. No tensor DOF map for FE.
5. The phi end faces (phi = 0, 2 pi) of a one-cell product are boundary
   faces today; with a periodic basis they must not be (no condition: their
   contributions cancel), for FE (boundary DOFs) and DG (face loops).
6. `tensor_mesh` does not take a `BlockStructuredMesh`: a flux-aligned
   multipatch section x phi comes later (step 6).

## Steps

1. **Fourier basis and periodic rule (scimba).** `local_fourier_basis(phi, i,
   modes)` in `analytic_bases.py`: real modes, any list of toroidal numbers
   (`modes=range(N+1)`, or `(0, 2, 4)`, or multiples of a field period for
   later stellarators). `UniformPeriodicQuad(M)` in `quad/` (trapezoid on
   the circle, weights 2 pi / M). Tests: orthogonality of the modes under the
   rule, exactness up to degree M - 1, derivatives.
2. **A per-axis product quadrature (scimba).** `tensor_mesh(..., quad_b=)`:
   the product of the section's rule (volumes and faces) and the phi rule,
   instead of one rule for all axes. The section faces x phi points give the
   wall's faces; no phi faces (gap 5): a phi factor marked periodic and
   single-cell has no end faces at all.
3. **`TensorBasis` on any section (scimba).** Flat cell split (gap 1), the
   `scimba` hat (gap 2), a test on an unstructured disk x phi.
4. **`TensorDofMap` (scimba).** `connectivity[c] = conn_a[c_a] * n_m + m`,
   `boundary_dofs(name)` = section boundary DOFs x all modes, modal
   Dirichlet values (the datum projected on the modes; homogeneous works as
   is). DG needs nothing (cell-contiguous). Test: projection exact in phi.
5. **Toroidal weak forms and validation (scimba-plasma-dev).**
   `ToroidalLaplacianWeakForm` (`A = diag(R, R, 1/R)`, measure `R`) and an
   anisotropic diffusion along `B = F/R e_phi + grad psi x e_phi / R` in weak
   form, written on the existing `EllipticWeakForm` / weak-form classes.
   Validation, in order:
   - V1 projection of `g(R, Z) (1 + cos n phi + sin m phi)`, `n, m <= N`:
     exact in phi, the 2D rate in h; Pappus volume of the circular section
     (copy `examples/meshes/tokamak_projection_dg.py`).
   - V2 torus Poisson, manufactured `u = (1 - rho^2) cos(n phi)` on the
     circular section, homogeneous Dirichlet on the wall, FE and DG: h-rate;
     the matrix block-diagonal in modes (axisymmetric coefficients); against
     the full 3D `circular_tokamak` Q2 FEM at equal accuracy (DOFs, time).
   - V3 steady anisotropic diffusion along B with the Solov'ev psi
     (`tests/flux_aligned_mesh/test_flux_field.py`) and `F0 / R`,
     manufactured `u(R, Z) cos(n phi)`: the phi / poloidal coupling through
     `b . grad`, anisotropy up to 1e6.
   - Later: a linear n = 1 mode of a toroidal reduced MHD (does not exist
     yet; the 2D reduced MHD is n = 0 only).
6. **Fast paths (after V1-V3, if measured).** (a) Axisymmetric operators are
   block-diagonal in (n, cos/sin): solve per mode, or precondition by it (the
   mode blocks of the Schwarz plan). (b) Sum factorisation in phi: the phi
   quadrature as a DFT (FFT for products, de-aliasing by M = 3N/2 + 1 ...),
   instead of the dense tensor quadrature. (c) Block-structured
   (flux-aligned) sections in `tensor_mesh`.

## Progress

- 2026-10-23, steps 1, 2 and 4 on a structured section: `local_fourier_basis`,
  `fourier_basis`, `periodic_angle_mesh` (`basis/fourier_basis.py`), the
  `rule="uniform"` of `UnitSquareTensorized` (instead of a separate
  `UniformPeriodicQuad`), `ProductQuad` chosen by `tensor_mesh` when a factor
  is not Gauss, `TensorDofMap`. Torus Poisson on a rectangular section x
  modes (0, 1, 2): FEM and SIPG at rate ~3 for Q2
  (`tests/test_jax/linear_approximation/test_fourier_toroidal_fem.py`).
  Trap found: the angle mesh needs `is_identity_mapping=False`
  (meshes/NOTES.md, product meshes).
- 2026-10-23, step 3: unstructured O-grid disk x modes, FEM and SIPG at
  rate 4. Three fixes on the way: the unstructured face rule is read per
  face type, `TensorBasis` pulls a point back through the product's extra
  map, a factor without a logical evaluator (Taylor) is evaluated at the
  physical point.
- 2026-10-23, step 5 (scimba-plasma-dev): `fourier_tokamak`,
  `ToroidalDiffusionWeakForm`, `field_aligned_tensor`; V1 (Pappus rate 4,
  projection separable to 1e-14), V2 (FE and SIPG rate 4; against the
  revolved 3D Q2 mesh 13x fewer DOFs for a 3.5x smaller error), V3
  (anisotropy 1e6 along a Solov'ev field: same error as 1e3). Tests in
  `tests/physical_models/test_toroidal_fourier.py`, comparison in
  `examples/meshes/torus_poisson_fourier_vs_3d.py`.
- 2026-10-23, in time: `AbstractWeakForm.mass_form` (the `R u v` mass,
  read by the FEM time scheme), JET example
  `examples/anisotropic_diffusion/3d_anisotropic_diffusion_tokamak_jet_fourier.py`
  (the PINN example's constants, SDIRK2, 57k / 111k DOFs in 48 / 103 s,
  `int R rho` conserved to 1e-13). The operator is block-diagonal in `n`
  (2x2 cos/sin blocks, coupled by the helix), checked in the tests and
  between N = 8 and 16 (6e-13).
- Not done: modal non-homogeneous Dirichlet, solving per mode (step 6a; the
  block structure is there), the DG time scheme with `mass_form`, a field
  with a large poloidal part, the n = 1 reduced MHD mode, fast paths
  (step 6: a narrow blob in phi needs ~200 modes).
- 2026-10-29, step 6c (block-structured sections): `tensor_mesh(block_mesh,
  angle)` gives a `ProductBlockMesh`, glued by the section's C^1 `E` times
  the angle's (`E.kron(n_modes)`, or `E.kron(F)` for a periodic phi spline);
  C^1 annulus in 4 sectors x modes (0, 1, 2), torus Poisson L2 rate 4.69,
  MG-CG Jacobi 23 / 24 on 2 / 3 levels (gk_multipatch_plan.md S7).

## Decisions (user, 2026-10-23)

Validated as proposed: real modes, any list of toroidal numbers,
computational (R, Z, phi) coordinates with the metric in the weak forms, the
scimba / scimba-plasma-dev split. A before B.

## Questions asked

1. Real modes (`1, cos, sin`) rather than complex `exp(i n phi)`: real keeps
   every array real and the existing schemes as they are. Proposed: real.
2. Toroidal numbers: any list (`modes=(0, 1, 2)`, or `(0, 2, 4)`), not only
   `0..N`. Proposed: any list.
3. Computational coordinates (R, Z, phi) with the metric in the weak forms,
   rather than a 3D physical map. Proposed: computational.
4. Split: basis, rule, tensor fixes and DOF map in scimba (generic); toroidal
   weak forms and the validation cases in scimba-plasma-dev. Proposed.

## Pseudo-spectral in phi (decision, user, 2026-10-23)

Fourier stays a Galerkin basis (unknowns: the modal coefficients); the phi
integrals are computed pseudo-spectrally (synthesis to M uniform points,
pointwise integrand, weighted analysis back to the test modes), not by
collocation. Order:

1. Factorised assembly for `TensorBasis` section x Fourier: per cell,
   values `B_section theta F_phi^T` (two matmuls), `d_phi` as `n` times the
   cos/sin swap, residual rows by the transposes; DFT matrices (dense matmul)
   first, FFT for large N. The weak form is unchanged. De-aliasing: M >= 3N+1
   for a quadratic nonlinearity.
2. Matrix-free Newton-Krylov on that residual (JAX jvp), never the 3D matrix.
3. AFTER the Schwarz framework (notes/schwarz_dd_plan.md): the mode-block
   preconditioner as an additive Schwarz without overlap whose patches are
   mode groups (`ModePatches`), local operator the exact restriction or the
   phi-averaged model form (JOREK), fast extraction `A_n = A0 + n A1 + n^2 A2`,
   batched solves. Unlike JOREK: the local solver per mode is an option,
   LU (sparse direct) or MG (the 2D section multigrid), both tested.
4. Validation: axisymmetric against the dense path (machine precision); a
   helical psi (n = 1 perturbation) against the full 3D FEM; JET with ~200
   modes and the original blob.

### Progress (2026-10-23, late)
- Steps 1 and 2 done: `galerkin/fem/tensor_assembly.py` (sum-factorised rows,
  DFT matmuls), `linearization=None` -> `"jvp"` on a factorised space, the
  fast engine's preparation skipped there; the existing `LinearKrylov` /
  `NewtonKrylov` are the matrix-free solvers. Tests:
  `tests/test_jax/linear_approximation/test_tensor_assembly.py`. Torus
  Poisson at N = 200 (135k DOFs) in 22 s unpreconditioned.
- `fourier_tokamak` moves the section's nodes instead of mapping the product
  (an extra map disables the factorisation); it returns `(mesh, section,
  angle)`.
- Left for after Schwarz: known fields through the factorised jets, FFT, the
  mode-block preconditioner (step 3), validation 4b (helical psi against the
  full 3D FEM) and 4c (JET ~200 modes).
- 2026-10-23, step 3 (the mode-block preconditioner): done in the Schwarz
  framework (`solvers/schwarz/modes.py`), LU or MG per mode; see
  notes/schwarz_dd_plan.md step 8. Left: JET at ~200 modes with the PC, the
  sparse LU per mode, known fields through the factorised jets.
