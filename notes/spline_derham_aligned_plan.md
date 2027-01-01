# B-spline de Rham sequence on flux-aligned multipatch meshes (plan, 2026-11-13)

Status: phase 0 (this note). Nothing implemented beyond a probe. Paths: scimba
files relative to `scimba/src/scimba_jax/`, plasma files relative to
`scimba-plasma-dev/src/scimba_plasma_jax/flux_aligned_mesh/`.

User decision of 2026-11-13. We build the spline de Rham sequence (H1,
H(curl), H(div) and L2 in 2D, with the 3D path kept open) on FLUX-ALIGNED
tokamak meshes. It serves MHD in the classical formulation: B in H(div), E or
A in H(curl), with Hodge-type maps between them and commuting projections.
The fixed choices are:

- C^0 across patches, with conforming extractions as in Psydac and Struphy
  ("broken FEEC" with conforming projections), and C^{p-1} inside a patch.
- Few big tensor patches, about 10 for a single null.
- Degrees 2, 3 and 5.
- Stage 1 covers the aligned region only. Stage 2 adds fill patches up to the
  wall.
- The solvers are a multigrid by knot refinement and a Schwarz per patch.
- Performance comes from sum factorisation and batching.

Related notes: `splines_generalized_blocks_plan.md` (2026-11-08, scalar C^1/C^2
splines through the cell list), `gk_multipatch_plan.md` (extraction `E`),
`block_structured_fem_dg_plan.md` (section 8.4quater anticipated RT/Nedelec
and MG), `multipatch_plan.md` and `tensor_mesh_plan.md` (product meshes, the
3D path).

## 0. Summary

- **The single-patch spline de Rham sequence exists and is reused as it is.**
  - The spaces are `bspline_derham_spaces`, `local_bspline_derham_basis` and
    `BSplineDerhamDofMap`, with the H1 member `local_bspline_basis` and
    `BSplineDofMap`. Degree and regularity are anisotropic, and the Piola
    transforms are right.
  - Conformity is tested at regularity 0 and at maximal regularity, in 2D
    and 3D.
- **Three single-patch gaps were found while writing this note** (probe in
  section 1.2):
  - `discrete_derivative` refuses the spline pair.
  - The MG transfer dispatcher sends a spline H(curl) space to the scalar
    `SplineTransfer`, which crashes.
  - There is no spline L2 member mapped with `1/det J`.
- **The new work is a multipatch layer and the aligned layouts.** Its pieces
  are:
  - patches with non-uniform knot vectors;
  - interfaces between edge SEGMENTS;
  - one signed-permutation extraction per space;
  - conforming projections, commuting projections (interpolation and
    histopolation), Hodge and mass operators;
  - a knot-coarsening MG with commuting transfers;
  - the 10-patch single-null layout with an O-grid core on the plasma side.
- **C^0 across patches removes the hard parts of the earlier spline work.**
  - No gluing data or G^1 classification is needed.
  - There are no pole rows: the O-grid replaces the polar cap.
  - No vertex frames are needed.
  - With matching knots on each segment, `E` is a signed permutation for
    every space, the same object as the RT/Nedelec block numbering. All the
    permutation fast paths (Dirichlet plan, `ConformingPatchTransfer`,
    fast diagonalisation per patch) then apply.
  - `E` does not depend on the geometry, so a new equilibrium refits
    nothing.
- **Extraordinary vertices are topological only for a C^0 complex.** Valence
  3 (O-grid), valence 5 and the X-point all work. The H1 vertex DOF is shared
  by all the patches around the vertex, and H(curl) and H(div) have no vertex
  DOF in 2D. The X-point risk is geometric: the corner Jacobian.

## 1. Inventory (checked in the code)

### 1.1 What exists, single patch (structured `Mesh`, uniform knots)

| piece | where | what it does |
|---|---|---|
| uniform open knots, `r` in `[-1, p-1]` | `linear_approximation/basis/analytic_bases.py:299` `bspline_knots` | `np.linspace` breaks. `r = -1` is allowed only for de Rham factors (`allow_discontinuous`). |
| Bezier extraction | `analytic_bases.py:378` `_bezier_extraction(n, p, r)` | Per-span rows, by sampling `p+1` Chebyshev-like points (uniform `edges`). `scimba.constant_function`, lru-cached. |
| one family of cells | `analytic_bases.py:484` `BSplineCells` | Per-cell 1D extraction rows as parameters, so every cell of every patch goes through one kernel (`meshes/cell_family.py`). The key returns None for anisotropic degrees. |
| de Rham degree pattern | `analytic_bases.py:579` `bspline_derham_spaces(order, regularity, dim, kind)` | `kind` is `"hdiv"` or `"hcurl"`. The reduced direction loses one in degree and in regularity. |
| vector basis + Piola | `analytic_bases.py:648` `_bspline_derham_from_reference`, `:680`/`:721` | Contravariant `J phi / abs(det J)` for H(div), covariant `phi J^-1` (row form) for H(curl). `J` is the mapping's Jacobian at the logical point (basis NOTES "Piola for spline de Rham"). |
| L2 "Piola" | `analytic_bases.py:1240`, `:1265` `local_l2_piola_basis` | `phi_hat / abs(det J)`, for Lagrange/DQ only. |
| H1 member | `analytic_bases.py:431` `local_bspline_basis` + `basis/dof_map.py:468` `BSplineDofMap` | Greville points for Dirichlet collocation (`dof_map.py:572-651`). |
| vector DOF map | `dof_map.py:696` `BSplineDerhamDofMap` | One sliding window per component. No face DOFs and no signs. Boundary DOFs per component. Structured meshes only. |
| vector variables | `variables/variables_vector_element.py:64` `VariablesVectorElement` | Shared with RT/Nedelec. |
| tests | `tests/test_jax/linear_approximation/test_bspline_derham.py` | Degree pattern, counts (`2p(p+1)` in 2D), lowest order = faces/edges, conformity of the right components at `r = 0` and at maximal `r`, degree 0 refused. Also `test_orientation_reversing_mapping.py` (H(div) sign on a reflected map). |
| exact complex, discrete derivatives | `basis/derham.py:156` `discrete_derivative` (dense oracle), `:445` `local_discrete_derivative`, `:240` `SparseIncidence`, `:640` `block_discrete_derivative` | Covers Lagrange, Nedelec, RT and DQ/L2-Piola, 2D and 3D. `test_derham_3d.py` checks curl grad = 0, div curl = 0, incidence at lowest order, a non-affine map, and that the L2 Piola closes the complex. |
| MG of vector elements | `transfer/vector_element.py` (`VectorElementTransfer`, `NestedVectorElementTransfer`), `solvers/smoothers.py:662` `HiptmairSmoother` | Tests: `test_multigrid_vector_element.py`, `test_multigrid_maxwell.py`. RT/Nedelec only. |
| spline MG transfer | `transfer/spline.py:29` `bspline_prolong_1d(n, p, r, refine)`, `:64` `SplineTransfer` | Scalar, uniform refinement only. Knot insertion through scipy. Tested in `test_transfer_spline.py`. |
| sum factorisation | `galerkin/fem/sum_factorisation.py`, `basis/tensor_factors.py`, `galerkin/fem/tensor_assembly.py` | Tensor spaces with one 1D factor per axis: Lagrange, B-spline, HB, scalar, or components that share one basis. Kronecker mode on boxes. Product cells (section x factor). |
| weak forms | `physical_models/classical_weakform/hdiv_weak_form.py`, `hcurl_weak_form.py`, `maxwell_weak_form.py` | `u + grad div` and `u + curl curl`. Used in the `divdiv_curlcurl` example (RT/Nedelec on the O-grid disk, rates `k+1`). |
| example | `examples/examples_jax/fem/solve/classical_approach/stokes/solve_stokes_splines_2d.py` | Spline Taylor-Hood. Its docstring states that an H(div) spline velocity with an `S^{p-1}` pressure would be pointwise solenoidal, but it is not run. |

### 1.2 Single-patch gaps (probe, scratchpad `derham_probe/probe.py`)

Setup: 3x2 cells, `p = 2`, `r = 1`. The counts are H1 20 and H(curl) 31 DOFs,
which matches `(3+2)(2+2)` and `4*4 + 5*3`.

- **`discrete_derivative(h1_spline, hcurl_spline)` raises "no derivative of
  the de Rham complex maps this pair".** `_is_vector_element`
  (`derham.py:119`) recognises vector spaces by `dof_layout`, and a spline
  de Rham basis has none.
  - So there is no D, no exactness test for splines, and no Hiptmair
    smoother on spline spaces.
  - The analytic spline D (Kronecker products of 1D difference matrices) is
    missing.
- **`transfer_between_spaces` picks `SplineTransfer` for an H(curl) spline
  space** (`transfer/hierarchy.py:901-903`: a basis declaring
  `spline_regularity` is taken as scalar). It then fails with "cannot
  reshape (31, 1) into (5, 4, 1)", because `_spline_signature` reads the
  degree off `nb_basis ** (1/dim)`. The spline de Rham spaces have no MG
  today.
- **There is no spline L2 member (degree `p-1`, `r-1`, `1/det J`).** The
  closing space exists only for Lagrange/DQ.
- **`VectorVariablesPatchSpace` cannot read a spline de Rham space as
  written.** It takes the degree as `round(nb_basis ** (1/dim))`
  (`basis/continuity.py:635-660`), which is meaningless for `2p(p+1)`
  functions, and `breaks = linspace`. This is from reading the code; I did
  not run it.

### 1.3 Multipatch machinery (what it assumes)

| piece | where | constraint today |
|---|---|---|
| `MacroMesh` | `mapping/macro_mesh.py:179` | Nodes, Lagrange cells and one `_QuadMapping` per macro cell. Adjacency comes from shared corner NODES (`_build_face_connectivity`, `:64`): one neighbour per edge, whole edge to whole edge. 2D. 3D: `hex_macro_mesh.py`. |
| `BlockStructuredMesh` | `linear_approximation/meshes/block_structured_mesh.py:385` | One `Mesh` per patch. `n_cells` may differ per patch (`_per_patch_counts`, `:488`), but every `Mesh` is uniform in its logical square. Face pairs come from aligning whole side grids (`_build_interface_pairs`, `:564`), else `_non_conforming_rows` (`:631`, one side refines the other, used by DG). |
| `Mesh` | `meshes/mesh.py:423` | Uniform logical grid: `_unit_hypercube_to_cell` (`:599`), `_cell_to_unit_hypercube` (`:1132`), fast find-cell paths (`:821`, `:954`). 46 call sites in 17 files read the uniform cell arithmetic. |
| non-uniform splines, geometry side | `mapping/bsplines.py:39` `open_knots(breaks, p, r)`, `:88` `greville`, `:516` `insert_knot`. `mapping/field_mapping.py:118` `FieldSpace`, `:548` `FieldPatchMapping`. | Arbitrary knots already exist for maps. Only the analysis side is uniform. |
| segment interfaces, geometry side | `mapping/bspline_gluing.py:128` `Interface(a, edge_a, b, edge_b, alpha, beta, range_a)`, `:283` `conform`, `:354` `matched_columns` | Partial edges with an affine change of parameter. `conform` inserts knots until they match across each interface. |
| extraction `E` | `basis/extraction.py:192` `ExtractionOperator` | Signed gather plus ELL weighted rows, `kron(n_b)` / `kron(F)` for products, masters (left inverse `R`, `:1167`), `with_weights`. |
| constraint builder | `basis/continuity.py:2570` `continuity_extraction`, `:771` `InterfaceSpec`, `:792` `block_interfaces` | Rows of kinds `"jets"`, `"normal"` and `"tangential"` (`_side_frame`, `:1139`). Whole sides only. Sampled on side a's cells (`_side_points`, `:928`). On the O-grid disk it reproduces the RT/Nedelec block table exactly (`test_continuity.py`, around line 320: `is_permutation`, signs, residual 1.5e-12). |
| block numberings | `basis/dof_map.py:2250` `BlockStructuredNodalDofMap`, `:2537` `BlockStructuredVectorDofMap` | Nodal C^0 and RT/Nedelec moments with signs. The vector map accepts `FaceDofMap`/`EdgeDofMap` only (`:2564`), so spline de Rham on blocks is refused unless an `E` is given. |
| conforming container | `galerkin/fem/conforming_block_fe_scheme.py:1050` `ConformingBlockStructuredFEscheme` | Nodal or vector elements, with an optional given `E`. Product patches through `E.kron`. Dirichlet by collocation in the glued space. |
| C^1 / HB machinery | `basis/vertex_extraction.py` (`hermite_bezier_frame_extraction`, `:479`), `basis/singular_points.py` (`VertexSpec`, `PoleSpec`), `basis/traced_continuity.py`, `mapping/analysis_suitable.py` | Not needed for a C^0 complex. |
| cell family | `meshes/cell_family.py`, `fast_assembly.py:404-485`, `conforming_block_fe_scheme.py:278-375` | One kernel for all cells of all patches. B-splines only, scalar. The 2026-11-08 note listed it for deletion; here it is the batching tool across unequal patches (decision D4). |
| MG on containers | `transfer/patch.py:256` `ConformingPatchTransfer` (`P = R_f P_loc E_c`), `transfer/hierarchy.py` (`galerkin_coarse_blocks`, `:970`) | Exact for signed permutations. |
| Schwarz | `solvers/schwarz/patches.py:441` `Subdomains` (the blocks of a container plus overlap), `schwarz.py`, `local.py`, `refresh.py` | Structure once, values refreshed. |
| fast diagonalisation per patch | `solvers/patch_fast_diagonalisation.py` (`build_plan`, `:189`) | Scalar tensor patches of a conforming container: interior DOFs read by one `E` entry, held DOFs on whole grid lines, strips closure. |
| padding to buckets | `utils/padded_batch.py:41` `bucket` | Shapes from a rule, not from the refinement. |
| commuting projections, histopolation, conforming projection (averaging), Hodge operators | none | Greville interpolation exists only as Dirichlet collocation. |

### 1.4 Plasma side (from the code and NOTES)

- **`FluxAlignedMesh`** (`api.py:127`) holds `glued: GluedPatches`
  (`multipatch.py:39`), with fields `surfaces`, `interfaces`, `imposed`,
  `cells`, `cuts` and `on_knots`.
  - The maps are clamped cubic B-spline surfaces, C^2 inside except at
    multiple knots. Wall corners get triple knots in c0 and double knots in
    g1.
  - The single-null base interfaces are in `SINGLE_NULL_INTERFACES`
    (`multipatch.py:27`, 9 pairings).
  - The patches are `core` (periodic annulus, `rho` from 0.2 to 0.998, seam
    as self-interface), `xpoint` (one-element slit annulus layer), `sol`,
    `sol_p`, `sol_q`, `private_p`, `private_q`, plus T-junction `_tail`
    pieces and an optional `far_sol`.
  - `close_core` (`scimba_container.py:1956`) adds a cubic polar `core_cap`
    with a pole (`PoleSpec`, C^0 or C^1).
- **Knots and cells.**
  - `knot_cells` (`multipatch.py:86`) takes the cells on the map knots (the
    IGA rule).
  - `conform` makes the knots equal across each interface, and the corners
    match to 1e-14 (NOTES:310).
  - The breaks are graded: even in `rho` up to 0.9, then geometric in
    `1 - psi_N`. Along `t` they follow the separatrix arclength near the
    cuts.
- **Why thousands of patches.** `to_scimba(kind="bspline")` (`api.py:213`)
  goes through `close_core` and `flux_block_mesh` (`scimba_container.py:475`):
  - `singular_cuts` (`:99`) cuts at the first break next to the X-point and
    at the fill corners, then carries each cut through every interface until
    nothing changes. This is forced by whole-edge interfaces.
  - `_knot_chunks` (`:440`) cuts every graded run into one-cell pieces. This
    is forced by uniform cells per block.
  - `_chunks` and `HARMONISED` (`:408`, `:880`) chunk per piece for equal
    shapes, which the vmap groups and MG halving need.
  - JET g1 closed goes 14 patches, 46 (X-point cuts), 89 (fill corners), 99
    (construction cuts), 407 (graded runs), 869 pieces (NOTES:1604-1615).
    ITER is at 900 and MAST-U at 1941.
  - MG halving stops at one-cell pieces (`coarsened_count`, `:227`), which
    gave 36 iterations instead of 13.
- **`FluxCells` and `flux_cells`** (`cell_list.py:33`, `:186`) are the same
  cells without pieces. They hold surfaces, breaks, flipped, `vertex_kind`
  (X-point, axis, fill singular point) and boundary faces. Lagrange and HB
  run on this cell list. Splines do not.
- **No H(curl), H(div) or de Rham code exists in plasma.** `div B` is
  checked by AD in the toroidal reduced model only.

## 2. Design

### 2.1 Patch = map + knot vectors, without touching `Mesh`

A patch is a map `F: [0,1]^2 -> R^2` (any `_QuadMapping`, typically a
`FieldPatchMapping` of a B-spline surface) and one increasing break vector per
direction. Breaks contain the map's knots (IGA rule). The regularity at a
break is `min(p - 1, map regularity there)`, plus optional multiplicities.

Realisation (decision D1): the logical grid of every patch `Mesh` stays
uniform (`n_d` cells in `y`). The non-uniform breaks enter in two places:

1. **A piecewise-affine reparametrisation `u = phi(y)` per direction**, with
   `phi(k / n_d) = b_k`, is composed into the patch map: `F o phi`, forward
   `jnp.interp`, inverse `searchsorted`. Each cell is affine in `phi`, so
   the quadrature, `det J` and the face pairing are exact.
   - `Mesh`, its fast paths, the storage modes and the face machinery are
     untouched.
   - This is a new small `_QuadMapping` wrapper (`ReparametrisedMapping`);
     the breaks are its float children.
2. **Per-cell 1D rows `bezier_rows(knots, p)`** (vectorised, one scipy
   design matrix per knot vector) replace `_bezier_extraction(n, p, r)`
   when a patch has breaks. In a reduced (degree `p - 1`) direction the
   rows also carry `phi'` on the cell, so that the function is the right
   density in `y`.
   - The rows are dynamic leaves, gathered by cell index (the cell family
     protocol). Patches with different knots then share one program.
   - Uniform breaks keep the old cached path, which is bit-identical.

Normalisation of the reduced factors (decision D2): Curry-Schoenberg
D-splines `D_i = p / (t_{i+p} - t_i) B_i^{p-1}` (Psydac "M" basis) in the new
sequence. Three things follow:

- the 1D derivative is the incidence matrix (`+-1`);
- the coefficients of a 1-form or 2-form are invariant under the affine
  change of parameter of an interface, so the interface identification is
  `+-1` whatever `alpha`, and `E` stays a signed permutation;
- histopolation is a square, well-conditioned system.

The existing B-normalised constructor stays the default of the single-patch
API.

### 2.2 Generalised `MacroMesh`: segments and vertices

- **Interface.** An interface is a pair of edge SEGMENTS: `(patch_a, side_a,
  cells_a = (i0, i1), patch_b, side_b, cells_b = (j0, j1), reversed)`. The
  segment ends are breaks of both sides, and the knots on the segment
  match under the affine map (checked: same Greville images to 1e-12).
  - The topology is all integers (`aux_data`, value-equal and hashed).
  - `alpha` and `beta` are kept for checks only.
  - Self-interfaces are allowed: the core seam and the X-point slit.
- **New constructor.** `MacroMesh.from_segments(mappings, segments,
  corners)` builds from an explicit segment list instead of deriving
  adjacency from shared corner nodes. A side may then be split between
  several neighbours and the physical boundary.
  - The old fields (`neighbor_patch`, `interface_faces`) are filled when
    every interface is a whole edge, so old readers keep working.
  - On a segment mesh, a reader that needs one neighbour per edge raises
    and names the segment API: `block_interfaces`,
    `BlockStructuredNodalDofMap`, `singular_points._corner_of`.
- **`BlockStructuredMesh(macro, n_cells, ..., breaks=None)`.** With `breaks`
  it wraps each patch map in `ReparametrisedMapping`. `_build_interface_pairs`
  gets a segment branch that pairs face `i0 + k` with `j0 + k` (or
  `j1 - 1 - k` when reversed).
  - The `interface_pairs` format is unchanged, so `interface_traces`, DG
    containers and face storage work as they are.
  - Physical boundary labels become per segment:
    `physical_boundary_sides` returns face ranges, and a whole side stays a
    single range.
  - The identity key adds the bytes of the breaks and the segment table.
- **Vertices.** A vertex is a cluster of patch corners, derived from the
  segments by union-find on the corner ids. Valence is free: 3 at the O-grid
  square corners, 5 in the validation layout, and 4 or more at the X-point.
  For the C^0 complex a vertex only merges H1 DOFs. It is recorded in the
  mesh (kind regular, X-point or other) for the quality checks and the
  plasma audit.

### 2.3 Spaces per patch

On patch `p`, in logical coordinates, with `S^{a,b}` the tensor spline space
of degrees `a` and `b` on the patch's knots:

- V0 = `S^{p,p}`: H1, value-normalised B-splines (`local_bspline_basis`).
- V1curl = `(S^{p-1,p} x S^{p,p-1})`: covariant Piola.
- V1div = `(S^{p,p-1} x S^{p-1,p})`: contravariant Piola with `abs(det J)`.
  In 2D, V1div is V1curl rotated: `J R phi / det J = R J^-T phi`, the same
  coefficients.
- V2 = `S^{p-1,p-1}` mapped as a density `phi / abs(det J)`. This is the
  missing spline L2 member, `kind="l2"`.

The new code is a `BSplineDerhamCells` family (key `(dim, p, kind)`,
parameters = per-component per-axis rows) and DOF maps built from knot
vectors. The function counts become `len(knots) - p - 1`, and the window
start comes from the knot multiplicities instead of `cell * (p - r)`.

### 2.4 Conforming extraction per space

The construction is combinatorial, from the segments: host numpy, then
`ExtractionOperator(index, signs, masters)`.

- **V0.** Identify the interface rows of coefficients (a reversed segment
  reverses the order) and merge vertex coefficients over the whole cluster.
  Signs are all +1.
- **V1curl.** Identify the tangential component along the segment (the
  reduced direction along the side). The sign is `sign(alpha)` (orientation)
  times the reflection sign of the side. The normal component is free.
- **V1div.** Identify the normal component. The sign is fixed by the outward
  orientation of the two sides and by `det J` (orientation-reversing maps,
  as in `test_orientation_reversing_mapping.py`).
- **V2.** `E = I` (broken).
- **Oracle.** `continuity_extraction` with `kind="jets"` (order 0),
  `"normal"` or `"tangential"`, on a patch space that reads spline de Rham
  traces (a fixed `VectorVariablesPatchSpace`, section 1.2). On every
  validation layout the test asserts that the combinatorial `E` equals the
  oracle's (`block_table()` equality, as the RT test does today).
- **Masters.** The lowest (patch, local index). `R = sign * c[masters]`
  exists. The averaging left inverse `R_avg = diag(1/m) E^T` (multiplicity
  `m`) is a new method, `ExtractionOperator.averaging()`.
- **Non-matching knots on a segment** (nested refinement across an
  interface) would need weighted rows. They are refused in stages 1 and 2
  (decision D5), and the plasma `conform` guarantees matching.

### 2.5 Derivatives, conforming projections, commuting projections

- **Patch derivatives.** On one patch `D_k^pw` is a sum of Kronecker
  products of 1D incidence matrices (D-splines) and identities. For the 2D
  curl, the signs are `(-d_y, d_x)` on the components. The global matrices
  are block-diagonal over patches, as `SparseIncidence` (reused).
  - The derivative of a conforming field is conforming, so the global
    conforming `D_k = R_{k+1} D_k^pw E_k` holds with any left inverse, and
    `D_{k+1} D_k = 0` exactly.
  - The least-squares `discrete_derivative` becomes the test oracle for
    splines, once its `_is_vector_element` test also accepts
    `spline_kind`.
- **Conforming projections** `P_k = E_k R_avg,k` (Psydac). They are
  idempotent, the identity on conforming fields, and averaging on interface
  coefficients.
  - They are needed for broken inputs: a broken Hodge
    image, the CONGA operators below.
  - `D^pw_k P_k` maps into conforming fields, so `(D^pw P)(D^pw P) = 0`
    (the CONGA derivative). The plain averaging `P` does not commute with
    `D` at vertices of valence > 2. Exactness never relies on it.
- **Broken commuting projections, per patch, on pulled-back forms.**
  - `Pi_0`: interpolation at the Greville points (tensor).
  - `Pi_1`: in each component, histopolation over the Greville intervals in
    the reduced direction times interpolation in the other.
  - `Pi_2`: histopolation in both directions.
  - The integrals use Gauss rules per Greville interval. All of these are
    1D matrices (Kronecker products), inverted by banded factorisation per
    axis (`O(n)`, host, cached by knot bytes).
  - `D Pi_k = Pi_{k+1} D` holds per patch exactly.
- **Global commuting projections** `Pi_k = P_k Pi_k^pw`. For a continuous
  input (a smooth field), `Pi^pw` is already conforming: interfaces have
  matching knots, so their Greville points and intervals are the same
  physical points and curves from both sides. `P` then only cleans
  round-off.
- **Boundary data.** Essential conditions for V1 and V2 (`n x E`, `B . n` on
  the divertor targets) use the same 1D projections on the boundary
  segments: the trace of `Pi_k` is the boundary projection, so the data
  commute. Today only homogeneous vector data are imposed.

### 2.6 Mass and Hodge operators

- **Masses.** `M_k` (and weighted `M_k[w]`: resistivity, the axisymmetric
  metric `R` or `1/R`, a density) are assembled through the usual schemes
  from `ParamFunction` forms. `(u, v)` with a weight is an existing weak
  form. Mixed masses `M_{k,l}` come in the same way.
  - The metric enters only `M` and the Hodge operators, never `D`.
- **CONGA (broken FEEC, decision D3).** The Hodge operators are built on the
  broken spaces:
  - the dual derivative is `D~_k = (M_k^pw)^-1 (D_k^pw P_k)^T M_{k+1}^pw`;
  - the H(div) to H(curl) map (B to H, J = curl H) is
    `P (M_1^pw)^-1 M_{1,2}^pw P`.
  - `M^pw` is block-diagonal per patch, so each inverse is a per-patch PCG.
    The preconditioner is the Kronecker inverse of the parametric masses,
    corrected by the weight `abs(det J) w` (Chan and Evans 2018
    weight-adjusted inverse, Gao et al. 2014). It costs a few iterations, is
    local, batches over patches and needs no global solve.
- **Conforming Galerkin.** The same operators with `E^T M E` solved
  globally. This is the oracle, and an option.
- **Exact properties.** `div B` stays at round-off:
  `D_1 B^{n+1} = D_1 B^n - dt D_1 D_0 E = D_1 B^n` in 2D poloidal form
  (`B` in V1div, `E_phi` in V0). Energy identities hold through the
  symmetric `M`.

### 2.7 Multigrid and Schwarz

- **Levels by break removal**, in the chain classes of the 2026-11-08 note
  (section 2.4, reused). A break of patch A on a segment is linked to the
  matching break of B, and a class is removed as a whole, so the segment
  knots match on every level.
  - Protected breaks: segment ends, multiplicities, map knots with reduced
    regularity.
  - The coarsest level has one or two cells per patch direction.
  - The `phi` of each level is its own `ReparametrisedMapping` (same `F`).
- **Transfers.** Per patch and per component, the Kronecker product of 1D
  `knot_insertion_matrix(k_c, k_f, p)` (non-uniform, generalising
  `bspline_prolong_1d`). For D-spline factors, the insertion matrix of the
  derivative space.
  - They are exact embeddings, so `I_{k+1} D_k = D_k I_k` (tested).
  - They are wrapped in the existing `ConformingPatchTransfer` (signed
    permutations on both levels), which fixes the dispatch bug of
    section 1.2.
  - Coarse operators: Galerkin `P^T A P` (`galerkin_coarse_blocks`).
- **Smoothers, by space.**
  - V0 (Poisson, anisotropic diffusion): Chebyshev with Schwarz per patch
    and the existing fast diagonalisation per patch (`E` is a signed
    permutation, interface strips closed densely).
  - V1 and V2 Hodge-Laplacians (`u + curl curl`, `u + grad div`): the
    existing `HiptmairSmoother`, fed with the analytic spline `G` (or `rot`)
    instead of `local_discrete_gradient`. The point relaxation stays, and
    the potential correction runs on V0 with the V0 smoother.
  - Option: a Hiptmair-Xu auxiliary-space preconditioner. Its heavy parts
    are vector and scalar H1 spline problems, solved by fast diagonalisation
    per patch.
  - Schwarz per patch with banded local solves serves as the robust
    fallback.
- **Rules (CLAUDE.md, MG refresh).**
  - Structure once on the host: `E`, `D`, chain classes, insertion
    matrices, Schwarz index sets.
  - Values (masses, operators, Galerkin levels, FD spectra) refreshed in
    one jit, so a new equilibrium of the same topology costs 0 compiles.
  - Solvers vmap over a parameter.
  - Iterations asserted on two refinements.

### 2.8 Performance strategy

- **One program per (space, degree) over all cells of all patches.** This
  uses the cell family protocol with `BSplineDerhamCells`. Cell counts are
  padded to `bucket` sizes, so the program count does not depend on the
  number of cells, patches or levels.
- **Sum factorisation.**
  - In 2D, per-cell dense tables at `p = 5` (60 vector functions, 36-49
    points) are cheap. The Kronecker structure matters for the solvers (FD,
    mass inverses) rather than the assembly.
  - In 3D the product path with a toroidal factor exists
    (`tensor_assembly.py`, `E.kron(F)`).
  - Per-cell sum factorisation for vector components with different 1D
    factors (an extension of `tensor_factors`) is the later step.
- **Host set-up is vectorised.** The `bezier_rows`, insertion, Greville and
  histopolation matrices are 1D, `O(n p)`, with no per-span Python loop.
  `E` is a few `np.argsort`/`np.unique` over the segments.
- **Memory.** Linearised blocks per cell are bounded (`p = 5`: 60x60).
  Beyond r3 on JET, switch to `linearization="jvp"` or to an in-cell
  Kronecker apply (rule 6, measured with `phys_footprint`).
- **Differentiation and batching.** The map's control points are children,
  and `E`, `D`, `P` and the transfers are geometry independent, so
  `jax.grad` and `vmap` over equilibria need no traced extraction. This is
  simpler than the C^1 path (`traced_continuity.py`).

### 2.9 Old API: what changes, what keeps working

| change | default | guard |
|---|---|---|
| `MacroMesh.from_segments` (new constructor) | old constructor untouched | macro tests unchanged |
| `BlockStructuredMesh(..., breaks=None)`, segment branch of `_build_interface_pairs` | `None`: today's code path | block tests and examples: results bit-identical, compile counts equal (guard tests) |
| `ReparametrisedMapping` (new) | used only with breaks | none needed |
| `bezier_rows`, D-splines, `knot_insertion_matrix` (new) | uniform: `_bezier_extraction` unchanged | `bezier_rows` equals `_bezier_extraction` to 1e-14 on uniform knots |
| `BSplineDofMap` / `BSplineDerhamDofMap` read knot vectors | uniform: same counts and windows | `array_equal` of the tables on uniform knots |
| `discrete_derivative` accepts `spline_kind`; analytic spline `D` | RT/Nedelec unchanged | `test_derham_3d.py` unchanged |
| `transfer_between_spaces` routes spline de Rham to the new transfer | scalar splines unchanged | `test_transfer_spline.py` unchanged |
| `ExtractionOperator.averaging()` | additive | none needed |
| `physical_boundary_sides` per segment | a whole side is one range | conforming container tests |
| `cell_family.py` kept, extended to vector families | scalar families unchanged | cell family tests |

## 3. Aligned layout (plasma)

Target for stage 1, single null, about 11 patches:

- an O-grid disk inside `rho_in = 0.2` (patch `C` plus 4 transition
  patches);
- `core` (the existing periodic annulus 0.2-0.998);
- `xpoint`, `sol`, `sol_p`, `sol_q`, `private_p` and `private_q`.

The T-junction `_tail` pieces disappear: each one was a whole-edge
workaround that a segment interface now handles. The outer boundary is the
last aligned flux surface (`sol` at `psi_N` about 1.01), the PFR surface and
the divertor targets.

- **Reused as is.**
  - `flux_aligned_mesh` (`api.py:431`): patches, X-point treatment,
    grading, the leg targets 5 mm inside the wall.
  - `glue_patches` / `conform`: the knots are equal across every interface,
    including partial ones.
  - `knot_cells`: breaks = map knots.
  - `strict_quality` (`quality.py:165`): certified `det J`.
  - `continuity_audit`.
  - The pieces path (`singular_cuts`, `_chunks`, `_knot_chunks`,
    `HARMONISED`, `coarsened_count`) is not used. Nothing is cut.
- **New: `flux_segments(glued, cells)`.** It turns each
  `Interface(alpha, beta, range_a)` into a segment of cell ranges. The ends
  of `range_a` must be breaks of both sides (asserted; `conform` already
  makes them knots), the orientation comes from `sign(alpha)` and from
  `flipped`, and the slits and the seam become self-segments. The boundary
  segments are labelled (`target_p`, `target_q`, `sol_out`, `pfr_out`).
- **New: `ogrid_core(glued, rho_in, square=0.45)`.** It replaces
  `close_core`'s polar cap in the de Rham path.
  - The square is the image of a rounded square at a fraction of the
    `rho_in` surface. Each transition patch is a Coons (transfinite) B-spline
    surface between one square side and one quarter of the `rho_in` flux
    surface, which is exact for B-spline boundary curves on common knots.
  - The `t` knots of each quarter are the core patch's knots in that range,
    so the segments match.
  - The 4 square corners are valence-3 vertices.
  - Reuses `fill_cells.py` (transfinite fill) and `bspline_gluing.conform`.
- **New: `FluxAlignedMesh.to_derham(degree, closed="ogrid")`.** It returns
  the scimba `SplineDeRham` sequence (V0..V2, `E_k`, `D_k`, `P_k`, `Pi_k`,
  masses, hierarchy).
- **X-point.** The X-point stays a corner shared by the `xpoint` layer
  (slit) and the legs, about 8 cells (NOTES).
  - Requirement: `det J > 0` CERTIFIED including the corner cells. Today's
    certification excludes corners.
  - Measure the Piola-weighted errors there.
  - Fallback if the corner Jacobian degenerates: a small non-aligned square
    patch around the X-point, the X-point then inside a smooth patch (the
    same idea as the O-grid centre).
- **Multiplicities.** In c0 mode (stage 2), the triple knots at wall corners
  become `r = 0` lines of the spaces. Stage 1 has none inside the aligned
  region, except where `refine_corners(decouple=True)` put double knots
  next to the X-point, where they are allowed (C^{p-2} lines).

## 4. Validation plan

Every check is run for `p = 2, 3, 5` unless stated. Tests stay small (CLAUDE.md
"Tests"): exact properties on 1-2 cells per patch, rates on 3 levels.

**(a) Simple geometries.** Each layout comes with uniform and graded knots
(ratio 8):

- L1: the unit square split into 3 patches with a T-junction, A's right
  side = B + C (segments).
- L2: the O-grid disk (`macro_mesh_ogrid_disk`, valence-3 vertices).
- L3: an annulus O-grid (square hole replaced by an inner circle, first
  Betti number 1).
- L4: a 5-patch layout with one interior valence-5 vertex (a pentagon
  star).
- L5: a single patch with a curved map, checking the reparametrisation
  `phi` alone.

The checks:

1. **Dimensions.** `dim V0 - dim V1 + dim V2 = chi`: 1 on L1, L2 and L4, 0 on
   L3. With homogeneous essential conditions, the relative counts are also
   checked.
2. **Exactness and cohomology.**
   - `D_1 D_0 = 0` to 1e-13 relative.
   - `ker D_0` = constants.
   - `dim(ker D_1) - rank(D_0)` = first Betti number (0 or 1).
   - `rank D_1 = dim V2` (no BC) or `dim V2 - 1` (Dirichlet on V1div).
3. **Extraction.** The combinatorial `E_k` equals the `continuity_extraction`
   oracle. Trace jumps are at 1e-12 at random interface points (V0 values,
   V1curl tangential, V1div normal).
4. **Commuting diagram.** `D_k Pi_k f = Pi_{k+1} d f` to 1e-12 for smooth
   `f`, on every layout, graded knots included.
5. **Projection rates.** `Pi_k` errors in L2 converge at `p + 1` (V0) and `p`
   (V1, V2), and in the graph norms at `p`.
6. **Hodge-Laplacians.**
   - H1 Poisson: L2 at `p + 1`, H1 at `p`.
   - `u + curl curl u = f` (V1curl), `u + grad div u = f` (V1div): L2 and
     graph norm at `p`, with manufactured solutions as in the
     `divdiv_curlcurl` example.
   - The mixed Hodge-Laplacian on V1 (saddle, `EllipticSaddleScheme`) on
     L3 recovers the harmonic form.
   - Maxwell eigenvalues on L2 and L3: no spurious modes, multiplicities
     right, first 10 eigenvalues at rate `2p`.
7. **Bit-identity.** Uniform knots on one patch reproduce today's
   `BSplineDerhamDofMap` spaces (`array_equal` of tables, solutions to
   1e-13). Existing block tests and examples are unchanged and their compile
   counts are equal.

**(b) JET and ITER aligned layouts (stage 1, closed with the O-grid).**

1. Checks 1-4 above, with chi = 1 and Betti 0.
2. Rates at r1, r2, r3 for Poisson and anisotropic diffusion
   (`D_par/D_perp` up to 1e9 on V0), at least theory - 0.3.
3. MG iterations flat in `h` (change at most 2 from r1 to r3) for V0, V1curl
   and V1div.
4. Compile count after the mesh equal at r1, r2 and r3, and bounded by a
   guard test. A new equilibrium refresh costs 0 compiles.
5. Cold and warm timings next to the Lagrange and HB cell-list path on the
   same cells, at matched accuracy (DOFs, error, time).
6. `phys_footprint` below 4 GB at r3 (rule 6). `det J` is certified
   including the X-point cells.

**(c) A first MHD-flavoured test.** Resistive magnetic diffusion and
kinematic induction in the poloidal plane:

- **Poloidal.** `B_p` in V1div and `E_phi` in V0, with
  `d_t B_p = -rot E_phi` (strong) and `E_phi = eta J_phi + (u x B)_phi`,
  where `J_phi = rot~ B_p` (weak, Hodge).
- **Toroidal.** `B_phi` in V2 and `E_p` in V1curl.
- Implicit Euler or Crank-Nicolson through the time loop, with a prescribed
  `u`.
- Assertions:
  - `max abs(D_1 B_p)` stays at round-off (about 1e-13, relative to `B`)
    over 1000 steps, from initial data projected by `Pi_1` (zero discrete
    divergence);
  - magnetic energy decays monotonically for `u = 0`;
  - for `u . grad psi = 0`, the flux through a target is conserved to
    round-off;
  - the time and space rates are right on a manufactured solution.
- Run on L2, L3 and JET stage 1. The 3D version (toroidal factor) comes
  later.

## 5. Phases

Each phase has bilingual EN/FR doc_math pages written with the deliverable
(basis page "Spline de Rham on patches", meshes page "Segments and knot
vectors", transfer page "Knot coarsening and commuting transfers", solvers
page "Hodge operators and CONGA"). Each phase also cites the 10 perf rules in
every brief, keeps the old block tests and examples bit-identical with equal
compile counts, and makes one local commit (pushed on the user's go).

| phase | deliverable | model | days | lines (est.) |
|---|---|---|---|---|
| P1 1D layer | `bezier_rows(knots, p)` (multiplicities, vectorised), D-spline rows, 1D incidence, `knot_insertion_matrix`, 1D Greville interpolation and histopolation (banded). Fix the three single-patch gaps of 1.2: analytic spline `D` accepted by `discrete_derivative`, dispatcher routing with a clear refusal until P2, spline L2 member. Tests: uniform equals old to 1e-14, 1D commuting `D Pi_0 = Pi_1 D`, insertion exact. | Sonnet | 1.5 | +300 |

**P1 status (2026-11-13): done, committed locally.** Files: `basis/spline_1d.py` (new),
`basis/analytic_bases.py` (`normalisation="d"`, spline L2 member), `basis/derham.py`
(`spline_derham_incidence`, `_is_vector_element`), `basis/dof_map.py` (`r = -1`),
`transfer/hierarchy.py` (refusal), tests `test_spline_1d.py` and `test_spline_derham_complex.py`.
- Uniform knots: rows, first index, knots, counts bit-identical to today.
- D-splines and insertion: commutation with the +-1 incidence 2e-16 (p = 2, 3, 5, uniform and graded).
- Projections: `G Pi_0 f = Pi_1 f'` to 1e-15; condition numbers 2-14 (p = 5, grading 8);
  rates Pi_0 / Pi_1 uniform 3.0 / 2.0, 4.0 / 3.0, 6.1 / 5.1 (p = 2, 3, 5).
- Gap (a): `discrete_derivative` accepts the spline pairs (2D and 3D, curved map), oracle = analytic
  incidence to 1e-9 tolerance (measured ~1e-14). Gap (b): the dispatcher refuses spline
  hcurl/hdiv/l2 clearly (`NotImplementedError`), the transfer is P2/P4. Gap (c): spline L2 member
  (`local_bspline_l2_basis`, `1 / |det J_F|` with the LOGICAL Jacobian) closes the 2D and 3D complex.
- Decisions to confirm: (1) D-splines are opt-in through `normalisation="d"`, the single-patch default
  stays B (bit-identical); (2) `ReparametrisedMapping` (phi composed into the map) is left to P2,
  P1 has only the 1D `PiecewiseAffine`; (3) the analytic spline `D` is given for D-spline bases only
  (the B-normalised default is diagonally rescaled; the dense oracle handles it);
  (4) `local_discrete_derivative` (cell-local sparse) was not extended to splines in P1.

| P2 one patch, non-uniform | `ReparametrisedMapping`, `BSplineDerhamCells`, DOF maps from knots, per-patch `D^pw`, `Pi_k^pw`, `SplineDerhamTransfer` per component. Tests (a)1-2 and 4-7 on L5. | Opus API review, Sonnet to write | 3 | +450 |
**P2 status (2026-11-13): done, committed locally.** Files: `mapping/reparametrised.py`,
`basis/spline_patch.py`, `meshes/spline_patch_mesh.py`, `transfer/spline_derham.py` (new);
`basis/analytic_bases.py`, `basis/dof_map.py`, `basis/tensor_factors.py`, `basis/general_bases.py`
(`spline_normalisation`), `transfer/hierarchy.py` (dispatch); tests `test_spline_derham_patch.py`.
- Reparametrised patch: uniform case bit-identical (`reparametrise` returns the mapping itself);
  exact complex on a curved, graded patch (gap 1e-14, p = 2, 3, 5); commuting `Pi_k^pw` 2e-14;
  transfers exact (2e-15) and commuting with D (4e-16).
- MG (PCG iterations, 2 / 3 levels, V(2,2), curved, grading 8): H1 5 / 5 (p = 2, 3), 5 / 7 (p = 5);
  H(curl) and H(div) 10 / 13 (p = 2), 23 / 26 (p = 3), 101 / 142 (p = 5, not flat: point Hiptmair).
- Rates (L2, last of 4 -> 8 -> 16, grading 8): Poisson 3.12 / 3.80 (p = 2, 3), curl-curl 2.06 / 2.98,
  grad-div 2.03 / 2.92.
- Not done: `BSplineDerhamCells` (cell family of vector spline functions, P3 with the multipatch
  batching), the V0-smoother Hiptmair (P4), 3D patch tests (the code is dimension generic, only 2D is tested).
- Decisions to confirm: (1) the breaks are host numpy in `aux_data` (compile constants), the per-cell
  rows as dynamic leaves wait for P3; (2) reduced factors carry `phi'` in B as in D normalisation;
  (3) the H1 MG smoother is Chebyshev over cell-closure Schwarz, the vector one Chebyshev over
  additive Hiptmair with the cell-local spline gradient (the analytic incidence is not needed for
  the smoother); (4) the bilingual doc is in basis doc_math 3c only (transfer and mapping pages carry
  uncommitted edits of others, left alone).

| P3 multipatch | `MacroMesh.from_segments`, `BlockStructuredMesh(breaks)` with the segment branch, combinatorial `E_k` with the oracle check, `averaging`, `P_k`, global `D_k` and `Pi_k`, the `SplineDeRham` sequence object, essential BCs by boundary projection. Tests (a) on L1-L4. | Opus (extraction, orientation, signs) | 4 | +600 |

**P3 status (2026-11-13, item 6 2026-11-14): done (items 1-7); committed locally.** Files:
`basis/spline_multipatch.py` (new: `spline_derham_space`, `spline_derham_extraction`, `SplineDeRham`),
`mapping/macro_mesh.py` (`Segment`, `MacroMesh.from_segments`, `as_segments`, `require_whole_edges`,
`boundary_segments`), `mapping/reparametrised.py` (continuity `caps`), `meshes/block_structured_mesh.py`
(`breaks=`, segment face pairs, caps propagation, `boundary_face_ranges`), caps-aware knot readers
(`spline_patch.py`, `dof_map.py`, `analytic_bases.py`, `tensor_factors.py`, `transfer/spline_derham.py`),
`solvers/schwarz/patches.py` (`SplineSupportStars`), fixes in `continuity.py`, `error_analysis.py`,
`schwarz.py` (topology cache key); tests `test_spline_derham_multipatch.py` (42 tests); doc_math basis page 9.
- Layouts L1-L5 (T-junction with a turned patch and a warp, exact O-grid disk, annulus of 4 polar
  sectors, valence-5 star, curved patch), uniform and grading 8: chi = 1 / 0, Betti (1, 0, 0) or
  (1, 1, 0) with H(curl) and H(div); d d = 0 exactly (integers); rank D_1 = dim V2 - 1 with BCs.
- `E_k` combinatorial = `continuity_extraction` oracle (signed classes) on O-grid, annulus, star,
  p = 2, 3, graded; trace jumps 4e-16 (T-junction, star), 3e-12 (O-grid arcs).
- Commuting diagram `D Pi_k f = Pi_{k+1} d f`: 2e-14 (1.6e-12 O-grid) with 12 Gauss points per
  piece, p = 2, 3, 5, graded; with the default p + 2 points it is the data quadrature error (1e-9).
  `P` is idempotent, `D^pw P` is the CONGA derivative; `P D^pw - D^pw P` = 1.8 at the valence-5
  vertex on a broken field (documented, nothing uses that order).
- Rates (L2, last): O-grid p = 2 Poisson 3.22, curl-curl 2.10, grad-div 2.08; p = 5 6.7 / 5.61 /
  5.68; T-junction graded p = 3 3.92 / 3.19 / 2.97; star graded p = 3 4.27 / 2.91 / 2.91;
  projections O-grid Pi_0 3.6 / 4.6 / 6.6, Pi into H(div) 2.2 / 3.5 / 5.7 (p = 2, 3, 5).
- MG (PCG 1e-8, V(2,2), coarsest 4 x 4 per patch, grading 8, 2 / 3 levels), H(curl) point Hiptmair
  (P2, one patch) against multiplicative spline AFW stars (`SplineSupportStars`, support of an H1
  B-spline: the 4-cell vertex star holds no C^{p-1} vector function): one patch p = 2 10 / 13 vs
  6 / 8, p = 3 23 / 26 vs 11 / 13, p = 5 101 / 142 vs 23 / 43 (H(div) the same); O-grid uniform
  p = 2 7 / 8, graded 14 / 21, p = 3 20 / 34; T-junction graded p = 2 12 / 16; star graded 12 / 17.
  H1 (Chebyshev over cell closures): O-grid graded 8 / 10, T-junction 8 / 10. Hiptmair does not run
  on a container (`HiptmairSmoother` builds a nodal block numbering).
- Compile counts: a solve on the annulus compiles 14 programs at 4 and 8 cells, 0 when rebuilt;
  patches with distinct breaks cost about 5 set-up programs each (breaks in aux_data).
- Item 5: `patch_fast_diagonalisation` and `ConformingBlockStructuredFEscheme` read the numbering
  off the connectivity and the rows off `tensor_factors` / `dirichlet_collocation`, now caps-aware;
  the tensor layout is checked numerically (a wrong row gives no layout, not a wrong solve).
- Bug found and fixed: the Schwarz topology cache was keyed by counts on a container (no cell count):
  two spline containers of 684 DOFs shared stars, 205 iterations instead of 12.
- Not done: (a) DONE 2026-11-14, see "P3 item 6" below; (b) Hiptmair on containers; (c) the multiplicative stars
  at p = 5 on several patches (and `layers=1`) exceeded 4 GB in the setup: FIXED 2026-11-14, the
  peak was the probing colouring (`probe_colours`, `K^2` pairs per edge), now `P^T A P`: O-grid p = 5
  3.65 -> 0.63 GB, 3 levels graded 1.4 GB (schwarz notes); (d) vector
  MG not flat on graded multipatch layouts (O-grid 14 / 21) nor in p.
- Decisions to confirm: (1) segment ranges count MACRO units (`macro_breaks`), not cells, so the
  segment table is the same on every MG level; (2) a segment end inside a side makes a C^0 line
  through the patch (cap), propagated across segments; (3) multipatch spaces are D-normalised only;
  (4) the sign of an H(div) patch is read at its centre (`sign det J_F`), an orientation-reversing
  patch flips its patch derivatives into H(div) and L2; (5) the commuting projection default keeps
  `p + 2` Gauss points per piece (exact only up to data quadrature), `n_gauss` raises it; (6) the
  vector MG smoother of the multipatch tests is the multiplicative spline star Schwarz, not Hiptmair;
  (7) a side partly on the boundary and partly an interface is representable (`boundary_segments`,
  `SplineDeRham.boundary_dofs`) but `physical_boundary_sides` (the per-side BC names of the
  container) refuses it.
**P3 item 6 (2026-11-14): done, committed locally.** One program for every patch, whatever its
breaks. Files: `mapping/reparametrised.py` (breaks as dynamic leaves, caps static, `jets`,
`mesh_break_leaves`), `basis/analytic_bases.py` (traced Cox-de Boor rows on a reparametrised patch,
`BSplineDerhamCells` / `BSplineL2Cells`), `basis/tensor_factors.py` (traced rows),
`meshes/cell_family.py` (Piola families, `cell_points(order=2)`, `CellFamily.signs`),
`galerkin/fem/fast_assembly.py` (Piola family tables, signs), `error_analysis.py` (vector family),
`basis/dof_map.py` + `spline_patch.traced_collocation` (Dirichlet trace solver on traced breaks);
tests in `test_spline_derham_multipatch.py` (3 unit tests), benchmark
`benchmarks/perf_tracking/spline_derham_cells.py`; doc_math basis page 9 section 5.
- Equality: dense operators of L1-L5 (H1 mass and Laplacian, H(curl) curl-curl + mass and mass,
  H(div) grad-div + mass and mass, L2 mass; p = 2, 3; graded 8) equal the previous path to 1.3e-15
  relative (uniform O-grid bit-identical, 88 / 112 arrays bit-identical overall); the family
  functions equal the patch basis to 6e-16; on the graded T-junction n = 4 (family engaged) the
  family operators equal the per-shape path to 3.6e-15 (every member and form, p = 2, 3).
- Compile counts (build + solve, p = 2, annulus n = 4, after the equal-break build): 4 sectors of
  4 distinct gradings H(curl) 16 -> 1, a rebuild with new breaks 21 -> 1, H1 / H(div) / L2 1 / 1 / 1;
  the remaining program is the container's `run_flat` (its block mesh identity keeps the break
  bytes, decision below). Single patch (curved) unchanged (21). T-junction (two patch shapes): one
  `_family_tables` per member, no `_space_tables`.
- Benchmark (recorded in `spline_derham_cells.jsonl`, annulus n = 8 and T-junction n = 4, build +
  solve + L2 error): equal breaks cold 2.2-2.6 s, distinct breaks and rebuilds 0.5-0.7 s with 1
  program (H1, H(curl), H(div)); T-junction new breaks 0.8-1.2 s, 1 program.
- Decisions to confirm: (1) the block mesh identity keeps the break bytes (its point locator is
  built from them), so `run_flat` recompiles once per container for new break values; (2) every axis
  of a reparametrised patch is Cox-de Boor in traced code (a uniform axis of such a patch moves by
  1e-15, a patch without breaks is untouched); (3) the family pads per-cell rows to the H1 size of the
  member (one shape per member), cell counts are not bucketed (plan 2.8 bucket padding left for P5);
  (4) the H1 seminorm of a Piola family takes the per-patch path (it would need the map Hessian).
  (5) the family needs `jets` on every patch map: a uniform, uncapped patch of a segment layout keeps
  its plain map (bit-identity of the uniform case), so a layout that mixes it with graded patches
  falls back to the per-shape path; wrapping every patch of a `breaks=` layout would remove that.

**Spline rationalisation (2026-11-13, between P3 and P4): done, committed locally.** One core
package `scimba_jax/splines` (knots, bernstein, evaluation, extraction, insertion, projections,
cardinal; doc_math `splines/doc_math/01_splines_core.html`, NOTES `splines/NOTES.md`) replaces the
copies in mapping (`bsplines`, `bspline_gluing`, `field_mapping`, `bspline_fitting`), basis
(`analytic_bases`, `spline_1d`, `hermite_bezier`, `tensor_factors`, `dof_map`), `meshes/cell_maps`,
`transfer/spline` and the interpolation spaces. Old public names re-exported
(`basis/spline_1d.py` is now a re-export module), private copies removed, plasma `fill_cells` /
`fill_gmsh` import `splines.bernstein_rows`.
- Bit-identical: 3283 arrays before/after, JAX and torch, 0 differ.
- The P3 traced Cox-de Boor prototype is in (`knot_pattern`, `cox_de_boor_rows`, `cell_rows`):
  host rows to 1e-13 with caps, one program for two patches of different breaks. Not wired yet
  (P3 item 6 / P7 cell family).
- Open decision: `bspline_prolong_1d` (uniform `SplineTransfer`) inserts knots rounded to 12 digits
  with scipy, 1e-12 off the exact Oslo matrix; kept for bit-identity, switching is one line.

| P4 Hodge and solvers | masses (weighted, axisymmetric), mixed masses, CONGA Hodge with per-patch weight-adjusted Kronecker PCG, the conforming option, MG by chain classes, Hiptmair on the spline `G`, FD per patch for V0, the HX option. Tests: (a)6, MG iterations on two refinements for the three Laplacians, vmap over two coefficients, 0 recompiles. | Opus design, Sonnet to write | 4 | +550 |
**P4 (part) auxiliary space preconditioner (2026-11-14): done, committed locally.** Files:
`solvers/spline_auxiliary_space.py` (`SplineVectorInterpolation` Pi from vector H1 splines,
`SplineMassInverse` patchwise Kronecker mass inverse `R_avg D^-1 M_hat^-1 D^-1 R_avg^T`,
`SplineAuxiliarySpace` Hiptmair-Xu with H1 V-cycles, `spline_auxiliary_space` factory), tests
`test_spline_auxiliary_space.py`, benchopt family `benchmarks_jax/spline_derham_preconditioners`,
doc_math solvers page 9, notes `solvers/notes/spline_auxiliary_space.md`.
- PCG its (rel 1e-8, H(curl), n = 8/16/32): O-grid flat at p = 2, 3, 5 (10/11/11, 11/11/11,
  11/13); one curved patch p = 2 11/13/16 (n = 64: 17), p = 5 15/17/19 (20), graded p = 5
  16/20/21; AFW stars p = 5 16/36/50. H(div) the same. kappa(B_M M) 3.7-4.0 one patch at p = 2..5.
- Open: single-patch (domain corners) growth of +1..3 per doubling, the p = 5 O-grid n = 32 case
  (fine container assembly above 4 GB), set-up compile count growing with the levels.
- Second pass (2026-11-14): the corner growth came from the `(H1_0)^2` vector auxiliary space
  (normal trace held too); the slip space (`slip_frames`, `SlipVectorCycle`) plus the locally
  scaled mass base (`"scaled-mass"`) make every layout flat: square p = 2 7/7/8/8, curved p = 2
  7/8/8/8, p = 5 8/9/9, graded 8 p = 2 8/9/9/9, p = 5 9/10/10, T-junction 7/8/8, O-grid
  10/11/11 (n = 8..64), H(div) the same. Set-up compiles per added level 18 -> 5 (H1
  infrastructure left: coarse mesh geometry, Galerkin projection, smoother power iteration).

**P4 status (2026-11-15): done for the items of the brief, committed locally.** Files:
`physical_models/classical_weakform/hodge_weak_form.py` (`HodgeWeakForm`, `axisymmetric_weight`),
`solvers/spline_hodge.py` (weighted / axisymmetric masses glued or broken, `broken_extraction`,
mixed `M_{curl,div}[w] = K T` through the quarter turn, `PatchMassInverse` weight-adjusted
Kronecker inverse refreshed in one jit, `SplineHodge` CONGA and conforming dual derivatives and
div -> curl Hodge with per-patch PCG, `with_weight_params`), `SplineDeRham.container(extraction=)`,
tests `test_spline_hodge.py` (20 tests, each under 8 s), benchopt `tau` datasets + `hodge` solver +
`run_tau`, doc_math solvers page 10 and page 9 section 7, notes `solvers/notes/spline_auxiliary_space.md`.
- ASP in `tau / alpha` = 1e-4 .. 1e4: the scaling was already Hiptmair-Xu (scalar cycle on
  `tau K0`, vector on `alpha K0 + tau M0`, smoother `s B_M s` from the operator's diagonal), no
  change. PCG (H(curl), n = 8/16/32): p = 2, 3 bounded on every layout (square 7/7/8 .. 7/8/8,
  curved 6/8/9 at 1e4, T-junction 7-8/8/8-9, O-grid 8-11/8-12/8-12); curved n = 64 at 1e4: 9.
  p = 5: tau = 1 8/9/9 (curved) .. 8/9/10 (T-junction), tau = 1e4 7/8/8, tau = 1e-4 +1 per doubling
  on domains with corners (9/10/11), the O-grid 12/13 (n = 8/16).
- Masses / Hodge (affine T-junction, exact checks): `int w |f|^2` to 1e-13 (w = 1, R), glue 1e-14,
  `T^T M_curl T = M_div`, `kappa(B M[R])` 1.13-1.23, Hodge of constants exact in 8 PCG iterations,
  dual derivatives adjoint; vmap over two weight fields = two set-ups, second batch 0 compiles.
- CONGA per-patch mass PCG (benchopt `hodge`, H1/H(curl)/H(div)/L2): square 1 (w = 1) and 3-5 (w = R),
  curved 4-6/17-18/17-18/4-5, T-junction 4-5/10-11/10-11/4-5, flat in h and p; O-grid vector members
  16/18/20 (p = 2), 21/22 (p = 5, n = 8/16): the per-component blocks drop the metric's off-diagonal.
- MG on two refinements (n = 4/8, two levels): H1 4/4, H(curl) 7/8 (also at tau = 1e-4, 1e4),
  H(div) 7/7.
- Not done (rest of the P4 row): MG by chain classes, Hiptmair on the spline `G` as an MG smoother
  beyond the ASP, FD per patch for V0, the ASP with coefficient FIELDS (the auxiliary forms take
  constants), 3D. Open: p = 5 small-tau growth (the V1 smoother: Chebyshev degree 6 gives 5/6/6
  instead of 8/9/10 on the square, default left at 3 pending a degree rule), memory growth of one long
  benchmark process (one case per process in the study), (V0, V2) mixed mass not built.

| P5 plasma stage 1 | `flux_segments`, `ogrid_core`, `to_derham`, `det J` certification including corners. Acceptance (b) on JET and ITER single null. | Sonnet; Opus on the X-point and O-grid | 3 | +350 plasma |
**P5 status (2026-11-14): stage 1 built, solver study partial; committed locally.** Plasma:
`flux_aligned_mesh/derham.py` (`oriented`, `ogrid_core`, `carry_breaks`, `flux_segments`,
`certify_jacobian`, `FluxDerham`, `flux_derham`), `FluxAlignedMesh.to_derham()`, tests
`tests/flux_aligned_mesh/test_derham.py`, benchmark `benchmarks/spline_derham_flux`, doc_math
page 11, NOTES "Spline de Rham on the aligned patches". scimba: `schwarz.CellStrips` on spline
containers (`container_cells`, strips through the segment interfaces; `PatchLines` removed).
- 14 patches (tails kept), seam and slit as self-segments, X-point a vertex of 8 corners, O-grid
  inside rho 0.2 (+4 t breaks so the centre's opposite sides match; 3 cap lines C^0 along s).
- det J certified on EVERY cell, corners included (no tolerance): JET 1049 / 1049, ITER
  1002 / 1002; X-point cells lower bound 0.068 / 0.060 (relative), corner angles about 44 deg.
- JET p = 2: chi = 1, Betti (1, 0, 0) curl and div, D1 D0 = 0 exactly, commuting diagram 1e-8
  (p + 2 Gauss points) / < 1e-11 (12).
- H1 MG (cell closures) NOT flat: 28 / 46 its (n = 2 / 4), cells of aspect 30-110 in the SOL
  and X-point layer; `PatchLines` multiplicative 10 / 12 / 15 (n = 2 / 4 / 8). Poisson rate 3.7
  (p = 2). ASP (defaults) H(curl) 26, H(div) 27 at n = 2; n = 4 above 4 GB in one process (rerun
  one case per process: batch in the P5 scratchpad, `rows.jsonl`).
- 2026-11-16, solvers flat (the "strips" rows of 2026-11-15 were cell closures: the benchmark CLI
  dropped the smoother). H1 MG with multiplicative `CellStrips`: JET p = 2 4 / 5 / 5 at
  n = 2 / 4 / 8, ITER 4 / 5 / 6, p = 3 4 / 4 (JET), 4 (ITER n = 4). ASP with Chebyshev over the
  additive strips in its H1 cycles: JET p = 2 H(curl) and H(div) 16 / 16 at n = 2 / 4 (closures
  26-27 / 41-42).
- Set-up / programs (JET p = 2): H1 MG 38 / 42 / 60 s and 145 / 185 / 244 programs -> 5.0 / 6.1 /
  11.0 s and 55 / 56 / 60; ASP 45 / 64 s, 246 / 291 -> 12.5 / 17.3 s, 82 / 85 (scimba db03c52e5,
  a135deafe, 8f75f5772, 9a84bac30, 363ac0d6a: padded map programs, chained reparametrised jets, host
  volume geometry, set-up batches in chunks of 256, host paths for eager ops). Still per level: the Galerkin
  projection, the ASP's Chebyshev bounds. Warm solve JET n = 4: 0.11 s for 5 iterations. Solvers
  notes `spline_auxiliary_space.md`, plasma doc_math page 12.
- Open: the ASP's 16 against 7-11 on the synthetic layouts, p = 3 / 5 at n = 8 on the real meshes
  (memory near 4 GB), the cold solve compile (3.5-8 s), the per-level Galerkin projection program,
  rates r1-r3 of the vector Hodge-Laplacians (inhomogeneous vector data missing), wall (stage 2).

| P6 MHD-flavoured test | (c) in a scimba example (square, O-grid) and a plasma example (JET), with a doc_math section. | Sonnet, Opus review | 2 | +300 |

P6 status (2026-11-16, user decision: two time-harmonic examples on JET instead of an MHD loop): DONE through the shifted-operator API (`notes/shifted_operator_api_plan.md`, section 7), plasma a11e732, doc_math page 13. Open: n = 8 memory, Pi cost.

**P7s status (2026-11-17): general spline API, steps 1-5 of the user's list; committed locally.**
- Step 1, memory: the ASP's H1 cycles keep their finest level as a sparse `MatrixLevel` after the
  set-up (`MG.with_matrix_levels`, held Dirichlet DOFs kept, ELLPACK rows), the containers'
  per-quadrature tables released; P5 Poisson (`spline_derham_flux`) the same. JET H(curl) p = 2
  n = 8: killed at 6.4 GB -> 5.9 GB peak, 43 iterations (table in solvers/notes/
  spline_auxiliary_space.md). The strip factors are now the largest storage.
- Step 2, `Pi`: blocks grouped by exact shape, `Pi` / `Pi^T` 14.4 / 16.2 -> 2.0 / 2.0 ms at n = 4.
  No single sparse matrix: the patch blocks of `Pi` are dense (dense 1D inverses).
- Step 3: point evaluation of the vector spline containers (`VariablesVectorElement.
  cell_coefficients` / `cell_value`, `container.variables.evaluate(x)`); used by plasma
  `jet_time_harmonic.py` (fields on an (R, Z) grid).
- Step 4, generalised blocks (`splines_generalized_blocks_plan.md`): most of its target is in
  through P3 (per-patch breaks, `MacroMesh.from_segments`, T-junctions, caps, one program for
  every patch) and the `splines` core package (`bezier_rows` on any knots, `knot_insertion_matrix`):
  its P1 is done. Not done: see the gaps below (C^1 segments, break-removal MG, non-matching
  nested knots on a segment).
- Step 5, interface check: `tests/test_jax/linear_approximation/test_spline_interface_check.py`
  (10 tests, each < 3.5 s) and six examples next to the Lagrange ones, with MG / block Schur /
  fast diagonalisation solvers (heat with moving Dirichlet RK4 + SDIRK, Newton `u^3`, Stokes
  block Schur, Nitsche + Robin, vector elasticity, batch + gradient). New generic bricks:
  `spline_derham_space(..., out_dim)`, `FastDiagonalisationPreconditioner`,
  `schur.FastDiagonalisationInverse`.

### General API gaps (interface check, 2026-11-17)

1. **Spline Taylor-Hood pair.** The maximal-smoothness pair `(S^{p,p-1})^2 x S^{p-1,p-2}` is not
   uniformly inf-sup stable with the velocity held on the whole boundary: a second pressure
   kernel mode peaked at the corners and `beta^2` = 0.143 / 0.071 / 0.028 at 4 / 8 / 16 cells
   (p = 2; also p = 3). The stable pair keeps the regularity, `(S^{p+1,r})^2 x S^{p,r}`
   (Bressan-Sangalli): `beta^2` = 0.214 / 0.208, as Q2/Q1. Nothing in the API stops a user from
   picking the unstable pair; `solve_stokes_splines_2d.py` claimed it stable (corrected).
   **Status 2026-11-19: guarded.** `saddle_container(kinds=("h1", "h1"))` refuses any pair
   other than `(S^{p+1,r})^2 x S^{p,r}` (degree one more, the same regularity), the message
   naming the stable velocity (`test_an_unstable_spline_taylor_hood_pair_is_refused`). A
   single-patch pair assembled by hand through `EllipticSaddleScheme` is not checked.
2. **Div-conforming Stokes** (H(div) velocity x L2 pressure, pointwise solenoidal) needs interior
   penalty faces inside the saddle-point FEM assembly: not available.
   **Status 2026-11-18: done** on multipatch spline containers:
   `saddle_container(seq, seq, StokesWeakForm(vector_element=True), g, kinds=("hdiv", "l2"))`,
   tangential SIPG across the interfaces (`TangentialSIPGFlux`, face terms of
   `ConformingMultiSpaceFEscheme(flux=)`), tangential Nitsche on the boundary
   (`TangentialNitsche`). `div u_h = 0` to round-off, pressure robust, O-grid inf-sup 0.31 / 0.33
   (notes/multi_space_container_plan.md, Status). Open: face terms in the element blocks
   (triplets, block linearisation), a nonzero normal datum.
   **Status 2026-11-18 (later).** Face terms in the element blocks done
   (`ConformingBlockStructuredFEscheme(flux=)`, multi-space per space): `_block_apply` and
   `coo_from_blocks` equal the JVP (2e-15), the multi-space container has triplets, Galerkin
   coarse levels project the face blocks on the parent cells. Velocity MG on the H(div)
   container (face-pair Schwarz): CG 6 / 8 / 9, Stokes MINRES 43 / 40 at 4 / 8; batch over nu
   = loop, 0 compilations. The old MINRES growth (78 / 101 / 115) was an absolute tolerance on a
   right-hand side growing like `h^-1.5`: 59 / 65 / 70 / 73 relative. Star5 (valence 5) inf-sup
   0.192 / 0.184 / 0.175 / 0.171 at 2 / 4 / 8 / 16. Open: a nonzero normal datum.
3. **Exact mass inverses only on structured single patches.** `FastDiagonalisationPreconditioner`
   / `FastDiagonalisationInverse` need a scalar tensor space on a structured mesh with a constant
   diagonal coefficient. On a multipatch spline container there is no exact H1 mass inverse
   block (the vector members have `SplineMassInverse`); a pressure mass there falls back on
   Jacobi-Chebyshev, whose Wathen bound is loose for p >= 2 (88-151 MINRES iterations against
   46-55 on the square).
   **Status 2026-11-19: done.** `PatchMassInverse(pressure, "h1", broken=False)` (the glued
   weight-adjusted Kronecker inverse of `spline_hodge`, already there for the Hodge
   operators) is the pressure block through the new generic `schur.OperatorInverse`:
   `kappa(B M)` 1.34 at 4 and 8 cells per patch (Jacobi 67 / 62); Stokes `(S^{3,1})^2 x
   S^{2,1}` on two patches, block diagonal + MINRES 35 / 33 / 35 at 4 / 8 / 16 cells per
   patch (Chebyshev 8 steps 71 / 80 / 79, 16 steps 53 / 57 / 55), warm solve at 16 cells
   57 ms against 92 (`test_block_schur_on_the_spline_pair_is_flat_in_h`).
4. **One fast-diagonalisation set-up per distinct `a_ii`.** A tableau with several diagonal
   values (Crank-Nicolson: 0 and 1/2) needs one preconditioner per value; the time scheme takes
   one preconditioner for all stages.
5. **The six cases were checked on single structured spline patches** (`cartesian_mesh`). On a
   multipatch `SplineDeRham` container, the time scheme (`TimeDiscreteFEscheme`), the saddle
   scheme (`EllipticSaddleScheme` with container spaces) and `solve_pure_batch` over a container
   were not exercised.
   **Status 2026-11-18.** Time loop and batch done on a two-patch `SplineDeRham` container
   (tests `test_heat_on_a_two_patch_spline_container_is_exact`,
   `test_vmap_of_a_spline_container_over_a_coefficient_equals_the_loop` in
   `test_spline_derham_multipatch.py`). Two fixes: `scimba.random` drew on the host from a traced
   key when a jit ran under `ensure_compile_time_eval` (the time loop's stage template, through the
   sum-factorisation probe); `SplineDeRham.container` with a traced weak form now prepares on a
   `stand_in` and copies with the traced model (it leaked a tracer under `solve_pure_batch`).
   Saddle scheme: not a spline gap, there is no multi-space container at all (Lagrange neither).
6. **Generalised blocks still missing** (from `splines_generalized_blocks_plan.md`): C^1 (G^1)
   continuity across segments for the scalar space (the de Rham members are C^0 across patches);
   MG by break removal for breaks that do not come from a uniform refinement
   (`SplineDerhamTransfer` asks an integer cell ratio per axis and regular children); knots that
   are nested but not equal on the two sides of a segment.
   **Status 2026-11-18: MG by break removal done.** `SplineDerhamTransfer` takes any nested
   breaks (parents from the breaks), `SplineDeRham.coarsened()` / `removed_breaks` (every other
   break inside each macro piece, odd pieces refused), `SplineDeRham.hierarchy(kind, form,
   n_levels)` on `transfer.hierarchy.build_hierarchy_levels`. Prolongation exact (<= 2e-15).
   H1 PCG at 8 / 16 / 32 cells per patch: breaks of no rule on the annulus 4 / 4 / 4; graded
   T-junction 7 / 8 / 10, O-grid 7 / 9 / 11, annulus 4 / 6 / 9 (the same counts as the
   uniform-refinement hierarchy: the growth is the graded cells' smoothing, uniform breaks give
   4 / 4 / 4); H(curl) / H(div) AFW stars on the T-junction 10 / 14 at 8 / 16. Open: C^1 across
   segments, nested non-equal knots on the two sides, odd pieces, a smoother for stretched
   cells.
   **Nested non-equal knots, inventory (2026-11-19, nothing coded).** Two layers refuse
   them, not one: (a) the mesh, `_segment_faces_and_caps` (block_structured_mesh.py:439,
   one-to-one cell pairing along a segment, cap propagation by cell index); (b) the
   extraction, `spline_derham_extraction` (a signed permutation). What helps: the caps
   (C^0 lines at segment ends) keep every trace function inside one segment, so the
   fine trace is `T` (closed-form knot insertion on the segment, B-splines for H1,
   D-splines times the parameter-length ratio for the tangential / normal traces)
   times the coarse one; D-spline insertion commutes with the incidence (P1, 2e-16);
   `ExtractionOperator` already carries weighted rows (gather sign 0, ELL block); the
   interface face pairs have a non-conforming path (`_non_conforming_rows`) for the
   older macro-meshes. To change: segment faces as nested sub-face pairs, caps propagated
   by parameter, interface pairs through the non-conforming rows (face terms of the
   H(div) Stokes), `CellStrips` through a segment (strips.py:604), `E = E_perm X` with
   the coarse side as masters, `R_avg` over the weight-1 copies, `P_k`, `Pi_k`; then the
   preconditioner tables (`_global_tables` of the mass inverses, ASP `Pi`). Estimate
   2-3 days; it shares the segment layer with C^1 across segments (P3 of
   splines_generalized_blocks_plan.md): plan both together.
7. **Strip smoother storage**: dense `~99 x 99` factors per strip, the largest set-up storage of
   the ASP at n = 8 (banded storage would save about 40 % at this width, `BandedLU` declines it).

| P7 later | 3D: poloidal complex x periodic spline (or Fourier) toroidal complex, `V^k_3D = sum V^i_pol x V^j_tor`, `E = E_pol.kron(E_tor)`. Stage 2 fill patches (Coons). Per-cell sum factorisation of vector families. Deletion of the plasma pieces path once both spline routes are accepted. | Opus design | later | |

**P7 (3D toroidal product) design (2026-11-18).**
- Members `V^k = sum_{i+j=k} V^i_pol x V^j_tor`: V0 = H1 x S, V1 = H(curl) x S + H1 x D,
  V2 = H(div) x D + L2 x S, V3 = L2 x D; S the periodic C^{p-1} B-splines of degree p on `n`
  equal cells of `[0, L)`, D the periodic D-splines (1-forms), `n` functions each
  (`splines.PeriodicSplineComplex1D`: circulant incidence `G`, Greville interpolation and
  histopolation, 1D masses, the attributes of `SplineProjections1D`).
- In logical `(s, t, phi)` a patch is a 3D tensor patch with a periodic third axis; the 3D
  components are the 2D members end to end (`(B_s, B_t)` is the 2D H(div) member, so the 2D
  H(div) convention is the 3D 2-form's). So: `D^pw` = the existing 3D incidence per patch with
  the periodic `G` on axis 2 (`spline_derham_incidence(periodic=)`), times `sign det J` into
  2- and 3-forms (the 2D rule); `E_k = kron(E_pol, I)` per block (no toroidal extraction),
  `D_k = R_{k+1} D^pw E_k`; `Pi_k^pw` = `SplineDerhamProjections` with the periodic axis object.
  Equivalent Kronecker form checked by hand: curl `(E_pol, E_phi) -> B_pol = -T^T E_pol x G +
  rot E_phi x I`, `B_phi = curl E_pol x I`; div `= div B_pol x I + B_phi x G`.
- Torus `(R cos phi, R sin phi, Z)`: Jacobian `diag(J_pol, R)` on `(e_R, e_Z, e_phi)`;
  pull-backs `(J^T E_pol, R E_phi)`, `(R |det J| J^-1 B_pol, |det J| B_phi)`, `R |det J| rho`;
  masses `M_pol[R] x M_S` on S blocks, `M_pol[1/R] x M_D` on D blocks (`spline_mass`).
- Solvers: the toroidal matrices are circulant symmetric, so the real DFT (the `FrequencyMG`
  transform) gives one poloidal problem per frequency; one poloidal MG (Galerkin levels by
  break removal) refreshed per frequency with `sum_t f_t(l) w_t B_t` in one `lax.map`
  (`transfer/spline_toroidal.ToroidalModeMG`); H(curl): block diagonal (poloidal H(curl) with
  AFW stars, E_phi with H1 cycles) plus the gradients `D_0 B_0 D_0^T`.
- Not built in this pass: Fourier toroidal factor (no exact 1D complex of the same form; a
  Fourier mode is a frequency of the preconditioner already), stage 2 fill patches, per-cell
  sum factorisation of vector families, plasma pieces deletion.

**P7 status (2026-11-18): 3D toroidal sequence done (not committed).** Files:
`splines/projections.py` (`PeriodicSplineComplex1D`, +90), `basis/derham.py` (`periodic=`,
+13 net), `basis/spline_patch.py` (an axis given as projections, +2), `basis/spline_multipatch.py`
(`ToroidalSplineDeRham`, `MEMBERS_3D`, `PAIRS_3D`, +234), `transfer/spline_toroidal.py` (new,
348: `ToroidalModeMG`, `ToroidalHodgePreconditioner`, `held_operators`), tests
`test_spline_derham_toroidal.py` (11 tests, 24 s serial), doc_math basis page 9 section 6,
basis notes `splines_de_rham.md` and transfer notes.
- Exactness: `D_1 D_0 = 0`, `D_2 D_1 = 0` exactly; Betti (1, 2, 1, 0) annulus x circle,
  (1, 1, 0, 0) O-grid x circle; dims = products; 1D `G Pi_0 = Pi_1 d` 1e-15; 3D commuting
  1.3e-15 / 1.7e-15 / 1.6e-16 (O-grid, 12 Gauss points); torus masses exact to 1e-10.
- Eighth of a torus (R0 = 3, annulus 0.5 < r < 1, p = 2, n cells per patch = n toroidal):
  Poisson `|u_h - Pi u|_M` 1.9e-3 / 8.6e-5 / 4.9e-6 (n = 4 / 8 / 16), PCG (1e-10) 5 / 5 / 5;
  curl-curl + mass 1.7e-2 / 8.1e-4, PCG 9 / 10. Batch over `tau` = loop (1e-8).
  Compiles: 7 programs at 11 and at 13 toroidal cells.
- H(div) (grad-div) preconditioner done 2026-11-19 (ADS split, PCG 13-16 for
  `tau` 1e-2..1e2, flat from n = 4 to 8; basis notes `splines_de_rham.md`).
- Open: set-up time of the H(curl) and H(div) preconditioners (about 9 s at
  n = 8: four poloidal hierarchies, nine containers); private names of `frequencies.py` /
  `multigrid.py` used by `ToroidalModeMG` (move it next to `FrequencyMG` after the solvers
  refactor); non-uniform toroidal cells; the per-patch host loop of the projections.

Effort for P1-P6: about 17.5 working days, 3.5 weeks with reviews. The 1D
layer (P1) and the chain-class coarsening (P4) are the same objects as P1/P4
of the 2026-11-08 plan. They are written once and serve both the scalar C^1
spline route (cell list, G^1 mode) and this C^0 de Rham route (tensor
patches).

## 6. Risks

1. **X-point Jacobian.** At the X-point `grad psi = 0`, and a fitted aligned
   map can degenerate at the corner: the Piola terms grow like `1/det J`,
   and the rates drop locally.
   - Mitigation: certify `det J` on the corner cells (today they are
     excluded), measure the local error, keep the decoupled corner knots.
   - Fallback: a small non-aligned X-point patch.
2. **Interface parametrisation.** The identification is exact only if each
   segment is an affine change of parameter AND the two maps agree on the
   curve.
   - A non-affine match (arclength on one side) gives a different space with
     a small, silent trace jump. A refit to the gluing tolerance is not
     enough for round-off `div B`.
   - Guard: the matching residual of `interface_jumps` at 1e-12, and the
     `div B` round-off test itself.
3. **Degree 5 conditioning.** The B-spline mass condition grows roughly like
   `4^p` (about 1e3-1e4 at `p = 5`).
   - Histopolation on graded knots with ratio 8 at `p = 5` must be checked
     (Greville intervals can become slivers).
   - Mitigations: D-splines, banded LU with pivoting, condition numbers
     reported in the tests. Quadrature at `p + 2` points on mapped cells.
4. **Anisotropy.** Tokamak cells reach aspect ratios of 1e3 near the
   separatrix, and Hiptmair point smoothing may degrade.
   - Fallback: line or strip Schwarz along the long direction (cell strips,
     as for V0), or HX with FD per patch.
5. **Program count with about 11 unequal patches.** If the cell family path
   does not cover vector families quickly, patches fall back to per-shape
   groups, about 11 programs per level. Bucket padding is required before
   P5 acceptance.
6. **Averaging `P` at vertices of valence above 2** does not commute with
   `D`. Exactness uses `D^pw P`, never `P D`. To check in P3 that no
   operator relies on the wrong order.

## 7. Open decisions for the user (each with a proposal)

- **D1. Non-uniform knots.**
  - Proposal: a piecewise-affine `phi` composed into the patch map, with the
    knots carried by per-cell rows. `Mesh` is untouched, the old cases stay
    bit-identical, and it costs about 150 lines.
  - Alternative: `Mesh` with native breaks, which touches 46 call sites in
    17 files.
- **D2. Basis of the reduced factors.**
  - Proposal: D-splines in the new multipatch sequence. They give an
    incidence `D`, a `+-1` interface identification whatever the segment
    scaling, and a natural histopolation.
  - The single-patch constructor keeps B-splines by default. Switching it
    later is only a rescaling of DOFs.
- **D3. Default Hodge discretisation.**
  - Proposal: CONGA / broken FEEC (Psydac, Struphy) by default. It uses
    patch-local mass inverses with `P`.
  - The fully conforming Galerkin version stays as option and oracle.
- **D4. Batching across unequal patches.**
  - Proposal: keep `meshes/cell_family.py` (the 2026-11-08 plan wanted to
    delete it) and extend it to vector spline families. That gives one
    program per space and degree, padded to buckets.
- **D5. Knots across interfaces.**
  - Proposal: require matching knots on every segment, and refuse nested
    or non-matching ones, in stages 1 and 2. Plasma `conform` already
    guarantees it.
- **D6. O-grid core.**
  - Proposal: a 5-patch O-grid disk inside `rho_in = 0.2` plus the existing
    core annulus, about 11 patches in total.
  - Alternative: 4 ring patches running from the square to the separatrix,
    with one fewer interface ring. It rebuilds the core patch, so it is
    riskier for the alignment.
