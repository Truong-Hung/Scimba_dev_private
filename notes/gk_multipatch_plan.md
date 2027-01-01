# Isoparametric geometry and C^k / G^k multipatch continuity: design plan

Status: plan validated (section 9). S0 to S3 implemented 2026-10-26, S4,
S5, S6 and S9 2026-10-28, S7 2026-10-29 (status line under each step in
section 5), with the S4 open items on gluing data (3D faces, second
order); S8 (a) and (b) 2026-10-31 in scimba-plasma-dev (status under S8).
Open questions in section 8, decisions in section 9.

References. Guillard and Nkonga, note on Hermite-Bezier (HB) elements
(order n, degree N = 2n + 1, C^nu / G^nu, scaling factors beta, isoparametric
formulation). Czarny and Huysmans, JCP 2008 (JOREK bicubic Bezier). Bhole et
al. 2022 (polar singularity of the HB grid). Tokamesh, Inria RR-9230 (G^1 B-spline
patches, eq. 32). Collin, Sangalli and Takacs, CAGD 2016, and Kapl, Sangalli and
Takacs, 2017-2019 (analysis-suitable G^1 parametrisations, C^1 multipatch
isogeometric spaces, C^2 super-smoothness at vertices). Toshniwal, Speleers and
Hughes 2017 (smooth polar splines, smooth splines at extraordinary points by
extraction). Borden et al. 2011 (Bezier extraction).

Related plans and notes: `fourier_toroidal_plan.md`, `schwarz_dd_plan.md`,
`multigrid_plan.md`, `tensor_galerkin_plan.md`; the basis, mapping, transfer
and schwarz NOTES (HB sections of 2026-10-26); scimba-plasma-dev
`docs/flux_mesh_plan.md` and `flux_aligned_mesh/multipatch.py`.

---

## 1. What exists and where it stops

- Patch geometry: one `_QuadMapping` per macro-cell (`quad_mappings.py`):
  bilinear, transfinite, composed, `LagrangeQuadMapping` (Q_p, 2D and 3D),
  `SplinePatchMapping` (a `BSplineSurface` on a parameter rectangle). Each
  patch is a structured `Mesh` on the logical grid of its macro-cell.
- B-spline geometry toolkit (`bsplines.py`, `bspline_fitting.py`) and the
  Tokamesh G^1 gluing (`bspline_gluing.py`: `conform`, `glue_g1` with one
  constant ratio per interface, `refine_corners`, `split_junctions`,
  `interface_defects`). The flux-aligned mesh of scimba-plasma-dev produces
  `GluedPatches` (cubic C^2 surfaces, cells chosen apart from the knots by
  `cell_breaks`, G^1 given up within a radius of the X-points).
- Spaces: Lagrange, B-spline (Bezier extraction, `BSplineDofMap` window),
  HB phase 1 (`hermite_bezier.py`): global DOFs are physical derivatives
  along the physical axes, so it is restricted to axis-aligned boxes;
  `_CellGeometry` refuses any other cell with the phase-2 message.
- Strong gluing: `ConformingBlockStructuredFEscheme` reads a `BlockDofTable`
  (`patch_to_global`, optional `patch_signs`, `owner`): gather per patch,
  vmapped patch residual or blocks, scatter-add, global Dirichlet lifting.
  `ConformingPatchTransfer` is gather, patch transfer, averaged scatter.
  Schwarz and GDSW/Nicolaides/GenEO work on the global vector of a
  container. Sum factorisation (`tensor_assembly.py`) works per patch on a
  `TensorBasis` (section x Fourier, section x 1D factor).

The gap: every gluing above is one entry of weight +-1 per patch DOF. C^1
across a curved interface needs a patch DOF to be a combination of several
global DOFs with geometric weights. That is the extraction operator below.

## 2. Mathematical formulation

### 2.1 Spaces and maps

Patch p, reference coordinates y in [0,1]^d, local tensor-product space
V_p = span(phi_{p,j}) (B-spline with knots, HB on breaks, Lagrange Q_p,
Bernstein), local coefficients c_p in R^{n_p}. Patch map
F_p(y) = sum_j X_{p,j} psi_{p,j}(y), psi in a geometry space G_p, or an
analytic map. A function on patch p is u = u^_p o F_p^{-1}, u^_p in V_p
(pull-back space). Isoparametric: G_p = V_p and the geometry coefficients are
extracted by the same operator as the solution, X_p = E_p X with X the global
geometry DOFs (section 2.6). Analytic maps and `SplinePatchMapping` are the
case G_p != V_p.

Global space: c = E g, g in R^N, E = [E_1; ...; E_P], E_p in R^{n_p x N},
sparse. Assembly: A = sum_p E_p^T A_p E_p, residual r = sum_p E_p^T r_p(E_p g).

### 2.2 C^k across an interface

Interface Gamma between patches p and q (a whole side of each, conforming in
topology). Physical C^k means D_x^alpha u_p = D_x^alpha u_q on Gamma for
|alpha| <= k. With the transition map T = F_p^{-1} o F_q (defined near Gamma
on the side of q, extended by the polynomial jets), the condition is

    d_n^j ( u^_q - u^_p o T ) = 0 on Gamma,   j = 0..k,

n the reference direction normal to Gamma in q. Tangential derivatives follow
from the lower orders, imposed as functions along Gamma. Faa di Bruno:

    j = 1:  d_n u^_q = D u^_p . d_n T
    j = 2:  d_n^2 u^_q = D^2 u^_p [d_n T, d_n T] + D u^_p . d_n^2 T

and the jets of T come from those of the maps by implicit differentiation:
D T = (D F_p)^{-1} D F_q, D^2 T = (D F_p)^{-1} (D^2 F_q - D^2 F_p [DT, DT]),
and so on (a triangular recursion, one solve with D F_p per order). Every row
is linear in (c_p, c_q): together they form the constraint matrix C, and the
glued space is {c : C c = 0}.

Implementation form (equivalent, simpler to make generic): equality of the
PHYSICAL jets of the two sides at sample points of Gamma, each side's
physical derivatives obtained from its parametric ones by the chain rule
through F (grad_x = J^{-T} grad_y; the Hessian adds the -J^{-T} (grad_x u .
D^2 F) J^{-1} term). Only the basis evaluation with parametric derivatives
and the jets of F are needed, so any product basis works.

Exactness of sampling. The physical jets are rational in y (J^{-1}).
Multiplying by the right power of det J gives a polynomial identity per
span, of degree bounded by the degrees of V and G; sampling deg + 1 points
per span is then exact. The builder samples that cleared form, oversamples
by a margin, and checks the result a posteriori at random points of Gamma
(residual <= 1e-12 relative, else it reports that exact C^k is not
attainable there, section 2.5).

### 2.3 The particular cases (what E is)

| Interface | T on Gamma (k-jet) | Rows of E |
|---|---|---|
| C^0 conforming nodal (today) | trace match | one entry, weight 1 (`BlockDofTable`) |
| RT / Nedelec (today) | trace match | one entry, +-1 (`patch_signs`) |
| HB phase 1, axis-aligned boxes | identity in physical axes | one entry, weight 1 |
| C^k, parametrisations aligned (one smooth map cut in two) | signed permutation of the square | signed permutation, with the swap d_s <-> d_t in the derivative DOFs |
| same, different cell sizes | affine: permutation and scale | signed permutation times h_q^a / h_p^a (the beta of the note) |
| Tokamesh G^1, eq. 32 (`glue_g1`) | 1-jet (sigma, rho n), rho constant | two-term rows per transverse column, weight rho h_q / h_p |
| conforming B-splines, same knots, regularity r >= k | identity | the window identification of `BSplineDofMap` |
| general G^1, gluing data rho(sigma), mu(sigma) | rational | banded rows along Gamma, possibly locking (2.5) |

The first rows are the current DOF maps: the present `DofMap` /
`BlockDofTable` is the case where E is a (signed) permutation.

### 2.4 Extraction from constraints

- Clusters: the constraints are local, so C is decomposed by entity. Vertex
  clusters (the local DOFs within k + 1 index layers of a vertex in every
  patch around it) are treated first, by a dense rank-revealing solve
  (column-pivoted QR). Edge (and in 3D face) clusters then hold the rest of
  each interface strip with the vertex DOFs fixed; with constant gluing data
  each transverse column is its own tiny cluster, otherwise the cluster is
  banded. Cost linear in the number of interface DOFs. A single dense QR on
  the union of all interface strips is not an option: through the vertices
  that union is connected and holds 1e4 DOFs on the flux mesh.
- Reduced row echelon form on a determining set M (one master local DOF per
  global DOF): E restricted to the rows of M is the identity, every other
  (slave) row a combination of masters. Consequences:
  - E has full column rank by construction, so E^T A E is SPD when A is SPD
    on the range of E;
  - dim V = sum_p n_p - rank C;
  - a left inverse is a gather, R g = c[M], R E = I: no pseudo-inverse in the
    multigrid (section 2.7);
  - interior local DOFs are masters of themselves, so E is the identity on
    the patch interiors and only the interface rows carry weights.
- Pivot priority: boundary-constrained local DOFs first (Dirichlet, 2.8),
  then the patch with the smaller index (as `owner` today), then the largest
  pivot. Rows scaled by h^j so that a derivative row does not read as a
  dominant pivot (the trap `bspline_fitting` met with its constraint rows).
- Rank tolerance: relative 1e-10 on the scaled rows; the smallest kept
  singular value is reported (a nearly degenerate geometry, X-point or pole,
  shows up there).

### 2.5 Interfaces where only G^k holds

With clearing denominators, the G^1 condition reads
alpha_q d_n u^_p + alpha_p d_n u^_q + beta d_sigma u^ = 0 with alpha, beta
polynomial gluing data (determinants of Jacobian columns). Known results
(Collin-Sangalli-Takacs, Kapl-Sangalli-Takacs): with alpha, beta of degree
<= 1 (analysis-suitable G^1) and spline spaces of degree p >= 3 and
regularity r <= p - 2 near the interface, the exact C^1 space has optimal
approximation; otherwise it locks (the constraints force d_n u^ along Gamma
into a smaller space, the rate drops). Consequences for us:

- HB bicubic (p = 3, r = 1) and HB quintic for C^2 (p = 5, r = 2) satisfy the
  degree and regularity hypotheses.
- Cubic C^2 B-splines satisfy them only with trivial gluing data (constant
  rho, mu = 0), which is what `glue_g1` produces. With non-constant data the
  regularity must be lowered next to Gamma (knot insertion, nested).
- Non analysis-suitable interfaces: the builder still returns the exact C^1
  subspace, flags the interface (rank of the interface constraints above the
  analysis-suitable count) and offers the alternatives of question Q2.
- Where the geometry is only C^0 (next to the X-points, inside the gluing
  radius of `glue_g1`), physical C^1 is not available without severe
  locking: those interfaces are glued C^0 (Tokamesh's choice: C^1 lost in
  the cells touching the X-point) until step S9 builds a local E there.
- Written in terms of the change of reference coordinates across the
  interface, T = F_a^{-1} o F_b: d_n T = (lambda, mu) (normal and tangential
  parts in a's reference frame; lambda = alpha_b / alpha_a, mu = beta /
  alpha_a above). Trivial data: lambda constant, mu = 0, in any dimension.
- 3D faces (implemented 2026-10-28): only the trivial class is recognised.
  No analysis-suitable class is established for volumes (the two-patch
  results of Birner, Juttler and Mantzaflaris cover trilinear patches), so
  a non-trivial face (a ratio varying over the face, a constant shear) is
  refused by default and kept by `gluing="exact"` as a diagnostic. Measured
  on two cubic C^2 B-spline hexahedra: the exact C^1 subspace has 185
  (varying ratio) and 195 (shear) DOFs against 200 for trivial data, so it
  does lock.
- Second order (C^2, implemented 2026-10-28): d_n^2 T = (nu, kappa) from
  J_a d_n^2 T + D^2 F_a [d_n T, d_n T] = d_n^2 F_b. The C^2 condition is
  d_nn u_b = lambda^2 d_nn u_a + 2 lambda mu d_ns u_a + mu^2 d_ss u_a +
  nu d_n u_a + kappa d_s u_a. Trivial at second order: first order
  trivial, nu constant and kappa = 0 (each condition then relates
  coefficients one by one, no locking whatever the regularity). Affine to
  second order (lambda, mu constant, nu = kappa = 0, 2D): analysis-suitable,
  a case of the bilinear-like G^2 parametrisations of Kapl and Vitrih
  (optimal C^2 spaces for p >= 5, r <= p - 3, which is the rule r <= p -
  1 - k). Everything else is general: the bilinear-like G^2 class beyond
  the affine case is not recognised (refused, safe side). Measured on two
  quintic HB patches with trivial first-order data: nu varying along the
  interface or a tangential kappa leave the exact C^2 subspace 2 and 1 DOFs
  smaller (133 and 134 of 135); both were accepted by the first-order check
  alone.

### 2.6 Isoparametric HB with scaling factors (the note, JOREK)

Global geometric DOFs per vertex: the point and derivative vectors in a
vertex frame (unit vectors X^^p of the note); per element e and vertex v
the local coefficient is beta^{p,e}_v times the global one, possibly coupling
orders (G^2: the second derivative picks up a multiple of the first). This
is an E with fixed structure (vertex-major blocks, weights the betas), the
same for x and for u:

    x_e(s) = sum_k beta_{k,e} H_k(s) x_{g(k,e)},  u_e = sum_k beta_{k,e} H_k(s) u_{g(k,e)}.

Derived here (to be checked numerically in S5): along an edge the cross
derivative of element e is sum over the two ends of beta^e_{n,end} times
fixed fields of sigma; physical C^1 needs d_n u_e = rho d_n u_e' + mu d_sigma u
with the same rho, mu as the geometry for every u, which holds if and only if
beta^e_n / beta^e'_n is the same at both ends of the edge (constant ratio,
eq. 32 again). With a varying ratio the scheme is C^1 at the vertices and G^1
only, with a gradient jump inside the edge. The builder checks the ratio and
reports the edges where it varies. The generic builder of 2.4 applied to the
same geometry must give the same space when the ratio is constant (test).

Checked in S5 (2026-10-28, `test_isoparametric_hb.py`): CONFIRMED. With a
constant ratio on every edge, the frame space is the exact C^n space of the
generic builder (rank test, n = 1 and 2, with random per-vertex scalings of
the frame vectors and one element with swapped axes). With rho_0 != rho_1
on one edge, the gradient jump of a random field is 0 and 2e-16 at the two
vertices and 1.5e-2 to 0.12 inside. The argument, made precise: a field
whose only non-zero DOF is the normal frame vector of end k has d_sigma u =
0 on the edge and d_n u_e' = rho_k d_n u_e there, so C^1 (d_n u_e' = lambda
d_n u_e + mu d_sigma u with the geometry's lambda, mu) forces lambda =
rho_0 and lambda = rho_1 on the open edge. One wording corrected: "G^1
only" says nothing in 2D, where every regular C^0 planar multipatch
geometry is G^1; what happens is that the geometry stays C^0 and regular,
its gluing data stop being analysis-suitable (the generic builder reads
them as "general": ratio variation 0.29, analysis-suitable defect 5.7e-3),
and the isoparametric space is C^1 at the vertices only. For n >= 2 the
builder checks the sufficient condition B^e'[p, r] = rho^p B^e[p, r] (an
affine change of the normal variable); whether it is also necessary for
C^n was not derived. The note itself was not available here to compare
its statement with this one.

Inside a patch the betas are the logical cell sizes (h^p of phase 1 in the
logical frame), so a structured patch needs no beta table: betas appear only
at patch interfaces and at vertex frames. A JOREK-like unstructured HB mesh
is the limit of one-cell patches, handled by the same E.

### 2.7 Refinement, nestedness, prolongation

V_c is a subspace of V_f when (i) each local space is nested (h-refinement
of the cells, knot insertion; HB S^{N,n} under bisection), (ii) both levels
use the same maps F_p exactly (true for field mappings refined by exact
embedding and for analytic maps; the mesh hierarchy NOTES already require
the boundary not to be re-queried), (iii) the constraints are the exact C^k
conditions (2.2) or level-independent point conditions (C^2 at a vertex,
polar jets). Then

    P = R_f P_loc E_c   (R_f the master gather of the fine level)

is exact: P_loc E_c g_c lies in range(E_f), so E_f P = P_loc E_c. The
Galerkin coarse operator follows:
A_c = P^T A_f P = E_c^T (sum_p P_loc,p^T A_p P_loc,p) E_c, the per-patch
`galerkin_projector` already computed, glued by the coarse E. With
non-exact constraints (relaxed G^k, vertex-only C^1) nesting fails; P stays
a valid but inexact transfer and the Galerkin identity is lost (documented,
measured).

For isoparametric fields the fine geometry is the coarse one embedded: fine
betas are the children's sizes, new vertex frames come from the coarse map's
derivatives (consistent on coarse edges because of the constant ratio).

### 2.8 Dirichlet

The containers impose Dirichlet by lifting on global DOFs. With the pivot
priority of 2.4, a boundary-constrained local DOF is a master whenever the
boundary constraints are independent of the continuity ones, and the global
DOF carries the datum's linear form (value or tangential derivative, HB
rule). General case (a boundary local DOF that ends up a slave): the
constraint set becomes [C; B] c = [0; d], solved as c = E g + L d with L
sparse from the same echelon form, an affine lifting that the current
`_lift_global` / `_impose_global` structure (affine parts, `keep` factor)
accepts unchanged. HB parametric frames: at a boundary vertex the frame's
first vector is the boundary tangent, so "value and tangential derivatives"
remain single global DOFs.

### 2.9 Singular points (last)

- Extraordinary vertex, valence nu != 4: C^1 at the vertex with
  analysis-suitable geometry is imposed as C^2 super-smoothness there
  (Kapl-Sangalli-Takacs): the 4 nu local HB vertex values (u, u_s, u_t,
  u_st per sector) are functions of the 6 jet values (u, grad u, Hessian).
  A vertex jet extraction: local cluster, rows from the chain rule.
- Polar axis: ring 0 collapses (det J = 0). C^1 polar construction
  (Toshniwal et al. 2017, Bhole et al. 2022): the local DOFs on rings 0..1
  are the restrictions of the degree-1 Taylor polynomial at the pole
  (3 global DOFs: u, u_x, u_y); for HB, u_theta = 0, u_s = grad u . F_s,
  u_s_theta = grad u . F_s_theta at the pole. Again a local E. Quadrature
  at the pole is regular (det J vanishes only at the axis).
- X-point (valence 8 in the flux mesh): the extraordinary vertex case with a
  geometry that is only C^0 nearby; first C^0 there (2.5), then the vertex
  jet construction if the geometry is refitted analysis-suitable.

## 3. API

### 3.1 New objects and where they live

| Object | File | Role |
|---|---|---|
| `ExtractionOperator` | `linear_approximation/basis/extraction.py` | sparse E, apply, transpose, left inverse, COO, Kronecker with an identity factor |
| `continuity_constraints`, `InterfaceSpec`, `ContinuityReport` | `linear_approximation/basis/continuity.py` | rows of C from physical jets, clusters, a posteriori checks and jump measures |
| `extraction_from_constraints` | same | echelon form per cluster, determining set, pivot priority |
| `vertex_frame_extraction`, `polar_extraction`, `vertex_jet_extraction` | `linear_approximation/basis/vertex_extraction.py` | the structured builders: HB betas (2.6), polar and extraordinary vertices (2.9) |
| parametric HB | `hermite_bezier.py`: `hermite_bezier_basis(mesh, order, frame="physical" or "parametric")`, `HermiteBezierDofMap` reading the logical grid in parametric mode | HB in the logical frame of a curved patch |
| `FieldPatchMapping` | `mapping/field_mapping.py` | `_QuadMapping` whose forward is a tensor-product field (kind: bspline, hermite_bezier, lagrange, bernstein) on [0,1]^d, with `jets(y, k)` |
| `fit_field` | `mapping/field_fitting.py` | least squares of a target geometry in a chosen space, optional E, betas fixed or fitted |
| `GluedGeometry` | `mapping/glued_geometry.py` | patches' field mappings, E, global geometry DOFs; builds the `MacroMesh`/`BlockStructuredMesh`; adapters `from_glued_bspline_patches`, `to_hermite_bezier` |

### 3.2 `ExtractionOperator` layout (pytree and backends)

- Per patch an ELL table: `index (n_p, k_max)` int, `weight (n_p, k_max)`
  float, padded with index 0 and weight 0. Plus `masters (N,)` int (the
  left-inverse gather: flat index in the patch concatenation),
  `n_global`, per-patch `k_max`.
- Split storage for speed: rows with one entry and weight 1 (or +-1) are
  the plain gather of today (`patch_to_global`, `patch_signs`); the weighted
  rows (interface strips, O(n^{d-1}) per patch) are a separate small ELL
  block added after the gather. A pure permutation E has no weighted block:
  the code path and the HLO are those of today.
- Pytree: integer tables are topology, `StaticTable` in the `aux_data`,
  value-equal and hashed once (CLAUDE.md rules); weights are floats, hence
  children (`scimba.xp`), so two geometries with one topology share one
  executable and a learned geometry can differentiate through E. If a batch
  of models shares one geometry and duplication matters, the weights are the
  `batchable_args` exception, documented on the field.
- Apply: `c_p = sum_k weight[:, k] * g[index[:, k]]`; transpose: one
  `scimba.at(...).add` per patch group. No sparse-matrix type (torch sparse
  and JAX BCOO behave differently under compile and vmap): gathers and
  scatter-adds only, static shapes, both backends, torch.compile-safe.
- Patches of a group (same treedef, vmapped today) stack their tables when
  their shapes agree (`k_max` padded to the group max).
- `kron(n_b)`: E acting on the leading axis of a `(n_section, n_b)` block,
  for section x Fourier modes and section x 1D spline (the modes and the phi
  factor are not glued): no 3D table is ever built.
- Weights as functions of the geometry (differentiable geometry, Q5): the
  echelon pattern (masters, slaves, index tables) is decided once in numpy;
  the weights can be recomputed under trace from the maps' jets with that
  fixed pattern (small dense solves per cluster). Phase 1 computes them in
  numpy and stores them as children.

### 3.3 Composition with the rest

- `VariablesFE`: unchanged per patch. The two-level structure stays: cell to
  patch is the patch's `DofMap` (gather by `connectivity`, the fast path of
  every scheme), patch to global is E. Making cells patches (JOREK limit) is
  allowed but pays a 1-cell group per cell.
- `ConformingBlockStructuredFEscheme`: `patch_to_global` / `patch_signs` /
  `owner` become `self.extraction` (built from the `BlockDofTable` when no
  extraction is given, so every current container is the permutation case).
  New argument `extraction=None | ExtractionOperator | "c1" | "c2"`.
  `split`, `gather_global`, `_assembly_scheme_pure`, `element_matrices_and_residual`,
  `_block_apply`, `coo_from_blocks` read E instead of the tables (COO:
  E_p^T A_p E_p in triplets, the weighted rows expanding the pattern).
  Dirichlet sites map through the masters (2.8).
- Schemes and the tensor assembly: untouched. A patch operator (blocks,
  matrix-free JVP or the d-factor sum factorisation another agent is writing)
  only ever sees patch-local vectors; E is applied outside, before the
  gather and after the scatter. Constraint for that work: keep a patch's
  operator a function of its local coefficients `(n_p, out_dim)` (or
  `(n_a, n_b)` for a product), which it is today.
- Multigrid: `ConformingPatchTransfer` generalised to `ExtractionTransfer`
  (prolong R_f P_loc E_c, `restrict_dual` its transpose, `restrict_primal`
  R_c R_loc E_f). The averaged scatter of today is a left inverse of a
  duplication matrix; it is kept for the permutation case (bit-identical)
  and replaced by the master gather otherwise. Galerkin levels: the existing
  per-patch projectors, glued by the coarse container's E (2.7). Smoothers
  read the diagonal of E^T A E from the triplets.
- Schwarz: subdomains are sets of global DOFs; the cells of a global DOF are
  the cells of the local DOFs in its column of E (a table built once).
  `constant_mode` becomes R (constant in each local space), which equals the
  HB rule of today. Local Neumann matrices for ORAS/GenEO: E_p^T A_p E_p
  restricted, with the HB caveat already in the schwarz NOTES.
- Mappings: `FieldPatchMapping` plugs into `MacroMesh` like any
  `_QuadMapping` (coefficients as children, kind and degrees in the
  `aux_data`, two patches of one space share a treedef and group). Its
  inverse is the shared projected Newton with an affine seed.
  `SplinePatchMapping` becomes `FieldPatchMapping(kind="bspline")` (kept as
  a name); `LagrangeQuadMapping` stays as it is (its own fast path).

## 4. Reuse map

| Existing | Fate |
|---|---|
| `bsplines.py`, `bspline_fitting.py` | reused unchanged; the KKT and fairing core of `fit_curve` / `fit_surface` factored out for `fit_field` (B-spline fast paths, separable grid fit, stay) |
| `bspline_gluing.py` | reused unchanged as the geometry builder: `conform`, `glue_g1`, `refine_corners`, `split_junctions`; its `Interface` (edges, change of parameter, reversal) feeds `InterfaceSpec`; `interface_defects` reused by `ContinuityReport` |
| `quad_mappings.SplinePatchMapping` | generalised into `FieldPatchMapping` |
| `hermite_bezier.py` phase 1 | kept as the physical-frame fast path (axis-aligned boxes: E is a permutation); parametric frame added; `_CellGeometry` check kept for the physical frame only |
| `BlockStructuredHermiteDofMap`, `BlockStructuredNodalDofMap`, `BlockStructuredVectorDofMap`, `BlockDofTable` | kept; they become the constructors of permutation E (`ExtractionOperator.from_block_table`), and the reference the generic builder is tested against |
| `ConformingBlockStructuredFEscheme` | generalised (E in place of the tables), same class, same API |
| `ConformingPatchTransfer`, HB transfer, spline transfer | generalised (`ExtractionTransfer`); per-patch transfers unchanged |
| `tensor_dof_map.py`, `tensor_assembly.py`, `factor.py` | unchanged; E enters as `kron` on the section axis |
| Schwarz `patches.py`, `coarse.py` | DOF-to-cell table and `constant_mode` read E; the rest unchanged |
| scimba-plasma-dev `flux_aligned_mesh` | unchanged; an adapter reads `GluedPatches` (surfaces, interfaces, cells, X-points) |

Nothing is removed. `BlockStructuredFEscheme` (Nitsche) is untouched.

## 5. Ordered steps and tests

Sizes follow the CLAUDE.md test rules (smallest case that fails when the
property breaks; 2 to 3 coarse levels for rates).

- S0. `ExtractionOperator`, `from_block_table`, container and transfer read
  it. Tests: adjoint identity <E g, l> = <g, E^T l>; R E = I; every existing
  conforming test (C^0 Lagrange, HB, RT/Nedelec, MG, Schwarz) passes
  unchanged and the solutions are bit-identical; the treedef of a rebuilt
  container is equal. Perf: matvec time within 2 % of today on the O-grid
  disk C^0 Q2 and the HB 4-patch square.
  [x] Done (`basis/extraction.py`, container reads `self.extraction`):
  results bit-identical on JAX and torch, compiled HLO of a matvec
  identical instruction for instruction, flatten time unchanged (`E` boxed
  in a `StaticRef`); timings equal within the noise of a loaded machine.
  `ConformingPatchTransfer` and the smoothers read the container's
  permutation views unchanged and refuse a weighted `E` (S6).
- S1. Parametric HB and `FieldPatchMapping`. Tests: `FieldPatchMapping`
  (bspline) equals `SplinePatchMapping` to 1e-15; a field mapping of degree
  N reproduces a degree-N polynomial map exactly (each kind); inverse round
  trip 1e-14 on a curved cell; parametric HB on one curved patch (annulus
  sector), bicubic Poisson L2 rate close to 4 on 2 / 4 / 8 cells per side;
  parametric and physical HB agree on an axis-aligned patch (same discrete
  solution 1e-13).
  [x] Done (`mapping/field_mapping.py`: `FieldSpace`, `FieldPatchMapping`;
  `hermite_bezier_basis(..., frame="parametric")`): spline field = spline
  patch to 4e-16, sector rates 3.75 / 3.93, frames agree to 7e-12 relative
  (rounding of the two solves; 1e-13 is below it).
- S2. `fit_field`. Tests: the note's curve cases 1 and 2 (an HB cubic curve
  fitted to an analytic arc, betas fixed then fitted), errors and rates as
  in the note; a target in the space is recovered to 1e-13; B-spline space:
  same result as `fit_curve`; a fit through a C^1 E over 2 patches keeps the
  interface C^1 to 1e-12.
  [x] Done (`mapping/field_fitting.py`, `basis/vertex_extraction.py`): the
  error table of the two cases is in the mapping NOTES (rates 4.0 cubic,
  6.5 quintic; X1 exact in the quintic chain); the fairing core of
  `fit_curve` was not factored out (not needed by these fits).
- S3. Generic constraints and echelon extraction. Tests: C^0 on Lagrange
  patches gives the same space as `BlockStructuredNodalDofMap` (same
  dimension, same range: rank of [E_gen, E_table] equals both); C^n HB on the
  rotated axis-aligned patches reproduces `BlockStructuredHermiteDofMap`; a
  spline patch cut in two and re-glued C^r gives back the single-patch
  spline space; dimension formula of 2.4 checked on 2 and 4 patches.
  [x] Done (`basis/continuity.py`): exactly the block tables (C^0 disk, C^1 /
  C^2 HB, signed RT / Nedelec) and the `BSplineDofMap` window up to
  relabelling; cut spline patches; dimension on 2 and 4 patches. For S4:
  vertex-then-edge clusters (one dense SVD per connected component today),
  setup timing at 4 / 16 / 64 patches, the analysis-suitable flag of 2.5,
  parametric HB patches glued by it.
- S4. G^1 interfaces. 2 curved patches glued by `glue_g1` (constant ratio)
  and a 4-patch curved mesh (annulus in 4 sectors, no extraordinary vertex):
  C^1 jump |grad u_p - grad u_q| on Gamma for random g, below 1e-12
  relative, at 1e3 points; HB bicubic and cubic B-spline C^1 Poisson rates
  about 4 (L2) and 3 (H1); a biharmonic problem (Delta u Delta v, needs H^2
  conformity) converges at the expected rate, which no C^0 space does; a
  non analysis-suitable 2-patch geometry is flagged by the report.
  C^2: 2 patches, HB quintic, Hessian jump below 1e-11.
  [x] Done 2026-10-28 (`basis/continuity.py`, tests
  `test_continuity_g1.py`; measurements in the basis NOTES). Clusters: a
  component above 48 DOFs is cut by nested dissection on the rows' sampling
  places (vertex clusters = DOFs touched by two interfaces, then each strip
  bisected along its interface), parts passing their implied rows up to the
  separator (split by vertex group, else rounding couples all vertices);
  same operator as one dense solve (2e-12 at 64 patches). Setup on a warped
  grid of patches of different sizes, C^1 HB1 / cubic B-splines, 4 cells per
  side: 4 / 16 / 64 / 256 patches, 216 / 1 128 / 4 944 / 20 524 interface
  DOFs, echelon form 0.11 / 0.03 / 0.13 / 0.61 s (one dense solve: 0.01 /
  0.14 / 16.8 s / not run), largest dense block 32; whole
  `continuity_extraction` 0.29 / 0.10 / 0.46 / 1.96 s. Gluing data
  classified per interface (`interface_gluing`: trivial, analysis-suitable
  after Collin-Sangalli-Takacs, general), against what the spaces need
  (analysis-suitable if `r <= p - 1 - k`, else trivial); Q2: refused by
  default, message pointing to `glue_g1`, `gluing="exact"` keeps the exact
  locked subspace (kinked pair: trace locked to constants, 97 DOFs against
  112 once glued). Gradient jumps: glue_g1 pair 1.2e-14 (HB1) / 7e-15
  (B-splines), annulus in 4 sectors of different widths 3.4e-15 / 2.0e-15;
  quintic HB C^2 on 2 sectors, Hessian jump 5e-15. Poisson on the annulus
  (4 / 8 cells per sector side): L2 rates 3.61 (HB1) / 4.68 (B-splines), H1
  2.81 / 3.24. Simply supported plate (cubic B-splines C^1): L2 rate 3.98,
  H1 2.92; glued C^0 the error grows (3.9 then 60). Parametric HB patches
  glued by the generic builder unchanged. Building blocks added:
  `FunctionQuadMapping` and `macro_mesh_annulus_sectors` (analytic polar
  patches), `Mesh.inverse_expansion_order = 2` (Hessians on unit-cell points
  missed the map's curvature: the plate error stalled at 5e-3 without it),
  and a Dirichlet row of the container that is a weighted slave is left to
  its masters when they are Dirichlet DOFs (refused otherwise, Q6). Left
  open: 3D interfaces are not classified (section 7); the C^2 rule checks
  first-order gluing data only; torch runs of the S4 tests not done.
  Follow-up 2026-10-28: 3D faces classified (trivial accepted, anything
  else refused, `gluing="exact"` as the diagnostic) and the second-order
  data of C^2 interfaces read (section 2.5; tests in
  `test_continuity_g1.py`: cubic B-spline and HB hexahedra, gradient jump
  5.8e-14 and 1.3e-13 when trivial; quintic HB C^2 pair trivial at second
  order, Hessian jump 3.2e-15, non-trivial refused). Still open: torch runs
  of the S4 and S5 tests; the bilinear-like G^2 class beyond the affine
  case.
- S5. Isoparametric HB with betas (2.6). Tests: the geometry DOFs of a
  constant-ratio geometry give the same space as S3/S4's generic E (rank
  test); isoparametric patch test: u = a + b . x represented exactly
  (x is in the space); with a varying ratio the edge gradient jump is
  nonzero inside the edge and zero at the vertices (confirms or refutes the
  derivation of 2.6).
  [x] Done 2026-10-28 (`basis/vertex_extraction.py`:
  `hermite_bezier_frame_extraction`, `FrameEdges`, `isoparametric_patches`;
  tests `test_isoparametric_hb.py`). Quadrilateral HB elements (one-cell
  patches, the JOREK limit) with vertex frames of `(n + 1)^2` DOFs, betas
  per corner and element axis (diagonal reparametrisation scaling, or
  lower-triangular G^n coupling), the vertex direction each element axis
  follows; the same E for geometry and solution. Edges checked (tangential
  factors agree, else not C^0; constant ratio, else C^1 at the vertices
  only; affine normal change for n >= 2) and refused by default,
  `check="report"` keeps them. Rank test on 3 x 3 warped elements: `[E_gen,
  E_beta]` of rank N (64 for n = 1, 144 for n = 2), the (N + 1)-th singular
  value 4e-16 / 7e-16 relative, the N-th 0.34 / 0.22. Patch test: value
  7e-16, gradient 3e-15, constant or varying ratio. Varying ratio: 2.6
  confirmed (above). The solve through the frame E came with S6. Not done:
  the necessity of the n >= 2 condition.
- S6. Solvers through E. Tests: P g_c on the fine level reproduces the
  coarse field to 1e-14 (curved 4-patch C^1, 2 levels); Galerkin coarse
  operator equals the rediscretised one to 1e-12; MG V(2,2) iteration
  counts for C^1 Poisson over 3 levels stay within +-2 (record them);
  Schwarz one level / geometric / GDSW counts on the C^1 4-patch mesh, of the
  order of the HB bench (16 / 13 / 14 there).
  [x] Done 2026-10-28 (tests `test_solvers_through_extraction.py`;
  measurements in the transfer, solvers, schwarz, galerkin fem and basis
  NOTES). `ConformingPatchTransfer` takes a weighted `E` (`P = R_f P_loc
  E_c`, the per-patch transfers of parametric HB and B-splines unchanged;
  two permutations keep the averaged scatter, results bit for bit equal);
  cell tables, colourings and `coupling_edges` read `E_p`, so point Jacobi,
  Chebyshev, the cell-closure Schwarz smoothers and the Schwarz
  preconditioners (one level, geometric, GDSW) work on global DOFs;
  `coo_from_blocks` exports `E^T A E`; `constant_mode` is `R` of the local
  constants. C^1 annulus in four sectors: P g_c reproduces the coarse field
  to 6e-16 (HB) / 9e-16 (B-splines); Galerkin = rediscretised to 3.8e-14
  with 8 Gauss points (4.5e-6 with 4: the polar Laplacian is not
  polynomial), `P^T A_f P` on the free rows to 7e-16; MG-CG V(2,2) Jacobi
  on 2 / 3 levels HB 16 / 18, B-splines 22 / 23 (Chebyshev 18 / 25,
  cell-closure Chebyshev 16 / 12, multiplicative cell closures 4 / 2 on 3
  levels); Schwarz on the sectors one level / geometric / GDSW 11 / 13 / 11
  (HB), 11 / 15 / 11 (B-splines); COO operator to 1.5e-16 and a sparse
  direct solve equal to the Schwarz-CG one; biharmonic plate MG-CG 45
  iterations, the direct solution to 1e-8. Dirichlet: a weighted row with
  one entry `w g_j` carries `d / w` (betas, the second sector's tangential
  derivative); several entries keep the S4 rule. Frame `E` of S5 (no
  masters): the container builds a left inverse by small dense solves
  (`with_left_inverse`, one block per vertex) and solves; same solution as
  the generic `E` of the same space to 1e-12. Still refused: the
  `patch_to_global` / `patch_signs` views, nonlocal boundary terms and the
  Hiptmair smoother on a weighted `E`; a triangular frame at `n >= 2`
  (order-2 boundary rows of several entries reading an unconstrained frame
  vector, Q6); GenEO on a weighted `E` not tried (its local Neumann
  matrices are built from element matrices, the HB caveat of the schwarz
  NOTES); MG through a frame `E` (needs the refined frame mesh, fine betas
  from the coarse map, plan 2.7); torch runs. The Dirichlet data of a parametric HB space on a field
  mapping, retraced at every lift, are traced once since (galerkin fem
  NOTES; a frame solve 3 to 4 times faster).
  Follow-up 2026-10-30 (test `test_weighted_extraction_paths.py`): done,
  nonlocal boundary terms through a weighted `E` (`E^T A_loc E`), GenEO on
  containers (local Neumann problems `X_c^T A_c X_c`), MG through a frame
  `E` (`refine_frame_mesh`, `frame_extraction_on_patches`: refined frame
  with fine betas, prolongation exact, counts 14 / 17 / 18). Refused with
  their reasons (NOTES): Hiptmair on a weighted `E` (vector elements are
  glued by permutations), the `patch_to_global` / `patch_signs` views
  (rows of several entries), `owner` on a frame `E` (no masters), ORAS on a
  container (cut-face masses on several meshes). Reconsidered 2026-10-31
  (solvers and schwarz NOTES): ORAS on containers implemented (cut-face
  masses on each cell's own patch, spread through `E`), `owner` of a
  frame `E` with one factor per axis implemented (scaled masters), Hiptmair
  and the block-table views kept refused with their reasons. Found on the
  way: `Subdomains(overlap)` did not grow across the patches of a
  conforming container (every earlier "overlap 1" there was 0); fixed.
  MG through the frame `E` at n = 2 (2026-10-31, transfer NOTES): the
  refinement machinery is generic in the order, prolongation exact (8e-16),
  MG-CG 18 / 20 / 22 with the cell-closure Chebyshev; the Dirichlet lifting
  of quintic parametric HB compiled in more than 5 GB, fixed 2026-10-31
  (Taylor arithmetic for the datum's jets through the map, data once per
  residual: 107 142 equations, 3.3 s, 0.85 GB, independent of the DOFs).
  The triangular frame at
  `n >= 2` with Dirichlet stays out (C^2, dropped by the user).
  Follow-up 2026-10-30 (solvers NOTES, "Containers: fast diagonalisation
  per patch"): containers take a smoother of their own, the fast
  diagonalisation of each patch interior plus dense interface strips
  (symmetric product, damped), through `E` (permutation, weighted, frame
  weights) and through a product `E_section x F` (factor axis in global
  coordinates). MG-CG counts 4 (B-splines) and 4 to 6 (HB) on the annulus
  against 12 to 18, 14 to 41 on the polar disk, 4 on the 3D section x
  periodic spline against 13 to 14. Polar disk (2026-10-31): fewer
  iterations but a slower solve at 8 / 16 / 32 cells (damped parts, a
  product of two matvecs), so a container with a pole keeps
  Jacobi-Chebyshev by default (solvers NOTES).
- S7. Products. Section C^1 (4 curved patches) x Fourier modes, and x a
  periodic phi spline: manufactured torus Poisson of
  `fourier_toroidal_plan.md`, rates as the C^0 case shifted by the degree;
  sum factorisation per patch unchanged (same residual to 1e-13 as the
  unfactorised path). Perf: E apply below 10 % of a 3D matvec.
  [x] Done 2026-10-29 (tests `test_gk_products.py`; measurements in the
  basis NOTES). `ExtractionOperator.kron(F)` (a one-patch factor operator,
  `E_p x F` applied without a product table) and `expanded()` (its rows,
  for the setup paths), `periodic_extraction` (a 1D patch closed C^k on
  itself, masters by pivoted QR: weights of size at most 1),
  `tensor_mesh(block_mesh, factor)` -> `ProductBlockMesh`, the conforming
  container taking a product `E`. Annulus in 4 sectors, cubic B-splines
  C^1: L2 rates 4.69 (x Fourier modes 0, 1, 2) and 4.82 (x periodic cubic
  phi spline); factorised residual = cell-by-cell to 1.8e-16 / 5.8e-16;
  gradient jumps at random 3D interface points 2.7e-15 / 1.0e-15;
  prolongation exact (1e-15). MG-CG V(2,2) on 2 / 3 levels: Fourier,
  Jacobi 23 / 24; spline, cell-closure Chebyshev 13 / 14 (multiplicative
  closures 2 / 1). The stall of damped Jacobi on the spline product came
  from the periodic factor's first masters (slave weights up to 6, cond
  1.4e5, now 6.0e3) and, once fixed, from point smoothing of 3D cubic
  splines (Jacobi-scaled spectrum up to 5.7; Jacobi at 0.3 and Chebyshev
  96 to 109 iterations, unchanged without coarsening in phi). Schwarz on
  the product patches one level / geometric / GDSW: 12 / 14 / 13
  (Fourier), 12 / 17 / 13 (spline). E^T E against the stored-block matvec
  1.5 % (spline, 6336 DOFs), 3.0 % (Fourier, 6460 DOFs). XLA (jax 0.11.2,
  CPU) miscompiles a traced index into a length-one axis under vmap when
  summed: reproduced without scimba, worked around in
  `TensorBasis._split_cell`. Not done: polar disk section x Fourier, a
  product with a section E without masters (HB frames), torch runs of the
  multigrid and Schwarz tests on the product. Torch so far (2026-10-29):
  `test_extraction.py` 8 passed; in `test_gk_products.py` the periodic
  factor and the Fourier rate pass, the spline rate run was stopped (the
  4-cell spline solve alone gives the JAX error, 9.2e-2, but peaks at 9.5
  GB RSS on torch: to look at), the rest not run.
  Follow-up 2026-10-30 (basis NOTES, `test_gk_products_options.py`): done,
  polar disk (C^1 pole) x Fourier modes (rate 3.87, jumps 2e-15, MG 15 /
  18, Schwarz 22 / 25) and the masterless frame E x modes (equal to the
  generic E to 1.3e-13, Schwarz 14 / 16); non-homogeneous data on a modal
  factor are projected (`TensorDofMap.dirichlet_values`). Torch: the
  solves on these HB products are skipped (functorch, see NOTES).
  Order-2 factorised path in 3D (2026-10-30, fem NOTES): measured, default
  kept (linearisation 4 to 5 times faster, product 3.5 to 5 times slower,
  break-even 35 to 65 products).
  Memory of the 3D product tests (2026-10-31, fem NOTES "Memory of a 3D
  hierarchy"): the MG count test peaked at 9.8 GB RSS from the smoother's
  set-up (triplets spread through the weighted rows before any sum, a
  lookup of every closure entry, a closure-captured power iteration), the
  spline rate test passed 13 GB (Schwarz probing four large product
  patches inside the solve, the container handing no `BlockMatvec`), and
  the block assembly of the Fourier product held 3.1 GB of temporaries
  (four vmapped patches each taking a full batch). Now 4.8 / 5.4 GB RSS
  (2.1 GB footprint each), same counts and errors, MG build 20.8 -> 12.6 s.
  HB performance leftovers (2026-10-31): a product of one tensor family
  (HB x HB, B-splines x B-splines) is sum-factorised as a 3D tensor space
  (torch relinearisation 2.3 s -> 0.03 s, JAX matvec 0.33 -> 0.09 ms; the
  cell smoother's set-up on the 16^3 tensor HB 42 s -> 8.6 s, default
  global fast diagonalisation 3 iterations); ORAS on HB checked (the Robin
  mass is the C^1 trace mass; ORAS behaves as on cubic Lagrange: overlap 2
  needed at p = 10).
- S8. Flux-aligned mesh. Adapter from `GluedPatches`: (a) pull-back cubic
  B-spline C^1 solution space on the spline geometry; (b) HB isoparametric
  export by `fit_field` through E (Tokamesh 4.4.4, JOREK-like). On the
  analytic single null (Solov'ev / Cerfon-Freidberg) and JET: interface
  report (C^1 jumps away from the X-point, C^0 within the radius), det J > 0,
  a Poisson or Grad-Shafranov manufactured solve converging, MG and Schwarz
  counts. The X-point is C^0 at this step.
  [~] (a) done 2026-10-31 in scimba-plasma-dev (`flux_aligned_mesh/
  scimba_container.py`, numbers in its `docs/flux_mesh_plan.md`, S8): JET
  pieces cut at the X-point, cubic B-splines C^1, C^0 on the cells at the
  X-point and on the cuts' outer end cells, Poisson by Schwarz-CG (67
  iterations), 4 patch groups once cells and knots are harmonised per
  family (25 by default; residual 1974 against 11998 jaxpr equations).
  Generic fixes it needed: `dirichlet_priority` and the separator rule of
  the dissection, the sampled seed of `FieldPatchMapping.inverse`,
  `interface_jumps`. Not done: (b) HB export, MG on the pieces, traced
  weights there (clusters conditioned 1e10, basis NOTES).
  [x] Wiring and (b) 2026-10-31 (scimba-plasma-dev `docs/flux_mesh_plan.md`,
  S8 wiring 1 to 6): `FluxAlignedMesh.to_scimba` in one call; MG on the
  pieces (nested refinements, Schwarz on the stacks of pieces across the
  flux surfaces: 13 / 14 / 15 iterations at 2 / 3 / 4 levels on JET,
  added `Subdomains(merge=...)`); (b) as one bicubic HB element per knot
  span (exact geometry) with the vertex-frame `E` (frame copies glued C^0
  at the X-point), L2 1.8e-4 at 8 859 DOFs; the core closed to the axis
  with a C^1 pole (`PoleSpec`, the cap's radial derivative put in the
  trace space); JET, ITER and MAST-U (double null). Generic fixes here:
  the rank band of the builder, `robust_svd` (the order-dependent "SVD did
  not converge"), sparse frame rows, `directional_error`. Open: MG on the
  HB element container (memory of 1929 one-cell patches), MAST-U at refine
  4 and with HB elements (point matching on thin pieces), HB with a pole.
- S9. Singular points. Extraordinary vertex (3 and 5 patches, then the
  X-point), polar axis (disk with a polar patch, no hole). Tests:
  dimension at the vertex (6 with C^2 super-smoothness, 3 at the pole for
  C^1), gradient continuity at and around the point, Poisson rate on the
  disk without the central hole, MG counts with the polar E.
  [x] Done 2026-10-28 (`basis/singular_points.py`, tests
  `test_singular_points.py`; measurements in the basis and mapping NOTES).
  Written as point conditions added to the generic builder's rows
  (`continuity_extraction(..., points=...)`), not as separate local
  operators: `VertexSpec` equates the physical 2-jets of the patches at an
  extraordinary vertex (C^2 super-smoothness), `PoleSpec` makes the
  collapsed sides C^0 (one value) or C^1 (the radial derivative `b . d_n
  F` for one `b`, Toshniwal et al., Bhole et al.); `block_singular_points`
  finds both, `block_continuity(block, 1, vertex="c0" | "c1" | "c2",
  pole="c0" | "c1")` selects the construction, C^0 by default (Q3).
  Geometries: `macro_mesh_star_polygon` (valence 3, 5, 8, bilinear,
  off-centre vertex) and `macro_mesh_polar_disk` (three HB isoparametric
  polar sectors, `FieldPatchMapping.hermite_interpolant`). Bicubic HB:
  dimension at the vertex `nu + 3` (6 / 8 / 11) for the exact C^1 space, 6
  with C^2 there; at the pole 3 (C^1), 1 value (C^0); gradient jumps over
  the interfaces 9e-14 to 2.7e-13, Hessians equal at the vertex with C^2,
  gradient spread around the pole 4.2e-3 at r = 1e-4 (linear in r; 2.9
  with C^0). Poisson on the disk without hole, 2 / 4 / 8 cells: L2 rates
  3.87 / 3.93, H1 2.78 / 2.88. Simply supported plate on the pentagon: L2
  rates 5.2 / 4.4 with C^2 (and with C^1), divergence with C^0 at the
  vertex (9.7, 44, 265). MG-CG V(2,2) Jacobi with the polar E on 2 / 3 / 4
  levels: 14 / 18 / 27 (C^0 pole 19 / 36 / 79); prolongation exact. Not
  done: a biharmonic on the disk (the approximate HB circle carries the
  simply supported data only approximately: the error stalls at 5e-3, and
  the models offer no Dirichlet plus boundary weak form on one side); C^2
  spaces at singular points (`NotImplementedError`); the X-point (valence
  8 with C^0 geometry nearby) is scimba-plasma-dev's (placement), the
  generic 8-valent vertex is tested here.

Performance checks across steps: no overhead in the permutation case (S0);
setup of E linear in interface DOFs (time it at 4, 16, 64 patches); one
compilation for two geometries of one topology (weights are children);
torch eager and compiled runs of the S0 and S4 tests.

## 6. Double-backend constraints

- Setup (constraints, echelon form, fitting) in numpy, with the patch jets
  evaluated once under `scimba.jit` (the `mapped_points` lesson: eager
  JAX op by op costs compilations); no `jax.experimental.jet` (no torch
  twin), nested `scimba.jacfwd` up to order k + 1 <= 3.
- Traced path: gathers and scatter-adds with static shapes only; no
  data-dependent shapes (the HB `_derivatives_at` lesson under
  torch.compile).
- Powers by repeated multiplication in every new basis or map evaluation.

## 7. Out of scope

Local refinement (hierarchical, THB, T-splines); non-conforming interfaces
(mortar), which stay with the Nitsche container; NURBS (rational) geometry
for the isoparametric case (a rational map is fine for the pull-back
spaces); smooth H(div) / H(curl) multipatch spaces; genuinely 3D
multi-patch C^1 (stellarator volumes): the builder is written for faces and
edges in any dimension, but only products are tested here; the construction
of the flux mesh itself (scimba-plasma-dev); DG (no gluing needed).

## 8. Risks and open questions

- Q1. Default solution space on the flux mesh: pull-back cubic B-splines on
  the spline geometry (cells apart from the knots, exact geometry, C^1 by
  constant ratio) or strictly isoparametric HB after fitting (JOREK-like,
  approximate geometry, physically meaningful vertex DOFs)? The plan does
  both (S8 a, b); which one gets the solvers' attention first?
- Q2. Non analysis-suitable G^1 interfaces: (a) exact C^1 subspace with
  locking reported, (b) C^1 at the vertices only, plus a penalty on the
  gradient jump (C^0-IP-like), not nested, (c) refuse and refit the
  geometry to constant ratio (`glue_g1`). Proposal: (c) as the rule, (a) as
  a diagnostic.
- Q3. X-point and pole: keep C^0 at the X-point (Tokamesh) as the
  production default, or block S8 on S9?
- Q4. Semantics of global DOFs in the generic builder: master local DOFs
  (proposed, gives a gather left inverse) or physical jets at vertices
  everywhere (meaningful output and Dirichlet, but a vertex-frame choice per
  vertex)? HB keeps jets through `vertex_frame_extraction` either way.
- Q5. Differentiable geometry: recompute the weights of E under trace from
  the maps (pattern fixed) in phase 1, or store numpy-computed weights and
  postpone?
- Q6. Dirichlet when a boundary local DOF cannot be a master: general affine
  lifting c = E g + L d now, or refuse until a case needs it?
- Q7. Verification of the claim of 2.6 (constant beta ratio needed for
  exact C^1 in the isoparametric HB): it is derived here and is the
  condition of Tokamesh eq. 32; the note may state it differently. S5 tests
  it before anything depends on it. Answered by S5: confirmed (section
  2.6), with the "G^1 only" wording corrected.
- Q8. The note's curve cases 1 and 2: this plan reads them as "directions
  given, betas fitted (linear)" and "directions and betas fitted (nonlinear,
  Gauss-Newton or alternating)". To confirm against the note.
- Q9. Should parametric HB become the only HB numbering (one code path, E
  carrying the signed permutations), or keep the physical-axes numbering as
  the fast path of axis-aligned meshes (proposed)?
- Risk: rank decisions with a tolerance near degenerate geometry (pole,
  X-point, thin cells) can change the dimension of the space between two
  levels; the report records the smallest kept singular value per cluster
  and a level-to-level dimension check is part of the hierarchy build.
- Risk: COO export of E^T A E grows the pattern by the weighted rows; for
  Schwarz factorisations this widens interface blocks (measure in S6).

## 9. Decisions (user, 2026-10-26)

- Q1: BOTH solution spaces on the flux-aligned mesh, in parallel: pull-back
  cubic B-splines on the G^1-glued spline geometry (S8 a) and isoparametric
  HB after fitting (S8 b).
- Q2: (c) as the rule: an interface whose gluing data are not linear is
  refused and the geometry refitted to a constant ratio (`glue_g1`); (a),
  the exact C^1 subspace with its accuracy loss reported, stays available
  as a diagnostic.
- Q3: C^0 at the X-point and at the axis as the production default until S9;
  S8 does not wait for S9.
- Q5: weights of E computed once (numpy) for now; differentiable geometry
  (weights recomputed under trace) later, when a case needs it.
  Done 2026-10-31 for the vertex frames (basis NOTES, "Differentiable
  geometry"): topology from a reference, weights and left inverse traced
  (`with_weights`, `frame_weights`, `with_geometry`), FD agreement 8e-10,
  a batch of two geometries one program. The generic builder's weights
  stay numpy (route written there). Generic builder done the same day
  (`traced_continuity_extraction`, basis NOTES): structure from the
  reference build, `W = -C_S^-1 C_M` per group of masters on original
  rows, a guard (residual of all rows, matching, conditioning) that turns
  the weights NaN; FD agreement 1e-10 on two annulus sectors.
  Singular points the same day (basis NOTES, "Singular points under a
  traced geometry"): extraordinary vertices C^0 / C^1 and the pole C^0 /
  C^1 (radial rows projected by the traced `d_n F`), C^2 there refused;
  FD agreement 5e-9 through a solve on the polar disk.
- Q4, Q6, Q7, Q8, Q9: the plan's proposals (master local DOFs; refuse a
  Dirichlet that no master can carry until a case needs it; S5 tests the
  constant-beta-ratio condition first; the curve cases read as "directions
  given, betas fitted" and "directions and betas fitted"; physical-axes HB
  numbering kept as the fast path of axis-aligned meshes).
- Placement (user, 2026-10-26: "les trucs specifiques au tokamak c'est pas
  scimba mais scimba-plasma"): scimba holds only the generic machinery
  (extraction operator, continuity builder, field mappings, fitting,
  extraordinary vertices and polar-type singular points as generic
  constructions, solvers through E). Everything tokamak-specific lives in
  scimba-plasma-dev: the adapter from the flux-aligned `GluedPatches`, the
  X-point handling policy, step S8 and its tests, and any MHD use. Tests in
  scimba use generic geometries (curved patches, disk with a polar patch,
  an 8-valent vertex built synthetically), never a tokamak mesh.
