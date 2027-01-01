# Concept inventory audit of `linear_approximation` (2026-11-18)

Read-only audit. No source file was modified. Written files: this note and
its companion table `notes/concept_inventory_purposes.tsv` (one row per
class, function and method, with its purpose and its purpose cluster).

The two previous audits (`architecture_rationalisation_audit.md`,
`factorisation_audit.md`) measured CODE similarity (difflib on bodies, AST
token sequences) and found little copy-paste left. This audit groups by
PURPOSE: the same mathematical or algorithmic job implemented several
times under other names, data layouts or entry points. Code similarity was
not used to find candidates; it was only read afterwards to decide what
really differs.

Counts are AST counts: "code" is every line that is not a docstring, a blank
line or a full-line comment. Today `src/scimba_jax/linear_approximation` has
**53 455 code lines** (55 401 at the start of the first audit). Line numbers
are those of 2026-11-18; galerkin/, solvers/, variables/ and the spline files
were being edited by other agents while this was read.

---

## 1. Step 1: purpose of every unit, clustered

### Method
- Every top-level class and function and every method (3 776 units: 372
  classes, 1 363 functions, 2 041 methods; 49 566 code lines inside them)
  was listed with its docstring summary as its one-line purpose (its name
  when it has no docstring). Script: scratchpad `ci/inv2.py`.
- Each unit was assigned a purpose cluster by ordered rules on (file, name),
  written from the purposes, not from the bodies (scratchpad `ci/pcls.py`);
  unmatched private helpers inherit the cluster of their class or file. The
  rules were checked by reading the 1 638 public or large units
  (classes, public units of 6+ lines, private units of 25+ lines).
- The full table is `notes/concept_inventory_purposes.tsv` (sorted by
  cluster). The rules are coarse at the edges (a helper can land in its
  neighbour's cluster); the sizes below are good to about 10 %.

### Clusters and sizes (code lines of functions and methods; a class row is
not counted twice)

| id | purpose | classes | units | code | files |
|---|---|---|---|---|---|
| P01 | patch definition: which DOF sets form the local blocks (cells, stars, strips, subdomains, Vanka, modes) | 11 | 110 | 1 577 | 6 |
| P02 | local block extraction `A_i = R_i A R_i^T` (probing, triplets, element matrices, Kronecker) | 1 | 53 | 1 154 | 10 |
| P03 | local or blockwise factorisation and solve (dense, LU, banded, Kronecker, cell inverses) | 16 | 71 | 1 257 | 7 |
| P04 | combination of local corrections (additive, restricted, multiplicative colour sweeps) | 5 | 23 | 378 | 5 |
| P05 | diagonal (point Jacobi) of an operator, probed by colours or read off blocks | 6 | 38 | 699 | 11 |
| P06 | preconditioner and smoother lifecycle: protocol, setup, refresh, freeze, per_solve, state | 11 | 139 | 1 911 | 8 |
| P07 | polynomial acceleration and spectral bounds (Chebyshev, power iteration, damping) | 1 | 7 | 106 | 3 |
| P08 | block (field-split, Schur) preconditioners and block layouts | 12 | 88 | 818 | 1 |
| P09 | auxiliary-space (Hiptmair-Xu) preconditioners | 8 | 55 | 786 | 3 |
| P10 | two-level DD coarse spaces (geometric, GenEO, Nicolaides, GDSW) | 5 | 42 | 687 | 2 |
| P11 | multigrid and FAS cycles, Newton-multigrid drivers | 9 | 88 | 1 154 | 4 |
| P12 | level and hierarchy construction | 3 | 19 | 448 | 6 |
| P13 | grid transfer operators between spaces | 22 | 169 | 2 014 | 15 |
| P14 | Galerkin coarse operators `P^T A P` | 8 | 48 | 873 | 15 |
| P15 | residual assembly: volume, face and boundary rows (general path) | 2 | 71 | 1 467 | 12 |
| P16 | Jacobian in blocks (element matrices) with the residual | 0 | 47 | 974 | 14 |
| P17 | fast assembly engines (pointwise flux plans, sum factorisation, tensor assembly, pointwise tangents) | 17 | 252 | 3 688 | 5 |
| P18 | operator application from blocks, matrix-free `J x`, row applies | 4 | 48 | 754 | 21 |
| P19 | sparse export (COO/CSR triplets, patterns) | 0 | 38 | 821 | 13 |
| P20 | dense Jacobian and parameter Jacobian | 2 | 12 | 334 | 6 |
| P21 | strong essential BCs: boundary DOFs, Dirichlet values, lifting, blending, held DOFs | 2 | 75 | 1 068 | 13 |
| P22 | weak boundary terms (DG ghost and boundary flux, Nitsche, FE boundary forms, Robin/Neumann) | 3 | 61 | 1 160 | 9 |
| P23 | periodicity (periodic DOF maps, wrap faces) | 3 | 13 | 293 | 5 |
| P24 | nonlocal boundary operators | 1 | 14 | 210 | 3 |
| P25 | numerical fluxes (DG and FV) | 32 | 90 | 948 | 5 |
| P26 | cell-level DOF tables | 26 | 99 | 1 282 | 11 |
| P27 | patch-level extraction operator E, continuity and gluing builders | 24 | 166 | 3 414 | 7 |
| P28 | gather/scatter between global and local DOFs | 1 | 35 | 337 | 15 |
| P29 | local basis functions and reference tables | 32 | 289 | 3 099 | 17 |
| P30 | evaluation of an expansion `u_h` and of test fields at points or per cell | 1 | 73 | 810 | 14 |
| P31 | jets and derivatives of maps and bases at points | 0 | 34 | 539 | 7 |
| P32 | point location and inverse cell maps | 2 | 76 | 1 194 | 13 |
| P33 | mesh geometry and stored geometry (Jacobians, normals, face geometry, measures) | 2 | 67 | 963 | 12 |
| P34 | quadrature rules | 3 | 20 | 194 | 2 |
| P35 | mesh construction and topology | 21 | 212 | 3 218 | 12 |
| P36 | time stepping (time-discrete schemes, stages) | 20 | 116 | 1 421 | 7 |
| P37 | solve entry points, Newton strategies, implicit differentiation | 8 | 71 | 1 473 | 17 |
| P38 | Krylov methods | 0 | 10 | 358 | 1 |
| P39 | projection or interpolation of a function onto a space | 2 | 66 | 884 | 13 |
| P40 | mass matrices and their inverses | 3 | 13 | 176 | 5 |
| P41 | discrete derivatives, de Rham and Hodge operators | 2 | 36 | 504 | 3 |
| P42 | errors, norms, post-processing, indicators | 4 | 54 | 651 | 16 |
| P43 | scheme bookkeeping (space lists, views, model sharing, pre-computation, grouping) | 5 | 159 | 1 399 | 9 |
| P45 | shifted (Helmholtz) problem API | 5 | 26 | 248 | 2 |
| P46 | kernel collocation schemes and variables | 6 | 48 | 920 | 5 |
| P47 | level-set masks and phi-FEM | 2 | 47 | 515 | 4 |
| P48 | frequency / mode decomposition of a tensor factor | 1 | 7 | 231 | 2 |
| P49 | periodic homogenisation | 0 | 6 | 139 | 1 |

A purpose spread over many files is the first sign of a concept written
several times: P18 (21 files), P42 and P37 (16-17), P13, P14, P28, P29 (15+),
P05 (11 files for one diagonal). The concepts below group these clusters;
each section was then read in the code.

| concept (section) | clusters |
|---|---|
| 2.1 patch and cell-block local inverses | P01-P04, cell inverses of P03/P08 |
| 2.2 Kronecker solves (fast diagonalisation) | P03 part, P40 part |
| 2.3 preconditioner lifecycle | P06 |
| 2.4 diagonal / Jacobi | P05 |
| 2.5 block inverses of the Schur preconditioners | P08 part |
| 2.6 Chebyshev and spectral bounds | P07 |
| 2.7 operator in blocks: apply, rows, COO, diagonal | P18, P19, P28 part |
| 2.8 Galerkin coarse operators | P14 |
| 2.9 linearisation entry points | P16, P20 |
| 2.10 transfers | P13 |
| 2.11 hierarchies and levels | P12 |
| 2.12 boundary conditions | P21-P24 |
| 2.13 residual assembly and fluxes | P15, P17, P25 |
| 2.14 DOF numbering and gluing | P26-P28 |
| 2.15 basis, expansion and jet evaluation | P29-P31 |
| 2.16 point location and inverse maps | P32 |
| 2.17 geometry, face geometry, quadrature | P33, P34 |
| 2.18 time stepping | P36 |
| 2.19 solve entry points, Newton, implicit differentiation | P37, P38 |
| 2.20 projections | P39, P40 |
| 2.21 other concepts written 3+ times | P41, P44, value keys |

---

## 2. Step 2: concepts, one section each

Format of each section: implementations (file:line, name, code lines,
users), what really differs, one abstraction (signature sketch), what each
implementation becomes, saving (code lines, AST), risk, migration steps.
Users are file counts: `src/tests/examples/benchmarks` and the siblings
`plasma/climate/waves/fwi` (waves-dev never imports any of these names).

### 2.1 Patch and cell-block local inverses (block Jacobi, coloured Gauss-Seidel, Schwarz, Vanka, modes, cell masses)

**The job**: given a sparse operator `A` and a family of DOF sets `I_i`,
build `A_i = R_i A R_i^T`, factor it, and combine `R_i^T A_i^-1 R_i r`
additively, restricted or multiplicatively by colours. `schwarz/` is that
abstraction (`PatchSet` + `LOCAL_SOLVERS` + `COMBINES`). The same job is
written again outside it.

| implementation | where | code | users | patches / local solve / combine |
|---|---|---|---|---|
| `Schwarz` | `solvers/schwarz/schwarz.py:636` | 934 | 22 files across siblings | any rule / 6 local solvers / 3 combines |
| `BlockJacobiPreconditioner` | `solvers/preconditioners.py:375` | 204 | 3/3/3/2, siblings 0 | cells (reshape of 5D blocks), cell by probing, container cell table / `inv` / additive |
| `BlockGaussSeidelPreconditioner` + `_BlockGaussSeidelAction` + `block_gauss_seidel_sweeps` | `preconditioners.py:767, 725, 679` | 95 | 3/2/0/1 | cells / `inv` / multiplicative by colour masks |
| `BlockJacobiSmoother`, `BlockGaussSeidelSmoother` | `smoothers.py:1159, 1133` | 25 | climate 1 | wrappers of the two above |
| `schur.CellBlockInverse` (+ `mass_of`) | `schur.py:786` | 55 | 1/1/2/1 | cells / `inv` / additive (einsum) |
| `schur.CellBlockJacobiInverse` | `schur.py:892` | 27 | climate 1 | cells of one component / `inv` / additive |
| `schur.DenseInverse` | `schur.py:594` | 43 | plasma 1, climate 1 (name shared with `local.DenseInverse`) | one patch = the whole block / LU |
| `VariablesDG.factorise_mass` | `variables_dg.py:265` | 22 | 2/2 | cells / inverse or factor of the local mass |
| `ExplicitTimeDiscreteDGscheme` (cell mass inverse) | `time_discrete_dg_scheme.py:322` | 74 (part) | climate 2 | cells / mass inverse |
| `ModeBlocks` + `FrozenModeBlocks` | `schwarz/modes.py:157, 694` | 325 | plasma 2 | mode groups (a `ModePatches` rule already exists, `modes.py:100`) / LU or block-tridiagonal / additive |
| banded patch solves, three times | `local.BandedLU` 1116 (122), `refresh._banded_factor`/`_bordered_factor` 526/578 (76), `local.banded_entry_plan`/`_banded_entry_solve_eager`/`banded_entry_solve` 1335-1466 (124) | 322 | GDSW extensions, refresh, set-up | the same block-tridiagonal LU in RCM order, from dense blocks, from CSR entries on a plan, from patch entries |
| patch rules | `smoothers.cell_patches`, `cell_closure_patches`, `vanka_star_patches`, `StridedCellClosures`, `_patch_faces`; `patches.VertexStars`, `SplineSupportStars`, `Subdomains`; `strips.CellStrips`; `schwarz._star_blocks`; `patch_fast_diagonalisation._build_plan`, `_strip_blocks` | P01 = 1 577 | many | rules (keep: each is a different patch family) |

**What differs**: the patch family (real maths, keep each rule), the local
block source (5D DG blocks by reshape; COO triplets; probing; element
matrices of the cells; mode probes), the layout of the inverse (stacked
`(n, w, w)` vs the 5D reshape), and the entry point (preconditioner,
smoother, block inverse of a Schur sweep, mass inverse). Measured reasons
that must survive: the single-mesh DG reshape path is 300x faster than any
gather (krylov notes, 6.1 ms vs 1.6-1.8 s); memory of banded factors (2.25 ->
0.3 GB); the host set-up is faster cold than the traced refresh (3 s vs
8.7 s at r3, see 2.3).

**Abstraction** (completes `schwarz/`, no new layer):
```python
PatchSet.cells(scheme) -> PatchSet                        # disjoint cells, reshape-able flag
LocalBlocks: from_coo(...) | from_probes(...) | from_cell_blocks(blocks5d) | from_modes(scheme)
LOCAL_SOLVERS["inv" | "lu" | "banded" | "bordered" | "kronecker" | "block_tridiagonal" | "complex"]
Schwarz(rule, local_solver, combine, blocks=LocalBlocks.*)    # unchanged signature + blocks source
cell_block_inverse(blocks5d) -> (factory, inverses)           # the reshape fast path, one copy
```
- `BlockJacobiPreconditioner` -> `Schwarz(cells, local_solver="inv",
  combine="additive")` whose `PatchSet.cells` takes the reshape path when the
  scheme is one DG mesh (the 300x stays). Its probing path is axis 8 of the
  first audit (delete after `_level_blocks` covers jvp linearisations).
- `BlockGaussSeidelPreconditioner` -> `Schwarz(cells, combine="multiplicative",
  sweep_colours="coupling")`; `block_gauss_seidel_sweeps` goes (Schwarz
  `_sweep` is the same loop).
- `CellBlockInverse`, `CellBlockJacobiInverse`, `factorise_mass`, the explicit
  DG mass inverse -> `cell_block_inverse(blocks)` (one function, four callers).
- `ModeBlocks` -> `Schwarz(ModePatches(...), local_solver="lu" |
  "block_tridiagonal", blocks=LocalBlocks.from_modes)`: its probing
  (`_probe`, `blocks`, `tridiagonal_blocks`) stays as a block source, its own
  `state`/`apply`/`build`/`freeze` and `FrozenModeBlocks` go.
- The three banded paths -> one `BandedLU` whose `factor` takes entries placed
  by a host plan (`banded_entry_plan` is that plan); `refresh._banded_factor`
  and `banded_entry_solve` call it.

**Saving**: about **-450 code** (BlockJacobi container and cell paths -90,
Gauss-Seidel -50, cell inverses -70, ModeBlocks own machinery -150, banded
three to one -90). **Risk**: medium. Bit identity: `DenseInverse.factor`
equilibrates, the cell paths use bare `inv` (keep `"inv"` as a local solver);
Gauss-Seidel colour order must stay (multiplicative sweeps change
otherwise); plasma's 3D tokamak examples use `ModeBlocks` (keep the class
name as a factory returning the Schwarz). Compile counts of MG set-ups
(`test_perf_regression`). **Effort**: 5 days.

**Steps**: (1) `cell_block_inverse` helper, callers `CellBlockInverse`,
`CellBlockJacobiInverse`, `factorise_mass`, explicit DG: `test_block_schur_dg_components`,
`test_time_discrete_dg`, `test_mass_rules`. (2) one `BandedLU` from entries:
`test_schwarz_banded`, `test_schwarz_coarse_spaces`, `test_multigrid_refresh`.
(3) `PatchSet.cells` + reshape fast path, BlockJacobi and Gauss-Seidel on
Schwarz: `test_block_jacobi_container`, `test_block_gauss_seidel_preconditioner`,
`test_multigrid_dg`, `test_schwarz_dg`, `test_perf_regression`. (4) ModeBlocks
on Schwarz: `test_schwarz_modes`, plasma tokamak example run.

### 2.2 Kronecker solves (fast diagonalisation, Kronecker mass inverses)

**The job**: invert `sum_d (x)_e A_{d,e}` (a Kronecker sum or product of 1D
matrices) by the generalised eigenpairs of the 1D pencils and mode products.

| implementation | where | code | note |
|---|---|---|---|
| `KroneckerInverse` (Schwarz local solver) | `schwarz/local.py:1023` | 31 | exact patch solves |
| `SumFactorisedOperator.fast_diagonalisation` + `_fd_spectra` | `fem/sum_factorisation.py:1695, 2423` | 104 | cell-closure patch inverses |
| global FD: `_global_fd_data`, `global_fast_diagonalisation`, `global_fd_refresh`, `global_fd_apply`, `GlobalFDPlan`, `kronecker_sum_fit`, `fitted_*` | `sum_factorisation.py:2023-2400` | about 240 | global smoother of a tensor level, fitted Kronecker sum |
| `patch_fast_diagonalisation.py` | whole file | 493 | inexact FD on `W A_p W` (Montardini-Sangalli-Tani), patch plans, strips |
| `FastDiagonalisationSmoother`, `FastDiagonalisationPreconditioner`, `fast_diagonalisation_chebyshev` | `smoothers.py:1529, 1890, 1769` | 154 | smoother and preconditioner wrappers |
| `schur.FastDiagonalisationInverse` | `schur.py:1318` | 14 | same as a Schur block |
| `spline_hodge.PatchMassInverse` | `solvers/spline_hodge.py:322` | 79 | weight-adjusted Kronecker mass inverse |
| `spline_auxiliary_space.SplineMassInverse` | `spline_auxiliary_space.py:331` | 57 | `R_avg blockdiag(D M^-1 D) R_avg^T` |
| `frequencies.frequency_factors` / `factor_matrices` | `schwarz/frequencies.py:328, 361` | 44 | 1D symbols per frequency |

About **1 200 code lines, 9 implementations**. **What differs**: which 1D
matrices (exact factors, fitted Kronecker sum, weighted masses), exact vs
inexact (a fitted model is an approximation: different maths, keep the
fit), held DOFs (eigenvalue -1 rows), patch vs global gather. The core
(1D pencils -> eigenpairs -> `mode_products` -> divide -> back) is the same
and `utils/tensor_product.mode_products` already exists.

**Abstraction**:
```python
class KroneckerSystem(ScimbaPytree):        # one per patch group or one global
    eig: tuple[(vals_d, vecs_d)]  # per axis, from 1D pencils (M_d, K_d)
    coef: array | None            # per-term coefficients of the sum
    held: array | None            # rows at eigenvalue -1
    @classmethod
    def from_pencils(cls, mass_1d, stiff_1d, coef=None, held=None): ...
    def solve(self, r, transpose=False): ...   # mode_products, divide, back
```
`KroneckerInverse`, `FastDiagonalisationInverse`,
`FastDiagonalisationPreconditioner` become the same object behind three
protocols (local solver, block inverse, preconditioner); the smoother keeps
its fallback logic only; `_fd_spectra` and `_global_fd_data` become
`from_pencils`; the two spline mass inverses keep their weight adjustment and
call `KroneckerSystem.solve` for the inner Kronecker inverse.

**Saving**: about **-250**. **Risk**: medium-high (hot path of every tensor
smoother; rounding of the eigen solve order; compile counts set-up per level,
perf pass 4 measured them). **Effort**: 4 days. **Steps**: (1) `KroneckerSystem`
with `global_fd_*` on it: `test_fast_diagonalisation_smoother`,
`test_sum_factorisation*`, `test_multigrid_refresh`. (2) patch FD and
`KroneckerInverse`: `test_patch_fast_diagonalisation`, `test_schwarz`. (3) spline
masses: `test_spline_hodge`, `test_spline_auxiliary_space`.

### 2.3 Preconditioner lifecycle (setup, refresh, relinearised, freeze, per_solve, on_scheme)

**The job**: separate the STRUCTURE of a preconditioner (host, once) from its
VALUES at an operator (traceable), and carry a set-up object through a jit.
Root CLAUDE.md rule 2 asks for exactly this split. It is written with five
vocabularies:

| verb | implementations | code |
|---|---|---|
| `setup` / `build_inverse` | 9 + 8 (`MG`, smoothers, coarse spaces, Schwarz) | 333 |
| `refresh` / `refresh_plan` / `refreshed` | `AbstractSmoother`, Hiptmair, Chebyshev, FD smoother, Schwarz, `MG.refreshed` (55) + `_refresh_body`, `schur.MultigridInverse.refreshed`, `PatchMassInverse.refreshed`, `FrozenSchwarz.refreshed`, `schwarz/refresh.py` (445) | about 640 |
| `relinearised` | 12 in `schur.py` + `Level`, `MatrixLevel` | 204 |
| `freeze` + `Frozen*` | `Schwarz.freeze` 37 + `FrozenSchwarz` 49, `ModeBlocks.freeze` 20 + `FrozenModeBlocks` 21, `FrequencyMG.freeze` 44 + `FrozenFrequencyMG` 65 | 236 |
| `per_solve` / `on_scheme` / `PerSolve` | `preconditioners.PerSolve`, `per_solve`, `AbstractPreconditioner.on_scheme`, `ColouredJacobi.on_scheme`, `MG.on_scheme`, `MG.per_solve_refusal`, `Schwarz.per_solve_refusal`, 4 `schur` `per_solve` | about 150 |

**What differs**: nothing in the maths; the history differs (Schwarz froze
first, schur relinearises blocks, MG refreshes values on a plan). One real
trade-off: the cold host set-up stays separate from the traced refresh
(solvers notes: plan + one compilation 8.7 s against a 3 s host set-up at
r3), but both should produce the same state through the same factor algebra
(2.1 banded).

**Abstraction**:
```python
class Lifecycle(Protocol):
    def plan(self, scheme, operator) -> Plan          # host, once, device tables as children
    def values(self, plan, operator) -> State         # traceable, same treedef for same plan
    def apply(self, state) -> SchwarzOperator         # M^-1, M^-T
Frozen(config, plan, state)                          # one generic class (config equal by value)
per_solve(p) = values(plan, solved operator) inside the solve
relinearised(dofsl) = values(plan, operator at dofsl)
```
`FrozenSchwarz`, `FrozenModeBlocks`, `FrozenFrequencyMG` -> `Frozen`;
`relinearised` of the schur inverses and `refresh` of the smoothers -> one
`values`; `on_scheme`/`PerSolve` -> one wrapper.

**Saving**: about **-260** (Frozen classes -110, verbs merged -100, set-up vs
refresh algebra -50). **Risk**: medium, mostly API: `freeze` is called in 5
plasma files, `relinearised` in 2 plasma and 1 fwi, `refreshed` in plasma and
fwi: keep the old verbs as one-line aliases for one release. Treedef
identity of a refreshed cycle must be kept (it is checked at trace time
today). **Effort**: 4 days. **Steps**: (1) generic `Frozen`, three users:
`test_schwarz`, `test_schwarz_modes`, `test_frequency_mg`. (2) `values` behind
`refresh` and `relinearised`: `test_multigrid_refresh`, `test_block_schur_*`,
`test_per_solve_preconditioners`, `test_per_solve_compliance`,
`test_perf_regression`.

### 2.4 Diagonal of an operator and the Jacobi preconditioner

| implementation | where | code | source of `diag(A)` |
|---|---|---|---|
| `coloured_jacobi` | `preconditioners.py:1505` | 43 | colour probes (eager) |
| `ColouredJacobi` | `preconditioners.py:1160` | 46 | given, or `on_scheme` probes |
| `SolveColouredJacobi` | `preconditioners.py:1276` | 18 | per solve, = `ColouredJacobi.on_scheme` |
| `solved_inverse_diagonal` | `preconditioners.py:1448` | 23 | blocks if any, else scan probes |
| `FVJacobiPreconditioner` | `finite_volume/preconditioner.py:24` | 32 | its own dense `(n_colours, n_dofs)` probe matrix (the trap the `SolveColouredJacobi` docstring warns against) |
| `DampedJacobiSmoother` | `smoothers.py:474` | 18 | colour probes |
| `probed_node_blocks` | `smoothers.py:597` | 25 | node-block probes (Hiptmair) |
| `ModeJacobi`, `mode_jacobi`, `_inverse_diagonal` | `schwarz/modes.py:739, 622, 650` | 34 | mode probes |
| `BlockMatvec.inverse_diagonal`, `hierarchy._inverse_diagonal` | `transfer/hierarchy.py:205, 279` | 73 | blocks or `coo_from_blocks` |
| `EllipticFEscheme._diagonal_from_blocks` | `elliptic_fe_scheme.py:1581` | 33 | FE blocks |
| `SumFactorisedOperator.diagonal` | `sum_factorisation.py:1627` | 59 | factorised operator |
| `shifted.operator_diagonal` | `shifted.py:412` | 19 | blocks of `K + sigma M` |
| `schur.DiagonalInverse` | `schur.py:567` | 7 | given |
| `mass.lumped_diagonal`, `assembled_diagonal` | `variables/mass.py:24, 68` | 26 | mass (lumping: different maths, keep) |

**Abstraction**: a diagonal source plus one Jacobi.
```python
def inverse_diagonal(op_or_scheme, dofsl=None, *, source="auto"|"blocks"|"probe"|"modes", colours=None)
class Jacobi(AbstractPreconditioner):   # eager or per_solve=True; omega for smoothing
```
`SolveColouredJacobi` = `Jacobi(per_solve=True)`; `FVJacobiPreconditioner` =
`Jacobi(colours=fv_cell_colours(mesh))` through the scan probes;
`ModeJacobi`/`mode_jacobi` = `Jacobi(source="modes")`; `DampedJacobiSmoother`
= `PreconditionerSmoother(Jacobi, omega)` (keep the name: 32 test files, 6
plasma); `DiagonalInverse` = the Schur adapter of 2.5; the two hierarchy
diagonals merge; the scheme-specific readers (`_diagonal_from_blocks`,
`SumFactorisedOperator.diagonal`) stay as the "blocks" source.

**Saving**: about **-150**. **Risk**: low (FV probes become a scan: one
compile per colour count, measure); plasma imports `ColouredJacobi` (keep).
**Effort**: 2 days. Tests: `test_coloured_jacobi_container`,
`test_per_solve_preconditioners`, `test_krylov_solvers`, FV tests,
`test_schwarz_modes`, `test_shifted_operators`.

### 2.5 Block inverses of the Schur preconditioners

`schur.py` wraps, as `AbstractBlockInverse`, preconditioners that already
exist elsewhere:

| block inverse | code | same job elsewhere |
|---|---|---|
| `DiagonalInverse` | 7 | `ColouredJacobi` |
| `DenseInverse` | 43 | `Factorisation` / dense LU |
| `CellBlockInverse`, `CellBlockJacobiInverse` | 82 | block Jacobi (2.1) |
| `ChebyshevInverse` | 93 | `ChebyshevSmoother` as a preconditioner |
| `FastDiagonalisationInverse` | 14 | `FastDiagonalisationPreconditioner` (2.2) |
| `MultigridInverse` | 114 | `MG.build` + `relinearise` |

`ScaledInverse`, `ComposedInverse`, `PCDInverse`, `LSCInverse` and
`BlockSchurPreconditioner` are real Schur-complement maths: keep.

**Abstraction**: `PreconditionerInverse(preconditioner, component)` adapts
any `AbstractPreconditioner` to a diagonal block (the layouts already give
`diagonal_block`), with the lifecycle of 2.3. The six classes become
factories with their current names (plasma uses `MultigridInverse` 3 files,
climate `ChebyshevInverse`, `MultigridInverse`, `CellBlockJacobiInverse`).

**Saving**: about **-200**. **Risk**: medium (per-solve semantics of each,
`batch_refusal`, `follows_solved_scheme`). **Effort**: 3 days, after 2.3.
Tests: `test_block_schur_spaces`, `test_block_schur_dg_components`,
`test_composed_inverse`, `test_navier_stokes_preconditioners`, the plasma MHD
examples.

### 2.6 Chebyshev recursion and spectral bounds

Three recursions (`ChebyshevSmoother._recursion` `smoothers.py:1097`,
`ChebyshevInverse.apply` `schur.py:1075`, `chebyshev_smoother_apply`
`spline_auxiliary_space.py:977`) and four power iterations
(`smoothers._power_norm`, `spline_auxiliary_space._power_bound*`,
`patch_fast_diagonalisation._damping`, the eigen bound of `ChebyshevInverse`).
This is item 16 of the first audit (open, batch J). One home
`solvers/spectral.py: chebyshev(apply_a, apply_d, r, lmin, lmax, steps)`,
`power_bound(apply, n, iters)`. **Saving -90**, risk low (rounding), 1 day.
After 2.5, `ChebyshevInverse` is a factory and only one recursion is left.

### 2.7 The operator in blocks: apply, row apply, COO, CSR pattern, diagonal (largest concept)

**The job**: once the Jacobian is held as blocks (cell blocks, face blocks,
patch blocks through an extraction), apply it, apply a row of spaces, export
it as triplets, give its diagonal and its patch blocks. The four assembly
ENGINES differ (no shared code, earlier audit), but they all END in the same
object, and that object is re-implemented by every scheme class:

| operation | implementations | code |
|---|---|---|
| `_block_apply` | FE 1421 (40), DG 2015 (19), DG mono (8), FE mono (5), container base `block_structured_scheme.py:1067` (72), conforming 2460 (38), multi-space (6) | 188 |
| `block_row_apply` + `_apply_rows` | FE 1464 (35), FE mono 406 (37), DG 2035 (22), multi-space 616 (17) + `_apply_rows` 547 (57), `schur.DGComponentLayout.row_apply` (12) | 180 |
| `coo_from_blocks` | FE 1793 (27), DG 2071 (35), container 1144 (83), conforming 2295 (120), multi-space 649 (59), two mono (11) | 335 |
| COO helpers | `_coo_pattern` (25), `csr_pattern` (13), `sparse_jacobian` (28), `_group_coo` (32), `_weighted_patch_terms` (31), `_weighted_triplets_of_patches` (36), `stacked_row_tables` (14), `extracted_triplets` (16), `face_triplets` (38), `csr_from_triplets` (10), `Level.csr` (7), `local.summed_*` (30) | about 280 |
| products | `cell_products` (14), `_joined_cell_products` (35), `add_face_products` (24), `local.local_product` / `batched_matvec` (16) | 89 |
| `block_operator` | 6 classes | 40 |
| standalone carriers | `BlockMatvec` (117), `CooMatvec` (20), `EllMatvec` (11), `TangentOperator` (20), `NonlocalBoundaryOperator.apply`/`coo` (36) | 204 |
| diagonal / patch blocks from blocks | `_diagonal_from_blocks` (33), `patch_blocks_from_blocks` (24), `BlockMatvec.patch_blocks` (10) | 67 |

About **1 380 code lines, 7 scheme classes x 6 operations + 5 carriers**.

**What differs**: the TERMS (FE: one cell term per (equation, space) pair
on its connectivity; DG: a cell term and the four face-pair terms
`LL, LR, RL, RR`; containers: the same terms reached through `E`, a signed
permutation or weighted rows; nonlocal: a low-rank `T^T L T` term), the
Dirichlet row blend `(1 - s) K + s I` of FE, and the performance layouts
(one joined gather per level `gather_groups`, the DG reshape path). The
algebra on terms (gather, contract, scatter-add; triplets = blocks + row and
column tables; diagonal = entries with equal row and column) is identical.

**Abstraction**:
```python
class Term(ScimbaPytree):
    blocks: array            # (n, k_r, o_r, k_c, o_c), or a factorised operator
    rows: StaticTable        # (n, k_r) global rows (signs/weights optional)
    cols: StaticTable        # (n, k_c)
    row_weight / col_weight: array | None      # weighted E, multiplicity
class BlockOperator(ScimbaPytree):
    terms: tuple[Term, ...]
    row_scale: array | None                    # FE Dirichlet blend, composed
    extra: tuple                               # nonlocal / factorised applies
    def apply(self, x, transpose=False); def row_apply(self, rows, cols, x)
    def coo(self) -> (values, rows, cols); def csr_pattern(self)
    def diagonal(self); def patch_blocks(self, patchset)
    def galerkin(self, prolongations) -> BlockOperator     # see 2.8
Scheme.operator_terms(blocks) -> BlockOperator              # the only per-scheme hook
```
Each scheme keeps its engines and gives its terms; `_block_apply`,
`block_row_apply`, `coo_from_blocks`, `block_operator`, `_coo_pattern`,
`csr_pattern`, the container triplet helpers, `BlockMatvec`, `CooMatvec`
become methods of `BlockOperator` or thin forwards (public names kept:
`coo_from_blocks` 11 src/8 tests/5 benchmarks/plasma 1, `_block_apply` fwi 1).
Fast paths stay as term kinds (reshape term for single-mesh DG, joined
gather for a container group, factorised term for sum factorisation).

**Saving**: about **-550** (the 1 380 less a 250-line `BlockOperator`, less
per-scheme term builders about 300, less kept fast paths about 280).
**Risk**: high. Hot path of every Krylov iteration and every MG level;
treedefs of stored linearisations; compile counts (perf passes 4-6 measured
the joined gathers); bit identity of the Dirichlet blend composition and of
the summed duplicates in COO (summation order). **Effort**: 8-10 days, in
steps, each with `test_perf_regression` and `array_equal` probes on 50
operators. **Steps**: (1) `Term`/`BlockOperator` with `coo` and `diagonal`
only, FE and DG `coo_from_blocks` on it (`test_fem_block_linearization`,
`test_dg_block_linearization`, `test_multi_space_block_linearization`).
(2) apply and row apply for FE/DG single schemes (`test_block_schur_*`,
`test_multigrid_*`). (3) containers: signed-permutation E as tables first,
weighted E second (`test_block_structured_block_linearization`,
`test_conforming_*`, `test_transfer_conforming_patch`, `test_schwarz*`).
(4) `BlockMatvec` as a `BlockOperator` (`test_multigrid_refresh`). Do it
after the multi-space container work in flight lands.

### 2.8 Galerkin coarse operators `P^T A P`

| implementation | where | code |
|---|---|---|
| `galerkin_projector` x6 | FE 1338 (47), FE mono 505 (57), DG 1970 (30), DG mono 290 (11), container base 502 (51), conforming 2132 (63) | 259 |
| `galerkin_blocks` x3, `galerkin_level_scheme` x4 | base, conforming, FE mono; `Galerkin`, conforming, mono, `FastAssembly` | 65 |
| `projection.py` (`CellProjector`, `DGPairProjector`, `MultiSpaceProjector`, `ContainerProjector`, `ConformingProjector`) | `galerkin/projection.py` | 289 |
| container faces | `project_face_blocks` (20), `ConformingFaceProjector` (17) | 37 |
| hierarchy side | `hierarchy.galerkin_projector` (29), `galerkin_level` (12), `sparse.galerkin_matrix_level` (12), `assemble_level_operator` (32) | 85 |
| Kronecker | `KroneckerCoarsening`, `kronecker_coarsening`, `MaterialisingProjector` | 48 |

**What differs**: the multi-space FE projector REFUSES factorised blocks and
vector elements (`elliptic_fe_scheme.py:1360-1375`: "goes through the
one-space scheme") while the mono projector handles both: two copies of the
same case analysis, one of them incomplete. DG pairs vs cell projectors:
same `P_l^T B P_r` on another term. Kronecker coarsening is a different
algorithm (keeps the factorised form): keep.

**Abstraction**: `BlockOperator.galerkin(prolongations)` = per term
`CellProjector(P_rows, P_cols, parent)` (2.7); one `galerkin_projector`
in `Galerkin` with the three cases (Kronecker, vector-element blend, nodal)
per (equation, space) pair; mono = view; containers project their terms.

**Saving**: about **-180**, and the multi-space refusals go (a feature gain).
**Risk**: medium (MG set-up compile counts, `ConformingProjector._joined`
measured as one program per level). **Effort**: 3 days, after 2.7. Tests:
`test_multigrid_*`, `test_multigrid_block_linearization`,
`test_multigrid_vector_element`, `test_perf_regression`.

### 2.9 Linearisation entry points (dense Jacobian, JVP, element matrices)

| implementation | count | code |
|---|---|---|
| `_jacobian_scheme` | 8 (collocation x2, container, DG, periodic DG, FE, phi-FEM, FV) | 110 |
| `_jacobian_vector_product` | 7 (collocation, container, DG, periodic DG, FE, phi-FEM, FV) | 79 |
| `element_matrices` | 8 (6 are `element_matrices_and_residual(...)[0]` with a docstring) | 115 |
| `element_matrices_and_residual` | 8 | 258 |
| `linearisation_blocks_and_residual` | 4 | 106 |
| `parameter_jacobian` | 3 (FE 67, DG 76, collocation 23) | 166 |

Read: the container, FV and phi-FEM `_jacobian_scheme`/`_jacobian_vector_product`
are `jacfwd`/`jvp` of `type(scheme)._assembly_scheme_pure` with a reshape
(`block_structured_scheme.py:1274-1290`, `finite_volume_scheme.py:401-416`,
`phifem_scheme.py:401-420`, FE jvp `elliptic_fe_scheme.py:1059`). DG and FE
dense Jacobians use local routes (keep as overrides).

**Abstraction**: defaults in `Galerkin`: `_jacobian_vector_product =
jvp(type(s)._assembly_scheme_pure)`, `_jacobian_scheme = jacfwd(...)` on the
flat DOFs, `element_matrices = element_matrices_and_residual(...)[0]`; the
FE/DG `parameter_jacobian` share their "local rows then forward for the rest"
skeleton through `local_parameter_jacobian` (exists at `galerkin.py:509`).

**Saving -150**, risk low (jacfwd vs jacrev choice per class must be kept:
FV uses jacrev; keep a class attribute), 1.5 days. Tests:
`test_parameter_jacobian`, `test_*_block_linearization`, FV and phi-FEM tests,
`test_scheme_subclass_hooks`.

### 2.10 Grid transfers

**The job**: `P` between nested spaces, nearly always "each fine cell =
child matrix x its parent's coarse DOFs, scattered with a weight".

| transfer | where | code (class) |
|---|---|---|
| `StructuredTransfer` (Lagrange tensor) | `transfer/tensor.py:81` | 62 |
| `NestedTransfer`, `NestedDegreeTransfer` | `nested.py:75, 215` | 135 |
| `CellwiseTransfer`, `CellwiseL2Transfer` (DG) | `modal.py:24, 158` | 96 |
| `HermiteBezierTransfer`, `HermiteCellTransfer`, `LagrangeToHermiteCellTransfer` | `hermite_bezier.py:85`, `hermite_bezier_cells.py:28, 171` | 233 |
| `VectorElementTransfer`, `NestedVectorElementTransfer` | `vector_element.py:79, 231` | 151 |
| `SplineDerhamTransfer` (+ `SplineTransfer`) | `spline_derham.py:113`, `spline.py:19` | 139 |
| `FactorTransfer`, `KroneckerTransfer` | `factor.py:20, 68` | 64 |
| `BlockDiagonalTransfer`, `MultiSpaceTransfer`, `PatchTransfer`, `ConformingPatchTransfer` | `patch.py` | 292 |
| `SparseTransfer`, `simplex_coarse_transfer` | `sparse.py:232, 359` | 104 |

Three representations of the same `P` coexist in most classes: `prolong`
(21 implementations, 134 lines; the gather / einsum per child / weighted
scatter loop is written in `NestedTransfer.prolong`, `HermiteCellTransfer.prolong`,
`CellwiseTransfer.prolong`, `NestedDegreeTransfer`, `HermiteBezierTransfer`,
`LagrangeToHermiteCellTransfer` with small variations: in-bounds gathers,
coarse scale, fine weight), `local_prolongation` (15, 170 lines: the same
data for Galerkin projectors) and the assembled sparse `P`
(`_assembled_prolongation`, `prolongation_matrix`). `restrict_primal` (19,
88 lines) is injection with an index and a factor in 9 of them.

**What differs**: only the LOCAL MATRICES (nodal interpolation, Hermite
derivatives, knot insertion, Piola least squares, L2 projection) and the
`restrict_primal` rule (injection, local L2, averaging). The near-duplicate
pass kept the six `prolong` bodies because a parametrised core "would carry
four switches"; at the concept level the switches are data (a coarse scale
array of ones, a fine weight array, an in-bounds flag).

**Abstraction**:
```python
class CellwiseProlongation(AbstractTransfer):
    child_matrices: (n_child, k_f, k_c) or per fine cell (n_f, k_f, k_c)
    children: (n_coarse, n_child); coarse_table, coarse_scale; fine_table, fine_weight
    restriction: Injection(index, factor) | LocalL2(...) | Average(...)
    prolong / restrict_dual / local_prolongation / matrix   # derived once
```
Each family keeps a builder of its local matrices; patch transfers keep the
gluing (`ConformingPatchTransfer._move`).

**Saving**: about **-250**. **Risk**: medium (jaxpr of the per-child loop vs a
batched einsum; MG compile counts; `local_prolongation` feeds every Galerkin
level). Constructors unchanged (plasma `HermiteCellTransfer`, climate
`NestedTransfer`). **Effort**: 4 days. Tests: `test_transfer_*`,
`test_multigrid_*`, `test_hermite_bezier_cells`, `test_multigrid_vector_element`,
`test_multigrid_maxwell`, `test_perf_regression`.

### 2.11 Hierarchies and levels

`build_hierarchy_structured` (33), `build_hierarchy_levels` (25),
`build_hierarchy_nested` (27), `_levels_from` (25), `cell_maps.cells_hierarchy`
(57) + `refinement_chain` (11), `hermite_cells_hierarchy` (66),
`SplineDeRham.hierarchy`/`coarsened` + `removed_breaks` (51),
`sum_factorisation.coarse_layout` (32), `Level` (72), `MatrixLevel` (35),
`matrix_hierarchy` (13), `with_model_of` (33): about 480 lines, five ways
to produce "a chain of nested meshes, a space per mesh, a transfer per
pair". **Abstraction**: `Hierarchy.from_chain(mesh_chain, space_factory,
scheme_factory, transfer="auto")`; the mesh-chain producers stay (structured
coarsening by any ratio, Gmsh nesting, cell refinement, break removal: four
real geometric rules). `build_hierarchy_structured` stays as a wrapper (42
test files, 25 examples, plasma 2). **Saving -100**, risk low, 2 days. Tests:
`test_multigrid*`, `test_hermite_bezier_cells`, `test_spline_derham_multipatch`.

### 2.12 Boundary conditions

**Strong Dirichlet (FE)**. The set of constrained DOFs and their values is
computed by the DOF map (topology: `boundary_dofs` x14, 120 lines;
`boundary_dof_positions` x13, 118 lines), by the variables
(`VariablesFE.dirichlet_*` 6 methods), by the scheme (`_bnd_nodes`, lifting,
`_dirichlet_blend`, `_held_dofs`), and then READ BACK from scheme internals
by four consumers: `hierarchy.constrained_flat_dofs` (27 lines of `getattr`
heuristics, `transfer/hierarchy.py:513`), `schwarz.patches.constrained_dofs`,
`fem_mono.dirichlet_row_scale` (Galerkin projector), `shifted.Lifting`;
plus `masked_poisson.constrain_inactive`. The per-element `boundary_dofs`
are real topology (keep, the near-duplicate pass already shared `_sides`).
The container plan (`_GroupDirichlet`, `_DirichletPlan`,
`_dirichlet_projection`, about 600 lines) imposes data collocated in the
glued space with priorities: different maths, keep (fem NOTES 2026-11-04).

Abstraction: the scheme (single or container) publishes one
`EssentialConstraint(flat_dofs, row_scale, values(t))`; the four readers
take it. **Saving -120**, risk low-medium (the vector-element width trap
documented in `constrained_flat_dofs` must move with it), 2 days.

**Weak terms**: DG `boundary_call` x16 (106 lines), FE boundary forms,
Nitsche (`_TracePenaltyFlux.boundary_call`, `BlockStructuredFEscheme`), FV
`_boundary_face_flux` and TPFA: each is the flux of its method on the
boundary. Different maths: keep.

**Periodicity** is written five ways: FE by gluing (`PeriodicLagrangeDofMap`,
`PeriodicUnstructuredNodalDofMap`, `periodic_extraction`), the product mesh
(`tensor_mesh._periodic_pairs`), and DG as a scheme subclass
`PeriodicEllipticDGscheme` (`periodic_dg_scheme.py:23`, 193 lines) that
re-implements `_jacobian_scheme`, `_jacobian_vector_product` and
`element_matrices_and_residual` to add "wrap" faces. For DG, a periodic
mesh whose face pairing includes the wrapped faces gives the same
residual with the plain `EllipticDGscheme`. **Saving -130** (the subclass
reduced to a mesh option), risk medium (face tables of the Cartesian mesh
are recomputed from `(dim, n_cells)`: the periodic pairing must be part of
that rule; 4 tests, 5 examples, 2 benchmarks, no sibling), 3 days. Tests:
`test_periodic_dg`, `test_mesh_storage_modes`.

**Nonlocal**: one implementation shared by the single scheme and the
container (`nonlocal_boundary.py`, `_global_nonlocal_operators`): nothing
to do.

### 2.13 Residual assembly, fast engines and numerical fluxes

- The `_assembly_scheme_pure` of FE, DG, FV, phi-FEM, collocation and the
  three containers (9 implementations, 261 lines) and their local terms
  (P15 1 467, P22 1 160) compute different things (lifted FE rows, DG
  fluxes, FV conservative fluxes, phi-FEM weighted rows, strong
  collocation). Keep. The FE/DG common part is axis 1 of the first audit
  (`GalerkinScheme`, -200, not counted again).
- The four fast engines (P17, 3 688) compute different things; their
  OUTPUT converges in 2.7. Keep.
- **Riemann solvers written twice**: DG `ApproximateRiemannFlux`,
  `LocalLaxFriedrichsFlux`, `LaxFriedrichsFlux` (`dg/flux.py:880-1027`, about
  70 lines) next to FV `RusanovFlux`, `HLLFlux`, `_ApproximateRiemannFlux`
  (`finite_volume/hyperbolic/flux.py`, about 70), with an adapter
  `HyperbolicFluxDG` (`dg/flux.py:1028`) that already applies any FV solver
  on DG traces. The DG classes become `HyperbolicFluxDG(RusanovFlux(...))`
  factories with their current names (`LocalLaxFriedrichsFlux` 5 src, 5
  examples, 4 benchmarks; no sibling). The DG `UpwindFlux` (non-conservative
  `b . grad u` with a jump penalty) differs from the FV upwind (conservative):
  keep. **Saving -50**, risk low (the 1D sign swap of the DG solver must be
  reproduced), 1 day. Tests: `test_euler_fv_fluxes`, DG hyperbolic tests,
  the Burgers examples.

### 2.14 DOF numbering, gluing, extraction

Done for the permutation gluings by the near-duplicate pass (N1: one
renumbering `_merged_classes`, moment maps, `_sides`). What remains at the
concept level: `BlockDofTable` as a second representation of a
signed-permutation E (axis 5, -120); `spline_multipatch._signed_classes`
(a fifth "classes then renumber", in a Python loop, `spline_multipatch.py:338`);
`TensorDofMap` = `GluedTensorDofMap` with a discontinuous factor (blocked by
the `_factor_variables` dispatch in `variables_fe.py` and `transfer/hierarchy.py`);
`VariablesFE.boundary_dofs` repeating `_sides`; gather/scatter between global
and local DOFs (P28, 337 lines in 15 files: `split` x3, `gather_global` x2,
`_GatheredSpace`, `_container_spread`, `local_dofs`) that should all read E or
the DOF table. **Saving -150** (of which -120 already in the first audit),
risk low, 2 days. The SVD continuity, traced weights and vertex frames are
different maths (keep, as found before).

### 2.15 Basis evaluation, expansion evaluation, jets

- **Physical-point wrappers of local bases**: each basis has a
  `local_X_basis` (physical point: inverse map, then the logical form) and a
  `local_X_basis_by_logical`: Taylor, B-spline, spline de Rham, spline L2,
  Lagrange, RT, Nedelec, Fourier, Hermite-Bezier, HB cells (10 pairs in
  `analytic_bases.py`, `hermite_bezier.py`, `hermite_bezier_cells.py`).
  `AnalyticBasis.at_unit_cell_point` and `_unit_point` (near-duplicate B3)
  already give the composition. Abstraction: a basis is defined by its
  logical form, the physical form is derived. Saving -80; risk: rounding of
  the spline de Rham physical form (the near-duplicate pass kept it for that
  reason: accept 1e-16 or keep that one). 1.5 days.
- **Expansion and test fields**: `local_expansion_pure` x3 (FE, DG, vector
  element), `local_test_expansion_pure` x3, `local_expansion_from_gathered`
  x2, scheme-side `local_variables` x4, `local_test_basis`/`_field` x6,
  `..._for_equation` x6, `FastAssembly._space_functions`, `as_param_function`:
  about 280 lines writing `sum_j c_j phi_j` with three gathers (connectivity,
  per cell, signed). Abstraction: variables expose
  `cell_coefficients(dofs, cell)` (the vector element already has it,
  `variables_vector_element.py:261`) and one `local_expansion(coeffs,
  values)` in `CellExpansionVariables`; schemes define the test fields once in
  `SpaceList` with the hook `test_basis_of(space)` (phi-FEM overrides it by
  multiplying by `phi`). Saving -120, risk low (jet probes read these
  functions: `JetOrderError` fallback must keep working), 2 days.
- **Jets**: derivatives of maps and bases at reference points are computed
  in `continuity` (`_many_basis_jets`, `_many_map_jets`, `_physical_jets`,
  `PatchSpace.map_jets`, three `basis_jets`), `hermite_bezier._composed_derivatives`,
  `partial_derivative`, DG `jet_side_values`/`_side_values`, `fast_assembly`
  point tangents, `sum_factorisation.interpolate`, `jet_probe` (P31, 539
  lines). Some are Taylor arithmetic (Dirichlet data of HB through a map),
  some nested `jacfwd`, some tables: different methods for different orders.
  One `jets(f, y, order)` helper (near-duplicate G7 already made one) can
  serve the host ones (continuity, HB): saving -80, risk medium (continuity
  jaxprs, compile counts measured in perf pass 4), 2 days.

### 2.16 Point location and inverse cell maps

`locate` x7, `locate_pointwise` x4, `find_cell_index` x3,
`local_inverse_expansion` x3, `_cell_to_unit_hypercube` x3 (`Mesh` closed
form, `UnstructuredMesh` seeded damped Newton with a last differentiable
step, `ManifoldMesh` pseudo-inverse), `BlockCellLocator._invert` (through
the patch map), `continuity._newton_on_side`/`_batched_newton`, and outside
this folder `mapping/quad_mappings._newton_inverse`. The Cartesian closed
form and the surface pseudo-inverse are different maths (keep). The Newton
inversions (seed, damped step with backtracking among fixed candidates,
clamp, final step carrying the gradient) are one algorithm written 3-4
times. Abstraction: `newton_preimage(forward, target, seed, steps,
backtrack, clamp)` in `mapping/`; the locators keep "candidates -> invert ->
accept". **Saving -100** (and -180 more when the `greedy`/`rings` walks go,
axis 8 of the first audit), risk low-medium (implicit gradient of the last
step; the NaN-safe seed), 2 days. Tests: `test_point_location*`,
`test_cell_maps`, `test_continuity*`, `test_error_analysis_mapped`.

### 2.17 Geometry, face geometry, quadrature

`StorageModes` already holds the storage pipeline (near-duplicate M1). The
concept still written several times is **the geometry of a face seen from
both sides** (points, weights, normals, `h`, side cells, quadrature
permutation): `dg.elliptic_dg_scheme.interior_face_geometry` (42) +
`_interior_face_tables` (25), `block_structured_scheme._FaceTrace` (33),
`block_structured_mesh.InterfaceTrace` (26) + `interface_traces` (121) +
`quadrature_permutation(s)` (34), FV `_context` (66), `pointwise._fem_boundary_geometry`
(33), `Mesh.face_unit_cell_points` / `UnstructuredMesh.face_unit_cell_points`
(35): about 400 lines. Abstraction: one `FaceGeometry` table produced by
the mesh (`StorageModes.face_geometry(kind="interior"|"boundary"|"interface")`)
and read by DG, FV, the containers and the pointwise reader. **Saving -120**,
risk medium (what is stored decides what the jitted fill flattens:
`test_mesh_storage_modes`, compile counts of container construction), 3 days.
The three `_local_weights_points` (analytic det, `jacfwd`, Gram) are
different on purpose. Quadrature rules: one implementation each.

### 2.18 Time stepping

Five schemes, three stage compositions of the same equation
`M U_i + a_ii dt A(U_i) = M u_n - dt sum_j w_j A(U_j)`: FE at the form level
(`_RKStageWeakForm` + multi-space variant + `stage_scheme`), collocation at
the residual level (`_RKStageResidual`), DG at the operator level
(`GalerkinStage`); FV and explicit DG step on their own; `initialize` x5
(an L2 projection each), `_solve_stage` x5 (155 lines); FE-only options
(frozen Jacobian, pinned affine stage, lumped mass, `mass_weights`). P36 =
1 421 code lines. The plan exists (`notes/time_discrete_unification_plan.md`:
one `TimeDiscreteScheme(spatial, tableau, dt, solver)` on `GalerkinStage`).
**Saving -500** (the plan's -30 to -40 %), risk high (Newton counts,
bit identity, FE Dirichlet at the operator level is the hard point, plasma
8 files and climate use the constructors: keep them), 8 days. Already
counted by the first audit (axis 1, -600): not new.

### 2.19 Solve entry points, Newton strategies, implicit differentiation

| job | implementations |
|---|---|
| solve a scheme | `Galerkin.solve` (38), `solve_pure` (64), `solve_pure_batch` (68), `BlockStructuredScheme.solve` (32) + `solve_linear` x3 (30), `ConformingMultiSpaceFEscheme.solve` (12), `EllipticSaddleScheme.solve` (10), `CollocationScheme.solve` (35), `GalerkinStage.solve` (28), `solve_phifem`, `Schwarz.solve`, `MG.solve`, `solve_shifted` |
| differentiable nonlinear solve | `solvers/base.solve_with_implicit_diff` + batch (about 300), `collocation_solve` (`_newton_solve_*`, `_linear_solve_*`, 365), `VariablesFE._projector_with_local_postprocessing_pure` (87, own Newton + `custom_vjp` + a DENSE `(n_dofs, n_dofs)` matrix and `lstsq`), `VariablesDG._projector_with_local_postprocessing_pure` (123, per-cell Newton + `custom_vjp`) |
| linear solve with PCG | `krylov.cg_lax` and its callers; `periodic_homogenisation._batched_pcg`, `mass.solve_consistent`, `SplineHodge.solve_mass` call it (fine) |

**What differs**: collocation's least-squares adjoint (Gauss-Newton adjoint,
Danskin) is different maths (collocation NOTES): keep. The post-processing
projectors solve the Galerkin problem `(PP(u_h) - f, v) = 0`, which is a
scheme with that weak form: root CLAUDE.md says "the Galerkin solve is
already a Newton". The FE one also assembles a dense global matrix (rule 6).

**Abstraction**: the PP projectors build an `EllipticFEscheme` /
`EllipticDGscheme` on the weak form `(PP(u) - f, v)` and call `solve_pure`
(implicit differentiation included); for DG the Jacobian is cell-block
diagonal, so `NewtonKrylov` with the cell block inverse (2.1) converges in one
Krylov step per Newton step. Container `solve_linear` x3 and the multi-space
`solve` become a class attribute for the default Krylov method (first audit
item 12). **Saving -220** (PP projectors -150, solve entry points -70; item
12's -110 overlaps). **Risk**: medium (regularisation `1e-6` and the
non-zero start `0.1` of the PP Newtons must be kept as solver options; the
dense `lstsq` tolerated singular systems that a Krylov solve may not).
**Effort**: 3 days. Tests: `test_post_processing_solve`,
`test_variables_fe_projection`, `test_variables_dg_projection`,
`test_block_structured_scheme`, `test_conforming_*`.

### 2.20 Projections onto a space

`VariablesFE`: `_classical_projector`, `_local_mass_and_rhs` (31),
`_local_mass_and_rhs_from_values` (26), `_dofs_from_local_mass_and_rhs`,
`_solve_assembled`, `shifted_projector` (31), `sample_projector` (47),
`_tensor_projection` (46); `VariablesDG`: `_classical_projector`,
`_local_rhs`, `_dofs_from_local_rhs`, `shifted_projector` (18),
`sample_projector` (39); `VariablesVectorElement._local_mass_and_rhs` (26);
the time schemes' `initialize` x5, `_ProjectionWeakForm`,
`_FESpaces.project_jit`, `VariablesFV.project_jit`; `CellwiseL2Transfer`
(local L2 between DG spaces). P39 = 884 lines. Read: the FE and DG
`shifted_projector`/`sample_projector` are the same RHS builders (rule
points or located samples, weighted values, test values) followed by "solve
with this space's mass"; they differ only by the scatter (connectivity vs
per cell) and the mass solve (global consistent or lumped vs cell inverse).
The spline commuting projections and `SplineVectorInterpolation` are other
operators (keep).

**Abstraction** (in `CellExpansionVariables`, which already holds the
dispatch):
```python
def project(self, rhs: RhsSource) -> dofs     # RhsSource: Function(f, rule) | Shifted(phi, u, rule) | Samples(points, values, weights, mass)
# hooks per variables class: local_mass(rule), scatter_rhs(cells, rows), solve_mass(local_masses, rhs, rule)
```
The time schemes' `initialize` call `project`. **Saving -200**, risk
low-medium (lumping branches, `mass="samples"` regularisation, eager
projection compiled as one program: variables NOTES 2026-11-16), 3 days.
Tests: `test_variables_fe_projection`, `test_variables_dg_projection`,
`test_projection_from_table`, `test_fe_consistent_mass`, `test_mass_rules`,
`test_time_discrete_*`.

**Mass inverse** (P40 and parts of 2.1): `mass.solve_consistent`,
`VariablesDG.factorise_mass`, `CellBlockInverse.mass_of`, the explicit DG
mass inverse, the FE lumped mass of the time scheme, `_MassWeakForm`
(DG time) and `_ProjectionWeakForm` (FE time). After 2.1 and this section,
about -40 more (one `space.mass_solver(rule)` per variables class).

### 2.21 Other concepts written 3+ times

- **Value keys and hand-written `__eq__`/`__hash__`** (22+ classes): axis 9
  of the first audit (`KeyEquality` mixin, -116), not done yet. -100, low
  risk, 1 day.
- **Discrete derivatives**: `derham.discrete_derivative`/`discrete_gradient`
  (global) and `local_discrete_derivative`/`local_discrete_gradient` (cell by
  cell, sparse) are the same fit twice; `block_discrete_derivative` a third
  on containers; the spline incidence (`spline_derham_incidence`,
  `spline_derivative`) is analytic (other maths). -60, low risk, 1 day.
- **Scheme views / one-array API** (P43, 1 399): axis 2 of the first audit
  (mono-space classes as views, user decision): not counted here.
- **Point bases, kernels** (P29 part): done (near-duplicate B4).

---

## 3. Ranked summary

Ranked by saving per risk-day. "New" = not counted by the two earlier
audits. Effort in working days, including the measurement of rule 10 (compile
counts and cold/warm times at two sizes).

| rank | concept | impl. | code saved | new | risk | effort (d) |
|---|---|---|---|---|---|---|
| 1 | 2.4 diagonal / Jacobi | 14 | -150 | -150 | low | 2 |
| 2 | 2.9 linearisation defaults | 30 | -150 | -150 | low | 1.5 |
| 3 | 2.1 patch and cell-block local inverses | 12 + rules | -450 | -390 | medium | 5 |
| 4 | 2.20 projections (+ mass solve) | 15 | -240 | -240 | low-medium | 3 |
| 5 | 2.15 basis physical wrappers, expansions, jets | 10 + 23 + 10 | -280 | -280 | low-medium | 5 |
| 6 | 2.19 solve entry points, PP Newtons | 4 diff. solves, 12 entry points | -220 | -150 | medium | 3 |
| 7 | 2.10 transfers (cellwise prolongation) | 21 prolong / 15 local P | -250 | -250 | medium | 4 |
| 8 | 2.3 preconditioner lifecycle | 5 verbs, 3 Frozen | -260 | -260 | medium (API) | 4 |
| 9 | 2.5 Schur block inverses as adapters | 6 | -200 | -200 | medium | 3 |
| 10 | 2.12 BCs: constraint set, DG periodic | 5 readers, 5 periodic | -250 | -250 | low-medium | 5 |
| 11 | 2.2 Kronecker solves | 9 | -250 | -250 | medium-high | 4 |
| 12 | 2.7 operator in blocks | 7 classes x 6 ops + 5 | -550 | -550 | high | 9 |
| 13 | 2.8 Galerkin coarse operators (after 2.7) | 6 + 5 | -180 | -180 | medium | 3 |
| 14 | 2.17 face geometry | 7 | -120 | -120 | medium | 3 |
| 15 | 2.11 hierarchies | 5 | -100 | -100 | low | 2 |
| 16 | 2.16 inverse maps (Newton) | 4 | -100 | -100 | low-medium | 2 |
| 17 | 2.14 DOF / gluing rest | 5 | -150 | -30 | low | 2 |
| 18 | 2.21 keys, discrete derivatives | 22+, 3 | -160 | -60 | low | 2 |
| 19 | 2.6 Chebyshev, power iteration | 3 + 4 | -90 | -30 | low | 1 |
| 20 | 2.13 Riemann solvers DG/FV | 2 | -50 | -50 | low | 1 |
| 21 | 2.18 time stepping | 5 schemes, 3 stages | -500 | 0 | high | 8 |
| | **total** | | **about -4 750** | **about -3 790** | | **about 73** |

**Total**: about -4 750 code lines (8.9 % of 53 455) if every concept is
unified, of which about -3 800 are not in the earlier audits. Realistic,
with the high-risk items done only partially (2.7 at half, 2.18 as its own
plan, 2.2 at half): **about -3 500 code lines** (6.5 %), of which about
-2 900 new. Docstrings would fall roughly in proportion (about -1 000) and
tests by the parametrisations each step allows (contract tests over
FE/DG/containers, one Jacobi, one Frozen, one cellwise transfer: about
-600, not measured line by line).

**The user's belief, checked**: the concept-level redundancy is real and
larger than the code-similarity passes found (they found about -450 in
basis/meshes/transfer, this finds about -3 800 more), but it is not a
large fraction of the 53 455 lines. It concentrates in two places:
**solvers** (2.1-2.6: the same patch/cell inverse, diagonal, Kronecker
solve and lifecycle written with six vocabularies, about -1 500) and the
**block-operator layer** of the Galerkin schemes (2.7-2.9: apply, rows, COO,
diagonal, Galerkin projection and linearisation written per scheme class,
about -880). Most of the remaining size is distinct maths: four assembly
engines, eight families of elements and their DOF maps, gluing builders,
mesh families and Gmsh readers, coarse spaces, auxiliary spaces.

### Must stay separate (different maths or a measured trade-off)
- FE strong Dirichlet by lifting vs DG weak Dirichlet by flux, and the
  container's glued Dirichlet plan with priorities (documented asymmetry).
- The four assembly engines (general autodiff, pointwise flux plans, sum
  factorisation, tensor section x Fourier): only their output object is
  shared (2.7).
- Collocation's least-squares Newton and its Gauss-Newton / Danskin
  adjoints (collocation NOTES).
- FV as its own family (measured overhead of DG at `nb_basis == 1`).
- The Krylov methods (CG, BiCGStab, MINRES, FCG, FGMRES, CGLS): distinct
  algorithms.
- Coarse spaces (geometric, GenEO, Nicolaides, GDSW) and the true Schur
  approximations (PCD, LSC, scaled, composed): they already share `CoarseState`
  and `BlockSchurPreconditioner`.
- Hiptmair / auxiliary space preconditioners; the inexact patch fast
  diagonalisation on `W A W` (a fitted Kronecker sum) vs the exact one
  (2.2 shares their core, not their model).
- The host cold set-up vs the traced refresh (3 s vs 8.7 s at r3): keep both
  routes, share their factor algebra.
- The single-mesh DG block Jacobi reshape path (300x): a fast path inside
  2.1, never replaced by a gather.
- Patch rules (cells, closures, stars, strips, subdomains, Vanka, modes,
  spline supports): each is a different patch family.
- Per-element `boundary_dofs` / DOF maps (topology of each element); SVD
  continuity vs traced weights vs vertex frames.
- Spline commuting projections vs L2 projections; analytic spline incidence
  vs fitted discrete derivatives.
- Cartesian closed-form location and the surface pseudo-inverse vs Newton.
- DG non-conservative upwind vs FV conservative upwind.
- Kronecker coarsening (keeps the factorised form) vs cell Galerkin
  projectors.

### Recommended order
1. Low risk first, independent files: 2.4, 2.9, 2.21, 2.13 (about -410).
2. 2.1 steps 1-2 (cell inverse helper, one banded LU), then 2.3 (Frozen,
   `values`), then 2.5 and 2.6 (Schur adapters, one Chebyshev).
3. 2.20 and 2.19 (projections and the PP Newtons through the scheme solve).
4. 2.10 and 2.11 (transfers and hierarchies), with MG compile guards.
5. 2.15, 2.16, 2.12 (basis wrappers and expansions, Newton preimage,
   constraint set, DG periodic).
6. After the multi-space container work lands: 2.7 in its four steps, then
   2.8; then 2.2 and 2.17.
7. 2.18 under its own plan.
Each step: covering tests, `test_perf_regression` with unchanged asserted
compile counts, `array_equal` probes of the replaced outputs, the sibling
repositories re-grepped before a public name changes (old names kept as
factories or aliases for one release).

---

## Done (2026-11-18): low and medium risk concepts

User decision: the LOW and MEDIUM risk unifications, in the recommended
order; the two HIGH ones (2.7 operator in blocks, 2.18 time stepping) are not
done. Counts are AST counts (`code` / `docstrings`) of the touched files
against a full copy of `src/scimba_jax` taken before each concept
(`scratchpad/concept_snap/<n>/`); galerkin/, solvers/ and variables/ were also
being edited by other agents, so a few lines of these totals may be theirs.
`array_equal` probes: `scratchpad/concept/probe*.py`, run on the snapshot
(before) and on the tree (after). Compile counts: a `jax.monitoring` listener
on every backend compilation, per test (`scratchpad/cplug/compcount.py`),
persistent cache off, `-n 2`.

### Concept 1: diagonal / Jacobi, linearisation defaults, value keys, Riemann fluxes (code -135, docstrings -45, tests 0)
- 2.4 Jacobi: `FVJacobiPreconditioner` probes through
  `solved_inverse_diagonal(..., eps=)` (a `scan` per colour, no
  `(n_colours, n_dofs)` probe matrix); `BlockMatvec.inverse_diagonal` has one
  reader `_read_inverse_diagonal` for its traced and jitted routes;
  `ModeJacobi` is a `DampedJacobiSmoother` with its own diagonal source.
  Kept: `ColouredJacobi`, `SolveColouredJacobi`, `coloured_jacobi`,
  `mode_jacobi` (public, plasma imports `mode_jacobi`), the scheme readers
  (`diagonal_from_blocks`, `SumFactorisedOperator.diagonal`), the lumped masses.
- 2.9 linearisation defaults: `Galerkin._jacobian_vector_product` /
  `_jacobian_scheme` (`_DENSE_JACOBIAN = "jacfwd" | "jacrev"`); the container,
  FV and phi-FEM copies are gone (phi-FEM re-points both, its FE parent has
  its own routes). `galerkin.element_blocks(cls, ...)` is the body of the seven
  `element_matrices` (FE, DG, both one-space classes, three containers).
- 2.21 value keys: `utils.scimba_pytree.KeyEquality` (`__eq__`/`__hash__` on
  `_eq_key()`, same class required) replaces the hand-written pairs of 17
  classes (two quadratures, two meshes, `AbstractSmoother` and its three key
  extensions, four coarse spaces, mode rule and mode blocks, strips, sample
  plan, frequency numbering and config, the time schemes' `_ConstantFactory`,
  `RelinearisedShiftedLaplacian`). `array_digest` / `pytree_value_key` replace
  six sha1/blake2 copies (Schwarz fingerprints, coarse-space probes,
  `patches.value_key`, sum-factorisation plan keys, conforming triplet
  patterns). Kept: `_FluxIdentity` (falls back to identity on unhashable
  attributes), `BlockDofTable` (dtype-insensitive `array_equal`),
  `_SmootherStates` (hash by identity on purpose), `WithShift` (`_same`),
  `local._summed_keys` (blake2 on a whole operator's keys, hot set-up path).
- 2.13 Riemann fluxes: the HLL two-wave formula and the Rusanov formula are
  one function each (`dg/flux.two_wave_flux`, `rusanov_flux`), used by the DG
  `ApproximateRiemannFlux` / `LocalLaxFriedrichsFlux` and the FV `HLLFlux` /
  `RusanovFlux`. Not done: the DG classes as `HyperbolicFluxDG(RusanovFlux)`
  factories. Not bit-identical: the FV HLL divides by `S_R - S_L` where the DG
  Rusanov multiplies by `0.5` (same value in exact arithmetic).
- `array_equal`: 67 arrays (dense Jacobians and JVPs of FV, phi-FEM, a DG
  container, periodic DG; element matrices FE/DG/periodic with and without
  chunk; coloured Jacobi and `BlockMatvec` diagonals eager and traced; mode
  Jacobi) + 78 flux arrays: all equal except the FV Jacobi called eagerly
  (2 arrays, 1 ulp). Under `jit` (how a solve calls it) the old and new FV
  Jacobi are equal; the old eager vmapped route differed from its own jitted
  result, the scan does not.
- Tests: 50 covering files + `test_perf_regression`: 455 passed, 4 skipped.
  Compile counts on the same 386 tests as the baseline: 23 936 -> 22 982
  programs, 517 s -> 518 s of compilation. `test_perf_regression` alone,
  before/after: 260 -> 260 programs.

### Concept 2: cell-block local inverses (code -14, docstrings +35, tests 0)
- One cell-mass factorisation and solve (`variables_dg.factorise_cell_masses`,
  `solve_cell_masses`) for `VariablesDG.factorise_mass` / its projections and
  the explicit DG time scheme (two copies of inverse / Cholesky / LU before).
- One cell-block inversion and application (`preconditioners.
  invert_cell_blocks`, `apply_cell_inverses`) for the block-Jacobi general
  route and `schur.CellBlockInverse` / `CellBlockJacobiInverse`. The uniform
  single-mesh DG reshape route is untouched (the measured 300x).
- Not done, medium risk and not bit-identical by construction:
  `BlockJacobiPreconditioner` / `BlockGaussSeidelPreconditioner` on `Schwarz`
  (colour order and layouts of the multiplicative sweep), `ModeBlocks` on
  `Schwarz` (plasma's tokamak examples), the three banded factorisations:
  they already share `block_tridiagonal.factor`; what differs is the measured
  host / traced split (3 s vs 8.7 s at r3) and the host chunking that bounds
  memory (solvers NOTES).
- `array_equal`: 13 arrays (DG projections with stored inverse and Cholesky
  and without, the factorisations, an explicit RK4 DG run, `CellBlockInverse.
  mass_of` and its apply, a block-Schur DG time solve, block Jacobi uniform and
  general): all equal.
- Tests: 18 files + `test_perf_regression`: 114 passed, 4 skipped. Compile
  counts on the same 95 tests: 3 959 -> 3 412.

### Concept 3: basis and expansion evaluation (code -21, docstrings -26, tests 0)
- `CellExpansionVariables.local_expansion_pure` (reads the class's
  `cell_coefficients`) and `local_test_expansion_pure`: the FE and DG copies
  are gone. `VariablesVectorElement` keeps its signed versions (it is not a
  `CellExpansionVariables`). `fast_assembly._nodal_contract`'s identity check
  still holds (the subclass resolves to the same function).
- Not done: the physical-point wrappers (`local_X_basis`, 10 pairs) are
  already two-line delegations through `_unit_point`; a generated wrapper
  saves about 10 code lines and loses the public docstrings. Jets (continuity,
  Hermite-Bezier): medium risk on measured continuity jaxprs, not started.
- `array_equal`: 16 arrays (FE and DG expansion and test field, eager and
  jitted, residuals, `evaluate`): all equal.

### Concept 4: boundary conditions (not done)
- Not started for lack of time in this pass. The DG periodic mesh option is
  medium risk (Cartesian face tables are recomputed from `(dim, n_cells)`,
  the pairing must enter that rule); the published constraint set must carry
  the vector-element width trap of `constrained_flat_dofs`.

### Concept 5: projections and the two defects (code +87, docstrings +42, tests +36)
- Defect 1, fixed: `VariablesFE._projector_with_local_postprocessing_pure`
  no longer assembles a dense `(n_dofs, n_dofs)` matrix and calls `lstsq`;
  each Newton step (and its adjoint) is CGLS on the cell blocks, matrix-free.
  A Jacobi-GMRES (tried first) fails on the documented hard case, measured:
  `Op = du/dx`, Q1, NaN at 4^2, misfit 992 at 8^2; CGLS gives the `lstsq`
  result (misfit 0.2574913558558 vs ...551 at 4^2, 0.120984750932 vs ...930
  at 8^2). Not routed through the scheme's `solve_pure`: the target is a plain
  callable whose parameters are differentiated, which `solve_pure` refuses
  (closure-captured tracer, `custom_vjp`); variables NOTES.
- Defect 2, fixed: the multi-space `EllipticFEscheme.galerkin_projector`
  accepts factorised blocks (`MaterialisingProjector` per pair) and vector
  elements (every space projects its blended rows, `blended_projector`,
  shared with the one-space scheme; the identity only on diagonal pairs);
  `EllipticFEscheme.galerkin_level_scheme` releases the coarse boundary scales
  for one space or several (the one-space override is gone). New case of the
  existing oracle test (`test_multigrid_vector_element::
  test_the_galerkin_blocks_are_the_dense_galerkin_operator[two]`): RT + Q1
  coupled, Galerkin blocks equal to the dense `P^T A P` (1e-10), 2 and 3
  levels. The multi-space factorised path has no dedicated test (no
  multi-space sum-factorised scheme in the suite).
- Not done: the `project(RhsSource)` unification of the FE / DG
  `shifted_projector` / `sample_projector` and the time schemes' `initialize`
  (low-medium risk, lumping branches): not started.
- `array_equal`: the one-space vector-element Galerkin blocks (2 levels) and
  boundary scales: equal. The PP projector: equal for the projections that
  converge in one Newton step, 1e-16 to 2e-15 relative on the others and on
  both implicit gradients (another linear solver).
- Tests: 38 files + `test_perf_regression`: 266 passed; the PP tests again
  after the switch to CGLS: 35 passed, 1 skipped.

### Concept 6: transfers, Kronecker, lifecycle, solve entry points, Schur, Galerkin (not done)
- Not started in this pass: cellwise prolongation (medium), Kronecker solves
  (medium-high), preconditioner lifecycle (medium, API: `freeze`,
  `relinearised`, `refreshed` used by plasma and fwi), Schur block inverses as
  wrappers (after the lifecycle), Galerkin coarse operators (after 2.7).

### Siblings
No removed or renamed public name. Private names removed (`_identity`,
`_identity_key`, `_key` methods, `fast_assembly._value_key`,
`coarse._digest`, `time_discrete_dg_scheme._factorise_cell_masses`): none is
used in scimba-plasma-dev, scimba-climate-dev, scimba-waves-dev,
scimba-waves-fwi. No forbidden spline file was edited.

### Final run
- `tests/test_jax/linear_approximation` + `rom` + `test_perf_regression`,
  `-n 2`, persistent cache off: **1562 passed, 12 skipped, 0 failed**
  (baseline on the snapshot: 1549 passed, 12 skipped, 1 collection error of a
  spline test the other agent's code needs).
- Compile counts on the 1230 tests run both times: 53 322 -> 53 707 programs
  (+0.7 %, per-test scatter of xdist scheduling and cache order), compile time
  1025 s -> 973 s. In isolation, where the order is fixed:
  `test_perf_regression` 260 -> 260; `test_frequency_mg` +
  `test_multigrid_refresh` (the largest suite-level increases) 532 -> 532.
  The compile-count guard tests pass with unchanged asserted counts.
- Net, src (AST): concept 1 code -135 / doc -45, concept 2 -14 / +35,
  concept 3 -21 / -26, concept 5 +87 / +42 (two defect fixes and a shared
  blended projector); tests +36 code (one parametrised case).
