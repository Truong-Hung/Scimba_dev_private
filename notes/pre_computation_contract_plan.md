# One pre-computation contract for every scheme (plan, 2026-10-14)

Asked for by the tokamak equilibrium (scimba-plasma-dev `docs/architecture.md`):
the axis flux, the X-points, `psi_bnd`, the plasma current's `alpha`, later
flux-surface averages, `q`, a coil feedback, are quantities of the whole
solution that no cell (Galerkin) or point (residuals) can compute. The model
computes them once per assembly / optimisation step; the forms read them.
Roadmap after this plan: an exact Newton on every Galerkin space (DG,
multi-patch), then matrix-free solves.

## Today

| scheme | hook called | signature | how the forms read it |
|---|---|---|---|
| `EllipticFEscheme` (and FE subclasses) | yes, both (`_with_pre_computation` on assembly, local Jacobian, element matrices) | `(variables, dofsl)` | context variable, `form.pre_computed(name)` |
| `EllipticDGscheme` | yes, both, since phase 1 | `(variables, dofsl)` | context variable |
| `BlockStructuredScheme`, `ConformingBlockStructuredFEscheme` | no | | `pre_computed` raises |
| `Projector`, `EnsembleProjector`, physics-informed NO projectors | `pre_computation_without_diff` only | `(space, sample_dict)` | `construct_residual(..., precomputed=dict)` if the residual declares it |
| `EllipticCollocationScheme`, `EllipticMFSScheme` | no | | residuals silently take their defaults |

Consequences, measured in scimba-plasma-dev: Grad-Shafranov's exact Newton runs
on FEM only; its fixed point bypasses the hook (the algorithm computes the
quantities and hands them to the form) so that DG runs; FEM / DG and PINN need
two code paths for the same idea.

## The contract

### Signature: the model receives the field, not the plumbing

```python
class AbstractPhysicalWeakModel / AbstractPhysicalModel:
    def pre_computation_without_diff(self, field) -> dict   # frozen
    def pre_computation(self, field) -> dict                # differentiated
```

`field` is the space holding its current state, so that a model is written
once for every method:

- Galerkin: a copy of the variables with `dofsl` the current DOFs, Dirichlet
  data lifted (what `_pre_computed` already builds); a multi-space scheme: the
  list; a multi-patch container: a `BlockField` view over its patches;
- residual schemes: the approximation space (current parameters).

What a model may ask of `field`, the same names everywhere (most exist; the
missing ones are small additions):

| need | Galerkin variables | approximation space |
|---|---|---|
| the field as a function of `x` (differentiable in `x` and the state) | `local_evaluate` / `local_evaluate_pure` (exists) | `create_variables()` (exists); add `local_evaluate` |
| values on a batch | `evaluate` (exists, batch location) | add `evaluate` (vmap) |
| critical points | `critical_points` (exists since 2026-10-14) | add `critical_points` (grid search, `utils.critical_points`) |
| a quadrature of the domain or a region | `mesh.evaluate_mesh_weights_points` (exists) | the current samples (passed as now) |

Recommendation: no new protocol class; the methods live on the spaces (what
was asked when a `FieldAccess` wrapper was proposed on the plasma side).

### Who calls it: once, in the base classes

- Galerkin: `galerkin.with_pre_computation` on each scheme's entry points
  (residual, element matrices, local Jacobian and JVP); FE, DG, vector
  elements, multigrid levels and time-discrete schemes inherit it. Block containers call it once on the
  `BlockField` with their shared model (`shared_pde`), before the per-patch
  assembly.
- Residual schemes: `Projector` and friends already call it; add the call in
  `EllipticCollocationScheme` and `EllipticMFSScheme` (their residuals then
  stop falling back to defaults).

### How it is read: one way

`pre_computed(name)` on weak forms (exists) and on residuals (to add), both
reading the same context variable, set by whoever called the hook. The
`precomputed=` keyword of `construct_residual` stays during the migration and
is then removed.

### Frozen and differentiated

Unchanged semantics (`physical_models/NOTES.md`): frozen values are
`stop_gradient`-ed, the element matrices stay local, every solver works;
differentiated values make Newton exact, couple every cell to the DOFs they
read, so only a matrix-free linearisation (`linearization="jvp"`) is exact and
block operators are refused (`_refuse_blocks_with_global_derivative`, to move
to the base class with the hook). The block linearisation can still serve as
a preconditioner: the matrix-free step of the roadmap.

## Migration

- The old Galerkin signature `(variables, dofsl)` and the PINN one
  `(space, sample_dict)` are recognised by their arity for one release, with a
  `DeprecationWarning`; the in-repo models (scimba examples, scimba-plasma-dev
  equilibrium) are moved at once.
- Value equality and recompilation: the hook runs inside the traced assembly,
  as today; nothing new enters the aux data.

## Phases

1. Done (2026-10-14). Galerkin base: the hook moved from `EllipticFEscheme`
   to `galerkin.py`; FE and DG decorate their entry points with it (not the
   factories: a differentiated value must be computed inside the function
   that is differentiated). Tests: `test_pre_computation.py` (a mean of the
   DOFs read by the source) on FE, DG, a two-space FE, frozen and
   differentiated; the differentiated hook makes Newton one step, dense and
   matrix-free, which checks its Jacobian. Grad-Shafranov's exact Newton runs
   on DG in scimba-plasma-dev.
2. Done (2026-10-14). `physical_models/pre_computation.py`: the hooks take
   `field` (Galerkin: `with_dofs(variables, dofs)`, a list for several
   spaces; residual methods: the space), the step's samples through
   `current_samples()`; the former signatures are told apart by arity and
   called with a `DeprecationWarning`. `critical_points` is an instance
   method with one signature, `(box, spacing, inside, seeds, ...)`: the
   Galerkin variables search their cells (`box`, `spacing`, `seeds` unused,
   `inside` filters), an approximation space searches a grid (they are
   required). `AbstractApproxSpace` gained `local_evaluate` and `evaluate`.
   In-repo models moved (scimba tests, scimba-plasma-dev).
3. Block containers (`BlockField`, one call per assembly).
4. Residual side: collocation and MFS call the hook; `pre_computed(name)` on
   residuals.
5. scimba-plasma-dev: one `FixedBoundary` model whose hook computes the
   topology for every method; Newton on DG and on the flux-aligned block
   mesh. Then the matrix-free step.

## Decisions

- `field` alone; the samples of a residual method through
  `current_samples()` (decided in phase 2).
- Two hook names kept: a scheme detects which one a model overrides to
  refuse the blocks.
