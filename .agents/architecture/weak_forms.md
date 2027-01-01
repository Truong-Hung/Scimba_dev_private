# Weak-form memory

## Scope

`ParamFunction` expresses algebra and differentiation of scalar, vector, field
and matrix functions. Weak forms define integrands; CG/DG schemes own quadrature
and assembly.

## Invariants

- A `ParamFunction` keeps an explicit argument signature (`x`, `t`, `mu`, `n`,
  `dofsl`) so transformed expressions can be evaluated and vmapped correctly.
- Learnable coefficients must be reached through the live outer pytree. Do not
  capture them in a closure, or their gradient may be cut.
- Weak forms describe the PDE term; numerical fluxes describe DG/interface
  treatment; meshes provide physical geometry and weights.
- State-dependent fields are evaluated with the relevant DG trace on each side
  of a face.

## Maintainer input requested

- Canonical sign conventions for normal fluxes and residuals.
- The supported public `f_type` signatures and any planned deprecations.
- Reference weak forms/examples that should be treated as correctness oracles.
