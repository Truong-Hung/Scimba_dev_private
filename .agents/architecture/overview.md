# Scimba: architecture and objectives

## Purpose

Scimba provides the main tools of scientific machine learning for solving,
learning, and analysing differential equations. It brings neural methods
(PINNs and neural operators) together with classical approximation methods
(FEM, DG, kernels) in differentiable form.

The objective is not only to place several solvers in one repository. Scimba
must make **deep hybridisations** possible: coupling methods inside an
approximation space, prediction-correction mechanisms, domain decomposition,
and learned corrections of classical representations.

The project has two complementary code families:

- `scimba_torch`: established PyTorch workflows for neural approximation,
  domains, samplers, physical models, and training;
- `scimba_jax`: JAX workflows, including neural methods and a high-performance
  classical FEM/DG stack with differentiation and composable pytrees.

They share scientific intent, not necessarily the same implementation details.
Do not assume a change in one backend should be copied mechanically to the
other.

## Main objectives

1. Offer one framework for a broad range of PDEs: parametric, nonlinear,
   time-dependent, multi-physics, and posed on complex geometries.
2. Make approximation methods interoperable rather than treating PINNs, neural
   operators, FEM, DG and kernels as isolated products.
3. Support hybrid approximation spaces: learnable bases, learned coefficients,
   learned mappings, prediction-correction, and domain decomposition.
4. Preserve mathematical correctness: physical quadrature, interface signs,
   boundary conditions, nested transfers, and differentiability must remain
   explicit rather than hidden behind convenient defaults.
5. Make computational cost measurable and controllable: setup, tracing,
   compilation, and solve time are distinct quantities.

## Central abstraction: approximation space

The central object in Scimba is an **approximation space**. It defines how an
unknown field is represented, evaluated, differentiated, constrained, and
optimised. A neural network, a finite-element basis, a DG cellwise basis
or a kernel expansion are therefore not
unrelated solver types: they are possible realisations of this same concept.

Hybridisation should happen through approximation spaces whenever possible. A
method can enrich a basis, provide a correction, supply an initial prediction,
or own a subdomain without forcing the PDE and solver layers to be rewritten.

Every approximation space is intended to be compatible with any relevant loss:
data loss, physical residual loss, boundary/initial-condition loss, variational
loss, or a combination of them. This applies equally to neural networks and to
differentiable numerical methods. The loss must depend on evaluated fields and
operators, not on an assumption that the underlying representation is a neural
network.

## User language for PDEs: `ParamFunction`

`ParamFunction` is the core user-facing interface for expressing PDE terms.
It wraps a callable together with the variables it accepts, such as position
`x`, time `t`, parameters `mu`, a normal `n`, or a current discrete state
`dofsl`. Scalar, vector, field, and matrix variants then support algebra,
composition, and differential operators while retaining that signature.

This gives weak forms, residuals, sources, coefficients, trial functions, and
test functions one common language. For example, a user can write a diffusion
term from a coefficient, `gradient(u)`, and `gradient(v)` without the weak form
needing to know whether `u` is represented by a network, FEM basis, DG basis,
or another approximation space. The assembly or neural method owns the later
evaluation strategy.

## Conceptual layers

```text
physical model / weak form / residual (`ParamFunction`)
                ↓
approximation space, basis, variables  ← central abstraction
                ↓
mesh, geometry, quadrature, interfaces
                ↓
assembly or operator action
                ↓
linear / nonlinear solver, preconditioner, multigrid
                ↓
training, inverse problem, neural operator, post-processing
```

An agent should identify the layer that owns a behaviour before editing it. For
example, a DG penalty belongs to a flux and physical cell size; it should not
be invented inside a Krylov solver. A learnable coefficient belongs to a
physical model/field and must remain reachable through the JAX pytree.

## Project-wide design rules

- **Sources and tests are authoritative.** Architecture notes preserve intent
  and retrieval context, but never override executable evidence.
- **Explicit over implicit.** Prefer an explicit flux, transfer, density,
  boundary convention, or refresh criterion to an automatic heuristic that
  can silently choose the wrong mathematics.
- **Static topology, dynamic numerical data.** Build connectivity and other
  discrete host-side structures eagerly. Keep values that may vary at a fixed
  shape as JAX pytree leaves when this permits executable reuse.
- **One physical problem across levels and patches.** Hierarchies discretise
  the same PDE at different resolutions; patches are parts of one domain, not
  unrelated local problems.
- **No performance claim without a metric.** Separate setup, JAX trace/compile,
  execution, Krylov iterations, and accuracy. Record the geometry, resolution,
  polynomial order, and hardware when comparing changes.
- **Do not silently weaken a method.** A fallback preconditioner, approximate
  transfer, or global mesh-size proxy must be a visible opt-in with a stated
  validity range.

## Entry points for agents

| Task | Read first |
| --- | --- |
| FEM, DG, meshes, transfer, MG | `linear_approximation.md` |
| Graph data, pooling, neural operators | `neural_operator.md` |
| New PDE term, field, flux, or boundary condition | `weak_forms.md` |
| Validation before a push | `../procedures/validate_push.md` |

## Open knowledge to supply

Maintainers should add the facts that cannot be inferred safely from the code:

- supported public API and compatibility promises;
- canonical sign, orientation, and normal conventions;
- reference examples and benchmark protocols;
- known invalid approaches and why they fail;
- current architectural priorities and deliberately deferred work.
