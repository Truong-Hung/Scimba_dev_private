# ScimBa

[![pipeline status](https://gitlab.com/scimba/scimba/badges/main/pipeline.svg)](https://gitlab.com/scimba/scimba/-/commits/main)
[![coverage report](https://gitlab.com/scimba/scimba/badges/main/coverage.svg)](https://scimba.gitlab.io/scimba/coverage)
[![Latest Release](https://gitlab.com/scimba/scimba/-/badges/release.svg)](https://gitlab.com/scimba/scimba/-/releases)
[![Doc](https://img.shields.io/badge/doc-sphinx-blue)](https://scimba.gitlab.io/scimba/)
[![REUSE status](https://api.reuse.software/badge/gitlab.com/scimba/scimba)](https://api.reuse.software/info/gitlab.com/scimba/scimba)
[![SWH](https://archive.softwareheritage.org/badge/origin/https://gitlab.com/scimba/scimba/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://gitlab.com/scimba/scimba)

Scimba is a Python library that implements several Scientific Machine Learning (SciML)
methods for PDE problems, as well as tools for hybrid numerical methods.

The current version of the code solves parametric PDE problems using various nonlinear methods (such as neural networks, low-rank approximations, and kernel-based methods) combined with classical linear solvers (DG, FEM).
These methods:

- can handle complex geometries generated via level-set techniques and mappings, including sub-volumetric and surface domains;
- support function projections as well as elliptic, time-dependent, and kinetic parametric PDEs;
- are compatible with both space–time algorithms (PINN, Deep Ritz) and time-sequential ones (discrete PINNs, neural Galerkin and neural semi-Lagrangian schemes).

To achieve this, the code provides several optimization strategies, including:

- Adam, L-BFGS, SS-BFGS and SS-Broyden;
- natural gradient methods (for neural network-based models);
- hybrid least-squares approaches.

There are two versions of Scimba based on two backends:

- `scimba_torch` is based on `PyTorch`,
- `scimba_jax` is based on `Jax`. Its code is written once through the `scimba`
  backend layer (`scimba.xp`, `scimba.vmap`, `scimba.jit`...): JAX is the default,
  and `SCIMBA_BACKEND=torch` selects PyTorch, where a function the torch side
  does not provide yet raises a `NotImplementedError` naming it.

`scimba_jax` also contains:

- finite-element and discontinuous-Galerkin schemes on structured, unstructured and
  block-structured (multipatch) meshes, with Lagrange, B-spline, Hermite-Bezier and
  de Rham spaces, time-discrete schemes and level-set (phi-FEM) geometries;
- linear solvers: Krylov methods, multigrid, Schwarz methods and a sparse direct
  solver, with an optional compiled backend (`scimba[native]`);
- reduced-order models (`scimba_jax.rom`), neural operators and fine-tuning
  adapters.

**Website:** [https://www.scimba.org/](https://www.scimba.org) with up-to-date contacts and projects

**Documentation:** [https://www.scimba.org/docs/](https://www.scimba.org/docs/)

**Code repository:** [https://gitlab.com/scimba/scimba/](https://gitlab.com/scimba/scimba/)

**Development guide:** [https://www.scimba.org/docs/develop/setup.html](https://www.scimba.org/docs/develop/setup.html)
