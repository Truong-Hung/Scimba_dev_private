# Optional backend extras

## Context

`pyproject.toml` used to list `torch`, `jax`, `orbax` and `jax-tqdm` as hard
dependencies, so every install pulled both deep-learning backends. On Linux
x86_64, the PyPI `torch` wheel alone drags ~2-3 GB of `nvidia-*` CUDA
packages. A user only needs one backend: `scimba_common` is backend-free
except `scimba_common.plots`, and `scimba_torch` never imports `scimba_jax`
(or vice versa; verified by AST scan).

## Decision

The backends are optional extras (approved by the maintainer, option "A"):

- `scimba[torch]` -> `torch>=2.9`
- `scimba[jax]` -> `jax>=0.6.2` (CPU wheel), `orbax`, `jax-tqdm`
- `scimba[torch,jax]` -> both backends
- `scimba[jax-cuda12]` / `scimba[jax-cuda13]` include `scimba[jax]`
  (self-referential extra, supported by pip and uv) and add the CUDA-enabled
  jaxlib on Linux x86_64 only (renamed from `cuda12`/`cuda13` in #498).

A bare `pip install scimba` installs only `numpy`, `scipy`, `matplotlib`,
`tqdm`. The development dependency groups (`dev-cpu`, and every group that
includes it) install both backends, so CI, the Dockerfile and local
development environments are unchanged.

Importing a backend without its dependency raises an explicit error naming
the extra to install (`src/scimba_torch/__init__.py`,
`src/scimba_jax/__init__.py`, and `src/scimba_common/plots/_utils/*` for
plotting). In `scimba_common.plots`, a missing torch falls back to sentinel
classes that never match `isinstance`, so a single installed backend is
enough for plotting, and a missing jax still falls back to the torch
classes (pre-existing pattern).

## Alternatives rejected

- **Both backends as hard dependencies** (status quo ante): heavy for every
  user, and the two CUDA stacks conflict — the `volta` group caps
  `torch<2.11` because the CUDA 13 `nvidia-*` packages shipped with torch
  >= 2.11 break JAX cuda12's ptxas lookup on Volta (SM 7.0) GPUs. Installing
  both by default would expose every GPU user to that class of conflict.
  This is also the original complaint that motivated the change.
- **Separate distributions from the same codebase** (`scimba-common` +
  `scimba-torch` + `scimba-jax`): would need three coordinated packages
  (shipping `scimba_common` in two wheels causes file conflicts at install
  time), a packaging restructure (one `pyproject.toml` cannot emit wheels
  with different package subsets), tripled release automation
  (`release_to_pypi` uploads a single `dist/` with twine), and synchronized
  versions — for a benefit close to what extras already provide. This is the
  same "core + backend installed separately" pattern as Keras 3.

## Consequences

- Users must pick an extra; the documentation leads with it (`docs/index.md`,
  `docs/develop/setup.md`, `website/templates/index.html`).
- `uv.lock` records the new extras; no package version changed when the
  split was introduced (only the root `scimba` entry and resolution-marker
  granularity).
- The wheel still ships all three import packages (`scimba_common`,
  `scimba_torch`, `scimba_jax`); a bare install contains the full code but
  only `scimba_common` (outside `plots`) is importable.

## Evidence

- Fresh-venv import matrix (bare / `[torch]` / `[jax]`): the bare install
  imports `scimba_common` only and raises the explicit errors above for the
  backends; each single-backend venv imports its backend, its plots and
  `scimba_common.plots`, and the plotting internals take the correct backend
  branch (sentinels never match; `get_velocity_value` returns the right
  surface points for both backends).
- `tests/test_common` + `tests/test_jax/test____init__.py`: 302 passed.
  `tests/test_torch/plots` (5 files) in a torch-only venv: 114 passed.
- `uv lock --check` and `uv sync --locked --dry-run` with the Dockerfile
  groups (`ci`, `lint`, `doc`): clean.
- Wheel metadata: `Requires-Dist` lists only the four common dependencies;
  `Provides-Extra: torch/jax/jax-cuda12/jax-cuda13/mesh` and the `scimba[jax]`
  self-reference resolve correctly.
- `tests/test_common/test_optional_backends.py` (5 tests, ~3 s): checks the
  wheel metadata (a bare install pulls only the four common dependencies; the
  extras and the `scimba[jax]` self-reference are present) and, via fresh
  interpreters with blocked imports (`sys.modules["torch"] = None` etc.), the
  single-backend behaviors: sentinel aliases and jax branch without torch,
  torch fallback without jax, and the explicit ImportErrors without any
  backend. Real virtual environments per backend combination are deliberately
  not created in the test suite (minutes each, network-dependent), and a CI
  install-matrix job was considered and rejected as disproportionate (~1-2 min
  of CI time to smoke-test import behavior already pinned by the tests
  above). The remaining uncovered sliver — pip resolving the built wheel's
  extras — is covered indirectly: `uv lock` resolves every extra and fails if
  one is malformed or unresolvable (the Dockerfile syncs with `--locked`), and
  the metadata test pins the semantic contract (core dependencies, extras,
  `scimba[jax]` self-reference).

## Affected modules/tests

- `pyproject.toml`, `uv.lock`
- `src/scimba_torch/__init__.py`, `src/scimba_jax/__init__.py` (explicit
  ImportError when the backend is missing)
- `src/scimba_common/plots/` (`plots_nd.py`, `_utils/plots_1d.py`,
  `_utils/plots_2d.py`, `_utils/plots_1x1v.py`, `_utils/velocity_utilities.py`)
- `docs/index.md`, `docs/develop/setup.md`, `website/templates/index.html`,
  `CHANGELOG.md`
- Tests: `tests/test_common` (incl. `test_optional_backends.py`),
  `tests/test_torch/plots`
