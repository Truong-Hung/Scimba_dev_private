# Setup for development

## Clone the repository

`````{tab-set}
````{tab-item} External contributor

Clone the public repository:

```bash
git clone git@gitlab.com:scimba/scimba.git
cd scimba
```
````

````{tab-item} Scimba project member

Clone the private repository:

```bash
git clone git@gitlab.inria.fr:sciml/scimba.git
cd scimba
git checkout develop  # switch to the develop branch
```

Then create your own branch.
````
`````

## Create a virtual environment and install the package in editable mode

`````{tab-set}
````{tab-item} uv
```bash
uv venv  # create a virtual environment
source .venv/bin/activate  # activate the virtual environment
uv sync  # default group: dev-cpu, all development tools, JAX CPU only
```

The development dependency groups are (see `[dependency-groups]` in
`pyproject.toml`; `default-groups` is set to `dev-cpu` there, so a plain
`uv sync` installs the CPU-only environment):

- `dev-cpu` (default): all development tools, both backends, JAX CPU only,
  lighter install with no CUDA wheels;
- `dev`: alias of `dev-cuda12`, the same tools with JAX CUDA 12 on Linux
  x86_64 (JAX CPU on other platforms);
- `dev-cuda13`: the same tools, JAX CUDA 13;
- `dev-volta`: the same tools, JAX CUDA 12 with `torch` capped below
  2.11 (for Volta GPUs, e.g. V100, see the note below).

```bash
# NB: `--group` is additive: the default group (`dev-cpu`) is always
# included, which is what makes these one-line variants work.
uv sync --group dev               # JAX CUDA 12 (alias of dev-cuda12)
uv sync --group dev-volta         # JAX CUDA 12, Volta (V100)
uv sync --group dev-cuda13        # JAX CUDA 13
```

The development groups install both backends (`torch` and `jax`), mirroring the
`torch` and `jax` extras of `[project.optional-dependencies]`: the development
environment runs the `scimba_torch` and `scimba_jax` test suites. End users
install only the backend(s) they need through the extras, e.g.
`pip install "scimba[jax]"` (see the Install section of the documentation).

```{warning}
CUDA 13 requires a GPU with SM >= 7.5 (Turing or newer): Maxwell, Pascal and
Volta architectures are no longer supported by CUDA 13. On a Volta GPU such
as a V100 (SM 7.0), use a CUDA 12 environment (`dev` or `dev-volta`).
```

On a Volta GPU, the `volta` dependency group (see `pyproject.toml`;
included by `ci` and by `dev-volta`) caps `torch` below 2.11: the
PyPI wheels of torch >= 2.11 depend on CUDA 13 packages, which land in the
environment and break the CUDA 12 build on SM 7.0. Because `uv.lock`
resolves every group, this cap applies to all the repository's environments:
the lockfile cannot move torch past 2.11 as long as the group exists.

To build the compiled sparse direct solver (`native/scimba-native`, see
{ref}`install-native`) in the development environment, add the `native` extra:

```bash
uv sync --extra native
```

The continuous integration job `native` does the same and runs the sparse direct
tests with `SCIMBA_SPARSE_DIRECT=ffi`.

````

````{tab-item} pip
```bash
python3 -m venv .venv  # create a virtual environment
source .venv/bin/activate  # activate the virtual environment
# upgrade pip to the latest version (at least 25.1) to install dependency
# groups (PEP 735, the [dependency-groups] table of pyproject.toml)
pip install --upgrade pip
# install the package in editable mode with the full development group
# (JAX CUDA 12 on Linux x86_64, JAX CPU on other platforms)
pip install -e . --group dev
```

For a JAX CPU-only or a JAX CUDA 13 environment, run instead:
```bash
pip install -e . --group dev-cpu
pip install -e . --group dev-cuda13
```

````
`````

## Install pre-commit hooks

[Pre-commit](https://pre-commit.com/) hooks are used to ensure code quality before committing changes.
The sequence of hooks is triggered automatically on `git commit`.
Its configuration is in the `.pre-commit-config.yaml` file.

```{warning}
pre-commit may seem restrictive at first, but it is very useful for maintaining code quality and uniformity.
If you don't use it, you risk committing style errors or formatting issues that will cause failures in automated tests.
Note that many style issues can be automatically fixed by `ruff --fix` triggered by pre-commit.
```

To install the pre-commit hooks, run:

```bash
pre-commit install
```

The hooks run the tools of the environment you have activated (`ruff`,
`pydoclint`, `pytest`, `sphinx-build`, `reuse`): re-run `uv sync` after a change
to `pyproject.toml`, otherwise a hook stops with `Executable ... not found`.

Except for the test suite and documentation builds, only files that have been indexed (using `git add`) will be checked by the hooks.
To test it manually before committing, you can run:

```bash
pre-commit run
```

To test them on all files, you can run:

```bash
pre-commit run --all-files
```

To test only specific hooks, you can use, for example, for `ruff`:

```bash
pre-commit run ruff --all-files
```

To skip the pre-commit hooks for a specific commit, let's say `pytest`, you can use:

```bash
SKIP=pytest git commit -m "Your commit message"
```

````{Tip}

To execute the test suite `pytest` in parallel using all available CPU cores (see {ref}`run-the-test-suite-in-parallel`), you can use:

```bash
export PYTEST_ADDOPTS="$PYTEST_ADDOPTS -n auto"
```

To make this setting permanent in your VSCode terminal, you can add it to a file named `.env` in the project root of the repository (make sure to add this file to your `.gitignore` to avoid committing it).

```bash
PYTEST_ADDOPTS="-n auto"
```
````

## Recommended tools

Automatically installed by `uv` and `pip` (see above):

- [ruff](https://github.com/charliermarsh/ruff) for linting and formatting,
- [mypy](http://mypy-lang.org/) for static type checking,
- [pydoclint](https://pydoclint.readthedocs.io/) for docstring linting.
- [pytest](https://docs.pytest.org) for testing.
- [reuse](https://reuse.readthedocs.io) for the licensing information of the files.

## Recommended IDE settings

If you are using VSCode, it is recommended to install the following extensions:

- ms-python.python (by Microsoft)
- ms-python.pylance (by Microsoft)
- ms-python.debugpy (by Microsoft)
- ms-toolsai.jupyter (by Microsoft)
- charliermarsh.ruff (by C. Marsh)
- matangover.mypy (by M. Angover)
- boileaum.pydoclint (by M. Boileau)

```{Tip}
These extensions are listed in the `.vscode/extensions.json` file, which will prompt you
to install them when you open the project in VSCode.
```
