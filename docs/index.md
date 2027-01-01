```{include} ../README.md

```

## Install

[`uv`](https://docs.astral.sh/uv/) is the preferred tool to install scimba, but you can
also use `pip`.
In any case, it is strongly recommended to isolate your installation in a virtual
environment (`uv` does this for you).

Scimba itself only requires `numpy`, `scipy`, `matplotlib` and `tqdm`: the
deep-learning backends are optional extras, so that you only install the
backend(s) you use.

```{Note}
A bare `pip install scimba` (without any extra) installs no backend:
`import scimba_torch` or `import scimba_jax` then raises an explicit error
telling you which extra to install. Always pick at least one backend extra
below (`torch`, `jax` or `torch,jax`).
```

::::{tab-set}
:sync-group: category

:::{tab-item} uv
:sync: uv
If your project is handled by a `pyproject.toml`:

    uv init
    uv add "scimba[torch]"       # scimba_torch only
    uv add "scimba[jax]"         # scimba_jax only, CPU
    uv add "scimba[torch,jax]"   # both backends

otherwise:

    uv pip install "scimba[torch]"       # scimba_torch only
    uv pip install "scimba[jax]"         # scimba_jax only, CPU
    uv pip install "scimba[torch,jax]"   # both backends

:::

:::{tab-item} pip
:sync: pip

    pip install "scimba[torch]"       # scimba_torch only
    pip install "scimba[jax]"         # scimba_jax only, CPU
    pip install "scimba[torch,jax]"   # both backends

:::

::::

```{Note}
The `jax` extra installs JAX CPU-only. For an NVIDIA GPU on Linux x86_64,
pick the extra matching your GPU (these extras include the `jax` extra):

- `jax-cuda12`: JAX built with CUDA 12;
- `jax-cuda13`: JAX built with CUDA 13, requires a GPU with compute capability
  >= 7.5 (Turing or newer: Maxwell, Pascal and Volta are no longer supported
  by CUDA 13).

::::{tab-set}
:sync-group: category

:::{tab-item} uv
:sync: uv

    uv add "scimba[jax-cuda12]"   # most NVIDIA GPUs
    uv add "scimba[jax-cuda13]"   # Turing or newer

:::

:::{tab-item} pip
:sync: pip

    pip install "scimba[jax-cuda12]"
    pip install "scimba[jax-cuda13]"

:::

::::
```

```{Note}

If your GPU is a Volta (e.g. V100, compute capability 7.0), cap torch below 2.11
if you plan to do "scimba[torch]" or "scimba[torch, jax-cuda12]"

::::{tab-set}
:sync-group: category

:::{tab-item} uv
:sync: uv

    uv add "torch<2.11"
    uv add "scimba[torch,jax-cuda12]"
:::

:::{tab-item} pip
:sync: pip

    pip install "torch<2.11"
    pip install "scimba[torch,jax-cuda12]"
:::

::::
```

```{Note}

If you are using an AMD GPU, you need to set the appropriate index URL to install the
PyTorch ROCm version of the `torch` extra.

::::{tab-set}
:sync-group: category

:::{tab-item} uv
:sync: uv

    export UV_EXTRA_INDEX_URL="https://download.pytorch.org/whl/rocm6.4"
    uv add "scimba[torch]"
:::

:::{tab-item} pip
:sync: pip

    export PIP_INDEX_URL="https://download.pytorch.org/whl/rocm6.4"
    pip install "scimba[torch]"
:::

```

(install-native)=

### Compiled sparse direct solver (optional)

`scimba_jax` has a sparse direct solver (SuperLU, `SparseDirect`, the sparse coarse
solve of multigrid `MG(coarse="sparse")` and the sparse local solves of `Schwarz`).
By default it applies scipy's factor through a host callback, which has no batch
dimension and no derivative. The `native` extra installs `scimba-native`
(source in `native/scimba-native/`), a C++ library that holds the factors and
applies the solve as an XLA FFI call: it batches under `vmap`, differentiates in
the right-hand side and runs inside compiled programs. The compiled backend is
used on the JAX backend only.

::::{tab-set}
:sync-group: category

:::{tab-item} uv
:sync: uv

    uv add "scimba[native]"             # in your project
    uv sync --extra native              # in a clone of the repository

:::

:::{tab-item} pip
:sync: pip

    pip install "scimba[native]"
    pip install ./native/scimba-native  # from a clone of the repository

:::

::::

The package is built from source when it is installed. This needs:

- a C++17 compiler and CMake 3.24 or later; `scikit-build-core`, `jax` and `jaxlib`
  are build requirements (the XLA FFI headers of `jax` are used at build time);
- a BLAS: Accelerate on macOS, OpenBLAS or the system BLAS on Linux;
- network access: CMake downloads SuperLU 7.0.1 (a pinned release, the hash is
  checked). For an offline build, pass a local source tree with
  `CMAKE_ARGS="-DSCIMBA_SUPERLU_SOURCE=/path/to/superlu"`.

The package declares macOS and Linux, and Python 3.11 or later. To check that the
library is loaded:

```python
from scimba_jax.linear_approximation.solvers import sparse_direct

sparse_direct.backend_of()  # "ffi" with scimba-native, "callback" without
```

`SCIMBA_SPARSE_DIRECT=ffi` (or `callback`) forces a backend for a whole run: `ffi`
raises a `ValueError` when `scimba-native` cannot be used (not installed, torch
backend, or a GPU without the cuDSS library). `SCIMBA_NATIVE_LIBRARY` gives the path
of the shared library when it is not next to the Python package.

**cuDSS on NVIDIA GPUs.** The library has an optional second part,
`libscimba_native_cuda`, that factorises and solves on the GPU with NVIDIA cuDSS
(a separate library, so that a CPU install never loads CUDA). It is built when
`SCIMBA_NATIVE_CUDA=ON` is given to CMake. cuDSS is found from `CUDSS_ROOT` (an
archive or a system install), or from the `nvidia-cudss-cu12` or `nvidia-cudss-cu13`
pip wheels of the Python that configures the build. The CUDA runtime comes from a
toolkit, or from the wheels that `jax[cuda12]` installs through `CUDA_RUNTIME_ROOT`;
no kernel is compiled, so `nvcc` is not needed. For example, as done by the
`native-gpu` job of the continuous integration:

    uv pip install nvidia-cudss-cu12
    SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    export CMAKE_ARGS="-DSCIMBA_NATIVE_CUDA=ON -DCUDSS_ROOT=$SITE/nvidia/cu12 -DCUDA_RUNTIME_ROOT=$SITE/nvidia/cuda_runtime"
    uv pip install ./native/scimba-native

On a GPU, `backend_of()` returns `"ffi"` when the cuDSS library loads
(`sparse_direct.cudss()` is not `None`), and `"callback"` otherwise.

## Learning ScimBa

If you are new to Physics Informed Neural Networks, a good start may be to follow
this course: <https://rimbach.gitlabpages.inria.fr/fabrique-ton-pinns>.

In the meantime, here is a gallery of tutorials and examples to get you started with
ScimBa.

## `scimba_jax` documentation

Please refer to the [`scimba_jax` documentation](scimba_jax_documentation.md) page for an overview
of `scimba_jax`.

```{toctree}
:maxdepth: 2
:caption: `scimba_jax` documentation
:hidden: true

scimba_jax_documentation.md
```

## `scimba_torch` documentation

Please refer to the [`scimba_torch` documentation](scimba_torch_documentation.md) page for an overview
of `scimba_torch`.

```{toctree}
:maxdepth: 2
:caption: `scimba_torch` documentation
:hidden: true

scimba_torch_documentation.md
```

## Development

```{toctree}
:maxdepth: 1
:caption: Development

develop/setup.md
develop/coding_conventions.md
develop/documenting.md
develop/testing.md
develop/benchmarks.md
GitLab <https://gitlab.com/scimba/scimba>
```
