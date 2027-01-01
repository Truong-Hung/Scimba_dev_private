"""Torch side of the scimba backend layer: the JAX contract, written with torch."""

import builtins
import contextlib
import ctypes
import functools
import importlib.util
import inspect
import itertools
import math
import operator
import os
import sys
import types
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np

# BACKEND DIFFERENCE (torch): Gmsh meshing in a process where torch was loaded
# first ends in a segmentation fault (macOS, measured 2026-10-07 with gmsh
# 4.15 and torch 2.14: a plain `import torch` then a Gmsh mesh is enough);
# loaded before torch, it works. About 130 ms, paid only where Gmsh is
# installed. A script that imports torch itself before scimba is not covered.
if importlib.util.find_spec("gmsh") is not None:
    import gmsh  # noqa: F401

import torch  # noqa: E402
import torch.utils._pytree as _pytree  # noqa: E402

from scimba._backends import _torch_numpy, _torch_random

NAME = "torch"


def _set_omp_blocktime(milliseconds: int = 10) -> None:
    """Let the OpenMP threads of torch spin ``milliseconds`` before sleeping.

    BACKEND DIFFERENCE (torch): a compiled torch function runs dozens of short
    parallel loops per call. With the default of the libomp torch ships on macOS
    (0 ms), the threads sleep and wake at every barrier: the compiled FEM solve
    went 8.0 -> 5.8 ms. 10 ms keeps the gain of a fully active wait without
    spinning the cores while the process is idle. Set through the API, so the
    import order does not matter; a ``KMP_BLOCKTIME`` set by the user is kept,
    and nothing happens with another OpenMP runtime (libgomp on Linux).

    Args:
        milliseconds: Spin time before a waiting thread sleeps.
    """
    if "KMP_BLOCKTIME" in os.environ:
        return
    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    for name in ("libomp.dylib", "libomp.so", "libiomp5.so", "libiomp5.dylib"):
        path = os.path.join(lib_dir, name)
        if os.path.exists(path):
            try:
                ctypes.CDLL(path).kmp_set_blocktime(milliseconds)
            except (OSError, AttributeError):
                pass
            return


_set_omp_blocktime()


@functools.cache
def _remember_precompiled_headers() -> None:
    """Skip Inductor's header preprocessing when its precompiled header exists.

    BACKEND DIFFERENCE (torch): before each compiled program it loads,
    Inductor preprocesses its C++ prefix header (``clang++ -E`` and a sha512 of
    the output) to key the precompiled header, even when every kernel comes
    from the disk cache: 3.3 s of every compiled run, measured 2026-10-07
    (torch 2.14, macOS). The header's path is remembered here on disk, keyed
    by what can change it cheaply read (torch version, header file date and
    size, the compile command); the preprocessing runs again when the key or
    the precompiled file is missing. Installed at the first compilation, and
    left out if Inductor's internals differ.

    A precompiled header older than its header is rebuilt: clang refuses it
    ("has been modified since the precompiled header was built") and
    Inductor never rebuilds an existing target. Met 2026-10-24: the header
    written again on 10-23 next to a precompiled one of 10-09, every
    compilation of the machine failing since.
    """
    import hashlib
    import json

    try:
        import torch._inductor.codecache as codecache

        original = codecache._precompile_header
        header_dir = codecache._HEADER_DIR
    except (ImportError, AttributeError):
        return
    index_path = os.path.join(header_dir, "scimba_index.json")
    include = os.path.join(os.path.dirname(torch.__file__), "include")

    def load() -> dict:
        try:
            with open(index_path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def precompiled(path: str) -> list[str]:
        return [path + ext for ext in (".pch", ".gch") if os.path.exists(path + ext)]

    def fresh(path: str) -> bool:
        """Whether ``path`` has a precompiled header no older than itself."""
        try:
            written = os.stat(path).st_mtime_ns
            return builtins_any(
                os.stat(p).st_mtime_ns >= written for p in precompiled(path)
            )
        except OSError:
            return False

    def remembered(header: str, hashable_cmd_line: str, **compile_command: Any) -> str:
        try:
            stat = os.stat(os.path.join(include, header))
            stamp = f"{stat.st_mtime_ns}:{stat.st_size}"
        except OSError:
            return original(header, hashable_cmd_line, **compile_command)
        # what torch keys the header with, the preprocessed text aside (the
        # compile options are objects whose repr changes between processes)
        key = hashlib.sha256(
            repr((torch.__version__, header, stamp, hashable_cmd_line)).encode()
        ).hexdigest()
        path = load().get(key)
        if path and fresh(path):
            return path
        path = original(header, hashable_cmd_line, **compile_command)
        if precompiled(path) and not fresh(path):
            # stale: removed, so that Inductor builds it again
            for stale in precompiled(path):
                with contextlib.suppress(OSError):
                    os.remove(stale)
            path = original(header, hashable_cmd_line, **compile_command)
        index = load()
        index[key] = path
        try:
            os.makedirs(header_dir, exist_ok=True)
            with open(index_path, "w") as f:
                json.dump(index, f)
        except OSError:
            pass
        return path

    codecache._precompile_header = remembered


def _select_device() -> None:
    """Put the tensors scimba creates on the device ``SCIMBA_TORCH_DEVICE`` names.

    ``cpu`` (default), ``cuda`` / ``cuda:N``, or ``auto`` (``cuda`` when
    available). Applied with ``torch.set_default_device``; ``scimba.xp.asarray``
    moves numpy arrays there too. CUDA only: Apple's MPS has no float64.

    Raises:
        ValueError: ``SCIMBA_TORCH_DEVICE`` names a device torch cannot use.
    """
    name = os.environ.get("SCIMBA_TORCH_DEVICE", "cpu")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"SCIMBA_TORCH_DEVICE={name!r}: torch sees no CUDA device")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"SCIMBA_TORCH_DEVICE={name!r}: expected cpu, cuda or auto")
    if device.type != "cpu":
        torch.set_default_device(device)
        _torch_numpy.DEVICE = device


_select_device()


#: Array namespace with the ``jax.numpy`` API.
xp = _torch_numpy

#: Array type, for annotations and ``isinstance``.
ndarray = torch.Tensor

#: Random numbers with explicit keys: the ``jax.random`` API, same bits as JAX.
random = _torch_random


def activate() -> None:
    """Hook run when the backend is selected: float64 by default, as scimba_jax."""
    torch.set_default_dtype(torch.float64)
    _configure_dynamo()
    _accept_numpy_operands()
    _guard_size_one_strides()


#: The CPU kernels of ``aten::bmm`` / ``aten::mm`` replaced by
#: :func:`_guard_size_one_strides` (kept alive: torch drops a registration
#: whose ``Library`` object is collected).
_GEMM_LIBRARY: list = []


def _canonical_size_one_rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` with the stride of a size-one row axis set to its row-major value.

    A view of the same memory (a size-one axis is never stepped along), so it
    is free. Only the case that crashes is touched: a matrix ``(..., 1, c)``
    whose last stride is 1 and whose row stride is not ``c`` (``v.mT`` of a
    contiguous ``(..., c, 1)``, what ``BmmBackward0`` multiplies by).

    Args:
        t: a 2-D or 3-D operand of ``mm`` / ``bmm``.

    Returns:
        ``t``, or a view of it with the row stride ``c``.
    """
    if t.ndim < 2 or t.shape[-2] != 1 or t.shape[-1] < 2:
        return t
    strides = list(t.stride())
    if strides[-1] != 1 or strides[-2] == t.shape[-1]:
        return t
    strides[-2] = t.shape[-1]
    return t.as_strided(t.shape, strides)


def _guard_size_one_strides() -> None:
    """Hand the CPU gemm of ``mm`` / ``bmm`` only operands Accelerate reads safely.

    BACKEND DIFFERENCE (torch): on macOS, torch's CPU ``bmm`` / ``mm`` give
    a ``(1, c)`` operand with strides ``(1, 1)`` to Accelerate's DGEMM as a
    transposed matrix with ``lda = 1``, a valid BLAS call; with ``k = 1`` (an
    outer product) DGEMM reads past the end of that operand, and segfaults
    when the buffer ends on a page boundary followed by an unmapped page
    (large tensors, so large batches). Every batched matrix-vector product
    differentiated in reverse mode makes that call: ``BmmBackward0``
    multiplies the output gradient by ``mat2.mT``, a ``(b, 1, c)`` view with
    strides ``(c, 1, 1)``. Measured 2026-10-26 (torch 2.14.1, macOS 14):
    ``laplacian_2d_disk_patch_attention.py`` crashed in its first training
    step with 8 PDEs per batch, inside ``bmm((184320, 45, 1), (184320, 1,
    16))`` of the backward pass, 1 byte past the right operand; a minimal
    reproducer with a guard page is described in ``notes/dual_backend_plan.md``.

    The CPU kernels of ``aten::bmm`` and ``aten::mm`` are replaced by a
    function that restrides such an operand (a free view, same memory, same
    result) and calls the ``.out`` kernels, which stay torch's own. Every
    caller is covered, autograd's backward formulas and functorch's batching
    rules included; a compiled function (Inductor) calls its own kernels and
    is not. Cost: one Python call per CPU ``mm`` / ``bmm``, about 2 us.
    """
    if _GEMM_LIBRARY:
        return
    mm_out, bmm_out = torch.ops.aten.mm.out, torch.ops.aten.bmm.out

    def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = _canonical_size_one_rows(a), _canonical_size_one_rows(b)
        out = a.new_empty((a.shape[0], a.shape[1], b.shape[2]))
        return bmm_out(a, b, out=out)

    def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = _canonical_size_one_rows(a), _canonical_size_one_rows(b)
        out = a.new_empty((a.shape[0], b.shape[1]))
        return mm_out(a, b, out=out)

    library = torch.library.Library("aten", "IMPL")
    with warnings.catch_warnings():
        # "Overriding a previously registered kernel": the point of it
        warnings.simplefilter("ignore", UserWarning)
        library.impl("bmm", bmm, "CPU")
        library.impl("mm", mm, "CPU")
    _GEMM_LIBRARY.append(library)


_NUMPY_BINARY_OPS = (
    "add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul",
    "and", "or", "xor",
)  # fmt: skip
_NUMPY_COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")


#: numpy dtype of each torch dtype (read without a tensor: see ``__array__``).
_NUMPY_DTYPES = {
    torch.float64: np.float64,
    torch.float32: np.float32,
    torch.float16: np.float16,
    torch.int64: np.int64,
    torch.int32: np.int32,
    torch.int16: np.int16,
    torch.int8: np.int8,
    torch.uint8: np.uint8,
    torch.bool: np.bool_,
    torch.complex128: np.complex128,
    torch.complex64: np.complex64,
}


def _accept_numpy_operands() -> None:
    """Tensor operators convert a numpy operand to a tensor, as JAX does implicitly.

    BACKEND DIFFERENCE (torch): scimba_jax mixes numpy constants (mesh tables,
    quadrature) with arrays, which JAX turns into JAX arrays. torch refuses the
    mix (an error with a gradient or a numpy left operand, a silent numpy
    result otherwise). The arithmetic and comparison operators of
    ``torch.Tensor`` are wrapped once; a high ``__array_priority__`` makes numpy
    hand a ``ndarray op tensor`` over to the tensor's reflected operator.
    """
    if getattr(torch.Tensor, "_scimba_numpy_operands", False):
        return

    def wrap(name: str) -> None:
        original = getattr(torch.Tensor, name, None)
        if original is None:
            return

        def operator(self: torch.Tensor, other: Any) -> Any:
            if isinstance(other, np.ndarray):
                other = _torch_numpy._tensor(other).to(self.device)
            return original(self, other)

        operator.__name__ = name
        setattr(torch.Tensor, name, operator)

    for op in _NUMPY_BINARY_OPS:
        wrap(f"__{op}__")
        wrap(f"__r{op}__")
    for op in _NUMPY_COMPARISONS:
        wrap(f"__{op}__")
    torch.Tensor.__array_priority__ = 1000

    # BACKEND DIFFERENCE (torch): `x.astype(dtype)`, the array method of numpy
    # and JAX that scimba_jax uses (torch spells it `.to`).
    def astype(self: torch.Tensor, dtype: Any) -> torch.Tensor:
        return _torch_numpy.astype(self, dtype)

    torch.Tensor.astype = astype

    # BACKEND DIFFERENCE (torch): `x.copy()`, the array method of numpy and JAX
    # (torch spells it `.clone`).
    def copy(self: torch.Tensor) -> torch.Tensor:
        return self.clone()

    torch.Tensor.copy = copy

    # BACKEND DIFFERENCE (torch): `x[i]` with a 0-d integer index that a
    # torch.func transform has wrapped (a cell index captured by a vjp inside a
    # vmap) takes the integer route, `.item()`, which vmap refuses; JAX indexes
    # with a traced integer. Such an index becomes a one-element index array,
    # and the axis it adds is removed.
    getitem = torch.Tensor.__getitem__

    def _getitem(self: torch.Tensor, index: Any) -> Any:
        return getitem(self, index)

    # the raw C builtin cannot be registered with allow_in_graph (no weakref)
    # and dynamo marks it as skipped while a torch function mode is active (a
    # non-cpu default device, e.g. set by importing scimba_torch on a GPU):
    # route the calls through this Python wrapper, allowed in the graph
    torch.compiler.allow_in_graph(_getitem)
    wrapped = torch._C._functorch.is_functorch_wrapped_tensor

    def is_wrapped_scalar_index(i: Any) -> bool:
        return (
            isinstance(i, torch.Tensor)
            and i.ndim == 0
            and not i.is_floating_point()
            and not i.is_complex()
            and i.dtype is not torch.bool
            and wrapped(i)
        )

    def is_reversing(i: Any) -> bool:
        return type(i) is slice and i.step is not None and i.step < 0

    def result_axis(self: torch.Tensor, items: tuple, position: int) -> int:
        """Axis of the result that the item at ``position`` produces."""
        n_indexing = builtins.sum(
            1 for i in items if i is not None and i is not Ellipsis
        )
        axis = 0
        for i in items[:position]:
            if i is Ellipsis:
                axis += self.ndim - n_indexing
            elif i is None or isinstance(i, slice):
                axis += 1
        return axis

    def dimension_of(self: torch.Tensor, items: tuple, position: int) -> int:
        """Axis of ``self`` that the item at ``position`` indexes."""
        n_indexing = builtins.sum(
            1 for i in items if i is not None and i is not Ellipsis
        )
        dim = 0
        for i in items[:position]:
            if i is Ellipsis:
                dim += self.ndim - n_indexing
            elif i is not None:
                dim += 1
        return dim

    def reversed_getitem(self: torch.Tensor, items: tuple) -> torch.Tensor:
        # BACKEND DIFFERENCE (torch): a negative step (``x[::-1]``), which
        # numpy and JAX take and torch refuses: the full slice, then the
        # indices along that axis (index_select stays traceable).
        if builtins.any(isinstance(i, (torch.Tensor, list, np.ndarray)) for i in items):
            raise IndexError("scimba (torch): a negative step with array indices")
        plain = tuple(slice(None) if is_reversing(i) else i for i in items)
        out = _getitem(self, plain)
        for k, i in enumerate(items):
            if is_reversing(i):
                n = self.shape[dimension_of(self, items, k)]
                picked = torch.arange(*i.indices(n), device=self.device)
                out = out.index_select(result_axis(self, items, k), picked)
        return out

    def traced_getitem(self: torch.Tensor, index: Any) -> Any:
        # fast path: no 0-d tensor and no negative step in the index
        if type(index) is tuple:
            for i in index:
                if (type(i) is torch.Tensor and i.ndim == 0 and wrapped(i)) or (
                    type(i) is slice and i.step is not None and i.step < 0
                ):
                    break
            else:
                return _getitem(self, index)
            items = index
        elif type(index) is torch.Tensor and index.ndim == 0 and wrapped(index):
            items = (index,)
        elif is_reversing(index):
            items = (index,)
        else:
            return _getitem(self, index)
        if builtins.any(is_reversing(i) for i in items):
            return reversed_getitem(self, items)
        if not builtins.any(is_wrapped_scalar_index(i) for i in items):
            return _getitem(self, index)
        if builtins.any(
            (isinstance(i, torch.Tensor) and not is_wrapped_scalar_index(i))
            or isinstance(i, (list, np.ndarray))
            for i in items
        ):
            return _getitem(self, index)  # mixed advanced indexing: left as is
        positions = [k for k, i in enumerate(items) if is_wrapped_scalar_index(i)]
        # a traced index out of bounds is clamped, as JAX gathers it
        lifted = tuple(
            i.clamp(
                -self.shape[dimension_of(self, items, k)],
                self.shape[dimension_of(self, items, k)] - 1,
            ).reshape(1)
            if k in positions
            else i
            for k, i in enumerate(items)
        )
        out = _getitem(self, lifted)
        if positions != list(range(positions[0], positions[-1] + 1)):
            return out.squeeze(0)  # separated advanced indices: axis in front
        return out.squeeze(result_axis(self, items, positions[0]))

    torch.Tensor.__getitem__ = traced_getitem

    # BACKEND DIFFERENCE (torch): numpy 2 calls ``__array__(dtype, copy=...)``
    # (``np.array(t)`` passes copy=False first); the torch signature has no
    # ``copy`` and numpy warns (DeprecationWarning) on every conversion.
    tensor_array = torch.Tensor.__array__

    def array_with_copy(
        self: torch.Tensor, dtype: Any = None, copy: bool | None = None
    ) -> np.ndarray:
        out = tensor_array(self, dtype)
        return out.copy() if copy else out

    torch.Tensor.__array__ = array_with_copy

    # BACKEND DIFFERENCE (torch): `np.asarray(x)` of a tensor on a GPU copies it
    # to the host, as JAX does; torch refuses ("can't convert cuda tensor").
    to_array = torch.Tensor.__array__

    functorch = torch._C._functorch

    def host_array(self: torch.Tensor, *args: Any, **kwargs: Any) -> np.ndarray:
        # A tensor a derivative transform has wrapped (lifted into a grad that
        # it does not depend on) has no storage: numpy takes its value, the
        # derivative is dropped anyway. A vmap wrapper is kept (its shape).
        while functorch.is_functorch_wrapped_tensor(self) and not (
            functorch.is_batchedtensor(self)
        ):
            self = functorch.get_unwrapped(self)
        if self.device.type != "cpu":
            self = self.detach().cpu()
        try:
            return to_array(self, *args, **kwargs)
        except RuntimeError as error:
            # BACKEND DIFFERENCE (torch): inside a torch.func.grad, even a
            # tensor made from nothing it differentiates has no storage for
            # numpy (JAX converts such concrete values); its elements read.
            if "doesn't have storage" not in str(error):
                raise
            out = np.array(self.tolist(), dtype=_NUMPY_DTYPES.get(self.dtype))
            return out if not args or args[0] is None else out.astype(args[0])

    torch.Tensor.__array__ = host_array
    torch.Tensor._scimba_numpy_operands = True


# --------------------------------------------------------------------- pytrees
# JAX semantics on top of torch.utils._pytree. One difference is absorbed here:
# torch treats None as a leaf, JAX as an empty subtree (no leaf). Fields left to
# None are common in scimba pytrees, so every tree function below skips them.


class TreeDef:
    """Tree structure with the semantics of a JAX treedef.

    Two differences with ``torch.utils._pytree`` are absorbed: ``None`` is an
    empty subtree (no leaf), and dict keys are sorted (torch keeps the
    insertion order, so two dicts built in different orders had different
    structures, which torch's scan refused as a changing carry). Equality and
    hash compare the structure and the static data of each node.
    """

    __slots__ = ("_hash", "_node", "num_leaves")

    def __init__(self, node: tuple, num_leaves: int) -> None:
        self._node = node
        self.num_leaves = num_leaves
        self._hash: int | None = None

    def unflatten(self, leaves: Any) -> Any:
        """Rebuild the tree from its leaves.

        Args:
            leaves: leaves in flattening order.

        Returns:
            The tree.
        """
        return _build(self._node, iter(leaves))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TreeDef) and self._node == other._node

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(_freeze(self._node))
        return self._hash

    def __repr__(self) -> str:
        return f"TreeDef({self._node!r})"


_LEAF = ("leaf",)
_NONE = ("none",)


def _freeze(value: Any) -> Any:
    """A hashable stand-in for node data (dicts and lists of aux_data)."""
    if isinstance(value, dict):
        return ("dict", tuple(sorted((repr(k), _freeze(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_freeze(v) for v in value))
    try:
        hash(value)
    except TypeError:
        return ("unhashable", id(value))
    return value


def _flatten(x: Any, is_leaf: Any, leaves: list) -> tuple:
    if is_leaf is not None and is_leaf(x):
        leaves.append(x)
        return _LEAF
    if x is None:
        return _NONE
    t = type(x)
    if t is tuple or t is list:
        return (t.__name__, None, tuple(_flatten(c, is_leaf, leaves) for c in x))
    if t is dict:
        keys = tuple(sorted(x))
        return ("dict", keys, tuple(_flatten(x[k], is_leaf, leaves) for k in keys))
    if isinstance(x, tuple):
        # ``hasattr(t, "_fields")`` graph-breaks dynamo on a class without a
        # source (torch 2.10, e.g. ``type()`` of a namedtuple built in traced
        # code); plain attribute access is constant-folded there, and a tuple
        # subclass without ``_fields`` (``torch.Size``) raises AttributeError
        try:
            fields = t._fields
        except AttributeError:
            fields = None
        if isinstance(fields, tuple):
            return ("namedtuple", t, tuple(_flatten(c, is_leaf, leaves) for c in x))
    entry = _pytree.SUPPORTED_NODES.get(t)
    if entry is not None:
        children, context = entry.flatten_fn(x)
        return (
            "custom",
            (t, context),
            tuple(_flatten(c, is_leaf, leaves) for c in children),
        )
    leaves.append(x)
    return _LEAF


def _build(node: tuple, leaves: Any) -> Any:
    kind = node[0]
    if kind == "leaf":
        return next(leaves)
    if kind == "none":
        return None
    children = [_build(c, leaves) for c in node[2]]
    if kind == "tuple":
        return tuple(children)
    if kind == "list":
        return children
    if kind == "dict":
        return dict(zip(node[1], children, strict=True))
    if kind == "namedtuple":
        return node[1](*children)
    t, context = node[1]
    return _pytree.SUPPORTED_NODES[t].unflatten_fn(children, context)


def tree_flatten(tree: Any, is_leaf: Any = None) -> tuple[list, TreeDef]:
    """Leaves and structure of a pytree (``jax.tree_util.tree_flatten``).

    Args:
        tree: pytree.
        is_leaf: predicate stopping the descent.

    Returns:
        ``(leaves, treedef)``.
    """
    leaves: list = []
    node = _flatten(tree, is_leaf, leaves)
    return leaves, TreeDef(node, len(leaves))


def tree_unflatten(treedef: TreeDef, leaves: Any) -> Any:
    """Pytree from a structure and leaves (``jax.tree_util.tree_unflatten``).

    Args:
        treedef: structure.
        leaves: leaves in flattening order.

    Returns:
        The pytree.
    """
    return treedef.unflatten(leaves)


def tree_leaves(tree: Any, is_leaf: Any = None) -> list:
    """Leaves of a pytree (``jax.tree_util.tree_leaves``).

    Args:
        tree: pytree.
        is_leaf: predicate stopping the descent.

    Returns:
        The leaves.
    """
    return tree_flatten(tree, is_leaf)[0]


def tree_structure(tree: Any, is_leaf: Any = None) -> TreeDef:
    """Structure of a pytree (``jax.tree_util.tree_structure``).

    Args:
        tree: pytree.
        is_leaf: predicate stopping the descent.

    Returns:
        The structure.
    """
    return tree_flatten(tree, is_leaf)[1]


def tree_map(f: Any, tree: Any, *rest: Any, is_leaf: Any = None) -> Any:
    """Apply ``f`` leafwise to pytrees of one structure (``jax.tree_util.tree_map``).

    Args:
        f: function of one leaf of each tree.
        tree: pytree giving the structure.
        *rest: pytrees of the same structure.
        is_leaf: predicate stopping the descent.

    Returns:
        The mapped pytree.

    Raises:
        ValueError: the trees have different structures.
    """
    leaves, treedef = tree_flatten(tree, is_leaf)
    others = []
    for r in rest:
        r_leaves, r_def = tree_flatten(r, is_leaf)
        if r_def != treedef:
            raise ValueError(f"tree_map: structures differ: {treedef} and {r_def}")
        others.append(r_leaves)
    return treedef.unflatten([f(*xs) for xs in zip(leaves, *others, strict=True)])


def register_pytree_node_class(cls: type) -> type:
    """Register a class following the JAX pytree protocol (tree_flatten / unflatten).

    Args:
        cls: class whose ``tree_flatten()`` returns ``(children, aux_data)`` and
            whose classmethod ``tree_unflatten(aux_data, children)`` rebuilds it.

    Returns:
        ``cls``.
    """

    def flatten(obj: Any) -> tuple[list, Any]:
        children, aux = obj.tree_flatten()  # once: flattening is not free
        return list(children), aux

    if cls not in _pytree.SUPPORTED_NODES:
        _pytree.register_pytree_node(
            cls,
            flatten,
            lambda children, aux: cls.tree_unflatten(aux, tuple(children)),
            serialized_type_name=f"{cls.__module__}.{cls.__qualname__}",
        )
    return cls


def register_pytree_node(cls: type, flatten_func: Any, unflatten_func: Any) -> None:
    """Register a class by its two functions (``jax.tree_util.register_pytree_node``).

    Args:
        cls: The class.
        flatten_func: ``obj -> (children, aux_data)``.
        unflatten_func: ``(aux_data, children) -> obj``.
    """

    def flatten(obj: Any) -> tuple[list, Any]:
        children, aux = flatten_func(obj)
        return list(children), aux

    if cls not in _pytree.SUPPORTED_NODES:
        _pytree.register_pytree_node(
            cls,
            flatten,
            lambda children, aux: unflatten_func(aux, tuple(children)),
            serialized_type_name=f"{cls.__module__}.{cls.__qualname__}",
        )


def is_array(x: Any) -> bool:
    """Whether ``x`` is an array of this backend.

    Args:
        x: value to test.

    Returns:
        True for a torch tensor.
    """
    return isinstance(x, torch.Tensor)


def ravel(tree: Any) -> tuple[torch.Tensor, Any]:
    """Pytree of arrays as one flat vector (``jax.flatten_util.ravel_pytree``).

    As in JAX, the leaves are promoted to a common dtype in the vector and
    cast back to their own dtype by ``unravel``; leaves of a single dtype are
    not cast back (a scaled vector of integer leaves comes back as floats).

    Args:
        tree: pytree of arrays.

    Returns:
        ``(flat, unravel)``, where ``unravel(flat)`` rebuilds the pytree.
    """
    leaves, treedef = tree_flatten(tree)
    leaves = [_torch_numpy.asarray(leaf) for leaf in leaves]
    if not leaves:
        return torch.zeros(0), lambda flat: treedef.unflatten([])
    dtype = _torch_numpy.result_type(*leaves)
    shapes = [leaf.shape for leaf in leaves]
    dtypes = [leaf.dtype for leaf in leaves]
    sizes = [leaf.numel() for leaf in leaves]
    flat = torch.cat([leaf.reshape(-1).to(dtype) for leaf in leaves])

    single = builtins.all(d == dtype for d in dtypes)

    def unravel(vector: torch.Tensor) -> Any:
        parts = torch.split(vector, sizes)
        return treedef.unflatten(
            [
                p.reshape(s) if single else p.reshape(s).to(d)
                for p, s, d in zip(parts, shapes, dtypes, strict=True)
            ]
        )

    return flat, unravel


class _AtIndexer:
    """``at(x)[index]``: the target of a functional update."""

    def __init__(self, x: torch.Tensor) -> None:
        self._x = x

    def __getitem__(self, index: Any) -> "_AtRef":
        return _AtRef(self._x, index)


class _AtRef:
    """Functional updates of ``x[index]``, with the semantics of ``x.at[index]``.

    The targeted entries are found by applying ``index`` to the flat positions
    of ``x``, so every index form (ints, slices, arrays, masks, ``None``,
    ``...``) behaves as in indexing, and repeated positions accumulate in
    ``add``/``multiply`` as in JAX.
    """

    def __init__(self, x: torch.Tensor, index: Any) -> None:
        self._x = x
        self._index = index

    def _integer_index(self) -> tuple | None:
        """The index as a tuple of integer tensors when it is only that, else None.

        The common form (gather-like indices, as in an assembly scatter) goes to
        ``index_put`` directly; the positions of every entry of ``x`` (the
        general route, an ``arange`` of its size) are then never built.
        """
        index = self._index if type(self._index) is tuple else (self._index,)
        if len(index) > self._x.ndim:
            return None
        out = []
        for i in index:
            if type(i) is int:
                i = torch.tensor(i, device=self._x.device)
            elif isinstance(i, np.ndarray):
                # as a tensor first: dynamo traces a numpy array as one
                i = _torch_numpy.asarray(i).to(self._x.device)
            if not isinstance(i, torch.Tensor) or i.is_floating_point():
                return None
            if i.dtype == torch.bool or i.is_complex():
                return None
            out.append(i)
        return tuple(out)

    def _values(self, values: Any) -> torch.Tensor:
        return torch.as_tensor(values, device=self._x.device).to(self._x.dtype)

    def _put(self, values: Any, accumulate: bool, mode: Any) -> torch.Tensor | None:
        """``index_put`` on an integer index, or None for the general route.

        ``mode="drop"`` drops out-of-bounds updates, as JAX does: ``x`` is
        padded by one entry along every indexed axis, an index out of bounds
        (after the wrap of negative ones) points at the pad, and the pad is cut
        from the result. Without it, torch raises on an index out of bounds.
        """
        index = self._integer_index()
        if index is None:
            return None
        x, vals = self._x, self._values(values)
        if mode != "drop":
            return x.index_put(index, vals, accumulate=accumulate)
        moved = []
        for axis, i in enumerate(index):
            size = x.shape[axis]
            i = torch.where(i < 0, i + size, i)
            moved.append(torch.where((i >= 0) & (i < size), i, size))
        pad = []
        for axis in reversed(range(x.ndim)):
            pad += [0, 1 if axis < len(index) else 0]
        padded = torch.nn.functional.pad(x, pad)
        out = padded.index_put(tuple(moved), vals, accumulate=accumulate)
        return out[tuple(slice(0, x.shape[a]) for a in range(len(index)))]

    def _positions_and_values(self, values: Any) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._x
        pos = torch.arange(x.numel(), device=x.device).reshape(x.shape)[self._index]
        vals = torch.as_tensor(values, device=x.device).to(x.dtype)
        return pos.reshape(-1), torch.broadcast_to(vals, pos.shape).reshape(-1)

    def get(self, **_: Any) -> torch.Tensor:
        """``x[index]``."""
        return self._x[self._index]

    def set(self, values: Any, mode: Any = None, **_: Any) -> torch.Tensor:
        """Copy of ``x`` with ``x[index] = values`` (``mode="drop"``: see ``_put``)."""
        out = self._put(values, False, mode)
        if out is not None:
            return out
        pos, vals = self._positions_and_values(values)
        return self._x.reshape(-1).index_put((pos,), vals).reshape(self._x.shape)

    def add(self, values: Any, mode: Any = None, **_: Any) -> torch.Tensor:
        """Copy of ``x`` with ``x[index] += values`` (repeated indices accumulate)."""
        out = self._put(values, True, mode)
        if out is not None:
            return out
        pos, vals = self._positions_and_values(values)
        flat = self._x.reshape(-1).index_put((pos,), vals, accumulate=True)
        return flat.reshape(self._x.shape)

    def _reduce(self, values: Any, reduce: str) -> torch.Tensor:
        pos, vals = self._positions_and_values(values)
        flat = self._x.reshape(-1).scatter_reduce(
            0, pos, vals, reduce=reduce, include_self=True
        )
        return flat.reshape(self._x.shape)

    def multiply(self, values: Any, **_: Any) -> torch.Tensor:
        """Copy of ``x`` with ``x[index] *= values``."""
        return self._reduce(values, "prod")

    def min(self, values: Any, **_: Any) -> torch.Tensor:
        """Copy of ``x`` with ``x[index] = minimum(x[index], values)``."""
        return self._reduce(values, "amin")

    def max(self, values: Any, **_: Any) -> torch.Tensor:
        """Copy of ``x`` with ``x[index] = maximum(x[index], values)``."""
        return self._reduce(values, "amax")


def at(x: torch.Tensor) -> _AtIndexer:
    """Functional update helper: ``at(x)[idx].set(v)`` behaves as ``x.at[idx].set(v)``.

    Args:
        x: tensor to update.

    Returns:
        The indexer.
    """
    return _AtIndexer(x)


# ------------------------------------------------------------ transformations
# Same signatures as the JAX transformations; the differences with torch.func
# are absorbed here (argument names, output order, keyword arguments).


def _not_implemented(name: str) -> Any:
    def f(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"scimba.{name} (torch) is not implemented yet")

    f.__name__ = name
    f.__doc__ = f"``scimba.{name}``: not implemented on torch yet."
    return f


def _top_tuple(axes: Any) -> Any:
    return tuple(axes) if isinstance(axes, list) else axes


class _Empty:
    """Stand-in for None inside torch.func: a pytree node without leaves.

    torch.func treats None as a leaf and refuses it; JAX treats it as an empty
    subtree. Arguments and outputs cross the transformations with None
    replaced by this node, and the user function sees None again.
    """

    __slots__ = ()


_EMPTY = _Empty()
_pytree.register_pytree_node(
    _Empty,
    lambda _: ([], None),
    lambda _children, _context: _EMPTY,
    serialized_type_name="scimba._backends._torch._Empty",
)


def _hide(tree: Any) -> Any:
    """Arguments as torch.func takes them: None as a leafless node, numpy as tensors.

    JAX transformations accept numpy arrays as inputs (converted implicitly);
    torch.func refuses them.
    """
    leaves, spec = _pytree.tree_flatten(tree)
    if not builtins_any(
        leaf is None or isinstance(leaf, np.ndarray) or type(leaf) is float
        for leaf in leaves
    ):
        return tree
    return _pytree.tree_unflatten(
        [
            _EMPTY
            if v is None
            # asarray, not torch.as_tensor: on a numpy array as_tensor uses
            # from_numpy, which ignores the default device and would put
            # the constant on the CPU while the rest is on cuda
            else (
                _torch_numpy.asarray(v)
                if isinstance(v, np.ndarray)
                # a Python float, which JAX takes as an array and torch refuses
                else _torch_numpy.asarray(v)
                if type(v) is float
                else v
            )
            for v in leaves
        ],
        spec,
    )


def _restore(tree: Any) -> Any:
    def is_empty(x: Any) -> bool:
        return isinstance(x, _Empty)

    leaves, spec = _pytree.tree_flatten(tree, is_leaf=is_empty)
    if not builtins_any(is_empty(leaf) for leaf in leaves):
        return tree
    return _pytree.tree_unflatten([None if is_empty(v) else v for v in leaves], spec)


def _wrap(fun: Any) -> Any:
    """``fun`` as torch.func sees it: None restored on entry, hidden on exit."""

    def inner(*args: Any, **kwargs: Any) -> Any:
        return _hide(fun(*_restore(args), **_restore(kwargs)))

    return inner


def _expose(transformed: Any) -> Any:
    """A transformed function as the user sees it: None hidden in, restored out."""

    def outer(*args: Any, **kwargs: Any) -> Any:
        return _restore(transformed(*_hide(args), **_hide(kwargs)))

    return outer


def vmap(
    fun: Any,
    in_axes: Any = 0,
    out_axes: Any = 0,
    axis_name: Any = None,
    axis_size: int | None = None,
    spmd_axis_name: Any = None,
) -> Any:
    """Vectorize ``fun`` over the axes ``in_axes`` of its arguments (``jax.vmap``).

    As in JAX, keyword arguments are mapped over their axis 0. Random draws
    must go through explicit keys: torch's global generator is refused
    (``randomness="error"``).

    Args:
        fun: function to vectorize.
        in_axes: axis of each positional argument (int, None or pytree prefix).
        out_axes: axis of the outputs in the result.
        axis_name: collective axis name (unused on torch).
        axis_size: batch size when no argument is mapped (not supported).
        spmd_axis_name: unused on torch.

    Returns:
        The vectorized function.

    Raises:
        NotImplementedError: ``axis_size`` is given.
    """
    if axis_size is not None:
        raise NotImplementedError("scimba.vmap(axis_size=...) (torch)")
    in_axes = _top_tuple(in_axes)

    def mapped(*args: Any, **kwargs: Any) -> Any:
        if _LoweredLevels.unwrapping:
            # a dead wrapper batched by torch.func hides under a live one
            args, kwargs = _unwrap_dead((args, kwargs))
        if _empty_batch(in_axes, args, kwargs):
            return _empty_map(fun, in_axes, out_axes, args, kwargs)
        try:
            return vectorized(*args, **kwargs)
        except _SequentialVmapError:
            # BACKEND DIFFERENCE (torch): a loop whose length depends on the
            # data (a Krylov solve) cannot be vmapped by torch; JAX runs it
            # until every element is done. The batch runs one element at a time.
            return _sequential_map(fun, in_axes, out_axes, args, kwargs)

    torch_out_axes = _out_axes_for_torch(out_axes)

    def vectorized(*args: Any, **kwargs: Any) -> Any:
        return _unbatched_outputs(batched(*args, **kwargs), out_axes)

    def batched(*args: Any, **kwargs: Any) -> Any:
        if isinstance(in_axes, tuple) and len(in_axes) != len(args):
            raise ValueError(
                f"vmap in_axes has {len(in_axes)} entries for {len(args)} arguments"
            )
        axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)
        mapped_at = [i for i, axis in enumerate(axes) if axis is not None]
        if not kwargs and 0 < len(mapped_at) < len(args):
            # BACKEND DIFFERENCE (torch): an argument with in_axes=None is
            # captured by closure instead of crossing torch.func, which
            # flattens and rebuilds every argument several times (a whole
            # scheme, under torch.compile: most of the trace time).
            def closed(*mapped_args: Any) -> Any:
                full = list(args)
                for i, value in zip(mapped_at, mapped_args, strict=True):
                    full[i] = value
                return fun(*full)

            return _restore(
                torch.func.vmap(
                    _wrap(closed),
                    in_dims=tuple(axes[i] for i in mapped_at),
                    out_dims=torch_out_axes,
                    randomness="error",
                )(*_hide(tuple(args[i] for i in mapped_at)))
            )
        if not kwargs:
            return _restore(
                torch.func.vmap(
                    _wrap(fun),
                    in_dims=axes,
                    out_dims=torch_out_axes,
                    randomness="error",
                )(*_hide(args))
            )

        def packed(a: tuple, kw: dict) -> Any:
            return fun(*a, **kw)

        return _restore(
            torch.func.vmap(
                _wrap(packed),
                in_dims=(axes, 0),
                out_dims=torch_out_axes,
                randomness="error",
            )(*_hide((args, kwargs)))
        )

    return mapped


def _out_axes_for_torch(out_axes: Any) -> Any:
    """``out_axes`` with ``None`` as 0 (see :func:`_unbatched_outputs`)."""
    if out_axes is None:
        return 0
    if isinstance(out_axes, (tuple, list)):
        return type(out_axes)(0 if a is None else a for a in out_axes)
    return out_axes


def _unbatched_outputs(out: Any, out_axes: Any) -> Any:
    """The outputs mapped with ``None`` taken back as one element.

    BACKEND DIFFERENCE (torch): torch refuses ``out_dims=None`` for an output
    batched by an outer vmap ("can not return a BatchedTensor when out_dim is
    None"), which JAX accepts. Such an output is mapped on axis 0 (a broadcast
    view, not a copy) and its first element taken. Unlike JAX, an output
    that does vary along the batch is not refused: its first element is kept.

    Args:
        out: the vmap result, computed with :func:`_out_axes_for_torch`.
        out_axes: the axes asked for.

    Returns:
        The result with the ``None`` outputs unbatched.
    """

    def first(tree: Any) -> Any:
        return tree_map(lambda leaf: leaf[0], tree)

    if out_axes is None:
        return first(out)
    if isinstance(out_axes, (tuple, list)) and builtins_any(
        a is None for a in out_axes
    ):
        return type(out)(
            first(o) if a is None else o for o, a in zip(out, out_axes, strict=True)
        )
    return out


def _parse_gufunc_signature(signature: str) -> tuple[list, list]:
    """Core dimension names of the inputs and outputs of ``"(n),(n)->(),(m)"``."""

    def groups(side: str) -> list:
        return [
            tuple(name.strip() for name in group.split(",") if name.strip())
            for group in side.strip()[1:-1].split("),(")
        ]

    inputs, outputs = signature.replace(" ", "").split("->")
    return groups(inputs), groups(outputs)


def vectorize(
    pyfunc: Any, *, excluded: Any = frozenset(), signature: str | None = None
) -> Any:
    """``jnp.vectorize``: ``pyfunc`` on core dimensions, mapped over the others.

    The loop dimensions of the arguments are broadcast together, flattened to
    one axis and mapped with :func:`vmap`; the outputs get them back in front
    of their core dimensions.

    Args:
        pyfunc: function of arrays with the core shapes of ``signature``.
        excluded: positions or names of the arguments passed as they are.
        signature: generalized ufunc signature, e.g. ``"(n)->()"``; scalar
            cores when None.

    Returns:
        The vectorized function; it raises ``TypeError`` when the signature
        does not have one core per mapped argument.
    """

    @functools.wraps(pyfunc)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        static_kwargs = {k: v for k, v in kwargs.items() if k in excluded}
        dynamic_kwargs = {k: v for k, v in kwargs.items() if k not in excluded}
        positions = [i for i in range(len(args)) if i not in excluded]
        names = list(dynamic_kwargs)
        values = [_torch_numpy.asarray(args[i]) for i in positions] + [
            _torch_numpy.asarray(dynamic_kwargs[k]) for k in names
        ]
        if signature is None:
            cores = [()] * len(values)
        else:
            cores = _parse_gufunc_signature(signature)[0]
            if len(cores) != len(values):
                raise TypeError(
                    f"vectorize signature {signature!r} has {len(cores)} inputs, "
                    f"got {len(values)}"
                )
        loops = [tuple(v.shape[: v.ndim - len(core)]) for v, core in zip(values, cores)]
        loop_shape = tuple(torch.broadcast_shapes(*loops)) if loops else ()

        def call(*flat: Any) -> Any:
            full = list(args)
            for i, value in zip(positions, flat[: len(positions)]):
                full[i] = value
            kw = dict(static_kwargs)
            kw.update(zip(names, flat[len(positions) :]))
            return pyfunc(*full, **kw)

        if not loop_shape:
            return call(*values)
        size = math.prod(loop_shape)
        flat = [
            v.broadcast_to(loop_shape + tuple(v.shape[v.ndim - len(core) :])).reshape(
                (size, *v.shape[v.ndim - len(core) :])
            )
            for v, core in zip(values, cores)
        ]
        out = vmap(call)(*flat)
        return tree_map(lambda leaf: leaf.reshape(loop_shape + leaf.shape[1:]), out)

    return wrapped


_torch_numpy.vectorize = vectorize


def _mapped_leaves(in_axes: Any, args: tuple, kwargs: dict) -> list:
    """``(leaf, axis)`` for every mapped leaf of a vmap call (int axes only)."""
    axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)
    out = [
        (leaf, axis)
        for arg, axis in zip(args, axes, strict=False)
        if isinstance(axis, int)
        for leaf in tree_leaves(arg)
    ]
    return out + [(leaf, 0) for leaf in tree_leaves(kwargs)]


def _empty_batch(in_axes: Any, args: tuple, kwargs: dict) -> bool:
    """Whether the mapped axis has length zero."""
    return builtins.any(
        isinstance(leaf, (torch.Tensor, np.ndarray)) and leaf.shape[axis] == 0
        for leaf, axis in _mapped_leaves(in_axes, args, kwargs)
    )


def _empty_map(fun: Any, in_axes: Any, out_axes: Any, args: tuple, kwargs: dict) -> Any:
    """``vmap`` over an empty batch, as JAX: empty outputs of the right shapes.

    BACKEND DIFFERENCE (torch): an op without a batching rule loops over the
    batch, and reads element 0 of an empty one. ``fun`` runs once on zeros
    shaped like one element; its outputs come back with a zero-length axis.
    """
    axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)

    def element(leaf: Any, axis: int) -> Any:
        t = _torch_numpy.asarray(leaf)
        shape = list(t.shape)
        del shape[axis]
        return torch.zeros(shape, dtype=t.dtype, device=t.device)

    args_0 = [
        arg if axis is None else tree_map(lambda leaf, a=axis: element(leaf, a), arg)
        for arg, axis in zip(args, axes, strict=True)
    ]
    kwargs_0 = tree_map(lambda leaf: element(leaf, 0), kwargs)
    out = fun(*args_0, **kwargs_0)

    def empty(leaf: Any, axis: int) -> torch.Tensor:
        t = _torch_numpy.asarray(leaf)
        return t.unsqueeze(axis).narrow(axis, 0, 0)

    if isinstance(out_axes, int):
        return tree_map(lambda leaf: empty(leaf, out_axes), out)
    return type(out)(
        tree_map(lambda leaf, a=axis: empty(leaf, a), part)
        for axis, part in zip(out_axes, out, strict=True)
    )


class _SequentialVmapError(Exception):
    """Raised inside a vmap that torch cannot vectorise (see :func:`while_loop`)."""


def _sequential_map(
    fun: Any, in_axes: Any, out_axes: Any, args: tuple, kwargs: dict
) -> Any:
    """``vmap(fun, in_axes, out_axes)(*args, **kwargs)`` as a Python loop."""
    axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(args)
    if not all(axis is None or isinstance(axis, int) for axis in axes):
        raise NotImplementedError("scimba.vmap fallback (torch): pytree in_axes")
    sizes = {
        _torch_numpy.asarray(leaf).shape[axis]
        for arg, axis in zip(args, axes, strict=True)
        if axis is not None
        for leaf in tree_leaves(arg)
    } | {_torch_numpy.asarray(leaf).shape[0] for leaf in tree_leaves(kwargs)}
    if len(sizes) != 1:
        raise ValueError(f"scimba.vmap: inconsistent mapped sizes {sorted(sizes)}")
    (n,) = sizes
    outs = []
    for k in range(n):
        args_k = [
            arg
            if axis is None
            else tree_map(
                lambda leaf, a=axis: _torch_numpy.asarray(leaf).select(a, k), arg
            )
            for arg, axis in zip(args, axes, strict=True)
        ]
        kwargs_k = tree_map(lambda leaf: _torch_numpy.asarray(leaf)[k], kwargs)
        outs.append(fun(*args_k, **kwargs_k))

    def stack(axis: int, *leaves: Any) -> torch.Tensor:
        return torch.stack([_torch_numpy.asarray(leaf) for leaf in leaves], dim=axis)

    if isinstance(out_axes, int):
        return tree_map(lambda *leaves: stack(out_axes, *leaves), *outs)
    return type(outs[0])(
        tree_map(lambda *leaves, a=axis: stack(a, *leaves), *parts)
        for axis, parts in zip(out_axes, zip(*outs, strict=True), strict=True)
    )


def _closing_over_others(fun: Any, argnums: Any, build: Any) -> Any:
    """``build(fun, argnums)``, with the other arguments bound by closure.

    BACKEND DIFFERENCE (torch): torch.func flattens and rebuilds every argument
    of a transformation, differentiated or not. A model or scheme passed next
    to the point (``f(model, x, mu)`` differentiated in ``x``) was flattened and
    rebuilt at every call, which under torch.compile is most of the trace time
    (FEM: 528 of 768 pytree flattenings in one cell assembly).

    Args:
        fun: function to transform.
        argnums: differentiated position(s), as in JAX.
        build: ``(fun, argnums) -> transformed function``.

    Returns:
        The transformed function.
    """
    argnums = _top_tuple(argnums)
    single = isinstance(argnums, int)
    nums = (argnums,) if single else tuple(argnums)
    whole = build(fun, argnums)

    def transformed(*args: Any, **kwargs: Any) -> Any:
        n = len(args)
        kept = tuple(i % n for i in nums)
        if len(set(kept)) == n:
            return whole(*args, **kwargs)

        def closed(*kept_args: Any, **kw: Any) -> Any:
            full = list(args)
            for i, value in zip(kept, kept_args, strict=True):
                full[i] = value
            return fun(*full, **kw)

        new_nums = 0 if single else tuple(range(len(kept)))
        return build(closed, new_nums)(*(args[i] for i in kept), **kwargs)

    return transformed


def grad(fun: Any, argnums: Any = 0, has_aux: bool = False, **_: Any) -> Any:
    """Gradient of a scalar function (``jax.grad``).

    Args:
        fun: scalar function.
        argnums: argument(s) to differentiate.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        The gradient function (returning ``(grad, aux)`` with ``has_aux``).
    """
    return _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(
            torch.func.grad(_wrap(f), argnums=nums, has_aux=has_aux)
        ),
    )


def value_and_grad(fun: Any, argnums: Any = 0, has_aux: bool = False, **_: Any) -> Any:
    """Value and gradient of a scalar function (``jax.value_and_grad``).

    Args:
        fun: scalar function.
        argnums: argument(s) to differentiate.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        Function returning ``(value, grad)``, or ``((value, aux), grad)``.
    """
    inner = _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(
            torch.func.grad_and_value(_wrap(f), argnums=nums, has_aux=has_aux)
        ),
    )

    def f(*args: Any, **kwargs: Any) -> Any:
        g, value = inner(*args, **kwargs)  # torch returns them the other way round
        return value, g

    return f


def jacrev(fun: Any, argnums: Any = 0, has_aux: bool = False, **_: Any) -> Any:
    """Jacobian by reverse mode (``jax.jacrev``).

    Args:
        fun: function to differentiate.
        argnums: argument(s) to differentiate.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        The Jacobian function.
    """
    batched = _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(
            torch.func.jacrev(_wrap(f), argnums=nums, has_aux=has_aux)
        ),
    )
    rowwise = _rowwise_jacrev(fun, argnums, has_aux)

    def jacobian(*args: Any, **kwargs: Any) -> Any:
        try:
            return batched(*args, **kwargs)
        except _SequentialVmapError:
            return rowwise(*args, **kwargs)

    return jacobian


def _rowwise_jacrev(fun: Any, argnums: Any, has_aux: bool) -> Any:
    """Jacobian by reverse mode, one row at a time.

    BACKEND DIFFERENCE (torch): torch vmaps the pullback over the rows of a
    Jacobian; a loop whose length depends on the data (a Krylov solve in a
    custom_linear_solve rule) cannot be vmapped by torch, so the rows are then
    computed one at a time, as :func:`vmap` does with such a loop.

    Args:
        fun: function to differentiate.
        argnums: argument(s) to differentiate.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        The Jacobian function.
    """
    return _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(
            torch.func.jacrev(_wrap(f), argnums=nums, has_aux=has_aux, chunk_size=1)
        ),
    )


def jacfwd(fun: Any, argnums: Any = 0, has_aux: bool = False, **_: Any) -> Any:
    """Jacobian by forward mode (``jax.jacfwd``).

    Args:
        fun: function to differentiate.
        argnums: argument(s) to differentiate.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        The Jacobian function.
    """
    forward = _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(
            torch.func.jacfwd(
                _wrap(f), argnums=nums, has_aux=has_aux, randomness="error"
            )
        ),
    )
    reverse = _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(
            torch.func.jacrev(_wrap(f), argnums=nums, has_aux=has_aux)
        ),
    )
    rowwise = _rowwise_jacrev(fun, argnums, has_aux)
    transposed = _closing_over_others(
        fun,
        argnums,
        lambda f, nums: _expose(_jacfwd_by_vjps(_wrap(f), nums, has_aux)),
    )

    def jacobian(*args: Any, **kwargs: Any) -> Any:
        try:
            if not torch.compiler.is_compiling():
                try:
                    return transposed(*args, **kwargs)
                except _ForwardModeNeededError:
                    pass
            return forward_or_reverse(*args, **kwargs)
        except _SequentialVmapError:
            # torch vmaps the tangents (see _rowwise_jacrev)
            return rowwise(*args, **kwargs)

    def forward_or_reverse(*args: Any, **kwargs: Any) -> Any:
        # BACKEND DIFFERENCE (torch): while compiling, the same Jacobian by
        # reverse mode. torch.compile 2.14 does not support forward mode over
        # reverse mode ("Nested forward mode AD is not supported"), which the
        # FEM cell assembly does (jacfwd over a weak form with gradients).
        # See notes/runs/double_backend_2026-10-05/probe_fwd_rev.py.
        if torch.compiler.is_compiling():
            return reverse(*args, **kwargs)
        try:
            with _forward_level():
                return forward(*args, **kwargs)
        except _NestedForwardRuleError:
            if _FORWARD_DEPTH[0] == 0:
                raise
            # a custom rule under forward over forward: the same Jacobian by
            # reverse mode, which the outer forward level follows (see jvp)
            return reverse(*args, **kwargs)

    return jacobian


jacobian = jacrev


def hessian(fun: Any, argnums: Any = 0, has_aux: bool = False, **_: Any) -> Any:
    """Hessian of a scalar function (``jax.hessian``).

    BACKEND DIFFERENCE (torch): reverse over reverse. JAX uses forward over
    reverse; in torch 2.9 only ``jacrev(jacrev)`` compiles under ``vmap``
    (forward over forward crashes the compiler), see
    notes/runs/torch_backend_2026-10-03/probe_compile.py.

    Args:
        fun: scalar function.
        argnums: argument(s) to differentiate.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        The Hessian function.
    """

    def build(f: Any, nums: Any) -> Any:
        inner = torch.func.jacrev(_wrap(f), argnums=nums, has_aux=has_aux)
        return _expose(torch.func.jacrev(inner, argnums=nums, has_aux=has_aux))

    return _closing_over_others(fun, argnums, build)


#: Forward-mode levels scimba's own jvp / jacfwd have opened (see custom_jvp).
_FORWARD_DEPTH = [0]


class _NestedForwardRuleError(Exception):
    """A custom_jvp rule reached under two forward levels (see :func:`jvp`)."""


@contextlib.contextmanager
def _forward_level() -> Iterator[None]:
    _FORWARD_DEPTH[0] += 1
    try:
        yield
    finally:
        _FORWARD_DEPTH[0] -= 1


class _ForwardModeNeededError(Exception):
    """Reverse mode cannot stand in for forward mode here (non-float values)."""


def _all_float(tree: Any) -> bool:
    leaves = tree_leaves(tree)
    return bool(leaves) and builtins.all(_is_float(leaf) for leaf in leaves)


def _rows_by_pullback(
    pullback: Any, out_leaves: list, out_def: Any, diff: tuple, single: bool
) -> Any:
    """The Jacobian (``jacfwd`` layout) from a vjp's pullback, one row per output.

    Args:
        pullback: the vjp's pullback, returning one cotangent per argument.
        out_leaves: the outputs' leaves.
        out_def: their structure.
        diff: the differentiated arguments.
        single: one argument (``argnums`` an int).

    Returns:
        The Jacobian tree: the outputs' structure, each leaf the arguments'
        structure (or the one argument's) of ``out.shape + in.shape`` arrays.
    """
    sizes = [o.numel() for o in out_leaves]
    m = builtins.sum(sizes)
    eye = torch.eye(m, device=out_leaves[0].device)
    basis, start = [], 0
    for leaf, size in zip(out_leaves, sizes, strict=True):
        block = eye[:, start : start + size].reshape(m, *leaf.shape)
        basis.append(block.to(leaf.dtype))
        start += size
    rows = torch.func.vmap(pullback)(tree_unflatten(out_def, basis))
    in_leaves, in_def = tree_flatten(diff)
    row_leaves = tree_leaves(rows)
    jacobians, start = [], 0
    for leaf, size in zip(out_leaves, sizes, strict=True):
        pieces = [
            r[start : start + size].reshape((*leaf.shape, *x.shape))
            for r, x in zip(row_leaves, in_leaves, strict=True)
        ]
        per_input = tree_unflatten(in_def, pieces)
        jacobians.append(per_input[0] if single else per_input)
        start += size
    return tree_unflatten(out_def, jacobians)


def _jacfwd_by_vjps(fun: Any, argnums: Any, has_aux: bool = False) -> Any:
    """The forward-mode Jacobian (``jacfwd`` layout), computed in reverse mode.

    BACKEND DIFFERENCE (torch): the transpose of the vjp (see :func:`jvp`) is
    applied by vmap to the basis of the inputs, so the cost still scales with
    the input size, as forward mode; torch's forward mode runs a binary
    operation with one constant operand through Python reference
    implementations (``torch._refs``, 50-100 us each). With no more outputs
    than inputs, the rows instead, by the pullback itself (the jacrev of the
    same vjp): no double backward. Measured 2026-10-24 on the DG cell
    residuals (``jacfwd`` over the test coefficients, one output per input
    basis function), see notes/dual_backend_plan.md.

    Args:
        fun: function, its None values hidden (see :func:`_wrap`).
        argnums: differentiated position(s).
        has_aux: ``fun`` returns ``(value, aux)``; the Jacobian function then
            returns ``(jacobian, aux)``.

    Returns:
        The Jacobian function; it raises :class:`_ForwardModeNeededError` on a
        non-float input or output.
    """
    single = isinstance(argnums, int)
    nums = (argnums,) if single else tuple(argnums)

    def jac(*args: Any) -> Any:
        diff = tuple(args[i] for i in nums)
        if not _all_float(diff):
            raise _ForwardModeNeededError

        def g(*values: Any) -> Any:
            full = list(args)
            for i, value in zip(nums, values, strict=True):
                full[i] = value
            return fun(*full)

        out, pullback, *aux = torch.func.vjp(g, *diff, has_aux=has_aux)
        out_leaves, out_def = tree_flatten(out)
        if not out_leaves or not builtins.all(_is_float(o) for o in out_leaves):
            raise _ForwardModeNeededError
        in_leaves, in_def = tree_flatten(diff)
        sizes = [leaf.numel() for leaf in in_leaves]
        n = builtins.sum(sizes)
        if builtins.sum(o.numel() for o in out_leaves) <= n:
            # No more outputs than inputs: the rows, one backward each (the
            # jacrev of this vjp), cheaper than a double backward per column.
            result = _rows_by_pullback(pullback, out_leaves, out_def, diff, single)
            return (result, aux[0]) if has_aux else result
        zeros = tree_unflatten(out_def, [torch.zeros_like(o) for o in out_leaves])
        _, transpose = torch.func.vjp(pullback, zeros)
        eye = torch.eye(n, device=in_leaves[0].device)
        basis, start = [], 0
        for leaf, size in zip(in_leaves, sizes, strict=True):
            block = eye[:, start : start + size].reshape(n, *leaf.shape)
            basis.append(block.to(leaf.dtype))
            start += size
        columns = torch.func.vmap(lambda t: transpose(t)[0])(
            tree_unflatten(in_def, basis)
        )
        jacobians = []
        for column in tree_leaves(columns):
            pieces, start = [], 0
            for leaf, size in zip(in_leaves, sizes, strict=True):
                piece = column[start : start + size]  # (size, *out_shape)
                piece = torch.movedim(piece, 0, -1).reshape(
                    (*column.shape[1:], *leaf.shape)
                )
                pieces.append(piece)
                start += size
            per_input = tree_unflatten(in_def, pieces)
            jacobians.append(per_input[0] if single else per_input)
        result = tree_unflatten(out_def, jacobians)
        return (result, aux[0]) if has_aux else result

    return jac


def _jvp_by_two_vjps(fun: Any, primals: tuple, tangents: tuple) -> tuple:
    """``(f(x), J t)`` in reverse mode: the vjp of ``u -> J^T u`` at ``t``.

    None when an output is not a float array (reverse mode has no cotangent
    for it).
    """
    out, pullback = torch.func.vjp(fun, *primals)
    if not _all_float(out):
        return None
    zeros = tree_map(torch.zeros_like, out)
    _, transpose = torch.func.vjp(pullback, zeros)
    (tangent_out,) = transpose(tuple(tangents))
    return out, tangent_out


def jvp(fun: Any, primals: Any, tangents: Any, has_aux: bool = False) -> Any:
    """Jacobian-vector product (``jax.jvp``).

    BACKEND DIFFERENCE (torch): a custom_jvp rule under two forward levels
    (forward over forward) is invisible to the outer one in torch, whose
    second derivative then came out ZERO (measured 2026-10-06, a Matern
    kernel's Laplacian); such an inner jvp is computed in reverse mode,
    ``J t`` as the transpose of the vjp, which forward mode does follow.

    Args:
        fun: function to differentiate.
        primals: tuple of arguments.
        tangents: tuple of tangents, same structure as ``primals``.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        ``(out, tangent_out)``, or ``(out, tangent_out, aux)``.

    Raises:
        _NestedForwardRuleError: up to the enclosing jvp, which handles it.
    """
    hidden_primals, hidden_tangents = _hide(tuple(primals)), _hide(tuple(tangents))
    if not has_aux and _all_float(hidden_primals):
        # also while compiling: torch's jvp operator keeps AOTAutograd from
        # caching the compiled program (and forward over reverse does not compile)
        # BACKEND DIFFERENCE (torch): in reverse mode (see _jacfwd_by_vjps):
        # measured 2x on one operation, 7-10x on chains of 20-80
        out = _jvp_by_two_vjps(_wrap(fun), hidden_primals, hidden_tangents)
        if out is not None:
            return _restore(out)
    if torch.compiler.is_compiling():
        # no custom rule runs while compiling, and dynamo refuses the depth
        # counter's mutation inside its jvp operator
        return _restore(
            torch.func.jvp(_wrap(fun), hidden_primals, hidden_tangents, has_aux=has_aux)
        )
    try:
        with _forward_level():
            out = torch.func.jvp(
                _wrap(fun), hidden_primals, hidden_tangents, has_aux=has_aux
            )
    except _NestedForwardRuleError:
        if has_aux or _FORWARD_DEPTH[0] == 0:
            raise
        out = _jvp_by_two_vjps(_wrap(fun), hidden_primals, hidden_tangents)
    return _restore(out)


def vjp(fun: Any, *primals: Any, has_aux: bool = False) -> Any:
    """Vector-Jacobian product (``jax.vjp``).

    Args:
        fun: function to differentiate.
        *primals: arguments.
        has_aux: ``fun`` returns ``(value, aux)``.

    Returns:
        ``(out, vjp_fn)``, or ``(out, vjp_fn, aux)``; ``vjp_fn`` returns a tuple.
    """
    hidden = _hide(primals)
    leaves, spec = _pytree.tree_flatten(hidden)
    frozen = [
        isinstance(leaf, torch.Tensor)
        and not (leaf.is_floating_point() or leaf.is_complex())
        for leaf in leaves
    ]
    if not builtins_any(frozen):
        out, pullback, *aux = torch.func.vjp(_wrap(fun), *hidden, has_aux=has_aux)
        return (_restore(out), _expose(pullback), *_restore(aux))
    # BACKEND DIFFERENCE (torch): torch.func.vjp refuses integer inputs (a
    # scheme's index tables); JAX gives them a float0 cotangent. Only the
    # floating leaves are differentiated, the others get zeros.
    floats = [leaf for leaf, f in zip(leaves, frozen) if not f]

    def partial(*float_leaves: Any) -> Any:
        it = iter(float_leaves)
        full = [leaf if f else next(it) for leaf, f in zip(leaves, frozen)]
        return _wrap(fun)(*_pytree.tree_unflatten(full, spec))

    out, pullback, *aux = torch.func.vjp(partial, *floats, has_aux=has_aux)

    def full_pullback(*cotangents: Any) -> Any:
        it = iter(pullback(*_hide(cotangents)))
        full = [
            torch.zeros_like(leaf) if f else next(it) for leaf, f in zip(leaves, frozen)
        ]
        return _restore(tuple(_pytree.tree_unflatten(full, spec)))

    return (_restore(out), full_pullback, *_restore(aux))


def linearize(fun: Any, *primals: Any) -> Any:
    """Value and linearized function at ``primals`` (``jax.linearize``).

    BACKEND DIFFERENCE (torch): the value and the graph of ``u -> J^T u``
    once, then one backward through it per product (reverse mode, as
    :func:`jvp`); a forward-mode ``jvp`` per product otherwise (non-float
    arguments or outputs, or while compiling). ``torch.func.linearize`` is
    not used: it traces with storage-less tensors
    (no numpy, no forward mode inside) and, measured 2026-10-06, its constant
    folding returned a ZERO jvp on a method-of-fundamental-solutions residual.

    Args:
        fun: function to linearize.
        *primals: arguments.

    Returns:
        ``(out, jvp_fn)``.
    """
    hidden = _hide(primals)
    if _all_float(hidden) and not torch.compiler.is_compiling():
        # The graph of u -> J^T u built once at the point; each product is one
        # backward through it (the vjp of that linear map), as `jvp` does in
        # reverse mode, without running `fun` again. Per product before, a
        # forward-mode jvp re-ran the whole function.
        out, pullback = torch.func.vjp(_wrap(fun), *hidden)
        if _all_float(out):
            _, transpose = torch.func.vjp(pullback, tree_map(torch.zeros_like, out))

            def push_reverse(*tangents: Any) -> Any:
                (tangent_out,) = transpose(tuple(tangents))
                return tangent_out

            return _restore(out), _expose(push_reverse)
    out = _wrap(fun)(*hidden)

    def push(*tangents: Any) -> Any:
        return torch.func.jvp(_wrap(fun), tuple(hidden), tuple(tangents))[1]

    return _restore(out), _expose(push)


def linear_transpose(fun: Any, *primals: Any, **_: Any) -> Any:
    """Transpose of a linear function (``jax.linear_transpose``).

    The transpose of a linear map is its vector-Jacobian product at any
    point; it is taken at zeros shaped like ``primals`` (arrays or objects
    with ``shape`` and ``dtype``, as ``jax.ShapeDtypeStruct``).

    Args:
        fun: linear function.
        *primals: example arguments giving shapes and dtypes.

    Returns:
        Function mapping a cotangent to the tuple of transposed values.
    """

    def zeros(p: Any) -> torch.Tensor:
        d = p.dtype if isinstance(p.dtype, torch.dtype) else _torch_numpy.dtype(p.dtype)
        return torch.zeros(tuple(p.shape), dtype=d, device=getattr(p, "device", None))

    points = tuple(tree_map(zeros, p) for p in primals)
    point_leaves, point_def = tree_flatten(points)

    def transpose(cotangent: Any) -> Any:
        if (
            torch._C._functorch.peek_interpreter_stack() is None
            and not torch.compiler.is_compiling()
        ):
            out = _plain_transpose(fun, point_leaves, point_def, cotangent)
            if out is not None:
                return out
        _, pullback = torch.func.vjp(fun, *points)
        return pullback(cotangent)

    return transpose


def _plain_transpose(
    fun: Any, point_leaves: list, point_def: Any, cotangent: Any
) -> Any:
    """:func:`linear_transpose` by the autograd engine, outside any transform.

    BACKEND DIFFERENCE (torch): ``torch.func.vjp`` costs about 140 us of
    bookkeeping per call (its levels and wrappers) over the function itself;
    the engine directly, the same backward formulas, about a third of it.
    Measured 2026-10-24 on the restriction of a Schwarz coarse space and of
    a multigrid level (``restrict_dual``, a linear transpose per call). The
    graph is kept (``create_graph``): the result stays differentiable, as
    the vjp's is.

    Args:
        fun: the linear function.
        point_leaves: the leaves of its zero arguments.
        point_def: their structure.
        cotangent: the cotangent of ``fun``'s output.

    Returns:
        The tuple of transposed values, or None when the engine cannot take
        it (a non-float point or cotangent, an output that does not depend on
        the point): the caller then takes the vjp.
    """
    if not builtins.all(_is_float(leaf) for leaf in point_leaves):
        return None
    ct_leaves = tree_leaves(cotangent)
    if builtins.any(
        not isinstance(c, torch.Tensor)
        or torch._C._functorch.is_functorch_wrapped_tensor(c)
        for c in ct_leaves
    ):
        return None
    inputs = [leaf.detach().requires_grad_() for leaf in point_leaves]
    with torch.enable_grad():
        out = fun(*tree_unflatten(point_def, inputs))
    out_leaves = tree_leaves(out)
    if len(out_leaves) != len(ct_leaves) or not builtins.all(
        isinstance(o, torch.Tensor) and o.requires_grad for o in out_leaves
    ):
        return None
    grads = torch.autograd.grad(
        out_leaves, inputs, ct_leaves, allow_unused=True, create_graph=True
    )
    grads = [
        torch.zeros_like(x) if g is None else g
        for g, x in zip(grads, inputs, strict=True)
    ]
    return tuple(tree_unflatten(point_def, grads))


def checkpoint(fun: Any, **_: Any) -> Any:
    """Rematerialization hint (``jax.checkpoint``).

    BACKEND DIFFERENCE (torch): the function is returned unchanged (same
    values and gradients, no memory saving yet).

    Args:
        fun: function to checkpoint.

    Returns:
        ``fun``.
    """
    return fun


def stop_gradient(x: Any) -> Any:
    """Treat ``x`` (a pytree) as a constant for differentiation.

    Args:
        x: tensor or pytree of tensors.

    Returns:
        ``x`` detached from the graph.
    """
    return tree_map(
        lambda leaf: leaf.detach() if isinstance(leaf, torch.Tensor) else leaf, x
    )


# ------------------------------------------------------ custom differentiation
# Both rules become a torch.autograd.Function usable by torch.func (vmap rule
# generated). Differentiable arguments are flattened into tensors; the
# nondiff_argnums arguments and the tree structures cross as plain objects.


class SymbolicZero:
    """A zero tangent, given to a ``custom_jvp`` rule with ``symbolic_zeros=True``."""

    def __init__(self, like: Any) -> None:
        self.shape = tuple(like.shape)
        self.dtype = like.dtype


def _split_args(args: tuple, nondiff: tuple[int, ...]) -> tuple[dict, list]:
    n = len(args)
    static = {i % n: args[i % n] for i in nondiff}
    return static, [a for i, a in enumerate(args) if i not in static]


def _merge_args(static: dict, diff: list, n: int) -> list:
    it = iter(diff)
    return [static[i] if i in static else next(it) for i in range(n)]


class _Call:
    """What a custom-rule call carries besides its tensors, as one opaque object.

    torch.func rebuilds the pytree arguments of an autograd.Function (dicts,
    lists...): a plain class instance crosses unchanged, so what ``forward``
    records here is what ``setup_context`` and ``backward`` read.
    """

    def __init__(self, rule: Any, static: dict, treedef: Any, n: int) -> None:
        self.rule, self.static, self.treedef, self.n = rule, static, treedef, n
        self.box: dict = {}
        #: Highest torch.func level running at the call, when a grad or a jvp
        #: is one of them (0 otherwise: nothing to hold, see _LoweredLevels).
        functorch = torch._C._functorch
        stack = functorch.get_interpreter_stack() or ()
        differentiating = builtins_any(
            i.key() in (functorch.TransformType.Grad, functorch.TransformType.Jvp)
            for i in stack
        )
        self.level = stack[-1].level() if differentiating else 0

    def run(self, fn: Any, *args: Any) -> Any:
        """``fn(*args)``, a user rule, run with the levels torch.func lowered held.

        Its constants are unwrapped only once the rule is known to need it
        (see _LoweredLevels): a torch call in the mode that does it costs
        about 2 us, measured 2.4 s -> 4.3 s on a gradient through a Krylov
        solve.
        """
        if not self.level:
            return fn(*args)
        # the device of the rule's tensors: with the held levels torch reports
        # the default device as cpu, so it cannot be read back from
        # torch.get_default_device() once the rule runs (see _LoweredLevels)
        device = next(
            (
                leaf.device
                for leaf in tree_leaves(args)
                if isinstance(leaf, torch.Tensor)
            ),
            torch.get_default_device(),
        )
        if not self.rule._unwrap_constants:
            try:
                with _LoweredLevels(self.level, unwrap=False, device=device):
                    return fn(*args)
            except RuntimeError as error:
                if "wrapper == nullptr" not in str(error):
                    raise
                self.rule._unwrap_constants = True
        with _LoweredLevels(self.level, unwrap=True, device=device):
            return fn(*args)


class _LoweredLevels:
    """Holds the torch.func levels a custom rule runs below; unwraps constants.

    BACKEND DIFFERENCE (torch): under ``torch.func.grad`` every tensor created
    inside the function is wrapped at the grad level, constants included
    (``torch.ones(3)``, a quadrature, a connectivity table), where JAX keeps a
    constant concrete. A custom rule runs with that level lowered: a wrapped
    constant it reaches through a closure or a static argument is then
    mistaken for a tensor of the next transform pushed, which takes the same
    level number (a vmap in the rule: "wrapper == nullptr" functorch internal
    assert; a jacrev in the rule: a silently zero Jacobian). The lowered
    level numbers are held here by idle vmap levels, so a transform the rule
    pushes takes a new number and such a constant always fails loudly. With
    ``unwrap``, a grad wrapper whose level is lowered and not a running grad
    or jvp is read through its value in every torch call, as JAX reads a
    constant. A value that truly depends on the differentiated input is not
    supported there either: JAX refuses a custom rule closing over a traced
    value.

    Args:
        level: the highest torch.func level running when the rule was called.
        unwrap: unwrap the constants of the lowered levels.
        device: the device of the rule's tensors, held while the levels are.
    """

    #: ``(level, grad and jvp levels up to it)`` of the unwrapping rules
    #: running, innermost last (read by _Unwrapper; fixed while a rule runs,
    #: since the rule cannot pop those levels).
    unwrapping: list = []

    def __init__(self, level: int, unwrap: bool, device: Any = None) -> None:
        self.level, self.unwrap, self.device = level, unwrap, device
        self.pushed = 0
        self.mode: Any = None
        self._device_mode: Any = None

    def __enter__(self) -> None:
        functorch = torch._C._functorch
        while (functorch.maybe_current_level() or 0) < self.level:
            functorch._vmap_increment_nesting(1, "same")
            self.pushed += 1
        if self.device is not None and self.device.type != "cpu":
            # with the held levels, torch reports the default device as cpu and
            # factory functions (zeros, ones, arange...) would land on the CPU
            # while the rule's tensors are on the device: hold that device on
            # the mode stack (pushed raw: DeviceContext.__enter__ moves it to
            # the bottom of the stack and its __exit__ refuses a nested one)
            from torch.utils._device import DeviceContext

            self._device_mode = DeviceContext(self.device)
            torch.overrides._push_mode(self._device_mode)
        if self.unwrap:
            differentiating = {
                i.level()
                for i in functorch.get_interpreter_stack() or ()
                if i.key()
                in (functorch.TransformType.Grad, functorch.TransformType.Jvp)
            }
            _LoweredLevels.unwrapping.append((self.level, differentiating))
            self.mode = _UnwrapConstants()
            self.mode.__enter__()

    def __exit__(self, *exc: Any) -> None:
        if self.mode is not None:
            self.mode.__exit__(*exc)
            _LoweredLevels.unwrapping.pop()
        if self._device_mode is not None:
            torch.overrides._pop_mode()
            self._device_mode = None
        for _ in range(self.pushed):
            torch._C._functorch._vmap_decrement_nesting()


class _UnwrapConstants(torch.overrides.TorchFunctionMode):
    """Unwraps, in each torch call, the constants of the lowered levels."""

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        unwrap = _Unwrapper()
        args = unwrap.shallow(args)
        if kwargs:
            kwargs = dict(zip(kwargs, unwrap.shallow(kwargs.values()), strict=True))
        return func(*args, **(kwargs or {}))


class _Unwrapper:
    """Unwraps tensors from the grad levels a rule lowered (see _LoweredLevels).

    Only the levels up to the one the rule was called at: a higher level is a
    transform the rule pushed, whose own wrappers torch.func reads after the
    level exited (``autograd.grad`` in a vjp). A negative level is a dead
    wrapper, which torch reads itself.
    """

    def __init__(self) -> None:
        self.lowered, self.differentiating = _LoweredLevels.unwrapping[-1]

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        functorch = torch._C._functorch
        if not functorch.is_functorch_wrapped_tensor(t):
            return t
        level = functorch.maybe_get_level(t)
        if functorch.is_gradtrackingtensor(t):
            if not 0 < level <= self.lowered or level in self.differentiating:
                return t
            return self(functorch.get_unwrapped(t))
        if functorch.is_batchedtensor(t):
            inner = functorch.get_unwrapped(t)
            fixed = self(inner)
            if fixed is inner:
                return t
            return functorch._add_batch_dim(fixed, functorch.maybe_get_bdim(t), level)
        return t

    def shallow(self, values: Any) -> tuple:
        """``values`` with their tensors unwrapped, one list or tuple deep."""
        out = []
        for v in values:
            if isinstance(v, torch.Tensor):
                v = self(v)
            elif isinstance(v, (list, tuple)) and not hasattr(v, "_fields"):
                v = type(v)(self(w) if isinstance(w, torch.Tensor) else w for w in v)
            out.append(v)
        return tuple(out)


def _unwrap_dead(tree: Any) -> Any:
    """The tensors of ``tree`` unwrapped from the grad levels a rule lowered."""
    return _pytree.tree_map_only(torch.Tensor, _Unwrapper(), tree)


def _distinct(outputs: Any, inputs: Any) -> tuple:
    """Outputs copied where they are an input or repeat another output.

    torch refuses to save such a tensor, and a view of an input would make
    autograd follow the view instead of calling the rule.
    """
    seen = list(inputs)  # `is` tests: dynamo does not trace id() on tensors
    out = []
    for t in outputs:
        out.append(t.clone() if builtins_any(t is u for u in seen) else t)
        seen.append(t)
    return tuple(out)


def _copies(tensors: Any) -> list:
    """Copies of a loop body's outputs.

    torch's scan / while_loop refuse an output that aliases an input or another
    output, views included (``unravel`` returns views of one vector); an
    identity test cannot see views, a copy removes every alias. Measured on
    torch 2.14.1.
    """
    return [t.clone() for t in tensors]


def _copying(fun: Any) -> Any:
    """``fun`` with its outputs as copied tensors (see ``_copies``).

    Python numbers become tensors and ``None`` becomes ``_none_mark()``:
    torch.cond refuses a branch returning a float or ``None`` (dynamo), and
    one returning an integer constant (Inductor's lowering). Measured on
    torch 2.14.1.
    """

    def run(*args: Any) -> Any:
        return tree_map(
            lambda t: _none_mark() if t is None else _dynamic_leaf(t).clone(),
            fun(*args),
            is_leaf=_is_none,
        )

    return run


def _none_mark() -> torch.Tensor:
    # an empty 3-d uint8 tensor: no scimba output has this form, and one that
    # did would come back as None and fail where it is used, not silently
    return torch.empty((0, 0, 0), dtype=torch.uint8)


def _is_none(x: Any) -> bool:
    return x is None


def _none_back(tree: Any) -> Any:
    """Inverse of the ``None`` encoding of ``_copying``."""
    return tree_map(
        lambda t: None if t.dtype == torch.uint8 and t.shape == (0, 0, 0) else t,
        tree,
    )


def _is_float(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex())


class _VJPFunction(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(call: _Call, *leaves: Any) -> Any:
        box = call.box
        args = _merge_args(call.static, tree_unflatten(call.treedef, leaves), call.n)
        call.rule._in_fwd += 1
        try:
            out, res = call.run(call.rule.fwd, *args)
        finally:
            call.rule._in_fwd -= 1
        out_leaves, box["out_def"] = tree_flatten(out)
        res_leaves, box["res_def"] = tree_flatten(res)
        box["res_is_tensor"] = [isinstance(r, torch.Tensor) for r in res_leaves]
        box["res_other"] = [r for r in res_leaves if not isinstance(r, torch.Tensor)]
        box["n_out"] = len(out_leaves)
        out_t = [_dynamic_leaf(o) for o in out_leaves]
        res_t = [r for r in res_leaves if isinstance(r, torch.Tensor)]
        return _distinct((*out_t, *res_t), leaves)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple, output: Any) -> None:
        call, *leaves = inputs
        box = call.box
        ctx.rule, ctx.static, ctx.treedef, ctx.box, ctx.run = (
            call.rule,
            call.static,
            call.treedef,
            box,
            call.run,
        )
        ctx.leaf_meta = [(_is_float(leaf), leaf.shape, leaf.dtype) for leaf in leaves]
        out = output[: box["n_out"]]
        res = output[box["n_out"] :]
        ctx.mark_non_differentiable(*res, *[o for o in out if not _is_float(o)])
        ctx.save_for_backward(*out, *res)

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> Any:
        box = ctx.box
        saved = ctx.saved_tensors
        outs, res_t = saved[: box["n_out"]], iter(saved[box["n_out"] :])
        other = iter(box["res_other"])
        res_leaves = [next(res_t) if t else next(other) for t in box["res_is_tensor"]]
        res = tree_unflatten(box["res_def"], res_leaves)
        g = [
            torch.zeros_like(o) if gi is None else gi
            for gi, o in zip(grads[: box["n_out"]], outs, strict=True)
        ]
        g = tree_unflatten(box["out_def"], g)
        statics = [ctx.static[i] for i in sorted(ctx.static)]
        cts = ctx.run(ctx.rule.bwd, *statics, res, g)
        flat = _cotangent_leaves(ctx.treedef, cts)
        # the autograd engine runs the backward with the default device back on
        # cpu: materialize the zero cotangents on the device of the saved tensors
        device = next(
            (
                leaf.device
                for leaf in tree_leaves((outs, g))
                if isinstance(leaf, torch.Tensor)
            ),
            torch.get_default_device(),
        )
        out = [
            (c if c is not None else torch.zeros(shape, dtype=dtype, device=device))
            if is_float
            else None
            for c, (is_float, shape, dtype) in zip(flat, ctx.leaf_meta, strict=True)
        ]
        return (None, *out)


def _cotangent_leaves(treedef: Any, cts: Any) -> list:
    """Cotangent leaves aligned on the differentiable leaves (None: zero)."""
    # object() placeholders, as JAX's backward pass rebuilds a pytree with:
    # code that tells them apart (a scheme skips its preparation) sees the same
    markers = [object() for _ in range(treedef.num_leaves)]
    index = {id(m): i for i, m in enumerate(markers)}
    structure = tree_unflatten(treedef, markers)
    flat: list = [None] * treedef.num_leaves
    for arg, ct in zip(structure, cts, strict=True):
        positions = [index[id(m)] for m in tree_leaves(arg)]
        if ct is None or not positions:
            continue
        values = tree_leaves(ct)
        if len(values) != len(positions):
            raise ValueError(
                "custom_vjp bwd: cotangent structure differs from the argument"
            )
        for p, v in zip(positions, values, strict=True):
            flat[p] = v
    return flat


class custom_vjp:  # noqa: N801  (mirrors jax.custom_vjp)
    """Function with a user-defined vector-Jacobian product (``jax.custom_vjp``).

    ``defvjp(fwd, bwd)``: ``fwd(*args)`` returns ``(out, residuals)`` and
    ``bwd(*nondiff_args, residuals, g)`` the cotangents of the other arguments
    (None for a zero cotangent), as in JAX.

    Args:
        fun: the function.
        nondiff_argnums: positions of the arguments passed as they are.
    """

    def __init__(self, fun: Any, nondiff_argnums: Any = ()) -> None:
        # plain attributes (not functools.update_wrapper): traceable by dynamo
        self.__name__ = getattr(fun, "__name__", type(self).__name__)
        self.__doc__ = fun.__doc__
        self.__wrapped__ = fun
        self.fun = fun
        self.nondiff_argnums = tuple(nondiff_argnums)
        self.fwd: Any = None
        self.bwd: Any = None
        #: Depth of this function's own forward rule running (see __call__).
        self._in_fwd = 0
        #: Its rules reach constants of a lowered level (see _Call.run).
        self._unwrap_constants = False

    def defvjp(self, fwd: Any, bwd: Any, **_: Any) -> None:
        """Set the forward and backward rules.

        Args:
            fwd: forward rule, returning ``(out, residuals)``.
            bwd: backward rule.
        """
        self.fwd, self.bwd = fwd, bwd

    def __call__(self, *args: Any) -> Any:
        if self.fwd is None:
            raise TypeError("custom_vjp: call defvjp before calling the function")
        if self._in_fwd:
            # Called by its own forward rule: the primal function, as JAX does
            # (else the rule would call itself through the autograd.Function).
            return self.fun(*args)
        if torch.compiler.is_compiling():
            if not torch.is_grad_enabled():
                # nothing records (a loop body compiled without grad, see
                # _compiled_iterations): the function itself, as below
                out_leaves, out_def = tree_flatten(self.fun(*args))
                return tree_unflatten(out_def, [_dynamic_leaf(o) for o in out_leaves])
            raise RuntimeError(_CUSTOM_RULE_UNDER_COMPILE)
        static, diff = _split_args(args, self.nondiff_argnums)
        outside = torch._C._functorch.peek_interpreter_stack() is None
        # without grad mode nothing records: no flatten to look at the leaves
        leaves, treedef = (
            (None, None)
            if outside and not torch.is_grad_enabled()
            else tree_flatten(diff)
        )
        if outside and (
            leaves is None
            or not builtins_any(
                isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in leaves
            )
        ):
            # BACKEND DIFFERENCE (torch): nothing to differentiate, so the
            # function itself, as JAX evaluates it outside differentiation,
            # without grad as the autograd.Function's forward runs. Its
            # outputs and residuals are no longer flattened and saved: about
            # 0.3 ms of a 3 ms stage of a FEM time loop (2026-10-24).
            with torch.no_grad():
                out = self.fun(*args)
            out_leaves, out_def = tree_flatten(out)
            return tree_unflatten(out_def, [_dynamic_leaf(o) for o in out_leaves])
        # Python scalars as arrays, as JAX takes them (autograd needs tensors)
        leaves = [
            _torch_numpy.asarray(leaf) if type(leaf) in (float, int) else leaf
            for leaf in leaves
        ]
        call = _Call(self, static, treedef, len(args))
        out = _VJPFunction.apply(call, *leaves)
        return tree_unflatten(call.box["out_def"], out[: call.box["n_out"]])


class _JVPFunction(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(call: _Call, *leaves: Any) -> Any:
        args = _merge_args(call.static, tree_unflatten(call.treedef, leaves), call.n)
        out_leaves, call.box["out_def"] = tree_flatten(call.run(call.rule.fun, *args))
        return _distinct([_dynamic_leaf(o) for o in out_leaves], leaves)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple, output: Any) -> None:
        call, *leaves = inputs
        ctx.rule, ctx.static, ctx.treedef = call.rule, call.static, call.treedef
        ctx.run = call.run
        # An input this level does not perturb gets None, not materialized
        # zeros: the symbolic zero JAX gives, level by level (torch passed
        # every input a tangent, at every level).
        ctx.set_materialize_grads(False)
        ctx.out_meta = [(o.shape, o.dtype) for o in output]
        ctx.save_for_backward(*leaves)
        # for the jvp too, through torch's own channel: the vmap rule torch
        # generates tracks the batch axes of saved tensors only (a plain
        # attribute lost them: "flat_bdims must not be None" in jacfwd(vmap))
        ctx.save_for_forward(*leaves)

    @staticmethod
    def _tangent_out(ctx: Any, leaves: tuple, tangents: tuple) -> list:
        """Output tangents by the user rule; an absent tangent is a (symbolic) zero."""
        rule = ctx.rule
        pairs = zip(tangents, leaves, strict=True)
        if rule.symbolic_zeros:
            tangents = [SymbolicZero(x) if t is None else t for t, x in pairs]
        else:
            tangents = [torch.zeros_like(x) if t is None else t for t, x in pairs]
        primals = tree_unflatten(ctx.treedef, list(leaves))
        tans = tree_unflatten(ctx.treedef, tangents)
        statics = [ctx.static[i] for i in sorted(ctx.static)]
        _, t_out = ctx.run(rule.jvp_rule, *statics, tuple(primals), tuple(tans))
        t_leaves = tree_leaves(t_out, is_leaf=lambda x: isinstance(x, SymbolicZero))
        device = next(
            (x.device for x in leaves if isinstance(x, torch.Tensor)),
            torch.get_default_device(),
        )
        return [
            torch.zeros(t.shape, dtype=t.dtype, device=device)
            if isinstance(t, SymbolicZero)
            else t
            for t in t_leaves
        ]

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> Any:
        leaves = ctx.saved_tensors
        # the tensor leaves are the last inputs; torch.func passes fewer tangents
        # than inputs, plain autograd one per input
        tangents = tangents[len(tangents) - len(leaves) :]
        return tuple(_JVPFunction._tangent_out(ctx, leaves, tangents))

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> Any:
        # the jvp rule is linear in the tangents: its transpose is the vjp
        leaves = ctx.saved_tensors
        # only the differentiated inputs get a tangent, the others a (symbolic)
        # zero, as when JAX linearizes the rule
        active = [
            i
            for i, x in enumerate(leaves)
            if _is_float(x) and ctx.needs_input_grad[1 + i]
        ]

        def push(*tans: Any) -> tuple:
            full: list = [None] * len(leaves)
            for i, t in zip(active, tans, strict=True):
                full[i] = t
            return tuple(_JVPFunction._tangent_out(ctx, leaves, tuple(full)))

        zeros = [torch.zeros_like(leaves[i]) for i in active]
        _, pullback = torch.func.vjp(push, *zeros)
        device = next(
            (x.device for x in leaves if isinstance(x, torch.Tensor)),
            torch.get_default_device(),
        )
        g = tuple(
            torch.zeros(shape, dtype=dtype, device=device) if gi is None else gi
            for gi, (shape, dtype) in zip(grads, ctx.out_meta, strict=True)
        )
        cts = pullback(g)
        out: list = [None] * len(leaves)
        for i, c in zip(active, cts, strict=True):
            out[i] = c
        return (None, *out)


class custom_jvp:  # noqa: N801  (mirrors jax.custom_jvp)
    """Function with a user-defined Jacobian-vector product (``jax.custom_jvp``).

    ``defjvp(rule)``: ``rule(*nondiff_args, primals, tangents)`` returns
    ``(out, tangent_out)``. With ``symbolic_zeros=True`` an absent tangent is a
    :class:`SymbolicZero`. Reverse mode transposes the rule, as JAX does.

    Args:
        fun: the function.
        nondiff_argnums: positions of the arguments passed as they are.
    """

    def __init__(self, fun: Any, nondiff_argnums: Any = ()) -> None:
        # plain attributes (not functools.update_wrapper): traceable by dynamo
        self.__name__ = getattr(fun, "__name__", type(self).__name__)
        self.__doc__ = fun.__doc__
        self.__wrapped__ = fun
        self.fun = fun
        self.nondiff_argnums = tuple(nondiff_argnums)
        self.jvp_rule: Any = None
        self.symbolic_zeros = False
        #: Its rules reach constants of a lowered level (see _Call.run).
        self._unwrap_constants = False

    def defjvp(self, jvp: Any, symbolic_zeros: bool = False) -> Any:
        """Set the JVP rule (usable as a decorator).

        Args:
            jvp: the rule.
            symbolic_zeros: give absent tangents as :class:`SymbolicZero`.

        Returns:
            ``jvp``.
        """
        self.jvp_rule, self.symbolic_zeros = jvp, symbolic_zeros
        return jvp

    def __call__(self, *args: Any) -> Any:
        if _FORWARD_DEPTH[0] >= 2:
            # forward over forward: torch would lose the rule's dependence
            # on the outer level; the inner jvp redoes itself in reverse mode
            raise _NestedForwardRuleError
        if self.jvp_rule is None:
            raise TypeError("custom_jvp: call defjvp before calling the function")
        static, diff = _split_args(args, self.nondiff_argnums)
        leaves, treedef = tree_flatten(diff)
        # Python scalars as arrays, as JAX takes them (autograd needs tensors)
        leaves = [
            _torch_numpy.asarray(leaf) if type(leaf) in (float, int) else leaf
            for leaf in leaves
        ]
        leaves = [_dynamic_leaf(leaf) for leaf in leaves]
        if torch.compiler.is_compiling():
            raise RuntimeError(_CUSTOM_RULE_UNDER_COMPILE)
        call = _Call(self, static, treedef, len(args))
        out = _JVPFunction.apply(call, *leaves)
        return tree_unflatten(call.box["out_def"], out)


# ---------------------------------------------------------------- compilation
#: Text of the error a custom rule raises under torch.compile; B.jit catches it.
_CUSTOM_RULE_UNDER_COMPILE = "scimba custom rule under torch.compile"
_EAGER = object()
_SCAN_UNDER_COMPILE = "scimba scan under torch.compile"

#: Compilation failures after which scimba.jit runs the function eagerly:
#: (text of the error, reason given in the warning). Measured on torch 2.14.1.
_EAGER_FALLBACKS = (
    (
        _CUSTOM_RULE_UNDER_COMPILE,
        "it calls a custom_vjp/custom_jvp rule, which torch.compile ignores "
        "under torch.func",
    ),
    (
        _SCAN_UNDER_COMPILE,
        "it contains a scan, which runs as a Python loop on torch (compiled "
        "steps one by one: to do)",
    ),
    (
        "Higher order ops do not support aliasing",
        "a while_loop/cond captures tensors that share memory (views of one "
        "array), which torch's control-flow operators refuse",
    ),
)

#: Backend of torch.compile: "inductor" (code generation, slow to compile on
#: large graphs) or "aot_eager" (graph capture only, fast to compile).
COMPILE_BACKEND = os.environ.get("SCIMBA_TORCH_COMPILE_BACKEND", "inductor")

#: Distinct shapes allowed per compiled function and static key before an
#: error. Beyond torch's recompile limit, torch would silently run eagerly.
RECOMPILE_LIMIT = 64

_jit_disabled = False
builtins_any = any


#: Python recursion limit while torch is active. Dynamo inlines every user
#: frame by recursion (several interpreter frames per inlined call), and a FEM
#: cell assembly nests vmap, vjp, jacfwd and vmap again: the general path of a
#: compiled assembly site needed about 1100 frames (Python's default is 1000).
RECURSION_LIMIT = 4000


def _configure_dynamo() -> None:
    import torch._dynamo

    sys.setrecursionlimit(builtins.max(sys.getrecursionlimit(), RECURSION_LIMIT))
    torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    _restore_hop_side_effects_in_place()


def _restore_hop_side_effects_in_place() -> None:
    """Work around a dynamo bug: writes after a ``cond`` / ``while_loop`` were lost.

    BACKEND DIFFERENCE (torch 2.14.1): to trace a higher-order operator,
    dynamo saves a copy of its side-effect record and, after the subgraph,
    installs that copy in place of the record. The frame being traced keeps
    the record it started with, so an attribute written after the operator
    on an object created in the compiled function before it is read back
    with its old value, silently: ``box = Box(x); torch.cond(...);
    box.b = y; return box.b`` returned the old ``box.b``. A FEM time step
    compiled whole stored its stage solution so (``variables.dofsl`` after
    the Krylov ``while_loop``) and every compiled step returned its input.
    The saved state is copied into the original record instead, which keeps
    its identity.
    """
    try:
        import torch._dynamo.variables.higher_order_ops as hops
    except ImportError:  # another torch: nothing to patch
        return
    real = getattr(hops, "trace_hop_function", None)
    if real is None or getattr(real, "_scimba_in_place", False):
        return

    @functools.wraps(real)
    def trace_hop_function(f: Any, tx: Any, *args: Any, **kwargs: Any) -> Any:
        record = tx.output.side_effects
        out = real(f, tx, *args, **kwargs)
        restored = tx.output.side_effects
        if restored is not record:
            record.__dict__.update(restored.__dict__)
            tx.output.side_effects = record
        return out

    trace_hop_function._scimba_in_place = True
    hops.trace_hop_function = trace_hop_function


def _dynamic_leaf(leaf: Any) -> torch.Tensor:
    """Dynamic argument leaf as a tensor, as ``jax.jit`` turns it into an array."""
    if isinstance(leaf, torch.Tensor):
        return leaf
    if isinstance(leaf, (bool, int, float, complex, np.ndarray, np.generic)):
        return _torch_numpy.asarray(leaf)
    raise TypeError(
        f"argument of type {type(leaf).__name__} is not a valid dynamic argument of "
        "scimba.jit; mark it static (static_argnums / static_argnames)"
    )


def _unwrapped_dead(t: torch.Tensor) -> torch.Tensor:
    """``t`` without the functorch wrappers of transformations that are over.

    Called by ``jit`` outside every torch.func level and outside torch.compile
    (it runs inline under either), so a wrapped tensor here is a dead wrapper:
    a value cached under a ``torch.func.grad`` that outlived it (torch wraps
    every tensor made under a grad, constants included). Eager torch reads
    through it; an inductor graph cannot ("Cannot access data pointer of
    Tensor that doesn't have storage"), so the plain tensor under it goes in.
    """
    functorch = torch._C._functorch
    while functorch.is_functorch_wrapped_tensor(t):
        t = functorch.get_unwrapped(t)
    return t


def _fresh(function: Any) -> Any:
    """Copy of ``function`` with its own code object, hence its own dynamo cache."""
    return types.FunctionType(
        function.__code__.replace(),
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )


def _as_vectors(tensors: list, scalars: tuple) -> list:
    """``tensors`` with the 0-d ones at the positions ``scalars`` as shape (1,).

    A tensor given twice is copied the second time: reading an input makes
    dynamo guard on its identity with the others (``leaves[15] is
    leaves[16]``), and two values that start as one object and diverge later
    would recompile at the next call (measured on the ENG step, and on an RK
    step whose first stage is the initial state).
    """
    seen: set = set()
    out = list(tensors)
    for i, t in enumerate(tensors):
        if i in scalars:
            t = t.reshape(1)
        out[i] = t.clone() if id(tensors[i]) in seen else t
        seen.add(id(tensors[i]))
    return out


def _bound(
    fun: Any, statics: dict, static_kw: dict, n_args: int, spec: Any, scalars: tuple
) -> Any:
    # BACKEND DIFFERENCE (torch): a 0-d float64 tensor input makes dynamo
    # restart its whole analysis, even when nothing reads it as a number (it
    # creates a float symbol for its value, finds it unused and restarts to
    # specialize it). The 0-d leaves are passed with shape (1,) and reshaped
    # here. Measured on torch 2.14.1: 18 s of 45 on the PINN training step.
    def bound(*leaves: Any) -> Any:
        if scalars:
            leaves = list(leaves)
            for i in scalars:
                leaves[i] = leaves[i].reshape(())
        dynamic_args, dynamic_kw = tree_unflatten(spec, leaves)
        it = iter(dynamic_args)
        args = [statics[i] if i in statics else next(it) for i in range(n_args)]
        return fun(*args, **dynamic_kw, **static_kw)

    return _fresh(bound)


TORCH_COMPILE_MODES = ("off", "on", "all")
_torch_compile_mode: str | None = None


def set_torch_compile(mode: str) -> None:
    """Choose what torch compiles.

    ``"off"`` (default): nothing, every function runs eagerly. ``"on"``: the
    sites marked as paying to compile (:func:`torch_compile_site`,
    ``jit(..., torch_compile=True)``), today the FEM cell assembly and
    residual, and the bodies of the loops long enough to pay (see
    :func:`scan`). ``"all"``: every ``jit`` too (to experiment; applies to the
    functions decorated after the call). Overrides ``SCIMBA_TORCH_COMPILE``.

    Args:
        mode: one of :data:`TORCH_COMPILE_MODES`.

    Raises:
        ValueError: unknown mode.
    """
    global _torch_compile_mode
    if mode not in TORCH_COMPILE_MODES:
        raise ValueError(f"torch compile mode {mode!r}, expected {TORCH_COMPILE_MODES}")
    _torch_compile_mode = mode


def is_torch_compiling() -> bool:
    """Whether torch is compiling the running code (``torch.compiler.is_compiling``).

    Returns:
        True inside a function torch.compile traces.
    """
    return torch.compiler.is_compiling()


def get_torch_compile() -> str:
    """The torch compile mode: :func:`set_torch_compile`, else the environment.

    Returns:
        ``"off"``, ``"on"`` or ``"all"``.

    Raises:
        ValueError: ``SCIMBA_TORCH_COMPILE`` holds an unknown mode.
    """
    mode = _torch_compile_mode or os.environ.get("SCIMBA_TORCH_COMPILE", "off")
    if mode not in TORCH_COMPILE_MODES:
        raise ValueError(
            f"SCIMBA_TORCH_COMPILE={mode!r}, expected one of {TORCH_COMPILE_MODES}"
        )
    return mode


def torch_compile_site(fun: Any = None, **options: Any) -> Any:
    """Mark a function that pays to compile on torch (compiled in mode ``"on"``).

    For a function JAX does not jit (it runs inside its caller's trace):
    ``jit(fun, torch_compile=True, **options)`` here, ``fun`` itself on JAX.

    Args:
        fun: function; omitted when used as ``@torch_compile_site(...)``.
        **options: options of :func:`jit` (``static_argnames``...).

    Returns:
        The function, compiled on call when the mode asks for it, or a
        decorator when ``fun`` is omitted.
    """
    if fun is None:
        return functools.partial(torch_compile_site, **options)
    return jit(fun, torch_compile=True, **options)


def clear_caches() -> None:
    """Drop the compiled programs (``jax.clear_caches``): ``torch.compiler.reset``."""
    torch.compiler.reset()


def jit(
    fun: Any = None,
    *,
    static_argnums: Any = (),
    static_argnames: Any = (),
    allow_graph_breaks: bool = False,
    torch_compile: bool = False,
    **_: Any,
) -> Any:
    """Compile ``fun`` with ``torch.compile``, under the contract of ``jax.jit``.

    BACKEND DIFFERENCE (torch): off by default, ``fun`` is returned as is.
    Compiling a whole PINN training step with torch.compile took more than
    19 minutes (JAX: a second or two), so compilation is enabled place by
    place, where it is measured to work and to pay. The mode
    (:func:`set_torch_compile` or ``SCIMBA_TORCH_COMPILE``) decides:
    ``"off"`` compiles nothing; ``"on"`` compiles the sites marked
    ``torch_compile=True`` (or :func:`torch_compile_site`); ``"all"``
    compiles every ``jit``, to experiment (read when ``jit`` is applied, so
    set it before importing). A marked site reads the mode at each call.
    ``SCIMBA_TORCH_COMPILE_ONLY=name1,name2`` compiles only the functions so
    named.

    When compiling:

    - Static arguments key a cache by value (hash and equality), as in JAX; a
      non-hashable static argument raises.
    - Dynamic arguments are flattened as pytrees: the tree structure (with the
      static fields of each node) joins the key, the leaves become tensors.
      Two pytrees built identically therefore share one compilation.
    - One compilation per shape (``dynamic=False``), no graph break
      (``fullgraph=True``) unless ``allow_graph_breaks``, and an error instead
      of a silent eager fallback when :data:`RECOMPILE_LIMIT` is reached.
    - A ``jit`` reached while compiling, or called on tensors wrapped by a
      ``torch.func`` transformation, runs inline, as ``jax.jit`` inside a trace.

    Args:
        fun: function to compile; omitted when used as ``@jit(...)``.
        static_argnums: positions of the static arguments.
        static_argnames: names of the static keyword arguments.
        allow_graph_breaks: let torch split the function into several graphs.
        torch_compile: compile this function on torch (ignored by JAX).

    Returns:
        The compiled function (``fun`` itself when not compiling), or a
        decorator when ``fun`` is omitted.
    """
    if fun is None:
        return functools.partial(
            jit,
            static_argnums=static_argnums,
            static_argnames=static_argnames,
            allow_graph_breaks=allow_graph_breaks,
            torch_compile=torch_compile,
        )
    name = getattr(fun, "__name__", "")

    def wanted() -> bool:
        only = os.environ.get("SCIMBA_TORCH_COMPILE_ONLY")
        if only is not None:  # experiments: compile only the functions named here
            return name in only.split(",")
        mode = get_torch_compile()
        return mode == "all" or (mode == "on" and torch_compile)

    if not (torch_compile or wanted()):
        return fun
    nums = (
        (static_argnums,) if isinstance(static_argnums, int) else tuple(static_argnums)
    )
    names = (
        (static_argnames,)
        if isinstance(static_argnames, str)
        else tuple(static_argnames)
    )
    # As jax.jit: a static argument named in static_argnames is static when
    # passed by position too (its position read from the signature).
    try:
        positional = [
            p.name
            for p in inspect.signature(fun).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        positional = []
    nums = tuple(
        dict.fromkeys(
            nums + tuple(positional.index(k) for k in names if k in positional)
        )
    )
    cache: dict = {}

    @functools.wraps(fun)
    def compiled(*args: Any, **kwargs: Any) -> Any:
        if _jit_disabled or torch.compiler.is_compiling() or not wanted():
            return fun(*args, **kwargs)
        n = len(args)
        statics = {i % n: args[i % n] for i in nums if -n <= i < n}
        static_kw = {k: kwargs[k] for k in names if k in kwargs}
        dynamic_args = tuple(a for i, a in enumerate(args) if i not in statics)
        dynamic_kw = {k: v for k, v in kwargs.items() if k not in static_kw}
        leaves, spec = tree_flatten((dynamic_args, dynamic_kw))
        if torch._C._functorch.peek_interpreter_stack() is not None or builtins_any(
            is_tracing(leaf) for leaf in leaves
        ):
            # under vmap / grad, fun runs inline in the enclosing transformation:
            # torch cannot call a compiled function from an eager torch.func
            # transform ("Unsupported functorch tracing attempt"), even when
            # its arguments are constants of the outer scope
            return fun(*args, **kwargs)
        static_key = (tuple(sorted(statics.items())), tuple(sorted(static_kw.items())))
        for value in (*statics.values(), *static_kw.values()):
            if isinstance(value, torch.Tensor):
                raise ValueError("scimba.jit: a tensor cannot be a static argument")
        tensors = [_unwrapped_dead(_dynamic_leaf(leaf)) for leaf in leaves]
        scalars = tuple(i for i, t in enumerate(tensors) if t.dim() == 0)
        key = (static_key, spec, n, scalars)
        try:
            entry = cache.get(key)
        except TypeError as e:
            raise ValueError(
                f"scimba.jit: static arguments of {fun.__name__} must be hashable ({e})"
            ) from None
        if entry is None:
            _remember_precompiled_headers()
            entry = torch.compile(
                _bound(fun, statics, static_kw, n, spec, scalars),
                fullgraph=not allow_graph_breaks,
                dynamic=False,
                backend=COMPILE_BACKEND,
            )
            cache[key] = entry
        if entry is _EAGER:
            return fun(*args, **kwargs)
        try:
            # 0-d tensors go in with shape (1,), see _bound; no tensor twice
            return entry(*_as_vectors(tensors, frozenset(scalars)))
        except Exception as e:
            reason = next((r for m, r in _EAGER_FALLBACKS if m in str(e)), None)
            if reason is None or os.environ.get("SCIMBA_TORCH_STRICT_JIT"):
                raise  # SCIMBA_TORCH_STRICT_JIT=1: diagnose instead of falling back
            # BACKEND DIFFERENCE (torch): what torch.compile cannot compile
            # correctly runs eagerly, with the same values
            warnings.warn(
                f"scimba.jit({getattr(fun, '__name__', fun)}) runs eagerly on "
                f"torch: {reason}",
                stacklevel=2,
            )
            cache[key] = _EAGER
            return fun(*args, **kwargs)

    compiled._cache = cache  # inspected by tests: one entry per static key
    return compiled


@contextlib.contextmanager
def disable_jit() -> Iterator[None]:
    """Run every ``scimba.jit`` function eagerly in the block (``jax.disable_jit``)."""
    global _jit_disabled
    previous, _jit_disabled = _jit_disabled, True
    try:
        yield
    finally:
        _jit_disabled = previous


def block_until_ready(x: Any) -> Any:
    """Wait for pending device work (``jax.block_until_ready``).

    Args:
        x: result to wait for.

    Returns:
        ``x``.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return x


def to_numpy(x: Any) -> np.ndarray:
    """Concrete numpy copy of a tensor (detached, on the CPU).

    Args:
        x: tensor or array-like.

    Returns:
        The numpy array.
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def device_get(x: Any) -> Any:
    """Tensors of a pytree as numpy arrays (``jax.device_get``).

    Args:
        x: pytree.

    Returns:
        The pytree with numpy leaves.
    """
    return tree_map(
        lambda leaf: to_numpy(leaf) if isinstance(leaf, torch.Tensor) else leaf, x
    )


class _StackVar:
    """``contextvars.ContextVar`` interface over a plain Python stack.

    BACKEND DIFFERENCE (torch): torch.compile does not trace ``ContextVar.set``;
    a module-level stack is ordinary Python state it can follow. Not isolated
    between threads (scimba's contexts are entered and left within one call).
    """

    def __init__(self, name: str, default: Any) -> None:
        self.name = name
        self._default = default
        self._stack: list = []

    def get(self, default: Any = None) -> Any:
        """Current value."""
        if self._stack:
            return self._stack[-1]
        return self._default if default is None else default

    def set(self, value: Any) -> int:
        """Push ``value``; returns the token for :meth:`reset`."""
        self._stack.append(value)
        return len(self._stack) - 1

    def reset(self, token: int) -> None:
        """Back to the value before the ``set`` that returned ``token``."""
        del self._stack[token:]


def context_var(name: str, default: Any = None) -> _StackVar:
    """A context variable with the ``contextvars.ContextVar`` interface.

    Args:
        name: name of the variable.
        default: value outside any ``set``.

    Returns:
        The variable.
    """
    return _StackVar(name, default)


def constant_function(fn: Any) -> Any:
    """Mark a function of static arguments (ints, tuples) returning a constant.

    BACKEND DIFFERENCE (torch): torch.compile would trace the numpy inside
    (and some numpy functions, ``np.delete``, are not traceable);
    ``torch.compiler.assume_constant_result`` makes it run the function as
    plain Python and keep the result.

    Args:
        fn: function (no array argument), typically numpy precomputation.

    Returns:
        The marked function.
    """
    return torch.compiler.assume_constant_result(fn)


def static_value(method: Any) -> Any:
    """Mark a method whose result is computed from static data only.

    BACKEND DIFFERENCE (torch): torch.compile traces numpy instead of running
    it, so a size computed from static numpy data (``int(np.prod(n_cells))``)
    is an unknown integer in the graph, which a vmap or arange cannot take.
    ``ScimbaPytree`` evaluates the marked methods when it flattens the real
    object (outside compilation) and passes the values in its aux_data as
    Python ints; the rebuilt object reads them back here. (``torch.compiler.
    assume_constant_result`` needs a real object: the objects rebuilt inside a
    compiled ``scimba.jit`` are not.)

    Args:
        method: method (no array argument) returning a constant (int, tuple...).

    Returns:
        The marked method.
    """
    name = method.__name__

    @functools.wraps(method)
    def read(self: Any) -> Any:
        cache = self.__dict__.get("_scimba_static_values")
        if cache is not None and name in cache:
            return cache[name]
        return method(self)

    read._scimba_static_value = True
    return read


def scan_tqdm(n: int, print_rate: int = 1, tqdm_type: str = "std", **_: Any) -> Any:
    """Progress bar decorator of a scan body (``jax_tqdm.scan_tqdm``).

    BACKEND DIFFERENCE (torch): the scan is a Python loop, so a plain tqdm bar
    updated by the body (nothing while torch compiles). A scan that compiles
    its body (see :func:`scan`) compiles the undecorated body and updates the
    bar after each call.

    Args:
        n: number of steps.
        print_rate: steps between updates.
        tqdm_type: unused on torch.

    Returns:
        The decorator.
    """
    from tqdm.auto import tqdm

    def decorator(body: Any) -> Any:
        bar = tqdm(total=n, mininterval=0.0)

        def tick() -> None:
            bar.update(1)
            if bar.n >= n:
                bar.close()

        def wrapped(carry: Any, x: Any) -> Any:
            out = body(carry, x)
            if not torch.compiler.is_compiling():
                tick()
            return out

        # a scan compiling its body (see scan) compiles `body` and calls `tick`
        wrapped._scimba_loop_body = body
        wrapped._scimba_loop_tick = tick
        return wrapped

    return decorator


def is_compiling() -> bool:
    """Whether code runs inside torch.compile (which refuses some side effects).

    Returns:
        ``torch.compiler.is_compiling()``.
    """
    return torch.compiler.is_compiling()


def concrete_value(x: Any) -> Any:
    """``x`` read as a constant, without the wrapper of a running torch.func grad.

    BACKEND DIFFERENCE (torch): under ``torch.func.grad`` every tensor made is
    wrapped at the grad's level, constants included. Code that clears the
    transformation stack (:func:`ensure_compile_time_eval`) and then pushes a
    transform (a vmap over the cells) gives it the level number of that
    wrapper, and torch fails with "wrapper == nullptr" (functorch internal
    assert). A value that is not traced (see :func:`is_tracing`) is read
    through its wrappers, as JAX reads a constant.

    Args:
        x: value that is not traced.

    Returns:
        The tensor under its grad wrappers; other values unchanged.
    """
    if isinstance(x, torch.Tensor):
        return _unwrapped_dead(x)
    return x


def outside_traces() -> bool:
    """Whether no transformation is running: no torch.compile, no torch.func level.

    BACKEND DIFFERENCE (torch): under ``torch.func.grad`` every tensor made is
    wrapped at the grad's level, constants included. A value cached there
    outlives the level as a dead wrapper without storage: eager torch reads
    through it, a compiled function cannot ("Cannot access data pointer of
    Tensor that doesn't have storage"). A cache filled when this is False is
    filled under :func:`ensure_compile_time_eval`, as on JAX.

    Returns:
        True outside torch.compile and outside every torch.func transformation.
    """
    return (
        not torch.compiler.is_compiling()
        and torch._C._functorch.peek_interpreter_stack() is None
    )


def run_outside_traces(fn: Any) -> Any:
    """``fn()``, in place.

    BACKEND DIFFERENCE (torch): JAX runs ``fn`` in a worker thread, where no
    trace is running; ``torch.compile`` traces the calling frame and would
    break the graph there, so torch keeps the caller's own fallbacks (the
    setup evaluated in place).

    Args:
        fn: The work, without arguments.

    Returns:
        ``fn()``.
    """
    return fn()


def is_batched(x: Any) -> bool:
    """Whether ``x`` varies over the members of a ``torch.func.vmap`` being traced.

    A batch of one member does not vary. Only the outermost level is read.

    Args:
        x: value to test.

    Returns:
        True for a batched tensor of more than one member.
    """
    if not isinstance(x, torch.Tensor):
        return False
    functorch = torch._C._functorch
    try:
        if not functorch.is_batchedtensor(x):
            return False
        axis = int(functorch.maybe_get_bdim(x))
        return axis >= 0 and functorch.get_unwrapped(x).shape[axis] > 1
    except AttributeError:  # pragma: no cover - older torch
        return False


def is_tracing(x: Any) -> bool:
    """Whether ``x`` is an abstract value of a transformation (compile, vmap, grad...).

    BACKEND DIFFERENCE (torch): under ``torch.func.grad`` every tensor created
    in the function is wrapped, constants included, where JAX keeps a constant
    concrete. As a JAX tracer, a wrapped tensor counts as traced when it is
    batched by a vmap, depends on a differentiated input (``requires_grad``),
    or is wrapped at a forward-mode level (where the dependence cannot be
    read); a constant built under a grad is concrete, as in JAX (a scheme is
    then prepared at its call, not in the backward pass).

    Args:
        x: value to test.

    Returns:
        True while compiling, or for such a tensor.
    """
    if torch.compiler.is_compiling():
        return True
    functorch = torch._C._functorch
    if not isinstance(x, torch.Tensor) or not functorch.is_functorch_wrapped_tensor(x):
        return False
    forward = {
        i.level()
        for i in functorch.get_interpreter_stack() or ()
        if i.key() == functorch.TransformType.Jvp
    }
    t = x
    while functorch.is_functorch_wrapped_tensor(t):
        if functorch.is_batchedtensor(t):
            return True
        if functorch.is_gradtrackingtensor(t) and (
            t.requires_grad or functorch.maybe_get_level(t) in forward
        ):
            return True
        t = functorch.get_unwrapped(t)
    return False


@contextlib.contextmanager
def log_compiles(enable: bool = True) -> Iterator[None]:
    """Log compilations, recompilations and graph breaks inside the block.

    Args:
        enable: log (``jax.log_compiles(enable)``); False leaves logging alone.

    Yields:
        None: the block runs with compilations logged.
    """
    if not enable:
        yield
        return
    torch._logging.set_logs(recompiles=True, graph_breaks=True, graph_code=False)
    try:
        yield
    finally:
        torch._logging.set_logs()


def count_compilations(fn: Any, match: str | None = None) -> int:
    """Run ``fn()`` and count the graphs ``torch.compile`` produced meanwhile.

    Args:
        fn: A function without arguments.
        match: Unused on torch (the JAX side filters by function name).

    Returns:
        The number of new compiled graphs (``torch._dynamo`` counters).
    """
    from torch._dynamo.utils import counters

    before = int(counters["stats"]["unique_graphs"])
    fn()
    return int(counters["stats"]["unique_graphs"]) - before


# --------------------------------------------------------------- control flow
# Outside compilation, loops are Python loops (same values, differentiable).
# Under vmap a condition becomes a per-element boolean: as JAX does when it
# batches a loop, every element then runs the body and keeps its value once
# its own condition is false. Under torch.compile, the higher-order operators
# torch.cond / while_loop keep a single graph.


def _concrete_bool(c: Any) -> bool | None:
    """``bool(c)``, or None when ``c`` differs across a vmap batch."""
    try:
        return bool(c)
    except RuntimeError as e:
        if str(e).startswith("vmap:"):
            return None
        raise


def _concrete_int(i: Any) -> int | None:
    """``int(i)``, or None when ``i`` differs across a vmap batch."""
    try:
        return int(i)
    except RuntimeError as e:
        if str(e).startswith("vmap:"):
            return None
        raise


def _select(c: Any, new: Any, old: Any) -> Any:
    return tree_map(lambda n, o: torch.where(c, n, o), new, old)


def _as_tensors(tree: Any) -> Any:
    return tree_map(_dynamic_leaf, tree)


# ------------------------------------------------- compiled loop bodies
# BACKEND DIFFERENCE (torch): JAX compiles a scan / fori_loop / while_loop as
# one program. On torch a loop is a Python loop (unrolled, a long loop takes
# minutes to compile), so in modes "on" / "all" the BODY is compiled once and
# called at each iteration, when the loop is long enough to pay. See
# :func:`scan` and notes/dual_backend_plan.md.

from time import perf_counter as _perf_counter  # noqa: E402

#: Fixed part of the compile cost assumed for a loop body (seconds).
LOOP_COMPILE_SECONDS = 1.0
#: Compile cost of a loop body in eager iterations of it, assumed until the
#: body's own cost is measured (:data:`_loop_compile_cost`): dynamo traces the
#: body's Python and inductor compiles the graph. Measured on torch 2.14.1:
#: 450 to 900 for ODE bodies of 0.3 to 110 ms, 300 to 2 800 for FEM/DG time
#: steps; the prudent end of that range, so that a single solve of a few
#: thousand steps is not slower compiled than eager.
LOOP_COMPILE_STEPS = 2000
#: Cost factor of a body compiled in pieces (:data:`_loop_breaks`): it saves
#: a fraction of an iteration (the Python control flow between its graphs
#: stays eager). Measured on torch 2.14.1, DG implicit Euler 16^2 (a Newton
#: loop assembling the operator): compile about 30 s, 37.4 -> 27.3 ms a step,
#: break-even near 3 000 steps, about 4 x the whole-graph rule.
LOOP_PIECES_FACTOR = 4.0

#: ``[iterations, seconds]`` run eagerly per loop body (:func:`_loop_key`).
_loop_stats: dict = {}
#: Measured compile cost (seconds) per loop body: the first compiled call
#: minus one eager iteration, kept for the process; it replaces the assumed
#: cost for the later loops of the same body.
_loop_compile_cost: dict = {}
#: Keys of the loop bodies that did not compile: eager from then on.
_loop_failed: set = set()
#: Calls of a body compiled in pieces timed against its eager iterations,
#: after :data:`_SETTLING_CALLS` calls.
_TIMED_CALLS = 3
_SETTLING_CALLS = 2
#: Keys of the loop bodies that compile only with graph breaks (see
#: :data:`_LOOPS_BREAK`).
_loop_breaks: set = set()
#: Compiled loop templates by (body key, structure) key.
_loop_entries: dict = {}


class _NotLiftableError(Exception):
    """A loop value the compiled body cannot take (not an array, or wrapped)."""


def _loop_key(fun: Any, depth: int = 3) -> Any:
    """Identity of a loop body: its code, and what its closure holds.

    The code objects of the functions it closes over (recursively, to
    ``depth``) and the types of the other values: two bodies made by one
    wrapper (``lambda c, _: advance(c)``) around different models get two
    keys (their own compile statistics, failure and compilation), two fresh
    closures of one body the same key. None for a callable without code.
    """
    args: tuple = ()
    while isinstance(fun, functools.partial):
        args += tuple(type(a) for a in (*fun.args, *fun.keywords.values()))
        fun = fun.func
    code = getattr(fun, "__code__", None)
    if code is None or depth == 0:
        return code
    parts = [code, args]
    for cell in getattr(fun, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:  # an empty cell
            parts.append(None)
            continue
        if isinstance(value, (types.FunctionType, functools.partial)):
            parts.append(_loop_key(value, depth - 1))
        elif isinstance(value, types.MethodType):
            parts.append((_loop_key(value.__func__, depth - 1), type(value.__self__)))
        else:
            parts.append(type(value))
    return tuple(parts)


def _loop_plan(fun: Any) -> Any:
    """``(key, vmap levels, code)`` when the loop body ``fun`` may compile, else None.

    None in mode ``"off"`` (and outside ``SCIMBA_TORCH_COMPILE_ONLY``),
    inside a compilation, under a torch.func transformation other than vmap,
    and for a body that failed to compile once. Whether compiling pays is
    decided by :func:`_loop_pays`.
    """
    if _jit_disabled or torch.compiler.is_compiling():
        return None
    key = _loop_key(fun)
    if key is None or key in _loop_failed:
        return None
    code = key[0]
    only = os.environ.get("SCIMBA_TORCH_COMPILE_ONLY")
    if only is not None:
        if code.co_name not in only.split(","):
            return None
    elif get_torch_compile() == "off":
        return None
    functorch = torch._C._functorch
    from torch._functorch.pyfunctorch import coerce_cinterpreter

    levels = []
    for interpreter in functorch.get_interpreter_stack() or ():
        if interpreter.key() != functorch.TransformType.Vmap:
            # grad / jvp: the compiled body cannot run under an eager
            # torch.func transform; eager loop, as scimba.jit does
            return None
        vmap = coerce_cinterpreter(interpreter)
        levels.append((interpreter.level(), vmap.batch_size(), vmap.randomness()))
    if levels and _captures_wrapped(fun):
        # a batched value in the closure: the compiled body, called with the
        # vmap levels popped, cannot take it (inductor fails on it)
        return None
    return key, sorted(levels), code


def _loop_record(code: Any, iterations: int, seconds: float) -> None:
    stats = _loop_stats.setdefault(code, [0, 0.0])
    stats[0] += iterations
    stats[1] += seconds


def _loop_pays(code: Any, seconds_per_iteration: float, left: int) -> bool:
    """Whether compiling the body pays: eager time so far and left, against its cost.

    As a rent-or-buy rule: the eager time already spent on this code (every
    loop that ran it) plus the time of the ``left`` iterations of this loop
    against the compile cost: the one measured for this body
    (:data:`_loop_compile_cost`) when there is one, else
    :data:`LOOP_COMPILE_SECONDS` + :data:`LOOP_COMPILE_STEPS` iterations,
    :data:`LOOP_PIECES_FACTOR` times that for a body that compiles in pieces
    only (it saves a fraction of an iteration).

    Args:
        code: The loop body's key.
        seconds_per_iteration: Eager time of one iteration.
        left: Iterations left in this loop.

    Returns:
        True when compiling the body is expected to pay.
    """
    spent = _loop_stats.get(code, (0, 0.0))[1]
    if any(entry_key[0] == code for entry_key in _loop_entries):
        # compiled already: a later loop of this body reuses the program
        return True
    cost = _loop_compile_cost.get(code)
    if cost is None:
        cost = LOOP_COMPILE_SECONDS + LOOP_COMPILE_STEPS * seconds_per_iteration
        if code in _loop_breaks:
            cost *= LOOP_PIECES_FACTOR
    return spent + left * seconds_per_iteration >= cost


def _captures_wrapped(fun: Any, budget: int = 2000) -> bool:
    """Whether a short walk from ``fun``'s closure reaches a wrapped tensor.

    Wrapped: by a torch.func transformation (a vmap's batched tensor).
    """
    is_wrapped = torch._C._functorch.is_functorch_wrapped_tensor
    atoms = (str, bytes, int, float, complex, bool, type(None), np.ndarray, type)
    seen: set = set()
    todo = [fun]
    while todo and budget > 0:
        obj = todo.pop()
        budget -= 1
        if id(obj) in seen or isinstance(obj, atoms + (types.ModuleType,)):
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            if is_wrapped(obj):
                return True
            continue
        if isinstance(obj, types.FunctionType):
            for cell in obj.__closure__ or ():
                try:
                    todo.append(cell.cell_contents)
                except ValueError:  # an empty cell
                    pass
            todo.extend(obj.__defaults__ or ())
            todo.extend((obj.__kwdefaults__ or {}).values())
        elif isinstance(obj, functools.partial):
            todo.extend((obj.func, *obj.args, *obj.keywords.values()))
        elif isinstance(obj, types.MethodType):
            todo.extend((obj.__func__, obj.__self__))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            todo.extend(obj)
        elif isinstance(obj, dict):
            todo.extend(obj.values())
        else:
            todo.extend(getattr(obj, "__dict__", {}).values())
    return False


def _peel(t: Any, levels: list) -> torch.Tensor:
    """Plain tensor of ``t`` with the batch axes of the vmap ``levels`` leading.

    Lowest level first, an axis broadcast where ``t`` is not batched.

    Args:
        t: a loop value (array or number).
        levels: the running vmap levels, lowest first.

    Returns:
        The plain tensor.

    Raises:
        _NotLiftableError: ``t`` is not an array, or is wrapped by another transform.
    """
    try:
        t = _dynamic_leaf(t)
    except TypeError:
        raise _NotLiftableError from None
    functorch = torch._C._functorch
    dims = []
    for level, _, _ in reversed(levels):
        if functorch.is_batchedtensor(t) and functorch.maybe_get_level(t) == level:
            dims.append(functorch.maybe_get_bdim(t))
            t = functorch.get_unwrapped(t)
        else:
            dims.append(None)
    if functorch.is_functorch_wrapped_tensor(t):
        raise _NotLiftableError
    for k, ((_, size, _), d) in enumerate(zip(levels, reversed(dims), strict=True)):
        if d is None:
            t = t.unsqueeze(k).expand(*t.shape[:k], size, *t.shape[k:])
        else:
            t = t.movedim(k + d, k)
    return t


def _wrap_levels(t: torch.Tensor, levels: list) -> torch.Tensor:
    """Inverse of :func:`_peel`: ``t``'s leading axes as the levels' batch axes."""
    for level, _, _ in levels:
        t = torch._C._functorch._add_batch_dim(t, 0, level)
    return t


def _row_major(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous with the row-major strides, size-one axes included.

    torch calls a tensor contiguous whatever the stride of a size-one axis,
    dynamo guards on every stride: a ``(n, 4, 1)`` table with stride 4 or 1
    on its last axis would recompile a compiled body. A free view when ``t``
    is already contiguous.
    """
    t = t.contiguous()
    strides, step = [], 1
    for size in reversed(t.shape):
        strides.append(step)
        step *= max(size, 1)
    strides.reverse()
    if tuple(strides) == t.stride():
        return t
    return t.as_strided(t.shape, strides)


class _Lifted:
    """The pytree arguments of a ``functools.partial`` loop body, as tensors.

    A body ``partial(f, scheme, flag)`` holding a registered pytree (a scheme,
    a model) would be traced by dynamo through the real object: its numpy
    tables traced as numpy (a size computed from them is a data-dependent
    integer, which a vmap or an arange refuses), its tensors baked in as
    constants. Lifted, the object goes in as ``scimba.jit`` takes an argument:
    its leaves are tensor inputs of the compiled body and it is rebuilt from
    its structure inside (static values and static tensors of the aux_data
    included). The object is flattened once per loop: it does not change
    across iterations.

    Attributes:
        shell: the partial with ``None`` at the lifted places.
        places: positions (int) and keywords (str) of the lifted arguments.
        spec: tree structure of the lifted values.
        tensors: their leaves, as plain tensors (0-d ones as shape (1,)).
        scalars: positions of the 0-d leaves in ``tensors``.

    Args:
        fun: the ``functools.partial`` body.

    Raises:
        _NotLiftableError: a lifted leaf is not an array, or is wrapped.
    """

    def __init__(self, fun: Any) -> None:
        args, keywords = list(fun.args), dict(fun.keywords)
        places = [i for i, a in enumerate(args) if _is_lifted_node(a)] + sorted(
            k for k, a in keywords.items() if _is_lifted_node(a)
        )
        values = [args[p] if isinstance(p, int) else keywords[p] for p in places]
        leaves, self.spec = tree_flatten(values)
        tensors = []
        for leaf in leaves:
            try:
                t = _dynamic_leaf(leaf)
            except TypeError:
                raise _NotLiftableError from None
            if torch._C._functorch.is_functorch_wrapped_tensor(t):
                raise _NotLiftableError
            tensors.append(t)
        self.scalars = tuple(i for i, t in enumerate(tensors) if t.dim() == 0)
        self.tensors = [
            _row_major(t) for t in _as_vectors(tensors, frozenset(self.scalars))
        ]
        for p in places:
            if isinstance(p, int):
                args[p] = None
            else:
                keywords[p] = None
        self.shell = functools.partial(fun.func, *args, **keywords)
        self.places = tuple(places)

    def key(self) -> tuple:
        """What tells two compiled bodies apart: places, structure, scalars."""
        return (self.places, self.spec, self.scalars)


def _is_lifted_node(value: Any) -> bool:
    """Whether a partial argument is a registered pytree class (not a container)."""
    t = type(value)
    return t not in (tuple, list, dict) and t in _pytree.SUPPORTED_NODES


def _lifted_of(fun: Any) -> "_Lifted | None":
    """The lifted arguments of a partial body with pytree arguments, else None.

    ``_Lifted`` raises ``_NotLiftableError`` on a leaf that is not an array.

    Args:
        fun: the loop body.

    Returns:
        A :class:`_Lifted`, or None.
    """
    if not isinstance(fun, functools.partial):
        return None
    if not builtins_any(
        _is_lifted_node(a) for a in (*fun.args, *fun.keywords.values())
    ):
        return None
    return _Lifted(fun)


def _loop_template(
    in_spec: Any, levels: list, scalars: tuple, lifted: Any = None
) -> Any:
    """``run(fun, *leaves)``: the flat outputs of ``fun(carry, x)``, vmapped by levels.

    Compiled once per key, with its own code object (its own dynamo cache);
    ``fun`` is an argument, so a fresh closure of the same code is a guard
    hit and not a recompilation. With ``lifted`` (a :class:`_Lifted` key's
    ``(places, spec, scalars)``), ``fun`` is the shell of a partial and the
    leaves end with the lifted ones, rebuilt here and not batched.
    """
    randomness = [r for _, _, r in reversed(levels)]  # innermost first
    n_lifted = 0 if lifted is None else lifted[1].num_leaves

    def run(fun: Any, *leaves: Any) -> Any:
        leaves = list(leaves)
        for i in scalars:  # 0-d leaves go in with shape (1,), see _bound
            leaves[i] = leaves[i].reshape(())
        if n_lifted:
            places, spec, lifted_scalars = lifted
            n_loop = len(leaves) - n_lifted
            parts = leaves[n_loop:]
            for i in lifted_scalars:
                parts[i] = parts[i].reshape(())
            values = tree_unflatten(spec, parts)
            args, keywords = list(fun.args), dict(fun.keywords)
            for p, v in zip(places, values, strict=True):
                if isinstance(p, int):
                    args[p] = v
                else:
                    keywords[p] = v
            inner = fun.func

            def body(carry: Any, x: Any) -> Any:
                return inner(*args, carry, x, **keywords)

            leaves = leaves[:n_loop]
        else:
            body = fun

        def flat(*ls: Any) -> tuple:
            carry, x = tree_unflatten(in_spec, ls)
            return tuple(_dynamic_leaf(o) for o in tree_leaves(body(carry, x)))

        g = flat
        for r in randomness:
            g = torch.func.vmap(g, randomness=r)
        # contiguous: a carry that comes back with other strides than it went
        # in with fails the guards and recompiles at the next iteration
        return tuple(o.contiguous() for o in g(*leaves))

    return _fresh(run)


def _compiled_iterations(
    plan: Any,
    fun: Any,
    carry: Any,
    ys: list,
    xs_leaves: list,
    xs_spec: Any,
    order: Any,
    tick: Any = None,
    until: Any = None,
    eager_seconds: float = 0.0,
) -> Any:
    """Iterations ``order`` of ``fun(carry, x) -> (carry, y)``, the body compiled.

    ``carry`` and ``ys`` come from the first iterations, run eagerly (they
    give the output structure). Every value goes in as a plain tensor: under
    vmap the batch axes are moved to the front and the compiled body vmaps
    itself, called with the vmap levels popped (torch cannot call a compiled
    function from an eager torch.func transform). With nothing to
    differentiate, the iterations run without grad, as the eager ones record
    nothing either.

    Args:
        plan: :func:`_loop_plan`'s ``(key, levels, code)``.
        fun: the body.
        carry: carry after the eager iterations.
        ys: outputs of the eager iterations (at least one).
        xs_leaves: leaves scanned over their axis 0.
        xs_spec: their tree structure.
        order: indices of the remaining iterations.
        tick: called after each iteration (a progress bar), or None.
        until: function of the carry, checked before each iteration: True
            stops the loop (a while loop; no vmap level then), or None.
        eager_seconds: time of a warm eager iteration; a body compiled in
            pieces (:data:`_loop_breaks`) whose first calls are slower goes
            back to eager.

    Returns:
        ``(final carry, flat outputs of every iteration as plain tensors,
        output structure)``, or None when the body does not compile (marked
        eager from then on, with a warning) or takes values that are not
        arrays: the caller goes on eagerly.

    Raises:
        RuntimeError: the compiled body returned another number of outputs
            (after its first iteration; on the first, the eager fallback).
        Exception: what the compiled body raises after its first iteration.
    """
    from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack

    key, levels, code = plan
    k = len(levels)
    try:
        carry_leaves, carry_spec = tree_flatten(carry)
        y_spec = tree_flatten(ys[0])[1]
        c_phys = [_row_major(_peel(t, levels)) for t in carry_leaves]
        ys_phys = [tuple(_peel(t, levels) for t in tree_leaves(y)) for y in ys]
        x_phys = [_peel(t, levels) for t in xs_leaves]
        lifted = _lifted_of(fun)
    except _NotLiftableError:
        return None
    x_first = tree_unflatten(xs_spec, [t[0] for t in xs_leaves])
    in_spec = tree_flatten((carry, x_first))[1]
    n_carry, n_out = len(c_phys), len(c_phys) + len(ys_phys[0])
    scalars = tuple(
        i
        for i, t in enumerate(c_phys + [t.select(k, 0) for t in x_phys])
        if t.dim() == 0
    )
    lifted_key = None if lifted is None else lifted.key()
    breaks = key in _loop_breaks
    entry_key = (
        key,
        in_spec,
        tuple(r for _, _, r in levels),
        scalars,
        lifted_key,
        breaks,
    )
    try:
        entry = _loop_entries.get(entry_key)
    except TypeError:  # a structure that cannot be hashed
        return None
    fresh = entry is None
    if fresh:
        _remember_precompiled_headers()
        entry = torch.compile(
            _loop_template(in_spec, levels, scalars, lifted_key),
            fullgraph=not breaks,
            dynamic=False,
            backend=COMPILE_BACKEND,
        )
        _loop_entries[entry_key] = entry
    extra = [] if lifted is None else [_unwrapped_dead(t) for t in lifted.tensors]
    extra_ids = {id(t) for t in extra}
    shell = fun if lifted is None else lifted.shell
    differentiating = torch.is_grad_enabled() and builtins_any(
        t.requires_grad
        for t in c_phys + x_phys + [t for y in ys_phys for t in y] + extra
    )
    outs = [y for y in ys_phys]
    first = True
    # a body in pieces pays dynamo's guards and Python between its graphs:
    # timed on its first calls after the compiling ones (its resume frames
    # compile in the first two), against eager
    timed = -_SETTLING_CALLS if breaks and eager_seconds > 0 else None
    timed_seconds = 0.0
    with (
        contextlib.nullcontext() if differentiating else torch.no_grad(),
        temporarily_clear_interpreter_stack(),
        # a Python float of the body (a time step) as a constant, as JAX bakes
        # it in, with a guard on its value
        torch._dynamo.config.patch(specialize_float=True),
    ):
        for i in order:
            if until is not None and until(tree_unflatten(carry_spec, c_phys)):
                break
            args = _as_vectors(c_phys + [t.select(k, i) for t in x_phys], scalars)
            if extra_ids:
                # no loop value is a lifted tensor (dynamo would guard on it)
                args = [a.clone() if id(a) in extra_ids else a for a in args]
            try:
                _LOOPS_BREAK[0] = breaks
                start = _perf_counter()
                try:
                    out = entry(shell, *args, *extra)
                finally:
                    _LOOPS_BREAK[0] = False
                if len(out) != n_out:
                    raise RuntimeError("the compiled body changed its outputs")
            except Exception as e:
                if not first or os.environ.get("SCIMBA_TORCH_STRICT_JIT"):
                    raise
                if not breaks:
                    # not one graph (a control-flow operator refusing its
                    # body, a graph break): graphs with the loops and
                    # conditions inside run by Python between them
                    _loop_breaks.add(key)
                    left = len(order) if hasattr(order, "__len__") else 0
                    if not _loop_pays(key, eager_seconds, left):
                        return None  # eager now; a longer loop compiles later
                    return _compiled_iterations(
                        plan,
                        fun,
                        carry,
                        ys,
                        xs_leaves,
                        xs_spec,
                        order,
                        tick,
                        until,
                        eager_seconds,
                    )
                # BACKEND DIFFERENCE (torch): a body torch.compile cannot
                # take runs eagerly, with the same values, from now on
                _loop_failed.add(key)
                reason = str(e).strip().split("\n")[0][:200]
                warnings.warn(
                    f"scimba loop body {code.co_name} ({code.co_filename}:"
                    f"{code.co_firstlineno}) runs eagerly on torch: "
                    f"{type(e).__name__}: {reason}",
                    stacklevel=3,
                )
                return None
            if first and fresh:
                # the first call of a new program compiles: its excess over an
                # eager iteration is this body's measured compile cost
                _loop_compile_cost[key] = max(
                    _perf_counter() - start - eager_seconds, 0.0
                )
            if timed is not None and not first:
                timed += 1
                if timed > 0:
                    timed_seconds += _perf_counter() - start
                if timed == _TIMED_CALLS:
                    if timed_seconds / timed > eager_seconds:
                        # the caller goes on eagerly from its own state
                        _loop_failed.add(key)
                        warnings.warn(
                            f"scimba loop body {code.co_name} ({code.co_filename}"
                            f":{code.co_firstlineno}) runs eagerly on torch: "
                            "slower compiled in pieces "
                            f"({1e3 * timed_seconds / timed:.3g} ms an iteration "
                            f"against {1e3 * eager_seconds:.3g} ms)",
                            stacklevel=3,
                        )
                        return None
                    timed = None
            first = False
            c_phys = list(out[:n_carry])
            outs.append(out[n_carry:])
            if tick is not None:
                tick()
    carry = tree_unflatten(carry_spec, [_wrap_levels(t, levels) for t in c_phys])
    return carry, outs, y_spec


#: Whether the control flow met while torch compiles a loop body runs by
#: Python, outside the graph (a graph break): set around the calls of a body
#: compiled with graph breaks (:data:`_loop_breaks`). Its ``while_loop`` and
#: ``cond`` would be torch's operators, which refuse a body with side effects
#: (a Newton loop assembling a DG operator writes Python state), and a
#: ``scan`` longer than :data:`SCAN_UNROLL_MAX` would stop the compilation.
_LOOPS_BREAK = [False]


@contextlib.contextmanager
def _not_breaking() -> Iterator[None]:
    # the compile sites called from the Python control flow keep their own
    # operators (the Krylov loop of a Newton step stays one compiled site)
    previous, _LOOPS_BREAK[0] = _LOOPS_BREAK[0], False
    try:
        yield
    finally:
        _LOOPS_BREAK[0] = previous


@torch._dynamo.disable
def _python_while(cond_fun: Any, body_fun: Any, init_val: Any) -> Any:
    """The while loop run by Python, outside the graph being compiled.

    Args:
        cond_fun: condition.
        body_fun: body.
        init_val: initial value.

    Returns:
        The final value.
    """
    with _not_breaking():
        return while_loop(cond_fun, body_fun, init_val)


@torch._dynamo.disable
def _python_cond(pred: Any, true_fun: Any, false_fun: Any, *operands: Any) -> Any:
    """The condition run by Python, outside the graph being compiled.

    Args:
        pred: predicate.
        true_fun: branch taken when it holds.
        false_fun: other branch.
        *operands: arguments of the branches.

    Returns:
        The output of the branch.
    """
    with _not_breaking():
        return cond(pred, true_fun, false_fun, *operands)


@torch._dynamo.disable
def _python_scan(*args: Any, **kwargs: Any) -> Any:
    """The scan run by Python, outside the graph being compiled.

    Args:
        *args: arguments of :func:`scan`.
        **kwargs: its keyword arguments.

    Returns:
        ``(final carry, stacked outputs)``.
    """
    with _not_breaking():
        return scan(*args, **kwargs)


def _stack_outputs(ys: list, y_spec: Any, levels: list) -> Any:
    """The flat plain outputs of every iteration, stacked as :func:`scan` does."""
    k = len(levels)
    return tree_unflatten(
        y_spec,
        [
            _wrap_levels(torch.stack([y[j] for y in ys], dim=k), levels)
            for j in range(len(ys[0]) if ys else 0)
        ],
    )


def while_loop(
    cond_fun: Any, body_fun: Any, init_val: Any, max_iter: int | None = None
) -> Any:
    """Loop while ``cond_fun(val)`` holds (``jax.lax.while_loop``).

    BACKEND DIFFERENCE (torch): under ``vmap`` the loop runs ``max_iter``
    iterations, each element keeping its value once its condition is false
    (torch cannot vmap a data-dependent loop). Without ``max_iter`` the
    enclosing ``scimba.vmap`` runs its batch one element at a time. Outside
    vmap, in modes ``"on"`` / ``"all"``, a loop worth it compiles its body
    once, the condition evaluated eagerly between calls (see :func:`scan`).

    Args:
        cond_fun: function of the carried value returning a boolean scalar.
        body_fun: function returning the next carried value.
        init_val: initial carried value (pytree).
        max_iter: bound on the iterations under ``vmap``.

    Returns:
        The final carried value.

    Raises:
        _SequentialVmapError: batched by a vmap without ``max_iter`` (caught by
            ``scimba.vmap``).
    """
    if torch.compiler.is_compiling():
        if _LOOPS_BREAK[0]:
            return _python_while(cond_fun, body_fun, init_val)
        from torch._higher_order_ops import while_loop as hop_while

        leaves, spec = tree_flatten(_as_tensors(init_val))
        out = hop_while(
            lambda *xs: cond_fun(tree_unflatten(spec, xs)),
            # copies of every output: torch's loop operators refuse an output
            # aliasing an input or another output, views included
            lambda *xs: _copies(tree_leaves(body_fun(tree_unflatten(spec, xs)))),
            # copies: torch refuses a carried value that the functions also capture
            tuple(leaf.clone() for leaf in leaves),
        )
        return tree_unflatten(spec, out)
    val = init_val
    plan = _loop_plan(body_fun)
    if plan is not None and plan[1]:
        plan = None  # vmap levels: the condition reads the batched value
    k, last = 0, 0.0
    while True:
        c = cond_fun(val)
        go = _concrete_bool(c)
        if go is None:
            break
        if not go:
            return val
        if plan is not None and k >= 2 and _loop_pays(plan[0], last, 0):
            done = _compiled_iterations(
                plan,
                _while_step(body_fun),
                val,
                [None],
                [],
                tree_flatten(None)[1],
                itertools.count(),
                until=lambda v: not _concrete_bool(cond_fun(v)),
                eager_seconds=last,
            )
            if done is not None:
                return done[0]
            plan = None
        start = _perf_counter() if plan is not None else 0.0
        val = body_fun(val)
        if plan is not None:
            last = _perf_counter() - start
            # not the first iteration of a loop: it also pays the nested
            # compile sites and caches (seconds), not the body's cost
            _loop_record(plan[0], 1, last if k else 0.0)
        k += 1
    if max_iter is None:
        # no bound to run under vmap: the enclosing scimba.vmap runs its batch
        # one element at a time instead
        raise _SequentialVmapError
    for _ in range(max_iter):
        val = _select(c, body_fun(val), val)
        c = cond_fun(val)
    return val


def fori_loop(lower: Any, upper: Any, body_fun: Any, init_val: Any, **_: Any) -> Any:
    """``body_fun(i, val)`` for ``i`` in ``[lower, upper)`` (``jax.lax.fori_loop``).

    BACKEND DIFFERENCE (torch): a Python loop, unrolled under ``torch.compile``.
    In modes ``"on"`` / ``"all"`` a loop worth it compiles its body once, the
    index then an integer tensor (as in JAX), see :func:`scan`.

    Args:
        lower: first index.
        upper: index after the last.
        body_fun: function of ``(i, val)`` returning the next value.
        init_val: initial value (pytree).

    Returns:
        The final value.
    """
    lo, hi = int(lower), int(upper)
    val = init_val
    plan = _loop_plan(body_fun) if hi - lo >= 3 else None
    last = 0.0
    for i in range(lo, hi):
        if plan is not None and i == lo + 2 and _loop_pays(plan[0], last, hi - i):
            index = torch.arange(i, hi)
            done = _compiled_iterations(
                plan,
                _fori_step(body_fun),
                val,
                [None],
                [index],
                tree_flatten(index)[1],
                range(hi - i),
                eager_seconds=last,
            )
            if done is not None:
                return done[0]
            plan = None
        start = _perf_counter() if plan is not None else 0.0
        val = body_fun(i, val)
        if plan is not None:
            last = _perf_counter() - start
            # not the first iteration of a loop: it also pays the nested
            # compile sites and caches (seconds), not the body's cost
            _loop_record(plan[0], 1, last if i > lo else 0.0)
    return val


def _fori_step(body_fun: Any) -> Any:
    # the step of a compiled fori_loop body: the index is an integer tensor,
    # as JAX's is an integer array
    return lambda val, i: (body_fun(i, val), None)


def _while_step(body_fun: Any) -> Any:
    return lambda val, _: (body_fun(val), None)


def cond(pred: Any, true_fun: Any, false_fun: Any, *operands: Any) -> Any:
    """``true_fun(*operands)`` if ``pred``, else ``false_fun`` (``jax.lax.cond``).

    Args:
        pred: boolean scalar.
        true_fun: branch taken when ``pred`` holds.
        false_fun: other branch, same output structure.
        *operands: arguments of the branches.

    Returns:
        The output of the selected branch.
    """
    if torch.compiler.is_compiling() and _LOOPS_BREAK[0]:
        return _python_cond(pred, true_fun, false_fun, *operands)
    if torch.compiler.is_compiling():
        # copies of every output: torch.cond refuses a branch returning one of
        # its inputs or a captured tensor (``lambda: state``), as the loops do
        return _none_back(
            torch.cond(
                _dynamic_leaf(pred), _copying(true_fun), _copying(false_fun), operands
            )
        )
    go = _concrete_bool(pred)
    if go is None:  # batched predicate: both branches, then select
        return _select(pred, true_fun(*operands), false_fun(*operands))
    return true_fun(*operands) if go else false_fun(*operands)


def switch(index: Any, branches: Any, *operands: Any) -> Any:
    """``branches[index](*operands)``, index clamped (``jax.lax.switch``).

    Args:
        index: integer scalar.
        branches: sequence of functions with the same output structure.
        *operands: arguments of the branches.

    Returns:
        The output of the selected branch.

    Raises:
        TypeError: the index is not an integer, as JAX refuses it.
    """
    floating = (
        index.is_floating_point() or index.is_complex()
        if isinstance(index, torch.Tensor)
        else isinstance(index, (float, complex))
    )
    if floating:
        raise TypeError(f"Index type must be an integer, got {index}")
    n = len(branches)
    i = None if torch.compiler.is_compiling() else _concrete_int(index)
    if i is not None:
        return branches[min(max(i, 0), n - 1)](*operands)
    index = torch.clamp(_dynamic_leaf(index), 0, n - 1)
    out = branches[0](*operands)
    for k in range(1, n):
        out = _select(index == k, branches[k](*operands), out)
    return out


#: Longest scan unrolled inside a compiled function (see :func:`scan`).
SCAN_UNROLL_MAX = 16


def scan(
    f: Any,
    init: Any,
    xs: Any = None,
    length: int | None = None,
    reverse: bool = False,
    **_: Any,
) -> Any:
    """Loop with a carry over the leading axis of ``xs`` (``jax.lax.scan``).

    BACKEND DIFFERENCE (torch): a Python loop. Inside a compiled
    ``scimba.jit`` the enclosing function runs eagerly: unrolled, a training
    loop took more than 15 min to compile, and torch's scan operator (a
    prototype in 2.14.1) failed on it. A scan of at most
    :data:`SCAN_UNROLL_MAX` iterations is unrolled.

    Compiled body (modes ``"on"`` and ``"all"``, outside any compilation):
    the first two iterations run eagerly (output structure, time of a warm
    iteration); when the eager time of this body so far (every loop that ran
    it), plus that of the iterations left, reaches
    its compile cost (rent or buy: the cost measured the first time this body
    compiled, else :data:`LOOP_COMPILE_SECONDS` + :data:`LOOP_COMPILE_STEPS`
    eager iterations; nothing once the body is compiled), the rest runs
    through the body compiled once
    (``fullgraph``, nothing unrolled), with every value a tensor argument:
    one compilation per body (its code and closure types, see
    :func:`_loop_key`) and structure, a fresh closure of the same body is a
    guard hit. Under ``vmap`` the batch axes are moved to the front and the
    compiled body vmaps itself; under ``grad`` / ``jvp`` the loop stays
    eager; with nothing requiring grad the compiled iterations run without
    grad, so a ``custom_vjp`` inside runs its function. A body that does not
    compile (graph break, dynamo or inductor error) warns once and runs
    eagerly from then on, with the same values. Measured on torch 2.14.1
    (symplectic Euler, 4 initial conditions, 20 Newton iterations a step):
    23.5 -> 0.62 ms a step, compilation 20 s.

    Args:
        f: function of ``(carry, x)`` returning ``(carry, y)``.
        init: initial carry.
        xs: pytree scanned over its leading axis, or None with ``length``.
        length: number of iterations when ``xs`` is None.
        reverse: scan from the end.

    Returns:
        ``(final carry, stacked ys)``.

    Raises:
        RuntimeError: called while torch compiles, for more than
            :data:`SCAN_UNROLL_MAX` iterations (``scimba.jit`` then runs the
            enclosing function eagerly).
    """
    leaves, spec = tree_flatten(xs)
    n = length if length is not None else leaves[0].shape[0]
    if torch.compiler.is_compiling() and n > SCAN_UNROLL_MAX and _LOOPS_BREAK[0]:
        return _python_scan(f, init, xs, length, reverse)
    if torch.compiler.is_compiling() and n > SCAN_UNROLL_MAX:
        # a few iterations are unrolled (a smoother's passes, a training loop
        # compiled one epoch at a time); a long loop is not
        raise RuntimeError(_SCAN_UNDER_COMPILE)
    order = range(n - 1, -1, -1) if reverse else range(n)
    # scan_tqdm's body: the inner body compiles, the bar is updated outside
    body = getattr(f, "_scimba_loop_body", f)
    plan = _loop_plan(body) if n >= 3 else None
    carry, ys, last = init, [], 0.0
    for k, i in enumerate(order):
        if plan is not None and k == 2 and _loop_pays(plan[0], last, n - 2):
            # compiled from the third iteration: the first two give the
            # output structure and the time of a warm eager iteration
            done = _compiled_iterations(
                plan,
                body,
                carry,
                ys,
                leaves,
                spec,
                order[2:],
                tick=getattr(f, "_scimba_loop_tick", None),
                eager_seconds=last,
            )
            if done is not None:
                carry, outs, y_spec = done
                if reverse:
                    outs.reverse()
                return carry, _stack_outputs(outs, y_spec, plan[1])
            plan = None
        x = None if xs is None else tree_unflatten(spec, [leaf[i] for leaf in leaves])
        start = _perf_counter() if plan is not None else 0.0
        carry, y = f(carry, x)
        if plan is not None:
            last = _perf_counter() - start
            # not the first iteration of a loop: it also pays the nested
            # compile sites and caches (seconds), not the body's cost
            _loop_record(plan[0], 1, last if k else 0.0)
        ys.append(y)
    if reverse:
        ys.reverse()
    if not ys or ys[0] is None:
        return carry, None
    # outputs as arrays, as JAX stacks them (a Python float is one)
    return carry, tree_map(
        lambda *ts: torch.stack([_torch_numpy.asarray(t) for t in ts]), *ys
    )


def map(f: Any, xs: Any, batch_size: int | None = None) -> Any:  # noqa: A001
    """``f`` applied to each slice of ``xs`` along its leading axis (``jax.lax.map``).

    Args:
        f: function of one slice.
        xs: pytree mapped over its leading axis.
        batch_size: slices evaluated together by ``vmap``; one at a time when None.

    Returns:
        The stacked outputs.
    """
    if batch_size is not None:
        # As jax.lax.map: None leaves and numpy arrays in `xs` (torch.func
        # refuses both).
        return _restore(
            torch.func.vmap(_wrap(f), chunk_size=batch_size, randomness="error")(
                _hide(xs)
            )
        )
    if torch.compiler.is_compiling():
        # BACKEND DIFFERENCE (torch): no carry, so while compiling every slice
        # at once by vmap. scan is refused here and the map higher-order op
        # needs a complete capture; a Python loop traced the body once per
        # slice (FEM: the cell assembly 8 times, 5 s of a 7 s trace). The
        # memory saving of chunking is given up inside a compiled function.
        return _restore(torch.func.vmap(_wrap(f), randomness="error")(_hide(xs)))
    return scan(lambda c, x: (c, f(x)), None, xs)[1]


def dynamic_slice(operand: Any, start_indices: Any, slice_sizes: Any) -> torch.Tensor:
    """Slice of size ``slice_sizes`` at traced starts (``jax.lax.dynamic_slice``).

    As in JAX, each start is clamped so that the slice fits in ``operand``.

    Args:
        operand: tensor.
        start_indices: one start per axis (ints or scalar tensors).
        slice_sizes: static size per axis.

    Returns:
        The slice.
    """
    operand = _torch_numpy.asarray(operand)
    index = []
    for axis, (start, size) in enumerate(zip(start_indices, slice_sizes, strict=True)):
        start = torch.clamp(torch.as_tensor(start), 0, operand.shape[axis] - size)
        shape = [1] * operand.ndim
        shape[axis] = size
        index.append((start + torch.arange(size)).reshape(shape))
    return operand[tuple(index)]


def dynamic_slice_in_dim(
    operand: Any, start_index: Any, slice_size: int, axis: int = 0
) -> torch.Tensor:
    """Slice of ``slice_size`` along one axis at a traced start.

    ``jax.lax.dynamic_slice_in_dim``: :func:`dynamic_slice` with start 0 and
    the full size on the other axes.

    Args:
        operand: tensor.
        start_index: start along ``axis`` (int or scalar tensor).
        slice_size: static size along ``axis``.
        axis: sliced axis.

    Returns:
        The slice.
    """
    operand = _torch_numpy.asarray(operand)
    axis = axis % operand.ndim
    starts = [0] * operand.ndim
    sizes = list(operand.shape)
    starts[axis], sizes[axis] = start_index, slice_size
    return dynamic_slice(operand, starts, sizes)


def slice_in_dim(
    operand: Any, start_index: int, limit_index: int, stride: int = 1, axis: int = 0
) -> torch.Tensor:
    """Static slice along one axis (``jax.lax.slice_in_dim``).

    Args:
        operand: tensor.
        start_index: first index.
        limit_index: index after the last.
        stride: step.
        axis: sliced axis.

    Returns:
        The slice.
    """
    operand = _torch_numpy.asarray(operand)
    index = [slice(None)] * operand.ndim
    index[axis] = slice(start_index, limit_index, stride)
    return operand[tuple(index)]


class _LinearSolveRule:
    """The rules of every custom_linear_solve, as _Call.run reads a rule."""

    def __init__(self) -> None:
        self._unwrap_constants = False
        self.__name__ = "custom_linear_solve"


_LINEAR_SOLVE_RULE = _LinearSolveRule()


class _LinearMap(torch.autograd.Function):
    """A linear map given by a solver, differentiable to any order.

    Its vjp is the transposed map and its jvp the map itself, both again a
    ``_LinearMap``: a derivative never goes through the solver's iterations
    (which stop at once on a zero right-hand side). ``call.box["apply"]``
    maps leaves to leaves, ``call.box["swapped"]`` is the transposed map's
    call.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(call: _Call, *leaves: Any) -> Any:
        return tuple(call.run(call.box["apply"], *leaves))

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple, output: Any) -> None:
        ctx.call = inputs[0]

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> Any:
        call = ctx.call
        return _LinearMap.apply(call, *tangents[len(tangents) - call.n :])

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> Any:
        return (None, *_LinearMap.apply(ctx.call.box["swapped"], *grads))


class _SolveCorrection(torch.autograd.Function):
    """``A^-1 r`` with a zero value: the derivative of a converged solve.

    ``r = b - A x*`` vanishes at convergence; the value is taken as zero (the
    solve's own), the tangent of ``r`` is mapped by the solver, its cotangent
    by the transposed solver.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(call: _Call, *leaves: Any) -> Any:
        return tuple(torch.zeros_like(r) for r in leaves)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple, output: Any) -> None:
        ctx.call = inputs[0]

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> Any:
        call = ctx.call
        tangents = tangents[len(tangents) - call.n :]
        return _LinearMap.apply(call.box["solve"], *tangents)

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> Any:
        return (None, *_LinearMap.apply(ctx.call.box["transpose"], *grads))


def _custom_linear_solve(
    matvec: Any,
    b: Any,
    solve: Any,
    transpose_solve: Any = None,
    symmetric: bool = False,
    has_aux: bool = False,
) -> Any:
    """``solve(matvec, b)`` with implicit derivatives (``jax.lax.custom_linear_solve``).

    As JAX: the solver's iterations are never differentiated, a derivative
    costs one more solve (``transpose_solve``, or ``solve`` when symmetric,
    in reverse mode). The solution ``x*`` is computed outside the graph and
    written ``x* + A^-1 (b - A x*)`` (see _SolveCorrection): the residual
    carries the dependence on ``b`` and on what ``matvec`` closes over, so
    ``dx = A^-1 (db - dA x*)``. Differentiating the iterations instead was
    silently wrong: a zero right-hand side stops the loop before its first
    iteration, and ``linear_transpose`` linearizes at zero.

    BACKEND DIFFERENCE (torch): inside torch.compile the iterations are
    differentiated (custom rules do not compile); second derivatives of the
    solve are not supported.

    Args:
        matvec: the linear operator.
        b: right-hand side (array or pytree of arrays).
        solve: ``(matvec, b) -> x`` (or ``(x, aux)`` with ``has_aux``).
        transpose_solve: ``(vecmat, b) -> x`` for the transposed system.
        symmetric: the operator is symmetric (``solve`` serves both ways).
        has_aux: ``solve`` returns ``(x, aux)``.

    Returns:
        ``x``, or ``(x, aux)``.
    """
    if torch.compiler.is_compiling():
        return solve(matvec, b)

    def solution(out: Any) -> Any:
        return out[0] if has_aux else out

    b = tree_map(_torch_numpy.asarray, b)
    with torch.no_grad():
        out = solve(matvec, tree_map(lambda t: t.detach(), b))
    x_star = tree_map(lambda t: t.detach(), solution(out))
    residual = tree_map(lambda u, v: u - v, b, matvec(x_star))
    leaves, treedef = tree_flatten(residual)

    def forward_solve(*tangents: Any) -> list:
        return tree_leaves(solution(solve(matvec, tree_unflatten(treedef, tangents))))

    def transposed_solve(*cotangents: Any) -> list:
        ct = tree_unflatten(treedef, list(cotangents))
        if symmetric:
            return tree_leaves(solution(solve(matvec, ct)))
        if transpose_solve is None:
            raise TypeError(
                "custom_linear_solve: reverse mode of a non-symmetric operator "
                "needs transpose_solve"
            )
        transposed = linear_transpose(matvec, x_star)

        def vecmat(y: Any) -> Any:
            return transposed(y)[0]

        return tree_leaves(solution(transpose_solve(vecmat, ct)))

    call = _Call(_LINEAR_SOLVE_RULE, {}, treedef, len(leaves))
    solve_call = _Call(_LINEAR_SOLVE_RULE, {}, treedef, len(leaves))
    transpose_call = _Call(_LINEAR_SOLVE_RULE, {}, treedef, len(leaves))
    solve_call.box.update(apply=forward_solve, swapped=transpose_call)
    transpose_call.box.update(apply=transposed_solve, swapped=solve_call)
    call.box["solve"], call.box["transpose"] = solve_call, transpose_call
    correction = tree_unflatten(treedef, list(_SolveCorrection.apply(call, *leaves)))
    x = tree_map(lambda u, v: u + v, x_star, correction)
    return (x, out[1]) if has_aux else x


# ------------------------------------------- the rest of the JAX namespace
# Same layout as JAX (scimba.lax, scimba.nn, scimba.scipy.linalg...). A
# JAX name without a torch version yet raises NotImplementedError naming it.


class _Namespace:
    """Torch counterpart of a JAX submodule; other names raise NotImplementedError."""

    def __init__(self, path: str, **members: Any) -> None:
        self._path = path
        self.__dict__.update(members)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise NotImplementedError(
            f"scimba.{self._path}.{name} (torch) is not implemented yet"
        )


Array = torch.Tensor


class ShapeDtypeStruct:
    """Shape and dtype of an array, without data (``jax.ShapeDtypeStruct``)."""

    def __init__(self, shape: Any, dtype: Any) -> None:
        self.shape = tuple(shape)
        self.dtype = _torch_numpy.dtype(dtype)


def eval_shape(fun: Any, *args: Any, **kwargs: Any) -> Any:
    """Shapes and dtypes of ``fun``'s outputs (``jax.eval_shape``).

    BACKEND DIFFERENCE (torch): ``fun`` is run (JAX only traces it), on zeros
    where a :class:`ShapeDtypeStruct` is given; used at preparation, where one
    evaluation costs nothing that matters. Called on the struct itself, any
    arithmetic raised: a caller catching it (a field model probing a field's
    shape) silently took the wrong class, and under torch.compile it stopped
    the compilation.

    Args:
        fun: function.
        *args: positional arguments.
        **kwargs: keyword arguments.

    Returns:
        A pytree of :class:`ShapeDtypeStruct` shaped like the outputs.
    """

    def zeros(leaf: Any) -> Any:
        if isinstance(leaf, ShapeDtypeStruct):
            return torch.zeros(leaf.shape, dtype=leaf.dtype)
        return leaf

    args, kwargs = tree_map(zeros, (args, kwargs))
    out = fun(*args, **kwargs)
    return tree_map(
        lambda leaf: ShapeDtypeStruct(
            _torch_numpy.asarray(leaf).shape, _torch_numpy.asarray(leaf).dtype
        ),
        out,
    )


def _segment_sum(
    data: Any, segment_ids: Any, num_segments: int | None = None, **_: Any
) -> torch.Tensor:
    data, ids = _torch_numpy.asarray(data), _torch_numpy.asarray(segment_ids)
    n = int(ids.max()) + 1 if num_segments is None else num_segments
    # JAX drops out-of-range ids: they land in an extra segment, cut off after
    # (a copy of the index, where masking the data copied the data).
    ids = torch.where((ids >= 0) & (ids < n), ids, n)
    out = torch.zeros((n + 1, *data.shape[1:]), dtype=data.dtype)
    return out.index_add(0, ids, data)[:n]


def _segment_max(
    data: Any, segment_ids: Any, num_segments: int | None = None, **_: Any
) -> torch.Tensor:
    data, ids = _torch_numpy.asarray(data), _torch_numpy.asarray(segment_ids)
    n = int(ids.max()) + 1 if num_segments is None else num_segments
    lowest = -torch.inf if data.is_floating_point() else torch.iinfo(data.dtype).min
    out = torch.full((n, *data.shape[1:]), lowest, dtype=data.dtype)
    index = ids.reshape(ids.shape + (1,) * (data.ndim - 1)).expand_as(data)
    return out.scatter_reduce(0, index, data, reduce="amax", include_self=True)


def _lu_factor(a: Any, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lu, pivots = torch.linalg.lu_factor(_torch_numpy.asarray(a))
    return lu, pivots - 1  # torch pivots are 1-based, scipy/JAX 0-based


def _lu_solve(lu_and_piv: Any, b: Any, trans: int = 0, **_: Any) -> torch.Tensor:
    lu, piv = lu_and_piv
    b = _torch_numpy.asarray(b)
    vec = b.ndim == lu.ndim - 1
    out = torch.linalg.lu_solve(
        lu, piv + 1, b[..., None] if vec else b, adjoint=trans != 0
    )
    return out[..., 0] if vec else out


def _solve_triangular(
    a: Any,
    b: Any,
    trans: int = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    **_: Any,
) -> torch.Tensor:
    a, b = _torch_numpy.asarray(a), _torch_numpy.asarray(b)
    if trans:
        a, lower = a.mT, not lower
    vec = b.ndim == a.ndim - 1
    out = torch.linalg.solve_triangular(
        a, b[..., None] if vec else b, upper=not lower, unitriangular=unit_diagonal
    )
    return out[..., 0] if vec else out


def _cho_factor(a: Any, lower: bool = False, **_: Any) -> tuple[torch.Tensor, bool]:
    c = _torch_numpy.cholesky_nan(_torch_numpy.asarray(a), upper=not lower)
    return c, lower


def _cho_solve(c_and_lower: Any, b: Any, **_: Any) -> torch.Tensor:
    c, lower = c_and_lower
    b = _torch_numpy.asarray(b)
    vec = b.ndim == c.ndim - 1
    out = torch.cholesky_solve(b[..., None] if vec else b, c, upper=not lower)
    return out[..., 0] if vec else out


def _block_diag(*arrs: Any) -> torch.Tensor:
    return torch.block_diag(*[torch.atleast_2d(_torch_numpy.asarray(a)) for a in arrs])


def _mirror_index(index: torch.Tensor, size: int) -> torch.Tensor:
    s = size - 1  # half-wavelength of the triangular wave
    return torch.abs(torch.remainder(index + s, 2 * s) - s)


_MAP_COORDINATES_INDEX_FIXERS = {
    "constant": lambda index, size: index,
    "nearest": lambda index, size: torch.clamp(index, 0, size - 1),
    "wrap": lambda index, size: torch.remainder(index, size),
    "mirror": _mirror_index,
    "reflect": lambda index, size: torch.div(
        _mirror_index(2 * index + 1, 2 * size + 1) - 1, 2, rounding_mode="floor"
    ),
}


def _map_coordinates(
    input: Any,  # noqa: A002
    coordinates: Any,
    order: int,
    mode: str = "constant",
    cval: Any = 0.0,
) -> torch.Tensor:
    """Interpolate ``input`` at ``coordinates`` (``jax.scipy.ndimage.map_coordinates``).

    Args:
        input: array of ``ndim`` dimensions.
        coordinates: sequence of ``ndim`` arrays of the same shape, the
            (fractional) indices where to interpolate.
        order: 0 (nearest) or 1 (linear), as JAX.
        mode: ``"constant"``, ``"nearest"``, ``"wrap"``, ``"mirror"`` or
            ``"reflect"``.
        cval: value outside the array in the ``"constant"`` mode.

    Returns:
        The interpolated values, of the shape of the coordinates and the dtype
        of ``input``.

    Raises:
        ValueError: the number of coordinates is not ``input.ndim``.
        NotImplementedError: an unsupported mode, or ``order > 1``.
    """
    x = _torch_numpy.asarray(input)
    coords = [_torch_numpy.asarray(c) for c in coordinates]
    if len(coords) != x.ndim:
        raise ValueError(
            "coordinates must be a sequence of length input.ndim, but "
            f"{len(coords)} != {x.ndim}"
        )
    fixer = _MAP_COORDINATES_INDEX_FIXERS.get(mode)
    if fixer is None:
        raise NotImplementedError(
            f"scimba.scipy.ndimage.map_coordinates does not support mode {mode!r}"
        )
    nodes_per_axis = []
    for c, size in zip(coords, x.shape, strict=True):
        if order == 0:
            if torch.is_floating_point(c):  # half away from zero, as lax.round
                c = torch.sign(c) * torch.floor(torch.abs(c) + 0.5)
            nodes = [(c.to(torch.int64), None)]
        elif order == 1:
            lower = torch.floor(c)
            upper_weight = c - lower
            index = lower.to(torch.int64)
            nodes = [(index, 1 - upper_weight), (index + 1, upper_weight)]
        else:
            raise NotImplementedError(
                "scimba.scipy.ndimage.map_coordinates requires order <= 1"
            )
        axis_nodes = []
        for index, weight in nodes:
            valid = (index >= 0) & (index < size) if mode == "constant" else None
            axis_nodes.append((fixer(index, size), valid, weight))
        nodes_per_axis.append(axis_nodes)
    cval_t = torch.as_tensor(cval, dtype=x.dtype, device=x.device)
    result = None
    for combo in itertools.product(*nodes_per_axis):
        indices = tuple(
            torch.clamp(i, 0, n - 1) if mode == "constant" else i
            for (i, _, _), n in zip(combo, x.shape, strict=True)
        )
        contribution = x[indices]
        validities = [v for _, v, _ in combo if v is not None]
        if validities:
            contribution = torch.where(
                functools.reduce(operator.and_, validities), contribution, cval_t
            )
        weights = [w for _, _, w in combo if w is not None]
        if weights:
            contribution = functools.reduce(operator.mul, weights) * contribution
        result = contribution if result is None else result + contribution
    if not torch.is_floating_point(x) and not torch.is_complex(x):
        result = torch.sign(result) * torch.floor(torch.abs(result) + 0.5)
    return result.to(x.dtype)


def _cummax(operand: Any, axis: int = 0, reverse: bool = False) -> torch.Tensor:
    x = _torch_numpy.asarray(operand)
    if reverse:
        return torch.flip(torch.cummax(torch.flip(x, (axis,)), axis).values, (axis,))
    return torch.cummax(x, axis).values


def _top_k(operand: Any, k: int, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    values, indices = torch.topk(_torch_numpy.asarray(operand), k, dim=-1)
    return values, indices.to(torch.int32)  # JAX returns int32 indices


def _dynamic_index_in_dim(
    operand: Any, index: Any, axis: int = 0, keepdims: bool = True
) -> torch.Tensor:
    x = _torch_numpy.asarray(operand)
    starts = [0] * x.ndim
    starts[axis] = index
    sizes = list(x.shape)
    sizes[axis] = 1
    out = dynamic_slice(x, starts, sizes)
    return out if keepdims else out.squeeze(axis)


def _optimization_barrier(operand: Any) -> Any:
    """``operand`` unchanged (``jax.lax.optimization_barrier``).

    BACKEND DIFFERENCE (torch): the barrier orders XLA's fusion and scheduling
    and has no effect on values; torch evaluates in program order, so the
    identity keeps the semantics.

    Args:
        operand: A pytree of arrays.

    Returns:
        ``operand``.
    """
    return operand


lax = _Namespace(
    "lax",
    optimization_barrier=_optimization_barrier,
    while_loop=while_loop,
    fori_loop=fori_loop,
    cond=cond,
    switch=switch,
    scan=scan,
    map=map,
    dynamic_slice=dynamic_slice,
    dynamic_slice_in_dim=dynamic_slice_in_dim,
    slice_in_dim=slice_in_dim,
    dynamic_index_in_dim=_dynamic_index_in_dim,
    stop_gradient=stop_gradient,
    max=_torch_numpy.maximum,
    add=lambda x, y: torch.add(*_torch_numpy._pair(x, y)),
    rem=lambda x, y: torch.fmod(*_torch_numpy._pair(x, y)),  # C remainder, as lax.rem
    cummax=_cummax,
    top_k=_top_k,
    custom_linear_solve=_custom_linear_solve,
)


def _one_hot(x: Any, num_classes: int, dtype: Any = None, axis: int = -1) -> Any:
    """One-hot encoding (``jax.nn.one_hot``), by comparison with ``arange``.

    torch.nn.functional.one_hot checks the range of its input (``.item()``),
    which vmap refuses.
    """
    x = _torch_numpy.asarray(x)
    d = torch.get_default_dtype() if dtype is None else _torch_numpy.dtype(dtype)
    classes = torch.arange(num_classes, device=x.device)
    out = (x[..., None] == classes).to(d)
    return _torch_numpy.moveaxis(out, -1, axis)


def _dot_product_attention(
    query: Any,
    key: Any,
    value: Any,
    bias: Any = None,
    mask: Any = None,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    query_seq_lengths: Any = None,
    key_value_seq_lengths: Any = None,
    local_window_size: Any = None,
    implementation: Any = None,
    return_residual: bool = False,
) -> Any:
    """Scaled dot-product attention (``jax.nn.dot_product_attention``).

    Layout of JAX: ``(..., T, N, H)`` for the queries, ``(..., S, N, H)`` for
    the keys and values, ``bias`` and ``mask`` broadcastable to
    ``(..., N, T, S)``; ``mask`` is ``True`` where attention is allowed.
    Computed by ``torch.nn.functional.scaled_dot_product_attention`` (fused
    kernels).

    BACKEND DIFFERENCE (torch): on MPS the logits are formed by ``einsum``:
    under ``torch.func.vmap`` the MPS kernel has no derivative
    (``_scaled_dot_product_attention_math_for_mps``, torch 2.14), and outside
    vmap it was measured no faster than ``einsum``. On CPU the fused kernel
    has no batching rule, so under vmap torch loops over the batch (measured
    still twice as fast as ``einsum``, 34 against 69 ms). The fused kernel is
    differentiable once: a second derivative raises (``derivative for
    aten::_scaled_dot_product_flash_attention_for_cpu_backward is not
    implemented``, torch 2.14); write the attention with ``einsum`` where
    second derivatives are taken. The sequence
    lengths, local windows, ``implementation`` and ``return_residual`` of JAX
    are not provided.

    Args:
        query: ``(..., T, N, H)``.
        key: ``(..., S, N, H)``.
        value: ``(..., S, N, H)``.
        bias: added to the logits, broadcastable to ``(..., N, T, S)``.
        mask: ``True`` where allowed, broadcastable to ``(..., N, T, S)``.
        scale: the logits' factor; default ``1 / sqrt(H)``.
        is_causal: a causal mask.
        query_seq_lengths: not provided.
        key_value_seq_lengths: not provided.
        local_window_size: not provided.
        implementation: not provided.
        return_residual: not provided.

    Returns:
        ``(..., T, N, H)``.

    Raises:
        NotImplementedError: one of the options torch does not provide.
    """
    if (
        query_seq_lengths is not None
        or key_value_seq_lengths is not None
        or local_window_size is not None
        or implementation is not None
        or return_residual
    ):
        raise NotImplementedError(
            "scimba.nn.dot_product_attention: sequence lengths, local windows, "
            "implementation and return_residual (torch)"
        )
    q, k, v = (_torch_numpy.asarray(x).transpose(-3, -2) for x in (query, key, value))
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    attn_mask = None if bias is None else _torch_numpy.asarray(bias).to(q.dtype)
    if mask is not None:
        lowest = torch.finfo(q.dtype).min
        mask = _torch_numpy.asarray(mask)
        attn_mask = torch.where(
            mask, 0.0 if attn_mask is None else attn_mask, lowest
        ).to(q.dtype)
    if q.device.type == "mps":
        logits = torch.einsum("...td,...sd->...ts", q, k) * scale
        if attn_mask is not None:
            logits = logits + attn_mask
        if is_causal:
            t, s_ = logits.shape[-2:]
            causal = torch.ones(t, s_, dtype=torch.bool, device=q.device).tril()
            logits = logits.masked_fill(~causal, torch.finfo(q.dtype).min)
        out = torch.einsum("...ts,...sd->...td", torch.softmax(logits, dim=-1), v)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale
        )
    return out.transpose(-3, -2)


nn = _Namespace(
    "nn",
    sigmoid=lambda x: torch.sigmoid(_torch_numpy.asarray(x)),
    relu=lambda x: torch.relu(_torch_numpy.asarray(x)),
    tanh=lambda x: torch.tanh(_torch_numpy.asarray(x)),
    softplus=lambda x: torch.nn.functional.softplus(_torch_numpy.asarray(x)),
    silu=lambda x: torch.nn.functional.silu(_torch_numpy.asarray(x)),
    # jax.nn.gelu defaults to the tanh approximation, torch to the exact form
    gelu=lambda x, approximate=True: torch.nn.functional.gelu(
        _torch_numpy.asarray(x), approximate="tanh" if approximate else "none"
    ),
    softmax=lambda x, axis=-1: torch.softmax(_torch_numpy.asarray(x), dim=axis),
    dot_product_attention=_dot_product_attention,
    one_hot=lambda x, num_classes, dtype=None, axis=-1: _one_hot(
        x, num_classes, dtype, axis
    ),
)


def _dct_matrix(n: int, dtype: Any, device: Any) -> torch.Tensor:
    """Orthonormal DCT-II matrix ``C[k, j] = s_k cos(pi k (2 j + 1) / 2n)``."""
    k = torch.arange(n, device=device)[:, None]
    j = torch.arange(n, device=device)[None, :]
    # k (2 j + 1) reduced modulo 4 n in integers: the cosine's argument stays
    # below 2 pi (at n = 1185 the raw one reached 4e3 rad, error 7e-13)
    m = (k * (2 * j + 1)) % (4 * n)
    c = torch.cos(torch.pi * m.to(dtype) / (2 * n)) * (2.0 / n) ** 0.5
    c[0] = c[0] / 2.0**0.5
    return c


def _dct_along(x: Any, axes: Any, inverse: bool, type: int, norm: Any) -> Any:  # noqa: A002
    """Orthonormal DCT-II (or its inverse) along ``axes``, by matrices.

    BACKEND DIFFERENCE (torch): no DCT in torch.fft; the orthonormal matrix
    along each axis (exact, differentiable, O(n^2) per axis instead of O(n log n)).
    """
    if type != 2 or norm != "ortho":
        raise NotImplementedError("scimba.scipy.fft.dct (torch): type=2, norm='ortho'")
    x = _torch_numpy.asarray(x)
    if not x.is_floating_point():
        x = x.to(torch.get_default_dtype())
    if axes is None:
        axes = tuple(range(x.ndim))
    elif isinstance(axes, int):
        axes = (axes,)
    for axis in axes:
        c = _dct_matrix(x.shape[axis], x.dtype, x.device)
        moved = _torch_numpy.moveaxis(x, axis, -1)
        moved = moved @ (c if inverse else c.T)
        x = _torch_numpy.moveaxis(moved, -1, axis)
    return x


def _same_padding(size: int, window: int, stride: int, dilation: int) -> tuple:
    """JAX's ``"SAME"`` padding of one axis: ``(low, high)``."""
    out = -(-size // stride)
    total = max((out - 1) * stride + (window - 1) * dilation + 1 - size, 0)
    return total // 2, total - total // 2


def _paddings(
    padding: Any, sizes: Any, windows: Any, strides: Any, dilations: Any
) -> list:
    """``(low, high)`` per spatial axis from ``"SAME"``, ``"VALID"`` or pairs."""
    if isinstance(padding, str):
        if padding.upper() == "VALID":
            return [(0, 0)] * len(sizes)
        if padding.upper() == "SAME":
            return [
                _same_padding(n, w, s, d)
                for n, w, s, d in zip(sizes, windows, strides, dilations, strict=True)
            ]
        raise ValueError(f"padding {padding!r}")
    return [tuple(int(v) for v in pair) for pair in padding]


def _pad_spatial(x: torch.Tensor, pads: list, value: float = 0.0) -> torch.Tensor:
    """Pad the trailing spatial axes of ``x`` (layout ``N, C, *spatial``)."""
    flat = [v for low, high in reversed(pads) for v in (low, high)]
    if not builtins.any(flat):
        return x
    return torch.nn.functional.pad(x, flat, value=value)


def _conv_general_dilated(
    lhs: Any,
    rhs: Any,
    window_strides: Any,
    padding: Any,
    lhs_dilation: Any = None,
    rhs_dilation: Any = None,
    dimension_numbers: Any = None,
    feature_group_count: int = 1,
    **_: Any,
) -> torch.Tensor:
    """N-d convolution (``jax.lax.conv_general_dilated``), cross-correlation as JAX.

    Dimension numbers as three strings (``("NHWC", "HWIO", "NHWC")``) or the
    default ``NC...`` / ``OI...``; no ``lhs_dilation`` (transposed convolution).
    """
    if lhs_dilation is not None and builtins.any(d != 1 for d in lhs_dilation):
        raise NotImplementedError("scimba.lax.conv_general_dilated(lhs_dilation)")
    lhs, rhs = _torch_numpy.asarray(lhs), _torch_numpy.asarray(rhs)
    dim = lhs.ndim - 2
    if dimension_numbers is None:
        lhs_spec, rhs_spec, out_spec = (
            "NC" + "HWD"[:dim],
            "OI" + "HWD"[:dim],
            "NC" + "HWD"[:dim],
        )
    else:
        lhs_spec, rhs_spec, out_spec = dimension_numbers
    spatial = [c for c in lhs_spec if c not in "NC"]
    x = lhs.permute(
        [lhs_spec.index(c) for c in "NC"] + [lhs_spec.index(c) for c in spatial]
    )
    w = rhs.permute(
        [rhs_spec.index(c) for c in "OI"] + [rhs_spec.index(c) for c in spatial]
    )
    strides = tuple(window_strides)
    dilations = (1,) * dim if rhs_dilation is None else tuple(rhs_dilation)
    pads = _paddings(padding, x.shape[2:], w.shape[2:], strides, dilations)
    x = _pad_spatial(x, pads)
    conv = (
        torch.nn.functional.conv1d,
        torch.nn.functional.conv2d,
        torch.nn.functional.conv3d,
    )[dim - 1]
    y = conv(x, w, stride=strides, dilation=dilations, groups=feature_group_count)
    order = ["N", "C"] + spatial
    return y.permute([order.index(c) for c in out_spec])


def _reduce_window(
    operand: Any,
    init_value: Any,
    computation: Any,
    window_dimensions: Any,
    window_strides: Any,
    padding: Any,
    **_: Any,
) -> torch.Tensor:
    """Windowed max or sum (``jax.lax.reduce_window``), windows of 1 off space.

    Only ``lax.max`` and ``lax.add``, over the axes whose window is not 1 (the
    pooling layers: spatial axes, channel window 1).
    """
    x = _torch_numpy.asarray(operand)
    windows, strides = tuple(window_dimensions), tuple(window_strides)
    pooled = [k for k, w in enumerate(windows) if w != 1 or strides[k] != 1]
    kept = [k for k in range(x.ndim) if k not in pooled]
    if not 1 <= len(pooled) <= 3:
        raise NotImplementedError("scimba.lax.reduce_window: 1 to 3 windowed axes")
    # layout (batch of the other axes, 1, *pooled)
    moved = x.permute(kept + pooled)
    lead = moved.shape[: len(kept)]
    y = moved.reshape(-1, 1, *moved.shape[len(kept) :])
    w = tuple(windows[k] for k in pooled)
    s = tuple(strides[k] for k in pooled)
    pads = _paddings(padding, y.shape[2:], w, s, (1,) * len(w))
    if computation is lax.max:
        y = _pad_spatial(y, pads, value=float(init_value))
        pool = (
            torch.nn.functional.max_pool1d,
            torch.nn.functional.max_pool2d,
            torch.nn.functional.max_pool3d,
        )[len(w) - 1]
        y = pool(y, w, s)
    elif computation is lax.add:
        y = _pad_spatial(y, pads, value=0.0)
        pool = (
            torch.nn.functional.avg_pool1d,
            torch.nn.functional.avg_pool2d,
            torch.nn.functional.avg_pool3d,
        )[len(w) - 1]
        y = pool(y, w, s) * float(np.prod(w)) + float(init_value)
    else:
        raise NotImplementedError("scimba.lax.reduce_window: lax.max or lax.add")
    out = y.reshape(*lead, *y.shape[2:])
    inverse = [0] * x.ndim
    for position, k in enumerate(kept + pooled):
        inverse[k] = position
    return out.permute(inverse)


def _bitcast_convert_type(operand: Any, new_dtype: Any) -> torch.Tensor:
    """Reinterpret the bits (``jax.lax.bitcast_convert_type``), same item size."""
    return _torch_numpy.asarray(operand).view(_torch_numpy.dtype(new_dtype))


def _gmres(
    A: Any,  # noqa: N803
    b: Any,
    x0: Any = None,
    *,
    tol: float = 1e-5,
    atol: float = 0.0,
    restart: int = 20,
    maxiter: int | None = None,
    M: Any = None,  # noqa: N803
    **_: Any,
) -> tuple:
    """Restarted GMRES (``jax.scipy.sparse.linalg.gmres``), left-preconditioned.

    Stops when ``||M (b - A x)|| <= max(tol ||M b||, atol)``.

    Args:
        A: matrix or linear function.
        b: right-hand side.
        x0: starting iterate (zeros when None).
        tol: relative tolerance.
        atol: absolute tolerance.
        restart: Krylov space size before a restart.
        maxiter: number of restart cycles (10 n when None).
        M: preconditioner, matrix or function approximating ``A^-1``.

    Returns:
        ``(x, info)``, ``info`` 0 when converged, else the cycles run.
    """
    b = _torch_numpy.asarray(b)
    shape = b.shape
    apply = (lambda v: A @ v) if isinstance(A, torch.Tensor) else A
    precond = (
        (lambda v: v)
        if M is None
        else ((lambda v: M @ v) if isinstance(M, torch.Tensor) else M)
    )

    def op(v: torch.Tensor) -> torch.Tensor:
        return precond(apply(v.reshape(shape))).reshape(-1)

    x = (
        torch.zeros_like(b).reshape(-1)
        if x0 is None
        else _torch_numpy.asarray(x0).reshape(-1).clone()
    )
    rhs = precond(b).reshape(-1)
    bound = builtins.max(tol * float(torch.linalg.vector_norm(rhs)), atol)
    n = rhs.numel()
    cycles = maxiter if maxiter is not None else 10 * n
    m = builtins.min(restart, n)
    for cycle in range(cycles):
        r = rhs - op(x)
        beta = torch.linalg.vector_norm(r)
        if float(beta) <= bound:
            return x.reshape(shape), 0
        basis = [r / beta]
        h = torch.zeros(m + 1, m, dtype=b.dtype, device=b.device)
        k_used = 0
        for k in range(m):
            w = op(basis[k])
            for j in range(k + 1):
                h[j, k] = torch.dot(basis[j], w)
                w = w - h[j, k] * basis[j]
            h[k + 1, k] = torch.linalg.vector_norm(w)
            k_used = k + 1
            if float(h[k + 1, k]) <= 1e-14 * float(beta):
                break
            basis.append(w / h[k + 1, k])
        e1 = torch.zeros(k_used + 1, dtype=b.dtype, device=b.device)
        e1[0] = beta
        y = torch.linalg.lstsq(h[: k_used + 1, :k_used], e1[:, None]).solution[:, 0]
        x = x + torch.stack(basis[:k_used], dim=1) @ y
    converged = float(torch.linalg.vector_norm(rhs - op(x))) <= bound
    return x.reshape(shape), 0 if converged else cycles


lax.conv_general_dilated = _conv_general_dilated
lax.reduce_window = _reduce_window
lax.bitcast_convert_type = _bitcast_convert_type

scipy = _Namespace(
    "scipy",
    linalg=_Namespace(
        "scipy.linalg",
        lu_factor=_lu_factor,
        lu_solve=_lu_solve,
        solve_triangular=_solve_triangular,
        cho_factor=_cho_factor,
        cho_solve=_cho_solve,
        block_diag=_block_diag,
    ),
    sparse=_Namespace(
        "scipy.sparse", linalg=_Namespace("scipy.sparse.linalg", gmres=_gmres)
    ),
    ndimage=_Namespace("scipy.ndimage", map_coordinates=_map_coordinates),
    fft=_Namespace(
        "scipy.fft",
        dct=lambda x, type=2, n=None, axis=-1, norm=None: _dct_along(  # noqa: A002
            x, axis, False, type, norm
        ),
        idct=lambda x, type=2, n=None, axis=-1, norm=None: _dct_along(  # noqa: A002
            x, axis, True, type, norm
        ),
        dctn=lambda x, type=2, s=None, axes=None, norm=None: _dct_along(  # noqa: A002
            x, axes, False, type, norm
        ),
        idctn=lambda x, type=2, s=None, axes=None, norm=None: _dct_along(  # noqa: A002
            x, axes, True, type, norm
        ),
    ),
)

ops = _Namespace("ops", segment_sum=_segment_sum, segment_max=_segment_max)

tree_util = _Namespace(
    "tree_util",
    tree_flatten=tree_flatten,
    tree_unflatten=tree_unflatten,
    tree_leaves=tree_leaves,
    tree_structure=tree_structure,
    tree_map=tree_map,
    register_pytree_node_class=register_pytree_node_class,
    register_pytree_node=register_pytree_node,
    PyTreeDef=TreeDef,
    all_leaves=lambda iterable, is_leaf=None: all(
        tree_leaves(x, is_leaf) == [x] for x in iterable
    ),
)

tree = _Namespace(
    "tree",
    map=tree_map,
    leaves=tree_leaves,
    flatten=tree_flatten,
    unflatten=tree_unflatten,
    structure=tree_structure,
)

debug = _Namespace(
    "debug", print=lambda fmt, *args, **kwargs: print(fmt.format(*args, **kwargs))
)

errors = _Namespace(
    "errors",
    # what torch raises when a traced value is used concretely (vmap, compile)
    TracerArrayConversionError=RuntimeError,
    ConcretizationTypeError=RuntimeError,
    TracerBoolConversionError=RuntimeError,
    TracerIntegerConversionError=RuntimeError,
)

#: Dtype utilities (``jax.dtypes``); only ``prng_key`` for now.
dtypes = _Namespace("dtypes", prng_key=_torch_numpy.prng_key)


def devices() -> list[torch.device]:
    """Available devices (``jax.devices``).

    Returns:
        The CUDA devices if any, else the CPU.
    """
    if torch.cuda.is_available():
        return [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    return [torch.device("cpu")]


def default_backend() -> str:
    """Platform of the default device (``jax.default_backend``).

    Returns:
        ``"gpu"`` or ``"cpu"``.
    """
    device = _torch_numpy.DEVICE
    return "gpu" if device is not None and device.type == "cuda" else "cpu"


def device_put(x: Any, device: Any = None, **_: Any) -> Any:
    """Move a pytree of tensors to ``device`` (``jax.device_put``).

    Args:
        x: pytree.
        device: target device (the first of :func:`devices` when None).

    Returns:
        The moved pytree.
    """
    target = devices()[0] if device is None else device
    return tree_map(lambda t: _torch_numpy.asarray(t).to(target), x)


@contextlib.contextmanager
def ensure_compile_time_eval() -> Iterator[None]:
    """Run the block outside every torch.func transformation (concrete tensors).

    The counterpart of ``jax.ensure_compile_time_eval``: a value made on first
    read and cached (a ``StaticTable``'s device array) must not carry the level
    of the transformation that happened to read it first, or its next use fails
    (functorch: "escaped?").
    """
    if torch.compiler.is_compiling():  # dynamo tracks the levels itself
        yield
        return
    # The transformation stack cleared, not functorch disabled: a vmap opened
    # inside the block must still work (`_DisableFuncTorch` made its batched
    # tensors storage-less, "Cannot access storage of BatchedTensorImpl", in a
    # mesh geometry computed while a time scheme built its stage template).
    with torch._functorch.pyfunctorch.temporarily_clear_interpreter_stack():
        yield


def closure_convert(fun: Any, *example_args: Any) -> tuple:
    """``(converted, captured)`` with ``converted(*args, *captured) = fun(*args)``.

    BACKEND DIFFERENCE (torch): ``jax.closure_convert`` hoists the arrays
    ``fun`` captures into explicit arguments (a tracer cannot be closed over
    across a JAX transformation); torch.func takes captured tensors, so none.

    Args:
        fun: function.
        *example_args: arguments it is called with (their number only).

    Returns:
        ``(converted, [])``.
    """
    n = len(example_args)

    def converted(*args: Any) -> Any:
        return fun(*args[:n])

    return converted, []


make_jaxpr = _not_implemented("make_jaxpr")
custom_derivatives = _Namespace("custom_derivatives", SymbolicZero=SymbolicZero)

_FEATURES: frozenset = frozenset()


def has(feature: str) -> bool:
    """Whether this backend provides ``feature`` (e.g. ``"jaxpr"``).

    Args:
        feature: name of the feature.

    Returns:
        True when available.
    """
    return feature in _FEATURES
