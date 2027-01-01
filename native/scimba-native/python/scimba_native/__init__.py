"""scimba-native: compiled kernels of scimba, loaded with ctypes.

The shared library holds a SuperLU sparse direct solver: host entry points
(pattern analysis, batched numeric factorisation, release, host solve) and XLA
typed-FFI handlers (the solve inside compiled JAX programs). Nothing here
imports jax: :func:`register_jax` does, on demand.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

__version__ = "0.1.0"
#: The host API version this package expects from the library.
API_VERSION = 2

_lock = threading.Lock()
_library = None
_registered = False


def _library_path() -> str:
    explicit = os.environ.get("SCIMBA_NATIVE_LIBRARY")
    if explicit:
        return explicit
    name = (
        "libscimba_native.dylib" if sys.platform == "darwin" else "libscimba_native.so"
    )
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def library() -> ctypes.CDLL:
    """The loaded shared library (loaded once, its signatures declared).

    Returns:
        The ``ctypes`` library.

    Raises:
        OSError: When the library is missing or of another API version.
    """
    global _library
    with _lock:
        if _library is None:
            lib = ctypes.CDLL(_library_path())
            _declare(lib)
            if lib.snx_api_version() != API_VERSION:
                raise OSError(
                    f"libscimba_native API {lib.snx_api_version()}, expected {API_VERSION}"
                )
            _library = lib
    return _library


def _declare(lib: ctypes.CDLL) -> None:
    c_int32, c_int64, c_double, c_void_p = (
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
    )
    signatures = {
        "snx_last_error": (ctypes.c_char_p, []),
        "snx_api_version": (c_int32, []),
        "snx_superlu_analysis": (
            c_int64,
            [c_int32, c_int64, c_void_p, c_void_p, c_int32, c_double, c_int32],
        ),
        "snx_superlu_analysis_release": (None, [c_int64]),
        "snx_superlu_factor": (
            c_int32,
            [c_int64, c_void_p, c_int64, c_int32, c_void_p, c_void_p],
        ),
        "snx_superlu_release": (None, [c_void_p, c_int64]),
        "snx_superlu_solve": (c_int32, [c_int64, c_void_p, c_int64, c_int64, c_int32]),
        "snx_superlu_fill": (c_int64, [c_int64]),
        "snx_superlu_live_factors": (c_int64, []),
        "snx_superlu_live_entries": (c_int64, []),
        "snx_superlu_slot_create": (c_int64, []),
        "snx_superlu_slot_release": (None, [c_int64]),
        "snx_superlu_refactors": (c_int64, []),
        "snx_superlu_slots_remade": (c_int64, []),
        "snx_superlu_live_slots": (c_int64, []),
        "snx_superlu_fallback_capacity": (None, [c_int64]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes


def last_error() -> str:
    """The message of the last failed host call on this thread.

    Returns:
        The message.
    """
    return library().snx_last_error().decode()


def _cuda_library_path() -> str:
    explicit = os.environ.get("SCIMBA_NATIVE_CUDA_LIBRARY")
    if explicit:
        return explicit
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "libscimba_native_cuda.so"
    )


_cuda_library = None
_cuda_checked = False


def cuda_library() -> ctypes.CDLL | None:
    """The cuDSS library (built with ``-DSCIMBA_NATIVE_CUDA=ON``), or ``None``.

    Returns:
        The ``ctypes`` library, or ``None`` when it is absent or does not load
        (no CUDA runtime, no cuDSS).
    """
    global _cuda_library, _cuda_checked
    with _lock:
        if not _cuda_checked:
            _cuda_checked = True
            path = _cuda_library_path()
            if os.path.exists(path):
                try:
                    lib = ctypes.CDLL(path)
                    lib.snx_cudss_release.restype = None
                    lib.snx_cudss_release.argtypes = [ctypes.c_void_p, ctypes.c_int64]
                    lib.snx_cudss_live_factors.restype = ctypes.c_int64
                    lib.snx_cudss_live_factors.argtypes = []
                    _cuda_library = lib
                except OSError:
                    _cuda_library = None
    return _cuda_library


#: FFI target names, one per dtype, registered for every platform the library
#: serves: a program solves with the factors of the platform it runs on.
SOLVE_TARGETS = {
    "float64": "scimba_sparse_solve_f64",
    "float32": "scimba_sparse_solve_f32",
}
FACTOR_TARGETS = {
    "float64": "scimba_sparse_factor_f64",
    "float32": "scimba_sparse_factor_f32",
}
#: CPU only (phase 2): the factor of traced values into a slot, and the solve
#: that also takes the values (a stale handle refactors them).
TRACED_FACTOR_TARGET = "scimba_superlu_factor_traced_f64"
RESOLVE_TARGET = "scimba_superlu_resolve_f64"


def register_jax() -> dict:
    """Register the FFI handlers with JAX (once) and give the solve targets.

    The SuperLU solves on ``cpu``; with the cuDSS library, its factor and solve
    on ``CUDA`` under the same names.

    Returns:
        ``{dtype name: solve target name}``.
    """
    global _registered
    import jax

    lib = library()
    cuda = cuda_library()
    with _lock:
        if not _registered:
            for dtype, target in SOLVE_TARGETS.items():
                symbol = getattr(lib, "snx_superlu_solve_f" + dtype[-2:])
                jax.ffi.register_ffi_target(
                    target, jax.ffi.pycapsule(symbol), platform="cpu"
                )
                # cuDSS: the solve under the same name, and the factor, on CUDA
                if cuda is not None:
                    for name, prefix in (
                        (target, "snx_cudss_solve_f"),
                        (FACTOR_TARGETS[dtype], "snx_cudss_factor_f"),
                    ):
                        jax.ffi.register_ffi_target(
                            name,
                            jax.ffi.pycapsule(getattr(cuda, prefix + dtype[-2:])),
                            platform="CUDA",
                        )
            for target, name in (
                (TRACED_FACTOR_TARGET, "snx_superlu_factor_ffi_f64"),
                (RESOLVE_TARGET, "snx_superlu_resolve_f64"),
            ):
                jax.ffi.register_ffi_target(
                    target, jax.ffi.pycapsule(getattr(lib, name)), platform="cpu"
                )
            _registered = True
    return dict(SOLVE_TARGETS)
