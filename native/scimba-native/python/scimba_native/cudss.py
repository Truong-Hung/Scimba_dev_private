"""Host side of the cuDSS backend: release and count the GPU factors.

The factorisation itself is an FFI call on the device (``FACTOR_TARGETS``),
made by scimba once at set-up; the handles it returns name factors held by
``libscimba_native_cuda`` until :func:`release`.
"""

from __future__ import annotations

import numpy as np

from scimba_native import cuda_library


def available() -> bool:
    """Whether the cuDSS library loads.

    Returns:
        ``True`` when ``libscimba_native_cuda`` is present and loads.
    """
    return cuda_library() is not None


def release(handles: np.ndarray) -> None:
    """Free GPU factors (unknown handles are ignored).

    Args:
        handles: The handles, any shape.
    """
    flat = np.ascontiguousarray(np.asarray(handles, dtype=np.int64).reshape(-1))
    cuda_library().snx_cudss_release(flat.ctypes.data, int(flat.shape[0]))


def live_factors() -> int:
    """The number of GPU factors held by the library.

    Returns:
        The count.
    """
    return int(cuda_library().snx_cudss_live_factors())
