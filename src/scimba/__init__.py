"""Backend layer: scimba code calls ``scimba.<name>``, resolved on the active backend.

Usage::

    import scimba

    y = scimba.xp.sin(x)            # jax.numpy API, on JAX or on torch
    y = scimba.at(x)[idx].add(v)    # functional update, same as ``x.at[idx].add(v)``

The backend is chosen with :func:`set_backend` or the ``SCIMBA_BACKEND``
environment variable (default ``"jax"``), **before importing the modules that
use it**: a transformation applied at import time (``@scimba.jit`` on a
function, ``scimba.vmap(f)`` assigned to a module constant) is bound to the
backend active then. Switching at run time is meant for code that applies its
transformations when called, such as the tests of this layer. A backend module
is imported only when it is selected.

The JAX side passes every call straight to JAX. The torch side implements the
same contract, as close as torch allows; a function it does not provide yet
raises ``NotImplementedError`` naming it.
"""

import importlib
import os
from types import ModuleType
from typing import Any

_MODULES = {
    "jax": "scimba._backends._jax",
    "torch": "scimba._backends._torch",
}

_active: ModuleType | None = None
_activated: list[ModuleType] = []
_pytree_classes: list[type] = []
#: Public names resolved on the active backend and kept as globals of this
#: module (dropped by :func:`set_backend`): a module ``__getattr__`` is a
#: Python call per ``scimba.<name>`` (0.47 us; 2.6 million of them in a
#: flux-aligned multigrid set-up, utils NOTES).
_resolved: set[str] = set()


def set_backend(name: str) -> None:
    """Select the backend (``"jax"`` or ``"torch"``) used by ``scimba.<name>``.

    Args:
        name: name of the backend.

    Raises:
        ValueError: the backend is unknown.
    """
    global _active
    if name not in _MODULES:
        raise ValueError(
            f"unknown backend {name!r}; expected one of {sorted(_MODULES)}"
        )
    module = importlib.import_module(_MODULES[name])
    for resolved in _resolved:
        globals().pop(resolved, None)
    _resolved.clear()
    module.activate()
    if module not in _activated:
        _activated.append(module)
        for cls in _pytree_classes:
            module.register_pytree_node_class(cls)
    _active = module


def register_pytree_node_class(cls: type) -> type:
    """Register a pytree class (JAX protocol) in every backend, now and later.

    The class is registered in the active backend (the default one is
    activated if none is), in the backends already selected, and in any
    backend selected afterwards.

    Args:
        cls: class whose ``tree_flatten()`` returns ``(children, aux_data)`` and
            whose classmethod ``tree_unflatten(aux_data, children)`` rebuilds it.

    Returns:
        ``cls``, so that the function can decorate a class.
    """
    _impl()  # the default backend is activated, so the class is usable at once
    _pytree_classes.append(cls)
    for module in _activated:
        module.register_pytree_node_class(cls)
    return cls


def get_backend() -> str:
    """Name of the active backend.

    Returns:
        ``"jax"`` or ``"torch"``.
    """
    return _impl().NAME


def _impl() -> ModuleType:
    if _active is None:
        set_backend(os.environ.get("SCIMBA_BACKEND", "jax"))
    assert _active is not None
    return _active


def __getattr__(name: str) -> Any:
    """Resolve ``scimba.<name>`` on the active backend.

    Args:
        name: attribute looked up on the backend module.

    Returns:
        The attribute of the active backend.

    Raises:
        AttributeError: neither backend layer defines this name.
    """
    if name.startswith("__"):
        raise AttributeError(name)
    module = _impl()
    try:
        value = getattr(module, name)
    except AttributeError:
        raise AttributeError(
            f"scimba backend {module.NAME!r} has no attribute {name!r}"
        ) from None
    if not name.startswith("_"):
        # kept: the next lookup is a plain global (a backend's module state
        # is read through its functions, never rebound under a public name)
        globals()[name] = value
        _resolved.add(name)
    return value
