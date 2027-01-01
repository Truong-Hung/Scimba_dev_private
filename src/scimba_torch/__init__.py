"""Scimba package configuration.

At the loading of the scimba_torch module, torch is configured as follows:
    >>> device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    >>> if device.type != "cpu":  # CPU is torch's default already
    ...     torch.set_default_device(device)
    >>> torch.set_default_dtype(torch.double)

This configuration can be printed with:
    >>> scimba_torch.print_torch_setting()

To change device and or default floating point arithmetic precision:
    >>> torch.set_default_dtype(torch.float32)
    >>> torch.set_default_device("mps")

Notice that natural gradient preconditionning used in scimba_torch does not work well
with simple floating point precision.

At this time, basic routines of linear algebra required in natural gradient descent
preconditioning are not implemented in torch for "mps"
(a.k.a. Metal Performance Shaders) and we discourage its use.
"""

from math import pi as PI  # noqa: F401 N812

try:
    import torch
except ImportError as e:
    raise ImportError(
        "scimba_torch requires PyTorch: install scimba with the torch extra, "
        "e.g. `pip install 'scimba[torch]'`."
    ) from e

from scimba_torch.utils.verbosity import (  # noqa: F401
    get_verbosity,
    print_torch_setting,
    set_verbosity,
)

# Export the imported utilities for backward compatibility
__all__ = [
    "PI",
    "device",
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != "cpu":
    # On CPU, torch's own default: setting it anyway installs a Python mode
    # that intercepts every torch call (about 0.5 us each, measured with
    # torch 2.14), in every process that imports scimba_torch, the common
    # plots included.
    torch.set_default_device(device)
torch.set_default_dtype(torch.double)
