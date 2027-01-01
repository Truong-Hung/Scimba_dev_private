"""Tests for the optional backend extras (decision 0001-optional-backend-extras).

torch and jax are optional extras: a bare install of scimba only provides
scimba_common (outside plots). Creating real virtual environments per backend
combination would take minutes and depend on the network, so the per-install
behaviors are exercised here by blocking imports in fresh interpreters of the
current environment, which takes seconds. The wheel metadata (what a bare
install pulls, which extras exist) is checked directly.
"""

import os
import re
import subprocess
import sys
from importlib.metadata import metadata

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_BLOCK_TORCH_AND_CHECK = """
import sys

sys.modules["torch"] = None  # make `import torch` raise ImportError

import numpy as np

from scimba_common.plots._utils.velocity_utilities import (
    C_SURFACIC_DOMAIN,
    T_SurfacicDomain,
    get_velocity_value,
)
from scimba_jax.domains.meshless_domains.domains_2d import Circle2D

# without torch, the torch aliases are sentinel classes that never match
assert T_SurfacicDomain.__module__.endswith("velocity_utilities")
circle = Circle2D((0.0, 0.0), 1.0)
assert not isinstance(circle, T_SurfacicDomain)
assert isinstance(circle, C_SURFACIC_DOMAIN)
assert np.allclose(get_velocity_value(0.0, circle), np.array([1.0, 0.0]))

try:
    import scimba_torch
except ImportError as e:
    assert "scimba[torch]" in str(e), str(e)
else:
    raise AssertionError("scimba_torch imported without torch")
print("OK")
"""

_BLOCK_JAX_AND_CHECK = """
import sys

sys.modules["jax"] = None  # make `import jax` raise ImportError

import numpy as np

from scimba_common.plots._utils.velocity_utilities import (
    T_SurfacicDomain,
    get_velocity_value,
)
from scimba_torch.domain.meshless_domain.domain_2d import Circle2D

# without jax, the jax aliases fall back to the torch classes
assert T_SurfacicDomain.__module__.startswith("scimba_torch")
circle = Circle2D((0, 0), 1.0)
assert np.all(get_velocity_value(0.0, circle) == np.array([1.0, 0.0]))

try:
    import scimba_jax
except ImportError as e:
    assert "scimba[jax]" in str(e), str(e)
else:
    raise AssertionError("scimba_jax imported without jax")
print("OK")
"""

_BLOCK_BOTH_AND_CHECK = """
import sys

sys.modules["torch"] = None
sys.modules["jax"] = None

cases = (("scimba_torch", "scimba[torch]"), ("scimba_jax", "scimba[jax]"))
for module, extra in cases:
    try:
        __import__(module)
    except ImportError as e:
        assert extra in str(e), str(e)
    else:
        raise AssertionError(module + " imported without its backend")

try:
    import scimba_common.plots.plots_nd
except ImportError as e:
    assert "deep-learning backend" in str(e), str(e)
else:
    raise AssertionError("plots imported without any backend")
print("OK")
"""


def _requires_by_extra() -> tuple[set[str], dict[str, list[str]]]:
    """Split the installed metadata's Requires-Dist into core and extras.

    Returns:
        the canonical names of the unconditional requirements, and a mapping
        from extra name to its raw requirement strings.
    """
    core: set[str] = set()
    extras: dict[str, list[str]] = {}
    for raw in metadata("scimba").get_all("Requires-Dist") or []:
        # any extra (torch, jax, native, mesh...), read from the marker itself
        marker = re.search(r'extra == "([^"]+)"', raw)
        extra = marker.group(1) if marker else None
        if extra is None:
            core.add(canonicalize_name(Requirement(raw).name))
        else:
            extras.setdefault(extra, []).append(raw)
    return core, extras


def _run_fresh_interpreter(code: str) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter of the current environment.

    Args:
        code: the python code to run.

    Returns:
        the completed process.
    """
    env = dict(os.environ, MPLBACKEND="Agg")
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )


def _assert_ok(result: subprocess.CompletedProcess) -> None:
    """Assert that a fresh-interpreter run succeeded.

    Args:
        result: the completed process to check.
    """
    assert result.returncode == 0, (
        f"subprocess failed:\n{result.stdout}\n{result.stderr}"
    )


def test_bare_install_only_requires_common_dependencies():
    """A bare install must only pull numpy, scipy, matplotlib and tqdm."""
    core, _ = _requires_by_extra()
    assert core == {"numpy", "scipy", "matplotlib", "tqdm"}


def test_backend_extras_metadata():
    """The backend extras exist and pull what a single-backend user needs."""
    _, extras = _requires_by_extra()
    assert {"torch", "jax", "jax-cuda12", "jax-cuda13", "mesh"} <= extras.keys()

    torch_names = {Requirement(raw).name for raw in extras["torch"]}
    assert torch_names == {"torch"}

    jax_names = {canonicalize_name(Requirement(raw).name) for raw in extras["jax"]}
    assert jax_names == {"jax", "orbax", "jax-tqdm"}

    # the CUDA extras include the jax extra via a self-referential requirement
    for cuda in ("jax-cuda12", "jax-cuda13"):
        assert any("scimba[jax]" in raw for raw in extras[cuda]), extras[cuda]
        jax_cuda = [raw for raw in extras[cuda] if raw.startswith("jax[")]
        assert len(jax_cuda) == 1, extras[cuda]

    provided = set(metadata("scimba").get_all("Provides-Extra") or [])
    assert {"torch", "jax", "jax-cuda12", "jax-cuda13", "mesh"} <= provided


def test_jax_only_install_plots_and_errors():
    """Without torch, plots use sentinel aliases and the jax branch works."""
    _assert_ok(_run_fresh_interpreter(_BLOCK_TORCH_AND_CHECK))


def test_torch_only_install_plots_and_errors():
    """Without jax, plots fall back to the torch classes (existing pattern)."""
    _assert_ok(_run_fresh_interpreter(_BLOCK_JAX_AND_CHECK))


def test_bare_install_raises_explicit_errors():
    """Without any backend, imports fail with explicit, actionable errors."""
    _assert_ok(_run_fresh_interpreter(_BLOCK_BOTH_AND_CHECK))
