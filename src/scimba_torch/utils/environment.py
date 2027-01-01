"""Re-export of :mod:`scimba_common.environment` (it imports neither torch nor jax)."""

from scimba_common.environment import (  # noqa: F401
    get_static_terminal_width,
    is_google_colab,
    is_jupyter_notebook,
    is_static_width_environment,
)
