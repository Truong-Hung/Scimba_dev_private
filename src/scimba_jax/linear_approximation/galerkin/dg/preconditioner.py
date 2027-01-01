"""Compatibility re-export of ``linear_approximation.solvers.preconditioners``.

Prefer the new import path in new code.
"""

from scimba_jax.linear_approximation.solvers.preconditioners import (  # noqa: F401
    AbstractPreconditioner,
    BlockGaussSeidelPreconditioner,
    BlockJacobiPreconditioner,
)

__all__ = [
    "AbstractPreconditioner",
    "BlockGaussSeidelPreconditioner",
    "BlockJacobiPreconditioner",
]
