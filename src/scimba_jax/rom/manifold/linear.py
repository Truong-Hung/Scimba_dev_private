"""The linear manifold: ``decode(z) = Phi z``, the existing reduced models."""

from __future__ import annotations

from typing import Any

from scimba_jax.rom.manifold.base import FeatureManifold, IdentityFeatures

__all__ = ["LinearManifold"]


class LinearManifold(FeatureManifold):
    """``u = Phi z`` for a reduced basis (one block or structured), ``J = Phi``.

    The special case the models of phases A, B and T reduce to: a model given
    a ``LinearManifold`` takes the code path of its basis (bitwise unchanged).

    Args:
        basis: A :class:`~scimba_jax.rom.basis.ReducedBasis` or
            :class:`~scimba_jax.rom.basis.StructuredReducedBasis`.
    """

    def __init__(self, basis: Any):
        self.basis = basis

    def feature_map(self) -> IdentityFeatures:
        """The identity.

        Returns:
            An :class:`IdentityFeatures`.
        """
        return IdentityFeatures()

    def feature_modes(self) -> Any:
        """``Phi`` on the full DOFs.

        Returns:
            ``(N, r)``.
        """
        return self.basis.full_modes()

    def feature_basis(self) -> Any:
        """The basis itself.

        Returns:
            The basis.
        """
        return self.basis

    def decode(self, z: Any, mu: Any = None) -> Any:
        """``Phi z`` (the basis' own reconstruction).

        Args:
            z: ``(r,)``.
            mu: Unused.

        Returns:
            ``(N,)``.
        """
        return self.basis.reconstruct(z)

    def encode(self, u: Any, mu: Any = None) -> Any:
        """``Phi^T X u``.

        Args:
            u: ``(N,)``.
            mu: Unused.

        Returns:
            ``(r,)``.
        """
        return self.basis.coefficients(u)
