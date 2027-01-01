"""The quadratic closure manifold ``u = Phi x + Phibar g(x)`` (Geelen and Willcox).

``x = Phi^T X u`` are the coordinates on the first ``r`` POD modes, ``Phibar``
the next ``q`` modes, and ``g(x) = W vech(x x^T)`` a quadratic map fitted by
regularised least squares on the training snapshots (closed form, no
network): the discarded modes are written as a quadratic function of the
kept ones. With ``B = [Phi, Phibar W]`` and ``phi(x) = [x; vech(x x^T)]`` it
is the feature manifold ``u = B phi(x)`` of ``base.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.manifold.base import FeatureManifold, FeatureMap

__all__ = ["PODClosureManifold", "QuadraticFeatures", "quadratic_features"]


def quadratic_features(x: Any) -> Any:
    """``[x; x_i x_j (i <= j)]``, ``(r + r (r + 1) / 2,)``.

    Args:
        x: ``(r,)``.

    Returns:
        The features.
    """
    rows, cols = np.triu_indices(int(x.shape[0]))
    return scimba.xp.concatenate([x, x[rows] * x[cols]])


class QuadraticFeatures(FeatureMap):
    """``phi(x) = [x; vech(x x^T)]`` (no parameter)."""

    def __call__(self, z: Any) -> Any:
        """The linear and the quadratic monomials.

        Args:
            z: ``(r,)``.

        Returns:
            ``(r + r (r + 1) / 2,)``.
        """
        return quadratic_features(z)


class PODClosureManifold(FeatureManifold):
    """``decode(x) = Phi x + Phibar W vech(x x^T)``, ``encode(u) = Phi^T X u``.

    Build it with :meth:`fit`. ``encode`` is the exact linear projection;
    ``decode(encode(u))`` is not a projection (it adds the closure).

    Args:
        basis: The ``r``-mode :class:`~scimba_jax.rom.basis.ReducedBasis`
            ``Phi`` (one block, one component, no mask).
        closure_basis: ``(N, q)``, ``Phibar``.
        weights: ``(q, s)``, ``W``, ``s = r (r + 1) / 2``.

    Raises:
        ValueError: On a basis with several components or a mask, or sizes
            that do not match.
    """

    def __init__(self, basis: Any, closure_basis: Any, weights: Any):
        if (
            getattr(basis, "components", 1) != 1
            or getattr(basis, "mask", None) is not None
        ):
            raise ValueError(
                "PODClosureManifold takes a one-block, one-component basis "
                "without a traced-rank mask"
            )
        r = int(basis.r)
        if tuple(weights.shape) != (int(closure_basis.shape[1]), r * (r + 1) // 2):
            raise ValueError(
                f"weights of shape {tuple(weights.shape)} for r={r} and "
                f"{closure_basis.shape[1]} closure modes"
            )
        self.basis = basis
        self.closure_basis = closure_basis
        self.weights = weights

    # -- the map --------------------------------------------------------------
    def feature_map(self) -> "QuadraticFeatures":
        """``[x; vech(x x^T)]``.

        Returns:
            A :class:`QuadraticFeatures`.
        """
        return QuadraticFeatures()

    def feature_modes(self) -> Any:
        """``B = [Phi, Phibar W]``.

        Returns:
            ``(N, r + s)``.
        """
        return scimba.xp.concatenate(
            [self.basis.modes, self.closure_basis @ self.weights], axis=1
        )

    def decode(self, z: Any, mu: Any = None) -> Any:
        """``Phi x + Phibar W vech(x x^T)``.

        Args:
            z: ``(r,)``.
            mu: Unused.

        Returns:
            ``(N,)``.
        """
        quad = quadratic_features(z)[z.shape[0] :]
        return self.basis.modes @ z + self.closure_basis @ (self.weights @ quad)

    def encode(self, u: Any, mu: Any = None) -> Any:
        """``Phi^T X u``.

        Args:
            u: ``(N,)``, ``u - lifting``.
            mu: Unused.

        Returns:
            ``(r,)``.
        """
        return self.basis.coefficients(u)

    # -- offline --------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        basis: Any,
        r: int,
        snapshots: Any,
        gamma: float = 1e-6,
    ) -> "PODClosureManifold":
        """The closure fitted on the snapshots by regularised least squares (eager).

        ``Phi`` is the first ``r`` modes of ``basis`` and ``Phibar`` the
        others (a POD, or any ``X``-orthonormal basis, of more than ``r``
        modes). ``W`` minimises ``sum_j ||W vech(x_j x_j^T) - Phibar^T X u_j||^2
        + gamma S ||W||^2`` over the ``S`` snapshots, the features scaled to
        unit mean square first (the modes differ by orders of magnitude):
        ``W = Y F^T (F F^T + gamma S I)^{-1}``.

        Args:
            basis: A :class:`~scimba_jax.rom.basis.ReducedBasis` of
                ``r + q`` modes, ``q >= 1``.
            r: Number of kept modes.
            snapshots: The homogeneous snapshots (``Snapshots`` or ``(N, S)``).
            gamma: Relative Tikhonov weight (after scaling).

        Returns:
            The manifold.

        Raises:
            ValueError: When ``basis`` has no mode beyond ``r``.
        """
        if not 1 <= r < int(basis.r):
            raise ValueError(
                f"r={r}: the basis has {basis.r} modes, need r < {basis.r}"
            )
        values = getattr(snapshots, "values", snapshots)
        phi, bar = basis.modes[:, :r], basis.modes[:, r:]
        product = basis.full_inner_product()
        x = phi.T @ product.apply(values)  # (r, S)
        y = bar.T @ product.apply(values)  # (q, S)
        rows, cols = np.triu_indices(r)
        feats = x[rows] * x[cols]  # (s, S)
        scale = scimba.xp.sqrt(scimba.xp.mean(feats * feats, axis=1)) + 1e-300
        scaled = feats / scale[:, None]
        n = scaled.shape[1]
        gram = scaled @ scaled.T + gamma * n * scimba.xp.eye(scaled.shape[0])
        w = scimba.xp.linalg.solve(gram, scaled @ y.T).T / scale[None, :]
        return cls(basis.truncate(r), bar, w)
