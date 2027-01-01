"""A continuous decoder ``u(x) = D(z, x)``: one network of the pair (latent, point).

The decoder is a scimba network ``R^{r + e} -> R`` read at ``[z; embed(x)]``
(``embed`` the identity, or ``[x; sin(2 pi x B); cos(2 pi x B)]`` with a fixed
Fourier matrix ``B``). On a FE space with nodal DOFs it is the feature map of
a manifold with no modes (``B = Id``): ``phi(z)_i = D(z, x_i)``, ``x_i`` the
position of DOF ``i``. So the whole M2 machinery applies unchanged:
``FeatureManifold(phi, modes=None, free=)`` decodes, its tangent is autodiff,
``closure_fit`` hyper-reduces through ``phi.at`` and ``FullDecode`` solves
without hyper-reduction.

``phi.at(z, index)`` evaluates ``D`` at the DOFs ``index`` only: its cost is
``O(|index|)`` network evaluations, independent of ``N`` (the model report
then does not say ``O(N)``: :func:`~scimba_jax.rom.nonlinear.decodes_in_full`
reads an overridden ``at``). The positions ``x_i`` are static topology (a
numpy array in the aux data); the weights are the only leaves, held once.

Reasons and measurements: ``rom/notes/continuous_decoder_c1.md``.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.manifold.base import FeatureManifold, FeatureMap, SpaceBasis

__all__ = [
    "ContinuousDecoderManifold",
    "CoordinateFeatures",
    "dof_coordinates",
    "drop_encoder",
    "fourier_matrix",
]


def dof_coordinates(space: Any, n: int | None = None) -> np.ndarray:
    """The physical positions of the nodal DOFs of a scalar Lagrange space (host).

    Args:
        space: A ``VariablesFE`` with one variable and nodal DOFs.
        n: Number of DOFs; read from the space if None.

    Returns:
        ``(N, d)`` numpy array.
    """
    if n is None:
        n = int(SpaceBasis(space).n)
    return np.asarray(space.boundary_dof_positions(np.arange(n)), dtype=float)


def fourier_matrix(dim: int, n_features: int, scale: float, seed: int) -> np.ndarray:
    """A fixed Gaussian Fourier matrix ``B`` of shape ``(d, m)`` (host, seeded).

    Args:
        dim: Space dimension ``d``.
        n_features: Number ``m`` of frequencies.
        scale: Standard deviation of the entries.
        seed: Seed of the numpy generator.

    Returns:
        ``(d, m)`` numpy array.
    """
    rng = np.random.default_rng(seed)
    return scale * rng.standard_normal((int(dim), int(n_features)))


class CoordinateFeatures(FeatureMap):
    """``phi(z)_i = D([z; embed(x_i)])`` at the static DOF positions ``x_i``.

    Args:
        network: A scimba network ``R^{r + e} -> R^1`` (``e = d`` without
            Fourier features, ``d + 2 m`` with).
        coordinates: ``(N, d)`` DOF positions (numpy, static).
        r: Size of ``z``.
        fourier: ``(d, m)`` Fourier matrix (numpy, static), or None.

    Raises:
        ValueError: On a coordinates array that is not ``(N, d)``.
    """

    def __init__(
        self, network: Any, coordinates: Any, r: int, fourier: Any = None
    ) -> None:
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.ndim != 2:
            raise ValueError("coordinates must be (N, d)")
        self.network = network
        self.coordinates = coordinates
        self.n_in = int(r)
        self.fourier = None if fourier is None else np.asarray(fourier, dtype=float)

    @property
    def n_points(self) -> int:
        """Number of DOF positions ``N``.

        Returns:
            ``N``.
        """
        return int(self.coordinates.shape[0])

    def embed(self, x: Any) -> Any:
        """``x`` or ``[x; sin(2 pi x B); cos(2 pi x B)]``.

        Args:
            x: ``(d,)``.

        Returns:
            ``(e,)``.
        """
        if self.fourier is None:
            return x
        t = 2.0 * np.pi * (x @ scimba.xp.asarray(self.fourier))
        return scimba.xp.concatenate([x, scimba.xp.sin(t), scimba.xp.cos(t)])

    def point(self, z: Any, x: Any) -> Any:
        """``D(z, x)`` at one point (the continuous field).

        Args:
            z: ``(r,)``.
            x: ``(d,)``, any point of the domain.

        Returns:
            A scalar.
        """
        return self.network(scimba.xp.concatenate([z, self.embed(x)]))[0]

    def evaluate(self, z: Any, points: Any) -> Any:
        """``D(z, x)`` at arbitrary points (not only the DOFs).

        Args:
            z: ``(r,)``.
            points: ``(q, d)``.

        Returns:
            ``(q,)``.
        """
        return scimba.vmap(lambda x: self.point(z, x))(scimba.xp.asarray(points))

    def __call__(self, z: Any) -> Any:
        """``D(z, x_i)`` at every DOF.

        Args:
            z: ``(r,)``.

        Returns:
            ``(N,)``.
        """
        return self.evaluate(z, self.coordinates)

    def at(self, z: Any, index: Any) -> Any:
        """``D(z, x_i)`` at the DOFs ``index`` only (``O(|index|)``, nothing of size N).

        Args:
            z: ``(r,)``.
            index: ``(q,)`` integer DOFs (numpy: gathered on the host; traced:
                gathered from the positions as a constant).

        Returns:
            ``(q,)``.
        """
        if isinstance(index, np.ndarray) or not scimba.is_tracing(index):
            points = self.coordinates[np.asarray(index)]
        else:
            points = scimba.xp.asarray(self.coordinates)[index]
        return self.evaluate(z, points)


class ContinuousDecoderManifold(FeatureManifold):
    """``u = lifting(mu) + free * D(z, x)``: no modes, ``phi`` a coordinate decoder.

    A thin constructor of :class:`~scimba_jax.rom.manifold.base.FeatureManifold`
    with ``phi = CoordinateFeatures(network, x_dof)``; everything else
    (decode, tangent, ``decode_at``, hyper-reduction, solves) is inherited.

    Args:
        network: A scimba network ``R^{r + e} -> R^1``.
        space: The scalar FE space (nodal DOFs).
        r: Latent dimension.
        encoder: A network ``u -> z`` (offline only), or None.
        free: ``(N,)`` mask of the free DOFs (zeroes the Dirichlet DOFs).
        inner_product: ``X`` on the full DOFs; the L2 mass if None.
        coordinates: ``(N, d)`` DOF positions; read from ``space`` if None.
        fourier: ``(d, m)`` Fourier matrix, or None.
    """

    def __init__(
        self,
        network: Any,
        space: Any,
        r: int,
        *,
        encoder: Any = None,
        free: Any = None,
        inner_product: Any = None,
        coordinates: Any = None,
        fourier: Any = None,
    ) -> None:
        if coordinates is None:
            coordinates = dof_coordinates(space)
        phi = CoordinateFeatures(network, coordinates, r, fourier)
        super().__init__(
            phi,
            None,
            space=space,
            inner_product=inner_product,
            r=r,
            encoder=encoder,
            free=free,
        )

    def evaluate(self, z: Any, points: Any) -> Any:
        """The decoded homogeneous field ``D(z, x)`` at arbitrary points.

        No ``free`` mask there (it is a DOF mask): a decoder trained on the
        free DOFs is only meaningful in the interior.

        Args:
            z: ``(r,)``.
            points: ``(q, d)``.

        Returns:
            ``(q,)``.
        """
        return self.phi.evaluate(z, points)


def drop_encoder(manifold: Any) -> Any:
    """A shallow copy of a manifold without its encoder (the deployed decoder).

    Args:
        manifold: A feature manifold.

    Returns:
        The copy, ``encoder=None``.
    """
    out = copy.copy(manifold)
    out.encoder = None
    return out
