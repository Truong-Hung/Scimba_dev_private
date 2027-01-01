"""Continuous decoders: ``u(x; z) = D(z, x)``, one network of the pair ``(z, x)``.

A *coordinate decoder* is a scimba network of ``concat([z, x])`` returning a
scalar, so the decoded field is a continuous function of space. The FE field
of a latent code is the network at the (static) DOF coordinates ``X_dof``:
:class:`CoordinateFeatures` is the feature map ``phi(z) = [D(z, x_i)]_i`` of a
:class:`~scimba_jax.rom.manifold.base.FeatureManifold` with ``modes=None``.

Its :meth:`CoordinateFeatures.at` evaluates the network at the requested DOFs
only (cost ``O(|index|)``, independent of ``N``), so
:func:`~scimba_jax.rom.nonlinear.decodes_in_full` counts it as a masked
decoder and the sampled closure (``closure_fit``) reads the closure DOFs only.

The DOF coordinates are a numpy array (static, topology): a new mesh is a new
program, a new ``z``, ``mu`` or new weights are not. The weights are leaves of
the network; the manifold holds the network once (see the trap of
``notes/manifolds_m2.md``).
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

import scimba
from scimba_jax.rom.manifold.base import FeatureManifold, FeatureMap

__all__ = [
    "ContinuousDecoderManifold",
    "CoordinateFeatures",
    "coordinates_hash",
    "dof_coordinates",
    "least_squares_latent",
]


def dof_coordinates(variables: Any) -> np.ndarray:
    """The physical position of every flat DOF of a scalar Lagrange FE space.

    Args:
        variables: ``VariablesFE`` with one variable (nodal Lagrange basis).

    Returns:
        ``(N, d)`` numpy float64 array.
    """
    n = int(variables.n_nodes_total)
    return np.asarray(variables.boundary_dof_positions(np.arange(n)), dtype=np.float64)


def coordinates_hash(coordinates: Any) -> str:
    """A stable hash of an ``(N, d)`` coordinate table (float64 bytes, sha256).

    Args:
        coordinates: The table.

    Returns:
        The hex digest.
    """
    table = np.ascontiguousarray(np.asarray(coordinates, dtype=np.float64))
    digest = hashlib.sha256(str(table.shape).encode())
    digest.update(table.tobytes())
    return digest.hexdigest()


class CoordinateFeatures(FeatureMap):
    """``phi(z) = [D(z, x_i)]_{i < N}`` with ``D`` a network of ``concat([z, x])``.

    Args:
        network: A scimba network ``(r + d,) -> (1,)`` (or any callable pytree).
        coordinates: ``(N, d)`` numpy array, the DOF coordinates (static).
        r: The latent dimension.
        scale: ``D = scale * network`` (the data scale, fixed), default 1.
    """

    def __init__(self, network: Any, coordinates: Any, r: int, scale: float = 1.0):
        self.network = network
        self.coordinates = np.asarray(coordinates, dtype=np.float64)
        self.r = int(r)
        self.scale = float(scale)

    @property
    def dim(self) -> int:
        """Space dimension ``d``.

        Returns:
            ``d``.
        """
        return int(self.coordinates.shape[1])

    def point(self, z: Any, x: Any) -> Any:
        """``D(z, x)``, a scalar.

        Args:
            z: ``(r,)``.
            x: ``(d,)``.

        Returns:
            ``()``.
        """
        return self.scale * self.network(scimba.xp.concatenate([z, x]))[0]

    def evaluate(self, z: Any, points: Any) -> Any:
        """``D(z, .)`` at arbitrary points (mesh-free use).

        Args:
            z: ``(r,)``.
            points: ``(q, d)``.

        Returns:
            ``(q,)``.
        """
        return scimba.vmap(lambda x: self.point(z, x))(scimba.xp.asarray(points))

    def __call__(self, z: Any) -> Any:
        """``D(z, .)`` at every DOF.

        Args:
            z: ``(r,)``.

        Returns:
            ``(N,)``.
        """
        return self.evaluate(z, self.coordinates)

    def at(self, z: Any, index: Any) -> Any:
        """``D(z, .)`` at the DOFs ``index`` only (never ``N`` outputs).

        Args:
            z: ``(r,)``.
            index: ``(q,)`` integer DOFs (numpy: gathered statically).

        Returns:
            ``(q,)``.
        """
        if isinstance(index, np.ndarray):
            points = self.coordinates[index.reshape(-1)]
        else:
            points = scimba.xp.asarray(self.coordinates)[index.reshape(-1)]
        return self.evaluate(z, points).reshape(index.shape)


class ContinuousDecoderManifold(FeatureManifold):
    """A :class:`FeatureManifold` whose ``phi`` is a :class:`CoordinateFeatures`.

    ``decode(z) = free * D(z, X_dof)``, ``B = Id`` never stored; the online
    model solves for ``z`` with ``NonlinearROM.build(..., manifold=self)``.

    Args:
        network: The decoder network ``(r + d,) -> (1,)``.
        coordinates: ``(N, d)`` DOF coordinates (``dof_coordinates(space)``).
        space: The FE variables.
        r: Latent dimension.
        encoder: ``u -> z`` on the homogeneous field ``u - lifting``; the
            string ``"least_squares"`` (``z = argmin ||decode(z) - u||^2`` by
            ``ls_iters`` damped Gauss-Newton steps through the decoder itself,
            from ``latent_mean``: the auto-decoder's inference); or None.
        free: ``(N,)``, 1 on the free DOFs (the decoded field is exactly 0 on
            the Dirichlet DOFs), or None.
        inner_product: ``X``; the L2 mass if None.
        scale: The output scale of the decoder (see :class:`CoordinateFeatures`).
        latent_mean: ``(r,)`` start of the least-squares encoder, or None (0).
        ls_iters: Gauss-Newton steps of the least-squares encoder.
    """

    def __init__(
        self,
        network: Any,
        coordinates: Any,
        *,
        space: Any,
        r: int,
        encoder: Any = None,
        free: Any = None,
        inner_product: Any = None,
        scale: float = 1.0,
        latent_mean: Any = None,
        ls_iters: int = 20,
    ):
        coordinates = np.asarray(coordinates, dtype=np.float64)
        super().__init__(
            CoordinateFeatures(network, coordinates, r, scale),
            None,
            space=space,
            inner_product=inner_product,
            r=r,
            encoder=encoder,
            free=free,
        )
        if int(coordinates.shape[0]) != int(self.n):
            raise ValueError(
                f"{coordinates.shape[0]} coordinates for {self.n} DOFs: wrong mesh"
            )
        self.latent_mean = (
            None if latent_mean is None else scimba.xp.asarray(latent_mean)
        )
        self.ls_iters = int(ls_iters)

    def encode(self, u: Any, mu: Any = None) -> Any:
        """``encoder(u)``, or the least-squares latent of ``u``.

        Args:
            u: ``(N,)``, ``u - lifting``.
            mu: Unused.

        Returns:
            ``(r,)``.
        """
        if isinstance(self.encoder, str):
            if self.encoder != "least_squares":
                raise ValueError(f"encoder={self.encoder!r}: unknown")
            return least_squares_latent(self, u, self.ls_iters)
        return super().encode(u, mu)

    @property
    def network(self) -> Any:
        """The decoder network.

        Returns:
            ``D``.
        """
        return self.phi.network

    @property
    def coordinates(self) -> np.ndarray:
        """The DOF coordinates.

        Returns:
            ``(N, d)``.
        """
        return self.phi.coordinates

    def with_network(self, network: Any) -> "ContinuousDecoderManifold":
        """The same manifold over other decoder weights (no copy of the encoder).

        Args:
            network: A network of the same structure.

        Returns:
            A new manifold.
        """
        import copy

        out = copy.copy(self)
        out.phi = CoordinateFeatures(
            network, self.phi.coordinates, self.phi.r, self.phi.scale
        )
        return out

    def with_encoder(self, encoder: Any) -> "ContinuousDecoderManifold":
        """The same manifold with another encoder.

        Args:
            encoder: ``u -> z`` or None.

        Returns:
            A new manifold.
        """
        import copy

        out = copy.copy(self)
        out.encoder = encoder
        return out


def least_squares_latent(
    manifold: Any, u: Any, iters: int = 20, z0: Any = None, damping: float = 1e-10
) -> Any:
    """``argmin_z ||decode(z) - u||^2`` by damped Gauss-Newton (fixed steps).

    Args:
        manifold: A :class:`ContinuousDecoderManifold`.
        u: ``(N,)``.
        iters: Number of steps (static).
        z0: Start; ``manifold.latent_mean`` or 0 if None.
        damping: Levenberg term relative to the largest diagonal entry.

    Returns:
        ``(r,)``.
    """
    xp = scimba.xp
    r = manifold.n_reduced
    if z0 is None:
        z0 = manifold.latent_mean
    z = xp.zeros(r, dtype=u.dtype) if z0 is None else xp.asarray(z0)
    for _ in range(int(iters)):
        res = manifold.decode(z) - u
        jac = scimba.jacfwd(manifold.decode)(z)
        a = jac.T @ jac
        a = a + damping * xp.max(xp.abs(xp.diag(a))) * xp.eye(r)
        z = z - xp.linalg.solve(a, jac.T @ res)
    return z
