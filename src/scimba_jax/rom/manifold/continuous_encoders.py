"""Encoders of the continuous decoder: ``u -> z`` on the homogeneous field.

All are callable as ``encoder(u)`` with ``u = u_FOM - lifting``, ``(N,)``:

- :class:`PointNetEncoder` (E1): a shared per-point MLP ``h(x_i, u_i)``,
  a permutation-invariant pooling over the points (``"max"``, ``"mean"`` or
  ``"mean+max"``) and an MLP ``g`` to ``z``. It reads a point cloud, so it
  encodes any subset of the DOFs (:meth:`PointNetEncoder.encode_points`) or a
  masked set (``mask=``), and a field given on another mesh.
- :class:`PODCoefficientEncoder` (E2): ``g(Phi^T X u)``, fixed POD modes.
- :class:`AutoDecoderLatents` (E3): no encoder, one free latent per training
  snapshot; a new field is encoded by least squares through the frozen
  decoder (``ContinuousDecoderManifold(encoder="least_squares")``).

The trainable parts are the networks (``networks()`` / ``with_networks``);
the coordinates and the fixed modes are not.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "POOLINGS",
    "AutoDecoderLatents",
    "PODCoefficientEncoder",
    "PointNetEncoder",
]

#: The pooling options of :class:`PointNetEncoder`.
POOLINGS = ("max", "mean", "mean+max")


class PointNetEncoder(ScimbaPytree):
    """``z = g(pool_i h([x_i, u_i / s]))``, permutation invariant.

    Args:
        coordinates: ``(N, d)`` numpy DOF coordinates (static).
        r: Latent dimension.
        widths: Widths of ``h`` (the last one is the pooled feature size).
        head: Hidden widths of ``g``.
        pooling: One of :data:`POOLINGS`.
        activation: A smooth activation of ``h`` and ``g``.
        value_scale: ``s``, the scale the values are divided by.
        key: PRNG key.
    """

    def __init__(
        self,
        coordinates: Any,
        r: int,
        widths: tuple = (64, 128, 256),
        head: tuple = (128,),
        pooling: str = "mean+max",
        activation: str = "tanh",
        value_scale: float = 1.0,
        key: Any = None,
    ):
        if pooling not in POOLINGS:
            raise ValueError(f"pooling={pooling!r}: pick one of {POOLINGS}")
        key = scimba.random.key(0) if key is None else key
        k1, k2 = scimba.random.split(key, 2)
        self.coordinates = np.asarray(coordinates, dtype=np.float64)
        d = int(self.coordinates.shape[1])
        widths = tuple(int(w) for w in widths)
        self.point_net = MLP(
            d + 1,
            widths[-1],
            list(widths[:-1]),
            activation=activation,
            activation_output=activation,
            key=k1,
        )
        pooled = widths[-1] * (2 if pooling == "mean+max" else 1)
        self.head = MLP(pooled, int(r), list(head), activation=activation, key=k2)
        self.pooling = pooling
        self.r = int(r)
        self.value_scale = float(value_scale)
        self.widths, self.head_widths, self.activation = widths, tuple(head), activation

    def networks(self) -> dict:
        """The trainable networks.

        Returns:
            ``{"point_net": h, "head": g}``.
        """
        return {"point_net": self.point_net, "head": self.head}

    def with_networks(self, nets: dict) -> "PointNetEncoder":
        """A copy with other weights.

        Args:
            nets: As :meth:`networks`.

        Returns:
            The copy.
        """
        out = copy.copy(self)
        out.point_net, out.head = nets["point_net"], nets["head"]
        return out

    def _pool(self, features: Any, mask: Any) -> Any:
        xp = scimba.xp
        if mask is None:
            mean = xp.mean(features, axis=0)
            top = xp.max(features, axis=0)
        else:
            m = mask.astype(features.dtype)[:, None]
            mean = xp.sum(m * features, axis=0) / xp.maximum(xp.sum(m), 1.0)
            top = xp.max(xp.where(m > 0, features, -xp.inf), axis=0)
        if self.pooling == "mean":
            return mean
        if self.pooling == "max":
            return top
        return xp.concatenate([mean, top])

    def encode_points(self, points: Any, values: Any, mask: Any = None) -> Any:
        """``z`` of a point cloud (any points, any mesh).

        Args:
            points: ``(q, d)``.
            values: ``(q,)``, the homogeneous field there.
            mask: ``(q,)`` booleans (pool over the kept points only), or None.

        Returns:
            ``(r,)``.
        """
        xp = scimba.xp
        inputs = xp.concatenate(
            [xp.asarray(points), (values / self.value_scale)[:, None]], axis=1
        )
        features = scimba.vmap(self.point_net)(inputs)
        return self.head(self._pool(features, mask))

    def __call__(self, u: Any, mask: Any = None) -> Any:
        """``z`` of a field at the DOFs.

        Args:
            u: ``(N,)``.
            mask: ``(N,)`` booleans, or None.

        Returns:
            ``(r,)``.
        """
        return self.encode_points(self.coordinates, u, mask)

    def spec(self) -> dict:
        """The constructor arguments (no weights).

        Returns:
            A JSON-able dict.
        """
        return {
            "kind": "pointnet",
            "r": self.r,
            "widths": list(self.widths),
            "head": list(self.head_widths),
            "pooling": self.pooling,
            "activation": self.activation,
            "value_scale": self.value_scale,
        }


class PODCoefficientEncoder(ScimbaPytree):
    """``z = g(Phi^T X u / s)``, ``Phi`` fixed POD modes (``X``-orthonormal).

    Args:
        projection: ``(m, N)`` array ``Phi^T X`` (fixed, not trained).
        r: Latent dimension.
        hidden: Hidden widths of ``g``.
        activation: Activation of ``g``.
        coefficient_scale: ``s``.
        key: PRNG key.
    """

    def __init__(
        self,
        projection: Any,
        r: int,
        hidden: tuple = (64, 64),
        activation: str = "tanh",
        coefficient_scale: float = 1.0,
        key: Any = None,
    ):
        key = scimba.random.key(0) if key is None else key
        self.projection = scimba.xp.asarray(projection)
        m = int(self.projection.shape[0])
        self.net = MLP(m, int(r), list(hidden), activation=activation, key=key)
        self.r, self.m = int(r), m
        self.coefficient_scale = float(coefficient_scale)
        self.hidden, self.activation = tuple(hidden), activation

    def networks(self) -> dict:
        """The trainable network.

        Returns:
            ``{"net": g}``.
        """
        return {"net": self.net}

    def with_networks(self, nets: dict) -> "PODCoefficientEncoder":
        """A copy with other weights.

        Args:
            nets: As :meth:`networks`.

        Returns:
            The copy.
        """
        out = copy.copy(self)
        out.net = nets["net"]
        return out

    def __call__(self, u: Any, mask: Any = None) -> Any:
        """``z`` of a field at the DOFs (``mask`` zeroes the dropped values).

        Args:
            u: ``(N,)``.
            mask: ``(N,)`` booleans, or None.

        Returns:
            ``(r,)``.
        """
        if mask is not None:
            u = u * mask.astype(u.dtype)
        return self.net(self.projection @ u / self.coefficient_scale)

    def spec(self) -> dict:
        """The constructor arguments (no weights).

        Returns:
            A JSON-able dict.
        """
        return {
            "kind": "pod",
            "r": self.r,
            "modes": self.m,
            "hidden": list(self.hidden),
            "activation": self.activation,
            "coefficient_scale": self.coefficient_scale,
        }


class AutoDecoderLatents(ScimbaPytree):
    """One free latent per training snapshot (no encoder network).

    Args:
        n_snapshots: Number of training snapshots.
        r: Latent dimension.
        init: ``(Ns, r)`` initial latents, or None (small random).
        key: PRNG key of the random start.
    """

    def __init__(self, n_snapshots: int, r: int, init: Any = None, key: Any = None):
        if init is None:
            key = scimba.random.key(0) if key is None else key
            init = 0.01 * scimba.random.normal(key, (int(n_snapshots), int(r)))
        self.latents = scimba.xp.asarray(init)
        self.r = int(r)

    def networks(self) -> dict:
        """The trainable latents.

        Returns:
            ``{"latents": (Ns, r)}``.
        """
        return {"latents": self.latents}

    def with_networks(self, nets: dict) -> "AutoDecoderLatents":
        """A copy with other latents.

        Args:
            nets: As :meth:`networks`.

        Returns:
            The copy.
        """
        out = copy.copy(self)
        out.latents = nets["latents"]
        return out

    def __call__(self, index: Any) -> Any:
        """The latent of training snapshot ``index``.

        Args:
            index: An integer.

        Returns:
            ``(r,)``.
        """
        return self.latents[index]

    def spec(self) -> dict:
        """The constructor arguments.

        Returns:
            A JSON-able dict.
        """
        return {"kind": "autodecoder", "r": self.r, "n": int(self.latents.shape[0])}
