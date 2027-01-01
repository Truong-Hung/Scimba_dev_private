"""Scimba networks as feature maps ``phi``, and the decoder of a sampled closure.

``phi`` is any network of ``nonlinear_approximation/networks`` mapping ``z`` to
the features (a POD + network manifold: ``n`` POD coefficients; a full
autoencoder: the ``N`` DOFs). The weights are pytree leaves, so the
trainable gate decides later what an optimiser moves (no training here).

A network with an ``at(z, index)`` method (the convolutional decoder of
``conv_autoencoder.py``: its receptive field) is read through it.

An MLP whose last layer is read row by row is a *masked decoder*: the
entries ``index`` of ``phi(z)`` are ``act(W[index] h(z) + b[index])`` with
``h`` the last hidden state, so evaluating the DOFs of the sampled cells
costs ``O(|index| h)``, independent of ``N``.
"""

from __future__ import annotations

from typing import Any

from scimba_jax.nonlinear_approximation.networks.activations import Elementwise
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.rom.manifold.base import FeatureMap

__all__ = ["ClosureDecoder", "NetworkFeatures", "masked_rows"]


def masked_rows(network: Any) -> bool:
    """Whether :meth:`NetworkFeatures.at` can read single rows of ``network``.

    Args:
        network: A scimba network.

    Returns:
        True for a network with an ``at(z, index)`` method (the convolutional
        decoder), or an MLP with an elementwise output activation and no
        adapter on its last layer.
    """
    if hasattr(network, "at"):
        return True
    return (
        isinstance(network, MLP)
        and isinstance(network.activation_output, Elementwise)
        and network.layers[-1].adapter is None
    )


class NetworkFeatures(FeatureMap):
    """``phi(z) = network(z)``, with the rows of an MLP's last layer on demand.

    Args:
        network: A scimba network ``z -> phi(z)``.
        n_in: The size of ``z`` (recorded), or None.
    """

    def __init__(self, network: Any, n_in: int | None = None):
        self.network = network
        self.n_in = None if n_in is None else int(n_in)

    def __call__(self, z: Any) -> Any:
        """The network at ``z``.

        Args:
            z: ``(r,)``.

        Returns:
            ``(n,)``.
        """
        return self.network(z)

    def at(self, z: Any, index: Any) -> Any:
        """The entries ``index`` of ``phi(z)``: the rows of the last layer only.

        Args:
            z: ``(r,)``.
            index: ``(q,)`` integer entries.

        Returns:
            ``(q,)``.
        """
        net = self.network
        if hasattr(net, "at"):  # a decoder that reads its receptive field only
            return net.at(z, index)
        if not masked_rows(net):
            return self(z)[index]
        x = z if net.embedding is None else net.embedding(z)
        for layer in net.layers[:-1]:
            x = net.activation(layer(x))
        last = net.layers[-1]
        out = x @ last.weight[index].T
        if last.bias is not None:
            out = out + last.bias[index]
        return net.activation_output(out)


class ClosureDecoder(FeatureMap):
    """The decoded DOFs of the sampled closure: ``z -> free * phi(z)[index]``.

    The feature map of the hyper-reduced model of a manifold with
    ``modes=None``: the "features" are the DOFs of the closure of the sampled
    entities (``B`` restricted to them is a selection), and the Galerkin
    residual is ``T^T rho`` with ``T`` their Jacobian in ``z``.

    The model holds it WITHOUT the network (``features=None``): the weights
    belong to the manifold alone (a pytree must not carry the same array twice
    among its parameters); :meth:`with_features` puts them back for the online
    programs.

    Args:
        features: The :class:`NetworkFeatures` (or any feature map) of the
            manifold, or None (see above).
        index: ``(q,)`` numpy integer array: the flat DOFs of the closure
            (static: the sampled entities are).
        scale: ``(q,)``, ``free[index]`` (the Dirichlet DOFs decode to 0), or None.
    """

    def __init__(self, features: Any, index: Any, scale: Any = None):
        self.features = features
        self.index = index
        self.scale = scale

    def with_features(self, features: Any) -> "ClosureDecoder":
        """The same closure over the feature map ``features``.

        Args:
            features: The manifold's feature map.

        Returns:
            A :class:`ClosureDecoder`.
        """
        return ClosureDecoder(features, self.index, self.scale)

    def __call__(self, z: Any) -> Any:
        """The decoded closure DOFs.

        Args:
            z: ``(r,)``.

        Returns:
            ``(q,)``.
        """
        out = self.features.at(z, self.index)
        return out if self.scale is None else self.scale * out
