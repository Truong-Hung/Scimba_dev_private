"""Random-network bases: basis functions built from (partly) untrained networks.

:class:`DeepBasis` (one MLP with ``n_basis`` outputs),
:class:`RandomFeaturesBasis` (one frozen random feature per centre) and
:class:`RandomFeaturePOUBasis` (Random Feature Method, Chen et al.,
arXiv:2207.13380). Arrays are always ``scimba.xp``; flags declare what is trainable.
"""

from typing import Sequence

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.kernel_basis import Id, _PointBasis
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.nonlinear_approximation.networks.activations import (
    activation_function,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

KEY_TYPE = scimba.xp.ndarray


class DeepBasis(_PointBasis, ScimbaPytree):
    """Basis produced by a single trainable MLP with ``n_basis`` outputs.

    ``phi_i(x) = net(T(x))[i]``, all outputs of one network.

    Args:
        dim: Input spatial dimension.
        output_dim: Number of output components (a ``"vec"`` basis repeats
            the scalar value).
        n_basis: Number of basis functions (the MLP's output size).
        hidden_sizes: Hidden layer sizes of the MLP. Defaults to ``[32]``.
        activation: Activation function name for the MLP. Defaults to "tanh".
        key: PRNG key for the MLP's initialization.
        mapping: Coordinate mapping applied before evaluating the network.
        basis_type: ``"vec"``, ``"field"`` or ``"scalar"``.
        **kwargs: Additional keyword arguments passed to the MLP.
    """

    def __init__(
        self,
        dim: int,
        output_dim: int,
        n_basis: int,
        hidden_sizes: Sequence[int] = [32],
        activation: str = "tanh",
        key: KEY_TYPE = scimba.random.key(0),
        mapping: Mapping = None,
        basis_type: str = "vec",
        **kwargs,
    ):
        self.dim = dim
        self.output_dim = output_dim
        self.n_basis = n_basis
        self.net = MLP(
            in_size=dim,
            out_size=n_basis,
            hidden_sizes=hidden_sizes,
            activation=activation,
            key=key,
            **kwargs,
        )
        self.mapping = mapping if mapping is not None else Mapping([Id()])
        # KernelBasis-shaped adapter for CollocationVariables: `centers` is an
        # unused placeholder kept for its shape.
        self.nb_centers = n_basis
        self.centers = np.zeros((n_basis, dim))
        self.basis_type = basis_type

    def _value(self, i: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Output ``i`` of the network at ``T(x)``."""
        return self.net(self.mapping.local_mapping(x))[i]

    def kernel_function(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int
    ) -> scimba.xp.ndarray:
        """The scalar basis ``i`` at ``x`` (``y`` ignored), not repeated."""
        return self._value(i, x)

    def all_values(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Scalar values of all ``n_basis`` functions at ``x``, one network call.

        Args:
            x: Evaluation point, shape ``(dim,)``.

        Returns:
            All ``nb_centers`` scalar values at ``x``, shape ``(n_basis,)``.
        """
        return self.net(self.mapping.local_mapping(x))


class RandomFeaturesBasis(_PointBasis, ScimbaPytree):
    """Centred random features ``phi_j(x) = sigma(W_j (x - x_j) / s + b_j)``.

    One ``(W_j, b_j)`` per centre, drawn once and frozen by default (random
    features / extreme learning machine).

    Args:
        dim: Input spatial dimension.
        output_dim: Number of output components (a ``"vec"`` basis repeats
            the scalar value).
        centers: Centers ``x_j``, shape ``(nb_centers, dim)``.
        scale: The bandwidth ``s`` dividing ``W_j (x - x_j)``. Defaults to 1.0.
        activation: Activation function name ``sigma``. Defaults to "tanh".
        learnable_center_bool: Whether ``centers`` are trainable.
        learnable_features_bool: Whether ``W``/``b`` are trainable (default
            False).
        key: PRNG key used to draw ``W``/``b``.
        mapping: Coordinate mapping applied before evaluating the feature.
        basis_type: ``"vec"``, ``"field"`` or ``"scalar"``.
    """

    def __init__(
        self,
        dim: int,
        output_dim: int,
        centers: scimba.xp.ndarray,
        scale: float = 1.0,
        activation: str = "tanh",
        learnable_center_bool: bool = False,
        learnable_features_bool: bool = False,
        key: KEY_TYPE = scimba.random.key(0),
        mapping: Mapping = None,
        basis_type: str = "vec",
    ):
        self.dim = dim
        self.output_dim = output_dim
        # Always arrays: the flags declare the role, not the placement.
        self.centers = scimba.xp.asarray(centers)
        self.nb_centers = int(centers.shape[0])
        self.scale = scale
        self.learnable_center_bool = learnable_center_bool
        self.learnable_features_bool = learnable_features_bool

        k_w, k_b = scimba.random.split(key, 2)
        self.w = scimba.random.normal(k_w, (self.nb_centers, dim))
        self.b = scimba.random.normal(k_b, (self.nb_centers,))
        trainable(self, learnable_center_bool, field="centers")
        trainable(self, learnable_features_bool, field="w")
        trainable(self, learnable_features_bool, field="b")

        self.activation = activation_function(activation, in_size=dim, key=key)
        self.mapping = mapping if mapping is not None else Mapping([Id()])
        self.basis_type = basis_type

    def _value(self, i: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The feature of centre ``i`` at ``T(x)``."""
        w_j, b_j = scimba.xp.asarray(self.w)[i], scimba.xp.asarray(self.b)[i]
        phi_x = self.mapping.local_mapping(x)
        return self.activation(
            scimba.xp.dot(w_j, phi_x - self.centers[i]) / self.scale + b_j
        )


def _pou_window_1d(t: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Smooth 1-D partition-of-unity window (Chen et al., eq. 2.7)."""
    left = (1.0 + scimba.xp.sin(2.0 * scimba.xp.pi * t)) / 2.0
    right = (1.0 - scimba.xp.sin(2.0 * scimba.xp.pi * t)) / 2.0
    return scimba.xp.where(
        t < -1.25,
        0.0,
        scimba.xp.where(
            t < -0.75,
            left,
            scimba.xp.where(t < 0.75, 1.0, scimba.xp.where(t < 1.25, right, 0.0)),
        ),
    )


class RandomFeaturePOUBasis(_PointBasis, ScimbaPytree):
    """Random Feature Method basis (Chen, Chi, E & Yang, arXiv:2207.13380, eq. 2.8).

    ``Psi_{nj}(x) = psi_n(x) sigma(k_{nj} . (x - x_n) / r_n + b_{nj})``,
    ``J`` frozen features per patch; flat index ``i = n * J + j``.

    Args:
        dim: Input spatial dimension.
        output_dim: Number of output components (a ``"vec"`` basis repeats
            the scalar value).
        centers: Patch centers ``x_n``, shape ``(nb_patches, dim)``.
        radii: Patch half-widths ``r_n``, scalar or ``(nb_patches, dim)``.
        n_features_per_patch: Number of random features ``J`` per patch.
        activation: Activation function name ``sigma``. Defaults to "tanh".
        weight_scale: Standard deviation of the drawn ``k_nj`` and ``b_nj``
            (the paper's ``R_m``, there for a uniform law). Defaults to 1.0.
        learnable_center_bool: Whether ``centers`` and ``radii`` are trainable.
        learnable_features_bool: Whether ``W``/``b`` are trainable (default
            False).
        key: PRNG key used to draw ``W``/``b``.
        mapping: Coordinate mapping applied before evaluating the basis.
        basis_type: ``"vec"``, ``"field"`` or ``"scalar"``.
    """

    def __init__(
        self,
        dim: int,
        output_dim: int,
        centers: scimba.xp.ndarray,
        radii: scimba.xp.ndarray | float,
        n_features_per_patch: int,
        activation: str = "tanh",
        weight_scale: float = 1.0,
        learnable_center_bool: bool = False,
        learnable_features_bool: bool = False,
        key: KEY_TYPE = scimba.random.key(0),
        mapping: Mapping = None,
        basis_type: str = "vec",
    ):
        self.dim = dim
        self.output_dim = output_dim
        self.nb_patches = int(centers.shape[0])
        self.n_features_per_patch = n_features_per_patch
        self.nb_centers = self.nb_patches * n_features_per_patch

        radii = scimba.xp.broadcast_to(scimba.xp.asarray(radii), (self.nb_patches, dim))
        # Always arrays: the flags declare the role, not the placement.
        self.centers = scimba.xp.asarray(centers)
        self.radii = scimba.xp.asarray(radii)
        self.learnable_center_bool = learnable_center_bool
        self.learnable_features_bool = learnable_features_bool
        trainable(self, learnable_center_bool, field="centers")
        trainable(self, learnable_center_bool, field="radii")
        trainable(self, learnable_features_bool, field="w")
        trainable(self, learnable_features_bool, field="b")

        k_w, k_b = scimba.random.split(key, 2)
        w = scimba.random.normal(k_w, (self.nb_patches, n_features_per_patch, dim))
        b = scimba.random.normal(k_b, (self.nb_patches, n_features_per_patch))
        self.w = weight_scale * scimba.xp.asarray(w)
        self.b = weight_scale * scimba.xp.asarray(b)

        self.activation = activation_function(activation, in_size=dim, key=key)
        self.mapping = mapping if mapping is not None else Mapping([Id()])
        self.basis_type = basis_type

    def _local_coords(self, n: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Patch-normalized local coordinates ``x_tilde_n = (x - x_n) / r_n``."""
        phi_x = self.mapping.local_mapping(x)
        x_n = self.centers[n]
        r_n = scimba.xp.asarray(self.radii)[n]
        return (phi_x - x_n) / r_n

    def _psi(self, n: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Partition-of-unity window ``psi_n(x)`` (tensor product, eq. 2.6-2.7)."""
        x_tilde = self._local_coords(n, x)
        return scimba.xp.prod(_pou_window_1d(x_tilde))

    def all_values(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Scalar values of all basis functions at ``x``, ``psi_n`` once per patch.

        Args:
            x: Evaluation point, shape ``(dim,)``.

        Returns:
            All values, flat index ``i = n * J + j``, ``(nb_patches * J,)``.
        """
        phi_x = self.mapping.local_mapping(x)
        centers = self.centers  # (P, dim)
        radii = scimba.xp.asarray(self.radii)  # (P, dim)
        w = scimba.xp.asarray(self.w)  # (P, J, dim)
        b = scimba.xp.asarray(self.b)  # (P, J)

        x_tilde = (phi_x[None, :] - centers) / radii  # (P, dim)
        psi = scimba.xp.prod(_pou_window_1d(x_tilde), axis=-1)  # (P,), once per patch
        phi = self.activation(scimba.xp.einsum("pjd,pd->pj", w, x_tilde) + b)  # (P, J)
        return (psi[:, None] * phi).reshape(-1)  # (P*J,)  ordering n*J + j

    def _value(self, i: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``Psi_{nj}(x)``, ``i = n * J + j``."""
        n, j = i // self.n_features_per_patch, i % self.n_features_per_patch
        w_nj = scimba.xp.asarray(self.w)[n, j]
        b_nj = scimba.xp.asarray(self.b)[n, j]
        phi_nj = self.activation(scimba.xp.dot(w_nj, self._local_coords(n, x)) + b_nj)
        return self._psi(n, x) * phi_nj
