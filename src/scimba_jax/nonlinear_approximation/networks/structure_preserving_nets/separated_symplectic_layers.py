"""Separated symplectic layers: shears of ``p`` driven by ``q``."""

import scimba
from scimba_jax.nonlinear_approximation.networks.activations import activation_function
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleLayer,
    VolumePreserving,
)
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class LinearSymplecticLayer(VolumePreserving, InvertibleLayer):
    """Linear symplectic shear: ``p += (W + W^T) q + b(mu)``.

    Args:
        size: Total dimension of the state space (will be split into p and q).
        conditional_size: Dimension of the conditional input tensor.
        key: Random key for initialization.
        **kwargs: Keyword arguments.
    """

    linear_q: Linear
    linear_mu: Linear

    def __init__(
        self,
        size: int,
        conditional_size: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.n = size // 2
        keys = scimba.random.split(key, 2)
        self.linear_q = Linear(self.n, self.n, use_bias=False, key=keys[0])
        self.linear_mu = Linear(conditional_size, self.n, key=keys[1])

    def __call__(
        self, p: NDARRAY_TYPE, q: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Computes the forward pass."""
        p = p + self.linear_q(q) + q @ self.linear_q.weight + self.linear_mu(mu)
        return scimba.xp.concatenate((p, q), axis=-1)

    def backward(
        self, p: NDARRAY_TYPE, q: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Computes the backward (inverse) pass.

        Args:
            p: The momentum tensor of shape `(n,)`.
            q: The position tensor of shape `(n,)`.
            mu: The conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The concatenated tensor of the original `(p, q)`.
        """
        # Forward: p_new = p + W @ q + q @ W^T + linear_mu(mu)
        # Backward: p_old = p_new - W @ q - q @ W^T - linear_mu(mu)
        p = p - self.linear_q(q) - q @ self.linear_q.weight - self.linear_mu(mu)
        return scimba.xp.concatenate((p, q), axis=-1)


class ActivationSymplecticLayer(VolumePreserving, InvertibleLayer):
    """Activation symplectic shear: ``p += a * act(q)``.

    Args:
        size: Total dimension of the state space (will be split into p and q).
        conditional_size: Dimension of the conditional input tensor.
        key: Random key for initialization.
        **kwargs: ``activation`` (default "tanh").
    """

    linear_a: Linear
    act: object

    def __init__(
        self,
        size: int,
        conditional_size: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.n = size // 2
        self.linear_a = Linear(self.n, 1, use_bias=False, key=key)
        activation_type = kwargs.get("activation", "tanh")
        self.act = activation_function(activation_type)

    def __call__(
        self, p: NDARRAY_TYPE, q: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Computes the forward pass."""
        p = p + scimba.xp.squeeze(self.linear_a.weight) * self.act(q)
        return scimba.xp.concatenate((p, q), axis=-1)

    def backward(
        self, p: NDARRAY_TYPE, q: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Computes the backward (inverse) pass.

        Args:
            p: The momentum tensor of shape `(n,)`.
            q: The position tensor of shape `(n,)`.
            mu: The conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The concatenated tensor of the original `(p, q)`.
        """
        p = p - scimba.xp.squeeze(self.linear_a.weight) * self.act(q)
        return scimba.xp.concatenate((p, q), axis=-1)


class GradPotentialSymplecticLayer(VolumePreserving, InvertibleLayer):
    """Gradient-potential symplectic shear: ``p += h W^T (s(mu) * act(W q + b(mu)))``.

    Args:
        size: Total dimension of the state space.
        conditional_size: Dimension of the conditional input tensor.
        width: Width of the internal layers.
        key: Random key for initialization.
        **kwargs: ``activation`` (default "tanh") and step ``h`` (default 0.5).
    """

    linear_q: Linear
    linear_mu: Linear
    scaling: Linear
    activation: object

    def __init__(
        self,
        size: int,
        conditional_size: int,
        width: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.width = width
        keys = scimba.random.split(key, 3)
        self.linear_q = Linear(size, width, use_bias=False, key=keys[0])
        self.linear_mu = Linear(conditional_size, width, key=keys[1])
        self.scaling = Linear(conditional_size, width, use_bias=False, key=keys[2])
        activation_type = kwargs.get("activation", "tanh")
        self.activation = activation_function(activation_type)
        self.h = kwargs.get("h", 0.5)  # Step size for the update

    def __call__(
        self, q: NDARRAY_TYPE, p: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Computes the forward pass."""
        p_int = self.activation(self.linear_q(q) + self.linear_mu(mu))
        p = p + self.h * (self.scaling(mu) * p_int) @ self.linear_q.weight
        return q, p

    def backward(
        self, q: NDARRAY_TYPE, p: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Computes the backward (inverse) pass.

        Args:
            q: The position tensor of shape `(size,)`.
            p: The momentum tensor of shape `(size,)`.
            mu: The conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The original tensors (q, p).
        """
        # Forward: p_new = p + (scaling(mu) * activation(...)) @ linear_q.weight
        # Backward: p_old = p_new - (scaling(mu) * activation(...)) @ linear_q.weight
        p_int = self.activation(self.linear_q(q) + self.linear_mu(mu))
        p = p - self.h * (self.scaling(mu) * p_int) @ self.linear_q.weight
        return q, p


class PeriodicGradPotentialSymplecticLayer(VolumePreserving, InvertibleLayer):
    """Gradient-potential symplectic shear, periodic in ``q`` of period ``period``.

    Args:
        size: Total dimension of the state space.
        conditional_size: Dimension of the conditional input tensor.
        width: Width of the internal layers.
        period: The period of the potential.
        key: Random key for initialization.
        **kwargs: ``activation`` (default "tanh") and step ``h`` (default 0.5).
    """

    linear_q1: Linear
    linear_q2: Linear
    b1: NDARRAY_TYPE
    b2: NDARRAY_TYPE
    linear_mu: Linear
    scaling: Linear
    activation: object
    L: NDARRAY_TYPE

    #: Frozen: geometry, the same object as the network's period.
    L = trainable(False)

    b1 = trainable(True)
    b2 = trainable(True)

    def __init__(
        self,
        size: int,
        conditional_size: int,
        width: int,
        period: NDARRAY_TYPE,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.width = width
        keys = scimba.random.split(key, 4)
        self.linear_q1 = Linear(size, width, use_bias=False, key=keys[0])
        self.linear_q2 = Linear(size, width, use_bias=False, key=keys[1])
        self.b1 = scimba.xp.zeros(width)
        self.b2 = scimba.xp.zeros(width)
        self.linear_mu = Linear(
            conditional_size,
            width,
            key=keys[2],
        )
        self.scaling = Linear(conditional_size, width, use_bias=False, key=keys[3])

        activation_type = kwargs.get("activation", "tanh")
        self.activation = activation_function(activation_type)
        # period may arrive as a tuple/list (static config) or an array
        self.L = scimba.xp.asarray(period)
        self.h = kwargs.get("h", 0.5)  # Step size for the update

    def __call__(
        self, q: NDARRAY_TYPE, p: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Computes the forward pass."""
        phase = 2 * scimba.xp.pi * q / self.L

        cos_phase = scimba.xp.cos(phase)
        sin_phase = scimba.xp.sin(phase)

        z1 = self.linear_q1(cos_phase) + self.b1
        z2 = self.linear_q2(sin_phase) + self.b2

        p_int1 = self.activation(z1 + self.linear_mu(mu))
        p_int2 = self.activation(z2 + self.linear_mu(mu))

        result = ((self.scaling(mu) * p_int2) @ self.linear_q2.weight) * cos_phase
        result = (
            result - ((self.scaling(mu) * p_int1) @ self.linear_q1.weight) * sin_phase
        )

        p = p + self.h * result

        return q, p

    def backward(
        self, q: NDARRAY_TYPE, p: NDARRAY_TYPE, mu: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Computes the backward (inverse) pass.

        Args:
            q: The position tensor of shape `(size,)`.
            p: The momentum tensor of shape `(size,)`.
            mu: The conditional input tensor of shape `(conditional_size,)`.

        Returns:
            The original tensors (q, p).
        """
        phase = 2 * scimba.xp.pi * q / self.L

        cos_phase = scimba.xp.cos(phase)
        sin_phase = scimba.xp.sin(phase)

        z1 = self.linear_q1(cos_phase) + self.b1
        z2 = self.linear_q2(sin_phase) + self.b2

        p_int1 = self.activation(z1 + self.linear_mu(mu))
        p_int2 = self.activation(z2 + self.linear_mu(mu))

        result = ((self.scaling(mu) * p_int2) @ self.linear_q2.weight) * cos_phase
        result = (
            result - ((self.scaling(mu) * p_int1) @ self.linear_q1.weight) * sin_phase
        )

        p = p - self.h * result
        return q, p
