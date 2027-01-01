"""Symplectic coupling layers for structure-preserving neural networks."""

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleLayer,
    VolumePreserving,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.separated_symplectic_layers import (  # noqa: E501
    ActivationSymplecticLayer,
    GradPotentialSymplecticLayer,
    LinearSymplecticLayer,
    PeriodicGradPotentialSymplecticLayer,
)
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.split_layer import (  # noqa E501
    SplittingLayer,
)
from scimba_jax.utils.scimba_pytree import trainable


class GSymplecticLayer(VolumePreserving, InvertibleLayer):
    """A G-symplectic coupling layer: two gradient-potential shears (p, then q).

    Args:
        size: Total dimension of the state space (will be split in half).
        conditional_size: Dimension of the conditional input.
        width: Width of the internal layers.
        key: Random key for initialization.
        **kwargs: Additional keyword arguments.
    """

    G1layer: GradPotentialSymplecticLayer
    G2layer: GradPotentialSymplecticLayer
    split_layer: SplittingLayer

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
        self.n = size // 2
        self.width = width

        keys = scimba.random.split(key, 2)

        # Networks for transforming p based on q
        self.G1layer = GradPotentialSymplecticLayer(
            size=self.n,
            conditional_size=conditional_size,
            width=width,
            key=keys[0],
            **kwargs,
        )

        self.G2layer = GradPotentialSymplecticLayer(
            size=self.n,
            conditional_size=conditional_size,
            width=width,
            key=keys[1],
            **kwargs,
        )

        self.split_layer = SplittingLayer(size=size, conditional_size=0, num_splits=2)

    def __call__(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Applies the forward coupling transformation."""
        q, p = self.split_layer.split(y)
        q_1, p_1 = self.G1layer(q, p, mu)
        p_2, q_2 = self.G2layer(p_1, q_1, mu)
        y = self.split_layer.unsplit([q_2, p_2])

        return y

    def backward(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Applies the inverse coupling transformation.

        Args:
            y: Input tensor of shape `(size,)`.
            mu: Conditional input of shape `(conditional_size,)`.

        Returns:
            Inverse transformed tensor of shape `(size,)`.
        """
        # Inverse in reverse order
        # y contains [q_2, p_2] from forward
        q_2, p_2 = self.split_layer.split(y)
        # Inverse G2: (p_2, q_2) -> (p_1, q_1)
        p_1, q_1 = self.G2layer.backward(p_2, q_2, mu)
        # Inverse G1: (q_1, p_1) -> (q, p)
        q, p = self.G1layer.backward(q_1, p_1, mu)
        y = self.split_layer.unsplit([q, p])

        return y


class PeriodicGSymplecticLayer(VolumePreserving, InvertibleLayer):
    """A G-symplectic coupling layer, periodic in the first variable.

    Args:
        size: Total dimension of the state space (will be split in half).
        conditional_size: Dimension of the conditional input.
        width: Width of the internal layers.
        period: The period of the potential.
        key: Random key for initialization.
        **kwargs: Additional keyword arguments.
    """

    period: scimba.xp.ndarray
    G1layer: PeriodicGradPotentialSymplecticLayer
    G2layer: GradPotentialSymplecticLayer
    split_layer: SplittingLayer

    #: Frozen: geometry, the same object as the network's period.
    period = trainable(False)

    def __init__(
        self,
        size: int,
        conditional_size: int,
        width: int,
        period: scimba.xp.ndarray,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.n = size // 2
        self.width = width
        self.period = period

        keys = scimba.random.split(key, 2)

        # Networks for transforming p based on q
        self.G1layer = PeriodicGradPotentialSymplecticLayer(
            size=self.n,
            conditional_size=conditional_size,
            width=width,
            period=self.period,
            key=keys[0],
            **kwargs,
        )

        self.G2layer = GradPotentialSymplecticLayer(
            size=self.n,
            conditional_size=conditional_size,
            width=width,
            key=keys[1],
            **kwargs,
        )

        self.split_layer = SplittingLayer(size=size, conditional_size=0, num_splits=2)

    def __call__(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Applies the forward coupling transformation."""
        q, p = self.split_layer.split(y)
        q_1, p_1 = self.G1layer(q, p, mu)
        p_2, q_2 = self.G2layer(p_1, q_1, mu)

        y = self.split_layer.unsplit([q_2, p_2])

        return y

    def backward(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Applies the inverse coupling transformation.

        Args:
            y: Input tensor of shape `(size,)`.
            mu: Conditional input of shape `(conditional_size,)`.

        Returns:
            Inverse transformed tensor of shape `(size,)`.
        """
        # Inverse in reverse order
        # y contains [q_2, p_2] from forward
        q_2, p_2 = self.split_layer.split(y)
        # Inverse G2: (p_2, q_2) -> (p_1, q_1)
        p_1, q_1 = self.G2layer.backward(p_2, q_2, mu)
        # Inverse G1: (q_1, p_1) -> (q, p)
        q, p = self.G1layer.backward(q_1, p_1, mu)
        y = self.split_layer.unsplit([q, p])

        return y


class LASymplecticLayer(VolumePreserving, InvertibleLayer):
    """A LA-symplectic coupling layer.

    Applies Linear-Activation coupling transformations preserving symplectic structure.

    Args:
        size: Total dimension of the state space (will be split in half).
        conditional_size: Dimension of the conditional input.
        width: Width of the internal layers.
        key: Random key for initialization.
        **kwargs: Additional keyword arguments.
    """

    Linear1layer: LinearSymplecticLayer
    Activation1layer: ActivationSymplecticLayer
    Linear2layer: LinearSymplecticLayer
    Activation2layer: ActivationSymplecticLayer
    split_layer: SplittingLayer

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
        self.n = size // 2
        self.width = width

        keys = scimba.random.split(key, 4)

        # Each sublayer takes the size of (q, p) and returns the pair it was given
        self.Linear1layer = LinearSymplecticLayer(
            size=size,
            conditional_size=conditional_size,
            key=keys[0],
            **kwargs,
        )
        self.Activation1layer = ActivationSymplecticLayer(
            size=size,
            conditional_size=conditional_size,
            key=keys[1],
            **kwargs,
        )

        self.Linear2layer = LinearSymplecticLayer(
            size=size,
            conditional_size=conditional_size,
            key=keys[2],
            **kwargs,
        )
        self.Activation2layer = ActivationSymplecticLayer(
            size=size,
            conditional_size=conditional_size,
            key=keys[3],
            **kwargs,
        )

        self.split_layer = SplittingLayer(size=size, conditional_size=0, num_splits=2)

    def __call__(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Applies the forward coupling transformation."""
        q, p = self.split_layer.split(y)
        p = self.Linear1layer(p, q, mu)[: self.n]
        q = self.Activation1layer(q, p, mu)[: self.n]
        q = self.Linear2layer(q, p, mu)[: self.n]
        p = self.Activation2layer(p, q, mu)[: self.n]
        return self.split_layer.unsplit([q, p])

    def backward(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Applies the inverse coupling transformation.

        Args:
            y: Input tensor of shape `(size,)`.
            mu: Conditional input of shape `(conditional_size,)`.

        Returns:
            Inverse transformed tensor of shape `(size,)`.
        """
        q, p = self.split_layer.split(y)
        p = self.Activation2layer.backward(p, q, mu)[: self.n]
        q = self.Linear2layer.backward(q, p, mu)[: self.n]
        q = self.Activation1layer.backward(q, p, mu)[: self.n]
        p = self.Linear1layer.backward(p, q, mu)[: self.n]
        return self.split_layer.unsplit([q, p])
