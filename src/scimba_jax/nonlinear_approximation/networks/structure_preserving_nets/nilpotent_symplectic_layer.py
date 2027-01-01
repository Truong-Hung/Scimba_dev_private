"""Nilpotent layers for invertible neural networks."""

import scimba
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleLayer,
    VolumePreserving,
)
from scimba_jax.utils.scimba_pytree import trainable


class PSymplecticLayer(VolumePreserving, InvertibleLayer):
    """A nilpotent symplectic layer: ``z = y + α'(W y + W_mu mu) J W``.

    ``α`` is a trainable polynomial of degree ``deg``, ``J`` the symplectic matrix.

    Args:
        size: Total dimension of the state space.
        conditional_size: Dimension of the conditional input.
        deg: Degree of the polynomial α.
        key: Random key for initialization.
        **kwargs: Additional keyword arguments.
    """

    W: Linear  # Linear (size,) -> scalar
    W_mu: Linear  # Linear (conditional_size,) -> scalar
    poly_coeffs: scimba.xp.ndarray
    J: scimba.xp.ndarray

    poly_coeffs = trainable(True)

    def __init__(
        self,
        size: int,
        conditional_size: int,
        deg: int,
        key: scimba.Array = scimba.random.key(0),
        **kwargs,
    ):
        self.size = size
        self.conditional_size = conditional_size
        self.n = size // 2
        self.deg = deg
        self.reverse_mode = kwargs.pop("reverse_mode", False)

        keys = scimba.random.split(key, 3)

        self.W = Linear(size, 1, use_bias=False, key=keys[0])
        self.W_mu = Linear(conditional_size, 1, use_bias=False, key=keys[1])
        # Polynomial coefficients a_i for i=0 to deg (initialized small)
        self.poly_coeffs = scimba.random.normal(keys[2], (deg + 1,)) * 0.1

        # Symplectic matrix J = [[0, I], [-I, 0]]
        J = scimba.xp.zeros((size, size))
        J = scimba.at(J)[: self.n, self.n :].set(scimba.xp.eye(self.n))
        J = scimba.at(J)[self.n :, : self.n].set(-scimba.xp.eye(self.n))
        self.J = J

    def _eval_poly_derivative(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Evaluates the derivative of the polynomial α at x."""
        result = scimba.xp.array(0.0)
        for i in range(1, self.deg + 1):
            result = result + i * self.poly_coeffs[i] * scimba.xp.power(x, i - 1)
        return result

    def __call__(
        self, y: scimba.xp.ndarray, mu: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Computes the forward pass."""
        linear_comb = scimba.xp.squeeze(self.W(y)) + scimba.xp.squeeze(self.W_mu(mu))

        alpha_prime = self._eval_poly_derivative(linear_comb)

        # W.weight is (1, size): squeeze to (size,)
        JW = self.J @ scimba.xp.squeeze(self.W.weight)

        z = y + alpha_prime * JW

        return z

    def backward(
        self, z: scimba.xp.ndarray, mu: scimba.xp.ndarray, max_iter: int = 2000
    ) -> scimba.xp.ndarray:
        """Computes the inverse by a damped fixed-point iteration.

        Args:
            z: Output tensor of shape `(size,)`.
            mu: Conditional input tensor of shape `(conditional_size,)`.
            max_iter: Maximum number of iterations for fixed point iteration.

        Returns:
            Original input tensor y of shape `(size,)`.
        """
        damping = 0.5  # Damping factor for stability

        def body_fn(carry):
            y, i = carry
            linear_comb = scimba.xp.squeeze(self.W(y)) + scimba.xp.squeeze(
                self.W_mu(mu)
            )
            alpha_prime = self._eval_poly_derivative(linear_comb)
            JW = self.J @ scimba.xp.squeeze(self.W.weight)

            y_new = (1 - damping) * y + damping * (z - alpha_prime * JW)
            return y_new, i + 1

        def cond_fn(carry):
            y, i = carry
            y_next, _ = body_fn(carry)
            converged = scimba.xp.allclose(y_next, y, atol=1e-6)
            return scimba.xp.logical_and(scimba.xp.logical_not(converged), i < max_iter)

        y_init = z
        y_final, _ = scimba.lax.while_loop(cond_fn, body_fn, (y_init, 0))

        return y_final
