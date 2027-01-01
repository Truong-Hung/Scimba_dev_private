"""Input Convex Neural Network (Amos et al., 2017)."""

from __future__ import annotations

from typing import Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.activations import activation_function
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


class ICNN(ScimbaModule):
    r"""Input Convex Neural Network (Amos et al., 2017), convex in :math:`x`.

    :math:`z_{k+1} = \sigma(\text{softplus}(W_z^{(k)}) z_k + W_x^{(k+1)} x + b_{k+1})`:
    the passthrough weights go through ``softplus``, so :math:`W_z \geq 0`.

    Args:
        in_size: Input dimension.
        out_size: Output dimension.
        hidden_sizes: Sizes of the hidden layers. Defaults to ``[32]``.
        activation: Activation name, convex and non-decreasing. Defaults to
            ``"softplus"``.
        activation_output: Output activation, convex and non-decreasing.
            Defaults to ``"id"``.
        key: JAX PRNG key.
    """

    def __init__(
        self,
        in_size: int,
        out_size: int,
        hidden_sizes: Sequence[int] = [32],
        activation: str = "softplus",
        activation_output: str | None = "id",
        key: KEY_TYPE = scimba.random.key(0),
    ):
        self.in_size = in_size
        self.out_size = out_size

        sizes = [in_size, *hidden_sizes, out_size]
        n_layers = len(sizes) - 1  # number of weight layers

        key_x, key_z, key_act = scimba.random.split(key, 3)
        keys_x = scimba.random.split(key_x, n_layers)
        keys_z = scimba.random.split(key_z, n_layers - 1)

        # layers_x[i] : in_size → sizes[i+1]  (with bias)
        self.layers_x = tuple(
            Linear(in_size, sizes[i + 1], key=keys_x[i]) for i in range(n_layers)
        )

        # layers_z[i] : sizes[i+1] → sizes[i+2]  (no bias, it lives in layers_x)
        self.layers_z = tuple(
            Linear(sizes[i + 1], sizes[i + 2], use_bias=False, key=keys_z[i])
            for i in range(n_layers - 1)
        )

        key_act, key_act_out = scimba.random.split(key_act)
        self.activation = activation_function(activation, key=key_act)
        self.activation_output = activation_function(activation_output, key=key_act_out)

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the model at input features."""
        # first hidden layer: only x connection
        z = self.activation(self.layers_x[0](x))

        # subsequent hidden layers
        for lx, lz in zip(self.layers_x[1:-1], self.layers_z[:-1]):
            W_z = scimba.nn.softplus(lz.weight)
            z = self.activation(W_z @ z + lx(x))

        # output layer
        W_z_last = scimba.nn.softplus(self.layers_z[-1].weight)
        return self.activation_output(W_z_last @ z + self.layers_x[-1](x))


class PICNN(ScimbaModule):
    r"""Partially Input Convex Neural Network (Amos et al., 2017, eq. 3).

    :math:`(u, y) \mapsto f(u, y)` convex in :math:`y` for every context
    :math:`u`, unconstrained in :math:`u`: a potential of the velocity that must
    be convex in ``v`` at every ``(t, x)``. Two paths of hidden sizes
    :math:`[h_1, \ldots, h_K]`:

    .. math::
        u_{i+1} &= \tanh(W_u^{(i)} u_i + b_u^{(i)}) \\
        z_{i+1} &= g\!\left(\text{softplus}(W_z^{(i)})\,
                    \big(z_i \odot [W_{zu}^{(i)} u_i + b_{zu}^{(i)}]_+\big)
                  + W_y^{(i)} \big(y \odot (W_{yu}^{(i)} u_i + b_{yu}^{(i)})\big)
                  + W_{uz}^{(i)} u_i + b^{(i)}\right)

    with :math:`g` convex and non-decreasing (``softplus``) and a linear last
    layer. ``y`` enters linearly and through ``z_i`` with non-negative weights,
    so :math:`f` is convex in ``y``: :math:`y \mapsto \nabla_y f` is an optimal
    transport map, with no fold.

    Args:
        context_size: Dimension of ``u``.
        convex_size: Dimension of ``y``.
        hidden_sizes: Sizes of the hidden layers (both paths).
        activation: The convex non-decreasing activation of the convex path.
        key: PRNG key.
    """

    def __init__(
        self,
        context_size: int,
        convex_size: int,
        hidden_sizes: Sequence[int] = (16, 16),
        activation: str = "softplus",
        key: KEY_TYPE = scimba.random.key(0),
    ):
        self.context_size = context_size
        self.convex_size = convex_size
        sizes = [*hidden_sizes, 1]
        u_sizes = [context_size, *hidden_sizes]
        n = len(sizes)
        keys = scimba.random.split(key, 6 * n + 1)
        self.layers_u = tuple(
            Linear(u_sizes[i], u_sizes[i + 1], key=keys[i]) for i in range(n - 1)
        )
        self.layers_zu = tuple(
            Linear(u_sizes[i], sizes[i - 1], key=keys[n + i]) for i in range(1, n)
        )
        self.layers_z = tuple(
            Linear(sizes[i - 1], sizes[i], use_bias=False, key=keys[2 * n + i])
            for i in range(1, n)
        )
        self.layers_yu = tuple(
            Linear(u_sizes[i], convex_size, key=keys[3 * n + i]) for i in range(n)
        )
        self.layers_y = tuple(
            Linear(convex_size, sizes[i], use_bias=False, key=keys[4 * n + i])
            for i in range(n)
        )
        self.layers_uz = tuple(
            Linear(u_sizes[i], sizes[i], key=keys[5 * n + i]) for i in range(n)
        )
        self.activation = activation_function(activation, key=keys[-1])

    def __call__(self, u: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate the potential at a context and a convex input.

        Args:
            u: The context, ``(context_size,)``.
            y: The convex input, ``(convex_size,)``.

        Returns:
            ``(1,)``.
        """
        n = len(self.layers_y)
        z = None
        for i in range(n):
            pre = self.layers_y[i](y * self.layers_yu[i](u)) + self.layers_uz[i](u)
            if z is not None:
                gate = scimba.nn.relu(self.layers_zu[i - 1](u))
                pre = pre + scimba.nn.softplus(self.layers_z[i - 1].weight) @ (z * gate)
            z = pre if i == n - 1 else self.activation(pre)
            if i < n - 1:
                u = scimba.xp.tanh(self.layers_u[i](u))
        return z
