"""Nonlocal kernel-integral layer between two fixed (static) point clouds.

``g_j = sum_i K_theta(y_j, x_i) f_i`` with ``K_theta`` an MLP of
``(y, x[, feature_fn(x, y)])`` reshaped to ``(nb_features_out, nb_features_in)``.
"""

from typing import Callable, Sequence

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree

KEY_TYPE = scimba.xp.ndarray


class NonlocalKernelLayer(ScimbaPytree):
    """Kernel integral operator between two fixed point clouds (possibly equal).

    Args:
        x_points: Fixed support points, shape ``(nb_point_x, dim)``.
        y_points: Fixed query points, shape ``(nb_point_y, dim)``.
        nb_features_in: Number of input features (size of each ``f_i``).
        nb_features_out: Number of output features (size of each ``g_j``).
        feature_fn: Optional ``(x, y) -> R^m`` extra kernel inputs; ``None``
            means none.
        nb_extra_features: Size ``m`` of ``feature_fn``'s output (required
            with ``feature_fn``).
        hidden_sizes: Hidden layer sizes of the kernel MLP. Defaults to [32].
        key: PRNG key for the kernel MLP's initialization.
        use_scan: If True, sum over the support points with ``lax.scan``
            instead of ``vmap`` (less memory).
        **kwargs: Additional keyword arguments passed to the kernel MLP.
    """

    def __init__(
        self,
        x_points: scimba.xp.ndarray,
        y_points: scimba.xp.ndarray,
        nb_features_in: int,
        nb_features_out: int,
        feature_fn: Callable[[scimba.xp.ndarray, scimba.xp.ndarray], scimba.xp.ndarray]
        | None = None,
        nb_extra_features: int = 0,
        hidden_sizes: Sequence[int] = [32],
        key: KEY_TYPE = scimba.random.key(0),
        use_scan: bool = False,
        **kwargs,
    ):
        x_points = np.asarray(x_points)
        y_points = np.asarray(y_points)
        self.x_points = x_points  # numpy -> static (fixed support cloud)
        self.y_points = y_points  # numpy -> static (fixed query cloud)
        self.dim = int(x_points.shape[-1])
        self.nb_point_x = int(x_points.shape[0])
        self.nb_point_y = int(y_points.shape[0])
        self.nb_features_in = nb_features_in
        self.nb_features_out = nb_features_out
        self.feature_fn = feature_fn
        self.nb_extra_features = nb_extra_features if feature_fn is not None else 0
        self.use_scan = use_scan
        self.kernel_net = MLP(
            in_size=2 * self.dim + self.nb_extra_features,
            out_size=nb_features_out * nb_features_in,
            hidden_sizes=hidden_sizes,
            key=key,
            **kwargs,
        )

    @staticmethod
    def _kernel_matrix(
        layer: "NonlocalKernelLayer", y: scimba.xp.ndarray, x: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``K_theta(y, x)`` as a ``(nb_features_out, nb_features_in)`` matrix."""
        if layer.feature_fn is not None:
            extra = layer.feature_fn(x, y)  # (m,)
            inputs = scimba.xp.concatenate([y, x, extra], axis=-1)
        else:
            inputs = scimba.xp.concatenate([y, x], axis=-1)
        return layer.kernel_net(inputs).reshape(
            layer.nb_features_out, layer.nb_features_in
        )

    @staticmethod
    def _all_pairs_gemm(
        layer: "NonlocalKernelLayer", f: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """The whole ``g = K_all @ f``, every pair on one flat batch axis."""
        x = scimba.xp.asarray(layer.x_points)  # (nb_point_x, dim)
        y = scimba.xp.asarray(layer.y_points)  # (nb_point_y, dim)

        # All (y_j, x_i) pairs, flattened row-major: pair (j, i) -> flat j*Nx+i.
        y_rep = scimba.xp.repeat(y, layer.nb_point_x, axis=0)  # (Ny*Nx, dim)
        x_tile = scimba.xp.tile(x, (layer.nb_point_y, 1))  # (Ny*Nx, dim)
        if layer.feature_fn is not None:
            extra = scimba.vmap(layer.feature_fn)(x_tile, y_rep)  # (Ny*Nx, m)
            inputs = scimba.xp.concatenate([y_rep, x_tile, extra], axis=-1)
        else:
            inputs = scimba.xp.concatenate(
                [y_rep, x_tile], axis=-1
            )  # (Ny*Nx, 2*dim[+m])

        k_flat = scimba.vmap(layer.kernel_net)(
            inputs
        )  # (Ny*Nx, out*in), one GEMM/layer
        k_vals = k_flat.reshape(
            layer.nb_point_y,
            layer.nb_point_x,
            layer.nb_features_out,
            layer.nb_features_in,
        )
        return scimba.xp.einsum("jpoi,pi->jo", k_vals, f)

    @staticmethod
    def _sum_over_points_scan(
        layer: "NonlocalKernelLayer", y: scimba.xp.ndarray, f: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """``sum_i K(y, x_i) f_i``, accumulated sequentially via ``lax.scan``."""
        x = scimba.xp.asarray(layer.x_points)

        def step(acc: scimba.xp.ndarray, x_i_f_i: tuple) -> tuple:
            x_i, f_i = x_i_f_i
            k_i = NonlocalKernelLayer._kernel_matrix(layer, y, x_i)
            return acc + k_i @ f_i, None

        g0 = scimba.xp.zeros(layer.nb_features_out)
        g, _ = scimba.lax.scan(step, g0, (x, f))
        return g

    def __call__(self, f: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Evaluate ``g_j = sum_i K(y_j, x_i) f_i`` for every query point."""
        if self.use_scan:
            y = scimba.xp.asarray(self.y_points)
            return scimba.vmap(lambda y_j: self._sum_over_points_scan(self, y_j, f))(y)
        return self._all_pairs_gemm(self, f)

    def ndof(self) -> int:
        """Number of trainable degrees of freedom (the kernel MLP's weights).

        Returns:
            The number of trainable degrees of freedom.
        """
        return self.kernel_net.ndof()
