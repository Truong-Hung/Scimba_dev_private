"""Kernel basis: a set of translated kernel functions centred on given points.

``centers`` is always a ``scimba.xp`` array; ``learnable_center_bool`` declares its
role (``trainable``). ``learnable_kernel_bool=False`` freezes the whole kernel.
"""

from typing import Callable

import scimba
from scimba_jax.linear_approximation.basis.kernel_function import KernelFunction
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable


class Id(InvertibleFunction):
    """Identity invertible mapping ``f(x) = x``."""

    def __init__(self):
        super().__init__(f=lambda x: x, f_inv=lambda y: y)


class _PointBasis:
    """``__call__`` and ``derivative`` of a basis from its scalar ``_value(i, x)``."""

    def __call__(self, i: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Evaluate the ``i``-th basis function at a point ``x``."""
        val = self._value(i, x)
        if self.basis_type == "vec":
            return scimba.xp.repeat(val, self.output_dim, axis=-1)
        return val

    def kernel_function(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int
    ) -> scimba.xp.ndarray:
        """KernelBasis-compatible adapter: basis ``i`` at ``x`` (``y`` ignored).

        A bound method (not a closure), so it reads the current parameters.

        Args:
            x: Evaluation point, shape ``(dim,)``.
            y: Ignored, kept for the ``KernelFunction`` call signature.
            i: Basis index.

        Returns:
            The value of basis ``i`` at ``x``.
        """
        return self(i, x)

    def derivative(self, i: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Jacobian of the ``i``-th basis function at ``x`` (chain rule included).

        Args:
            i: Basis index.
            x: Evaluation point, shape ``(dim,)``.

        Returns:
            The Jacobian of the basis value w.r.t. ``x``.
        """
        return scimba.jacobian(lambda x_: self._value(i, x_))(x)


class KernelBasis(_PointBasis, ScimbaPytree):
    """Basis of translated kernels ``phi_i(x) = k(T(x), T(y_i))``.

    Args:
        dim: Input spatial dimension.
        output_dim: Number of output components of each basis function.
        kernel_function: The kernel ``k(x, y, i)``.
        centers: Centers ``y_i``, shape ``(nb_centers, dim)``.
        learnable_center_bool: Whether ``centers`` are trainable.
        learnable_kernel_bool: If False, the kernel is frozen whole, even with
            ``learnable_sigma=True``.
        mapping: Coordinate mapping applied before evaluating the kernel.
        basis_type: ``"vec"``, ``"field"`` or ``"scalar"``.
    """

    def __init__(
        self,
        dim: int,
        output_dim: int,
        kernel_function: KernelFunction | Callable,
        centers: scimba.xp.ndarray,
        learnable_center_bool: bool = False,
        learnable_kernel_bool: bool = False,
        mapping: Mapping = None,
        basis_type: str = "vec",
    ):
        self.dim = dim
        self.output_dim = output_dim
        self.kernel_function = kernel_function
        # Always an array: the flag declares the role, not the placement.
        self.centers = scimba.xp.asarray(centers)
        self.nb_centers = int(centers.shape[0])
        self.learnable_center_bool = learnable_center_bool
        self.learnable_kernel_bool = learnable_kernel_bool
        trainable(self, learnable_center_bool, field="centers")
        # A barrier: freezes the whole kernel.
        if not learnable_kernel_bool:
            trainable(self.kernel_function, False)
        self.mapping = mapping if mapping is not None else Mapping([Id()])
        self.basis_type = basis_type

    def _value(self, i: int, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The kernel between ``T(x)`` and ``T(y_i)``."""
        phi_xi = self.mapping.local_mapping(self.centers[i])
        return self.kernel_function(self.mapping.local_mapping(x), phi_xi, i)
