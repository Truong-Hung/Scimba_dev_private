"""Kernel functions ``k(x, y) = phi(dist(x, y))`` for kernel-based approximation.

Every kernel is a :class:`ScimbaPytree`; where offered, ``learnable_sigma``
declares whether ``sigma`` (an array) is trainable.
"""

from abc import abstractmethod
from typing import Sequence

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

# -- Distance functions --------------------------------------------------------


def euclidean_distance(x: scimba.xp.ndarray, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Euclidean distance ``||x - y||_2`` in any dimension.

    Args:
        x: First point, shape ``(dim,)``.
        y: Second point, shape ``(dim,)``.

    Returns:
        The scalar Euclidean distance.
    """
    return scimba.xp.sqrt(scimba.xp.sum((x - y) ** 2))


def squared_euclidean_distance(
    x: scimba.xp.ndarray, y: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Squared Euclidean distance ``||x - y||_2^2``.

    Args:
        x: First point, shape ``(dim,)``.
        y: Second point, shape ``(dim,)``.

    Returns:
        The scalar squared Euclidean distance.
    """
    return scimba.xp.sum((x - y) ** 2)


# -- 1-D radial functions phi(r) -----------------------------------------------


def _gaussian_radial(r2: scimba.xp.ndarray, sigma: float) -> scimba.xp.ndarray:
    """Gaussian radial ``phi(r^2) = exp(-r^2 / (2 sigma^2))`` (takes ``r^2``)."""
    return scimba.xp.exp(-r2 / (2.0 * sigma**2))


def _exponential_radial(r: scimba.xp.ndarray, sigma: float) -> scimba.xp.ndarray:
    """Exponential radial ``phi(r) = exp(-r / sigma)``."""
    return scimba.xp.exp(-r / sigma)


# Matern kernels as functions of d = x - y with exact derivatives at d = 0:
# autodiff through sqrt(|d|^2) gives 0 * inf there, while grad k = c(r) d is
# smooth. Each rule writes that gradient; e^{-a r} gets a tangent that is zero
# at d = 0, which is all a Laplacian needs (it is multiplied by d).


def _safe_norm(d: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``|d|``, with a finite (unused) branch at ``d = 0``."""
    r2 = scimba.xp.sum(d**2)
    return scimba.xp.where(
        r2 > 0.0, scimba.xp.sqrt(scimba.xp.where(r2 > 0.0, r2, 1.0)), 0.0
    )


@scimba.custom_jvp
def _exp_neg_norm(d: scimba.xp.ndarray, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``e^{-a |d|}``."""
    return scimba.xp.exp(-a * _safe_norm(d))


@_exp_neg_norm.defjvp
def _exp_neg_norm_jvp(primals, tangents):
    d, a = primals
    d_dot, a_dot = tangents
    r = _safe_norm(d)
    e = scimba.xp.exp(-a * r)
    d_dot_unit = scimba.xp.where(
        r > 0.0, scimba.xp.dot(d, d_dot) / scimba.xp.where(r > 0.0, r, 1.0), 0.0
    )
    return e, -e * (a * d_dot_unit + r * a_dot)


@scimba.custom_jvp
def _matern32(d: scimba.xp.ndarray, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``(1 + a r) e^{-a r}``, ``r = |d|``."""
    return (1.0 + a * _safe_norm(d)) * _exp_neg_norm(d, a)


@_matern32.defjvp
def _matern32_jvp(primals, tangents):
    d, a = primals
    d_dot, a_dot = tangents
    e = _exp_neg_norm(d, a)
    r2 = scimba.xp.sum(d**2)
    out = (1.0 + a * _safe_norm(d)) * e
    return out, -a * e * (a * scimba.xp.dot(d, d_dot) + r2 * a_dot)


@scimba.custom_jvp
def _matern52(d: scimba.xp.ndarray, a: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``(1 + a r + a^2 r^2 / 3) e^{-a r}``, ``r = |d|``."""
    r = _safe_norm(d)
    return (1.0 + a * r + (a * r) ** 2 / 3.0) * _exp_neg_norm(d, a)


@_matern52.defjvp
def _matern52_jvp(primals, tangents):
    d, a = primals
    d_dot, a_dot = tangents
    f = _matern32(d, a)
    r2 = scimba.xp.sum(d**2)
    out = _matern52(d, a)
    return out, -(a / 3.0) * f * (a * scimba.xp.dot(d, d_dot) + r2 * a_dot)


# -- Abstract base -------------------------------------------------------------


class KernelFunction(ScimbaPytree):
    """Abstract base class for kernel functions.

    Subclasses are auto-registered as JAX pytrees by ScimbaPytree and only
    need to implement :meth:`__call__`.
    """

    @abstractmethod
    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate ``k(x, y)``."""


# -- Kernel subclasses ---------------------------------------------------------


class GaussianKernel(KernelFunction):
    """Gaussian kernel ``k(x, y) = exp(-||x-y||^2 / (2 sigma^2))``.

    Args:
        sigma: Correlation length.
        learnable_sigma: Whether ``sigma`` is trainable.
    """

    def __init__(self, sigma: float = 1.0, learnable_sigma: bool = False):
        self.learnable_sigma = learnable_sigma
        # Always an array: the flag declares the role, not the placement.
        self.sigma = scimba.xp.asarray(sigma)
        trainable(self, learnable_sigma, field="sigma")

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the Gaussian kernel at ``(x, y)``."""
        return _gaussian_radial(squared_euclidean_distance(x, y), self.sigma)


class GaussianKernelLocal(KernelFunction):
    """Gaussian kernel with a per-center correlation length.

    ``k(x, y_i) = exp(-||x-y_i||^2 / (2 sigma_i^2))``, ``sigmas`` trainable.

    Args:
        sigma: Initial (shared) correlation length.
        n_centers: Number of centers (i.e. number of basis functions).
    """

    def __init__(self, sigma: float = 1.0, n_centers: int = 1):
        self.sigmas = scimba.xp.full((n_centers,), sigma)
        trainable(self, True, field="sigmas")
        self.n_centers = n_centers

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the local Gaussian kernel for center ``i``."""
        sigma = self.sigmas[i]
        return _gaussian_radial(squared_euclidean_distance(x, y), sigma)


class ExponentialKernel(KernelFunction):
    """Exponential kernel ``k(x, y) = exp(-||x-y|| / sigma)`` (Matern nu=1/2).

    Not differentiable at ``x = y``.

    Args:
        sigma: Correlation length.
        learnable_sigma: Whether ``sigma`` is trainable.
    """

    def __init__(self, sigma: float = 1.0, learnable_sigma: bool = False):
        self.learnable_sigma = learnable_sigma
        # Always an array: the flag declares the role, not the placement.
        self.sigma = scimba.xp.asarray(sigma)
        trainable(self, learnable_sigma, field="sigma")

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the exponential kernel at ``(x, y)``."""
        return _exponential_radial(euclidean_distance(x, y), self.sigma)


class Matern32Kernel(KernelFunction):
    """Matern-3/2 kernel, twice differentiable (its Laplacian is only continuous).

    ``k(x, y) = (1 + sqrt(3) r/sigma) exp(-sqrt(3) r/sigma)``, ``r = ||x-y||``.

    Args:
        sigma: Correlation length (frozen).
    """

    def __init__(self, sigma: float = 1.0):
        self.sigma = float(sigma)

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the Matern-3/2 kernel at ``(x, y)``."""
        return _matern32(x - y, scimba.xp.sqrt(3.0) / self.sigma)


class Matern52Kernel(KernelFunction):
    """Matern-5/2 kernel, four times differentiable.

    ``k(x, y) = (1 + sqrt(5) r/s + 5 r^2/(3 s^2)) exp(-sqrt(5) r/s)``.

    Args:
        sigma: Correlation length (frozen).
    """

    def __init__(self, sigma: float = 1.0):
        self.sigma = float(sigma)

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the Matern-5/2 kernel at ``(x, y)``."""
        return _matern52(x - y, scimba.xp.sqrt(5.0) / self.sigma)


class FundamentalSolutionKernel(KernelFunction):
    """Free-space Green's function of the Laplacian.

    ``-|x-y|/2`` (1D), ``log(r) / (2 pi)`` (2D), ``-1/(4 pi r)`` (3D), with
    ``r`` floored at ``eps``.

    Args:
        dim: Spatial dimension (1, 2 or 3).
        eps: Regularization radius.
    """

    def __init__(self, dim: int = 1, eps: float = 1e-12):
        self.dim = int(dim)
        self.eps = float(eps)

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the fundamental solution at ``(x, y)``."""
        r = scimba.xp.sqrt(scimba.xp.sum((x - y) ** 2))
        r_safe = scimba.xp.maximum(r, self.eps)
        if self.dim == 1:
            return -0.5 * r_safe
        elif self.dim == 2:
            return (1.0 / (2.0 * scimba.xp.pi)) * scimba.xp.log(r_safe)
        elif self.dim == 3:
            return -1.0 / (4.0 * scimba.xp.pi * r_safe)
        else:
            # Fallback: 1/r behaviour
            return -1.0 / r_safe


class DeepFeatureGaussianKernel(KernelFunction):
    """Gaussian kernel on a learned feature space.

    ``k(x, y) = exp(-sum_j w_j (phi(x)_j - phi(y)_j)^2)`` with
    ``phi(x) = x + MLP(x)`` and ``w = exp(log_weights)``; both trainable.

    Args:
        dim: Input spatial dimension.
        feature_dim: Output dimension of the feature map. Defaults to
            ``dim``.
        sigma: Initial (shared) correlation length used to set
            ``log_weights``.
        hidden_sizes: Hidden layer sizes of the feature-extractor MLP.
        key: Random key for the MLP initialization.
    """

    def __init__(
        self,
        dim: int,
        feature_dim: int | None = None,
        sigma: float = 1.0,
        hidden_sizes: Sequence[int] = (8, 8),
        key: scimba.xp.ndarray = scimba.random.key(0),
    ):
        feature_dim = dim if feature_dim is None else feature_dim
        self.feature_map = MLP(dim, feature_dim, hidden_sizes=hidden_sizes, key=key)
        self.log_weights = scimba.xp.log(1.0 / (2.0 * sigma**2)) * scimba.xp.ones(
            feature_dim
        )
        trainable(self, True, field="log_weights")

    def __call__(
        self, x: scimba.xp.ndarray, y: scimba.xp.ndarray, i: int | None = None
    ) -> scimba.xp.ndarray:
        """Evaluate the deep-feature Gaussian kernel at ``(x, y)``."""
        phi_x = x + self.feature_map(x)
        phi_y = y + self.feature_map(y)
        delta = phi_x - phi_y
        weights = scimba.xp.exp(self.log_weights)
        return scimba.xp.exp(-scimba.xp.sum(weights * delta**2))
