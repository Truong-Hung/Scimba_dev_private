"""Parameter samplers for Monte Carlo simulations."""

from typing import Any, Callable, Sequence, cast

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Circle2D, Square2D

# from scimba_jax.domains.meshless_domain.domains_3d import Cube3D
from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    KEY_TYPE,
    NDARRAY_TYPE,
    BoxSampler,
    CompiledSampler,
    NumpyUniform,
    SamplerEquality,
)

PARAM_TYPE = int | float


def _is_param_type(arg: Any) -> bool:
    return isinstance(arg, int) or isinstance(arg, float)


def _is_param_domain_type(arg: Any) -> bool:
    return isinstance(arg, Sequence) and all(
        isinstance(a, Sequence)
        and (len(a) == 2)
        and _is_param_type(a[0])
        and _is_param_type(a[0])
        for a in arg
    )


def _check_and_cast_argument(bounds: Any) -> tuple[bool, list[tuple[float, float]]]:
    resT = []
    resB = _is_param_domain_type(bounds)
    if resB:
        arg = cast(Sequence, bounds)
        for a in arg:
            resT.append((float(a[0]), float(a[1])))

    return resB, resT


class UniformParametricSampler(SamplerEquality):
    """Sample uniformly from given bounds for each dimension.

    Args:
        bounds: A list of tuples where each tuple contains the lower and upper bounds
            for each dimension.
        numpy: whether to use numpy random engine (for debugging purposes)

    Raises:
        TypeError: If parameters domain is not a list of tuples of two floats.
        ValueError: If any bound has lower value greater than upper value.
    """

    def __init__(self, bounds: list[tuple[float, float]], numpy: bool = False):
        check, nbounds = _check_and_cast_argument(bounds)
        if not check:
            raise TypeError("parameters domain must be a list of tuples of two floats")

        if not all(bound[0] <= bound[1] for bound in nbounds):
            raise ValueError(
                "can not create a parameters sampler for empty parameters domain "
                + str(nbounds)
            )

        self.bounds = nbounds
        self.dim = len(self.bounds)
        self.base_sampler = BoxSampler(
            nbounds
        )  #: Uniform sampler for the domain bounds.

        if numpy:
            self.base_sampler = NumpyUniform(nbounds)

    def sample(self, key: KEY_TYPE, n: int) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
        """Generates samples uniformly within the specified bounds for each dimension.

        Args:
            key: a PRNG state.
            n: The number of samples to generate.

        Returns:
            A PRNG state and an array of sampled points of shape (n, dim).
        """
        return self.base_sampler.sample(key, n)

    def build_sample_func(
        self, n: int
    ) -> Callable[[NDARRAY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        return self.base_sampler.build_sample_func(n)


class UniformVelocitySampler(CompiledSampler):
    """Sample uniformly the velocities in a circle of radius r.

    Args:
        velocity_domain: Velocity domain in which the velocity will be drawn.

    Raises:
        TypeError: If velocity domain is not an object of class Circle2D.
    """

    def __init__(self, velocity_domain: Circle2D):
        if not isinstance(velocity_domain, Circle2D):
            raise TypeError("velocity domain must be an object of class Circle2D")

        self.velocity_domain = (
            velocity_domain  #: Velocity domain in which the velocity will be drawn.
        )
        self.theta_sampler = BoxSampler([(-scimba.xp.pi, scimba.xp.pi)])

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        theta_sample_func = self.theta_sampler.build_sample_func(n)

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
            key, theta = theta_sample_func(key)
            points_on_circle = self.velocity_domain.radius * scimba.xp.concatenate(
                [scimba.xp.cos(theta), scimba.xp.sin(theta)], axis=-1
            )
            return key, points_on_circle

        return sample_func


CUBOID_TYPE = (
    Segment1D | Square2D
    # | Cube3D
)


class UniformVelocitySamplerOnCuboid(SamplerEquality):
    """Sample uniformly the velocities in a cuboid.

    Args:
        velocity_domain: Velocity domain in which the velocity will be drawn.

    Raises:
        TypeError: If velocity domain is not an object of class Segment1D, Square2D
            or Cube3D.
    """

    def __init__(self, velocity_domain: CUBOID_TYPE):
        if not isinstance(velocity_domain, CUBOID_TYPE):
            raise TypeError(
                "velocity domain must be an object of class Segment1D, Square2D or "
                f"Cube3D, got {type(velocity_domain)}"
            )
        self.velocity_domain = velocity_domain
        self.base_sampler = BoxSampler(velocity_domain.bounds)

    def sample(self, key: KEY_TYPE, n: int) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
        """Generates samples uniformly within the specified bounds for each dimension.

        Args:
            key: a PRNG state.
            n: The number of samples to generate.

        Returns:
            A PRNG state and an array of sampled points of shape (n, dim).
        """
        return self.base_sampler.sample(key, n)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        return self.base_sampler.build_sample_func(n)
