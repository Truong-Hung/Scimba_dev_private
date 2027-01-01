"""A uniform time sampler for Monte Carlo methods."""

from typing import Any, Callable, Sequence

from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    KEY_TYPE,
    NDARRAY_TYPE,
    BoxSampler,
    SamplerEquality,
)

TIME_TYPE = int | float


def _is_time_type(arg: Any) -> bool:
    return isinstance(arg, int) or isinstance(arg, float)


class UniformTimeSampler(SamplerEquality):
    """A class used to sample uniformly distributed time points within a given bound.

    Args:
        bounds: A tuple representing the lower and upper bounds for sampling.

    Raises:
        TypeError: If time interval is not a Sequence of two int or float.
        ValueError: If lower bound is greater than upper bound.
    """

    def __init__(self, bounds: tuple[float, float]):
        if not (
            isinstance(bounds, Sequence)
            and (len(bounds) == 2)
            and all(_is_time_type(b) for b in bounds)
        ):
            raise TypeError("time interval must be a Sequence of two int or float")

        self.bounds = (
            float(bounds[0]),
            float(bounds[1]),
        )  #: A tuple representing the lower and upper bounds for sampling.

        if self.bounds[0] > self.bounds[1]:
            raise ValueError(
                "can not create a time sampler for empty time interval [%f, %f]"
                % (self.bounds[0], self.bounds[1])
            )

        self.base_sampler = BoxSampler([self.bounds])

    def sample(self, key: KEY_TYPE, n: int) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
        """Generate a sample of random numbers within the specified bounds.

        Args:
            key: a PRNG state.
            n: The number of samples to generate.

        Returns:
            A PRNG state and an array of sampled points of shape (n, 1).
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
