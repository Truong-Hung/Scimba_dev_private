"""Samplers for data losses."""

from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.integration.monte_carlo_box import (
    _check_n_argument,
)
from scimba_jax.physical_models.abstract_residuals import DataResidual
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray


def get_indexes(key: KEY_TYPE, nb_d: int, n: int) -> tuple[KEY_TYPE, NDARRAY_TYPE]:
    """``n`` random indices in ``[0, nb_d)``, without repetition when ``n <= nb_d``.

    Args:
        key: a scimba.random.key.

        nb_d: the size of the dataset.
        n: the number of points to sample.

    Returns:
        A tuple of (key, indices) where indices is a scimba.xp.ndarray of size n.
    """
    keyperm, key = scimba.random.split(key, 2)
    copies = -(-n // nb_d) if nb_d else 1
    indexes = scimba.random.permutation(keyperm, nb_d * copies)[:n]
    return key, scimba.xp.remainder(indexes, nb_d) if copies > 1 else indexes


class DataSampler(ScimbaPytree):
    """Samples points within tensors (args, vals) where vals = f(*args).

    A pytree: the data are its traced leaves (integration NOTES).

    Args:
        data: a residual with associated data or a tuple of batched tensors
            of the form (*args, values).

    Raises:
        ValueError: empty data or not-compatible dimensions.
    """

    data: tuple[NDARRAY_TYPE, ...]
    nb_d: int

    def __init__(
        self,
        data: DataResidual | tuple[NDARRAY_TYPE, ...],
    ):
        if isinstance(data, DataResidual):
            data = (*data.data_args, *data.data_args_dyn, *data.data_vals)
        # `scimba.xp`, numpy included: the data are traced leaves, not constants.
        self.data = tuple(scimba.xp.asarray(arg) for arg in data)

        if len(self.data) <= 0:
            raise ValueError("can not initialize a DataSampler from empty data")

        self.nb_d = scimba.xp.size(self.data[0], 0)

        if any(not (scimba.xp.size(dat, 0) == self.nb_d) for dat in self.data):
            raise ValueError("all arrays in data must have the same length")

    _check_n_argument = staticmethod(_check_n_argument)

    def sample(
        self, key: KEY_TYPE, n: int
    ) -> tuple[KEY_TYPE, tuple[NDARRAY_TYPE, ...]]:
        """Samples ``n`` data points.

        Args:
            key: a PRNG state.
            n: Number of points to sample.

        Returns:
            A PRNG state and a tuple of sampled (*args, vals).
        """
        return self.build_sample_func(n)(key)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, tuple[NDARRAY_TYPE, ...]]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        _check_n_argument(n)

        def sample_func(key: KEY_TYPE) -> tuple[KEY_TYPE, tuple[NDARRAY_TYPE, ...]]:
            key, indices = get_indexes(key, self.nb_d, n)
            return key, tuple(dat[indices] for dat in self.data)

        return sample_func


class BatchedDataSampler:
    """Samples points within tensors (args, vals) where vals = f(*args).

    Args:
        data: a batched DataResidual.

    Raises:
        ValueError: empty data or not-compatible dimensions.
    """

    nb_d: int
    batchable_args: bool
    static_args: tuple[NDARRAY_TYPE, ...]

    def __init__(
        self,
        data: DataResidual,
    ):
        if (len(data.data_args) + len(data.data_args_dyn)) <= 0 or len(
            data.data_vals
        ) <= 0:
            raise ValueError(
                "can not initialize a BatchedDataSampler from empty data_args"
                + "or data_vals"
            )

        if (
            any(arg.ndim != 2 for arg in data.data_args)
            or any(arg.ndim != 3 for arg in data.data_args_dyn)
            or (data.data_vals[0].ndim != 3)
        ):
            raise ValueError(
                "input data must be a batched DataResidual: data_args must have "
                + "2/3 dims and data_vals 3 dims."
            )

        nb_d_axis_sta = 0
        nb_d_axis_dyn = 1
        if len(data.data_args):
            self.nb_d = scimba.xp.size(data.data_args[0], nb_d_axis_sta)
            self.batchable_args = False
            self.static_args = tuple(scimba.xp.array(sam) for sam in data.data_args)
        else:
            self.nb_d = scimba.xp.size(data.data_args_dyn[0], nb_d_axis_dyn)
            self.batchable_args = True
            self.static_args = tuple()

        if (
            any(
                scimba.xp.size(dat, nb_d_axis_sta) != self.nb_d
                for dat in data.data_args
            )
            or any(
                scimba.xp.size(dat, nb_d_axis_dyn) != self.nb_d
                for dat in data.data_args_dyn
            )
            or (scimba.xp.size(data.data_vals[0], nb_d_axis_dyn) != self.nb_d)
        ):
            raise ValueError("all arrays in data must have the same number of samples")

    _check_n_argument = staticmethod(_check_n_argument)

    def sample(
        self,
        key: KEY_TYPE,
        n: int,
        batched_data: DataResidual,
    ) -> tuple[KEY_TYPE, tuple[NDARRAY_TYPE, ...]]:
        """Samples ``n`` data points of every model of the batch.

        Args:
            key: a PRNG state.
            n: Number of points to sample.
            batched_data: the batched data to sample.

        Returns:
            A PRNG state and a tuple of sampled (*args, vals).
        """
        return self.build_sample_func(n)(key, batched_data)

    def build_sample_func(
        self, n: int
    ) -> Callable[[KEY_TYPE, DataResidual], tuple[KEY_TYPE, tuple[NDARRAY_TYPE, ...]]]:
        """Construct a sampling function with fixed n.

        Args:
            n: Number of points to sample.

        Returns:
            A sampling function.
        """
        _check_n_argument(n)

        def sample_func(
            key: KEY_TYPE, batched_data: DataResidual
        ) -> tuple[KEY_TYPE, tuple[NDARRAY_TYPE, ...]]:
            key, idx = get_indexes(key, self.nb_d, n)
            if self.batchable_args:
                args = tuple(arg[:, idx, ...] for arg in batched_data.data_args_dyn)
            else:
                args = tuple(arg[idx, ...] for arg in self.static_args)
            return key, args + (batched_data.data_vals[0][:, idx, ...],)

        return sample_func
