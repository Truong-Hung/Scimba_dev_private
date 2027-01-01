"""Batched Physical models and samplers."""

from __future__ import annotations

from typing import Callable, Sequence

import scimba
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.scimba_pytree import ScimbaPytree

NDARRAY_TYPE = scimba.xp.ndarray
KEY_TYPE = scimba.xp.ndarray


class ModelSampler(ScimbaPytree):
    """Random mini-batches of models, sliced from one batch of all of them.

    Args:
        full_batch: The models, or one already batched model.
        nb_models: Number of models in a batched ``full_batch`` (required then).

    Raises:
        ValueError: If ``nb_models`` is missing for a batched model, or the
            sequence is empty.
        TypeError: If ``full_batch`` is neither a model nor a sequence of models.
    """

    def __init__(
        self,
        full_batch: Sequence[AbstractPhysicalModel] | AbstractPhysicalModel,
        nb_models: int | None = None,
    ):
        if isinstance(full_batch, AbstractPhysicalModel):
            # assume full_batch is batched
            if not isinstance(nb_models, int):
                raise ValueError(
                    "The number of models should be provided when passing \
                    batched AbstractPhysicalModel as input."
                )
            self.nb_models = nb_models
            self.batched_models = full_batch
        elif isinstance(full_batch, Sequence) and all(
            isinstance(pde, AbstractPhysicalModel) for pde in full_batch
        ):
            if len(full_batch) == 0:
                raise ValueError(
                    "Cannot create batch of models from an empty sequence of models"
                )
            self.batched_models = (full_batch[0].__class__).create_batch(full_batch)
            self.nb_models = len(full_batch)
        else:
            raise TypeError(
                "The input must be either a batched AbstractPhysicalModel \
                or a Sequence of AbstractPhysicalModels."
            )

    def _check_batch_size_argument(self, batch_size: int) -> bool:
        """Check argument."""
        if (batch_size < 0) or (batch_size > self.nb_models):
            raise ValueError(
                "second argument to sample method must be non-negative"
                " and not greater than the total number of models."
            )

        return True

    def sample(
        self, key: KEY_TYPE, batch_size: int
    ) -> tuple[KEY_TYPE, AbstractPhysicalModel, NDARRAY_TYPE]:
        """Sampling function.

        Args:
            key: a PRNG state.
            batch_size: Number of models to sample.

        Returns:
            A PRNG state, batch of sampled models and the indices of the samples.
        """
        self._check_batch_size_argument(batch_size)
        key, subkey = scimba.random.split(key)
        idx = scimba.random.choice(
            subkey, self.nb_models, shape=(batch_size,), replace=False
        )
        mini_batch = scimba.tree_util.tree_map(lambda x: x[idx], self.batched_models)
        return key, mini_batch, idx

    def build_sample_func(
        self, batch_size: int
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, AbstractPhysicalModel, NDARRAY_TYPE]]:
        """Construct a sampling function with fixed batch size.

        Args:
            batch_size: Number of models to sample.

        Returns:
            A sampling function.
        """
        self._check_batch_size_argument(batch_size)

        def sample_func(
            key: KEY_TYPE,
        ) -> tuple[KEY_TYPE, AbstractPhysicalModel, NDARRAY_TYPE]:
            key, subkey = scimba.random.split(key)
            idx = scimba.random.choice(
                subkey, self.nb_models, shape=(batch_size,), replace=False
            )
            mini_batch = scimba.tree_util.tree_map(
                lambda x: x[idx], self.batched_models
            )
            return key, mini_batch, idx

        return sample_func
