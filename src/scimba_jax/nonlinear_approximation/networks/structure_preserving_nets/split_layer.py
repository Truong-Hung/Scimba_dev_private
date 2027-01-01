"""Split layer for invertible networks."""

from __future__ import annotations

from typing import Any

import scimba


class SplittingLayer:
    """A layer that splits a tensor into multiple parts along the last dimension.

    This layer divides the input tensor into 2, 3, or 4 parts. If the size is not
    evenly divisible, the remainder is added to the last part.

    Args:
        size: total dimension of the input data
        conditional_size: dimension of the conditional input data
        num_splits: number of splits (2, 3, or 4)

    Raises:
        ValueError: If num_splits is not 2, 3, or 4.
    """

    def __init__(
        self,
        size: int,
        conditional_size: int,
        num_splits: int = 2,
    ):
        if num_splits not in [2, 3, 4]:
            raise ValueError("num_splits must be 2, 3, or 4")

        self.size = size
        self.conditional_size = conditional_size
        self.num_splits = num_splits

        # Calculate split sizes
        base_size = size // num_splits
        remainder = size % num_splits

        # Distribute sizes: all parts get base_size, last part gets remainder
        split_sizes_list = [base_size] * num_splits
        split_sizes_list[-1] += remainder
        self.split_sizes = tuple(split_sizes_list)

    def __eq__(self, other: Any):
        """Equality comparison for SplittingLayer."""
        if not isinstance(other, SplittingLayer):
            return False
        return (
            self.size == other.size
            and self.conditional_size == other.conditional_size
            and self.num_splits == other.num_splits
        )

    def __hash__(self):
        """Hash function for SplittingLayer."""
        return hash((self.size, self.conditional_size, self.num_splits))

    def split(self, y: scimba.xp.ndarray) -> list[scimba.xp.ndarray]:
        """Splits the input tensor into multiple parts.

        Args:
            y: the input tensor of shape `(size,)`

        Returns:
            A list of tensors split along the last dimension
        """
        indices = []
        acc = 0
        for s in self.split_sizes[:-1]:
            acc += s
            indices.append(acc)
        return scimba.xp.split(y, indices)

    def unsplit(self, inputs: list[scimba.xp.ndarray]) -> scimba.xp.ndarray:
        """Concatenates the split tensors back together.

        Args:
            inputs: a list of tensors to concatenate

        Returns:
            The concatenated tensor of shape `(size,)`
        """
        return scimba.xp.concatenate(inputs, axis=-1)
