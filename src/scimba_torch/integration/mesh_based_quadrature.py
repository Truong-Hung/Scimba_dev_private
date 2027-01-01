"""Implements the rectangle method for cube-like domains."""

from typing import Any

from scimba_torch.domain.mesh_based_domain.cuboid import Cuboid
from scimba_torch.utils.scimba_tensors import LabelTensor


class RectangleMethod:
    """Implements the rectangle method for cube-like domains.

    This sampler manages a primary volumetric sampler.
    At the moment, boundary samplers are not supported.

    Args:
        domain: The volumetric domain to sample.
        **kwargs: Additional configuration options.
    """

    def __init__(self, domain: Cuboid, **kwargs: Any):
        self.domain = domain  #: The volumetric domain to be sampled.

    def get_list_of_labels(self) -> list[int]:
        """Returns the list of labels for the domain.

        Returns:
            the list of labels of the domain.
        """
        labels = [0]
        return labels

    def get_list_of_bc_labels(self) -> list[int]:
        """Returns the list of labels for the boundaries of the domain.

        Returns:
            the list of labels for the boundaries of the domain

        Raises:
            NotImplementedError: Get list of bc labels is not supported
                for the rectangle method.
        """
        raise NotImplementedError(
            "Get list of bc labels is not supported for the rectangle method."
        )

    def sample(self, n: int) -> LabelTensor:
        """Get equidistant points in the domain.

        Args:
            n: The number of points.

        Returns:
            The points.
        """
        points = self.domain.uniform_mesh(n)
        points.x.requires_grad_()
        return points

    def bc_sample(self, n: int) -> LabelTensor:
        """Get equidistant points on the domain boundary.

        Args:
            n: The number of points.

        Returns:
            The points.

        Raises:
            NotImplementedError: Boundary sampling is not supported for the rectangle
                method.
        """
        raise NotImplementedError(
            "Boundary sampling is not supported for the rectangle method."
        )
