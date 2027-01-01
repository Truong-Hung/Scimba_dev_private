"""ScimBa mappings."""

import functools
from typing import Any, Callable, Union

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa E501
    InvertibleNet,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class InvertibleFunction(ScimbaPytree):
    """Container for an invertible mapping and its inverse function.

    Allows composing differentiable geometric transformations.

    Attributes:
        f: Forward application of the mapping
        f_inv: Application of the inverse of the mapping

    Args:
        f: the function,
        f_inv: its inverse.
    """

    def __init__(self, f: Callable, f_inv: Callable):
        self.f = f
        self.f_inv = f_inv

    def __call__(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies the forward mapping."""
        return self.f(x)

    def backward(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies the inverse of the mapping.

        Args:
            y: Point(s) in the mapped space, shape (..., dim)

        Returns:
            Point(s) in the reference space, shape (..., dim)
        """
        return self.f_inv(y)


class Mapping(ScimbaPytree):
    """Composition of invertible mappings to transform domains.

    Compiles a list of invertible mappings and applies them in sequence.
    Supports both analytical mappings (InvertibleFunction) and
    dynamic mappings (InvertibleNet).

    Attributes:
        mappings: List of mappings to compose in sequence.
                Each mapping must be InvertibleFunction or InvertibleNet.

    Args:
        mappings: a list of functions.
    """

    def __init__(self, mappings: list[Union[InvertibleFunction, InvertibleNet]]):
        self.mappings = mappings

    def __getitem__(self, index: Any) -> Union[InvertibleFunction, InvertibleNet]:
        """Returns the mapping at the given index."""
        return self.mappings[index]

    def __setitem__(
        self,
        index: Any,
        value: list[Union[InvertibleFunction, InvertibleNet]]
        | Union[InvertibleFunction, InvertibleNet],
    ):
        """Sets the mapping at the given index."""
        self.mappings[index] = value

    def local_mapping(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies the composition of mappings to a batch of points.

        Applies the mappings in sequence: y = f_n(...f_2(f_1(x))...), each
        factor vmapped over the first axis.

        Args:
            x: Points, shape (n, dim)

        Returns:
            Mapped points, shape (n, dim)
        """
        x_mapped = x
        for mapping in self.mappings:
            x_mapped = scimba.vmap(mapping)(x_mapped)
        return x_mapped

    def local_inverse_mapping(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Applies the inverse of the composition to a batch of points.

        Applies the inverses in reverse order: x = f_1^{-1}(...f_n^{-1}(y)...).

        Args:
            y: Points in the mapped space, shape (n, dim)

        Returns:
            Points in the reference space, shape (n, dim)
        """
        y_mapped = y
        for mapping in reversed(self.mappings):
            y_mapped = scimba.vmap(mapping.backward)(y_mapped)
        return y_mapped

    def local_jac(self, x: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Computes the Jacobian of the composition at a batch of points.

        Args:
            x: Points, shape (n, dim)

        Returns:
            Tuple (J, x_mapped) where:
                - J: Jacobians of the composition, shape (n, dim, dim)
                - x_mapped: Mapped points after applying all mappings
        """
        J = scimba.xp.eye(x.shape[-1])
        x_mapped = x
        for mapping in self.mappings:
            # J_mapping = scimba.jacfwd(mapping)(x_mapped)
            J_mapping = scimba.vmap(scimba.jacfwd(mapping))(x_mapped)
            J = J_mapping @ J
            x_mapped = scimba.vmap(mapping)(x_mapped)
        return J, x_mapped

    # Rémi not used anywhere, and not tested, so I comment it
    # def local_inverse_jac(self, y: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    #     """Computes the Jacobian of the inverse of the composition at point y.

    #     Args:
    #         y: Point in the mapped space, shape (..., dim)

    #     Returns:
    #         Tuple (J_inv, y_mapped) where:
    #             - J_inv: Jacobian of the inverse, shape (..., dim, dim)
    #             - y_mapped: Point in the reference space
    #     """
    #     J = scimba.xp.eye(y.shape[-1])
    #     y_mapped = y
    #     for mapping in reversed(self.mappings):
    #         # J_mapping = scimba.jacfwd(mapping.backward)(y_mapped)
    #         J_mapping = scimba.vmap(scimba.jacfwd(mapping.backward))(y_mapped)
    #         J = J_mapping @ J
    #         y_mapped = scimba.vmap(mapping.backward)(y_mapped)
    #     return J, y_mapped

    def local_det_jac(self, x: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Computes the (signed) determinant of the Jacobian at a batch of points.

        Args:
            x: Points, shape (n, dim)

        Returns:
            Tuple (det_J, x_mapped) where:
                - det_J: Determinants of the Jacobian, shape (n,), signed (a
                  volume weight takes its absolute value)
                - x_mapped: Mapped points
        """
        J, y = self.local_jac(x)
        return scimba.xp.linalg.det(J), y

    # Rémi not used anywhere, and not tested, so I comment it
    # def local_det_inverse_jac(
    #     self, y: NDARRAY_TYPE
    # ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    #     """Computes the determinant of the Jacobian of the inverse at point y.

    #     Args:
    #         y: Point in the mapped space, shape (..., dim)

    #     Returns:
    #         Tuple (det_J_inv, x) where:
    #             - det_J_inv: Determinant of the Jacobian of the inverse
    #             - x: Point in the reference space
    #     """
    #     Jinv, x = self.local_inverse_jac(y)
    #     return scimba.xp.linalg.det(Jinv), x

    # Rémi not used anywhere, and not tested, so I comment it
    # def evaluate(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    #     """Evaluates the mapping on a batch of points.

    #     Args:
    #         x: Batch of points, shape (n_points, dim)

    #     Returns:
    #         Mapped points, shape (n_points, dim)
    #     """
    #     map = scimba.vmap(self.local_mapping)
    #     return map(x)

    # Rémi not used anywhere, and not tested, so I comment it
    # def evaluate_inverse(self, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
    #     """Evaluates the inverse of the mapping on a batch of points.

    #     Args:
    #         y: Batch of points in the mapped space, shape (n_points, dim)

    #     Returns:
    #         Points in the reference space, shape (n_points, dim)
    #     """
    #     map = scimba.vmap(self.local_inverse_mapping)
    #     return map(y)

    # Rémi not used anywhere, and not tested, so I comment it
    # def evaluate_jacobian(self, x: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    #     """Evaluates the Jacobian on a batch of points.

    #     Args:
    #         x: Batch of points, shape (n_points, dim)

    #     Returns:
    #         Tuple (J, x_mapped) where:
    #             - J: Jacobians, shape (n_points, dim, dim)
    #             - x_mapped: Mapped points
    #     """
    #     map = scimba.vmap(self.local_jac)
    #     return map(x)

    # Rémi not used anywhere, and not tested, so I comment it
    # def evaluate_inverse_jacobian(
    #     self, y: NDARRAY_TYPE
    # ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    #     """Evaluates the Jacobian of the inverse on a batch of points.

    #     Args:
    #         y: Batch of points in the mapped space, shape (n_points, dim)

    #     Returns:
    #         Tuple (J_inv, x) where:
    #             - J_inv: Jacobians of the inverse, shape (n_points, dim, dim)
    #             - x: Points in the reference space
    #     """
    #     map = scimba.vmap(self.local_inverse_jac)
    #     return map(y)

    # Rémi not used anywhere, and not tested, so I comment it
    # def evaluate_det_jacobian(
    #     self, x: NDARRAY_TYPE
    # ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    #     """Evaluates the determinant of the Jacobian on a batch of points.

    #     Args:
    #         x: Batch of points, shape (n_points, dim)

    #     Returns:
    #         Tuple (det_J, x_mapped) where:
    #             - det_J: Determinants of the Jacobian, shape (n_points,)
    #             - x_mapped: Mapped points
    #     """
    #     map = scimba.vmap(self.local_det_jac)
    #     return map(x)

    # Rémi not used anywhere, and not tested, so I comment it
    # def evaluate_det_inverse_jacobian(
    #     self, y: NDARRAY_TYPE
    # ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    #     """Evaluates the det. of the Jacobian of the inverse on a batch of points.

    #     Args:
    #         y: Batch of points in the mapped space, shape (n_points, dim)

    #     Returns:
    #         Tuple (det_J_inv, x) where:
    #             - det_J_inv: Determinants of the Jacobian of the inverse,
    #                 shape (n_points,)
    #             - x: Points in the reference space
    #     """
    #     map = scimba.vmap(self.local_det_inverse_jac)
    #     return map(y)


def mapped_points(
    mapping: "Mapping", points: NDARRAY_TYPE, inverse: bool = False
) -> NDARRAY_TYPE:
    """``mapping.local_mapping(points)`` in one compiled call, for eager callers.

    Concrete points outside any transformation are padded to a few lengths
    (``utils/padded_batch.py``), and the field maps to a few shapes
    (``padded_fields``): the set-up code maps batches whose length and patch
    change from one patch and one side to the next, and each new pair was a
    new program.

    Args:
        mapping: The :class:`Mapping` to apply.
        points: Reference points, ``(n, dim)`` (physical ones if ``inverse``).
        inverse: Apply ``local_inverse_mapping`` instead.

    Returns:
        Their images, ``(n, dim)``.
    """
    from scimba_jax.mapping.field_mapping import padded_fields
    from scimba_jax.utils.padded_batch import is_concrete, padded_call

    if scimba.xp.ndim(points) == 2 and is_concrete(mapping, points):
        n = int(scimba.xp.shape(points)[0])
        maps = getattr(mapping, "mappings", None)
        if n and not inverse and maps is not None and len(maps) == 1:
            from scimba_jax.mapping.reparametrised import ReparametrisedMapping

            # a reparametrised patch map: its breaks are leaves of one length
            # per patch and level (a program each); its host jets read the
            # base map's padded program instead
            if isinstance(maps[0], ReparametrisedMapping) and callable(
                getattr(maps[0].base, "jets", None)
            ):
                d = int(scimba.xp.shape(points)[1])
                values = scimba.to_numpy(maps[0].jets(points, 0))[(0,) * d]
                return scimba.xp.asarray(values)  # indexed on the host
        if n:
            padded = padded_fields(mapping)
            return padded_call(lambda z: _mapped_points(padded, z, inverse), points)
    return _mapped_points(mapping, points, inverse)


@functools.partial(scimba.jit, static_argnums=2)
def _mapped_points(
    mapping: "Mapping", points: NDARRAY_TYPE, inverse: bool = False
) -> NDARRAY_TYPE:
    """The work of ``mapped_points``, compiled."""
    if inverse:
        return mapping.local_inverse_mapping(points)
    return mapping.local_mapping(points)
