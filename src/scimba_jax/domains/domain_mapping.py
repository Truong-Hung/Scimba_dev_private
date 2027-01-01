"""A module for mapping between domains."""

from __future__ import annotations

from typing import Callable

import scimba
import scimba_jax
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE


class DomainMapping:
    """A class to represent a mapping between two domains.

    Args:
        from_dim: The dimension of the input space.
        to_dim: The dimension of the output space.
        map: The mapping function.
        jac: The Jacobian of the mapping (optional, default=None).
        inv: The inverse of the mapping (optional, default=None).
        jac_inv: The Jacobian of the inverse of the mapping
            (optional, default=None).
    """

    def __init__(
        self,
        from_dim: int,
        to_dim: int,
        map: Callable,
        jac: Callable | None = None,
        inv: Callable | None = None,
        jac_inv: Callable | None = None,
    ):
        self.from_dim = from_dim
        self.to_dim = to_dim
        self.is_invertible = inv is not None

        self.map = map
        self.jac = jac
        self.inv = inv
        self.jac_inv = jac_inv

    def _jacobian(self) -> Callable:
        """The pointwise Jacobian: ``jac``, or ``jacfwd`` of ``map``."""
        return self.jac if self.jac is not None else scimba.jacfwd(self.map)

    def _inverse(self) -> Callable:
        """The pointwise inverse, or a function raising if there is none."""
        return self.inv if self.inv is not None else self._dummy_error

    def _jacobian_inverse(self) -> Callable:
        """The pointwise Jacobian of the inverse: ``jac_inv``, or ``jacfwd``."""
        if self.inv is None:
            return self._dummy_error
        return self.jac_inv if self.jac_inv is not None else scimba.jacfwd(self.inv)

    def evaluate(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Batched evaluate.

        Args:
            *args: Input arrays.

        Returns:
            Output array.
        """
        return scimba.vmap(self.map)(*args)

    def evaluate_pointwise(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Pointwise evaluate.

        Args:
            *args: Input arrays.

        Returns:
            Output array.
        """
        return self.map(*args)

    def evaluate_jacobian(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Batched jacobian.

        Args:
            *args: Input arrays.

        Returns:
            Jacobian at input.
        """
        return scimba.vmap(self._jacobian())(*args)

    def evaluate_jacobian_pointwise(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Pointwise jacobian.

        Args:
            *args: Input arrays.

        Returns:
            Jacobian at input.
        """
        return self._jacobian()(*args)

    def evaluate_inverse(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Batched inverse.

        Args:
            *args: Input arrays.

        Returns:
            Inverse at input.
        """
        if self.inv is None:
            self._dummy_error()
        return scimba.vmap(self.inv)(*args)

    def evaluate_inverse_pointwise(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Pointwise inverse.

        Args:
            *args: Input arrays.

        Returns:
            Inverse at input.
        """
        return self._inverse()(*args)

    def evaluate_jacobian_inverse(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Batched jacobian of inverse.

        Args:
            *args: Input arrays.

        Returns:
            jacobian of inverse at input.
        """
        if self.inv is None:
            self._dummy_error()
        return scimba.vmap(self._jacobian_inverse())(*args)

    def evaluate_jacobian_inverse_pointwise(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Pointwise jacobian of inverse.

        Args:
            *args: Input arrays.

        Returns:
            jacobian of inverse at input.
        """
        return self._jacobian_inverse()(*args)

    def __call__(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Batched evaluation."""
        return self.evaluate(*args)

    @staticmethod
    def _dummy_error(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Raise: the mapping has no inverse."""
        raise ValueError("The mapping is not invertible")

    @staticmethod
    def compose(map1: DomainMapping, map2: DomainMapping) -> DomainMapping:
        """Compose two mappings.

        Args:
            map1: first mapping.
            map2: second mapping.

        Returns:
            the mapping x -> map2(map1(x)).

        Raises:
            ValueError: input and output dimes of mapping do not match.
        """
        if not map1.to_dim == map2.from_dim:
            raise ValueError(
                f"map1.to_dim = {map1.to_dim} != ({map2.from_dim}) = map2.from_dim"
            )

        def map(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return map2.map(map1.map(*args))

        def jac(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return map2.jac(map1.map(*args)) @ map1.jac(*args)

        def inv(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return map1.inv(map2.inv(*args))

        def jac_inv(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return map1.jac_inv(map2.inv(*args)) @ map2.jac_inv(*args)

        def both(name: str, func: Callable) -> Callable | None:
            has = getattr(map1, name) is not None and getattr(map2, name) is not None
            return func if has else None

        return DomainMapping(
            map1.from_dim,
            map2.to_dim,
            map,
            both("jac", jac),
            both("inv", inv),
            both("jac_inv", jac_inv),
        )

    @staticmethod
    def invert(map: DomainMapping) -> DomainMapping:
        """Invert a mapping.

        Args:
            map: the mapping to invert.

        Returns:
            the mapping x -> y | map(y) = x.

        Raises:
            ValueError: input mapping is not invertible.
        """
        if not map.is_invertible:
            raise ValueError("Trying to invert a not invertible mapping")
        return DomainMapping(
            map.to_dim, map.from_dim, map.inv, map.jac_inv, map.map, map.jac
        )

    @staticmethod
    def affine(
        matrix: NDARRAY_TYPE,
        shift: NDARRAY_TYPE | float = 0.0,
        inverse: NDARRAY_TYPE | None = None,
    ) -> DomainMapping:
        """The affine mapping ``x -> matrix @ x + shift``.

        Args:
            matrix: ``(to_dim, from_dim)``.
            shift: ``(to_dim,)`` or a scalar.
            inverse: The inverse of ``matrix`` (square only); None for a
                mapping without inverse.

        Returns:
            The mapping, invertible when ``inverse`` is given.
        """
        to_dim, from_dim = matrix.shape

        def map(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return matrix @ x + shift

        def jac(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return matrix

        if inverse is None:
            return DomainMapping(from_dim, to_dim, map, jac)

        def inv(y: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return inverse @ (y - shift)

        def jac_inv(y: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return inverse

        return DomainMapping(from_dim, to_dim, map, jac, inv, jac_inv)

    @staticmethod
    def identity(dim: int) -> DomainMapping:
        """The identity mapping.

        Args:
            dim: the dimension of the ambient space.

        Returns:
            the mapping x -> x.
        """
        eye = scimba.xp.eye(dim, dtype=scimba_jax.get_default_dtype())
        return DomainMapping(
            dim, dim, lambda x: x, lambda x: eye, lambda x: x, lambda x: eye
        )

    @staticmethod
    def minus_identity(dim: int) -> DomainMapping:
        """The minus identity mapping.

        Args:
            dim: the dimension of the ambient space.

        Returns:
            the mapping x -> -x.
        """
        minus = -scimba.xp.eye(dim, dtype=scimba_jax.get_default_dtype())
        return DomainMapping(
            dim, dim, lambda x: -x, lambda x: minus, lambda x: -x, lambda x: minus
        )

    @staticmethod
    def circle(center: NDARRAY_TYPE, radius: float) -> DomainMapping:
        """The circle mapping.

        Args:
            center: the center of the target circle.
            radius: the radius of the target circle.

        Returns:
            the mapping x -> center + radius * (cos(x), sin(x)).

        Raises:
            ValueError: incorrect shapes.
        """
        center = center.flatten()
        if not center.shape == (2,):
            raise ValueError(f"center.shape = {center.shape} != (2,)")

        def map(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return (
                center
                + scimba.xp.concatenate([scimba.xp.cos(x), scimba.xp.sin(x)], axis=-1)
                * radius
            )

        def jac(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return (
                scimba.xp.concatenate([-scimba.xp.sin(x), scimba.xp.cos(x)], axis=-1)
                * radius
            )[:, None]

        return DomainMapping(1, 2, map, jac)

    @staticmethod
    def sphere(center: NDARRAY_TYPE, radius: float) -> DomainMapping:
        """The 3d sphere mapping.

        Args:
            center: the center of the target sphere.
            radius: the radius of the target sphere.

        Returns:
            the mapping that maps a box of R^2 to the 3d sphere.

        Raises:
            ValueError: incorrect shapes.
        """
        center = center.flatten()
        if not center.shape == (3,):
            raise ValueError(f"center.shape = {center.shape} != (3,)")

        def map(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            s0, c0 = scimba.xp.sin(x[0:1]), scimba.xp.cos(x[0:1])
            s1, c1 = scimba.xp.sin(x[1:2]), scimba.xp.cos(x[1:2])
            return (
                center + scimba.xp.concatenate([c0, s0 * c1, s0 * s1], axis=-1) * radius
            )

        def jac(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            s0, c0 = scimba.xp.sin(x[0:1]), scimba.xp.cos(x[0:1])
            s1, c1 = scimba.xp.sin(x[1:2]), scimba.xp.cos(x[1:2])
            dt1 = scimba.xp.concatenate([-s0, c0 * c1, c0 * s1], axis=-1)
            dt2 = scimba.xp.concatenate(
                [scimba.xp.zeros_like(s0), -s0 * s1, s0 * c1], axis=-1
            )
            return radius * scimba.xp.stack([dt1, dt2], axis=-1)

        return DomainMapping(2, 3, map, jac)

    @staticmethod
    def n_sphere(center: NDARRAY_TYPE, radius: float) -> DomainMapping:
        """The nd sphere mapping.

        Args:
            center: the center of the target sphere.
            radius: the radius of the target sphere.

        Returns:
            the mapping that maps a box of R^(n-1) to the nd sphere.

        Raises:
            ValueError: incorrect shapes.
        """
        if not center.ndim == 1:
            raise ValueError(f"center must be a point (got {center})")
        if not center.shape[0] >= 2:
            raise ValueError(f"center.shape[0] must be >=2 (got {center.shape[0]})")

        def map(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return (
                center
                + scimba.xp.concatenate(
                    [
                        scimba.xp.prod(scimba.xp.sin(x[:i]), keepdims=True)
                        * scimba.xp.cos(x[i : i + 1])
                        for i in range(0, x.shape[0])
                    ]
                    + [scimba.xp.prod(scimba.xp.sin(x), keepdims=True)],
                    axis=-1,
                )
                * radius
            )

        dim = center.shape[0]
        return DomainMapping(dim - 1, dim, map)

    @staticmethod
    def segment(pt1: NDARRAY_TYPE, pt2: NDARRAY_TYPE) -> DomainMapping:
        """The segment mapping.

        Args:
            pt1: one bound of the target segment.
            pt2: the other bound of the target segment.

        Returns:
            the mapping that maps a segment of R to a segment of R^n.

        Raises:
            ValueError: incorrect shapes.
        """
        to_dim = pt1.shape[0]
        if not (pt1.shape == pt2.shape == (to_dim,)):
            raise ValueError(
                f"pt1.shape = {pt1.shape} != pt2.shape = {pt2.shape} != ({to_dim},)"
            )

        def map(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return pt1 + x[0:1] * (pt2 - pt1)

        def jac(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return (pt2 - pt1)[:, None]

        def inv(y: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return (scimba.xp.linalg.norm(y - pt1) / scimba.xp.linalg.norm(pt2 - pt1))[
                None
            ]

        return DomainMapping(1, to_dim, map, jac, inv, None)

    @staticmethod
    def rectangle(
        origin: NDARRAY_TYPE, x_dir: NDARRAY_TYPE, y_dir: NDARRAY_TYPE
    ) -> DomainMapping:
        """The rectangle mapping.

        Args:
            origin: a vertex of the rectangle in R^n.
            x_dir: one edge of the rectangle.
            y_dir: another edge of the rectangle orthogonal to x_dir.

        Returns:
            the mapping that maps a rectangle of R^2 to a rectangle of R^n.

        Raises:
            ValueError: incorrect shapes, or vectors of basis are not orthogonal.
        """
        to_dim = origin.shape[0]
        if not (origin.shape == x_dir.shape == y_dir.shape == (to_dim,)):
            raise ValueError(
                f"origin.shape = {origin.shape} != x_dir.shape = {x_dir.shape} != "
                + f"y_dir.shape = {y_dir.shape} != ({to_dim},)"
            )
        if not scimba.xp.allclose(scimba.xp.dot(x_dir, y_dir), 0):
            raise ValueError("x_dir and y_dir must be orthogonal")
        return DomainMapping.affine(scimba.xp.stack([x_dir, y_dir], axis=-1), origin)

    @staticmethod
    def hypersquare(origin: NDARRAY_TYPE, basis: NDARRAY_TYPE) -> DomainMapping:
        """The hypersquare mapping.

        Args:
            origin: a point in R^n.
            basis: n-1 orthogonal vectors spanning a vector space of dim n-1.

        Returns:
            the mapping that maps a box of R^(n-1) to a rectangle of R^n.

        Raises:
            ValueError: incorrect shapes, or vectors of basis are not orthogonal.
        """
        to_dim = origin.shape[0]
        required_shape = (to_dim - 1,) + origin.shape
        if not (basis.shape == required_shape):
            raise ValueError(
                f"basis must have shape {required_shape}, got {basis.shape}"
            )
        M_T_M = basis.T @ basis
        if not scimba.xp.allclose(M_T_M, scimba.xp.diag(scimba.xp.diag(M_T_M))):
            raise ValueError("basis must be a family of orthogonal vectors")
        return DomainMapping.affine(basis.T, origin)

    @staticmethod
    def _rotation(matrix: NDARRAY_TYPE, center: NDARRAY_TYPE) -> DomainMapping:
        """The rotation ``x -> R (x - c) + c``, inverted by ``R^T``."""
        return DomainMapping.affine(matrix, center - matrix @ center, matrix.T)

    @staticmethod
    def rot_2d(
        angle: float, center: NDARRAY_TYPE = scimba.xp.zeros(2)
    ) -> DomainMapping:
        """Rotation in 2d plane around a point.

        Args:
            angle: the angle of the rotation.
            center: the center of the rotation.

        Returns:
            the 2d rotation around center of angle angle.
        """
        c, s = scimba.xp.cos(angle), scimba.xp.sin(angle)
        return DomainMapping._rotation(scimba.xp.array([[c, -s], [s, c]]), center)

    @staticmethod
    def rot_3d(
        axis: NDARRAY_TYPE, angle: float, center: NDARRAY_TYPE = scimba.xp.zeros(3)
    ) -> DomainMapping:
        """Rotation in 3d plane around a line.

        Args:
            axis: the axis.
            angle: the angle of the rotation.
            center: an invarient point.

        Returns:
            the 3d rotation around axis.
        """
        axis = axis / scimba.xp.linalg.norm(axis)
        Q = scimba.xp.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        P = scimba.xp.outer(axis, axis)
        rot_mat = (
            P + scimba.xp.cos(angle) * (scimba.xp.eye(3) - P) + scimba.xp.sin(angle) * Q
        )
        return DomainMapping._rotation(rot_mat, center)
