"""A basis on a product mesh, built from one basis per factor."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.general_bases import GeneralBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh


class TensorBasis(GeneralBasis):
    """``phi_i(x) psi_j(v)``: the product of a basis in ``x`` and a basis in ``v``.

    For a mesh built by ``tensor_mesh(mesh_a, mesh_b)``, whose cells are the
    products of the factors' cells and whose points are their concatenation.
    The two factor bases live on THEIR OWN meshes and know nothing of the
    product -- so they may differ in kind and order (Lagrange in ``x``, Taylor
    or splines in ``v``). On a product cell ``K = (K_a, K_b)`` and a point
    ``z = (x, v)``, the local shape functions are the ``nb_a * nb_b`` products,
    ``i`` running slowest: ``index = i * nb_b + j``.

    When the product was built with an extra map (``tensor_mesh(...,
    mapping=G)``), its points are ``G`` of the factors' points: the point is
    pulled back by ``G^-1`` before it is split, so each factor still sees its
    own coordinates (and the gradient carries ``G``'s Jacobian).

    The cell index of the product is split as both product kinds flatten it,
    ``K = K_a * n_b + K_b`` (``n_b`` the second factor's cell count: C order
    for a structured product, the pairs' order for an unstructured one), and
    the point by the factors' dimensions.

    Scalar bases only (``out_dim = 1`` on both factors): that is what a
    distribution ``f(x, v)`` is.

    Args:
        basis_a: the basis on the first factor's mesh.
        basis_b: the basis on the second factor's mesh.
        mesh: the product mesh, ``tensor_mesh(basis_a.mesh, basis_b.mesh)``.

    Raises:
        ValueError: if a factor is not scalar, or the product's cell count is
            not the factors' product.
    """

    basis_a: GeneralBasis
    basis_b: GeneralBasis
    #: The product's extra map, or None (see the class docstring).
    pullback: Any

    def __init__(self, basis_a: GeneralBasis, basis_b: GeneralBasis, mesh: Mesh):
        for name, b in (("basis_a", basis_a), ("basis_b", basis_b)):
            if b.out_dim != 1:
                raise ValueError(f"{name} must be scalar (out_dim 1), got {b.out_dim}")
        count = int(np.prod(np.atleast_1d(mesh.n_cells)))
        expected = _cell_count(basis_a.mesh) * _cell_count(basis_b.mesh)
        if count != expected:
            raise ValueError(
                f"the product mesh has {count} cells, the factors give {expected}"
            )
        super().__init__(
            nb_basis=basis_a.nb_basis * basis_b.nb_basis,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
        )
        self.basis_a = basis_a
        self.basis_b = basis_b
        self.pullback = getattr(mesh, "extra_mapping", None)

    # ------------------------------------------------------------------
    # Splitting the product's cell and point into the factors'
    # ------------------------------------------------------------------
    @property
    def _dim_a(self) -> int:
        return int(self.basis_a.mesh.dim)

    def _split_cell(self, i: int) -> tuple[Any, Any]:
        """``K -> (K_a, K_b)``, by the product's own flattening of its cells."""
        n_b = _cell_count(self.basis_b.mesh)
        if n_b == 1:
            # One factor cell (Fourier modes): a Python 0, no traced index.
            # XLA (jax 0.11.2, CPU) miscompiles a traced index into a
            # length-one axis (`i % 1`, `i - i`) under vmap when a sum
            # reduces the result: l2_error 7.99 jitted against 1.4e-4
            # eagerly. Minimal reproduction in the basis NOTES.
            return i, 0
        return i // n_b, i % n_b

    def _split_point(
        self, z: scimba.xp.ndarray
    ) -> tuple[scimba.xp.ndarray, scimba.xp.ndarray]:
        return z[..., : self._dim_a], z[..., self._dim_a :]

    def _factor_point(self, z: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """One physical point of the product, in the factors' coordinates."""
        if self.pullback is None:
            return z
        # A batch of one: a factor map need not be written for a single point.
        return self.pullback.backward(z[scimba.xp.newaxis, :])[0]

    @staticmethod
    def _outer(phi: scimba.xp.ndarray, psi: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``(nb_a, 1) x (nb_b, 1) -> (nb_a * nb_b, 1)``, ``i`` slowest."""
        return (phi[:, 0][:, None] * psi[:, 0][None, :]).reshape(-1, 1)

    # ------------------------------------------------------------------
    # The GeneralBasis contract, as VariablesDG / VariablesFE consume it
    # ------------------------------------------------------------------
    def _local(self, i: int, z: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Shape functions at ONE physical point, ``(nb_basis, 1)``."""
        k_a, k_b = self._split_cell(i)
        x, v = self._split_point(self._factor_point(z))
        phi = self.basis_a(k_a, x[None, :])[0]  # (nb_a, 1)
        psi = self.basis_b(k_b, v[None, :])[0]  # (nb_b, 1)
        return self._outer(phi, psi)

    def __call__(self, i: int, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Shape functions at a batch of points, ``(n_quad, nb_basis, 1)``.

        Args:
            i: the product's cell index.
            inputs: points, ``(n_quad, dim)``.

        Returns:
            The values.
        """
        return scimba.vmap(lambda z: self._local(i, z))(inputs)

    def derivative(self, i: int, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Gradients at a batch of points, ``(n_quad, nb_basis, 1, dim)``.

        Args:
            i: the product's cell index.
            inputs: points, ``(n_quad, dim)``.

        Returns:
            The Jacobians of the shape functions.
        """
        return scimba.vmap(scimba.jacobian(lambda z: self._local(i, z)))(inputs)

    @property
    def local_basis_by_logical(self) -> Callable | None:
        """The product's logical evaluator, when both factors have one.

        What ``VariablesDG.evaluate`` and the assemblers test to hand the
        unit-cell point over, and what ``local_expansion_by_logical_pure``
        calls: ``(y, i, mesh) -> (nb_basis, 1)``. A property, so it is not a
        pytree field.

        Returns:
            The evaluator, or None.
        """
        if (
            getattr(self.basis_a, "local_basis_by_logical", None) is None
            or getattr(self.basis_b, "local_basis_by_logical", None) is None
        ):
            return None
        return self._by_logical

    def _by_logical(
        self, y: scimba.xp.ndarray, i: int, mesh: Mesh | None = None
    ) -> scimba.xp.ndarray:
        """Shape functions at a unit-cell point of the product, ``(nb_basis, 1)``."""
        del mesh
        k_a, k_b = self._split_cell(i)
        y_a, y_b = self._split_point(y)
        phi = self.basis_a.local_basis_by_logical(y_a, k_a, self.basis_a.mesh)
        psi = self.basis_b.local_basis_by_logical(y_b, k_b, self.basis_b.mesh)
        return self._outer(phi, psi)

    @staticmethod
    def _factor_at(basis: GeneralBasis, k: Any, x_hat: scimba.xp.ndarray) -> Callable:
        """One factor as a function of its physical point, near ``x_hat``."""
        if getattr(basis, "local_basis_by_logical", None) is not None:
            return basis.at_unit_cell_point(k, x_hat)
        return lambda x: basis(k, x[scimba.xp.newaxis, :])[0]

    def at_unit_cell_point(
        self,
        i: int,
        x_hat: scimba.xp.ndarray,
        geom: tuple[scimba.xp.ndarray, scimba.xp.ndarray] | None = None,
    ) -> Callable:
        """The basis as a function of the physical point, near a known preimage.

        The product's unit cell is the product of the factors' unit cells and
        its map the product of their maps, so the preimage splits like the
        point and each factor answers on its own (see ``_factor_at``).
        ``geom`` is the product's first-order geometry, which the factors do
        not read: they recompute theirs, which is what ``None`` means for them.

        Args:
            i: the product's cell index.
            x_hat: unit-cell point of the product, ``(dim,)``.
            geom: unused, see above.

        Returns:
            ``z -> (nb_basis, 1)``, for one physical point ``z``.
        """
        del geom
        k_a, k_b = self._split_cell(i)
        x_hat_a, x_hat_b = self._split_point(x_hat)
        f_a = self._factor_at(self.basis_a, k_a, x_hat_a)
        f_b = self._factor_at(self.basis_b, k_b, x_hat_b)

        def of_point(z: scimba.xp.ndarray) -> scimba.xp.ndarray:
            x, v = self._split_point(self._factor_point(z))
            return self._outer(f_a(x), f_b(v))

        return of_point


def _cell_count(mesh: Mesh) -> int:
    """All the cells of a mesh, structured (``prod(n_cells)``) or not."""
    return int(np.prod(np.atleast_1d(mesh.n_cells)))
