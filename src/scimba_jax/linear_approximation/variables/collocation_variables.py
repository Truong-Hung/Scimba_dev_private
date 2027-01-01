"""Variables (degrees of freedom) for kernel-based linear approximation.

``CollocationVariables``: a :class:`KernelBasis`, an optional polynomial
augmentation, the coefficients ``dofsl`` and an optional post-processing.
"""

from itertools import product as iproduct
from typing import Any, Optional

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.variables.postprocessing import (
    GeneralPostProcessing,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def monomials(point: scimba.xp.ndarray, exponents: np.ndarray) -> scimba.xp.ndarray:
    """Every monomial ``prod_d point_d ** e_d``, one per row ``e`` of ``exponents``.

    Powers by repeated products: ``x ** e`` with an array exponent has a NaN
    derivative at ``x = 0`` (``0 * 0 ** -1``).

    Args:
        point: The point, shape ``(dim,)``.
        exponents: Integer exponents, shape ``(n_monomials, dim)``.

    Returns:
        The monomial values, shape ``(n_monomials,)``.
    """
    powers = [scimba.xp.ones_like(point)]
    for _ in range(int(exponents.max())):
        powers.append(powers[-1] * point)
    table = scimba.xp.stack(powers)  # (degree + 1, dim)
    return scimba.xp.prod(table[exponents, np.arange(point.shape[-1])], axis=-1)


class CollocationVariables(ScimbaPytree):
    """Manage the degrees of freedom of a kernel collocation problem.

    Args:
        basis: The kernel basis.
        nb_variables: Number of variables after post-processing.
        post_processing: Optional post-processing applied to the raw output.
        poly_degree: If not None, augment the basis with all monomials up to
            this total degree.

    Raises:
        ValueError: If ``nb_variables`` does not match the output dimension
            of the basis (or of the post-processing, when one is given).
    """

    def __init__(
        self,
        basis: KernelBasis,
        nb_variables: int = 1,
        post_processing: GeneralPostProcessing = None,
        poly_degree: Optional[int] = None,
    ):
        self.basis = basis
        self.variable_type = self.basis.basis_type
        self.use_scan = False

        if post_processing is None:
            if nb_variables != self.basis.output_dim:
                raise ValueError(
                    f"nb_variables ({nb_variables}) must match "
                    f"basis.output_dim ({self.basis.output_dim})"
                )
        else:
            if nb_variables != post_processing.output_dim:
                raise ValueError(
                    f"nb_variables ({nb_variables}) must match "
                    f"post_processing.output_dim ({post_processing.output_dim})"
                )

        self.nb_variables = nb_variables
        self._nb_variables_pre_postprocessing = self.basis.output_dim
        self.post_processing = post_processing

        self.poly_degree = poly_degree
        if poly_degree is not None:
            # numpy: a static table.
            self._poly_exponents = self._generate_monomials(basis.dim, poly_degree)
            self.n_poly = int(self._poly_exponents.shape[0])
        else:
            self._poly_exponents = None
            self.n_poly = 0

        n_dofs = self.basis.nb_centers + self.n_poly
        self.ndof_linear = n_dofs * self._nb_variables_pre_postprocessing
        self.dofsl = scimba.xp.zeros((n_dofs, self._nb_variables_pre_postprocessing))

        flat_params = scimba.tree_util.tree_leaves(self)
        self.ndof = sum(
            scimba.xp.size(p) for p in flat_params if isinstance(p, scimba.xp.ndarray)
        )

    @staticmethod
    def _generate_monomials(dim: int, degree: int) -> np.ndarray:
        """Enumerate monomial exponents in ``R^dim`` up to total ``degree``."""
        exponents = [
            e
            for d in range(degree + 1)
            for e in iproduct(range(degree + 1), repeat=dim)
            if sum(e) == d
        ]
        return np.array(exponents, dtype=np.int32)  # (n_poly, dim)

    @staticmethod
    def _classical_evaluate_vmap_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable pointwise evaluation using ``vmap`` over centers."""
        basis = variables_pytree.basis
        n_centers = basis.nb_centers
        phi_x = basis.mapping.local_mapping(point)  # (dim,)
        # Bases with shared structure evaluate every function at once.
        if hasattr(basis, "all_values"):
            phi_vals = basis.all_values(point)  # (nb_centers,)
        else:
            # Center taken modulo its length: non-kernel bases index by ``i``.
            centers = scimba.xp.asarray(basis.centers)
            n_rows = centers.shape[0]

            def phi_at(i):
                xi = basis.mapping.local_mapping(centers[i % n_rows])
                return basis.kernel_function(phi_x, xi, i)

            phi_vals = scimba.vmap(phi_at)(scimba.xp.arange(n_centers))  # (nb_centers,)

        alpha = dofsl[:n_centers]  # (N, nb_var)
        u = scimba.xp.einsum("iv,i->v", alpha, phi_vals)  # (nb_var,)

        if variables_pytree.n_poly > 0:
            beta = dofsl[n_centers:]  # (Q, nb_var)
            poly_vals = monomials(phi_x, variables_pytree._poly_exponents)  # (Q,)
            u = u + scimba.xp.einsum("jv,j->v", beta, poly_vals)

        return u

    @staticmethod
    def _classical_evaluate_scan_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, point: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Differentiable pointwise evaluation using ``lax.scan`` over centers."""
        basis = variables_pytree.basis
        n_centers = basis.nb_centers
        phi_x = basis.mapping.local_mapping(point)  # (dim,)
        centers = scimba.xp.asarray(basis.centers)
        n_rows = centers.shape[0]

        def body(_, i):
            xi = basis.mapping.local_mapping(centers[i % n_rows])
            return None, basis.kernel_function(phi_x, xi, i)

        _, phi_vals = scimba.lax.scan(
            body, None, scimba.xp.arange(n_centers)
        )  # (nb_centers,)

        alpha = dofsl[:n_centers]  # (N, nb_var)
        u = scimba.xp.einsum("iv,i->v", alpha, phi_vals)  # (nb_var,)

        if variables_pytree.n_poly > 0:
            beta = dofsl[n_centers:]  # (Q, nb_var)
            poly_vals = monomials(phi_x, variables_pytree._poly_exponents)  # (Q,)
            u = u + scimba.xp.einsum("jv,j->v", beta, poly_vals)

        return u

    @staticmethod
    def _evaluate_pure(
        variables_pytree: Any, dofsl: scimba.xp.ndarray, inputs: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        """Dispatch pointwise evaluation to the scan/vmap variant."""
        if variables_pytree.use_scan:
            return variables_pytree._classical_evaluate_scan_pure(
                variables_pytree, dofsl, inputs
            )
        return variables_pytree._classical_evaluate_vmap_pure(
            variables_pytree, dofsl, inputs
        )

    def moment_conditions(self, dofsl: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The polynomial moment conditions ``P^T alpha = 0``.

        Args:
            dofsl: The coefficients, kernel part first.

        Returns:
            ``P^T alpha``, shape ``(n_poly, nb_var)``.
        """
        mapping = self.basis.mapping
        poly_mat = scimba.vmap(
            lambda c: monomials(mapping.local_mapping(c), self._poly_exponents)
        )(self.basis.centers)  # (N, Q)
        return poly_mat.T @ dofsl[: self.basis.nb_centers]

    def evaluate(self, inputs: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Non-differentiable evaluation using the stored ``dofsl``.

        Args:
            inputs: Evaluation point, shape ``(dim,)``.

        Returns:
            The variable value at ``inputs``.
        """
        return self._evaluate_pure(self, self.dofsl, inputs)
