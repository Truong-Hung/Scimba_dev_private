"""A module for Matrix Free Natural Gradient support."""

from __future__ import annotations

import copy
from typing import Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    SAMPLE_TYPE,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import (
    Evaluator,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    COMBINE_FUNCTION_TYPE,
    PARTITION_FUNCTION_TYPE,
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import ProjectorLosses
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    ENGOptimizer,
    scaled_system,
)
from scimba_jax.utils.conjugate_gradient import conjugate_gradient
from scimba_jax.utils.scimba_pytree import dynamic

NDARRAY_TYPE = scimba.xp.ndarray
G_PRODUCT_FUNC_TYPE = Callable[[NDARRAY_TYPE], NDARRAY_TYPE]


class AbstractMatrixFreeENGOptimizer(ENGOptimizer):
    """ENG whose Gram ``A^T A + eps I`` is applied without being assembled.

    ``A`` is the Jacobian of the scaled residual ``b(theta)`` of
    ``scaled_system``: the product is a ``jvp`` and its transpose.
    """

    #: The matrix-free solve works on the (P, P) side, with its own CG.
    _DEFAULT_GRAM_SIDE = "params"

    def build_g_vector_product_m_func(
        self, gram_matrix: NDARRAY_TYPE
    ) -> G_PRODUCT_FUNC_TYPE:
        """The product with an assembled Gram matrix (a reference, for tests).

        Args:
            gram_matrix: the current Gram matrix.

        Returns:
            ``v -> gram_matrix @ v``, for a vector or a matrix ``v``.
        """
        return lambda v: gram_matrix @ v

    build_g_matrix_product_m_func = build_g_vector_product_m_func

    def build_g_matrix_product_func(
        self, g_vector_product_func: G_PRODUCT_FUNC_TYPE
    ) -> G_PRODUCT_FUNC_TYPE:
        """Build a matrix-matrix prod. func. from a matrix-vector prod. func.

        Args:
            g_vector_product_func: the matrix-vector product function.

        Returns:
            the matrix-matrix product function, column by column.
        """
        return scimba.vmap(g_vector_product_func, in_axes=1, out_axes=1)

    def build_g_vector_product_mf_func(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> G_PRODUCT_FUNC_TYPE:
        """The Gram-vector product ``v -> A^T (A v) + eps v``, matrix-free.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.

        Returns:
            the product, on vectors of the active parameters.
        """
        active, frozen = self.partition(space)
        theta, unravel = scimba.ravel(active)

        def scaled_residuals(params: NDARRAY_TYPE) -> NDARRAY_TYPE:
            rebuilt = self.combine(unravel(params), frozen)
            return scaled_system(self, rebuilt, sample_dict, with_jac=False)[1]

        _, jvp = scimba.linearize(scaled_residuals, theta)
        vjp = scimba.linear_transpose(jvp, theta)

        def g_vector_product_mf(v: NDARRAY_TYPE) -> NDARRAY_TYPE:
            return vjp(jvp(v))[0] + self.matrix_regularization * v

        return g_vector_product_mf


class MatrixFreeENGOptimizer(AbstractMatrixFreeENGOptimizer):
    """Matrix-free ENG: the natural direction solved by conjugate gradient.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        matrix_free (bool): apply the Gram matrix-free (default) or assembled.
        debug (bool): print the gap between the two products. Defaults to False.
        maxit (int): CG iterations at most. Defaults to 1000.
        rtol (float): CG relative tolerance. Defaults to 1e-10.
    """

    # Python ints at construction, traced after the first step: without the
    # marker the treedef would change there, and the step recompile.
    last_cg_exit = dynamic()
    total_cg_exit = dynamic()

    matrix_free: bool
    debug: bool
    maxit: int
    rtol: float
    last_cg_exit: int
    total_cg_exit: int

    def __init__(
        self,
        space: AbstractApproxSpace,
        losses_function: Callable,
        evaluator: Evaluator,
        losses: ProjectorLosses,
        partition: PARTITION_FUNCTION_TYPE = default_partition,
        combine: COMBINE_FUNCTION_TYPE = default_combine,
        **kwargs,
    ):
        super().__init__(
            space, losses_function, evaluator, losses, partition, combine, **kwargs
        )
        # The analytic gradient of ENG (`grad_from_jactheta`, on by default
        # for MSE losses) goes through `_natural_direction`, which assembles A
        # and the Gram and solves directly: MFENG then never ran its conjugate
        # gradient. The gradient comes from autodiff here.
        self.grad_from_jactheta = False
        self.matrix_free = kwargs.get("matrix_free", True)
        self.debug = kwargs.get("debug", False)
        self.maxit = kwargs.get("maxit", 1000)
        self.rtol = kwargs.get("rtol", 1e-10)
        self.last_cg_exit = -1
        self.total_cg_exit = 0
        # Rémi: this forces to use the update of AbstractPhysicInformedGradientDescent
        # and in turn preconditioned_grad:
        self.grad_from_jactheta = False

        # print("IIIIICCCCCIIIIIII")
        # print("debug: ", self.debug)

    def preconditioned_grad(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, MatrixFreeENGOptimizer]:
        """Applies preconditioning to grad.

        Args:
            space: the current approximation space.
            cur_grad: the loss gradient w.r.t. theta, shape (P,).
            sample_dict: the collocation points.

        Returns:
            The preconditioned gradient and the optimizer.
        """
        product = self.build_g_vector_product_mf_func(space, sample_dict)
        needs_gram = not self.matrix_free or self.debug
        gram = self.gram_matrix_function(space, sample_dict) if needs_gram else None

        if self.debug:
            probe = scimba.random.uniform(scimba.random.key(0), cur_grad.shape)
            gap = scimba.xp.linalg.norm(gram @ probe - product(probe))
            scimba.debug.print(" .... |G v - G_mf v| {}", gap)

        if not self.matrix_free:
            product = self.build_g_vector_product_m_func(gram)

        pginv = None
        if self.block_diagonal_preconditioning:
            # The diagonal blocks alone, never the whole (P, P) Gram.
            inverses = scimba.xp.linalg.inv(
                self.block_diagonal_gram(space, sample_dict)
            )

            def pginv(v: NDARRAY_TYPE) -> NDARRAY_TYPE:
                per_block = v.reshape(inverses.shape[0], -1)
                return scimba.xp.einsum("sab,sb->sa", inverses, per_block).reshape(-1)

        direction, exit_code = conjugate_gradient(
            product, cur_grad, rtol=self.rtol, max_iter=self.maxit, pginv=pginv
        )
        if self.debug:
            scimba.debug.print("cg exit_code: {}/{}", exit_code, self.maxit)

        new_opt = copy.copy(self)
        new_opt.last_cg_exit = exit_code
        new_opt.total_cg_exit = exit_code + self.total_cg_exit
        return direction, new_opt
