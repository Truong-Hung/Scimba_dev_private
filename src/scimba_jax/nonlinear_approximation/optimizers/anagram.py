"""A module defining ANaGRAM optimizer."""

from __future__ import annotations

from typing import Any, Callable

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
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    ProjectorLosses,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractPhysicInformedGradientDescent,
    scaled_system,
)

NDARRAY_TYPE = scimba.xp.ndarray

#: Max predicted error ``eps (s_max / s_cut)^2`` for ``"auto"`` to use the Gram.
GRAM_TOLERANCE = 1e-3


def _static_solver(
    solver: str, threshold: float, relative: bool, dtype: Any, cutoff_rank: Any = None
) -> str | None:
    """Resolve ``"auto"`` when the choice needs no data, else None."""
    if solver != "auto":
        return solver
    if cutoff_rank is not None:
        return "svd"
    if relative:
        eps = float(scimba.xp.finfo(dtype).eps)
        return "gram" if eps / threshold**2 <= GRAM_TOLERANCE else "svd"
    return None


def _gram_route(
    rows: NDARRAY_TYPE,
    residual: NDARRAY_TYPE,
    threshold: float,
    relative: bool,
    cutoff_rank: int | None,
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
    """``A^+ b`` from the eigendecomposition of the smaller Gram."""
    by_params = rows.shape[0] >= rows.shape[1]
    gram = rows.T @ rows if by_params else rows @ rows.T
    eigvals, vecs = scimba.xp.linalg.eigh(gram)
    eigvals, vecs = eigvals[::-1], vecs[:, ::-1]  # descending, as the SVD
    tol = scimba.xp.asarray(threshold, dtype=eigvals.dtype) ** 2
    if relative:
        tol = tol * eigvals[0]
    mask = eigvals >= tol
    if cutoff_rank is not None:
        mask = scimba.xp.arange(eigvals.shape[0]) < cutoff_rank
    inv = scimba.xp.where(mask, 1.0 / scimba.xp.where(mask, eigvals, 1.0), 0.0)
    if by_params:
        direction = vecs @ (inv * (vecs.T @ (rows.T @ residual)))
    else:
        direction = rows.T @ (vecs @ (inv * (vecs.T @ residual)))
    return direction, eigvals[0]


def _svd_route(
    rows: NDARRAY_TYPE,
    residual: NDARRAY_TYPE,
    threshold: float,
    relative: bool,
    cutoff_rank: int | None,
) -> NDARRAY_TYPE:
    """``A^+ b`` from the SVD of ``A``."""
    u, sing, vt = scimba.xp.linalg.svd(rows, full_matrices=False)
    tol = scimba.xp.asarray(threshold, dtype=sing.dtype)
    if relative:
        tol = tol * sing[0]
    mask = sing >= tol
    if cutoff_rank is not None:
        mask = scimba.xp.arange(sing.shape[0]) < cutoff_rank
    inv = scimba.xp.where(mask, 1.0 / scimba.xp.where(mask, sing, 1.0), 0.0)
    return vt.T @ (inv * (u.T @ residual))


def _truncated_pseudo_inverse(
    rows: NDARRAY_TYPE,
    residual: NDARRAY_TYPE,
    threshold: float,
    relative: bool,
    solver: str,
    cutoff_rank: int | None = None,
) -> NDARRAY_TYPE:
    """``A^+ b`` with the singular values of ``A`` below a threshold dropped."""
    resolved = _static_solver(solver, threshold, relative, rows.dtype, cutoff_rank)
    if resolved == "svd":
        return _svd_route(rows, residual, threshold, relative, cutoff_rank)
    direction, largest = _gram_route(rows, residual, threshold, relative, cutoff_rank)
    if resolved == "gram":
        return direction
    accurate = (
        scimba.xp.finfo(rows.dtype).eps * largest / threshold**2 <= GRAM_TOLERANCE
    )
    return scimba.lax.cond(
        accurate,
        lambda: direction,
        lambda: _svd_route(rows, residual, threshold, relative, cutoff_rank),
    )


class ANaGRAMOptimizer(AbstractPhysicInformedGradientDescent):
    """ANaGRAM optimizer.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        svd_threshold (float): the singular value cutoff. Defaults to 1e-4.
        relative_threshold (bool): whether the cutoff is relative to ``s_max``.
            Defaults to False.
        solver (str): ``"auto"`` (default), ``"svd"`` (SVD of the Jacobian) or
            ``"gram"`` (eigendecomposition of the smaller Gram; error
            ``~eps (s_max / s_cut)^2``).

    Note:
        ``svd_threshold`` applies to the Jacobian scaled by ``sqrt(w / N)`` per
        label.
    """

    evaluator: Evaluator
    svd_threshold: float
    relative_threshold: bool
    solver: str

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
            space,
            losses_function,
            evaluator,
            losses,
            partition,
            combine,
            **kwargs,
        )
        self.evaluator = evaluator
        self.svd_threshold = kwargs.get("svd_threshold", 1e-4)
        self.relative_threshold = kwargs.get("relative_threshold", False)
        self.solver = kwargs.get("solver", "auto")
        assert self.solver in ("auto", "svd", "gram"), (
            f"solver must be 'auto', 'svd' or 'gram', got {self.solver!r}"
        )

    def _decomposition(self) -> str:
        """The route of a decomposition that cannot switch at run time."""
        dtype = scimba.xp.zeros(()).dtype
        resolved = _static_solver(
            self.solver, self.svd_threshold, self.relative_threshold, dtype
        )
        return "svd" if resolved is None else resolved

    def preconditioned_grad(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
        **kwargs,
    ) -> tuple[NDARRAY_TYPE, ANaGRAMOptimizer]:
        """Applies preconditioning to grad.

        The direction is ``A^+ b`` (see :meth:`_system`); ``cur_grad`` is unused.

        Args:
            space: the current approximation space.
            cur_grad: the loss gradient w.r.t. theta, shape (P,).
            sample_dict: the collocation points.
            **kwargs: ``cutoff_rank`` (int) keeps that many singular values
                instead of thresholding them.

        Returns:
            The preconditioned gradient and the optimizer.
        """
        rows, residual = self._system(space, sample_dict, with_jac=True)
        return (
            _truncated_pseudo_inverse(
                rows,
                residual,
                self.svd_threshold,
                self.relative_threshold,
                self.solver,
                kwargs.get("cutoff_rank", None),
            ),
            self,
        )

    def _system(
        self,
        model: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        with_jac: bool = True,
        halves: bool = False,
    ) -> Any:
        """The loss-scaled least-squares system ``(A, b)`` (see ``scaled_system``)."""
        return scaled_system(self, model, sample_dict, with_jac=with_jac, halves=halves)

    def _functional_gradient(
        self, model: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> NDARRAY_TYPE:
        """The loss-scaled residual, shape (n_rows,), with pre-computed values."""
        return self._system(model, sample_dict, with_jac=False)[1]
