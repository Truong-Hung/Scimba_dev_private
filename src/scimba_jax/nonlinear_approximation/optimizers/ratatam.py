"""A module defining RATATAM optimizer."""

from __future__ import annotations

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
from scimba_jax.nonlinear_approximation.optimizers.anagram import (
    ANaGRAMOptimizer,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    LOSS_VALUE_TYPE,
    ProjectorLosses,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel

PDE_TYPE = AbstractPhysicalModel

NDARRAY_TYPE = scimba.xp.ndarray


def _parameter_side_svd(
    rows: NDARRAY_TYPE, delta: float, solver: str
) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, Callable]:
    """The parameter side of the SVD of ``M = [A^T, sqrt(delta) I]``."""
    n_rows, n_params = rows.shape
    sdr = scimba.xp.sqrt(scimba.xp.asarray(delta, dtype=rows.dtype))
    if solver == "gram" and delta == 0.0 and n_rows < n_params:
        # A A^T = V diag(S^2) V^T (n_rows, n_rows), and U = A^T V S^-1.
        eigvals, vecs = scimba.xp.linalg.eigh(rows @ rows.T)
        eigvals, vecs = eigvals[::-1], vecs[:, ::-1]
        sing = scimba.xp.sqrt(scimba.xp.maximum(eigvals, 0.0))
        safe = scimba.xp.where(sing > 0.0, sing, 1.0)

        def vt_apply_kernel(b, dtheta):
            return vecs.T @ b

        return (rows.T @ vecs) / safe[None, :], sing, vt_apply_kernel

    if solver == "gram":
        # M M^T = A^T A + delta I, (P, P).
        eigvals, vecs = scimba.xp.linalg.eigh(
            rows.T @ rows + delta * scimba.xp.eye(n_params, dtype=rows.dtype)
        )
        eigvals, vecs = eigvals[::-1], vecs[:, ::-1]
        sing = scimba.xp.sqrt(scimba.xp.maximum(eigvals, 0.0))
        safe = scimba.xp.where(sing > 0.0, sing, 1.0)

        def vt_apply_gram(b, dtheta):
            m_g = rows.T @ b
            if delta > 0.0:
                m_g = m_g + delta * dtheta
            return (vecs.T @ m_g) / safe

        return vecs, sing, vt_apply_gram

    m = rows.T
    if delta > 0.0:
        m = scimba.xp.concatenate(
            [m, sdr * scimba.xp.eye(n_params, dtype=m.dtype)], axis=1
        )
    u, sing, vt = scimba.xp.linalg.svd(m, full_matrices=False)

    def vt_apply_svd(b, dtheta):
        if delta > 0.0:
            b = scimba.xp.concatenate([b, sdr * dtheta])
        return vt @ b

    return u, sing, vt_apply_svd


class RATATAMOptimizer(ANaGRAMOptimizer):
    """Chunked natural-gradient ('RATATAM') optimizer with a proximal anchor.

    One step: SVD on a train half, rank ``k_opt`` from the held-out test-RCE
    curve, then ``divisor`` bands of ``[0, k_opt)`` with a line search each.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        divisor (int): the number of bands. Defaults to 3.
        delta_reg (float): the proximal weight. Defaults to 1e-4.
    """

    divisor: int
    delta_reg: float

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
        self.divisor = int(kwargs.get("divisor", 3))
        self.delta_reg = float(kwargs.get("delta_reg", 1e-4))

    def update(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
    ) -> tuple[LOSS_VALUE_TYPE, AbstractApproxSpace, AbstractOptimizer]:
        """Applies one step of optimization.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.
            batched_pdes: a batch of physical models, defaults to None.

        Returns:
            The new loss, approximation space and optimizer state.

        Raises:
            NotImplementedError: when batched_pdes is not None
        """
        if batched_pdes:
            raise NotImplementedError("Batched PDEs are not supported yet.")

        active_params, frozen_params = self.partition(space)
        theta0, unravel = scimba.ravel(active_params)

        delta = self.delta_reg if self.delta_reg > 0.0 else 0.0

        def residual_halves(flat):
            # One evaluation for both halves.
            unflatten = self.combine(unravel(flat), frozen_params)
            (_, b_train), (_, b_test) = self._system(
                unflatten, sample_dict, with_jac=False, halves=True
            )
            return b_train, b_test

        # --- state at the anchor (theta0) ---
        (a_train, b_train0), (a_test, b_test0) = self._system(
            space, sample_dict, with_jac=True, halves=True
        )
        U, S, vt_apply = _parameter_side_svd(a_train, delta, self._decomposition())
        thr = (
            self.svd_threshold * S[0] if self.relative_threshold else self.svd_threshold
        )
        Ls = scimba.xp.where(
            S > scimba.xp.asarray(thr, dtype=S.dtype), S, scimba.xp.inf
        )
        r = S.shape[0]
        idx = scimba.xp.arange(r)

        coeffs0 = vt_apply(b_train0, scimba.xp.zeros_like(theta0)) / Ls
        ng_c = scimba.xp.cumsum(U * coeffs0[None, :], axis=1)  # (ndof, r)
        # a_test is the test Jacobian at the anchor, frozen for the step
        rce_test = scimba.xp.sqrt(
            scimba.xp.mean((b_test0[:, None] - a_test @ ng_c) ** 2, axis=0)
        )
        k_opt = scimba.xp.nanargmin(rce_test)  # traced, 0-indexed

        # divisor + 1 linearly spaced band edges over [0, k_opt]
        edges = scimba.xp.floor(
            scimba.xp.linspace(0.0, k_opt.astype(theta0.dtype), self.divisor + 1)
        ).astype(scimba.xp.int32)

        # canonical RATATAM line-search grid: 1.0 down to ~1e-25
        steps = 10.0 ** (-(scimba.xp.linspace(0.0, 5.0, 20, dtype=theta0.dtype) ** 2))

        flat = theta0
        b_train_flat = b_train0
        # high-rank first: band b covers modes [edges[b], edges[b+1])
        for b in range(self.divisor - 1, -1, -1):
            kmin = edges[b]
            kmax = edges[b + 1]
            band = (idx >= kmin) & (idx < kmax)
            lam_inv_committed = scimba.xp.where(idx < kmin, 1.0 / Ls, 0.0)

            coeffs = vt_apply(b_train_flat, flat - theta0) / Ls
            trunk_ng = U @ scimba.xp.where(band, coeffs, 0.0)  # (ndof,)

            def loss_at(step, _flat=flat, _trunk=trunk_ng, _lic=lam_inv_committed):
                f = _flat - step * _trunk
                b_tr, b_te = residual_halves(f)
                committed_ng = U @ (_lic * vt_apply(b_tr, f - theta0))
                diff = b_te - a_test @ committed_ng
                return scimba.xp.nan_to_num(
                    scimba.xp.mean(diff**2), nan=scimba.xp.inf
                ), b_tr

            losses, b_trains = scimba.vmap(loss_at)(steps)
            best = scimba.xp.argmin(losses)
            flat = flat - steps[best] * trunk_ng
            # The next band starts from this one's train residual.
            b_train_flat = b_trains[best]

        new_space = self.combine(unravel(flat), frozen_params)
        loss = self.losses_function(new_space, sample_dict)
        return loss, new_space, self


class RATATAMLMOptimizer(ANaGRAMOptimizer):
    """RATATAM with Levenberg-Marquardt adaptive damping.

    Rank ``k_opt`` as in RATATAM, then one damped Gauss-Newton step
    ``U_k (S_k / (S_k**2 + lam) * V_k^T g)``, ``lam`` adapted by Nielsen's rule.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        lm_lambda0 (float): the initial damping; negative (default -1.0) for
            ``1e-3 * S[0]**2``.
        lm_max_trials (int): the maximum accept/reject trials. Defaults to 6.
    """

    lm_lambda: NDARRAY_TYPE
    lm_max_trials: int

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
        self.lm_lambda = scimba.xp.asarray(
            kwargs.get("lm_lambda0", -1.0), dtype=scimba.xp.float64
        )
        self.lm_max_trials = int(kwargs.get("lm_max_trials", 6))

    def update(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
    ) -> tuple[LOSS_VALUE_TYPE, AbstractApproxSpace, AbstractOptimizer]:
        """Applies one step of optimization.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.
            batched_pdes: a batch of physical models, defaults to None.

        Returns:
            The new loss, approximation space and optimizer state.

        Raises:
            NotImplementedError: when batched_pdes is not None
        """
        if batched_pdes:
            raise NotImplementedError("Batched PDEs are not supported yet.")

        active_params, frozen_params = self.partition(space)
        theta0, unravel = scimba.ravel(active_params)

        (a_train, g), (a_test, gt) = self._system(
            space, sample_dict, with_jac=True, halves=True
        )
        U, S, vt_apply = _parameter_side_svd(a_train, 0.0, self._decomposition())
        r = S.shape[0]
        idx = scimba.xp.arange(r)
        Vt_g = vt_apply(g, None)  # (r,)

        # rank selection: argmin of the held-out test-RCE curve (RATATAM)
        thr = (
            self.svd_threshold * S[0] if self.relative_threshold else self.svd_threshold
        )
        Ls = scimba.xp.where(
            S > scimba.xp.asarray(thr, dtype=S.dtype), S, scimba.xp.inf
        )
        ng_c = scimba.xp.cumsum(U * (Vt_g / Ls)[None, :], axis=1)
        rce_test = scimba.xp.sqrt(
            scimba.xp.mean((gt[:, None] - a_test @ ng_c) ** 2, axis=0)
        )
        k_opt = scimba.xp.nanargmin(rce_test)
        kept = idx <= k_opt

        grad_param = a_train.T @ g  # M g = grad of 1/2||g||^2  (ndof,)
        f0 = 0.5 * scimba.xp.sum(g**2)

        def f_at(flat):
            # Both halves from one evaluation, as at the anchor.
            unflatten = self.combine(unravel(flat), frozen_params)
            (_, gg), _ = self._system(
                unflatten, sample_dict, with_jac=False, halves=True
            )
            return 0.5 * scimba.xp.sum(gg**2)

        def delta_of(lam):
            filt = scimba.xp.where(kept, S / (S**2 + lam), 0.0)
            return U @ (filt * Vt_g)

        lam0 = scimba.xp.where(self.lm_lambda < 0, 1e-3 * S[0] ** 2, self.lm_lambda)

        # LM accept/reject loop: grow lam until the step reduces the loss.
        def cond(st):
            _, _, _, accepted, it = st
            return (~accepted) & (it < self.lm_max_trials)

        def body(st):
            lam, nu, theta, accepted, it = st
            d = delta_of(lam)
            actual = f0 - f_at(theta0 - d)
            predicted = 0.5 * scimba.xp.dot(d, lam * d + grad_param) + 1e-30
            rho = actual / predicted
            acc = rho > 0.0
            theta_n = scimba.xp.where(acc, theta0 - d, theta)
            lam_n = scimba.xp.where(
                acc,
                lam * scimba.xp.maximum(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3),
                lam * nu,
            )
            nu_n = scimba.xp.where(acc, 2.0, nu * 2.0)
            return (lam_n, nu_n, theta_n, accepted | acc, it + 1)

        lam, _, theta, _, _ = scimba.lax.while_loop(
            cond,
            body,
            (
                lam0,
                scimba.xp.asarray(2.0),
                theta0,
                scimba.xp.asarray(False),
                scimba.xp.asarray(0),
            ),
        )
        self.lm_lambda = lam
        new_space = self.combine(unravel(theta), frozen_params)
        loss = self.losses_function(new_space, sample_dict)
        return loss, new_space, self
