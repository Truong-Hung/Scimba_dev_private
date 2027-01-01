"""A module defining scimba optimizers."""

from __future__ import annotations

import copy
import functools
import warnings
from abc import abstractmethod
from typing import Any, Callable

import numpy as np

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
    LOSS_VALUE_TYPE,
    ProjectorLosses,
    ScimbaMSE,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.format_tensor import _normalize_shape
from scimba_jax.utils.scimba_pytree import ScimbaPytree, StaticRef

PDE_TYPE = AbstractPhysicalModel
NDARRAY_TYPE = scimba.xp.ndarray


def lstsq_qr(A: NDARRAY_TYPE, b: NDARRAY_TYPE) -> NDARRAY_TYPE:  # noqa N803
    """Approximates sol. of Ax=b through QR decomposition.

    Args:
        A: the left member, an (m,m) matrix.
        b: the rightmember, a (m,1) vector.

    Returns:
        an (m,1) vector x s.t. Ax is close to b.
    """
    Q, R = scimba.xp.linalg.qr(A, mode="reduced")
    return scimba.xp.linalg.solve(R, Q.T @ b)


def solve_cholesky(A: NDARRAY_TYPE, b: NDARRAY_TYPE) -> NDARRAY_TYPE:  # noqa N803
    """Solves Ax=b through Cholesky factorization (A symmetric positive definite).

    Args:
        A: the left member, an (m,m) SPD matrix.
        b: the rightmember, a (m,1) vector.

    Returns:
        an (m,1) vector x s.t. Ax is close to b.
    """
    c, low = scimba.scipy.linalg.cho_factor(A, lower=True)
    return scimba.scipy.linalg.cho_solve((c, low), b)


def solve_lu(A: NDARRAY_TYPE, b: NDARRAY_TYPE) -> NDARRAY_TYPE:  # noqa N803
    """Solves Ax=b through LU factorization with partial pivoting.

    Args:
        A: the left member, an (m,m) matrix.
        b: the rightmember, a (m,1) vector.

    Returns:
        an (m,1) vector x s.t. Ax is close to b.
    """
    return scimba.xp.linalg.solve(A, b)


# Registry of dense solvers for the natural-gradient system G x = g.
# New entries (e.g. preconditioned CG) only need the (A, b) -> x signature.
GRAM_SOLVERS: dict[str, Callable] = {
    "cholesky": solve_cholesky,
    "lu": solve_lu,
    "qr": lstsq_qr,
}


@functools.lru_cache(maxsize=128)
def _memoised_grad_loss_function(
    losses_function: Callable,
    partition: PARTITION_FUNCTION_TYPE,
    combine: COMBINE_FUNCTION_TYPE,
) -> Callable:
    """The jitted partial gradient, built once per (losses, partition, combine)."""

    def loss_function(*args):
        return losses_function(*args)["total"]

    return scimba.jit(_make_grad_theta_partial(loss_function, partition, combine))


def _make_grad_theta_partial(
    func: Callable, partition: PARTITION_FUNCTION_TYPE, combine: COMBINE_FUNCTION_TYPE
):
    """Construct the partial grad function of param. func. w.r.t some of the params."""

    def func_combine(active_params, frozen_params, *args):
        return scimba.xp.squeeze(func(combine(active_params, frozen_params), *args))

    grad_func = scimba.grad(func_combine, argnums=0)

    def grad_theta(model, *args):
        active_params, frozen_params = partition(model)
        grad_pytree = grad_func(active_params, frozen_params, *args)
        grad_vec, _ = scimba.ravel(grad_pytree)
        return grad_vec

    return grad_theta


class AbstractOptimizer(ScimbaPytree):
    """Abstract class for generic Scimba optimizers.

    Args:
        space: The approximation space to optimize.
        losses_function: The loss function to minimize.
        partition: The partition function to separate
            active and frozen parameters.
        combine: The function to reconstruct Approx. Space
            from active and frozen parameters.
    """

    losses_function: Callable
    partition: PARTITION_FUNCTION_TYPE
    combine: COMBINE_FUNCTION_TYPE
    grad_loss_function: Callable
    n_theta: int

    def __init__(
        self,
        space: AbstractApproxSpace,
        losses_function: Callable,
        partition: PARTITION_FUNCTION_TYPE,
        combine: COMBINE_FUNCTION_TYPE,
    ):
        # `space` is read here, not stored (see the physics-informed subclass).
        self.losses_function = losses_function
        self.partition = partition
        self.combine = combine
        self.grad_loss_function = self._build_partial_grad_loss_function()

        active_params, _ = self.partition(space)
        theta, _ = scimba.ravel(active_params)
        self.n_theta = scimba.xp.size(theta, 0)

    def _build_partial_grad_loss_function(self):
        return _memoised_grad_loss_function(
            self.losses_function, self.partition, self.combine
        )

    @abstractmethod
    def update(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
    ) -> tuple[LOSS_VALUE_TYPE, AbstractApproxSpace, AbstractOptimizer]:
        """Applies one step of optimization.

        Args:
            space: the current approximation space.
            sample_dict: a dict. of samples.
            batched_pdes: a batch of physical models, defaults to None.

        Returns:
            The new loss dict., the actualized approx. space, the actualized optimizer.
        """


def _without_diagnostics(search: Callable) -> Callable:
    """A line search returning ``(step, loss, space)``, its diagnostics dropped."""

    def plain(*args: Any) -> tuple:
        return search(*args)[:3]

    return plain


def _warm_start_args(eta_start: NDARRAY_TYPE | None) -> tuple:
    """The extra argument of a line search, only when there is one."""
    return () if eta_start is None else (eta_start,)


STATE_TYPE = tuple[
    int,
    NDARRAY_TYPE,
    LOSS_VALUE_TYPE,
    AbstractApproxSpace,
    NDARRAY_TYPE,  # theta := active_params
    Any,  # frozen_params
    SAMPLE_TYPE,
    LOSS_VALUE_TYPE,
    NDARRAY_TYPE,
    NDARRAY_TYPE,
]

STATE_OUT_TYPE = tuple[
    NDARRAY_TYPE,
    LOSS_VALUE_TYPE,
    AbstractApproxSpace,
    NDARRAY_TYPE,  # theta := active_params
    Any,  # frozen_params
    SAMPLE_TYPE,
    NDARRAY_TYPE,
]


class AbstractPhysicInformedGradientDescent(AbstractOptimizer):
    """Abstract class for Scimba optimizers using physical model.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        armijo_c1 (float): the sufficient-decrease constant of the Armijo
            search. Defaults to 0.01.
        linesearch_on_failure (str): when no Armijo trial passes,
            ``"keep_current"`` (default) keeps the current parameters,
            ``"learning_rate"`` takes a fixed step of 0.02. Armijo only.
        linesearch_warm_start (bool): start each Armijo or strong-Wolfe search
            at ``min(linesearch_growth * eta_prev, linesearch_max_step)``
            instead of 1. Defaults to False.
        linesearch_growth (float): the growth factor of the warm start.
            Defaults to 2.
        linesearch_max_step (float): the largest step the warm start may try.
            Defaults to 1.
    """

    linesearch: str
    alpha: float
    learning_rate: float
    beta: float
    nb_max_steps: int
    log_basis: float
    search_interval: tuple[float, float]
    linesearch_keep_current: bool
    wolfe_c1: float
    wolfe_c2: float
    linesearch_on_failure: str
    linesearch_warm_start: bool
    linesearch_growth: float
    linesearch_max_step: float
    # A traced `scimba.xp` scalar with the warm start, None without it.
    linesearch_eta: NDARRAY_TYPE | None

    # `space` and `losses` are templates, kept out of the pytree (`StaticRef`).
    @property
    def space(self) -> AbstractApproxSpace:
        """The space template (structure of the parameters).

        Returns:
            The space.
        """
        return self._space_ref.value

    @space.setter
    def space(self, value: AbstractApproxSpace) -> None:
        self._space_ref = StaticRef(value)

    @property
    def losses(self) -> ProjectorLosses:
        """The losses template.

        Returns:
            The losses.
        """
        return self._losses_ref.value

    @losses.setter
    def losses(self, value: ProjectorLosses) -> None:
        self._losses_ref = StaticRef(value)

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
        super().__init__(space, losses_function, partition, combine)

        # Stored here only: this branch reads a stored space.
        self.space = space
        self.linesearch = kwargs.get("linesearch", "logarithmic_grid")

        self.evaluator = evaluator
        self.losses = losses

        assert self.linesearch in ["logarithmic_grid", "armijo", "strong-wolfe"]

        # parameters for the armijo linesearch
        self.alpha = float(kwargs.get("armijo_c1", 0.01))
        self.learning_rate = 0.02
        # parameters for the logarithmic grid linesearch
        self.beta = 0.5
        self.nb_max_steps = kwargs.get("nb_max_steps", 10)
        self.log_basis = 1.0 / self.beta
        self.search_interval = (0.0, 1.0)
        # Opt-in: changes the trajectory of runs that accepted a rising step.
        self.linesearch_keep_current = kwargs.get("linesearch_keep_current", False)
        # parameters for the strong-Wolfe linesearch
        self.wolfe_c1 = kwargs.get("wolfe_c1", 1e-4)
        self.wolfe_c2 = kwargs.get("wolfe_c2", 0.9)
        # Options from the LC/LCD line searches [Bensaid Poette Turpault 2024].
        on_failure = kwargs.get("linesearch_on_failure")
        assert on_failure is None or self.linesearch == "armijo", (
            "linesearch_on_failure applies to linesearch='armijo' only"
        )
        self.linesearch_on_failure = on_failure or "keep_current"
        assert self.linesearch_on_failure in ("learning_rate", "keep_current")
        self.linesearch_warm_start = bool(kwargs.get("linesearch_warm_start", False))
        self.linesearch_growth = float(kwargs.get("linesearch_growth", 2.0))
        self.linesearch_max_step = float(kwargs.get("linesearch_max_step", 1.0))
        self.linesearch_eta = None
        if self.linesearch_warm_start:
            assert self.linesearch in ("armijo", "strong-wolfe"), (
                "linesearch_warm_start requires linesearch='armijo' or "
                "linesearch='strong-wolfe'"
            )
            assert self.linesearch_growth > 1.0 and self.linesearch_max_step > 0.0
            # Stored at the cap, so that the first search starts at the cap.
            self.linesearch_eta = scimba.xp.asarray(
                self.linesearch_max_step, dtype=scimba.xp.result_type(float)
            )

    # Methods, not closures stored in `__init__` (those compared by identity).

    def linesearch_fn(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        new_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
        eta_start: NDARRAY_TYPE | None = None,
    ) -> tuple[NDARRAY_TYPE, LOSS_VALUE_TYPE, AbstractApproxSpace]:
        """The line search along ``new_grad`` chosen by :attr:`linesearch`.

        Args:
            space: The current approximation space.
            cur_grad: The gradient of the loss at ``space``.
            new_grad: The search direction.
            sample_dict: The collocation points.
            eta_start: The first trial step of the Armijo and strong-Wolfe
                searches (see ``linesearch_warm_start``); None starts at 1.

        Returns:
            ``(step, new_loss, new_space)``.
        """
        if self.linesearch == "logarithmic_grid":
            return self._build_logarithmic_grid_linesearch()(
                space, new_grad, sample_dict
            )
        cur_loss = self.losses_function(space, sample_dict)
        if self.linesearch == "strong-wolfe":
            return self._build_strong_wolfe_linesearch()(
                space, cur_loss, cur_grad, new_grad, sample_dict, eta_start
            )
        return self._build_armijo_linesearch()(
            space, cur_loss, cur_grad, new_grad, sample_dict, eta_start
        )

    def _linesearch_start(self) -> NDARRAY_TYPE | None:
        """The first trial step of this epoch's search."""
        if not self.linesearch_warm_start:
            return None
        assert isinstance(self.linesearch_eta, NDARRAY_TYPE)
        return scimba.xp.minimum(
            self.linesearch_growth * self.linesearch_eta, self.linesearch_max_step
        )

    def _after_linesearch(
        self, eta: NDARRAY_TYPE, eta_start: NDARRAY_TYPE | None
    ) -> AbstractPhysicInformedGradientDescent:
        """Store the accepted step for the next warm start."""
        if not self.linesearch_warm_start:
            return self
        assert isinstance(eta_start, NDARRAY_TYPE)
        assert isinstance(self.linesearch_eta, NDARRAY_TYPE)
        new_opt = copy.copy(self)
        smallest = eta_start * self.beta**self.nb_max_steps
        new_opt.linesearch_eta = scimba.xp.where(eta > 0.0, eta, smallest).astype(
            self.linesearch_eta.dtype
        )
        return new_opt

    def preconditioned_grad(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, AbstractPhysicInformedGradientDescent]:
        """Applies preconditioning to grad.

        Args:
            space: The space to optimize.
            cur_grad: The gradient to precondition.
            sample_dict: The sample dictionary.

        Returns:
            The preconditioned gradient and the optimizer.

        Raises:
            NotImplementedError: method has not been redefined
        """
        raise NotImplementedError(
            "at least one of preconditioned_grad,\
            grad_and_precond_grad methods must be redefined"
        )

    def grad_and_precond_grad(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, AbstractPhysicInformedGradientDescent]:
        """Computes grad and preconditioned grad.

        Note: this method must be redefined in an efficient way.

        Args:
            space: The space to optimize.
            sample_dict: The sample dictionary.

        Returns:
            The grad, the preconditioned gradient and the optimizer.
        """
        # print("HERE")
        cur_grad = self.grad_loss_function(space, sample_dict)
        new_grad, new_opt = self.preconditioned_grad(space, cur_grad, sample_dict)
        return cur_grad, new_grad, new_opt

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

        # cur_grad = self.grad_loss_function(space, sample_dict)
        # new_grad, new_opt = self.preconditioned_grad(space, cur_grad, sample_dict)
        cur_grad, new_grad, new_opt = self.grad_and_precond_grad(space, sample_dict)
        eta_start = new_opt._linesearch_start()
        eta, new_loss, new_space = new_opt.linesearch_fn(
            space, cur_grad, new_grad, sample_dict, *_warm_start_args(eta_start)
        )

        return new_loss, new_space, new_opt._after_linesearch(eta, eta_start)

    def loss_batched_on_theta_fn(
        self, thetas: NDARRAY_TYPE, frozen_params: Any, sample_dict: SAMPLE_TYPE
    ) -> Any:
        """The losses at a batch of flat active parameters.

        Args:
            thetas: ``(n, n_theta)`` flat active parameters.
            frozen_params: The frozen part of the space.
            sample_dict: The collocation points.

        Returns:
            The losses, batched over the first axis of ``thetas``.
        """
        active_params, _ = self.partition(self.space)
        _, unravel = scimba.ravel(active_params)

        def losses(theta: NDARRAY_TYPE) -> Any:
            new_space = self.combine(unravel(theta), frozen_params)
            return self.losses_function(new_space, sample_dict)

        return scimba.vmap(losses)(thetas)

    def _build_eval_losses_on_logarithmic_grid(self) -> Callable:
        # get the logarithmic grid etas
        a, b = self.search_interval
        etas = a + (b - a) * scimba.xp.pow(
            self.log_basis,
            scimba.xp.arange(-self.nb_max_steps + 1, 1, dtype=scimba.xp.int32),
        )
        if self.linesearch_keep_current:
            # eta = 0 (the current point) first, so that a tie keeps it.
            etas = scimba.xp.concatenate([scimba.xp.zeros(1, dtype=etas.dtype), etas])

        def eval_losses_on_logarithmic_grid(
            search_direction: NDARRAY_TYPE,
            theta: NDARRAY_TYPE,
            frozen_params: Any,
            sample_dict: SAMPLE_TYPE,
        ) -> tuple[LOSS_VALUE_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]:
            thetas = theta[None, :] - search_direction * etas[:, None]
            return (
                self.loss_batched_on_theta_fn(thetas, frozen_params, sample_dict),
                thetas,
                etas,
            )

        return eval_losses_on_logarithmic_grid

    def _build_logarithmic_grid_linesearch(self) -> Callable:
        active_params, _ = self.partition(self.space)
        _, unravel = scimba.ravel(active_params)
        eval_losses_on_logarithmic_grid = self._build_eval_losses_on_logarithmic_grid()

        def logarithmic_grid_linesearch(
            space: AbstractApproxSpace,
            search_direction: NDARRAY_TYPE,
            sample_dict: SAMPLE_TYPE,
        ) -> tuple[NDARRAY_TYPE, LOSS_VALUE_TYPE, AbstractApproxSpace]:
            active_params, frozen_params = self.partition(space)
            theta, _ = scimba.ravel(active_params)
            losses, thetas, etas = eval_losses_on_logarithmic_grid(
                search_direction, theta, frozen_params, sample_dict
            )
            # Non-finite trials are never selected (`argmin` returns NaN's index).
            total = losses["total"][:]
            argmin = scimba.xp.argmin(
                scimba.xp.where(scimba.xp.isfinite(total), total, scimba.xp.inf)
            )
            # take, not indexing: a tensor index stays in the torch graph
            new_active_params = unravel(scimba.xp.take(thetas, argmin, axis=0))
            new_space = self.combine(new_active_params, frozen_params)

            new_losses = {
                label: scimba.xp.take(losses[label], argmin, axis=0) for label in losses
            }

            return scimba.xp.take(etas, argmin, axis=0), new_losses, new_space

        return logarithmic_grid_linesearch

    def _build_strong_wolfe_linesearch(self) -> Callable:
        """The strong-Wolfe search (bracketing and bisection zoom), 3-tuple."""
        return _without_diagnostics(
            self._build_strong_wolfe_linesearch_with_diagnostics()
        )

    def _build_strong_wolfe_linesearch_with_diagnostics(self) -> Callable:
        """Same search as ``_build_strong_wolfe_linesearch``, with diagnostics."""
        active_params, _ = self.partition(self.space)
        _, unravel = scimba.ravel(active_params)
        c1 = self.wolfe_c1
        c2 = self.wolfe_c2
        max_iter = self.nb_max_steps

        def strong_wolfe_linesearch_with_diagnostics(
            space: AbstractApproxSpace,
            cur_loss: LOSS_VALUE_TYPE,
            cur_grad: NDARRAY_TYPE,
            search_direction: NDARRAY_TYPE,
            sample_dict: SAMPLE_TYPE,
            eta_start: NDARRAY_TYPE | None = None,
        ) -> tuple[
            NDARRAY_TYPE,
            LOSS_VALUE_TYPE,
            AbstractApproxSpace,
            NDARRAY_TYPE,
            NDARRAY_TYPE,
        ]:
            active_params, frozen_params = self.partition(space)
            theta, _ = scimba.ravel(active_params)

            def phi(alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
                new_active_params = unravel(theta - alpha * search_direction)
                new_space = self.combine(new_active_params, frozen_params)
                return self.losses_function(new_space, sample_dict)["total"]

            phi_vg = scimba.value_and_grad(phi)

            phi0 = cur_loss["total"]
            dphi0 = -scimba.xp.dot(cur_grad, search_direction)

            # trial step alpha = 1, or the warm-start step
            alpha1 = scimba.xp.array(1.0) if eta_start is None else eta_start
            phi1, dphi1 = phi_vg(alpha1)

            armijo1 = phi1 <= phi0 + c1 * alpha1 * dphi0
            curv1 = scimba.xp.abs(dphi1) <= -c2 * dphi0
            # also accepted when Armijo holds and phi' < 0 (minimum beyond the cap)
            accept1 = (armijo1 & curv1) | (armijo1 & (dphi1 < 0.0))

            # zoom bracket (Nocedal-Wright): Armijo failed at 1 -> (0, 1)
            # with phi_lo = phi(0); Armijo holds but phi'(1) >= 0 -> (1, 0).
            lo0 = scimba.xp.where(armijo1, alpha1, 0.0)
            hi0 = scimba.xp.where(armijo1, 0.0, alpha1)
            phi_lo0 = scimba.xp.where(armijo1, phi1, phi0)

            # lowest-loss candidate seen, used as fallback at the cap
            best_alpha0 = scimba.xp.where(phi1 < phi0, alpha1, 0.0)
            best_phi0 = scimba.xp.minimum(phi1, phi0)

            done0 = accept1 | (dphi0 >= 0.0)
            alpha_star0 = scimba.xp.where(accept1, alpha1, 0.0)

            def cond_fun(state):
                i, _, _, _, _, _, done, _ = state
                return scimba.xp.logical_and(~done, i < max_iter)

            def body_fun(state):
                i, lo, hi, phi_lo, best_a, best_p, done, a_star = state
                aj = 0.5 * (lo + hi)
                pj, dpj = phi_vg(aj)

                better = pj < best_p
                best_a = scimba.xp.where(better, aj, best_a)
                best_p = scimba.xp.where(better, pj, best_p)

                armijo_fail = (pj > phi0 + c1 * aj * dphi0) | (pj >= phi_lo)
                curv_ok = scimba.xp.abs(dpj) <= -c2 * dphi0
                new_done = (~armijo_fail) & curv_ok
                a_star = scimba.xp.where(new_done, aj, a_star)

                hi_new = scimba.xp.where(
                    armijo_fail, aj, scimba.xp.where(dpj * (hi - lo) >= 0.0, lo, hi)
                )
                lo_new = scimba.xp.where(armijo_fail, lo, aj)
                phi_lo_new = scimba.xp.where(armijo_fail, phi_lo, pj)

                return (
                    i + 1,
                    lo_new,
                    hi_new,
                    phi_lo_new,
                    best_a,
                    best_p,
                    done | new_done,
                    a_star,
                )

            state0 = (
                scimba.xp.array(1),
                lo0,
                hi0,
                phi_lo0,
                best_alpha0,
                best_phi0,
                done0,
                alpha_star0,
            )
            i_final, _, _, _, best_a, _, done, a_star = scimba.lax.while_loop(
                cond_fun, body_fun, state0
            )
            alpha_star = scimba.xp.where(done, a_star, best_a)
            # the number of zoom iterations
            nbsteps = i_final - 1

            new_active_params = unravel(theta - alpha_star * search_direction)
            new_space = self.combine(new_active_params, frozen_params)
            new_loss = self.losses_function(new_space, sample_dict)

            loss_has_decreased = new_loss["total"] < phi0

            return alpha_star, new_loss, new_space, nbsteps, loss_has_decreased

        return strong_wolfe_linesearch_with_diagnostics

    def _build_armijo_linesearch(self) -> Callable:
        """The Armijo backtracking search, 3-tuple."""
        return _without_diagnostics(self._build_armijo_linesearch_with_diagnostics())

    def _build_armijo_linesearch_with_diagnostics(
        self,
    ) -> Callable:
        """Same search as ``_build_armijo_linesearch``, with diagnostics."""
        # get the function to recover network from parameters
        active_params, _ = self.partition(self.space)
        _, unravel = scimba.ravel(active_params)

        keep_current = self.linesearch_on_failure == "keep_current"

        def rejected(nl, cl, eta, slope):
            # A non-descent direction rejects every eta: with slope < 0 the
            # Armijo bound sits *above* the current loss, so "below the bound"
            # would let a rising step through.
            descent = slope > 0.0
            bound = cl["total"] - self.alpha * eta * slope
            if keep_current:
                # Written as "not <=" so that a NaN loss counts as rejected.
                return scimba.xp.logical_or(
                    scimba.xp.logical_not(nl["total"] <= bound),
                    scimba.xp.logical_not(descent),
                )
            return scimba.xp.logical_or(
                nl["total"] > bound, scimba.xp.logical_not(descent)
            )

        def cond_fun(state: STATE_TYPE) -> NDARRAY_TYPE:
            nbsteps, eta, nl, _, theta, _, _, cl, _, dL = state
            return scimba.xp.logical_and(
                scimba.xp.logical_and(dL > 0.0, rejected(nl, cl, eta, dL)),
                nbsteps < self.nb_max_steps,
            )

        def body_fun(state: STATE_TYPE) -> STATE_TYPE:
            nbsteps, eta, _, _, theta, frozen_params, sample_dict, cl, sd, dL = state
            eta *= self.beta
            new_active_params = unravel(theta - eta * sd)
            new_space = self.combine(new_active_params, frozen_params)
            new_loss = self.losses_function(new_space, sample_dict)
            return (
                nbsteps + 1,
                eta,
                new_loss,
                new_space,
                theta,
                frozen_params,
                sample_dict,
                cl,
                sd,
                dL,
            )

        def on_failure_fun(state: STATE_OUT_TYPE) -> STATE_OUT_TYPE:
            _, _, _, theta, frozen_params, sample_dict, sd = state
            # sd is G^-1 grad: its norm is O(1/eps), so a fixed eta is not a
            # step size. Ask for a step of relative length learning_rate.
            eta = self.learning_rate * (1.0 + scimba.xp.linalg.norm(theta))
            eta = eta / (scimba.xp.linalg.norm(sd) + 1e-30)
            new_active_params = unravel(theta - eta * sd)
            new_space = self.combine(new_active_params, frozen_params)
            new_loss = self.losses_function(new_space, sample_dict)

            return (eta, new_loss, new_space, theta, frozen_params, sample_dict, sd)

        def on_success_fun(state: STATE_OUT_TYPE) -> STATE_OUT_TYPE:
            return state

        def armijo_linesearch_with_diagnostics(
            space: AbstractApproxSpace,
            cur_loss: LOSS_VALUE_TYPE,
            cur_grad: NDARRAY_TYPE,
            search_direction: NDARRAY_TYPE,
            sample_dict: SAMPLE_TYPE,
            eta_start: NDARRAY_TYPE | None = None,
        ) -> tuple[
            NDARRAY_TYPE,
            LOSS_VALUE_TYPE,
            AbstractApproxSpace,
            NDARRAY_TYPE,
            NDARRAY_TYPE,
        ]:  # noqa: E501
            eta = scimba.xp.array(1.0) if eta_start is None else eta_start
            active_params, frozen_params = self.partition(space)
            theta: NDARRAY_TYPE = scimba.ravel(active_params)[0]
            # the loss at theta - eta * search_direction
            new_active_params = unravel(theta - eta * search_direction)
            new_space = self.combine(new_active_params, frozen_params)
            new_loss = self.losses_function(new_space, sample_dict)
            # stopping criterion
            dL = scimba.xp.dot(cur_grad, search_direction)

            nbsteps = 0

            state: STATE_TYPE = (
                nbsteps,
                eta,
                new_loss,
                new_space,
                theta,
                frozen_params,
                sample_dict,
                cur_loss,
                search_direction,
                dL,
            )

            state = scimba.lax.while_loop(cond_fun, body_fun, state)

            nbsteps, eta, new_loss, new_space, _, _, _, _, _, _ = state

            if keep_current:
                # A step accepted at the last trial is kept; when no trial
                # passed, the current point is.
                failure = rejected(new_loss, cur_loss, eta, dL)
                new_space = scimba.tree.map(
                    lambda old, new: scimba.xp.where(failure, old, new),
                    space,
                    new_space,
                )
                new_loss = {
                    k: scimba.xp.where(failure, cur_loss[k], new_loss[k])
                    for k in new_loss
                }
                eta = scimba.xp.where(failure, scimba.xp.zeros_like(eta), eta)
                loss_has_decreased = new_loss["total"] < cur_loss["total"]
                return eta, new_loss, new_space, nbsteps, loss_has_decreased

            failure = scimba.xp.logical_or(
                new_loss["total"] > cur_loss["total"],
                scimba.xp.logical_or(nbsteps >= self.nb_max_steps, dL <= 0.0),
            )

            state_out: STATE_OUT_TYPE = (
                eta,
                new_loss,
                new_space,
                theta,
                frozen_params,
                sample_dict,
                search_direction,
            )
            state_out = scimba.lax.cond(
                failure, on_failure_fun, on_success_fun, state_out
            )

            eta, new_loss, new_space, _, _, _, _ = state_out

            # may be False after the on_failure_fun fallback
            loss_has_decreased = new_loss["total"] < cur_loss["total"]

            return eta, new_loss, new_space, nbsteps, loss_has_decreased

        return armijo_linesearch_with_diagnostics


class AbstractPIGDWithRegularization(AbstractPhysicInformedGradientDescent):
    """Physics Informed Optimizer with regularization.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        adaptive_matrix_regularization (bool): adapt ``matrix_regularization``
            from each line search's outcome (Armijo or strong-Wolfe only).
            Defaults to False. Setting it with the default
            ``linesearch="logarithmic_grid"`` (or any other search) switches
            the line search to ``"armijo"`` and emits a warning; pass
            ``linesearch="armijo"`` or ``"strong-wolfe"`` to choose it.
        adaptive_matrix_regularization_increase (float): multiplicative
            factor applied to ``matrix_regularization`` when the Armijo
            search fails to decrease the loss. Defaults to 10.0.
        adaptive_matrix_regularization_decrease (float): multiplicative
            factor applied to ``matrix_regularization`` when the Armijo
            search accepts the full (undamped) step immediately. Defaults
            to 0.5.
        adaptive_matrix_regularization_min (float): floor below which
            ``matrix_regularization`` is not allowed to shrink. Defaults to
            1e-12.
    """

    matrix_regularization: NDARRAY_TYPE
    matrix_regularization_scaling: str
    adaptive_matrix_regularization: bool
    adaptive_matrix_regularization_increase: float
    adaptive_matrix_regularization_decrease: float
    adaptive_matrix_regularization_min: float
    initial_matrix_regularization: NDARRAY_TYPE

    #: Floor of ``diag(G)``, relative to its largest entry, in the damping.
    #: ~45 * eps(float64): far above the roundoff of ``A^T A``, and far below
    #: any curvature a trained network or a basis actually produces.
    _DAMPING_FLOOR: float = 1e-14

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
        linesearch = kwargs.get("linesearch", "logarithmic_grid")
        adaptive_matrix_regularization = kwargs.get(
            "adaptive_matrix_regularization", False
        )

        if (
            linesearch not in ("armijo", "strong-wolfe")
            and adaptive_matrix_regularization
        ):
            warnings.warn(
                "adaptive_matrix_regularization=True needs a line search that "
                f"reports its backtracking, which linesearch={linesearch!r} "
                "does not: the line search is switched to 'armijo'. Pass "
                "linesearch='armijo' or linesearch='strong-wolfe' to choose "
                "(the default 'logarithmic_grid' is kept only when "
                "adaptive_matrix_regularization is off).",
                stacklevel=3,
            )
            kwargs["linesearch"] = "armijo"

        super().__init__(
            space,
            losses_function,
            evaluator,
            losses,
            partition,
            combine,
            **kwargs,
        )

        # A traced leaf: adaptive regularization changes it every epoch.
        self.matrix_regularization = scimba.xp.asarray(
            kwargs.get("matrix_regularization", 1e-6)
        )
        # How matrix_regularization becomes a matrix:
        #   "identity" (default)  eps * I
        #   "relative"            eps * max(diag G) * I -- unit-free, same
        #                         anisotropy as "identity": the bound
        #                         max|d_j| <= |g|/eps_eff still holds, so a
        #                         parameter the residual does not identify stays
        #                         frozen. Convert with
        #                         eps_rel = eps_abs / max(diag G).
        #   "diag"                eps * diag(G)         -- Marquardt scaling.
        #                         Only for problems where every parameter is
        #                         identified: it equalises the *relative*
        #                         damping, so the least identified parameter
        #                         gets the largest step (|d_j| ~ |g_j|/(eps G_jj)).
        self.matrix_regularization_scaling = kwargs.get(
            "matrix_regularization_scaling", "identity"
        )
        assert self.matrix_regularization_scaling in ("identity", "relative", "diag")

        # An absolute cap, in the units of matrix_regularization.
        # None = no cap; with "relative" the natural cap is 1.
        self.matrix_regularization_max = kwargs.get("matrix_regularization_max", None)

        self.adaptive_matrix_regularization = kwargs.get(
            "adaptive_matrix_regularization", False
        )
        # "gated" (default when the adaptation is on):
        #   nbsteps <= 1     accepted at the full step or after   -> halve it
        #                    one backtracking
        #   nbsteps 2..k-1   a normal amount of backtracking      -> leave it
        #   nbsteps >= k     a deep backtrack: the direction was  -> min(increase,
        #                    far too long                          1/eta) times it
        #   no decrease      nothing was accepted                -> multiply
        # Deep = 6 by default, i.e. only when the direction was at least 64x too
        # long.
        # "gated_conservative": halve only at nbsteps == 0, deep = 4:
        #   less aggressive about releasing the damping
        # "nbsteps": avoids the "nbsteps >= k" branch
        # "backtrack": raise from nbsteps >= 2 (more eager).
        # "rho": the gain ratio, fast up / slow down (Nielsen).
        self.adaptive_matrix_regularization_rule = kwargs.get(
            "adaptive_matrix_regularization_rule", "gated"
        )
        assert self.adaptive_matrix_regularization_rule in (
            "gated",
            "gated_conservative",
            "nbsteps",
            "backtrack",
            "rho",
        )

        # How many backtracks count as "the direction was much too long".
        self.adaptive_matrix_regularization_deep_backtrack = kwargs.get(
            "adaptive_matrix_regularization_deep_backtrack", 6
        )

        # A relative dead band: |dL| <= tol*|L| counts as "the epoch did not
        # move the loss", and then the damping is left alone instead of being
        # multiplied by the increase factor. 0 disables it.
        self.adaptive_matrix_regularization_stall = kwargs.get(
            "adaptive_matrix_regularization_stall", 0.0
        )
        # After this many consecutive stalls, go back to the initial damping.
        # 0 disables it. With > 0 this is what reset_matrix_regularization was for.
        self.adaptive_matrix_regularization_stall_reset = kwargs.get(
            "adaptive_matrix_regularization_stall_reset", 0
        )
        self.stall_count = 0

        self.adaptive_matrix_regularization_increase = kwargs.get(
            "adaptive_matrix_regularization_increase", 10.0
        )
        self.adaptive_matrix_regularization_decrease = kwargs.get(
            "adaptive_matrix_regularization_decrease", 0.5
        )
        self.adaptive_matrix_regularization_min = kwargs.get(
            "adaptive_matrix_regularization_min", 1e-12
        )
        # An array, not `float(...)`: it may be a tracer here.
        self.initial_matrix_regularization = self.matrix_regularization
        if self.adaptive_matrix_regularization:
            assert self.linesearch in ("armijo", "strong-wolfe"), (
                "adaptive_matrix_regularization requires linesearch='armijo' "
                "or linesearch='strong-wolfe'"
            )
        if self.linesearch == "armijo":
            self.linesearch_with_diagnostics_fn: Callable | None = (
                self._build_armijo_linesearch_with_diagnostics()
            )
        elif self.linesearch == "strong-wolfe":
            self.linesearch_with_diagnostics_fn = (
                self._build_strong_wolfe_linesearch_with_diagnostics()
            )
        else:
            self.linesearch_with_diagnostics_fn = None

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
            The new loss and the approximation space with optimized params.
        """
        if not self.adaptive_matrix_regularization:
            return super().update(space, sample_dict, batched_pdes)

        return self.update_with_adaptive_matrix_regularization(
            space, sample_dict, batched_pdes
        )

    def update_with_adaptive_matrix_regularization(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
    ) -> tuple[LOSS_VALUE_TYPE, AbstractApproxSpace, AbstractOptimizer]:
        """Applies one step of optimization with adaptive regularization.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.
            batched_pdes: a batch of physical models, defaults to None.

        Returns:
            The new loss and the approximation space with optimized params.

        Raises:
            NotImplementedError: batched_pdes is not None
        """
        if batched_pdes:
            raise NotImplementedError("Batched PDEs are not supported yet.")

        cur_grad, new_grad, new_opt = self.grad_and_precond_grad(space, sample_dict)
        cur_loss = self.losses_function(space, sample_dict)

        assert isinstance(new_opt, AbstractPIGDWithRegularization)
        assert new_opt.linesearch_with_diagnostics_fn is not None

        eta_start = new_opt._linesearch_start()
        eta, new_loss, new_space, nbsteps, loss_has_decreased = (
            new_opt.linesearch_with_diagnostics_fn(
                space,
                cur_loss,
                cur_grad,
                new_grad,
                sample_dict,
                *_warm_start_args(eta_start),
            )
        )

        # "The Gram is trusted": the accepted step is (nearly) the whole step.
        if self.linesearch_warm_start:
            trusted = eta >= self.beta
        else:
            trusted = nbsteps <= 1

        rule = self.adaptive_matrix_regularization_rule
        if rule == "rho":
            # rho = actual / predicted reduction of the quadratic model. The
            # curvature term is not available here; the estimate below is the
            # lower end of pred(eta), so rho is biased *up* by at most 2x --
            # which releases the damping, so use it only with the exact
            # reduction (g.d - eta/2 d.G.d) if that bias matters.
            predicted = eta * (1.0 - 0.5 * eta) * scimba.xp.dot(cur_grad, new_grad)
            actual = cur_loss["total"] - new_loss["total"]
            positive = predicted > 0.0
            rho = scimba.xp.where(
                positive, actual / scimba.xp.where(positive, predicted, 1.0), -1.0
            )
            step_factor = scimba.xp.where(
                rho >= 0.75,
                self.adaptive_matrix_regularization_decrease,
                scimba.xp.where(
                    rho >= 0.25, 1.0, self.adaptive_matrix_regularization_increase
                ),
            )
        elif rule in ("gated", "gated_conservative"):
            # The conservative variant releases the damping only when the full
            # step was accepted; the default releases it after one backtracking.
            release = (nbsteps == 0) if rule == "gated_conservative" else (nbsteps <= 1)
            # Move the damping only on unambiguous evidence: the whole step was
            # accepted (there may be headroom) or the search had to back off
            # deeply (the direction was far too long).
            deep = nbsteps >= self.adaptive_matrix_regularization_deep_backtrack
            if rule == "gated_conservative":
                deep = nbsteps >= 4
            too_long = scimba.xp.minimum(
                self.adaptive_matrix_regularization_increase,
                1.0 / scimba.xp.maximum(eta, 1e-12),
            )
            step_factor = scimba.xp.where(
                release,
                self.adaptive_matrix_regularization_decrease,
                scimba.xp.where(deep, too_long, 1.0),
            )
        elif rule == "backtrack":
            # A step that needed backtracks was too long by about 1/eta: raise
            # the damping by that much (capped), instead of leaving it alone.
            too_long = scimba.xp.minimum(
                self.adaptive_matrix_regularization_increase,
                1.0 / scimba.xp.maximum(eta, 1e-12),
            )
            step_factor = scimba.xp.where(
                trusted, self.adaptive_matrix_regularization_decrease, too_long
            )
        else:
            step_factor = scimba.xp.where(
                trusted, self.adaptive_matrix_regularization_decrease, 1.0
            )

        factor = scimba.xp.where(
            loss_has_decreased,
            step_factor,
            self.adaptive_matrix_regularization_increase,
        )

        # A dead band around "the loss did not move": an epoch that changes the
        # loss by less than the tolerance says nothing about the damping, so it
        # must not multiply it (that is the absorbing state lambda -> inf).
        if self.adaptive_matrix_regularization_stall > 0.0:
            delta = scimba.xp.abs(cur_loss["total"] - new_loss["total"])
            scale = scimba.xp.abs(cur_loss["total"])
            stalled = delta <= self.adaptive_matrix_regularization_stall * scale
            factor = scimba.xp.where(stalled, 1.0, factor)
            new_stall_count = scimba.xp.where(stalled, self.stall_count + 1, 0)
        else:
            new_stall_count = self.stall_count

        new_matrix_regularization = scimba.xp.maximum(
            new_opt.matrix_regularization * factor,
            self.adaptive_matrix_regularization_min,
        )
        if self.matrix_regularization_max is not None:
            new_matrix_regularization = scimba.xp.minimum(
                new_matrix_regularization, self.matrix_regularization_max
            )
        if self.adaptive_matrix_regularization_stall_reset > 0:
            # The damping has told us nothing for a while; go back to where the
            # run started and try again from there.
            new_matrix_regularization = scimba.xp.where(
                new_stall_count >= self.adaptive_matrix_regularization_stall_reset,
                self.initial_matrix_regularization,
                new_matrix_regularization,
            )
            new_stall_count = scimba.xp.where(
                new_stall_count >= self.adaptive_matrix_regularization_stall_reset,
                0,
                new_stall_count,
            )

        # Fields replaced by name on a copy.
        new_opt = copy.copy(new_opt)
        new_opt.matrix_regularization = new_matrix_regularization
        new_opt.stall_count = new_stall_count
        return new_loss, new_space, new_opt._after_linesearch(eta, eta_start)

    def reset_matrix_regularization(self) -> AbstractPIGDWithRegularization:
        """Reset ``matrix_regularization`` to its value at construction time.

        Returns:
            A new optimizer, identical to ``self`` except for
            ``matrix_regularization``.
        """
        # Fields replaced by name on a copy.
        new = copy.copy(self)
        new.matrix_regularization = self.initial_matrix_regularization
        return new

    def _regularised_gram(self, gram: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """``gram`` plus the damping of :attr:`matrix_regularization_scaling`.

        With ``"diag"`` (the default) parameter ``j`` is damped by
        ``matrix_regularization * gram_jj``, i.e. the damped matrix is
        ``D^1/2 (D^-1/2 G D^-1/2 + eps I) D^1/2`` for ``D = diag(G)``: the inner
        matrix has unit diagonal and, being a correlation matrix, its spectrum
        lies in ``[0, P]``. ``eps`` is then dimensionless -- independent of the
        units of the residual and of the parameterisation -- and the same value
        means the same thing on the points side (``_column_scale``). With
        ``"identity"`` the damping is the previous ``eps * I``, whose meaning
        moves with ``|G|`` by as many decades as the residual's units do.

        The diagonal is floored at :attr:`_DAMPING_FLOOR` times its largest
        entry, so a parameter the residual does not see is damped (it stays
        put) rather than left with no damping at all.

        Args:
            gram: The unregularised ``A^T A``.

        Returns:
            The damped matrix, same shape.
        """
        eps = self.matrix_regularization
        eye = scimba.xp.eye(gram.shape[0], dtype=gram.dtype)
        if self.matrix_regularization_scaling == "diag":
            diag = scimba.xp.diagonal(gram)
            diag = scimba.xp.maximum(diag, self._DAMPING_FLOOR * scimba.xp.max(diag))
            return gram + eps * scimba.xp.diag(diag)
        return gram + (eps * self._damping_scale(gram)) * eye

    def _damping_scale(self, gram: NDARRAY_TYPE) -> Any:
        """The scalar that turns ``matrix_regularization`` into an absolute one.

        ``1`` under ``"identity"``, ``max(diag G)`` under ``"relative"``.
        """
        if self.matrix_regularization_scaling == "relative":
            return scimba.xp.max(scimba.xp.diagonal(gram))
        return 1.0


def _symmetric_gram(a: NDARRAY_TYPE, blocks: int) -> NDARRAY_TYPE:
    """``a^T a`` from its upper-triangle blocks only."""
    if blocks <= 1:
        return a.T @ a
    edges = np.linspace(0, a.shape[1], blocks + 1).astype(int)
    columns = [a[:, edges[i] : edges[i + 1]] for i in range(blocks)]
    upper = {
        (i, j): columns[i].T @ columns[j]
        for i in range(blocks)
        for j in range(i, blocks)
    }
    return scimba.xp.block(
        [
            [upper[(i, j)] if j >= i else upper[(j, i)].T for j in range(blocks)]
            for i in range(blocks)
        ]
    )


def _all_losses_are_mse(losses: ProjectorLosses) -> bool:
    """Whether every loss is a plain :class:`ScimbaMSE` (analytic gradient exact)."""
    return all(
        type(loss) is ScimbaMSE
        for per_label in losses.losses.values()
        for loss in per_label
    )


def _residual_jacobians(
    evaluator: Evaluator,
    space: AbstractApproxSpace,
    sample_dict: SAMPLE_TYPE,
    partition: PARTITION_FUNCTION_TYPE,
    combine: COMBINE_FUNCTION_TYPE,
    precomputed: dict,
    with_values: bool = True,
    with_jac: bool = True,
) -> list[tuple[str, bool, Any, Any, Any, int]]:
    """Every label's residual values and Jacobian w.r.t. theta."""
    # A space that knows its residual Jacobians better than the chain rule
    # through dIV/dtheta (see the NOTES) builds them itself, same output.
    own = getattr(space, "residual_jacobians", None)
    if own is not None:
        return own(
            evaluator,
            sample_dict,
            partition,
            combine,
            precomputed,
            with_values=with_values,
            with_jac=with_jac,
        )
    # A row provider in place of the evaluator (the physics neural operators:
    # rows indexed by (sample, point), see `PhysicNOResidualRows`), same output.
    rows = getattr(evaluator, "residual_jacobians", None)
    if rows is not None:
        return rows(
            space,
            sample_dict,
            partition,
            combine,
            with_values=with_values,
            with_jac=with_jac,
        )
    # Intermediate values evaluated once here, not per residual in the evaluator.
    int_values = space.get_intermediate_values()
    jac_int_values_theta = (
        tuple(
            space.jac_intermediate_value_theta(i, partition, combine)
            for i, _ in enumerate(int_values)
        )
        if with_jac
        else ()
    )
    model = evaluator.physical_model
    labels = [(key, False) for key in model.physical_residuals] + [
        (key, True) for key in model.data_residuals
    ]
    out = []
    for key, is_data in labels:
        inputs = sample_dict[key][:-1] if is_data else sample_dict[key]
        new_args = inputs + int_values
        lhs = jac_theta = None
        if is_data:
            if with_values and with_jac:
                lhs, jac_theta = evaluator.evaluate_value_and_jactheta_data_residual(
                    key, space, *new_args
                )
            elif with_jac:
                jac_theta = evaluator.evaluate_jactheta_data_residual(
                    key, space, *new_args
                )
            else:
                lhs = evaluator.evaluate_data_residual(key, space, *new_args)
            rhs = sample_dict[key][-1]
            jac_int_funcs = evaluator._jacintval_data_residuals[key]
        else:
            if with_values and with_jac:
                # fused vjp pass: values and Jacobian together
                lhs, jac_theta = (
                    evaluator.evaluate_value_and_jactheta_physical_residual(
                        key, space, *new_args, precomputed=precomputed
                    )
                )
            elif with_jac:
                jac_theta = evaluator.evaluate_jactheta_physical_residual(
                    key, space, *new_args, precomputed=precomputed
                )
            else:
                lhs = evaluator.evaluate_physical_residual(
                    key, space, *new_args, precomputed=precomputed
                )
            rhs = evaluator.evaluate_rhs_physical_residual(key, *sample_dict[key])
            jac_int_funcs = evaluator._jacintval_physical_residuals[key]

        if with_jac and len(jac_int_values_theta) > 0:
            jac_int_values = tuple(
                jac_func(space, *new_args) for jac_func in jac_int_funcs
            )
            assert jac_theta is not None
            jac_theta = jac_theta + sum(
                scimba.xp.einsum(
                    "bij,jk->bik", jac_int_values[i], jac_int_values_theta[i]
                )
                for i in range(len(jac_int_values))
            )

        n_colloc = 1 if len(inputs) == 0 else inputs[0].shape[0]
        out.append((key, is_data, lhs, rhs, jac_theta, n_colloc))
    return out


def _mse_row_scale(weights: NDARRAY_TYPE, n_colloc: int, size: int) -> NDARRAY_TYPE:
    """Per-component factor making ``||scale * r||^2`` one label's MSE loss."""
    if weights.shape[0] == size:
        return scimba.xp.sqrt(weights / n_colloc)
    return scimba.xp.full((size,), scimba.xp.sqrt(weights[0] / (n_colloc * size)))


def _frozen_precomputed(model: Any, space: Any, sample_dict: Any) -> dict:
    """The model's ``pre_computation_without_diff``, stop-gradient-ed, or ``{}``."""
    hook = getattr(model, "pre_computation_without_diff", None)
    if hook is None:
        return {}
    return scimba.lax.stop_gradient(hook(space, sample_dict))


def _residual_minus_rhs(key: str, lhs: Any, rhs: Any) -> NDARRAY_TYPE:
    """``lhs - rhs`` of one label, flat, after checking that their shapes agree.

    Args:
        key: The label, for the messages.
        lhs: The residual values.
        rhs: The right-hand side.

    Returns:
        The flat difference.
    """
    assert not isinstance(lhs, tuple), (
        f"residual '{key}' returned a tuple; a single array is needed, "
        f"of shape (N, n) for a residual of size n"
    )
    assert not isinstance(rhs, tuple), (
        f"the right-hand side of residual '{key}' is a tuple; a single array is "
        f"needed: write `lambda *args: scimba.xp.zeros((n,))` rather than a tuple of n "
        f"values"
    )
    lhs = _normalize_shape(lhs)
    rhs = _normalize_shape(rhs)
    assert lhs.ndim == rhs.ndim, (
        f"residual '{key}' has shape {lhs.shape} but its right-hand side "
        f"has shape {rhs.shape}"
    )
    for axis, (n_lhs, n_rhs) in enumerate(zip(lhs.shape, rhs.shape)):
        assert n_rhs in (1, n_lhs), (
            f"residual '{key}' has shape {lhs.shape} but its right-hand "
            f"side has shape {rhs.shape}: axis {axis} is neither equal nor "
            f"broadcastable. A residual of size n takes either n "
            f"right-hand side values or a single one for all of them"
        )
    return (lhs - rhs).flatten()


def _row_weights(optimizer: Any, losses: Any, key: str) -> NDARRAY_TYPE:
    """The weights that scale one label's rows: its Gram weights, if any.

    ``gram_weights`` (an ENG option) when the label has some and no ``losses``
    were passed explicitly; the loss weights otherwise.
    """
    gram_weights = getattr(optimizer, "gram_weights", None)
    if losses is None and gram_weights is not None and key in dict(gram_weights):
        return scimba.xp.asarray(dict(gram_weights)[key])
    return (optimizer.losses if losses is None else losses).get_weights(key)


def scaled_system(
    optimizer: Any,
    space: AbstractApproxSpace,
    sample_dict: SAMPLE_TYPE,
    with_values: bool = True,
    with_jac: bool = True,
    halves: bool = False,
    stack: bool = True,
    losses: ProjectorLosses | None = None,
) -> Any:
    """The loss-scaled least-squares system ``(A, b)`` of every label.

    Rows scaled by :func:`_mse_row_scale`, so that the MSE loss is ``|b|^2``,
    its gradient ``2 A^T b`` and the Gram ``A^T A``.

    Args:
        optimizer: An optimizer with ``evaluator``, ``losses``, ``partition``,
            ``combine`` and ``n_theta``.
        space: The approximation space.
        sample_dict: The collocation points.
        with_values: Whether to build ``b``.
        with_jac: Whether to build ``A``.
        halves: Split each label's points in two halves (two systems).
        stack: Concatenate the labels; False returns one ``(A, b)`` per label.
        losses: The losses whose weights scale the rows; the optimizer's if None.

    Returns:
        ``(A, b)`` (``None`` for what is not built), two such pairs, or the
        per-label list.
    """
    precomputed = _frozen_precomputed(
        optimizer.evaluator.physical_model, space, sample_dict
    )
    n_theta = optimizer.n_theta
    parts: list[list] = [[], []] if halves else [[]]
    for key, _, lhs, rhs, jac, n in _residual_jacobians(
        optimizer.evaluator,
        space,
        sample_dict,
        optimizer.partition,
        optimizer.combine,
        precomputed,
        with_values=with_values,
        with_jac=with_jac,
    ):
        res = None if lhs is None else _residual_minus_rhs(key, lhs, rhs).reshape(n, -1)
        size = jac.shape[1] if res is None else res.shape[1]
        jac = None if jac is None else jac.reshape(n, size, n_theta)
        weights = _row_weights(optimizer, losses, key)
        bounds = [(0, n // 2), (n // 2, n)] if halves else [(0, n)]
        for part, (lo, hi) in zip(parts, bounds):
            scale = _mse_row_scale(weights, hi - lo, size)
            res_part = res if res is None or not halves else res[lo:hi]
            jac_part = jac if jac is None or not halves else jac[lo:hi]
            b = None if res is None else (res_part * scale[None, :]).reshape(-1)
            a = (
                None
                if jac is None
                else (jac_part * scale[None, :, None]).reshape(-1, n_theta)
            )
            part.append((a, b))

    def _stack(blocks):
        a = (
            scimba.xp.concatenate([blk[0] for blk in blocks], axis=0)
            if with_jac
            else None
        )
        b = scimba.xp.concatenate([blk[1] for blk in blocks]) if with_values else None
        return a, b

    if not stack:
        return parts[0]
    if halves:
        return _stack(parts[0]), _stack(parts[1])
    return _stack(parts[0])


class ENGOptimizer(AbstractPIGDWithRegularization):
    """Energy natural gradient optimizer.

    Scale of the step (a choice, kept): with ``A`` the weighted residual
    Jacobian and ``b`` the residuals, the Gram is ``G = A^T A + eps I`` and
    the gradient of the loss ``|b|^2`` is ``2 A^T b``; the direction is
    ``d = G^-1 grad``, so ``eta = 1`` is TWICE the Gauss-Newton step and
    ``eta = 1/2`` is the Gauss-Newton step (the "trusted" Gram threshold
    ``eta >= 0.5`` of the adaptive regularisation is exactly that step). The
    line searches choose ``eta`` in ``(0, 1]``, so both are reachable.

    Args:
        space: the space of parameters to optimize.
        losses_function: the function to compute the losses.
        evaluator: the evaluator to evaluate residuals.
        losses: the losses to optimize.
        partition: the function to partition the losses.
        combine: the function to combine the losses.
        **kwargs: optional parameters.

    Keyword Args:
        grad_from_jactheta (bool | str): the gradient as
            ``sum w_i (2/N_i) J_i^T r_i`` from the Gram's Jacobians (MSE only).
            Defaults to ``"auto"``: on when every loss is a :class:`ScimbaMSE`.
        gram_solver (str): ``"cholesky"`` (default), ``"lu"`` or ``"qr"``.
        gram_weights (dict[str, Sequence[float]] | None): each label's weights in
            the Gram matrix, per component; the loss weights when None or for a
            label absent from the dict. An energy loss (``ScimbaMean`` on an
            integrand, Deep Ritz) gets ``0`` here, and the metric it
            should be preconditioned with (``grad u``, a velocity) is another
            residual with loss weight ``0`` and a Gram weight here. Needs the
            autodiff gradient (``grad_from_jactheta`` off).
        gram_assembly (str): ``"symmetric"`` (default, the upper blocks of
            ``A^T A`` only) or ``"gemm"`` (one GEMM on the scaled Jacobian).
        gram_blocks (int): number of column blocks of ``"symmetric"``.
            Defaults to 2.
        gram_side (str): ``"params"`` (the (P, P) Gram), ``"points"`` (the
            (n_rows, n_rows) kernel, same direction) or ``"auto"`` (default,
            the smaller).
        linesearch_keep_current (bool): with ``"logarithmic_grid"``, add
            ``eta = 0`` to the grid. Defaults to False.
        adaptive_matrix_regularization (bool): adapt ``matrix_regularization``
            from each line search's outcome (Armijo or strong-Wolfe only).
            Defaults to False. Setting it with the default
            ``linesearch="logarithmic_grid"`` (or any other search) switches
            the line search to ``"armijo"`` and emits a warning; pass
            ``linesearch="armijo"`` or ``"strong-wolfe"`` to choose it.
        adaptive_matrix_regularization_increase (float): multiplicative
            factor applied to ``matrix_regularization`` when the Armijo
            search fails to decrease the loss. Defaults to 10.0.
        adaptive_matrix_regularization_decrease (float): multiplicative
            factor applied to ``matrix_regularization`` when the Armijo
            search accepts the full (undamped) step immediately. Defaults
            to 0.5.
        adaptive_matrix_regularization_min (float): floor below which
            ``matrix_regularization`` is not allowed to shrink. Defaults to
            1e-12.

    Raises:
        ValueError: if ``gram_weights`` is given with
            ``grad_from_jactheta=True`` (the analytic MSE gradient reads the
            loss weights, not the Gram weights).
    """

    grad_from_jactheta: bool
    gram_solver: str
    gram_assembly: str
    gram_blocks: int
    gram_side: str

    #: ``gram_side`` when not given (see the class docstring).
    _DEFAULT_GRAM_SIDE = "auto"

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
        grad_from_jactheta = kwargs.get("grad_from_jactheta", "auto")
        if grad_from_jactheta == "auto":
            grad_from_jactheta = _all_losses_are_mse(losses)
        self.grad_from_jactheta = bool(grad_from_jactheta)
        self.gram_solver = kwargs.get("gram_solver", "cholesky")
        assert self.gram_solver in GRAM_SOLVERS, (
            f"unknown gram_solver {self.gram_solver!r}, "
            f"expected one of {sorted(GRAM_SOLVERS)}"
        )
        self.gram_assembly = kwargs.get("gram_assembly", "symmetric")
        assert self.gram_assembly in ("gemm", "symmetric")
        self.gram_blocks = int(kwargs.get("gram_blocks", 2))
        self.gram_side = kwargs.get("gram_side", self._DEFAULT_GRAM_SIDE)
        assert self.gram_side in ("auto", "params", "points"), (
            f"gram_side must be 'auto', 'params' or 'points', got {self.gram_side!r}"
        )
        gram_weights = kwargs.get("gram_weights", None)
        self.gram_weights = (
            None
            if gram_weights is None
            else tuple(
                sorted((k, tuple(float(w) for w in v)) for k, v in gram_weights.items())
            )
        )
        if self.gram_weights is not None:
            if kwargs.get("grad_from_jactheta", "auto") is True:
                raise ValueError(
                    "gram_weights needs the autodiff gradient (grad_from_jactheta "
                    "off): the analytic MSE gradient reads the loss weights"
                )
            self.grad_from_jactheta = False

        self.block_diagonal_preconditioning = kwargs.get(
            "block_diagonal_preconditioning", False
        )
        self.n_subdomains = kwargs.get("n_subdomains", None)
        assert not (
            self.gram_side == "points" and self.block_diagonal_preconditioning
        ), "block_diagonal_preconditioning needs the (P, P) Gram: gram_side='params'"

    def _n_rows(self, sample_dict: SAMPLE_TYPE) -> int:
        """The number of residual rows of the Gauss-Newton system (static)."""
        own = getattr(self.evaluator, "n_rows", None)
        if own is not None:
            return own(sample_dict)
        model = self.evaluator.physical_model
        n_rows = 0
        for key, residual in model.physical_residuals.items():
            inputs = sample_dict[key]
            n_rows += (1 if len(inputs) == 0 else inputs[0].shape[0]) * residual.size
        for key, residual in model.data_residuals.items():
            n_rows += sample_dict[key][0].shape[0] * residual.size
        return n_rows

    def _on_points_side(self, sample_dict: SAMPLE_TYPE) -> bool:
        """Whether to solve on the (n_rows, n_rows) side (see ``gram_side``)."""
        if self.gram_side == "params" or self.block_diagonal_preconditioning:
            return False
        if self.gram_side == "points":
            return True
        return self._n_rows(sample_dict) < self.n_theta

    def _points_side_system(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE, with_grad: bool
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE | None, NDARRAY_TYPE | None]:
        """The rows ``A`` whose ``A^T A`` is the Gram, the gradient and ``2 b``."""
        rows, b = scaled_system(self, space, sample_dict, with_values=with_grad)
        if not with_grad:
            return rows, None, None
        return rows, 2.0 * (b @ rows), 2.0 * b

    def _column_scale(self, rows: NDARRAY_TYPE) -> tuple:
        """The column scaling and the matching damping scale for this side.

        Returns ``(scale, mu_ref)`` such that the kernel is
        ``(A_s A_s^T + eps*mu_ref I)`` with ``A_s = A * scale``. The three
        scalings of ``_regularised_gram``, on the rows instead of the Gram.
        """
        if self.matrix_regularization_scaling == "diag":
            diag = scimba.xp.sum(rows * rows, axis=0)
            peak = scimba.xp.max(diag)
            diag = scimba.xp.maximum(
                diag, self._DAMPING_FLOOR * scimba.xp.where(peak > 0.0, peak, 1.0)
            )
            return 1.0 / scimba.xp.sqrt(diag), 1.0
        ones = scimba.xp.ones((rows.shape[1],), dtype=rows.dtype)
        if self.matrix_regularization_scaling == "relative":
            return ones, scimba.xp.max(scimba.xp.sum(rows * rows, axis=0))
        return ones, 1.0

    def _points_side_direction(
        self, rows: NDARRAY_TYPE, grad: NDARRAY_TYPE, u: NDARRAY_TYPE | None
    ) -> NDARRAY_TYPE:
        """``(A^T A + eps D)^-1 (A^T u)``, through the (n_rows, n_rows) kernel.

        ``D = diag(A^T A)`` under ``matrix_regularization_scaling="diag"``. The
        columns are scaled by ``D^-1/2`` first: by the Woodbury identity the
        result is then *exactly* the parameters-side direction, because the
        right-hand side ``u = 2 b`` is unchanged by a column scaling
        (``A_s^T u = D^-1/2 A^T u``) and only the returned vector is rescaled.
        """
        scale, mu_ref = self._column_scale(rows)
        rows = rows * scale[None, :]
        eps = self.matrix_regularization * mu_ref
        kernel = rows @ rows.T + eps * scimba.xp.eye(rows.shape[0], dtype=rows.dtype)
        solver = GRAM_SOLVERS[self.gram_solver]
        if u is not None:
            return scale * (rows.T @ solver(kernel, u))
        # The Woodbury form. Exact for a scalar damping; the cancellation makes
        # it lose ~log10(eps_mach*|A|^2/eps) digits, so it is only usable for
        # eps >> eps_mach*|A|^2. Use `gram_side="params"` when it is not.
        grad = scale * grad
        return scale * ((grad - rows.T @ solver(kernel, rows @ grad)) / eps)

    def _natural_direction(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """The analytic MSE gradient and its natural direction, on either side."""
        if self._on_points_side(sample_dict):
            rows, grad, u = self._points_side_system(space, sample_dict, True)
            assert grad is not None
            return grad, self._points_side_direction(rows, grad, u)
        cur_gram, cur_grad = self.gram_and_grad_function(space, sample_dict)
        return cur_grad, self._solve_with_gram(cur_gram, cur_grad)

    def _compute_block_diagonal_preconditioner(
        self, cur_gram: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Compute block-diagonal preconditioner for a given Gram matrix."""
        assert self.n_subdomains is not None, (
            "n_subdomains must be provided if block_diagonal_preconditioning is True"
        )

        # compute the number of dof in one subdomain
        ndof = cur_gram.shape[0] // self.n_subdomains

        # compute the blocks and invert them
        blocks = []

        for i in range(self.n_subdomains):
            start = i * ndof
            end = (i + 1) * ndof
            # The Gram already holds eps I (compute_gram): added once, as
            # the matrix-free block_diagonal_gram does.
            block = cur_gram[start:end, start:end]
            # A symmetric pseudo-inverse with a relative floor. `inv` on a
            # nearly singular block (a subdomain the residual barely sees)
            # returns noise whose magnitude the whole preconditioner inherits.
            mu, vecs = scimba.xp.linalg.eigh(block)
            peak = scimba.xp.max(scimba.xp.abs(mu))
            floor = self._DAMPING_FLOOR * scimba.xp.where(peak > 0.0, peak, 1.0)
            inv_block = (vecs / scimba.xp.maximum(mu, floor)[None, :]) @ vecs.T
            blocks.append(inv_block)

        # return the block-diagonal preconditioner
        return scimba.scipy.linalg.block_diag(*blocks)

    def _solve_with_gram(
        self, cur_gram: NDARRAY_TYPE, cur_grad: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Solve the natural-gradient system G @ new_grad = grad."""
        solver = GRAM_SOLVERS[self.gram_solver]

        if self.block_diagonal_preconditioning:
            block_preconditioner = self._compute_block_diagonal_preconditioner(cur_gram)

            # left preconditioning breaks symmetry: Cholesky is not applicable
            precond_solver = solver if self.gram_solver != "cholesky" else lstsq_qr
            return precond_solver(
                block_preconditioner @ cur_gram, block_preconditioner @ cur_grad
            )

        return solver(cur_gram, cur_grad)

    def preconditioned_grad(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, ENGOptimizer]:
        """Applies preconditioning to grad.

        Args:
            space: the current approximation space.
            cur_grad: the loss gradient w.r.t. theta, shape (P,).
            sample_dict: the collocation points.

        Returns:
            The preconditioned gradient and the optimizer.
        """
        if self._on_points_side(sample_dict):
            rows, _, _ = self._points_side_system(space, sample_dict, False)
            return self._points_side_direction(rows, cur_grad, None), self
        cur_gram = self.gram_matrix_function(space, sample_dict)
        return self._solve_with_gram(cur_gram, cur_grad), self

    def grad_and_precond_grad(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE, AbstractPhysicInformedGradientDescent]:
        """Computes grad and preconditioned grad.

        Args:
            space: The space to optimize.
            sample_dict: The sample dictionary.

        Returns:
            The grad, the preconditioned gradient and the optimizer.
        """
        if not self.grad_from_jactheta:
            return super().grad_and_precond_grad(space, sample_dict)
        cur_grad, new_grad = self._natural_direction(space, sample_dict)
        return cur_grad, new_grad, self

    def _assemble_gram_and_grad(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE, with_grad: bool
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE | None]:
        """The regularised Gram ``A^T A + eps I`` and (optionally) ``2 A^T b``."""
        # Label by label: concatenating the rows first copies the whole of A.
        blocks = scaled_system(
            self, space, sample_dict, with_values=with_grad, stack=False
        )
        dtype = blocks[0][0].dtype if blocks else scimba.xp.result_type(float)
        gram = scimba.xp.zeros((self.n_theta, self.n_theta), dtype=dtype)
        grad = scimba.xp.zeros((self.n_theta,)) if with_grad else None
        for rows, b in blocks:
            if self.gram_assembly == "symmetric":
                gram = gram + _symmetric_gram(rows, self.gram_blocks)
            else:
                gram = gram + rows.T @ rows
            if with_grad:
                grad = grad + 2.0 * (b @ rows)
        return self._regularised_gram(gram), grad

    def block_diagonal_gram(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> NDARRAY_TYPE:
        """The diagonal blocks of the regularised Gram, one per subdomain.

        ``A_i^T A_i + eps I`` with ``A_i`` the columns of subdomain ``i``,
        without the off-diagonal blocks: ``n P p`` operations instead of the
        ``n P^2`` of the whole Gram (``p = P / n_subdomains``). The
        parameters must be ordered subdomain by subdomain, in equal blocks
        (one list of per-subdomain models in a ``FiniteBasisApproximationSpace``).

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.

        Returns:
            The blocks, shape ``(n_subdomains, p, p)``.
        """
        n_blocks = self.n_subdomains
        assert n_blocks is not None and self.n_theta % n_blocks == 0, (
            f"{self.n_theta} parameters do not split into n_subdomains="
            f"{n_blocks} equal blocks"
        )
        size = self.n_theta // n_blocks
        blocks = scimba.xp.zeros((n_blocks, size, size))
        for rows, _ in scaled_system(
            self, space, sample_dict, with_values=False, stack=False
        ):
            per_block = rows.reshape(rows.shape[0], n_blocks, size)
            blocks = blocks + scimba.xp.einsum("rsa,rsb->sab", per_block, per_block)
        # Same damping as _regularised_gram, block by block (diag(G) of the
        # whole Gram restricted to a block is diag of that block).
        eye = scimba.xp.eye(size, dtype=blocks.dtype)
        if self.matrix_regularization_scaling == "diag":
            diag = scimba.xp.einsum("saa->sa", blocks)
            diag = scimba.xp.maximum(diag, self._DAMPING_FLOOR * scimba.xp.max(diag))
            damping = diag[:, :, None] * eye[None, :, :]
            return blocks + self.matrix_regularization * damping
        if self.matrix_regularization_scaling == "relative":
            mu_ref = scimba.xp.max(scimba.xp.einsum("saa->sa", blocks))
            return blocks + (self.matrix_regularization * mu_ref) * eye[None, :, :]
        return blocks + self.matrix_regularization * eye[None, :, :]

    def gram_matrix_function(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ):
        """Assemble the (regularized) Gram matrix.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.

        Returns:
            The Gram matrix, shape (P, P).
        """
        gram, _ = self._assemble_gram_and_grad(space, sample_dict, with_grad=False)
        return gram

    def gram_and_grad_function(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """Assemble the Gram matrix and the analytic MSE loss gradient together.

        Args:
            space: the current approximation space.
            sample_dict: the collocation points.

        Returns:
            (gram, grad) of shapes (P, P) and (P,).
        """
        gram, grad = self._assemble_gram_and_grad(space, sample_dict, with_grad=True)
        assert grad is not None
        return gram, grad

    def plot_gram_matrix(self, sample_dict: SAMPLE_TYPE):
        """Plot the Gram matrix of the current approximation space.

        Args:
            sample_dict: the collocation points.
        """
        gram = self.gram_matrix_function(self.space, sample_dict)

        import matplotlib.pyplot as plt

        # Plot a copy: the eigen-analysis below needs the matrix, not its log.
        plt.imshow(
            scimba.xp.log10(scimba.xp.abs(gram) + 1e-8),
            cmap="hot",
            interpolation="nearest",
        )
        plt.colorbar()
        plt.show()

        if self.block_diagonal_preconditioning:
            block_preconditioner = self._compute_block_diagonal_preconditioner(gram)

            eigvals = scimba.xp.abs(scimba.xp.linalg.eigvals(gram))
            eigvals = scimba.xp.flip(scimba.xp.sort(eigvals))

            eigvals_prec = scimba.xp.abs(
                scimba.xp.linalg.eigvals(block_preconditioner @ gram)
            )
            eigvals_prec = scimba.xp.flip(scimba.xp.sort(eigvals_prec))

            plt.plot(scimba.xp.log10(eigvals), label="Eigenvalues of the Gram matrix")
            plt.plot(
                scimba.xp.log10(eigvals_prec),
                label="Eigenvalues of the preconditioned Gram matrix",
            )
            plt.legend()
            plt.show()


#: The metric of a :class:`GramNGOptimizer`: ``(space, sample_dict) ->
#: (values (N, size), weights (N,))``, the Gram being ``sum_i w_i J_i^T J_i`` with
#: ``J_i`` the Jacobian of ``values[i]`` in theta. A caller that can differentiate
#: per sample returns a third element, the Jacobian ``(N, size, P)`` of ``values``
#: in the active parameters (``scimba.ravel`` order).
GRAM_FEATURES_TYPE = Callable[[Any, SAMPLE_TYPE], tuple[NDARRAY_TYPE, ...]]


class GramNGOptimizer(ENGOptimizer):
    """Natural gradient in a metric the caller gives, for a loss with no residual.

    ENG's metric is the Gram of the residuals' Jacobians; a loss written on a
    cloud (a functional of weighted points) has no
    residual but a natural metric all the same (the ``L^2(rho)`` norm of a
    velocity field). ``gram_features`` gives it: batched values and weights
    whose weighted Gram (plus ``matrix_regularization``) preconditions the loss
    gradient; the solver, line searches and adaptive damping are ENG's.
    Built through ``optimize_pytree(GramNGOptimizer, params, objective,
    partition, combine, gram_features=...)``.

    Args:
        space: the pytree to optimize.
        losses_function: the loss, ``(space, sample_dict) -> {"total": ...}``.
        partition: splits active from frozen parameters.
        combine: its inverse.
        gram_features: the metric, see :data:`GRAM_FEATURES_TYPE`.
        **kwargs: ENG's options (``matrix_regularization``, ``linesearch``...).

    Raises:
        ValueError: without ``gram_features``, or with ``grad_from_jactheta``.
    """

    USES_GRAM_FEATURES = True
    gram_features: GRAM_FEATURES_TYPE

    def __init__(
        self,
        space: Any,
        losses_function: Callable,
        partition: PARTITION_FUNCTION_TYPE = default_partition,
        combine: COMBINE_FUNCTION_TYPE = default_combine,
        gram_features: GRAM_FEATURES_TYPE | None = None,
        **kwargs,
    ):
        if gram_features is None:
            raise ValueError("GramNGOptimizer needs gram_features, its metric")
        if kwargs.get("grad_from_jactheta", False):
            raise ValueError("grad_from_jactheta needs a residual; not here")
        kwargs["grad_from_jactheta"] = False
        # The metric comes as a (P, P) Gram: no residual rows for the kernel side.
        if kwargs.get("gram_side", "params") != "params":
            raise ValueError(
                "GramNGOptimizer builds the (P, P) Gram: gram_side='params'"
            )
        kwargs["gram_side"] = "params"
        super().__init__(
            space, losses_function, None, None, partition, combine, **kwargs
        )
        self.gram_features = gram_features

    def gram_matrix_function(
        self, space: Any, sample_dict: SAMPLE_TYPE
    ) -> NDARRAY_TYPE:
        """``sum_i w_i J_i^T J_i + reg I`` from the caller's features.

        The Jacobian is the caller's when ``gram_features`` returns it (a
        per-sample ``jacrev`` then ``vmap``, as ENG does), ``jacfwd`` of the
        batched values otherwise; never ``jacrev`` of the batch (measured on an
        ``L^2(rho)`` velocity metric at ``N = 4000``, ``P = 353``: 1185 ms,
        against 112 ms for ``jacfwd`` and 7 ms per sample, all three
        bit-identical).

        Args:
            space: the current pytree.
            sample_dict: passed to ``gram_features``.

        Returns:
            The Gram matrix, shape (P, P).
        """
        active, frozen = self.partition(space)
        theta, unravel = scimba.ravel(active)
        out = self.gram_features(space, sample_dict)
        weights = out[1]
        if len(out) > 2:
            jac = out[2]
        else:

            def values(th: NDARRAY_TYPE) -> NDARRAY_TYPE:
                return self.gram_features(
                    self.combine(unravel(th), frozen), sample_dict
                )[0]

            jac = scimba.jacfwd(values)(theta)  # (N, size, P)
        jw = (jac * scimba.xp.sqrt(weights)[:, None, None]).reshape(-1, jac.shape[-1])
        return jw.T @ jw + self.matrix_regularization * scimba.xp.eye(self.n_theta)
