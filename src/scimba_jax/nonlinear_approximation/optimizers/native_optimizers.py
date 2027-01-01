"""First-order and quasi-Newton optimizers written in scimba (no optax).

AdamW, Muon, Adam, Momentum, LC-Momentum, LCD-Momentum, SS-BFGS, SS-Broyden
and L-BFGS, by name in :data:`NATIVE_OPTIMIZERS`.
"""

from __future__ import annotations

import copy
import math
from abc import abstractmethod
from functools import partial
from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    COMBINE_FUNCTION_TYPE,
    PARTITION_FUNCTION_TYPE,
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.line_search import (
    strong_wolfe_line_search,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import LOSS_VALUE_TYPE
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    NDARRAY_TYPE,
    PDE_TYPE,
    SAMPLE_TYPE,
    AbstractOptimizer,
)
from scimba_jax.nonlinear_approximation.optimizers.schedules import ConstantSchedule

#: Quintic Newton-Schulz coefficients of Jordan et al.'s Muon.
_NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalise(matrix: NDARRAY_TYPE, steps: int = 5) -> NDARRAY_TYPE:
    """Approximate the orthogonal factor ``U V^T`` of ``matrix``, without an SVD.

    ``X <- a X + (b A + c A^2) X``, ``A = X X^T``, from a normalised start.

    Args:
        matrix: The matrix to orthogonalise, shape ``(m, n)``.
        steps: Newton-Schulz iterations. Five is the reference value.

    Returns:
        A matrix of the same shape whose singular values are close to 1.
    """
    a, b, c = _NEWTON_SCHULZ_COEFFICIENTS
    transposed = matrix.shape[0] > matrix.shape[1]
    x = matrix.T if transposed else matrix
    # Normalised first: the iteration is only contractive below a threshold.
    x = x / (scimba.xp.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transposed else x


def optimize_pytree(
    optimizer_class: type,
    params: Any,
    objective: Callable[[Any], NDARRAY_TYPE],
    partition: PARTITION_FUNCTION_TYPE | None = None,
    combine: COMBINE_FUNCTION_TYPE | None = None,
    **kwargs: Any,
):
    """Build an optimizer that drives a whole pytree, with no approximation space.

    The default split is the identity: every leaf is active. Pass
    ``partition=auto_partition, combine=auto_combine`` for the declared fields.

    Args:
        optimizer_class: Which rule, e.g. :class:`ScimbaLBfgs`.
        params: The pytree to optimize.
        objective: ``params -> scalar loss``.
        partition: How to split active from frozen; identity by default.
        combine: Its inverse; identity by default.
        **kwargs: Hyper-parameters for ``optimizer_class``.

    Returns:
        The optimizer; step it with ``update(params, {})``, which returns
        ``(loss dict, new params, new optimizer)``.
    """
    return optimizer_class(
        params,
        lambda point, _sample: {"total": objective(point)},
        partition if partition is not None else (lambda point: (point, None)),
        combine if combine is not None else (lambda active, _frozen: active),
        **kwargs,
    )


def scan_keep_best(optimizer: Any, params: Any, n_epochs: int) -> tuple:
    """``n_epochs`` updates of ``optimizer`` from ``params`` in one scan, the best kept.

    The loop of :func:`train_pytree`, called inside its jitted body.

    Args:
        optimizer: An optimizer of ``optimize_pytree``, set on ``params``.
        params: The starting point.
        n_epochs: The scan length (static).

    Returns:
        ``(best_params, best_loss, losses)``, ``losses`` of shape ``(n_epochs,)``.
    """

    def body(carry: tuple, _: None) -> tuple:
        point, opt, best_point, best = carry
        losses, new_point, opt = opt.update(point, {})
        loss = losses["total"]
        # the loss is that of `new_point`, the parameters after the update
        better = loss < best
        best_point = scimba.tree_util.tree_map(
            lambda a, b: scimba.xp.where(better, a, b), new_point, best_point
        )
        return (new_point, opt, best_point, scimba.xp.where(better, loss, best)), loss

    init = (params, optimizer, params, scimba.xp.asarray(scimba.xp.inf))
    (_, _, best_params, best_loss), losses = scimba.lax.scan(
        body, init, None, length=int(n_epochs)
    )
    return best_params, best_loss, losses


@partial(
    scimba.jit, static_argnames=("n_epochs", "optimizer_class", "optimizer_kwargs")
)
def train_pytree(
    problem: Any,
    params: Any,
    data: tuple,
    n_epochs: int,
    optimizer_class: type,
    optimizer_kwargs: tuple = (),
) -> tuple:
    """``n_epochs`` steps of ``problem.loss(params, *data)``, one scan; the best kept.

    The declared fields of ``params`` are trained (``auto_partition``): the
    weights of an interpolation space, the networks of an approximation
    space, the current flow of a density-flow space. Module level and jitted
    (the idiom of ``projectors._scan_train``): the compile key is the
    problem's treedef, the parameters' and the data's shapes, so a second
    fit of the same problem on new data reuses the program.

    Args:
        problem: a pytree with ``loss(params, *data) -> scalar``.
        params: the starting point (a warm start is the previous fit).
        data: the traced data of the loss.
        n_epochs: the scan length (static).
        optimizer_class: the rule (static).
        optimizer_kwargs: its settings, a hashable tuple of pairs (static:
            a new learning rate is a new program).

    Returns:
        ``(best_params, best_loss, losses)``, ``losses`` of shape ``(n_epochs,)``.
    """
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        auto_combine,
        auto_partition,
    )

    optimizer = optimize_pytree(
        optimizer_class,
        params,
        lambda point: problem.loss(point, *data),
        partition=auto_partition,
        combine=auto_combine,
        **dict(optimizer_kwargs),
    )

    return scan_keep_best(optimizer, params, n_epochs)


class AbstractNativeOptimizer(AbstractOptimizer):
    """An optimizer whose rule is arithmetic written here.

    Subclasses supply :meth:`_configure`, :meth:`_init_state` and :meth:`_rule`;
    the state is flat vectors of ``n_theta`` entries.

    Args:
        space: The approximation space to optimize.
        losses_function: The loss function to minimize.
        partition: Separates active from frozen parameters.
        combine: Rebuilds the space from active and frozen parameters.
        **kwargs: Hyper-parameters, read by :meth:`_configure`.
    """

    state: dict[str, NDARRAY_TYPE]

    def __init__(
        self,
        space: AbstractApproxSpace,
        losses_function: Callable,
        partition: PARTITION_FUNCTION_TYPE = default_partition,
        combine: COMBINE_FUNCTION_TYPE = default_combine,
        **kwargs: Any,
    ):
        super().__init__(space, losses_function, partition, combine)
        self._configure(**kwargs)
        active_params, _ = self.partition(space)
        theta, _ = scimba.ravel(active_params)
        self.state = self._init_state(theta)

    @abstractmethod
    def _configure(self, **kwargs: Any) -> None:
        """Read the hyper-parameters onto ``self``."""

    @abstractmethod
    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        """Build the initial state."""

    @abstractmethod
    def _rule(
        self,
        theta: NDARRAY_TYPE,
        gradient: NDARRAY_TYPE,
        state: dict[str, NDARRAY_TYPE],
        unravel: Callable[[NDARRAY_TYPE], Any],
        value_and_grad_fn: Callable[[NDARRAY_TYPE], tuple[Any, NDARRAY_TYPE]],
    ) -> tuple[NDARRAY_TYPE, dict[str, NDARRAY_TYPE]]:
        """One step of the rule."""

    def update(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
    ) -> tuple[LOSS_VALUE_TYPE, AbstractApproxSpace, AbstractOptimizer]:
        """Apply one step of optimization.

        Args:
            space: The current approximation space.
            sample_dict: A dict of samples.
            batched_pdes: A batch of physical models, defaults to None.

        Returns:
            The new loss dict, the updated space, and the updated optimizer.
        """
        args: tuple[Any, ...] = (
            (sample_dict,) if batched_pdes is None else (sample_dict, batched_pdes)
        )
        gradient = self.grad_loss_function(space, *args)
        new_space, new_optimizer = self.update_with_gradient(
            space, gradient, sample_dict, batched_pdes
        )

        # The loss reported is the one after the step.
        loss = self.losses_function(new_space, *args)
        return loss, new_space, new_optimizer

    def update_with_gradient(
        self,
        space: AbstractApproxSpace,
        gradient: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
        value: NDARRAY_TYPE | None = None,
    ) -> tuple[AbstractApproxSpace, AbstractOptimizer]:
        """One step from a gradient the caller already has, and nothing after.

        Args:
            space: The current approximation space.
            gradient: The loss gradient at ``space``, flat over the active
                parameters (``scimba.ravel`` of the partition's active part).
            sample_dict: A dict of samples, for a rule that evaluates elsewhere
                (a line search).
            batched_pdes: A batch of physical models, defaults to None.
            value: The loss at ``space``, if the caller has it.

        Returns:
            The updated space and the updated optimizer.
        """
        active_params, frozen_params = self.partition(space)
        theta, unravel = scimba.ravel(active_params)
        args: tuple[Any, ...] = (
            (sample_dict,) if batched_pdes is None else (sample_dict, batched_pdes)
        )

        def total_loss(candidate: NDARRAY_TYPE) -> NDARRAY_TYPE:
            rebuilt = self.combine(unravel(candidate), frozen_params)
            return self.losses_function(rebuilt, *args)["total"]

        # One forward and one backward pass per trial point of a line search.
        value_and_grad_fn = scimba.value_and_grad(total_loss)

        new_space, new_optimizer, _ = self._step(
            theta, unravel, frozen_params, gradient, value, value_and_grad_fn, None
        )
        return new_space, new_optimizer

    def update_with_evaluation(
        self,
        space: AbstractApproxSpace,
        gradient: NDARRAY_TYPE,
        value: NDARRAY_TYPE,
        aux: Any,
        evaluate: Callable[[NDARRAY_TYPE], tuple[NDARRAY_TYPE, NDARRAY_TYPE, Any]],
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[AbstractApproxSpace, AbstractOptimizer, Any]:
        """:meth:`update_with_gradient`, with the caller's own evaluation.

        ``evaluate(theta) -> (loss, gradient, aux)`` is used at every trial
        point; the accepted point comes back with its ``(value, grad, aux)``.

        Args:
            space: The current approximation space.
            gradient: The loss gradient at ``space``, flat.
            value: The loss at ``space``.
            aux: ``evaluate``'s third output at ``space``.
            evaluate: ``theta -> (loss, gradient, aux)``, flat ``theta``.
            sample_dict: A dict of samples (unused).

        Returns:
            ``(space, optimizer, accepted)``: ``accepted`` is the line search's
            :class:`~.line_search.LineSearchResult` (its ``value``, ``grad``,
            ``aux`` and ``done``), or None for a rule that evaluates nowhere.
        """
        del sample_dict
        active_params, frozen_params = self.partition(space)
        theta, unravel = scimba.ravel(active_params)
        return self._step(theta, unravel, frozen_params, gradient, value, evaluate, aux)

    def _step(
        self,
        theta: NDARRAY_TYPE,
        unravel: Callable,
        frozen_params: Any,
        gradient: NDARRAY_TYPE,
        value: NDARRAY_TYPE | None,
        evaluate: Callable,
        aux: Any,
    ) -> tuple[AbstractApproxSpace, AbstractOptimizer, Any]:
        """Run the rule, handing it what the caller already knows."""
        rule_owner = copy.copy(self)
        rule_owner._known_value = value
        rule_owner._known_aux = aux
        rule_owner._accepted = None
        updates, new_state = rule_owner._rule(
            theta, gradient, self.state, unravel, evaluate
        )
        # A rule may compute in float64 under x64 (see NOTES.md): the new point
        # keeps the parameters' dtype, which `unravel` does not restore.
        new_theta = (theta + updates).astype(theta.dtype)
        new_space = self.combine(unravel(new_theta), frozen_params)
        new_optimizer = copy.copy(self)
        new_optimizer.state = new_state
        return new_space, new_optimizer, rule_owner._accepted

    def _value_at(
        self, theta: NDARRAY_TYPE, value_and_grad_fn: Callable
    ) -> NDARRAY_TYPE:
        """The loss at ``theta``: handed over by the caller, or evaluated."""
        known = getattr(self, "_known_value", None)
        if known is not None:
            return known
        return value_and_grad_fn(theta)[0]


class ScimbaAdamW(AbstractNativeOptimizer):
    """Adam with decoupled weight decay.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``learning_rate`` (1e-3), ``b1`` (0.9), ``b2`` (0.999),
            ``eps`` (1e-8), ``weight_decay`` (1e-4), ``schedule`` (see
            :mod:`.schedules`; constant by default).
    """

    learning_rate: float
    b1: float
    b2: float
    eps: float
    weight_decay: float
    schedule: Any

    def _configure(self, **kwargs: Any) -> None:
        self.learning_rate = float(kwargs.pop("learning_rate", 1e-3))
        self.b1 = float(kwargs.pop("b1", 0.9))
        self.b2 = float(kwargs.pop("b2", 0.999))
        self.eps = float(kwargs.pop("eps", 1e-8))
        self.weight_decay = float(kwargs.pop("weight_decay", 1e-4))
        self.schedule = kwargs.pop("schedule", ConstantSchedule())

    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        return {
            "count": scimba.xp.zeros((), dtype=scimba.xp.int32),
            "mu": scimba.xp.zeros_like(theta),
            "nu": scimba.xp.zeros_like(theta),
        }

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn=None):
        del unravel, value_and_grad_fn
        count = state["count"] + 1
        mu = self.b1 * state["mu"] + (1.0 - self.b1) * gradient
        nu = self.b2 * state["nu"] + (1.0 - self.b2) * scimba.xp.square(gradient)
        # Bias correction of the zero-initialised moments.
        mu_hat = mu / (1.0 - self.b1**count)
        nu_hat = nu / (1.0 - self.b2**count)
        # Decoupled decay: outside the sqrt(nu) division.
        direction = (
            mu_hat / (scimba.xp.sqrt(nu_hat) + self.eps) + self.weight_decay * theta
        )
        rate = self.learning_rate * self.schedule(count)
        return -rate * direction, {"count": count, "mu": mu, "nu": nu}


class ScimbaMuon(AbstractNativeOptimizer):
    """Muon: momentum orthogonalised by Newton-Schulz, with an AdamW fallback.

    2-D parameters follow the orthogonal factor of their momentum buffer; the
    other leaves use AdamW. Muon takes a larger learning rate than Adam.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``learning_rate`` (2e-2), ``momentum`` (0.95), ``nesterov``
            (True), ``ns_steps`` (5), plus ``b1``/``b2``/``eps``/
            ``weight_decay`` for the non-matrix fallback, and ``schedule`` as
            in :class:`ScimbaAdamW` (applied to both rules).
    """

    learning_rate: float
    momentum: float
    nesterov: bool
    ns_steps: int
    b1: float
    b2: float
    eps: float
    weight_decay: float
    schedule: Any

    def _configure(self, **kwargs: Any) -> None:
        self.learning_rate = float(kwargs.pop("learning_rate", 2e-2))
        self.momentum = float(kwargs.pop("momentum", 0.95))
        self.nesterov = bool(kwargs.pop("nesterov", True))
        self.ns_steps = int(kwargs.pop("ns_steps", 5))
        self.b1 = float(kwargs.pop("b1", 0.9))
        self.b2 = float(kwargs.pop("b2", 0.999))
        self.eps = float(kwargs.pop("eps", 1e-8))
        self.weight_decay = float(kwargs.pop("weight_decay", 0.0))
        self.schedule = kwargs.pop("schedule", ConstantSchedule())

    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        # `mu`: momentum (matrices) or Adam's first moment; `nu`: Adam's second.
        return {
            "count": scimba.xp.zeros((), dtype=scimba.xp.int32),
            "mu": scimba.xp.zeros_like(theta),
            "nu": scimba.xp.zeros_like(theta),
        }

    @staticmethod
    def _is_matrix(leaf: NDARRAY_TYPE) -> bool:
        """Whether Muon's orthogonalisation applies to this leaf."""
        return leaf.ndim == 2 and min(leaf.shape) >= 2

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn=None):
        del value_and_grad_fn
        count = state["count"] + 1
        rate = self.learning_rate * self.schedule(count)
        params = scimba.tree_util.tree_leaves(unravel(theta))
        grads = scimba.tree_util.tree_leaves(unravel(gradient))
        mus = scimba.tree_util.tree_leaves(unravel(state["mu"]))
        nus = scimba.tree_util.tree_leaves(unravel(state["nu"]))
        treedef = scimba.tree_util.tree_structure(unravel(theta))

        updates, new_mus, new_nus = [], [], []
        for param, grad, mu, nu in zip(params, grads, mus, nus):
            if self._is_matrix(grad):
                buffer = self.momentum * mu + grad
                # Nesterov: one momentum step ahead, as the reference Muon.
                direction = grad + self.momentum * buffer if self.nesterov else buffer
                step = orthogonalise(direction, self.ns_steps)
                # Shape scaling of the unit-singular-value step.
                scale = scimba.xp.sqrt(max(1.0, grad.shape[0] / grad.shape[1]))
                updates.append(-rate * scale * step)
                new_mus.append(buffer)
                new_nus.append(nu)
            else:
                mu_next = self.b1 * mu + (1.0 - self.b1) * grad
                nu_next = self.b2 * nu + (1.0 - self.b2) * scimba.xp.square(grad)
                mu_hat = mu_next / (1.0 - self.b1**count)
                nu_hat = nu_next / (1.0 - self.b2**count)
                direction = mu_hat / (scimba.xp.sqrt(nu_hat) + self.eps)
                updates.append(-rate * (direction + self.weight_decay * param))
                new_mus.append(mu_next)
                new_nus.append(nu_next)

        flat = lambda leaves: scimba.ravel(  # noqa: E731
            scimba.tree_util.tree_unflatten(treedef, leaves)
        )[0]
        return flat(updates), {
            "count": count,
            "mu": flat(new_mus),
            "nu": flat(new_nus),
        }


class ScimbaAdam(ScimbaAdamW):
    """Adam: :class:`ScimbaAdamW` with the decoupled decay switched off.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: As :class:`ScimbaAdamW`, but ``weight_decay`` defaults to 0.
    """

    def _configure(self, **kwargs: Any) -> None:
        kwargs.setdefault("weight_decay", 0.0)
        super()._configure(**kwargs)


class ScimbaMomentum(AbstractNativeOptimizer):
    """Heavy-ball momentum.

    ``v <- b1 * v + eta * grad R(theta)``, then ``theta <- theta - eta * v``
    (Keras's momentum with a learning rate ``eta^2``).

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``learning_rate`` (``eta``, 1.0), ``b1`` (0.9), and
            ``schedule`` as in :class:`ScimbaAdamW`.

    Raises:
        ValueError: ``b1`` is not in ``[0, 1[``.
    """

    learning_rate: float
    b1: float
    schedule: Any

    def _configure(self, **kwargs: Any) -> None:
        self.learning_rate = float(kwargs.pop("learning_rate", 1.0))
        self.b1 = float(kwargs.pop("b1", 0.9))
        self.schedule = kwargs.pop("schedule", ConstantSchedule())
        if not 0.0 <= self.b1 < 1.0:
            raise ValueError(f"b1 must lie in [0, 1[, got {self.b1}")

    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        return {
            "count": scimba.xp.zeros((), dtype=scimba.xp.int32),
            "velocity": scimba.xp.zeros_like(theta),
        }

    def _momentum_step(
        self, velocity: NDARRAY_TYPE, gradient: NDARRAY_TYPE, eta: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        """One momentum step at step size ``eta``."""
        new_velocity = self.b1 * velocity + eta * gradient
        return -eta * new_velocity, new_velocity

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn=None):
        del theta, unravel, value_and_grad_fn
        count = state["count"] + 1
        eta = self.learning_rate * self.schedule(count)
        update, velocity = self._momentum_step(state["velocity"], gradient, eta)
        return update, {"count": count, "velocity": velocity}


class ScimbaLcMomentum(ScimbaMomentum):
    r"""Momentum with its step chosen by a Lyapunov line search (LC).

    [Bensaid Poette Turpault 2024]. With ``V = R(theta) + |v|^2 / 2``, a trial
    is accepted if ``V_{n+1} - V_n <= -lambda (1 - b1) |v_n|^2``; the search
    starts at ``f2`` times the previous step and divides by ``f1``.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``learning_rate`` (``eta0``, the initial step, 1.0),
            ``b1`` (0.9), ``dissipation`` (``lambda``, 0.5), ``f1`` (shrink
            factor, 2), ``f2`` (growth factor, 1e4), ``eta_min`` (1e-20),
            ``max_trials`` (200).

    Raises:
        ValueError: ``f1`` or ``f2`` is not above 1, ``dissipation`` is
            negative, or ``b1`` is not in ``[0, 1[``.
    """

    dissipation: float
    f1: float
    f2: float
    eta_min: float
    max_trials: int

    #: Defaults of the two factors, overridden by the LCD variant.
    _default_f1: float = 2.0
    _default_f2: float = 1e4

    def _configure(self, **kwargs: Any) -> None:
        self.dissipation = float(kwargs.pop("dissipation", 0.5))
        self.f1 = float(kwargs.pop("f1", self._default_f1))
        self.f2 = float(kwargs.pop("f2", self._default_f2))
        self.eta_min = float(kwargs.pop("eta_min", 1e-20))
        self.max_trials = int(kwargs.pop("max_trials", 200))
        super()._configure(**kwargs)
        if self.f1 <= 1.0 or self.f2 <= 1.0:
            raise ValueError(f"f1 and f2 must be > 1, got {self.f1} and {self.f2}")
        if self.dissipation < 0.0:
            raise ValueError(f"dissipation must be >= 0, got {self.dissipation}")

    def _initial_eta(self) -> float:
        """The step stored before the first epoch."""
        return self.learning_rate

    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        # `n_trials`: loss evaluations of the search since the start.
        return super()._init_state(theta) | {
            "n_trials": scimba.xp.zeros((), dtype=scimba.xp.int32),
            "eta": scimba.xp.asarray(self._initial_eta(), dtype=theta.dtype),
        }

    def _make_trial(
        self,
        theta: NDARRAY_TYPE,
        gradient: NDARRAY_TYPE,
        velocity: NDARRAY_TYPE,
        value_and_grad_fn: Callable[[NDARRAY_TYPE], tuple[Any, ...]],
    ) -> Callable[[NDARRAY_TYPE], tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]]:
        """The trial step and its acceptance test, at a given ``eta``."""
        loss = self._value_at(theta, value_and_grad_fn)
        energy = loss + 0.5 * scimba.xp.vdot(velocity, velocity)
        bound = -self.dissipation * (1.0 - self.b1) * scimba.xp.vdot(velocity, velocity)

        def trial(eta):
            update, new_velocity = self._momentum_step(velocity, gradient, eta)
            # `[0]`: the evaluation may also return a warm state.
            new_loss = value_and_grad_fn(theta + update)[0]
            new_energy = new_loss + 0.5 * scimba.xp.vdot(new_velocity, new_velocity)
            # Written as "<=" so that a NaN energy counts as rejected.
            return update, new_velocity, new_energy - energy <= bound

        return trial

    def _search(
        self,
        trial: Callable[
            [NDARRAY_TYPE], tuple[NDARRAY_TYPE, NDARRAY_TYPE, NDARRAY_TYPE]
        ],
        eta: NDARRAY_TYPE,
    ) -> tuple[NDARRAY_TYPE, ...]:
        """Divide ``eta`` by ``f1`` from ``f2 * eta`` until a trial passes."""

        def keep_searching(carry):
            eta, _, _, accepted, n_trials = carry
            return (
                scimba.xp.logical_not(accepted)
                & (eta > self.eta_min)
                & (n_trials < self.max_trials)
            )

        def shrink(carry):
            eta, _, _, _, n_trials = carry
            eta = eta / self.f1
            return (eta, *trial(eta), n_trials + 1)

        eta = self.f2 * eta
        return scimba.lax.while_loop(
            keep_searching,
            shrink,
            (eta, *trial(eta), scimba.xp.ones((), scimba.xp.int32)),
        )

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn):
        del unravel
        velocity = state["velocity"]
        trial = self._make_trial(theta, gradient, velocity, value_and_grad_fn)
        eta, update, new_velocity, accepted, n_trials = self._search(
            trial, state["eta"]
        )
        return (
            scimba.xp.where(accepted, update, scimba.xp.zeros_like(update)),
            {
                "count": state["count"] + 1,
                "velocity": scimba.xp.where(accepted, new_velocity, velocity),
                "n_trials": state["n_trials"] + n_trials,
                "eta": eta,
            },
        )


class ScimbaLcdMomentum(ScimbaLcMomentum):
    """Momentum with its step chosen by a Lyapunov line search and bisection (LCD).

    [Bensaid Poette Turpault 2024]. The search of :class:`ScimbaLcMomentum`,
    refined by ``p - 1`` bisections in ``log10``, ``p = int(log10(f2) / log10(f1))``.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: As :class:`ScimbaLcMomentum`, with ``f1`` (30) and ``f2``
            (1e6) as defaults.
    """

    _default_f1: float = 30.0
    _default_f2: float = 1e6

    def _initial_eta(self) -> float:
        return self.learning_rate / self.f2

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn):
        del unravel
        velocity = state["velocity"]
        trial = self._make_trial(theta, gradient, velocity, value_and_grad_fn)
        eta, update, new_velocity, accepted, n_trials = self._search(
            trial, state["eta"]
        )
        n_bisections = int(math.log10(self.f2) / math.log10(self.f1)) - 1

        def bisect(carry):
            def body(_, inner):
                accepted_log, rejected_log, update, new_velocity = inner
                middle = 0.5 * (accepted_log + rejected_log)
                trial_update, trial_velocity, ok = trial(10.0**middle)
                return (
                    scimba.xp.where(ok, middle, accepted_log),
                    scimba.xp.where(ok, rejected_log, middle),
                    scimba.xp.where(ok, trial_update, update),
                    scimba.xp.where(ok, trial_velocity, new_velocity),
                )

            eta, update, new_velocity = carry
            log_eta = scimba.xp.log10(eta)
            accepted_log, _, update, new_velocity = scimba.lax.fori_loop(
                0,
                n_bisections,
                body,
                (log_eta, log_eta + math.log10(self.f1), update, new_velocity),
            )
            return 10.0**accepted_log, update, new_velocity

        # Refine only a step accepted after at least one rejection.
        refine = accepted & (n_trials > 1)
        eta, update, new_velocity = scimba.lax.cond(
            refine, bisect, lambda carry: carry, (eta, update, new_velocity)
        )
        n_trials = n_trials + scimba.xp.where(refine, n_bisections, 0)
        return (
            scimba.xp.where(accepted, update, scimba.xp.zeros_like(update)),
            {
                "count": state["count"] + 1,
                "velocity": scimba.xp.where(accepted, new_velocity, velocity),
                "n_trials": state["n_trials"] + n_trials,
                "eta": eta,
            },
        )


class ScimbaSsBfgs(AbstractNativeOptimizer):
    """Self-scaled BFGS, with the strong-Wolfe search of :mod:`.line_search`.

    The BFGS update is scaled by ``1/tau_k``. ``hk`` is dense,
    ``(n_theta, n_theta)``: for small parameter counts.

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``wolfe_c1`` (1e-4), ``wolfe_c2`` (0.9),
            ``max_linesearch_steps`` (25), ``scale_init_precond`` (False): the
            first direction scaled by ``min(1, 1/||g||)`` and ``H_0`` replaced
            by ``(y . s) / (y . y) I`` before the first update (Nocedal and
            Wright, eq. 6.20), as :class:`ScimbaLBfgs` does. Off, the first
            step is ``-g`` itself: for a gradient of large norm the line
            search starts very far (see the optimizers NOTES).
    """

    #: Whether to use the SS-Broyden variant of the update; see
    #: :class:`ScimbaSsBroyden`.
    broyden: bool = False

    wolfe_c1: float
    wolfe_c2: float
    max_linesearch_steps: int
    scale_init_precond: bool

    def _configure(self, **kwargs: Any) -> None:
        self.wolfe_c1 = float(kwargs.pop("wolfe_c1", 1e-4))
        self.wolfe_c2 = float(kwargs.pop("wolfe_c2", 0.9))
        self.max_linesearch_steps = int(kwargs.pop("max_linesearch_steps", 25))
        self.scale_init_precond = bool(kwargs.pop("scale_init_precond", False))

    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        return {
            "count": scimba.xp.zeros((), dtype=scimba.xp.int32),
            "hk": scimba.xp.eye(theta.shape[0], dtype=theta.dtype),
        }

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn):
        del unravel
        hessian = state["hk"]
        direction = -hessian @ gradient
        first = state["count"] == 0
        if self.scale_init_precond:
            capped = scimba.xp.minimum(1.0, 1.0 / scimba.xp.linalg.norm(gradient))
            direction = scimba.xp.where(first, capped * direction, direction)
        value = self._value_at(theta, value_and_grad_fn)

        search = strong_wolfe_line_search(
            value_and_grad_fn,
            theta,
            direction,
            value,
            gradient,
            c1=self.wolfe_c1,
            c2=self.wolfe_c2,
            max_steps=self.max_linesearch_steps,
            aux=getattr(self, "_known_aux", None),
        )
        self._accepted = search
        step, alpha, gradient_next = search.step, search.alpha, search.grad

        y_k = gradient_next - gradient
        if self.scale_init_precond:
            # H_0 = (y . s) / (y . y) I before the first update (eq. 6.20).
            y_y = y_k @ y_k
            gamma = scimba.xp.where(y_y > 0.0, (y_k @ step) / y_y, 1.0)
            hessian = scimba.xp.where(first & (gamma > 0.0), gamma * hessian, hessian)
        h_y = hessian @ y_k
        y_h_y = y_k @ h_y
        y_s = y_k @ step
        s_g = step @ gradient
        v_k = scimba.xp.sqrt(y_h_y) * (step / y_s - h_y / y_h_y)

        tau_k = scimba.xp.minimum(
            scimba.xp.asarray(1.0, dtype=theta.dtype), -y_s / (alpha * s_g)
        )
        phi_k = scimba.xp.asarray(1.0, dtype=theta.dtype)

        if self.broyden:
            b_k = -alpha * s_g / y_s
            h_k = y_h_y / y_s
            a_k = h_k * b_k - 1.0
            c_k = scimba.xp.sqrt(a_k / (a_k + 1.0))
            rho_minus = scimba.xp.minimum(
                scimba.xp.asarray(1.0, dtype=theta.dtype), h_k * (1 - c_k)
            )
            theta_minus = (rho_minus - 1) / a_k
            theta_plus = 1.0 / rho_minus
            th_k = scimba.xp.maximum(
                theta_minus, scimba.xp.minimum(theta_plus, (1.0 - b_k) / b_k)
            )
            sigma_k = 1 + a_k * th_k
            sigma_pow = sigma_k ** (-1 / (theta.shape[0] - 1))
            tau_k = scimba.xp.where(
                th_k > 0,
                tau_k * scimba.xp.minimum(sigma_pow, 1.0 / th_k),
                scimba.xp.minimum(tau_k * sigma_pow, sigma_k),
            )
            phi_k = (1 - th_k) / (1.0 + a_k * th_k)

        hessian_next = (1.0 / tau_k) * (
            hessian
            - scimba.xp.outer(h_y, h_y) / y_h_y
            + phi_k * scimba.xp.outer(v_k, v_k)
        ) + scimba.xp.outer(step, step) / y_s

        # `y_s <= 0` skips the Hessian update; the step is kept.
        curvature_ok = y_s > 0.0
        return (
            step,
            {
                "count": state["count"] + 1,
                "hk": scimba.xp.where(curvature_ok, hessian_next, hessian),
            },
        )

    def restarted(self, state: dict, theta: NDARRAY_TYPE) -> "ScimbaSsBfgs":
        """This optimizer resuming from ``state`` (another run's) at ``theta``.

        The inverse Hessian of that run is kept (and its step count, so the
        first-step scaling of ``scale_init_precond`` does not apply again):
        the line search of a new stage of a continuation starts from that
        curvature instead of from ``-g``.

        Args:
            state: The ``state`` of an SS-BFGS over the same parameters.
            theta: The flat parameters to resume from (unused: the dense
                inverse Hessian needs no previous point).

        Returns:
            A copy carrying the state.
        """
        del theta
        out = copy.copy(self)
        out.state = dict(state)
        return out


class ScimbaSsBroyden(ScimbaSsBfgs):
    """Self-scaled Broyden: :class:`ScimbaSsBfgs` with the Broyden-class update.

    Args:
        space: See :class:`ScimbaSsBfgs`.
        losses_function: See :class:`ScimbaSsBfgs`.
        partition: See :class:`ScimbaSsBfgs`.
        combine: See :class:`ScimbaSsBfgs`.
        **kwargs: See :class:`ScimbaSsBfgs`.
    """

    broyden: bool = True


def _two_loop_recursion(
    gradient: NDARRAY_TYPE,
    s_memory: NDARRAY_TYPE,
    y_memory: NDARRAY_TYPE,
    rho_memory: NDARRAY_TYPE,
    identity_scale: NDARRAY_TYPE,
    memory_idx: NDARRAY_TYPE,
) -> NDARRAY_TYPE:
    """Multiply a vector by the L-BFGS inverse-Hessian approximation."""
    memory_size = rho_memory.shape[0]
    indices = (memory_idx + scimba.xp.arange(memory_size)) % memory_size

    def backward(vec, idx):
        alpha = rho_memory[idx] * scimba.xp.vdot(s_memory[idx], vec)
        return vec - alpha * y_memory[idx], alpha

    vec, alphas = scimba.lax.scan(backward, gradient, indices, reverse=True)
    vec = identity_scale * vec

    def forward(vec, idx_and_alpha):
        idx, alpha = idx_and_alpha
        beta = rho_memory[idx] * scimba.xp.vdot(y_memory[idx], vec)
        return vec + (alpha - beta) * s_memory[idx], beta

    vec, _ = scimba.lax.scan(forward, vec, (indices, alphas))
    return vec


class ScimbaLBfgs(AbstractNativeOptimizer):
    """Limited-memory BFGS, with the strong-Wolfe search of :mod:`.line_search`.

    Two-loop recursion over ``2 m`` stored vectors, ``gamma_k = (y . s) / (y . y)``,
    first step scaled by ``min(1, 1/||g||)`` (as ``optax.lbfgs``).

    Args:
        space: See :class:`AbstractNativeOptimizer`.
        losses_function: See :class:`AbstractNativeOptimizer`.
        partition: See :class:`AbstractNativeOptimizer`.
        combine: See :class:`AbstractNativeOptimizer`.
        **kwargs: ``memory_size`` (10), ``scale_init_precond`` (True),
            ``learning_rate`` (None), ``wolfe_c1`` (1e-4), ``wolfe_c2`` (0.9),
            ``max_linesearch_steps`` (20). The defaults are optax's.
    """

    memory_size: int
    scale_init_precond: bool
    learning_rate: float | None
    wolfe_c1: float
    wolfe_c2: float
    max_linesearch_steps: int

    def _configure(self, **kwargs: Any) -> None:
        self.memory_size = int(kwargs.pop("memory_size", 10))
        self.scale_init_precond = bool(kwargs.pop("scale_init_precond", True))
        # Scales the direction before the line search; None means 1.
        rate = kwargs.pop("learning_rate", None)
        self.learning_rate = None if rate is None else float(rate)
        self.wolfe_c1 = float(kwargs.pop("wolfe_c1", 1e-4))
        self.wolfe_c2 = float(kwargs.pop("wolfe_c2", 0.9))
        # optax.lbfgs's default.
        self.max_linesearch_steps = int(kwargs.pop("max_linesearch_steps", 20))

    def _init_state(self, theta: NDARRAY_TYPE) -> dict[str, NDARRAY_TYPE]:
        shape = (self.memory_size, theta.shape[0])
        return {
            "count": scimba.xp.zeros((), dtype=scimba.xp.int32),
            "prev_theta": scimba.xp.zeros_like(theta),
            "prev_grad": scimba.xp.zeros_like(theta),
            "s_memory": scimba.xp.zeros(shape, dtype=theta.dtype),
            "y_memory": scimba.xp.zeros(shape, dtype=theta.dtype),
            "rho_memory": scimba.xp.zeros(self.memory_size, dtype=theta.dtype),
            "scale": scimba.xp.ones((), dtype=theta.dtype),
        }

    def _rule(self, theta, gradient, state, unravel, value_and_grad_fn):
        del unravel
        count = state["count"]
        memory_idx = count % self.memory_size
        prev_idx = (count - 1) % self.memory_size

        # The pair of the previous step goes to the previous slot.
        s_k = theta - state["prev_theta"]
        y_k = gradient - state["prev_grad"]
        s_dot_y = scimba.xp.vdot(s_k, y_k)
        rho_k = scimba.xp.where(s_dot_y == 0.0, 0.0, 1.0 / s_dot_y)

        # No step yet at count == 0: an inert slot.
        first = count == 0
        s_k = scimba.xp.where(first, scimba.xp.zeros_like(s_k), s_k)
        y_k = scimba.xp.where(first, scimba.xp.zeros_like(y_k), y_k)
        rho_k = scimba.xp.where(first, scimba.xp.zeros_like(rho_k), rho_k)
        # A restart on another objective (:meth:`restarted`): the point has
        # not moved, the memory is kept as it is and so is the scaling.
        kept = (~first) & (scimba.xp.vdot(s_k, s_k) == 0.0)

        def stored(memory, pair):
            return scimba.xp.where(kept, memory, scimba.at(memory)[prev_idx].set(pair))

        s_memory = stored(state["s_memory"], s_k)
        y_memory = stored(state["y_memory"], y_k)
        rho_memory = stored(state["rho_memory"], rho_k)

        if self.scale_init_precond:
            y_dot_y = scimba.xp.vdot(y_k, y_k)
            identity_scale = scimba.xp.where(y_dot_y > 0.0, s_dot_y / y_dot_y, 1.0)
            # First step only: cap at the unit ball.
            capped = scimba.xp.minimum(1.0, 1.0 / scimba.xp.linalg.norm(gradient))
            identity_scale = scimba.xp.where(first, capped, identity_scale)
            identity_scale = scimba.xp.where(kept, state["scale"], identity_scale)
        else:
            identity_scale = scimba.xp.ones((), dtype=theta.dtype)

        direction = -_two_loop_recursion(
            gradient, s_memory, y_memory, rho_memory, identity_scale, memory_idx
        )
        if self.learning_rate is not None:
            direction = self.learning_rate * direction

        value = self._value_at(theta, value_and_grad_fn)
        search = strong_wolfe_line_search(
            value_and_grad_fn,
            theta,
            direction,
            value,
            gradient,
            c1=self.wolfe_c1,
            c2=self.wolfe_c2,
            max_steps=self.max_linesearch_steps,
            aux=getattr(self, "_known_aux", None),
        )
        self._accepted = search

        return (
            search.step,
            {
                "count": count + 1,
                "prev_theta": theta,
                "prev_grad": gradient,
                "s_memory": s_memory,
                "y_memory": y_memory,
                "rho_memory": rho_memory,
                "scale": scimba.xp.asarray(identity_scale, dtype=theta.dtype),
            },
        )

    def restarted(self, state: dict, theta: NDARRAY_TYPE) -> "ScimbaLBfgs":
        """This optimizer resuming from ``state`` (another run's) at ``theta``.

        The curvature pairs and the scaling of that run are kept; the first
        step stores no pair (the objective may have changed: a new stage of a
        continuation, a frequency added to an inversion) and the line search
        starts from that curvature instead of a gradient step of length
        ``min(1, 1/||g||)``.

        Args:
            state: The ``state`` of an L-BFGS over the same parameters.
            theta: The flat parameters to resume from.

        Returns:
            A copy carrying the state.
        """
        out = copy.copy(self)
        out.state = dict(state)
        out.state["prev_theta"] = scimba.xp.asarray(theta)
        return out


#: The rules above, by the name a projector's ``optimizer=`` argument takes.
NATIVE_OPTIMIZERS: dict[str, type[AbstractNativeOptimizer]] = {
    "Adam": ScimbaAdam,
    "AdamW": ScimbaAdamW,
    "Muon": ScimbaMuon,
    "Momentum": ScimbaMomentum,
    "LC-Momentum": ScimbaLcMomentum,
    "LCD-Momentum": ScimbaLcdMomentum,
    "L-BFGS": ScimbaLBfgs,
    "SS-BFGS": ScimbaSsBfgs,
    "SS-Broyden": ScimbaSsBroyden,
}
