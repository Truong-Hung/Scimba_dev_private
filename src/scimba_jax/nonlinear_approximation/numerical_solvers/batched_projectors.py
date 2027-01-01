"""Shared base of the projectors that train one model over a family of problems.

The loss of such a projector is a double integral, ``E_s int_Omega l(r_s(x))``:
over the law of the problems ``s`` (input functions, parameters, physical
models) and over the points ``x`` (or nodes, or DOFs) of each problem. Two
projectors differ by the spatial nature of the output only:

* :class:`~...discrete_batched_projectors.DiscreteBatchedProjector`: the model
  returns the whole field on fixed nodes, DOFs or a grid in one call;
* :class:`~...continuous_batched_projectors.ContinuousBatchedProjector`: the
  solution is evaluated at any ``x``, sampled per step.

What does not depend on that nature lives here: the loss composition, the
partition of the trainable parameters, the optimizer choice (native optimizers
and ENG, MFENG, ANaGRAM on the rows ``(s, i)``), the epoch loop with the best
iterate, the rebuild of the projector after training, save and load.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any, Callable

from tqdm import tqdm

import scimba
from scimba_common.environment import (
    get_static_terminal_width,
    is_static_width_environment,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    PHYSICS_OPTIMIZERS,
    _LossesCheckpoint,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    LOSS_VALUE_TYPE,
    LOSSES_DICT_TYPE,
    ProjectorLosses,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    NATIVE_OPTIMIZERS,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

KEY_TYPE = scimba.xp.ndarray

#: The physics optimizers that read their rows through a row provider
#: ``(s, i)`` (``PhysicNOResidualRows`` or ``DiscreteResidualRows``).
#: DSGNAR reads the evaluator's per-label internals and the RATATAM family its
#: own residual structure: not wired.
BATCHED_PHYSICS_OPTIMIZERS = ("ENG", "MFENG", "ANaGRAM")


#: Where the rows drawn for one step travel in the packed sample dict (see
#: ``points_per_model`` and ``nodes_per_sample``): ``{label: (S, n) int indices}``.
ROW_INDICES_KEY = "__row_indices__"


def draw_rows_without_replacement(
    key: KEY_TYPE, n_samples: int, n_all: int, n: int
) -> tuple[KEY_TYPE, Any]:
    """``n`` of ``n_all`` rows per sample, uniformly without replacement.

    The mechanism shared by the row subsampling of both projectors (points of
    a model, nodes of a field): independent draws per sample, one split of the
    key per call.

    Args:
        key: the random generator state,
        n_samples: the number of samples (models) of the step,
        n_all: the rows available to each sample,
        n: the rows drawn for each sample.

    Returns:
        ``(key, indices)``, indices of shape ``(n_samples, n)``.
    """
    key, label_key = scimba.random.split(key)
    keys = scimba.random.split(label_key, n_samples)
    indices = scimba.vmap(
        lambda k, n_all=n_all, n=n: scimba.random.permutation(k, n_all)[:n]
    )(keys)
    return key, indices


#: The class attribute a model sets to ``False`` when its forward pass holds an
#: operation without a forward-mode rule (a solve differentiated by a
#: ``custom_vjp``, as ``GalerkinSolverOperator``): the Jacobian of its rows is
#: then always taken in reverse mode.
FORWARD_MODE_ATTRIBUTE = "supports_forward_mode"

#: What the backends say when forward mode meets a function that only has a
#: reverse rule (JAX: ``custom_vjp``; torch: an ``autograd.Function`` without
#: ``jvp``).
_FORWARD_MODE_REFUSALS = (
    "can't apply forward-mode autodiff",
    "jvp is not implemented",
    "forward ad",
    "forward-mode ad",
)


def supports_forward_mode(model: Any) -> bool:
    """Whether the rows of ``model`` may be differentiated in forward mode.

    False when ``model``, one of the models it holds (``models``, an
    approximation space) or the operator it wraps (``operator``, a
    ``GridEvaluation``) declares :data:`FORWARD_MODE_ATTRIBUTE` false.

    Args:
        model: the trained object (a space, an operator).

    Returns:
        ``True`` unless something declares otherwise.
    """
    todo, seen = [model], set()
    while todo:
        obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if getattr(obj, FORWARD_MODE_ATTRIBUTE, True) is False:
            return False
        todo.extend(getattr(obj, "models", None) or ())
        inner = getattr(obj, "operator", None)
        if inner is not None:
            todo.append(inner)
    return True


def is_forward_mode_refusal(error: BaseException) -> bool:
    """Whether ``error`` is a backend refusing forward mode on a reverse-only rule.

    Args:
        error: the exception raised while tracing a ``jacfwd``.

    Returns:
        ``True`` for the backends' "no forward rule" errors only.
    """
    if not isinstance(error, (TypeError, RuntimeError, NotImplementedError)):
        return False
    message = str(error).lower()
    return any(text in message for text in _FORWARD_MODE_REFUSALS)


def rows_jacobian(
    compute: Callable[[Callable], Any], n_theta: int, n_rows: int, model: Any
) -> Any:
    """``compute(jac_fn)`` with the cheaper Jacobian mode that works.

    Forward mode when ``n_theta`` is at most the rows of one model and the
    model does not declare otherwise (:func:`supports_forward_mode`), reverse
    mode otherwise; and reverse mode again if forward mode is refused while
    tracing (a ``custom_vjp`` nobody declared), so no model has to know this
    rule to be trained.

    Args:
        compute: ``jac_fn -> result``, the per-model Jacobian vmapped over the
            models, ``jac_fn`` being ``scimba.jacfwd`` or ``scimba.jacrev``.
        n_theta: the number of trained parameters.
        n_rows: the rows of one model (one sample).
        model: the trained object.

    Returns:
        What ``compute`` returns.

    Raises:
        Exception: Any error of ``compute`` other than a forward-mode refusal.
    """
    if n_theta > n_rows or not supports_forward_mode(model):
        return compute(scimba.jacrev)
    try:
        return compute(scimba.jacfwd)
    except Exception as error:  # noqa: BLE001 (filtered just below)
        if not is_forward_mode_refusal(error):
            raise
        return compute(scimba.jacrev)


class AbstractBatchedProjector(_LossesCheckpoint, ScimbaPytree):
    """Common part of the discrete and continuous batched projectors.

    Concrete classes declare their own fields (the pytree classification is
    per class), call :meth:`_init_losses` and :meth:`_build_optimizer` from
    their constructor and implement :meth:`_state_name`.
    """

    def _state_name(self) -> str:
        """Name of the attribute holding the trained object.

        Returns:
            ``"space"`` or ``"operator"``.

        Raises:
            NotImplementedError: always, in the base class.
        """
        raise NotImplementedError

    def _init_losses(self, losses: LOSSES_DICT_TYPE, kwargs: dict) -> None:
        """Set ``losses``, ``partition``, ``combine`` (popped from ``kwargs``).

        Args:
            losses: the losses by label,
            kwargs: the keyword arguments of the constructor (modified).
        """
        self.losses = ProjectorLosses(losses)
        self.partition = kwargs.pop("partition", auto_partition)
        self.combine = kwargs.pop("combine", auto_combine)

    def _init_state(self) -> None:
        """Set ``best_loss`` and ``key`` at their initial values."""
        self.best_loss = self.losses.get_infinity_losses()
        self.key = scimba.random.key(0)

    def _build_optimizer(
        self,
        optimizer: str | AbstractOptimizer,
        state: Any,
        losses_function: Callable,
        packed_losses_function: Callable,
        rows_factory: Callable[[], Any],
        kwargs: dict,
    ) -> AbstractOptimizer:
        """The optimizer, from its name (or a ready-made instance).

        Args:
            optimizer: a key of ``NATIVE_OPTIMIZERS`` or of
                ``BATCHED_PHYSICS_OPTIMIZERS``, or an optimizer instance,
            state: the trained object (space or operator),
            losses_function: the loss for the native optimizers,
            packed_losses_function: the loss ``(state, sample_dict)`` of the
                physics optimizers,
            rows_factory: builds the row provider, called for ENG and co. only,
            kwargs: options handed to the optimizer.

        Returns:
            the optimizer.

        Raises:
            NotImplementedError: the name is not available.
        """
        if not isinstance(optimizer, str):
            warnings.warn("Custom optimizer used. Use at your own risk.")
            return optimizer
        if optimizer in NATIVE_OPTIMIZERS:
            return NATIVE_OPTIMIZERS[optimizer](
                state, losses_function, self.partition, self.combine, **kwargs
            )
        if optimizer in BATCHED_PHYSICS_OPTIMIZERS:
            return PHYSICS_OPTIMIZERS[optimizer](
                state,
                packed_losses_function,
                rows_factory(),
                self.losses,
                self.partition,
                self.combine,
                **kwargs,
            )
        raise NotImplementedError(
            f"unknown or unavailable optimizer {optimizer!r}, expected one of "
            f"{sorted(NATIVE_OPTIMIZERS)} or {BATCHED_PHYSICS_OPTIMIZERS}"
        )

    def _run_epochs(
        self,
        step: Callable,
        state: Any,
        optimizer: AbstractOptimizer,
        key: KEY_TYPE,
        n_epochs: int,
        verbose: bool,
        tqdm_position: int = 0,
        tqdm_desc: str = "Training",
        tqdm_leave: bool = True,
    ) -> tuple[KEY_TYPE, AbstractBatchedProjector]:
        """The epoch loop, with the best iterate, and the trained projector.

        Args:
            step: ``step(state, key, optimizer) -> (loss, state, key, optimizer)``,
            state: the initial object to train (already weak-type stripped),
            optimizer: the optimizer (already weak-type stripped),
            key: the random generator state,
            n_epochs: the number of steps,
            verbose: whether to print each new best loss,
            tqdm_position: the progress bar's position,
            tqdm_desc: the progress bar's description,
            tqdm_leave: whether the bar stays once done.

        Returns:
            ``(key, projector)``, the projector holding the best iterate.
        """
        best_loss: LOSS_VALUE_TYPE = self.losses.get_infinity_losses()
        previous_history = self.losses.losses_history
        losses: ProjectorLosses = self.losses.set_initial_losses_history(n_epochs)
        new_state = best_state = state

        tqdm_ncols = get_static_terminal_width()
        loop = tqdm(
            total=n_epochs,
            desc=tqdm_desc,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
            "[{elapsed}<{remaining}] {postfix}",
            disable=verbose or (tqdm_ncols == 0),
            leave=tqdm_leave,
            position=tqdm_position,
            ascii=" |",
            file=sys.stdout,
            dynamic_ncols=not is_static_width_environment(),
            ncols=tqdm_ncols,
        )
        for i in range(n_epochs):
            new_loss, new_state, key, optimizer = step(new_state, key, optimizer)

            if new_loss["total"] < best_loss["total"]:
                best_loss, best_state = new_loss, new_state
                if verbose:
                    print("Epoch %d: New best loss: %.2e" % (i, new_loss["total"]))

            losses = losses.update_losses_history(i, new_loss)

            loop.set_postfix_str(
                "loss: %.1e -> %.1e"
                % (
                    losses.losses_history["total"][min(1, n_epochs - 1)],
                    best_loss["total"],
                )
            )
            loop.update(1)
            loop.refresh()
        loop.close()

        losses = losses.concatenate_loss_histories(
            [previous_history, losses.losses_history]
        )

        children, aux_data = self.tree_flatten()
        new_projector = type(self).tree_unflatten(aux_data, children)
        setattr(new_projector, self._state_name(), best_state)
        new_projector.losses = losses
        new_projector.optimizer = optimizer
        new_projector.best_loss = best_loss
        new_projector.key = key
        return key, new_projector
