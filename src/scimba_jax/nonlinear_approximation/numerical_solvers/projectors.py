"""Scimba main projector's implementation."""

from __future__ import annotations

import copy
import functools
import sys
import warnings
from functools import partial
from typing import Any, Callable

import numpy as np
from tqdm import tqdm

import scimba
from scimba_common.environment import (
    get_static_terminal_width,
    is_static_width_environment,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DEFAULT_N_BC_COLLOC,
    DEFAULT_N_COLLOC,
    DEFAULT_N_DL_COLLOC,
    DEFAULT_N_IC_COLLOC,
    SAMPLE_TYPE,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import (
    Evaluator,
    model_value_key,
    tree_value_key,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.anagram import (
    ANaGRAMOptimizer,
)
from scimba_jax.nonlinear_approximation.optimizers.dsgnar import (
    DSGNAROptimizer,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    EVAL_TYPE,
    LOSS_VALUE_TYPE,
    LOSSES_DICT_TYPE,
    ProjectorLosses,
    ScimbaMSE,
)
from scimba_jax.nonlinear_approximation.optimizers.matrix_free_ng import (
    MatrixFreeENGOptimizer,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    NATIVE_OPTIMIZERS,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
    ENGOptimizer,
    _memoised_grad_loss_function,
)
from scimba_jax.nonlinear_approximation.optimizers.ratatam import (
    RATATAMLMOptimizer,
    RATATAMOptimizer,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import (
    BoundaryResidual,
    InitialResidual,
)
from scimba_jax.utils.format_tensor import _make_tuple
from scimba_jax.utils.options import check_options
from scimba_jax.utils.paths import (
    DEFAULT_PATH_FOR_SAVING,
    FOLDER_FOR_SAVED_PROJECTORS,
    get_dirpath_for_save,
)
from scimba_jax.utils.scimba_pytree import (
    KeyEquality,
    ScimbaPytree,
    strip_weak_types,
)

NDARRAY_TYPE = scimba.xp.ndarray
KEY_TYPE = scimba.xp.ndarray
PDE_TYPE = AbstractPhysicalModel


def _freeze(obj: Any) -> Any:
    """Turn a collocation-count argument (int or nested dict) into a hashable."""
    if isinstance(obj, dict):
        items = tuple((k, _freeze(v)) for k, v in sorted(obj.items()))
        return ("__dict__",) + items
    if isinstance(obj, (list, tuple)):
        return ("__seq__",) + tuple(_freeze(v) for v in obj)
    return obj


def _thaw(obj: Any) -> Any:
    """Inverse of :func:`_freeze`."""
    if isinstance(obj, tuple) and obj and obj[0] == "__dict__":
        return {k: _thaw(v) for k, v in obj[1:]}
    if isinstance(obj, tuple) and obj and obj[0] == "__seq__":
        return tuple(_thaw(v) for v in obj[1:])
    return obj


def _split_static_leaves(tree: Any) -> tuple:
    """Split a pytree's leaves into the traceable ones and the rest (callables)."""
    leaves, treedef = scimba.tree_util.tree_flatten(tree)
    mask, dynamic, static = [], [], []
    for leaf in leaves:
        if isinstance(leaf, (scimba.xp.ndarray, np.ndarray, bool, int, float, complex)):
            mask.append(True)
            dynamic.append(leaf)
        else:
            mask.append(False)
            static.append(leaf)
    return treedef, tuple(mask), dynamic, tuple(static)


def _merge_static_leaves(
    treedef: Any, mask: tuple, dynamic: list, static: tuple
) -> Any:
    """Rebuild what :func:`_split_static_leaves` took apart."""
    it_dynamic, it_static = iter(dynamic), iter(static)
    leaves = [next(it_dynamic) if m else next(it_static) for m in mask]
    return scimba.tree_util.tree_unflatten(treedef, leaves)


@partial(scimba.jit, static_argnames=("treedef", "mask", "static_leaves", "counts"))
def _draw_sample(
    dynamic_leaves: list,
    key: KEY_TYPE,
    treedef: Any,
    mask: tuple,
    static_leaves: tuple,
    counts: tuple,
) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
    """Draw one sample with :meth:`Projector.build_sample_func` (``resample=False``)."""
    projector = _merge_static_leaves(treedef, mask, dynamic_leaves, static_leaves)
    return projector.build_sample_func(*(_thaw(c) for c in counts))(key)


@partial(
    scimba.jit,
    static_argnames=(
        "treedef",
        "mask",
        "static_leaves",
        "n_epochs",
        "counts",
        "display_tqdm",
    ),
    torch_compile=True,
)
def _scan_train(
    dynamic_leaves: list,
    space: AbstractApproxSpace,
    key: KEY_TYPE,
    treedef: Any,
    mask: tuple,
    static_leaves: tuple,
    n_epochs: int,
    counts: tuple,
    display_tqdm: bool,
    fixed_sample: SAMPLE_TYPE | None = None,
) -> tuple:
    """Run ``n_epochs`` optimization steps as a single scan."""
    return _train_chunk(
        dynamic_leaves,
        space,
        key,
        treedef,
        mask,
        static_leaves,
        n_epochs,
        counts,
        display_tqdm,
        persistent=False,
        fixed_sample=fixed_sample,
    )[:6]


@partial(
    scimba.jit,
    static_argnames=(
        "treedef",
        "mask",
        "static_leaves",
        "n_epochs",
        "counts",
        "display_tqdm",
    ),
    torch_compile=True,
)
def _scan_train_persistent(
    dynamic_leaves: list,
    space: AbstractApproxSpace,
    key: KEY_TYPE,
    treedef: Any,
    mask: tuple,
    static_leaves: tuple,
    n_epochs: int,
    counts: tuple,
    display_tqdm: bool,
    fixed_sample: SAMPLE_TYPE | None = None,
    cache: Any = None,
) -> tuple:
    """``_scan_train``, the space's warm state refreshed before each step.

    ``cache``: the evaluation at the space's point the previous chunk ended
    with (:func:`_empty_cache` when there is none); returned updated, last.
    """
    return _train_chunk(
        dynamic_leaves,
        space,
        key,
        treedef,
        mask,
        static_leaves,
        n_epochs,
        counts,
        display_tqdm,
        persistent=True,
        fixed_sample=fixed_sample,
        cache=cache,
    )


def _empty_cache(projector: Any, space: Any) -> tuple:
    """``(valid, gradient, warm state, losses)`` with nothing evaluated yet."""
    active, _ = projector.partition(space)
    theta = scimba.ravel(active)[0]
    return strip_weak_types(
        (
            scimba.xp.asarray(False),
            scimba.xp.zeros_like(theta),
            space.warm_state,
            projector.losses.get_infinity_losses(),
        )
    )


class _Evaluate:
    """``(theta, previous=None) -> (loss, gradient, (warm state, losses))``.

    The solves start from the space's warm state; with ``previous`` (the
    ``aux`` of the line search's last evaluation) from
    ``space.warm_state_for_trial(previous_state)`` instead, when the space
    asks for it (a true ``chains_trial_states``): a trial point starts from
    the last trial's solutions rather than from the accepted point's.

    Args:
        space: The space at the step's start.
        value_and_grad: ``(theta, state) -> ((loss, losses), (grad, state))``.
    """

    def __init__(self, space: Any, value_and_grad: Callable):
        self.space = space
        self.value_and_grad = value_and_grad
        self.chains_aux = bool(getattr(space, "chains_trial_states", False))

    def __call__(self, candidate: Any, previous: Any = None) -> tuple:
        start = self.space.warm_state
        if previous is not None and self.chains_aux:
            start = self.space.warm_state_for_trial(previous[0])
        (value, losses), (gradient, state) = self.value_and_grad(candidate, start)
        return value, gradient, (state, losses)


def _evaluation(projector: Any, space: Any, sample_dict: dict) -> tuple:
    """``theta -> (loss, gradient, (warm state, losses))`` at the space's warm state."""
    active, frozen = projector.partition(space)
    theta, unravel = scimba.ravel(active)

    def total(theta, state):
        rebuilt = projector.combine(unravel(theta), frozen).with_warm_state(state)
        losses = projector.losses_function(rebuilt, sample_dict)
        return losses["total"], losses

    value_and_grad = scimba.value_and_grad(total, argnums=(0, 1), has_aux=True)
    return theta, _Evaluate(space, value_and_grad)


def _refresh_warm_state(projector: Any, space: Any, sample_dict: dict) -> tuple:
    """The space with its warm state moved to the current parameters."""
    theta, evaluate = _evaluation(projector, space, sample_dict)
    _, gradient, (state, losses) = evaluate(theta)
    return space.with_warm_state(state, rebuild=True), losses, gradient


def _train_chunk(
    dynamic_leaves: list,
    space: AbstractApproxSpace,
    key: KEY_TYPE,
    treedef: Any,
    mask: tuple,
    static_leaves: tuple,
    n_epochs: int,
    counts: tuple,
    display_tqdm: bool,
    persistent: bool,
    fixed_sample: SAMPLE_TYPE | None = None,
    cache: Any = None,
) -> tuple:
    """The scan both :func:`_scan_train` and :func:`_scan_train_persistent` run."""
    projector = _merge_static_leaves(treedef, mask, dynamic_leaves, static_leaves)
    n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc = (_thaw(c) for c in counts)
    sample_func = projector.build_sample_func(
        n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc
    )
    optimizer = projector.optimizer
    init_best_loss = projector.losses.get_infinity_losses()

    def next_sample(key):
        if fixed_sample is None:
            return sample_func(key)
        return key, fixed_sample

    def track_best(new_loss, scored, best_space, best_loss):
        is_better = new_loss["total"] < best_loss["total"]
        best_space = scimba.tree.map(
            lambda new, old: scimba.xp.where(is_better, new, old),
            scored,
            best_space,
        )
        best_loss = {
            k: scimba.xp.where(is_better, new_loss[k], best_loss[k]) for k in new_loss
        }
        return best_space, best_loss

    def scan_step(carry, _):
        space, key, optimizer, best_space, best_loss = carry
        key, sample_dict = next_sample(key)
        if persistent:
            space = _refresh_warm_state(projector, space, sample_dict)[0]
        new_loss, new_space, optimizer = optimizer.update(space, sample_dict)
        best_space, best_loss = track_best(new_loss, new_space, best_space, best_loss)
        return (new_space, key, optimizer, best_space, best_loss), new_loss

    def persistent_step(carry, _):
        # Reuse the accepted point's evaluation when cached, else refresh.
        space, key, optimizer, best_space, best_loss, cache = carry
        key, sample_dict = next_sample(key)
        valid, cached_grad, cached_state, cached_losses = cache

        def from_cache(space):
            return cached_grad, cached_state, cached_losses

        def refresh(space):
            theta, evaluate = _evaluation(projector, space, sample_dict)
            _, grad, (state, losses) = evaluate(theta)
            return grad, state, losses

        gradient, state, new_loss = scimba.lax.cond(valid, from_cache, refresh, space)
        space = space.with_warm_state(state, rebuild=True)
        _, evaluate = _evaluation(projector, space, sample_dict)
        new_space, optimizer, accepted = optimizer.update_with_evaluation(
            space,
            gradient,
            new_loss["total"],
            (state, new_loss),
            evaluate,
            sample_dict,
        )
        if accepted is None:
            cache = (scimba.xp.asarray(False), gradient, state, new_loss)
        else:
            cache = (accepted.done, accepted.grad, accepted.aux[0], accepted.aux[1])
        # The point scored is the step's start, the one just evaluated.
        best_space, best_loss = track_best(new_loss, space, best_space, best_loss)
        return (new_space, key, optimizer, best_space, best_loss, cache), new_loss

    evaluates = persistent and hasattr(optimizer, "update_with_evaluation")
    if evaluates:
        scan_step = persistent_step

    if display_tqdm:
        try:
            scan_tqdm = scimba.scan_tqdm

            scan_step = scan_tqdm(n=n_epochs, print_rate=1, tqdm_type="std")(scan_step)
        except ImportError:
            warnings.warn(
                "jax_tqdm not installed, cannot display tqdm progress bar. \
                Install jax_tqdm or set display_tqdm to False."
            )

    init_carry = (space, key, optimizer, space, init_best_loss)
    if evaluates:
        if cache is None:
            active, _ = projector.partition(space)
            n_theta = scimba.ravel(active)[0].shape[0]
            cache = (
                scimba.xp.asarray(False),
                scimba.xp.zeros(n_theta),
                space.warm_state,
                projector.losses.get_infinity_losses(),
            )
        init_carry = init_carry + (cache,)
    final, losses_stacked = scimba.lax.scan(
        scan_step, init_carry, scimba.xp.arange(n_epochs), length=n_epochs
    )
    last_space, key, final_optimizer, best_space, best_loss = final[:5]
    final_cache = None
    if evaluates:
        # The next call starts from the last accepted point's solves.
        final_cache = final[5]
        valid, _, state, _ = final_cache
        last_space = scimba.lax.cond(
            valid,
            lambda space: space.with_warm_state(state),
            lambda space: space,
            last_space,
        )
    return (
        key,
        best_space,
        final_optimizer,
        best_loss,
        losses_stacked,
        last_space,
        final_cache,
    )


def _assembly_post_sampling(
    model: PDE_TYPE,
    evaluator: Evaluator,
    one_loss_by_equation: bool,
    space: AbstractApproxSpace,
    sample_dict: SAMPLE_TYPE,
) -> EVAL_TYPE:
    """The body of :meth:`Projector.assembly_post_sampling`."""
    # ── pre-computation (frozen w.r.t. network parameters) ────────────────
    precomputed: dict = scimba.lax.stop_gradient(
        model.pre_computation_without_diff(space, sample_dict)
    )

    lhs_rhs_dict: EVAL_TYPE = {}
    intermediate_values = space.get_intermediate_values()
    for key in model.physical_residuals:
        new_args = sample_dict[key] + intermediate_values
        lhs_rhs_dict[key] = (
            _make_tuple(
                evaluator.evaluate_physical_residual(
                    key, space, *new_args, precomputed=precomputed
                ),
                one_loss_by_equation,
            ),
            _make_tuple(
                evaluator.evaluate_rhs_physical_residual(key, *sample_dict[key]),
                one_loss_by_equation,
            ),
        )
    for key in model.data_residuals:
        new_args = sample_dict[key][:-1] + intermediate_values
        lhs_rhs_dict[key] = (
            _make_tuple(
                evaluator.evaluate_data_residual(key, space, *new_args),
                one_loss_by_equation,
            ),
            _make_tuple(sample_dict[key][-1], one_loss_by_equation),
        )

    return lhs_rhs_dict


class _ProjectorLosses(KeyEquality):
    """The losses of a projector, ``(space, sample_dict) -> losses``, equal by value.

    Holds what the loss reads (model, evaluator, weights), not the projector:
    two projectors built alike get equal objects (notes/projectors.md).

    Args:
        projector: The projector being built.
    """

    def __init__(self, projector: Projector):
        self.model = projector.model
        self.evaluator = projector.evaluator
        self.losses = projector.losses
        self.one_loss_by_equation = projector.one_loss_by_equation

    def _eq_key(self) -> Any:
        key = self.__dict__.get("_value_key")
        if key is None:
            try:
                key = (
                    model_value_key(self.model),
                    self.evaluator,
                    tree_value_key(self.losses.losses),
                    self.one_loss_by_equation,
                )
                hash(key)
            except (TypeError, ValueError):
                key = ("id", id(self))
            self.__dict__["_value_key"] = key
        return key

    def assembly_post_sampling(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> EVAL_TYPE:
        """:meth:`Projector.assembly_post_sampling`."""
        return _assembly_post_sampling(
            self.model, self.evaluator, self.one_loss_by_equation, space, sample_dict
        )

    def __call__(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> LOSS_VALUE_TYPE:
        """The losses at a sample."""
        return self.losses(self.assembly_post_sampling(space, sample_dict))


@functools.lru_cache(maxsize=256)
def _shared_losses(pieces: _ProjectorLosses) -> tuple[_ProjectorLosses, Callable]:
    """The first ``pieces`` equal to this one, and its jitted losses function."""

    def losses_function(
        space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> LOSS_VALUE_TYPE:
        return pieces(space, sample_dict)

    return pieces, scimba.jit(losses_function)


@partial(scimba.jit, static_argnames=("treedef", "mask", "static_leaves", "counts"))
def _one_step(
    dynamic_leaves: list,
    space: AbstractApproxSpace,
    key: KEY_TYPE,
    optimizer: AbstractOptimizer,
    treedef: Any,
    mask: tuple,
    static_leaves: tuple,
    counts: tuple,
) -> tuple:
    """The step of :meth:`Projector.build_one_step_optim`."""
    projector = _merge_static_leaves(treedef, mask, dynamic_leaves, static_leaves)
    n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc, persistent = (
        _thaw(c) for c in counts
    )
    sample_func = projector.sampler.build_sample_func(
        n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc
    )
    key, sample_dict = sample_func(key)
    if persistent:
        space = _refresh_warm_state(projector, space, sample_dict)[0]
    new_loss, new_space, optimizer = optimizer.update(space, sample_dict)
    return new_loss, new_space, key, optimizer


def _chunk_size(n_epochs: int, scan_chunk: int) -> int:
    """The largest divisor of ``n_epochs`` not above ``scan_chunk``."""
    if scan_chunk <= 1 or n_epochs <= 1:
        return 1
    return max(d for d in range(1, min(scan_chunk, n_epochs) + 1) if n_epochs % d == 0)


#: The optimizers built on the physical model, by name (see ``Projector``).
PHYSICS_OPTIMIZERS = {
    "ENG": ENGOptimizer,
    "MFENG": MatrixFreeENGOptimizer,
    "DSGNAR": DSGNAROptimizer,
    "ANaGRAM": ANaGRAMOptimizer,
    "RATATAM": RATATAMOptimizer,
    "RATATAM-LM": RATATAMLMOptimizer,
}


class _LossesCheckpoint:
    """``save`` / ``load`` of a projector with its loss history (no field).

    Shared by :class:`Projector` and the batched projectors. The number of
    epochs travels in the metadata; an empty history is saved as one row
    (an array of size 0 raises at saving) and restored empty.
    """

    def save(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        metadata: dict = {},
        verbose: bool | None = None,
    ) -> None:
        """Saves the current state of the projector to a directory.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            metadata: optional dict containing metadata. Defaults to {}.
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)
        n_epochs = scimba.xp.size(self.losses.losses_history["total"], 0)
        metadata = {"n_epochs": n_epochs} | metadata
        saved_losses = self.losses

        if n_epochs == 0:  # avoid error on arrays of size 0
            self.losses = self.losses.set_initial_losses_history(1)

        super()._save(location, metadata, verbose)

        self.losses = saved_losses

    def load(
        self,
        scriptname: str,
        postfix: str = "",
        path: str = DEFAULT_PATH_FOR_SAVING,
        folder_name: str = FOLDER_FOR_SAVED_PROJECTORS,
        verbose: bool | None = None,
    ) -> tuple[int, Any]:
        """Loads the current state of the projector from a directory.

        Args:
            scriptname: The name of the script.
            postfix: An optional postfix for the dirname. (Default value = "")
            path: (Default value = DEFAULT_PATH_FOR_SAVING)
            folder_name: (Default value = FOLDER_FOR_SAVED_PROJECTORS)
            verbose: if None then global verbosity of scimba is used;
                otherwise the wanted verbosity (Default value = None)

        Returns:
            ``(n_epochs, projector)``; ``(0, copy of self)`` when nothing
            matching was found.
        """
        location = get_dirpath_for_save(scriptname, postfix, path, folder_name)

        success, metadata = super()._load_metadata(location, verbose)
        n_epochs = 0
        saved_losses = self.losses
        if success:  # the directory exists and it was possible to load metadata
            n_epochs = metadata["n_epochs"]
            self.losses = self.losses.set_initial_losses_history(
                1 if n_epochs == 0 else n_epochs
            )
        # No directory: a copy of self; a structure mismatch warns.
        success, loaded_projector = super()._load(location, verbose)
        self.losses = saved_losses
        assert isinstance(loaded_projector, type(self))

        if n_epochs == 0:
            loaded_projector.losses = (
                loaded_projector.losses.set_initial_losses_history(0)
            )

        if not success:
            n_epochs = 0

        return n_epochs, loaded_projector


class Projector(_LossesCheckpoint, ScimbaPytree):
    """A Class for generic projectors.

    Args:
        model: the physical model,
        space: the approximation space,
        sampler: the sampler or integrator,
        optimizer: the optimizer to be used; "ENG", "MFENG", "DSGNAR", "ANaGRAM",
            "RATATAM", "RATATAM-LM", or any name of ``NATIVE_OPTIMIZERS``
            ("Adam", "AdamW", "Muon", "Momentum", "LC-Momentum",
            "LCD-Momentum", "L-BFGS", "SS-BFGS", "SS-Broyden"); defaults to "ENG",
        **kwargs: Additional keyword arguments.

    Keyword Args:
        weights (dict[str, tuple[float,...]]): the weights of residuals; defaults to 1.
            For interior residuals and 10. for boundary and initial cond. residuals.
        losses (dict[str, tuple[ScimbaWeightedLoss | ScimbaLoss,...]]): the loss to be
            used for residuals; default to MSE.
        partition: (Callable) a partition function to separate parameters
            in frozen/active
        combine: (Callable) a combinaison function to reconstruct parameters
            from frozen/active

    Raises:
        NotImplementedError: optimizer name is not correct,
        ValueError: weights keyword argument has incompatible len.
    """

    model: PDE_TYPE
    space: AbstractApproxSpace
    sampler: TensorizedSampler
    one_loss_by_equation: bool
    losses: ProjectorLosses
    partition: Callable
    combine: Callable
    evaluator: Evaluator
    losses_function: Callable[[AbstractApproxSpace, SAMPLE_TYPE], LOSS_VALUE_TYPE]
    grad_loss_function: Callable[[AbstractApproxSpace, SAMPLE_TYPE], NDARRAY_TYPE]
    optimizer: AbstractOptimizer
    best_loss: LOSS_VALUE_TYPE
    key: KEY_TYPE

    def __init__(
        self,
        model: PDE_TYPE,
        space: AbstractApproxSpace,
        sampler: TensorizedSampler,
        optimizer: str = "ENG",
        **kwargs,
    ):
        self.model = model
        self.space = space  # Warning: this will change as weights change
        self.sampler = sampler

        self.one_loss_by_equation = True

        default_weights = {}
        # residual weights
        for label in self.model.physical_residuals:
            weights = [1.0]
            if isinstance(self.model.physical_residuals[label], BoundaryResidual):
                weights = [10.0]
            if isinstance(self.model.physical_residuals[label], InitialResidual):
                weights = [10.0]
            weights = weights * self.model.physical_residuals[label].size
            default_weights[label] = weights

        # data weights
        for label in self.model.data_residuals:
            default_weights[label] = [1.0] * self.model.data_residuals[label].size

        weights = kwargs.pop("weights", default_weights)

        if not (
            all(label in weights for label in self.model.physical_residuals)
            and all(label in weights for label in self.model.data_residuals)
            and all(
                len(weights[label]) == self.model.physical_residuals[label].size
                for label in self.model.physical_residuals
            )
            and all(
                len(weights[label]) == self.model.data_residuals[label].size
                for label in self.model.data_residuals
            )
        ):
            err_msg_dict = {
                label: self.model.physical_residuals[label].size
                for label in self.model.physical_residuals
            }
            err_msg_dict = err_msg_dict | {
                label: self.model.data_residuals[label].size
                for label in self.model.data_residuals
            }
            raise ValueError(
                "Weights must be provided for all residuals and must have correct \
                lengths: %s"
                % err_msg_dict
            )

        # construct default residual losses
        default_losses = {}
        for label in self.model.physical_residuals:
            default_losses[label] = tuple(ScimbaMSE(w) for w in weights[label])

        # construct default data losses
        for label in self.model.data_residuals:
            default_losses[label] = tuple(ScimbaMSE(w) for w in weights[label])

        losses: LOSSES_DICT_TYPE = kwargs.pop("losses", default_losses)

        self.losses = ProjectorLosses(losses)

        self.partition = kwargs.pop("partition", auto_partition)
        self.combine = kwargs.pop("combine", auto_combine)

        self.evaluator = Evaluator(self.model, self.space, self.partition, self.combine)

        self.losses_function = self.build_losses_function()
        self.grad_loss_function = self.build_grad_loss_function()

        if isinstance(optimizer, str):
            if optimizer in NATIVE_OPTIMIZERS:
                optimizer_class = NATIVE_OPTIMIZERS[optimizer]
                check_options(kwargs, type(self), optimizer_class)
                self.optimizer = optimizer_class(
                    self.space,
                    self.losses_function,
                    self.partition,
                    self.combine,
                    **kwargs,
                )
            elif optimizer in PHYSICS_OPTIMIZERS:
                optimizer_class = PHYSICS_OPTIMIZERS[optimizer]
                check_options(kwargs, type(self), optimizer_class)
                if optimizer == "DSGNAR":
                    # The unweighted lhs/rhs assembly, for its own reweighting.
                    kwargs["lhs_rhs_function"] = self._losses.assembly_post_sampling
                self.optimizer = optimizer_class(
                    self.space,
                    self.losses_function,
                    self.evaluator,
                    self.losses,
                    self.partition,
                    self.combine,
                    **kwargs,
                )
            else:
                raise NotImplementedError
        else:
            check_options(kwargs, type(self))
            warnings.warn("Custom optimizer used. Use at your own risk.")
            self.optimizer = optimizer

        self.best_loss = self.losses.get_infinity_losses()
        self.key = scimba.random.key(0)

    def sample_all_vars(
        self,
        key: KEY_TYPE,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Samples all subdomains and labels.

        Args:
            key: the random generator state,
            n: number of collocation points for each subdomain (default: 1000),
            n_bc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic: number of collocation points for each initial condition
                (default: 1000),
            n_dl: number of collocation points for each data loss (default: 1000).

        Returns:
            a new random generator state and a dict of samples
        """
        return self.sampler.sample(key, n, n_bc, n_ic, n_dl)

    def assembly_post_sampling(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> EVAL_TYPE:
        """Evaluates the (LHS, RHS) at a dict of samples.

        The ``pre_computation_without_diff`` values are ``stop_gradient``-ed.

        Args:
            space: an approximation space,
            sample_dict: the sample dict.

        Returns:
            a dict of tuples (LHS, RHS)
        """
        return _assembly_post_sampling(
            self.model, self.evaluator, self.one_loss_by_equation, space, sample_dict
        )

    # Not used; kept for reference.
    def assembly(
        self,
        space: AbstractApproxSpace,
        key: KEY_TYPE,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> tuple[KEY_TYPE, EVAL_TYPE]:
        """Samples all subdomains and labels and evaluates the (LHS, RHS).

        Args:
            space: an approximation space,
            key: the random generator state,
            n: number of collocation points for each subdomain (default: 1000),
            n_bc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic: number of collocation points for each initial condition
                (default: 1000),
            n_dl: number of collocation points for each data loss (default: 1000).

        Returns:
            a new random generator state and a dict of tuples (LHS, RHS)
        """
        key, sample_dict = self.sample_all_vars(key, n, n_bc, n_ic, n_dl)
        lhs_rhs_dict = self.assembly_post_sampling(space, sample_dict)
        return key, lhs_rhs_dict

    def build_losses_function(
        self,
    ) -> Callable[[AbstractApproxSpace, SAMPLE_TYPE], LOSS_VALUE_TYPE]:
        """Build the losses function.

        Returns:
            a function that computes the losses for
                given approximation space and a sample dict.
        """
        # Shared by the projectors built alike: same function, same treedef.
        self._losses, losses_function = _shared_losses(_ProjectorLosses(self))
        return losses_function

    def build_grad_loss_function(
        self,
    ) -> Callable[[AbstractApproxSpace, SAMPLE_TYPE], NDARRAY_TYPE]:
        """Build the total loss grad wrt parameters theta function.

        Returns:
            a function that computes the grad wrt parameters theta of the total loss
                given approximation space and a sample dict.
        """
        return _memoised_grad_loss_function(
            self.losses_function, self.partition, self.combine
        )

    def evaluate(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluates the current approximation space at batch of features.

        Args:
            *args: batched features

        Returns:
            approximation space evaluated at inputs.
        """
        return self.evaluator.evaluate_variables(self.space, *args)

    def evaluate_pointwise(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluates the current approximation space at non-batched features.

        Args:
            *args: non-batched features

        Returns:
            approximation space evaluated at inputs.
        """
        return self.evaluator.evaluate_variables_pointwise(self.space, *args)

    def evaluate_loss(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluates the total loss at a sample dict.

        Args:
            space: an approximation space,
            sample_dict: the sample dict.

        Returns:
            the total loss
        """
        return self.losses_function(space, sample_dict)["total"]

    def evaluate_losses(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> LOSS_VALUE_TYPE:
        """Evaluates a dict of losses at a sample dict.

        Args:
            space: an approximation space,
            sample_dict: the sample dict.

        Returns:
            a dict of losses
        """
        return self.losses_function(space, sample_dict)

    def evaluate_grad_loss(
        self, space: AbstractApproxSpace, sample_dict: SAMPLE_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluates the grad wrt parameters theta of the total loss at a sample dict.

        Args:
            space: an approximation space,
            sample_dict: the sample dict.

        Returns:
            the grad wrt parameters theta of the total loss
        """
        return self.grad_loss_function(space, sample_dict)

    def build_one_step_optim(
        self,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
        persistent: bool = False,
    ) -> Callable:
        """Construct a func applying one step of optimization.

        Args:
            n_colloc: number of collocation points for each subdomain (default: 1000),
            n_bc_colloc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic_colloc: number of collocation points for each initial condition
                (default: 1000),
            n_dl_colloc: number of collocation points for each data loss
                (default: 1000).
            persistent: move the space's warm state to the current parameters
                before the step, as :meth:`project_persistent_state` does for an
                optimizer without ``update_with_evaluation``.

        Returns:
            a func applying one step of optimization
        """
        # A module-level jit (notes/projectors.md): no recompilation per call.
        treedef, mask, dynamic_leaves, static_leaves = _split_static_leaves(self)
        counts = tuple(
            _freeze(c)
            for c in (n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc, persistent)
        )
        return partial(
            _one_step,
            dynamic_leaves,
            treedef=treedef,
            mask=mask,
            static_leaves=static_leaves,
            counts=counts,
        )

    def _training_view(self) -> Projector:
        """This projector as the training scan sees it: empty history, strong types."""
        view = copy.copy(self)
        view.losses = self.losses.set_initial_losses_history(0)
        return strip_weak_types(view)

    def project(
        self,
        key: KEY_TYPE,
        space: AbstractApproxSpace,
        n_epochs: int,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
        verbose: bool = False,
        *,
        tqdm_position: int = 0,
        tqdm_desc: str = "Training",
        tqdm_leave: bool = True,
        scan_chunk: int = 20,
        resample: bool = True,
    ) -> tuple[KEY_TYPE, Projector]:
        """The main training loop, run in chunks of :func:`_scan_train`.

        The chunk is the largest divisor of ``n_epochs`` not above ``scan_chunk``.

        Args:
            key: the random generator state,
            space: an approximation space,
            n_epochs: the number of optimization steps to apply,
            n_colloc: number of collocation points for each subdomain (default: 1000),
            n_bc_colloc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic_colloc: number of collocation points for each initial condition
                (default: 1000),
            n_dl_colloc: number of collocation points for each data loss
                (default: 1000).
            verbose: verbosity (defaults to False), reported per chunk.
            tqdm_position: the progress bar's position.
            tqdm_desc: the progress bar's description.
            tqdm_leave: whether the progress bar stays once done.
            scan_chunk: epochs per compiled call; ``0`` or ``1``: one per epoch.
            resample: whether to draw new collocation points at every epoch
                (default); ``False`` draws them once.

        Returns:
            a new random generator state and a new projector with trained approximation
                space.
        """
        return self._project_chunks(
            _scan_train,
            key,
            space,
            n_epochs,
            n_colloc,
            n_bc_colloc,
            n_ic_colloc,
            n_dl_colloc,
            verbose,
            tqdm_position=tqdm_position,
            tqdm_desc=tqdm_desc,
            tqdm_leave=tqdm_leave,
            scan_chunk=scan_chunk,
            resample=resample,
        )

    def project_persistent_state(
        self,
        key: KEY_TYPE,
        space: AbstractApproxSpace,
        n_epochs: int,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
        verbose: bool = False,
        *,
        tqdm_position: int = 0,
        tqdm_desc: str = "Training",
        tqdm_leave: bool = True,
        scan_chunk: int = 20,
        resample: bool = True,
    ) -> tuple[KEY_TYPE, Projector]:
        """:meth:`project`, the space's warm state carried from step to step.

        The space provides a frozen ``warm_state`` pytree and
        ``with_warm_state(state, rebuild=False)``.

        Args:
            key: the random generator state,
            space: an approximation space carrying a warm state,
            n_epochs: the number of optimization steps to apply,
            n_colloc: see :meth:`project`,
            n_bc_colloc: see :meth:`project`,
            n_ic_colloc: see :meth:`project`,
            n_dl_colloc: see :meth:`project`,
            verbose: see :meth:`project`,
            tqdm_position: see :meth:`project`,
            tqdm_desc: see :meth:`project`,
            tqdm_leave: see :meth:`project`,
            scan_chunk: see :meth:`project`,
            resample: see :meth:`project`.

        Returns:
            a new random generator state and a new projector whose space is
            the last iterate, with its warm state.

        Raises:
            TypeError: if the space carries no warm state.
        """
        if not hasattr(space, "warm_state") or not hasattr(space, "with_warm_state"):
            raise TypeError(
                f"{type(space).__name__} carries no warm state: "
                "project_persistent_state needs `warm_state` and "
                "`with_warm_state(state, rebuild=False)`; use project()."
            )
        return self._project_chunks(
            _scan_train_persistent,
            key,
            space,
            n_epochs,
            n_colloc,
            n_bc_colloc,
            n_ic_colloc,
            n_dl_colloc,
            verbose,
            tqdm_position=tqdm_position,
            tqdm_desc=tqdm_desc,
            tqdm_leave=tqdm_leave,
            scan_chunk=scan_chunk,
            resample=resample,
            keep_last=True,
        )

    def _project_chunks(
        self,
        scan_fn: Callable,
        key: KEY_TYPE,
        space: AbstractApproxSpace,
        n_epochs: int,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
        verbose: bool = False,
        *,
        tqdm_position: int = 0,
        tqdm_desc: str = "Training",
        tqdm_leave: bool = True,
        scan_chunk: int = 20,
        resample: bool = True,
        keep_last: bool = False,
    ) -> tuple[KEY_TYPE, Projector]:
        """The chunked loop of :meth:`project`, around a given scan."""
        previous_losses_history = self.losses.losses_history
        # BACKEND DIFFERENCE (torch): when torch compiles, one compiled step per
        # epoch (torch cannot compile a scan of several), the collocation points
        # drawn eagerly before each step (compiling the sampler inside the step
        # took more than 25 min), and an optimizer template that does not alias
        # the trained arrays (else one more compilation at the second epoch).
        torch_steps = (
            scimba.get_backend() == "torch" and scimba.get_torch_compile() != "off"
        )
        if torch_steps:
            scan_chunk = 1
        chunk = _chunk_size(n_epochs, scan_chunk)
        counts = tuple(
            _freeze(c) for c in (n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc)
        )

        projector = self._training_view()
        new_space = best_space = strip_weak_types(space)
        best_loss = self.losses.get_infinity_losses()
        optimizer = projector.optimizer
        if torch_steps and hasattr(optimizer, "space"):
            # a template space is held by natural-gradient optimizers only
            optimizer = copy.copy(optimizer)
            optimizer.space = scimba.tree.map(scimba.xp.array, optimizer.space)

        tqdm_ncols = get_static_terminal_width()
        tqdm_dynamic = not is_static_width_environment()
        tqdm_disable = verbose or (tqdm_ncols == 0)

        loop = tqdm(
            total=n_epochs,
            desc=tqdm_desc,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
            "[{elapsed}<{remaining}] {postfix}",
            disable=tqdm_disable,
            leave=tqdm_leave,
            position=tqdm_position,
            ascii=" |",
            file=sys.stdout,
            dynamic_ncols=tqdm_dynamic,
            ncols=tqdm_ncols,
        )
        fixed_sample = None
        if not resample:
            treedef, mask, dynamic_leaves, static_leaves = _split_static_leaves(
                projector
            )
            key, fixed_sample = _draw_sample(
                dynamic_leaves,
                key,
                treedef=treedef,
                mask=mask,
                static_leaves=static_leaves,
                counts=counts,
            )

        # The persistent loop resumes the evaluation the last call ended with
        # (its accepted point is this space): no evaluation again at each call
        # (solvers NOTES, "Persistent warm state across calls").
        persistent = scan_fn is _scan_train_persistent and hasattr(
            optimizer, "update_with_evaluation"
        )
        cache = None
        if persistent:
            resumed = getattr(self, "_scimba_resume", None)
            cache = (
                resumed[1]
                if resumed is not None and resumed[0] is space
                else _empty_cache(projector, new_space)
            )
        histories = []
        for start in range(0, n_epochs, chunk):
            # Same structure every chunk; fields replaced by name on a copy.
            current = copy.copy(projector)
            current.space, current.optimizer = new_space, optimizer
            treedef, mask, dynamic_leaves, static_leaves = _split_static_leaves(current)
            sample = fixed_sample
            if torch_steps and resample:
                key, sample = _draw_sample(
                    dynamic_leaves,
                    key,
                    treedef=treedef,
                    mask=mask,
                    static_leaves=static_leaves,
                    counts=counts,
                )
            extra = {"cache": cache} if persistent else {}
            out = scan_fn(
                dynamic_leaves,
                new_space,
                key,
                treedef=treedef,
                mask=mask,
                static_leaves=static_leaves,
                n_epochs=chunk,
                counts=counts,
                display_tqdm=False,
                fixed_sample=sample,
                **extra,
            )
            (
                key,
                chunk_best_space,
                optimizer,
                chunk_best_loss,
                chunk_losses,
                new_space,
            ) = out[:6]
            if persistent:
                cache = out[6]
            histories.append(chunk_losses)

            if chunk_best_loss["total"] < best_loss["total"]:
                best_loss, best_space = chunk_best_loss, chunk_best_space
                if verbose:
                    print(
                        "Epochs %d-%d: New best loss: %.2e"
                        % (start, start + chunk - 1, best_loss["total"])
                    )

            loop.set_postfix_str(
                "loss: %.1e -> %.1e"
                % (histories[0]["total"][min(1, chunk - 1)], best_loss["total"])
            )
            loop.update(chunk)
            loop.refresh()

        loop.close()

        losses = self.losses.concatenate_loss_histories(
            [previous_losses_history] + histories
        )

        new_projector = copy.copy(projector)
        final_space = new_space if keep_last else best_space
        new_projector.space, new_projector.losses = final_space, losses
        new_projector.optimizer, new_projector.best_loss = optimizer, best_loss
        new_projector.key = key
        if persistent and keep_last:
            new_projector._scimba_resume = (final_space, cache)

        return key, new_projector

    def build_sample_func(
        self,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> Callable[[KEY_TYPE], tuple[KEY_TYPE, SAMPLE_TYPE]]:
        """Build the sampling function used by the training loops.

        A hook: a subclass may apply a traced transformation to the points.

        Args:
            n_colloc: number of collocation points for each subdomain,
            n_bc_colloc: number of collocation points for each boundary condition,
            n_ic_colloc: number of collocation points for each initial condition,
            n_dl_colloc: number of collocation points for each data loss.

        Returns:
            a function mapping a PRNG state to (new state, sample dict).
        """
        return self.sampler.build_sample_func(
            n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc
        )

    def project_scan(
        self,
        key: KEY_TYPE,
        space: AbstractApproxSpace,
        n_epochs: int,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
        verbose: bool = False,
        *,
        display_tqdm: bool = False,
        resample: bool = True,
    ) -> tuple[KEY_TYPE, Projector]:
        """The main training loop as a single :func:`_scan_train`.

        ``n_epochs`` and the collocation counts are static (one compilation each).

        Args:
            key: the random generator state,
            space: an approximation space,
            n_epochs: the number of optimization steps to apply,
            n_colloc: number of collocation points for each subdomain (default: 1000),
            n_bc_colloc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic_colloc: number of collocation points for each initial condition
                (default: 1000),
            n_dl_colloc: number of collocation points for each data loss
                (default: 1000).
            verbose: verbosity (defaults to False)
            display_tqdm: whether to show a progress bar inside the scan.
            resample: whether to draw new collocation points at every epoch
                (default); ``False`` draws them once.

        Returns:
            a new random generator state and a new projector with trained approximation
                space.
        """
        if scimba.get_backend() == "torch":
            # BACKEND DIFFERENCE (torch): one scan over the whole training is a
            # JAX construct; torch runs `project`, a Python loop of compiled steps
            return self.project(
                key,
                space,
                n_epochs,
                n_colloc,
                n_bc_colloc,
                n_ic_colloc,
                n_dl_colloc,
                verbose,
                resample=resample,
            )
        treedef, mask, dynamic_leaves, static_leaves = _split_static_leaves(
            self._training_view()
        )
        counts = tuple(
            _freeze(c) for c in (n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc)
        )
        fixed_sample = None
        if not resample:
            key, fixed_sample = _draw_sample(
                dynamic_leaves,
                key,
                treedef=treedef,
                mask=mask,
                static_leaves=static_leaves,
                counts=counts,
            )

        key, best_space, final_optimizer, best_loss, losses_stacked, _ = _scan_train(
            dynamic_leaves,
            strip_weak_types(space),
            key,
            treedef=treedef,
            mask=mask,
            static_leaves=static_leaves,
            n_epochs=n_epochs,
            counts=counts,
            display_tqdm=display_tqdm,
            fixed_sample=fixed_sample,
        )

        losses = self.losses.set_losses_history(losses_stacked)

        if verbose:
            print("Best loss: %.4e" % best_loss["total"])

        new_projector = copy.copy(self)
        new_projector.space, new_projector.losses = best_space, losses
        new_projector.optimizer, new_projector.best_loss = final_optimizer, best_loss
        new_projector.key = key

        return key, new_projector

    def plot_gram_matrix(self):
        """Plot the gram matrix of current space."""
        if self.optimizer.__class__.__name__ != "ENGOptimizer":
            print("plot_gram_matrix is only available for ENGOptimizer")
        else:
            assert isinstance(self.optimizer, ENGOptimizer)
            key = scimba.random.key(0)

            key, sample_dict = self.sampler.sample(key, n=2 * self.space.ndof)
            self.optimizer.plot_gram_matrix(sample_dict)
