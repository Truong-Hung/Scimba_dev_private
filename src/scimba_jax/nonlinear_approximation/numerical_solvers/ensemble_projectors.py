"""Train N independent PINNs, one per PDE, inside a single vmapped program.

Each member keeps its own network (unlike ``PhysicNOProjector``, one network for
all PDEs); the PDEs are batched with ``create_batch`` and the spaces stacked.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Sequence

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    SAMPLE_TYPE,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import (
    Evaluator,
    tree_value_key,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    DEFAULT_N_BC_COLLOC,
    DEFAULT_N_COLLOC,
    DEFAULT_N_IC_COLLOC,
    Projector,
    _chunk_size,
    _freeze,
    _thaw,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.utils.format_tensor import _make_tuple
from scimba_jax.utils.functional_fields import AbstractFunctionalField
from scimba_jax.utils.scimba_pytree import KeyEquality

KEY_TYPE = scimba.xp.ndarray
NDARRAY_TYPE = scimba.xp.ndarray


def stack_spaces(spaces: Sequence[AbstractApproxSpace]) -> AbstractApproxSpace:
    """Stack N approximation spaces into one whose leaves carry a member axis.

    Every space must have the same treedef (same architecture and aux_data).

    Args:
        spaces: The per-member spaces, at least one.

    Returns:
        One space whose every leaf has a leading axis of length ``len(spaces)``.

    Raises:
        ValueError: If the spaces do not all share one treedef.
    """
    structures = [scimba.tree_util.tree_structure(space) for space in spaces]
    if any(structure != structures[0] for structure in structures):
        raise ValueError(
            "the ensemble's spaces do not share a treedef, so they cannot be "
            "stacked: every member must have the same architecture. Compare "
            "scimba.tree_util.tree_structure(space) between members to find the "
            "field that differs."
        )
    return scimba.tree_util.tree_map(lambda *leaves: scimba.xp.stack(leaves), *spaces)


def replicate(tree: Any, n_members: int) -> Any:
    """Copy one pytree into ``n_members`` identical members along a new axis.

    Args:
        tree: The pytree to replicate.
        n_members: How many members.

    Returns:
        The same pytree with a leading member axis on every leaf.
    """
    return scimba.tree_util.tree_map(
        lambda leaf: scimba.xp.stack([leaf] * n_members), tree
    )


def _keep_better(best: Any, candidate: Any, is_better: NDARRAY_TYPE) -> Any:
    """Pick, member by member, between two stacked pytrees."""

    def choose(old_leaf, new_leaf):
        mask = is_better.reshape((-1,) + (1,) * (old_leaf.ndim - 1))
        return scimba.xp.where(mask, new_leaf, old_leaf)

    return scimba.tree_util.tree_map(choose, best, candidate)


def _member_assembly(
    space: AbstractApproxSpace,
    sample_dict: SAMPLE_TYPE,
    model: AbstractPhysicalModel,
    one_loss_by_equation: bool,
) -> dict:
    """The body of :meth:`EnsemblePINNProjector.assembly_post_sampling`."""
    precomputed: dict = scimba.lax.stop_gradient(
        model.pre_computation_without_diff(space, sample_dict)
    )
    evaluator = Evaluator(model, space)
    intermediate = space.get_intermediate_values()

    def as_tuple(value):
        return _make_tuple(value, one_loss_by_equation)

    lhs_rhs: dict = {}
    for label in model.physical_residuals:
        args = sample_dict[label] + intermediate
        lhs_rhs[label] = (
            as_tuple(
                evaluator.evaluate_physical_residual(
                    label, space, *args, precomputed=precomputed
                )
            ),
            as_tuple(
                evaluator.evaluate_rhs_physical_residual(label, *sample_dict[label])
            ),
        )
    for label in model.data_residuals:
        args = sample_dict[label][:-1] + intermediate
        lhs_rhs[label] = (
            as_tuple(evaluator.evaluate_data_residual(label, space, *args)),
            as_tuple(sample_dict[label][-1]),
        )
    return lhs_rhs


class _MemberLosses(KeyEquality):
    """``(space, sample_dict, model) -> losses`` of one member, equal by value.

    The model is an argument; the weights are what it bakes in (notes).

    Args:
        losses: The weighted losses.
        one_loss_by_equation: One loss per component of a residual.
    """

    def __init__(self, losses: Any, one_loss_by_equation: bool):
        self.losses = losses
        self.one_loss_by_equation = one_loss_by_equation

    def _eq_key(self) -> Any:
        key = self.__dict__.get("_value_key")
        if key is None:
            try:
                key = (tree_value_key(self.losses.losses), self.one_loss_by_equation)
                hash(key)
            except (TypeError, ValueError):
                key = ("id", id(self))
            self.__dict__["_value_key"] = key
        return key

    def __call__(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        model: AbstractPhysicalModel,
    ) -> dict:
        """The member's losses."""
        return self.losses(
            _member_assembly(space, sample_dict, model, self.one_loss_by_equation)
        )


def _member_steps(
    sampler: TensorizedSampler,
    n_colloc: int | dict[str, int],
    n_bc_colloc: int | dict,
    n_ic_colloc: int | dict[str, int],
) -> Callable:
    """The ensemble step, not jitted: one shared sample, the members vmapped."""
    sample_func = sampler.build_sample_func(
        n_colloc, n_bc_colloc, n_ic_colloc, DEFAULT_N_COLLOC
    )

    def member_step(space, optimizer, model, sample_dict):
        losses, space, optimizer = optimizer.update(space, sample_dict, model)
        return losses, space, optimizer

    mapped = scimba.vmap(member_step, in_axes=(0, 0, 0, None))

    def one_step(space, key, optimizer, batched_pdes):
        key, sample_dict = sample_func(key)
        losses, space, optimizer = mapped(space, optimizer, batched_pdes, sample_dict)
        return losses, space, key, optimizer

    return one_step


@partial(scimba.jit, static_argnames=("n_epochs", "counts"))
def _scan_train(
    sampler: TensorizedSampler,
    space: AbstractApproxSpace,
    key: KEY_TYPE,
    optimizer: Any,
    best_space: AbstractApproxSpace,
    best_total: NDARRAY_TYPE,
    batched_pdes: AbstractPhysicalModel,
    n_epochs: int,
    counts: tuple,
) -> tuple:
    """``n_epochs`` ensemble steps as one scan; module level (notes)."""
    one_step = _member_steps(sampler, *(_thaw(c) for c in counts))
    n_members = best_total.shape[0]

    def scan_step(carry, _):
        space, key, optimizer, best_space, best_total = carry
        losses, new_space, key, optimizer = one_step(
            space, key, optimizer, batched_pdes
        )
        # Same pairing as `Projector`: the loss returned with the new space.
        total = scimba.xp.reshape(losses["total"], (n_members,))
        is_better = total < best_total
        best_space = _keep_better(best_space, new_space, is_better)
        best_total = scimba.xp.where(is_better, total, best_total)
        return (new_space, key, optimizer, best_space, best_total), total

    init = (space, key, optimizer, best_space, best_total)
    return scimba.lax.scan(scan_step, init, length=n_epochs)


class EnsemblePINNProjector:
    """N independent PINNs over N PDEs, stepped together.

    The PDEs must differ only through pytree leaves (a functional field, a
    coefficient), so that ``create_batch`` can stack them.

    Args:
        pdes: One physical model per member.
        spaces: One approximation space per member; same architecture.
        sampler: The collocation sampler, shared by every member.
        optimizer: Which rule, by name, as in :class:`Projector`.
        **kwargs: Forwarded to the optimizer.

    Raises:
        ValueError: If there is not exactly one space per PDE.
    """

    def __init__(
        self,
        pdes: Sequence[AbstractPhysicalModel],
        spaces: Sequence[AbstractApproxSpace],
        sampler: TensorizedSampler,
        optimizer: str = "Adam",
        **kwargs,
    ):
        if len(pdes) != len(spaces):
            raise ValueError(
                f"{len(pdes)} PDEs for {len(spaces)} spaces: the ensemble needs "
                "one space per PDE, since the members do not share parameters."
            )
        self.n_members = len(pdes)
        self.pdes = list(pdes)
        self.batched_pdes = type(pdes[0]).create_batch(list(pdes))
        self.space = stack_spaces(spaces)

        # A single-member projector for the PDE-independent pieces (weights,
        # residual tuples, sampler); its losses_function is not used.
        self._prototype = Projector(
            pdes[0], spaces[0], sampler, optimizer=optimizer, **kwargs
        )
        self.sampler = sampler
        self.losses = self._prototype.losses

        # The optimizer is rebuilt (same class) around the three-argument loss.
        self.losses_function = self.build_losses_function()
        optimizer_class = type(self._prototype.optimizer)
        member_optimizer = optimizer_class(
            spaces[0],
            self.losses_function,
            self._prototype.partition,
            self._prototype.combine,
            **kwargs,
        )
        self.optimizer = replicate(member_optimizer, self.n_members)

    def assembly_post_sampling(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        model: AbstractPhysicalModel,
    ) -> dict:
        """Evaluate ``(LHS, RHS)`` for one member, with its PDE as an argument.

        Args:
            space: One member's approximation space.
            sample_dict: The collocation points.
            model: That member's physical model.

        Returns:
            A dict of ``(LHS, RHS)`` tuples, by residual label.
        """
        return _member_assembly(
            space, sample_dict, model, self._prototype.one_loss_by_equation
        )

    def build_losses_function(self) -> Callable:
        """Build the per-member loss, with the PDE as its third argument.

        Returns:
            ``(space, sample_dict, model) -> losses dict``.
        """
        # Equal by value: two ensembles built alike share their programs.
        return _MemberLosses(self.losses, self._prototype.one_loss_by_equation)

    def build_one_step_optim(
        self,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
    ) -> Callable:
        """Build one vmapped, jitted optimisation step for the whole ensemble.

        The collocation points are drawn once and shared by every member.

        Args:
            n_colloc: Interior collocation points.
            n_bc_colloc: Boundary collocation points.
            n_ic_colloc: Initial-condition collocation points.

        Returns:
            ``(space, key, optimizer, batched_pdes) -> (losses, space, key,
            optimizer)``.
        """
        return scimba.jit(
            _member_steps(self.sampler, n_colloc, n_bc_colloc, n_ic_colloc)
        )

    def _has_registry_field(self) -> bool:
        """Whether a PDE holds an :class:`AbstractFunctionalField` (batched switch)."""
        nodes = scimba.tree_util.tree_leaves(
            self.batched_pdes,
            is_leaf=lambda node: isinstance(node, AbstractFunctionalField),
        )
        return any(isinstance(node, AbstractFunctionalField) for node in nodes)

    def project(
        self,
        key: KEY_TYPE,
        n_epochs: int,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        verbose: bool = False,
        scan_chunk: int | None = None,
    ) -> tuple[KEY_TYPE, EnsemblePINNProjector]:
        """Train every member for ``n_epochs`` steps, in scans of ``scan_chunk``.

        The chunk is the largest divisor of ``n_epochs`` not above
        ``scan_chunk``, as in :meth:`Projector.project`. ``None``: 20, or 1
        when the PDEs carry a registry functional field (slower in a scan,
        see the notes).

        Args:
            key: The random state.
            n_epochs: Optimisation steps.
            n_colloc: Interior collocation points.
            n_bc_colloc: Boundary collocation points.
            n_ic_colloc: Initial-condition collocation points.
            verbose: Print the mean and worst member loss after each chunk.
            scan_chunk: Epochs per compiled call; ``0`` or ``1``: one per epoch.

        Returns:
            The new random state and this projector, trained.
        """
        if scan_chunk is None:
            scan_chunk = 1 if self._has_registry_field() else 20
        if scimba.get_backend() == "torch" and scimba.get_torch_compile() != "off":
            scan_chunk = 1  # as in `Projector._project_chunks`
        chunk = _chunk_size(n_epochs, scan_chunk)
        counts = tuple(_freeze(c) for c in (n_colloc, n_bc_colloc, n_ic_colloc))

        # Keep each member's best space, as `Projector.project` does.
        space, optimizer = self.space, self.optimizer
        best_space = space
        best_total = scimba.xp.full((self.n_members,), scimba.xp.inf)
        history = []
        for start in range(0, n_epochs, chunk):
            (space, key, optimizer, best_space, best_total), totals = _scan_train(
                self.sampler,
                space,
                key,
                optimizer,
                best_space,
                best_total,
                self.batched_pdes,
                n_epochs=chunk,
                counts=counts,
            )
            history.append(totals)
            if verbose:
                print(
                    f"  epoch {start + chunk}/{n_epochs}  "
                    f"mean {float(scimba.xp.mean(best_total)):.3e}  "
                    f"worst {float(scimba.xp.max(best_total)):.3e}"
                )
        self.space, self.optimizer = best_space, optimizer
        self.best_loss = best_total
        self.losses_history = scimba.xp.concatenate(history)
        return key, self

    def evaluate(self, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """Evaluate every member at the same points.

        Args:
            x: The evaluation points, shared by all members.

        Returns:
            An array whose leading axis is the member.
        """

        def member_evaluate(space):
            return scimba.vmap(lambda point: space.models[0](point))(x)

        return scimba.vmap(member_evaluate)(self.space)
