"""Batched projector for models whose output is a field on fixed nodes.

``DiscreteBatchedProjector`` fits an operator to pairs ``(u, v)`` of discrete
functions (no physical model): one model call gives the whole field of a
problem, the targets are fixed arrays. The operator is written for one sample;
the batch axis is added by ``scimba.vmap``. Its former name ``NOProjector``
stays in :mod:`...no_projectors`.

ENG, MFENG and ANaGRAM are available (:class:`DiscreteResidualRows`): the
data loss is a mean over ``S x M`` entries (sample, node), whose Gauss-Newton
matrix is ``sum_s sum_m w r_{s,m}' r_{s,m}'^T``, with the loss's own weight.
"""

from __future__ import annotations

import functools
from functools import partial
from typing import Any, Callable, Sequence

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.batched_projectors import (
    BATCHED_PHYSICS_OPTIMIZERS,
    ROW_INDICES_KEY,
    AbstractBatchedProjector,
    draw_rows_without_replacement,
    rows_jacobian,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    ProjectorLosses,
    ScimbaMSE,
    ScimbaWeightedLoss,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, strip_weak_types
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

KEY_TYPE = scimba.xp.ndarray

#: The single label under which the operator's data loss is filed.
DATA_LABEL = "data"


def _weights_key(losses: ProjectorLosses) -> tuple:
    """The loss weights as plain floats: ``ProjectorLosses`` equality ignores them."""
    return tuple(
        (label, tuple(float(w) for w in losses.get_weights(label)))
        for label in losses.losses
    )


def _memoised_losses_function(losses: ProjectorLosses) -> Callable:
    """The jitted loss, built once per ``ProjectorLosses`` and weights (memoised).

    The weights are part of the key: the loss closes over ``losses``, so they
    are constants of the compiled function, and two projectors that differ by a
    weight only must not share it.

    Args:
        losses: the losses.

    Returns:
        the jitted loss ``(operator, sample_dict) -> losses dict``.
    """
    return _memoised_losses_function_keyed(losses, _weights_key(losses))


@functools.lru_cache(maxsize=None)
def _memoised_losses_function_keyed(
    losses: ProjectorLosses, weights: tuple
) -> Callable:
    """The jitted loss for one (losses, weights) pair."""
    del weights  # only part of the cache key

    def losses_function(operator: AbstractNeuralOperator, sample_dict: dict):
        batch = sample_dict[DATA_LABEL]
        targets = batch[-1]
        # in_axes=(0, 0): each simulation carries its own parameter.
        predictions = scimba.vmap(operator)(*batch[:-1])
        return losses({DATA_LABEL: ((predictions,), (targets,))})

    return scimba.jit(losses_function)


@partial(scimba.jit, static_argnames=("batch_size",))
def _one_step(
    operator: AbstractNeuralOperator,
    optimizer: AbstractOptimizer,
    key: KEY_TYPE,
    inputs: Any,
    params: NDARRAY_TYPE | None,
    targets: NDARRAY_TYPE,
    batch_size: int,
) -> tuple:
    """One optimisation step on one minibatch of pairs."""
    key, subkey = scimba.random.split(key)
    indices = scimba.random.choice(
        subkey, targets.shape[0], (batch_size,), replace=False
    )
    batch = (scimba.tree_map(lambda a: a[indices], inputs),)
    if params is not None:
        batch += (params[indices],)
    batch += (targets[indices],)
    sample_dict = {DATA_LABEL: batch}
    draw = getattr(getattr(optimizer, "evaluator", None), "draw_row_indices", None)
    if draw is not None:
        key, indices = draw(key, sample_dict)
        if indices:
            sample_dict[ROW_INDICES_KEY] = indices
    loss, new_operator, optimizer = optimizer.update(operator, sample_dict)
    return loss, new_operator, key, optimizer


class _OneComponent:
    """The residual description ENG reads: one real component per row."""

    size = 1


class _DataLabelOnly:
    """The residual dicts of the discrete loss: the data label alone."""

    physical_residuals: dict = {}
    data_residuals = {DATA_LABEL: _OneComponent()}


class DiscreteResidualRows:
    """The rows of the data loss of a discrete operator, for ENG and co.

    Takes the place of the ``Evaluator`` of a ``Projector`` (see
    ``_residual_jacobians`` in ``optimizers.py``). A row is a pair (sample ``s``
    of the mini-batch, entry ``m`` of the output field): the loss is the mean
    over these ``S M`` entries, so ``G = sum_s sum_m w r r^T`` with the weight
    ``w / (S M)`` of the loss is its Gauss-Newton matrix. One model call gives
    all the entries of a sample: the Jacobian is taken sample by sample
    (``jacfwd`` when ``n_theta`` is at most the rows of a sample, ``jacrev``
    otherwise, see ``rows_jacobian``) and vmapped over the samples.

    With ``nodes_per_sample``, each step uses ``n`` of the ``M`` entries of
    each sample, drawn uniformly without replacement, independently per sample
    (:meth:`draw_row_indices`, the mechanism of ``points_per_model``). The rows
    are weighted with ``S n`` in place of ``S M``: the subsampled sum is an
    unbiased estimate of the loss, and residuals, Gram and gradient use the
    same rows.

    Args:
        nodes_per_sample: ``None`` (every entry) or the number ``n`` of entries
            per sample (ignored when at least ``M``).

    Raises:
        ValueError: ``nodes_per_sample`` is not a positive integer.
    """

    def __init__(self, nodes_per_sample: int | None = None) -> None:
        if nodes_per_sample is not None and int(nodes_per_sample) < 1:
            raise ValueError("nodes_per_sample must be a positive integer")
        self.physical_model = _DataLabelOnly()
        self.nodes_per_sample = nodes_per_sample

    @staticmethod
    def _n_entries(batch: tuple) -> tuple[int, int]:
        targets = batch[-1]
        return int(targets.shape[0]), int(scimba.xp.size(targets[0]))

    def _rows_per_sample(self, n_entries: int) -> int:
        """Entries used by each sample at a step (static)."""
        n = self.nodes_per_sample
        return int(n) if n is not None and 0 < int(n) < n_entries else n_entries

    def draw_row_indices(self, key: Any, sample_dict: dict) -> tuple[Any, dict]:
        """The entries each sample uses this step, ``{DATA_LABEL: (S, n)}``.

        When no entry is dropped (``nodes_per_sample`` None or at least ``M``),
        the key is returned unchanged and the dict is empty.

        Args:
            key: the random generator state,
            sample_dict: ``{DATA_LABEL: batch}``.

        Returns:
            ``(key, indices)``.
        """
        n_samples, n_entries = self._n_entries(sample_dict[DATA_LABEL])
        n = self._rows_per_sample(n_entries)
        if n == n_entries:
            return key, {}
        key, indices = draw_rows_without_replacement(key, n_samples, n_entries, n)
        return key, {DATA_LABEL: indices}

    def n_rows(self, sample_dict: dict) -> int:
        """The number of rows of the Gauss-Newton system (static).

        Args:
            sample_dict: ``{DATA_LABEL: batch}``.

        Returns:
            ``S * M`` (``S * n`` with ``nodes_per_sample``).
        """
        n_samples, n_entries = self._n_entries(sample_dict[DATA_LABEL])
        return n_samples * self._rows_per_sample(n_entries)

    def residual_jacobians(
        self,
        space: AbstractNeuralOperator,
        sample_dict: dict,
        partition: Callable,
        combine: Callable,
        with_values: bool = True,
        with_jac: bool = True,
    ) -> list[tuple[str, bool, Any, Any, Any, int]]:
        """The stacked residuals of the data label and their Jacobian.

        Args:
            space: the operator.
            sample_dict: ``{DATA_LABEL: batch}``, the batch being the
                arguments of the operator and the targets; with
                ``nodes_per_sample`` also the drawn entries under
                ``ROW_INDICES_KEY``.
            partition: splits active from frozen parameters.
            combine: its inverse.
            with_values: whether to return the residuals.
            with_jac: whether to return the Jacobians.

        Returns:
            ``[(label, True, residual, rhs, jacobian, n_rows)]`` as
            ``_residual_jacobians``: residual ``(S n, 1)`` (the target already
            subtracted, ``rhs`` zero), Jacobian ``(S n, 1, n_theta)``.
        """
        batch = sample_dict[DATA_LABEL]
        n_samples, n_entries = self._n_entries(batch)
        n_used = self._rows_per_sample(n_entries)
        indices = sample_dict.get(ROW_INDICES_KEY, {}).get(DATA_LABEL)
        assert (indices is not None) == (n_used < n_entries), (
            "nodes_per_sample is set: the sample dict needs the step's rows "
            "(DiscreteResidualRows.draw_row_indices, under ROW_INDICES_KEY)"
        )
        args = batch if indices is None else (*batch, indices)
        axes = (None,) + (0,) * len(args)
        rows = n_samples * n_used

        def residual(operator, *sample):
            if indices is None:
                *inputs, target = sample
                return (operator(*inputs) - target).reshape(-1)
            *inputs, target, idx = sample
            return (operator(*inputs) - target).reshape(-1)[idx]

        jac = values = None
        if with_jac:
            active, frozen = partition(space)
            theta, unravel = scimba.ravel(active)
            n_theta = int(theta.shape[0])

            def flat(th, *sample):
                r = residual(combine(unravel(th), frozen), *sample)
                return r, r

            def all_samples(jac_fn):
                return scimba.vmap(jac_fn(flat, has_aux=True), in_axes=axes)(
                    theta, *args
                )

            jac, values = rows_jacobian(all_samples, n_theta, n_used, space)
        elif with_values:
            values = scimba.vmap(residual, in_axes=axes)(space, *args)

        res = values.reshape(rows, 1) if with_values else None
        jac_k = jac.reshape(rows, 1, jac.shape[-1]) if with_jac else None
        zero = scimba.xp.zeros((1, 1)) if with_values else None
        return [(DATA_LABEL, True, res, zero, jac_k, rows)]


class DiscreteBatchedProjector(AbstractBatchedProjector):
    """Fit a model with a discrete output to pairs of discrete functions.

    Formerly ``NOProjector`` (still importable under that name). One call of
    the model gives the whole field of a sample on fixed nodes, DOFs or a
    grid, so the loss rows are the (sample, node) entries of the field and are
    fixed once for all.

    Args:
        operator: the model to train; a neural operator on discrete functions,
            or any pytree callable on one sample, e.g. a
            :class:`GridEvaluation` of a hybrid solver operator,
        data: ``(inputs, targets)``, or ``(inputs, params, targets)`` when the
            problem is parametric. All share a leading sample axis (``inputs``
            may be a pytree of batched arrays, e.g. a batch of models),
        optimizer: the optimizer name, any key of ``NATIVE_OPTIMIZERS``
            ("Adam", "AdamW", "Muon", "Momentum", "LC-Momentum",
            "LCD-Momentum", "L-BFGS", "SS-BFGS", "SS-Broyden") or of
            ``BATCHED_PHYSICS_OPTIMIZERS`` ("ENG", "MFENG", "ANaGRAM", the
            Gauss-Newton rows being (sample, node), see
            :class:`DiscreteResidualRows`), defaults to "Adam"; any other name
            raises ``NotImplementedError``,
        **kwargs: Additional keyword arguments.

    Keyword Args:
        nodes_per_sample (int | None): ENG, MFENG and ANaGRAM only: the entries
            of each sample's field that the rows use at each step, drawn at
            random per sample; the rows are weighted so that their sum
            estimates the loss without bias. The line search still evaluates
            the loss on all the entries. Defaults to None (every entry).
        weight (float): the weight of the data loss; defaults to 1.
        loss (ScimbaWeightedLoss): the loss itself; defaults to
            :class:`ScimbaMSE`.

    Raises:
        ValueError: inputs and targets do not share their sample axis, or
            ``nodes_per_sample`` given to an optimizer other than ENG, MFENG
            and ANaGRAM.
    """

    def __init__(
        self,
        operator: AbstractNeuralOperator,
        data: Sequence[NDARRAY_TYPE],
        optimizer: str = "Adam",
        **kwargs,
    ):
        if len(data) == 2:
            inputs, targets = data
            params = None
        elif len(data) == 3:
            inputs, params, targets = data
        else:
            raise ValueError(
                "data must be (inputs, targets) or (inputs, params, targets), "
                f"got {len(data)} arrays"
            )

        sizes = [targets.shape[0]]
        if hasattr(inputs, "shape"):
            sizes.append(inputs.shape[0])
        if params is not None:
            sizes.append(params.shape[0])
        if len(set(sizes)) != 1:
            raise ValueError(
                f"inputs, params and targets must share their sample axis, got {sizes}"
            )

        self.operator = operator
        # scimba.xp, hence children: traced, not baked into the HLO.
        self.inputs = scimba.xp.asarray(inputs) if hasattr(inputs, "shape") else inputs
        self.targets = scimba.xp.asarray(targets)
        self.params = None if params is None else scimba.xp.asarray(params)

        loss: ScimbaWeightedLoss = kwargs.pop(
            "loss", ScimbaMSE(kwargs.pop("weight", 1.0))
        )
        nodes_per_sample = kwargs.pop("nodes_per_sample", None)
        if nodes_per_sample is not None and not (
            isinstance(optimizer, str) and optimizer in BATCHED_PHYSICS_OPTIMIZERS
        ):
            raise ValueError(
                f"nodes_per_sample applies to {BATCHED_PHYSICS_OPTIMIZERS} only"
            )
        self._init_losses({DATA_LABEL: (loss,)}, kwargs)
        self.losses_function = self.build_losses_function()
        self.optimizer: AbstractOptimizer = self._build_optimizer(
            optimizer,
            self.operator,
            self.losses_function,
            self.losses_function,
            lambda: DiscreteResidualRows(nodes_per_sample),
            kwargs,
        )
        self._init_state()

    def _state_name(self) -> str:
        return "operator"

    def build_losses_function(self) -> Callable:
        """Build the loss as a function of (operator, batch).

        Returns:
            a function of (operator, sample dict) returning the loss dict.
        """
        return _memoised_losses_function(self.losses)

    @property
    def n_samples(self) -> int:
        """The number of pairs in the dataset.

        Returns:
            the size of the sample axis.
        """
        return int(self.targets.shape[0])

    def evaluate(
        self,
        inputs: NDARRAY_TYPE | None = None,
        params: NDARRAY_TYPE | None = None,
    ) -> NDARRAY_TYPE:
        """Apply the trained operator to a batch of samples.

        Args:
            inputs: the samples; defaults to the training inputs,
            params: their parameters; defaults to the training ones.

        Returns:
            the operator's outputs, one per sample.
        """
        batch_inputs = self.inputs if inputs is None else inputs
        batch_params = self.params if params is None else params
        if batch_params is None:
            return scimba.vmap(self.operator)(batch_inputs)
        return scimba.vmap(self.operator)(batch_inputs, batch_params)

    def project(
        self,
        key: KEY_TYPE,
        operator: AbstractNeuralOperator,
        n_epochs: int,
        batch_size: int | None = None,
        verbose: bool = False,
        *,
        tqdm_desc: str = "Training",
    ) -> tuple[KEY_TYPE, DiscreteBatchedProjector]:
        """The main training loop, with the signature of ``Projector.project``.

        Args:
            key: the random generator state,
            operator: the operator to train,
            n_epochs: the number of optimisation steps,
            batch_size: the minibatch size; defaults to the whole dataset,
            verbose: whether to print each new best loss,
            tqdm_desc: the progress bar's description.

        Returns:
            a new random generator state, and a new projector holding the best
            operator found.
        """
        n_batch = self.n_samples if batch_size is None else batch_size
        inputs, params, targets = self.inputs, self.params, self.targets

        def step(operator, key, optimizer):
            loss, operator, key, optimizer = _one_step(
                operator, optimizer, key, inputs, params, targets, n_batch
            )
            return loss, operator, key, optimizer

        # One compilation of the step, not two: see `strip_weak_types`.
        return self._run_epochs(
            step,
            strip_weak_types(operator),
            strip_weak_types(self.optimizer),
            key,
            n_epochs,
            verbose,
            tqdm_desc=tqdm_desc,
        )


class GridEvaluation(ScimbaPytree):
    """A hybrid solver operator seen as a map from a model to its nodal field.

    ``GalerkinSolverOperator`` solves one model, then evaluates the expansion.
    Fixing the points makes it a discrete operator: one sample (a model) in, the
    field on the grid out (one solve per model, not per point), which is what
    :class:`DiscreteBatchedProjector` fits.

    Args:
        operator: the solver operator (its learned basis is what is trained),
        points: ``(n, d)``, the fixed evaluation points.
    """

    def __init__(self, operator: Any, points: NDARRAY_TYPE):
        self.operator = operator
        self.points = points

    def __call__(self, pde: Any) -> NDARRAY_TYPE:
        """The field of one model on the grid.

        Args:
            pde: one (non-batched) model.

        Returns:
            the field at ``points``.
        """
        op = self.operator
        return op.evaluate_at(op.propagator(op.encoder(pde)), self.points)

    def ndof(self) -> int:
        """Number of active parameters, counted by :func:`auto_partition`.

        Returns:
            the number of active parameters.
        """
        active_params, _ = auto_partition(self)
        theta, _ = scimba.ravel(active_params)
        return int(scimba.xp.size(theta))
