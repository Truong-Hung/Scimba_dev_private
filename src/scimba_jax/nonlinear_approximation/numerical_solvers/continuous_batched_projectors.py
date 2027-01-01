"""Batched projector for models evaluated at any point (continuous output).

``ContinuousBatchedProjector`` trains one model over a family of physical
problems: the solution is evaluated at points sampled per step. Its former name
``ContinuousBatchedProjector`` stays in :mod:`...physic_no_projectors`.
"""

from __future__ import annotations

import copy
from functools import partial
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DEFAULT_N_BC_COLLOC,
    DEFAULT_N_COLLOC,
    DEFAULT_N_DL_COLLOC,
    DEFAULT_N_IC_COLLOC,
    SAMPLE_TYPE,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.batched_projectors import (
    BATCHED_PHYSICS_OPTIMIZERS,
    ROW_INDICES_KEY,
    AbstractBatchedProjector,
    draw_rows_without_replacement,
    rows_jacobian,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import (
    Evaluator,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    PHYSICS_OPTIMIZERS,
    _freeze,
    _merge_static_leaves,
    _split_static_leaves,
    _thaw,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import (
    EVAL_TYPE,
    LOSS_VALUE_TYPE,
    LOSSES_DICT_TYPE,
    ProjectorLosses,
    ScimbaMSE,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
    _make_grad_theta_partial,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import (
    BoundaryResidual,
    InitialResidual,
)
from scimba_jax.physical_models.model_sampler import ModelSampler
from scimba_jax.utils.format_tensor import _make_tuple, _normalize_shape
from scimba_jax.utils.scimba_pytree import dynamic, strip_weak_types

NDARRAY_TYPE = scimba.xp.ndarray
KEY_TYPE = scimba.xp.ndarray
PDE_TYPE = AbstractPhysicalModel

DEFAULT_N_MODELS = 10

#: Where the batch of models travels in the sample dict handed to a physics
#: optimizer (ENG and co. take ``(space, sample_dict)``, no ``batched_pdes``).
BATCHED_PDES_KEY = "__batched_pdes__"

#: The physics optimizers that read their rows through ``PhysicNOResidualRows``.
#: DSGNAR reads the evaluator's per-label internals and the RATATAM family its
#: own residual structure: not wired.
NO_PHYSICS_OPTIMIZERS = BATCHED_PHYSICS_OPTIMIZERS


def pack_batched_pdes(
    sample_dict: SAMPLE_TYPE, batched_pdes: AbstractPhysicalModel
) -> SAMPLE_TYPE:
    """The sample dict with the batch of models under ``BATCHED_PDES_KEY``.

    Args:
        sample_dict: the sample dict,
        batched_pdes: the batched models.

    Returns:
        A new dict.
    """
    return {**sample_dict, BATCHED_PDES_KEY: batched_pdes}


def unpack_batched_pdes(
    packed: SAMPLE_TYPE,
) -> tuple[SAMPLE_TYPE, AbstractPhysicalModel]:
    """The inverse of :func:`pack_batched_pdes`.

    Args:
        packed: a packed sample dict.

    Returns:
        ``(sample_dict, batched_pdes)``.
    """
    sample_dict = dict(packed)
    batched_pdes = sample_dict.pop(BATCHED_PDES_KEY)
    sample_dict.pop(ROW_INDICES_KEY, None)
    return sample_dict, batched_pdes


class _ResidualLabels:
    """The residual dicts of a model, without its other hooks.

    ENG reads ``physical_model.physical_residuals`` / ``data_residuals`` and
    calls ``pre_computation_without_diff`` when the model has one; here the
    pre-computation happens per model, inside the assembly.
    """

    def __init__(self, physical_residuals: dict, data_residuals: dict):
        self.physical_residuals = physical_residuals
        self.data_residuals = data_residuals


class PhysicNOResidualRows:
    """The residual rows of a physics neural operator loss, for ENG and co.

    Takes the place of the ``Evaluator`` of a ``Projector``: ENG, MFENG and
    ANaGRAM read their rows through ``residual_jacobians`` and ``n_rows`` (see
    ``_residual_jacobians`` in ``optimizers.py``). A row is a pair (model ``s``
    of the step's batch, point ``i``); data rows are pairs (``s``, data point
    ``j``). For each label the rows of all the models are stacked, so the row
    weights (``_mse_row_scale``, from the loss) are those of the mean over
    ``S x N`` entries that the loss computes: ``G = sum_s sum_i w r r^T`` is
    the Gauss-Newton matrix of the loss itself.

    The Jacobian is taken model by model (one operator forward pass gives all
    the points of a model), ``jacfwd`` when ``n_theta`` is at most the number
    of rows of one model, ``jacrev`` otherwise, and vmapped over the models
    (``rows_jacobian``: reverse mode for a model without forward-mode rule,
    such as a solver operator, declared or found at trace time).

    With ``points_per_model``, each step uses ``n`` of the ``N`` points of a
    label for each model, drawn uniformly without replacement, independently
    per model (:meth:`draw_row_indices`). The rows are then weighted with
    ``S n`` in place of ``S N``: the subsampled sum is an unbiased Monte Carlo
    estimate of the loss, and the residuals, the Gram and the analytic
    gradient all use the same rows.

    Args:
        projector: the ``ContinuousBatchedProjector`` whose assembly gives the
            residuals.
        model: one (non-batched) model, for the residual labels and sizes.
        points_per_model: ``None`` (every point), an int (every label with more
            points than that), or ``{label: int}``.

    Raises:
        ValueError: ``points_per_model`` names a label the model does not have.
    """

    def __init__(
        self,
        projector: ContinuousBatchedProjector,
        model: AbstractPhysicalModel,
        points_per_model: int | dict[str, int] | None = None,
    ):
        self._assembly = projector.assembly_post_sampling
        self._split = projector.split_batched_samples
        physical = {} if projector.only_data else dict(model.physical_residuals)
        self.physical_model = _ResidualLabels(physical, dict(model.data_residuals))
        if isinstance(points_per_model, dict):
            unknown = set(points_per_model) - {k for k, _ in self._labels()}
            if unknown:
                raise ValueError(f"points_per_model: unknown labels {sorted(unknown)}")
        self.points_per_model = points_per_model

    def _subsampled_counts(
        self, points: SAMPLE_TYPE, data_vals: SAMPLE_TYPE
    ) -> dict[str, tuple[int, int]]:
        """``{label: (N, n)}`` for the labels subsampled at each step (static)."""
        spec = self.points_per_model
        if spec is None:
            return {}
        out = {}
        for (key, is_data), (n_all, _) in zip(
            self._labels(), self._full_counts(points, data_vals)
        ):
            n = spec.get(key) if isinstance(spec, dict) else spec
            if n is not None and 0 < int(n) < n_all:
                out[key] = (n_all, int(n))
        return out

    def draw_row_indices(
        self, key: KEY_TYPE, sample_dict: SAMPLE_TYPE, batched_pdes: Any
    ) -> tuple[KEY_TYPE, dict[str, NDARRAY_TYPE]]:
        """The points each model uses this step, ``{label: (S, n) indices}``.

        Uniform without replacement, independently per model. When no label
        is subsampled (``points_per_model`` None or at least every count), the
        key is returned unchanged and the dict is empty.

        Args:
            key: the random generator state.
            sample_dict: the step's sample dict (not packed).
            batched_pdes: the step's models.

        Returns:
            ``(key, indices)``.
        """
        points, _, data_vals, _ = self._split(sample_dict, batched_pdes)
        sub = self._subsampled_counts(points, data_vals)
        if not sub:
            return key, {}
        n_models = self._n_models(batched_pdes, data_vals)
        indices = {}
        for label, (n_all, n) in sub.items():
            key, indices[label] = draw_rows_without_replacement(key, n_models, n_all, n)
        return key, indices

    def _labels(self) -> list[tuple[str, bool]]:
        model = self.physical_model
        return [(key, False) for key in model.physical_residuals] + [
            (key, True) for key in model.data_residuals
        ]

    @staticmethod
    def _n_models(batched_pdes: Any, data_vals: SAMPLE_TYPE) -> int:
        """The number of models of the batch (static)."""
        for leaf in scimba.tree_leaves((data_vals, batched_pdes)):
            if isinstance(leaf, NDARRAY_TYPE):
                return int(leaf.shape[0])
        raise ValueError("the batch of models holds no array: its size is unknown")

    def _row_counts(
        self, points: SAMPLE_TYPE, data_vals: SAMPLE_TYPE
    ) -> list[tuple[int, int]]:
        """``(points used, size)`` of each label, for ONE model (static)."""
        sub = self._subsampled_counts(points, data_vals)
        return [
            (sub[key][1] if key in sub else n, size)
            for (key, _), (n, size) in zip(
                self._labels(), self._full_counts(points, data_vals)
            )
        ]

    def _full_counts(
        self, points: SAMPLE_TYPE, data_vals: SAMPLE_TYPE
    ) -> list[tuple[int, int]]:
        """``(points, size)`` of each label, for ONE model (static)."""
        model = self.physical_model
        counts = []
        for key, is_data in self._labels():
            if is_data:
                n = data_vals[key].shape[1]
                size = model.data_residuals[key].size
            else:
                inputs = points[key]
                n = 1 if len(inputs) == 0 else inputs[0].shape[0]
                size = model.physical_residuals[key].size
            counts.append((n, size))
        return counts

    def n_rows(self, sample_dict: SAMPLE_TYPE) -> int:
        """The number of rows of the Gauss-Newton system, all models (static).

        Args:
            sample_dict: a packed sample dict (see :func:`pack_batched_pdes`).

        Returns:
            ``S * sum_labels N_label * size_label`` (``n`` in place of ``N``
            for a subsampled label).
        """
        samples, batched_pdes = unpack_batched_pdes(sample_dict)
        points, _, data_vals, _ = self._split(samples, batched_pdes)
        per_model = sum(n * size for n, size in self._row_counts(points, data_vals))
        return self._n_models(batched_pdes, data_vals) * per_model

    def residual_jacobians(
        self,
        space: PhysicNOApproximationSpace,
        sample_dict: SAMPLE_TYPE,
        partition: Callable,
        combine: Callable,
        with_values: bool = True,
        with_jac: bool = True,
    ) -> list[tuple[str, bool, Any, Any, Any, int]]:
        """Every label's stacked residuals and their Jacobian w.r.t. theta.

        Args:
            space: the approximation space.
            sample_dict: a packed sample dict (see :func:`pack_batched_pdes`).
            partition: splits active from frozen parameters.
            combine: its inverse.
            with_values: whether to return the residuals.
            with_jac: whether to return the Jacobians.

        Returns:
            ``[(label, is_data, residual, rhs, jacobian, n_rows)]`` as
            ``_residual_jacobians``: residual ``(S N, size)`` (the right-hand
            side already subtracted, ``rhs`` zero), Jacobian
            ``(S N, size, n_theta)``, ``n_rows = S N`` (``S n`` for a label
            subsampled by ``points_per_model``).
        """
        indices = sample_dict.get(ROW_INDICES_KEY, {})
        samples, batched_pdes = unpack_batched_pdes(sample_dict)
        points, data_args, data_vals, in_axes = self._split(samples, batched_pdes)
        assert set(indices) == set(self._subsampled_counts(points, data_vals)), (
            "points_per_model is set: the sample dict needs the step's rows "
            "(PhysicNOResidualRows.draw_row_indices, under ROW_INDICES_KEY)"
        )
        labels = self._labels()
        counts = self._row_counts(points, data_vals)
        n_models = self._n_models(batched_pdes, data_vals)
        model_axes = (*in_axes[2:], 0)

        def take(arrays, idx):
            return tuple(a[idx] for a in arrays)

        def residuals(sp, pde, d_args, d_vals, idx):
            # This model's points: all of them, or the rows drawn for the step.
            pts = {k: take(v, idx[k]) if k in idx else v for k, v in points.items()}
            d_args = {k: take(v, idx[k]) if k in idx else v for k, v in d_args.items()}
            d_vals = {k: v[idx[k]] if k in idx else v for k, v in d_vals.items()}
            lhs_rhs = self._assembly(sp, pts, pde, d_args, d_vals)
            out = []
            for key, _ in labels:
                lhs, rhs = lhs_rhs[key]
                lhs = scimba.xp.concatenate([_normalize_shape(a) for a in lhs], -1)
                rhs = scimba.xp.concatenate([_normalize_shape(a) for a in rhs], -1)
                out.append(lhs - rhs)
            return tuple(out)

        jac = None
        if with_jac:
            active, frozen = partition(space)
            theta, unravel = scimba.ravel(active)
            n_theta = int(theta.shape[0])

            def flat(th, pde, d_args, d_vals, idx):
                res = residuals(combine(unravel(th), frozen), pde, d_args, d_vals, idx)
                return scimba.xp.concatenate([r.reshape(-1) for r in res]), res

            per_model_rows = sum(n * size for n, size in counts)

            def all_models(jac_fn):
                def one_model(pde, d_args, d_vals, idx):
                    return jac_fn(flat, has_aux=True)(theta, pde, d_args, d_vals, idx)

                return scimba.vmap(one_model, in_axes=model_axes)(
                    batched_pdes, data_args, data_vals, indices
                )

            jac, values = rows_jacobian(all_models, n_theta, per_model_rows, space)
        elif with_values:

            def one_model_values(pde, d_args, d_vals, idx):
                return residuals(space, pde, d_args, d_vals, idx)

            values = scimba.vmap(one_model_values, in_axes=model_axes)(
                batched_pdes, data_args, data_vals, indices
            )

        out = []
        offset = 0
        for i, ((key, is_data), (n, size)) in enumerate(zip(labels, counts)):
            rows = n_models * n
            res = values[i].reshape(rows, size) if with_values else None
            jac_k = None
            if with_jac:
                assert jac is not None
                block = jac[:, offset : offset + n * size, :]
                jac_k = block.reshape(rows, size, block.shape[-1])
            offset += n * size
            zero = scimba.xp.zeros((1, size)) if with_values else None
            out.append((key, is_data, res, zero, jac_k, rows))
        return out


@partial(scimba.jit, static_argnames=("treedef", "mask", "static_leaves", "counts"))
def _one_step_jit(
    dynamic_leaves: list,
    space: PhysicNOApproximationSpace,
    key: KEY_TYPE,
    optimizer: AbstractOptimizer,
    treedef: Any,
    mask: tuple,
    static_leaves: tuple,
    counts: tuple,
) -> tuple:
    """One optimization step of :meth:`ContinuousBatchedProjector.project`.

    Module level, with the projector passed in pieces (as ``_scan_train`` of
    ``projectors``): two projectors built alike share the compiled step.

    Args:
        dynamic_leaves: the projector's traceable leaves.
        space: the approximation space.
        key: the random generator state.
        optimizer: the optimizer.
        treedef: the projector's structure.
        mask: which leaves are traceable.
        static_leaves: the others (callables).
        counts: the collocation counts, frozen (see ``_freeze``).

    Returns:
        ``(loss, space, key, optimizer)``.
    """
    projector = _merge_static_leaves(treedef, mask, dynamic_leaves, static_leaves)
    step = projector._one_step_function(*(_thaw(c) for c in counts))
    return step(space, key, optimizer)


class ContinuousBatchedProjector(AbstractBatchedProjector):
    """Projector of a family of problems, the solution evaluated at any point.

    Formerly ``PhysicNOProjector`` (still importable under that name). The loss
    is ``E_s int_Omega l(r_s(x))`` with the points ``x`` sampled per step and
    shared by the problems ``s`` of the step.

    Args:
        models: the physical models
        space: neural operator's the approximation space,
        domain_sampler: the sampler or integrator of the pysical domain,
        optimizer: the optimizer to be used, any key of ``NATIVE_OPTIMIZERS``
            ("Adam", "AdamW", "Muon", "Momentum", "LC-Momentum",
            "LCD-Momentum", "L-BFGS", "SS-BFGS", "SS-Broyden") or of
            ``NO_PHYSICS_OPTIMIZERS`` ("ENG", "MFENG", "ANaGRAM", whose rows
            are given by :class:`PhysicNOResidualRows`); defaults to "Adam",
        **kwargs: Additional keyword arguments.

    Keyword Args:
        weights (dict[str, tuple[float,...]]): the weights of residuals; defaults to 1.
            for interior residuals and 10. for boundary and initial cond. residuals.
        losses (dict[str, tuple[ScimbaWeightedLoss | ScimbaLoss,...]]): the loss to be
            used for residuals; default to MSE.
        points_per_model (int | dict[str, int] | None): ENG, MFENG and ANaGRAM
            only: the points of each label that each model's rows use at each
            step, drawn at random per model among the step's points (an int for
            every label with more points, or one per label); the rows are
            weighted so that their sum estimates the loss without bias. The
            line search still evaluates the loss on all the points. Defaults to
            None (every point).

    Raises:
        ValueError: weights keyword argument has incompatible len, or
            ``points_per_model`` given to another optimizer.
    """

    space: PhysicNOApproximationSpace = dynamic()
    domain_sampler: TensorizedSampler
    model_sampler: ModelSampler
    one_loss_by_equation: bool
    losses: ProjectorLosses = dynamic()
    losses_function: Callable[
        [PhysicNOApproximationSpace, SAMPLE_TYPE, PDE_TYPE], LOSS_VALUE_TYPE
    ]
    grad_loss_function: Callable[
        [PhysicNOApproximationSpace, SAMPLE_TYPE, PDE_TYPE], NDARRAY_TYPE
    ]
    partition: Callable
    combine: Callable
    optimizer: AbstractOptimizer = dynamic()
    best_loss: LOSS_VALUE_TYPE = dynamic()
    only_data: bool
    packs_pdes: bool
    key: KEY_TYPE = dynamic()

    def __init__(
        self,
        models: Sequence[AbstractPhysicalModel],
        space: PhysicNOApproximationSpace,
        domain_sampler: TensorizedSampler,
        optimizer: str = "Adam",
        **kwargs,
    ):
        self.space = space  # Warning: this will change as weights change
        self.domain_sampler = domain_sampler
        self.model_sampler = ModelSampler(models)
        self.domain_sampler.set_batched_data_samplers(
            self.model_sampler.batched_models.data_residuals
        )

        self.one_loss_by_equation = True
        self.only_data = kwargs.pop("only_data", False)

        default_weights = {}
        model = models[0]
        # residual weights
        if not self.only_data:
            for label in model.physical_residuals:
                weights = [1.0]
                if isinstance(model.physical_residuals[label], BoundaryResidual):
                    weights = [10.0]
                if isinstance(model.physical_residuals[label], InitialResidual):
                    weights = [10.0]
                    weights = weights * model.physical_residuals[label].size
                default_weights[label] = weights

        # data weights
        for label in model.data_residuals:
            default_weights[label] = [1.0] * model.data_residuals[label].size

        weights = kwargs.pop("weights", default_weights)
        if not (
            (
                self.only_data
                or (
                    all(label in weights for label in model.physical_residuals)
                    and all(
                        len(weights[label]) == model.physical_residuals[label].size
                        for label in model.physical_residuals
                    )
                )
            )
            and all(label in weights for label in model.data_residuals)
            and all(
                len(weights[label]) == model.data_residuals[label].size
                for label in model.data_residuals
            )
        ):
            err_msg_dict = {
                label: model.physical_residuals[label].size
                for label in model.physical_residuals
            }
            err_msg_dict = err_msg_dict | {
                label: model.data_residuals[label].size
                for label in model.data_residuals
            }
            raise ValueError(
                "Weights must be provided for all residuals and must have \
                correct lengths: %s"
                % err_msg_dict
            )

        # construct default residual losses
        default_losses = {}
        if not self.only_data:
            for label in model.physical_residuals:
                default_losses[label] = tuple(ScimbaMSE(w) for w in weights[label])

        # construct default data losses
        for label in model.data_residuals:
            default_losses[label] = tuple(ScimbaMSE(w) for w in weights[label])

        losses: LOSSES_DICT_TYPE = kwargs.pop("losses", default_losses)

        self._init_losses(losses, kwargs)

        self.losses_function = self.build_losses_function()
        # Not used.
        self.grad_loss_function = self.build_grad_loss_function()

        # Whether the optimizer takes the batch of models inside the sample
        # dict (the physics optimizers) or as a third argument (the others).
        self.packs_pdes = isinstance(optimizer, str) and optimizer in PHYSICS_OPTIMIZERS
        points_per_model = kwargs.pop("points_per_model", None)
        if points_per_model is not None and not (
            isinstance(optimizer, str) and optimizer in NO_PHYSICS_OPTIMIZERS
        ):
            raise ValueError(
                f"points_per_model applies to {NO_PHYSICS_OPTIMIZERS} only"
            )
        self.optimizer = self._build_optimizer(
            optimizer,
            self.space,
            self.losses_function,
            self.build_packed_losses_function(),
            lambda: PhysicNOResidualRows(self, model, points_per_model),
            kwargs,
        )

        self._init_state()

    def _state_name(self) -> str:
        return "space"

    def sample_physical_domain(
        self,
        key: KEY_TYPE,
        batched_pdes: AbstractPhysicalModel,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> tuple[KEY_TYPE, SAMPLE_TYPE]:
        """Samples all subdomains and labels.

        Args:
            key: the random generator state,
            batched_pdes: the batched pdes to sample the data from,
            n: number of collocation points for each subdomain (default: 1000),
            n_bc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic: number of collocation points for each initial condition
                (default: 1000),
            n_dl: number of collocation points for each data loss (default: 1000).

        Returns:
            a new random generator state and a dict of samples
        """
        return self.domain_sampler.sample_with_batched_pdes(
            key, batched_pdes, n, n_bc, n_ic, n_dl
        )

    def sample_physical_models(
        self,
        key: KEY_TYPE,
        n: int = DEFAULT_N_MODELS,
    ) -> tuple[KEY_TYPE, AbstractPhysicalModel, NDARRAY_TYPE]:
        """Samples all subdomains and labels.

        Args:
            key: the random generator state,
            n: number of models (default: 10),

        Returns:
            a new random generator state, a batched tensor of
                physical models and indexes
        """
        return self.model_sampler.sample(key, n)

    def assembly_post_sampling(
        self,
        space: PhysicNOApproximationSpace,
        sample_dict: SAMPLE_TYPE,
        model: AbstractPhysicalModel,
        data_args_dict: SAMPLE_TYPE,
        data_vals_dict: SAMPLE_TYPE,
    ) -> EVAL_TYPE:
        """Evaluates the (LHS, RHS) for a model at a dict of samples.

        The ``pre_computation_without_diff`` values are ``stop_gradient``-ed.

        Args:
            space: an approximation space,
            sample_dict: the sample dict.
            model: the physical model,
            data_args_dict: the dict of sampled data args
            data_vals_dict: the dict of sampled data vals

        Returns:
            a dict of tuples (LHS, RHS)
        """
        lhs_rhs_dict: EVAL_TYPE = {}

        precomputed: dict = scimba.lax.stop_gradient(
            model.pre_computation_without_diff(space, sample_dict)
        )

        evaluator = Evaluator(model, space)
        betas = space.get_intermediate_values(model)

        if not self.only_data:
            for key in model.physical_residuals:
                new_args = (*sample_dict[key], *betas)
                lhs_rhs_dict[key] = (
                    _make_tuple(
                        evaluator.evaluate_physical_residual(
                            key, space, *new_args, precomputed=precomputed
                        ),
                        self.one_loss_by_equation,
                    ),
                    _make_tuple(
                        evaluator.evaluate_rhs_physical_residual(
                            key, *sample_dict[key]
                        ),
                        self.one_loss_by_equation,
                    ),
                )
        for key in model.data_residuals:
            new_args = (*data_args_dict[key], *betas)
            lhs_rhs_dict[key] = (
                _make_tuple(
                    evaluator.evaluate_data_residual(key, space, *new_args),
                    self.one_loss_by_equation,
                ),
                _make_tuple(data_vals_dict[key], self.one_loss_by_equation),
            )

        return lhs_rhs_dict

    def batched_assembly_post_sampling(
        self,
        space: PhysicNOApproximationSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: AbstractPhysicalModel,
    ) -> EVAL_TYPE:
        """Evaluates the (LHS, RHS) at a dict of samples.

        The ``pre_computation_without_diff`` values are ``stop_gradient``-ed.

        Args:
            space: an approximation space,
            sample_dict: the sample dict,
            batched_pdes: the batched models.

        Returns:
            a dict of tuples (LHS, RHS)
        """

        def func(space, samples, pde, data_args, data_vals):
            return self.assembly_post_sampling(
                space, samples, pde, data_args, data_vals
            )

        nsample_dict, data_args_dict, data_vals_dict, vmap_in_axes = (
            self.split_batched_samples(sample_dict, batched_pdes)
        )
        return scimba.vmap(func, vmap_in_axes)(
            space, nsample_dict, batched_pdes, data_args_dict, data_vals_dict
        )

    def split_batched_samples(
        self, sample_dict: SAMPLE_TYPE, batched_pdes: AbstractPhysicalModel
    ) -> tuple[SAMPLE_TYPE, SAMPLE_TYPE, SAMPLE_TYPE, tuple]:
        """The pieces of a sample dict that are shared or per model.

        The collocation points are shared by every model of the batch; the
        data values are per model, the data arguments shared or per model
        (``batchable_args``).

        Args:
            sample_dict: the sample dict,
            batched_pdes: the batched models.

        Returns:
            ``(points, data_args, data_vals, vmap_in_axes)``, the axes of
            ``(space, points, pde, data_args, data_vals)``.
        """
        data_args_dict = {}
        data_vals_dict = {}
        nsample_dict = {}
        for label in batched_pdes.data_residuals:
            data_args_dict[label] = sample_dict[label][:-1]
            data_vals_dict[label] = sample_dict[label][-1]
        for label in batched_pdes.physical_residuals:
            nsample_dict[label] = sample_dict[label]

        # decide whether data args are static or dynamic for all the batch
        batchable_args = False
        vmap_in_axes = (None, None, 0, None, 0)
        if len(data_args_dict):
            label = list(data_args_dict.keys())[0]
            ndim = list(data_args_dict.values())[0][0].ndim
            assert all(
                all(sam.ndim == ndim for sam in samples)
                for samples in data_args_dict.values()
            )
            batchable_args = ndim > 2

        if batchable_args:
            vmap_in_axes = (None, None, 0, 0, 0)

        return nsample_dict, data_args_dict, data_vals_dict, vmap_in_axes

    # Not used; kept for reference.
    def assembly(
        self,
        key: KEY_TYPE,
        space: PhysicNOApproximationSpace,
        n_m: int = DEFAULT_N_MODELS,
        n: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> tuple[KEY_TYPE, EVAL_TYPE]:
        """Samples all subdomains and labels and evaluates the (LHS, RHS).

        Args:
            key: the random generator state,
            space: an approximation space,
            n_m: the number of models to sample,
            n: number of collocation points for each subdomain (default: 1000),
            n_bc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic: number of collocation points for each initial condition
                (default: 1000),
            n_dl: number of collocation points for each data loss (default: 1000).

        Returns:
            a new random generator state and a dict of tuples (LHS, RHS)
        """
        key, batched_pdes, _ = self.sample_physical_models(key, n_m)
        key, sample_dict = self.sample_physical_domain(
            key, batched_pdes, n, n_bc, n_ic, n_dl
        )
        lhs_rhs_dict = self.batched_assembly_post_sampling(
            space, sample_dict, batched_pdes
        )
        return key, lhs_rhs_dict

    def build_losses_function(
        self,
    ) -> Callable[
        [PhysicNOApproximationSpace, SAMPLE_TYPE, AbstractPhysicalModel],
        LOSS_VALUE_TYPE,
    ]:
        """Build the losses function.

        Returns:
            a function that computes the losses for
                given approximation space and a sample dict.
        """

        def losses_function(
            space: PhysicNOApproximationSpace,
            sample_dict: SAMPLE_TYPE,
            batched_pdes: AbstractPhysicalModel,
        ) -> LOSS_VALUE_TYPE:
            lhs_rhs_dict = self.batched_assembly_post_sampling(
                space, sample_dict, batched_pdes
            )
            return self.losses(lhs_rhs_dict)

        return losses_function

    def build_packed_losses_function(
        self,
    ) -> Callable[[PhysicNOApproximationSpace, SAMPLE_TYPE], LOSS_VALUE_TYPE]:
        """The losses function of a physics optimizer, ``(space, packed)``.

        Returns:
            ``losses_function`` reading the batch of models from the packed
            sample dict (see :func:`pack_batched_pdes`).
        """

        def packed_losses_function(
            space: PhysicNOApproximationSpace, packed: SAMPLE_TYPE
        ) -> LOSS_VALUE_TYPE:
            sample_dict, batched_pdes = unpack_batched_pdes(packed)
            return self.losses_function(space, sample_dict, batched_pdes)

        return packed_losses_function

    def build_grad_loss_function(
        self,
    ) -> Callable[
        [PhysicNOApproximationSpace, SAMPLE_TYPE, AbstractPhysicalModel],
        NDARRAY_TYPE,
    ]:
        """Build the total loss grad wrt parameters theta function.

        Returns:
            a function that computes the grad wrt parameters theta of the total loss
                given approximation space and a sample dict.
        """

        def loss_function(
            space: PhysicNOApproximationSpace,
            sample_dict: SAMPLE_TYPE,
            batched_pdes: AbstractPhysicalModel,
        ) -> NDARRAY_TYPE:
            return self.losses_function(space, sample_dict, batched_pdes)["total"]

        grad_loss_function = _make_grad_theta_partial(
            loss_function, self.partition, self.combine
        )

        grad_loss_function = scimba.jit(grad_loss_function)

        return grad_loss_function

    def evaluate(
        self, physical_model: AbstractPhysicalModel, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluates the current approximation space at batch of features.

        Args:
            physical_model: a (non-batched) physical model.
            *args: batched features

        Returns:
            approximation space evaluated at inputs.
        """
        evaluator = Evaluator(physical_model, self.space)
        betas = self.space.get_intermediate_values(physical_model)
        new_args = (*args, *betas)
        return evaluator.evaluate_variables(self.space, *new_args)

    def evaluate_loss(
        self,
        space: PhysicNOApproximationSpace,
        batched_pdes: AbstractPhysicalModel,
        sample_dict: SAMPLE_TYPE,
    ) -> NDARRAY_TYPE:
        """Evaluates the total loss at a sample dict.

        Args:
            space: an approximation space,
            batched_pdes: the models for which to evaluate,
            sample_dict: the sample dict.

        Returns:
            the total loss
        """
        return self.losses_function(space, sample_dict, batched_pdes)["total"]

    def evaluate_losses(
        self,
        space: PhysicNOApproximationSpace,
        batched_pdes: AbstractPhysicalModel,
        sample_dict: SAMPLE_TYPE,
    ) -> LOSS_VALUE_TYPE:
        """Evaluates a dict of losses at a sample dict.

        Args:
            space: an approximation space,
            batched_pdes: the models for which to evaluate,
            sample_dict: the sample dict.

        Returns:
            a dict of losses
        """
        return self.losses_function(space, sample_dict, batched_pdes)

    def evaluate_grad_loss(
        self,
        space: PhysicNOApproximationSpace,
        batched_pdes: AbstractPhysicalModel,
        sample_dict: SAMPLE_TYPE,
    ) -> NDARRAY_TYPE:
        """Evaluates the grad wrt parameters theta of the total loss at a sample dict.

        Args:
            space: an approximation space,
            batched_pdes: the models for which to evaluate,
            sample_dict: the sample dict.

        Returns:
            the grad wrt parameters theta of the total loss
        """
        return self.grad_loss_function(space, sample_dict, batched_pdes)

    def build_one_step_optim(
        self,
        n_models: int = DEFAULT_N_MODELS,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
    ) -> Callable:
        """Construct a func applying one step of optimization.

        Args:
            n_models: number of models (default: 10)
            n_colloc: number of collocation points for each subdomain (default: 1000),
            n_bc_colloc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic_colloc: number of collocation points for each initial condition
                (default: 1000),
            n_dl_colloc: number of collocation points for each data loss
                (default: 1000).

        Returns:
            a func applying one step of optimization
        """
        return scimba.jit(
            self._one_step_function(
                n_models, n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc
            )
        )

    def _one_step_function(
        self,
        n_models: int,
        n_colloc: int | dict[str, int],
        n_bc_colloc: int | dict[str, int | dict[str, int]],
        n_ic_colloc: int | dict[str, int],
        n_dl_colloc: int | dict[str, int],
    ) -> Callable:
        """The step of :meth:`build_one_step_optim`, not compiled.

        Args:
            n_models: number of models,
            n_colloc: collocation points per subdomain,
            n_bc_colloc: collocation points per boundary condition,
            n_ic_colloc: collocation points per initial condition,
            n_dl_colloc: collocation points per data loss.

        Returns:
            ``one_step(space, key, optimizer)``.
        """
        sample_func = self.domain_sampler.build_sample_with_batched_pdes_func(
            n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc
        )
        sample_pdes = self.model_sampler.build_sample_func(n_models)

        def one_step(
            space: PhysicNOApproximationSpace,
            key: KEY_TYPE,
            optimizer: AbstractOptimizer,
        ) -> tuple[
            LOSS_VALUE_TYPE,
            PhysicNOApproximationSpace,
            KEY_TYPE,
            AbstractOptimizer,
        ]:
            key, batched_pdes, _ = sample_pdes(key)
            key, sample_dict = sample_func(key, batched_pdes)
            if self.packs_pdes:
                packed = pack_batched_pdes(sample_dict, batched_pdes)
                draw = getattr(optimizer.evaluator, "draw_row_indices", None)
                if draw is not None:
                    key, indices = draw(key, sample_dict, batched_pdes)
                    if indices:
                        packed[ROW_INDICES_KEY] = indices
                new_loss, new_space, optimizer = optimizer.update(space, packed)
            else:
                new_loss, new_space, optimizer = optimizer.update(
                    space, sample_dict, batched_pdes
                )
            assert isinstance(new_space, PhysicNOApproximationSpace)
            return new_loss, new_space, key, optimizer

        return one_step

    def project(
        self,
        key: KEY_TYPE,
        space: PhysicNOApproximationSpace,
        n_epochs: int,
        n_models: int = DEFAULT_N_MODELS,
        n_colloc: int | dict[str, int] = DEFAULT_N_COLLOC,
        n_bc_colloc: int | dict[str, int | dict[str, int]] = DEFAULT_N_BC_COLLOC,
        n_ic_colloc: int | dict[str, int] = DEFAULT_N_IC_COLLOC,
        n_dl_colloc: int | dict[str, int] = DEFAULT_N_DL_COLLOC,
        verbose: bool = False,
        *,
        tqdm_position: int = 0,
        tqdm_desc: str = "Training",
        tqdm_leave: bool = True,
    ) -> tuple[KEY_TYPE, ContinuousBatchedProjector]:
        """The main training loop.

        Args:
            key: the random generator state,
            space: an approximation space,
            n_epochs: the number of optimization steps to apply,
            n_models: the number of models (default: 10),
            n_colloc: number of collocation points for each subdomain (default: 1000),
            n_bc_colloc: number of collocation points for each boundary condition
                (default: 1000),
            n_ic_colloc: number of collocation points for each initial condition
                (default: 1000),
            n_dl_colloc: number of collocation points for each data loss
                (default: 1000).
            verbose: verbosity (defaults to False)
            tqdm_position: the progress bar's position.
            tqdm_desc: the progress bar's description.
            tqdm_leave: whether the progress bar stays once done.

        Returns:
            a new random generator state and a new projector with trained
                approximation space.
        """
        # The step compiled once per (projector structure, counts), not once
        # per call: a step closure built here is a new function to the jit at
        # every call (it recompiled all of the step, ~11 s on the FNO example).
        # Without its space and optimizer, which the step takes as arguments:
        # passed twice, they alias at the first step only, and torch.compile
        # recompiles when the aliasing changes.
        pieces = copy.copy(self)
        pieces.space, pieces.optimizer = None, None
        # As `Projector._training_view`: the history (never read by the step)
        # goes in empty and the leaves strongly typed, so that a second call
        # reuses the executable of the first.
        pieces.losses = self.losses.set_initial_losses_history(0)
        pieces = strip_weak_types(pieces)
        treedef, mask, dynamic_leaves, static_leaves = _split_static_leaves(pieces)
        counts = tuple(
            _freeze(c)
            for c in (n_models, n_colloc, n_bc_colloc, n_ic_colloc, n_dl_colloc)
        )

        def one_step_optim(space, key, optimizer):
            return _one_step_jit(
                dynamic_leaves,
                space,
                key,
                optimizer,
                treedef,
                mask,
                static_leaves,
                counts,
            )

        # One compilation of the step, not two: see `strip_weak_types`.
        return self._run_epochs(
            one_step_optim,
            strip_weak_types(space),
            strip_weak_types(self.optimizer),
            key,
            n_epochs,
            verbose,
            tqdm_position,
            tqdm_desc,
            tqdm_leave,
        )

    def plot(
        self,
        models: Sequence[AbstractPhysicalModel],
        n_visu: int = 500,
        exact_sols: Sequence[Callable] | [] = [],
        errors: Sequence[Callable] | [] = [],
        equal_aspect: bool = True,
        title: str = None,
        titles: Sequence[str] = [],
        **kwargs,
    ):
        """Plot facility.

        Args:
            models: the models for which we plot the no training
            n_visu: default 500,
            exact_sols: default [],
            errors: default [],
            equal_aspect: default True,
            title: default None,
            titles: default [],
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: incorrect arguments.
            NotImplementedError: wrong model type.
        """

        def force_aspect(ax, aspect=1):
            xleft, xright = ax.get_xlim()
            ybottom, ytop = ax.get_ylim()
            ax.set_aspect(abs((xright - xleft) / (ybottom - ytop)) * aspect)

        sizeofobjects = [4, 3]
        nbcols = 2
        nbmodels = len(models)
        if len(exact_sols) == nbmodels:
            if (self.space.model_type == "x") and (
                self.domain_sampler.list_sampler[0].domain.dim == 1
            ):
                pass
            else:
                nbcols += 1
        elif len(exact_sols):
            raise ValueError("exact_sols must be empty or of the same size as models")
        if len(errors) == nbmodels:
            nbcols += 1
        elif len(errors):
            raise ValueError("errors must be empty or of the same size as models")

        size_model = self.space.size_models[0]
        components = kwargs.get("components", range(size_model))
        nbcomponents = len(components)
        nblines = nbcomponents * nbmodels

        fig = plt.figure(
            figsize=(sizeofobjects[0] * nbcols, sizeofobjects[1] * nblines),
            layout="constrained",
        )

        axe_loss = fig.add_subplot(nblines, nbcols, 1)
        for label in self.losses.losses_history:
            if (label == "total") or (self.losses.losses_history[label].shape[1] == 1):
                axe_loss.semilogy(
                    self.losses.losses_history[label], label=label + " loss"
                )
            else:
                for i in range(self.losses.losses_history[label].shape[1]):
                    axe_loss.semilogy(
                        self.losses.losses_history[label][:, i],
                        label=label + "%d loss" % i,
                    )

        axe_loss.legend()
        axe_loss.set_title("loss history")

        n_contour = 256
        n_drawn_contours = 10

        if self.space.model_type in ["x_mu", "x"]:
            xy_box = np.array(self.domain_sampler.list_sampler[0].domain.bounds)
            dim_x = self.domain_sampler.list_sampler[0].domain.dim
            linspaces = [
                np.linspace(xy_box[i, 0], xy_box[i, 1], n_visu) for i in range(dim_x)
            ]
            xy_mesh = np.meshgrid(*linspaces, indexing="xy")
            xy = np.stack(xy_mesh, axis=-1).reshape((n_visu**dim_x, dim_x))
            total_dim = dim_x

        else:
            raise NotImplementedError(
                f"plot not implemented for model_type {self.space.model_type}"
            )

        if self.space.model_type in ["x_mu", "x_v_mu", "t_x_mu"]:
            dim_mu = self.sampler.list_sampler[-1].dim
        else:
            dim_mu = 0
        ones = scimba.xp.ones((xy.shape[0], dim_mu))
        if dim_mu > 0:
            mu = np.mean(np.array(self.sampler.list_sampler[-1].bounds), axis=-1) * ones
        else:
            mu = ones

        # evaluate self.space at xy, mu
        if self.space.model_type == "x_mu":
            data = [xy, mu]
        elif self.space.model_type == "x":
            data = [xy]
        elif self.space.model_type == "x_v_mu":
            data = [xy[:, 0:1], xy[:, 1:2], mu]
        elif self.space.model_type == "x_v":
            data = [xy[:, 0:1], xy[:, 1:2]]
        elif self.space.model_type == "t_x_mu":
            data = [xy[:, 0:1], xy[:, 1:2], mu]
        elif self.space.model_type == "t_x":
            data = [xy[:, 0:1], xy[:, 1:2]]

        for i in range(nbmodels):
            model = models[i]
            exact_sol = exact_sols[i] if len(exact_sols) == nbmodels else None
            error = errors[i] if len(errors) == nbmodels else None
            values = self.evaluate(model, *data)
            values = values.reshape((*((n_visu,) * total_dim), size_model))

            exact = scimba.xp.zeros_like(values)
            if exact_sol is not None:
                exact = exact_sol(*data)
                exact = exact.reshape((*((n_visu,) * total_dim), size_model))

            err = scimba.xp.zeros_like(values)
            if error is not None:
                err = exact_sol(*data)
                err = scimba.xp.abs(
                    exact.reshape((*((n_visu,) * total_dim), size_model)) - values
                )
                norm = (err**2).mean() ** 0.5

            for index, component in enumerate(components):
                axe_index = (nbcols * nbcomponents * i) + (nbcols * index) + 2
                axe_approx = fig.add_subplot(nblines, nbcols, axe_index)
                axe_index += 1

                if isinstance(component, int):
                    values_to_plot = values[..., component]
                    if exact_sol is not None:
                        exact_to_plot = exact[..., component]
                    if err is not None:
                        error_to_plot = err[..., component]
                else:
                    assert isinstance(component, dict)
                    main_domain_label = self.model.main_domain.get_label()
                    values_to_plot = values[..., component[main_domain_label]]
                    if exact_sol is not None:
                        exact_to_plot = exact[..., component[main_domain_label]]
                    if err is not None:
                        error_to_plot = err[..., component[main_domain_label]]

                    for label in component:
                        if not label == main_domain_label:
                            subdomain = self.model.main_domain.get_subdomain_from_label(
                                label
                            )
                            index_of_x_in_data = (
                                1 if self.space.model_type[0] == "t" else 0
                            )
                            condition = subdomain.is_inside(data[index_of_x_in_data])
                            condition = condition.reshape((n_visu, n_visu))
                            values_to_plot = scimba.at(values_to_plot)[condition].set(
                                values[condition, component[label]]
                            )
                            if exact_sol is not None:
                                exact_to_plot = scimba.at(exact_to_plot)[condition].set(
                                    exact[condition, component[label]]
                                )
                            if err is not None:
                                error_to_plot = scimba.at(error_to_plot)[condition].set(
                                    err[condition, component[label]]
                                )

                if exact_sol is not None:
                    if total_dim == 1:
                        axe_exact = axe_approx
                        axe_exact.plot(
                            xy_mesh[0], exact_to_plot, label="exact solution"
                        )
                        axe_exact.legend()
                    else:
                        axe_exact = fig.add_subplot(nblines, nbcols, axe_index)
                        axe_index += 1
                        im = axe_exact.contourf(
                            xy_mesh[0],
                            xy_mesh[1],
                            exact_to_plot,
                            n_contour,
                            vmax=values.max(),
                            cmap="turbo",
                            zorder=-9,
                        )
                        axe_exact.contour(
                            im,
                            levels=im.levels[:: n_contour // n_drawn_contours],
                            zorder=-9,
                            colors="white",
                            alpha=0.5,
                            linewidths=0.8,
                        )
                        fig.colorbar(im, ax=axe_exact)

                        if equal_aspect:
                            axe_exact.set_aspect("equal")
                        else:
                            force_aspect(axe_exact, aspect=1)

                if total_dim == 1:
                    axe_approx.plot(xy_mesh[0], values_to_plot, label="approximation")
                    axe_approx.legend()

                else:
                    im = axe_approx.contourf(
                        xy_mesh[0],
                        xy_mesh[1],
                        values_to_plot,
                        n_contour,
                        vmax=values.max(),
                        cmap="turbo",
                        zorder=-9,
                    )
                    axe_approx.contour(
                        im,
                        levels=im.levels[:: n_contour // n_drawn_contours],
                        zorder=-9,
                        colors="white",
                        alpha=0.5,
                        linewidths=0.8,
                    )
                    fig.colorbar(im, ax=axe_approx)

                if equal_aspect:
                    axe_approx.set_aspect("equal")
                else:
                    force_aspect(axe_approx, aspect=1)

                loc_title = titles[i] if len(titles) == nbmodels else ""
                axe_approx.set_title(loc_title)

                if error is not None:
                    axe_error = fig.add_subplot(nblines, nbcols, axe_index)
                    axe_index += 1

                    if total_dim == 1:
                        axe_error.plot(xy_mesh[0], error_to_plot, label="error")
                        axe_error.legend()

                    else:
                        im = axe_error.contourf(
                            xy_mesh[0],
                            xy_mesh[1],
                            error_to_plot,
                            n_contour,
                            vmax=err.max(),
                            cmap="turbo",
                            zorder=-9,
                        )
                        axe_error.contour(
                            im,
                            levels=im.levels[:: n_contour // n_drawn_contours],
                            zorder=-9,
                            colors="white",
                            alpha=0.5,
                            linewidths=0.8,
                        )
                        fig.colorbar(im, ax=axe_error)

                        if equal_aspect:
                            axe_error.set_aspect("equal")
                        else:
                            force_aspect(axe_error, aspect=1)

                    axe_error.set_title("error; $L^2$ norm: %.2e" % norm)

        if title is not None:
            fig.suptitle(title, fontsize="xx-large", ha="center")

        plt.show()
