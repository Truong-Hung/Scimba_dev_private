"""ScimBa approximation spaces."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

import scimba
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.scimba_module import ScimbaModule
from scimba_jax.utils.model_type import check_model_type
from scimba_jax.utils.scimba_pytree import (
    ScimbaPytree,
    dynamic,
)
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

PARAMVEC_FUNC_TYPE = ParamVecFunction | ParamFieldFunction | ParamScalarFunction

__all__ = [
    "AbstractApproxSpace",
    "ApproximationSpace",
    "default_post_processing",
    "default_pre_processing",
    "dofsl_pre_processing",
    "dynamic",
    "per_model",
    "typed_variable",
]


def default_pre_processing(*args: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, ...]:
    """Default pre-processing: concatenate arguments.

    Args:
        *args: input arguments to pre-process

    Returns:
        pre-processed arguments
    """
    if len(args) == 1:
        return (args[0],)
    else:
        return (scimba.xp.concatenate(args, axis=-1),)


def default_post_processing(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """Default post-processing: take first component.

    Args:
        *args: arguments post-process

    Returns:
        post-processed arguments
    """
    return args[0]


def dofsl_pre_processing(*args: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, ...]:
    """Concatenate the physical variables, keep the trailing dofsl argument apart.

    Args:
        *args: ``(x, [mu, ...], dofsl_stacked)``.

    Returns:
        A tuple ``(concatenated_physical_vars, dofsl_stacked)``.
    """
    return scimba.xp.concatenate(args[:-1], axis=-1), args[-1]


def typed_variable(
    var: ParamFunction,
    pre_processing: Callable,
    post_processing: Callable,
    type_var: str,
    size: int,
) -> PARAMVEC_FUNC_TYPE:
    """A model's ParamFunction with its processings, typed scalar, field or vec.

    Args:
        var: The ParamFunction of the model.
        pre_processing: Composed before the model.
        post_processing: Composed after the model.
        type_var: "scalar", "field" or "vec".
        size: Output size, for a "vec" variable.

    Returns:
        The typed variable.

    Raises:
        ValueError: If ``type_var`` is not one of vec, field, scalar.
    """
    var = var.compose_with_pre_processing(pre_processing)
    var = var.compose_post_processing_with(post_processing)
    if type_var == "scalar":
        return ParamScalarFunction(var.dims, var.fn, var.f_type)
    if type_var == "field":
        return ParamFieldFunction(var.dims, var.fn, var.f_type, "x")
    if type_var == "vec":
        return ParamVecFunction(size, var.dims, var.fn, var.f_type)
    raise ValueError(f"Unsupported variable type: {type_var}")


def per_model(
    processing: Callable | list[Callable], n_models: int, name: str
) -> list[Callable]:
    """One processing callable per model, a single one being repeated.

    Args:
        processing: A callable, or a list of callables.
        n_models: The number of models.
        name: The argument name, for the error message.

    Returns:
        A list of ``n_models`` callables.

    Raises:
        ValueError: If a list of another length than 1 or ``n_models`` is given.
    """
    processings = [processing] if callable(processing) else list(processing)
    if len(processings) == 1:
        processings *= n_models
    if len(processings) != n_models:
        raise ValueError(
            f"Number of {name} ({len(processings)}) must match number of models "
            f"({n_models})"
        )
    return processings


class AbstractApproxSpace(ScimbaPytree, ABC):
    """Abstract class for approximation spaces.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}).
        model_type: A string defining the model's type, e.g., "x_mu" or "t_x_n_mu".
        models: The parameterized approximation modules.
        types_models: The types of modules, either scalar, field or vec.
        size_models: The output sizes of the modules.
        pre_processings: The pre-processing funcs.
        post_processings: The post-processing funcs.
    """

    dims: dict[str, int] = {}  # input dims
    model_type: str = "x_mu"  # "x_mu", "x_t_mu",...
    models: Sequence[
        ScimbaModule | AbstractPhysicNO
    ]  # dynamic: pytree children (dynamic params)
    types_models: list[str] = []  # either scalar, field or vec
    size_models: list[int] = []
    pre_processings: list[Callable] = []
    post_processings: list[Callable] = []
    ndof: int = 0

    def __init__(
        self,
        dims: dict[str, int] = {},
        model_type: str = "x_mu",
        models: Sequence[ScimbaModule | AbstractPhysicNO] = [],
        types_models: list[str] = [],  # either scalar, field or vec
        size_models: list[int] = [],
        pre_processings: list[Callable] = [],
        post_processings: list[Callable] = [],
    ):
        self.dims = dict(dims)
        check_model_type(model_type, "model_type")
        self.model_type = model_type
        self.models = models
        # No `trainable` mark on the models: their own fields declare what is learned.
        self.types_models = types_models
        self.size_models = size_models
        self.pre_processings = pre_processings
        self.post_processings = post_processings

        # adjust dict if necessary
        if "t" not in dims:
            self.dims["t"] = 1 if "t" in model_type.split("_") else 0
        if "mu" not in dims:
            self.dims["mu"] = 0

        self.ndof = self.compute_ndof()

    @abstractmethod
    def compute_ndof(self) -> int:
        """Total number of degrees of freedom.

        Returns:
            The total number of degrees of freedom.
        """

    @abstractmethod
    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Construct the variables as ParamFunction of the models.

        Returns:
            The variables of the models.
        """

    # -- The field, the same names as the Galerkin variables --

    def local_evaluate(self, x: NDARRAY_TYPE, *args: Any) -> NDARRAY_TYPE:
        """Every variable at one point, concatenated (``create_variables``).

        The inputs in ``model_type`` order, each ``(dim,)``; the space's
        intermediate values (a DG space's ``dofsl``) are appended, as the
        projector does, so a space evaluates on its own. Differentiable in the
        point and in the parameters.

        Args:
            x: The point, ``(dim_x,)``.
            *args: The other inputs of ``model_type`` (``t``, ``mu``...), if any.

        Returns:
            ``(sum of the variables' sizes,)``.
        """
        extra = self.get_intermediate_values()
        values = [var(self, x, *args, *extra) for var in self.create_variables()]
        return scimba.xp.concatenate([scimba.xp.reshape(v, (-1,)) for v in values])

    def evaluate_pointwise(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """:meth:`local_evaluate` under the pointwise name of the other spaces.

        Args:
            *args: The inputs of ``model_type``, in that order, each ``(dim,)``.

        Returns:
            ``(sum of the variables' sizes,)``.
        """
        return self.local_evaluate(*args)

    def evaluate(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """:meth:`local_evaluate` on a batch: every input batched, ``(n, dim)``.

        A space evaluates on its own (a plot, a post-processing) without a projector.

        Args:
            *args: One batch per input of ``model_type``, in that order.

        Returns:
            ``(n, sum of the variables' sizes)``.
        """
        return scimba.vmap(self.local_evaluate)(*args)

    def critical_points(
        self,
        box: Any = None,
        spacing: Any = None,
        inside: Callable | None = None,
        seeds: Any = None,
        *,
        n_newton: int = 12,
        n_seeds: int = 32,
        tol: float = 1e-8,
        component: int = 0,
    ) -> Any:
        """The critical points of a 2D field: grid seeds, then Newton.

        The signature every field shares (a Galerkin field searches its cells
        and needs neither ``box`` nor ``spacing``). See
        :func:`~scimba_jax.utils.critical_points.grid_critical_points`.

        Args:
            box: ``(lo, hi)``, the corners of the searched box.
            spacing: The grid step.
            inside: ``(n, 2) -> (n,)`` booleans, the region; None: the box.
            seeds: ``(k, 2)`` points polished too (a known neighbourhood).
            n_newton: Newton steps.
            n_seeds: Grid seeds polished.
            tol: Convergence threshold, relative to the median gradient.
            component: Which output of :meth:`local_evaluate`.

        Returns:
            The candidates (a ``CriticalPoints``).

        Raises:
            ValueError: Without ``box`` or ``spacing``.
        """
        from scimba_jax.utils.critical_points import grid_critical_points

        if box is None or spacing is None:
            raise ValueError(
                "an approximation space searches a grid: give box=(lo, hi) and spacing"
            )
        return grid_critical_points(
            lambda x: self.local_evaluate(x)[component],
            box[0],
            box[1],
            spacing,
            inside,
            n_newton=n_newton,
            n_seeds=n_seeds,
            tol=tol,
            seeds=seeds,
        )

    def get_intermediate_values(self) -> tuple[NDARRAY_TYPE, ...]:
        """Compute the intermediate values.

        Returns:
            The intermediate values.
        """
        return tuple()

    def get_intermediate_values_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Shapes of the intermediate values.

        Returns:
            The shapes of the intermediate values.
        """
        return tuple()

    def jac_intermediate_value_theta(
        self, i: int, partition: Callable | None = None, combine: Callable | None = None
    ) -> NDARRAY_TYPE:
        """Compute the jac. of func(theta)->i-th inter. value with respect to theta.

        ``partition``/``combine`` must match the caller's own (e.g. ENG's Gram).

        Args:
            i: The index of the intermediate value.
            partition: ``space -> (active, frozen)``, matching the caller's
                own partition. ``None`` means :func:`auto_partition`.
            combine: ``(active, frozen) -> space``, the inverse of
                ``partition``. ``None`` matches ``partition=None``.

        Returns:
            The jacobian matrix, shape ``(intermediate_value_size, n_active)``.
        """
        # Local import: `partition_parameters` imports `AbstractApproxSpace`.
        from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
            auto_combine,
            auto_partition,
        )

        if partition is None:
            partition = auto_partition
        if combine is None:
            combine = auto_combine

        def add_values_func(active_params, frozen_params):
            return combine(active_params, frozen_params).get_intermediate_values()[i]

        active_params, frozen_params = partition(self)
        shape = math.prod(self.get_intermediate_values_shapes()[i])
        jacrev_f = scimba.jacrev(add_values_func, argnums=0)
        jacrev_pytree = jacrev_f(active_params, frozen_params)
        leaves = scimba.tree_util.tree_leaves(jacrev_pytree)
        rows = [leaf.reshape(shape, -1) for leaf in leaves]
        return scimba.xp.concatenate(rows, axis=1)

    # No hand-written `tree_flatten`: the generic ScimbaPytree one is used.


class ApproximationSpace(AbstractApproxSpace):
    """An approximation space.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}).
        list_models: A list of tuples, each containing a model, its type, and its size.
        model_type: The type of the model (e.g., "x_mu").
        pre_processing: Pre-processing function(s). If only one is given, it is
            used for all models. Default to default_pre_processing.
        post_processing: Post-processing function(s). If only one is given, it is
            used for all models. Default to default_post_processing.
    """

    def __init__(
        self,
        dims: dict[str, int] = {},
        list_models: list[tuple[ScimbaModule, str, int | None]] = [],
        model_type: str = "x_mu",
        pre_processing: Callable | list[Callable] = default_pre_processing,
        post_processing: Callable | list[Callable] = default_post_processing,
    ):
        models = [m for m, _, _ in list_models]
        types_models = [t for _, t, _ in list_models]
        size_models = [1 if size is None else size for _, _, size in list_models]

        super().__init__(
            dims,
            model_type,
            models,
            types_models,
            size_models,
            per_model(pre_processing, len(models), "pre_processings"),
            per_model(post_processing, len(models), "post_processings"),
        )

    def compute_ndof(self) -> int:
        """Total number of degrees of freedom.

        Returns:
            The total number of degrees of freedom.
        """
        return sum(m.ndof() for m in self.models)

    def create_variables(self) -> tuple[PARAMVEC_FUNC_TYPE, ...]:
        """Construct the variables as ParamFunction of the models.

        Returns:
            The variables of the models.
        """
        variables: tuple[ParamFunction, ...] = tuple()
        for i, (type_var, size) in enumerate(zip(self.types_models, self.size_models)):
            var = ParamFunction(
                self.dims,
                lambda space, *args, i=i: space.models[i](*args),
                self.model_type,
            )
            pre, post = self.pre_processings[i], self.post_processings[i]
            variables += (typed_variable(var, pre, post, type_var, size),)
        return variables
