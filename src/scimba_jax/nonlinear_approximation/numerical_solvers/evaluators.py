"""building evaluation functions."""

from typing import Any, Callable, Sequence, cast

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_field import (
    ParamFieldFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    COMBINE_FUNCTION_TYPE,
    PARTITION_FUNCTION_TYPE,
    default_combine,
    default_partition,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import (
    NDARRAYS_FUNC_TYPE,
    PARAM_FUNC_TYPE,
)
from scimba_jax.utils.model_type import get_vmap_axes, get_vmap_axes_rhs
from scimba_jax.utils.scimba_pytree import KeyEquality, array_digest

NDARRAY_TYPE = scimba.xp.ndarray
PARAMVEC_FUNC_TYPE = ParamVecFunction | ParamFieldFunction | ParamScalarFunction
PARAMMAT_FUNC_TYPE = ParamMatrixFunction
VALUE_AND_JAC_FUNC_TYPE = Callable[
    [Any, NDARRAY_TYPE], tuple[NDARRAY_TYPE, NDARRAY_TYPE]
]


def _leaf_value(leaf: Any, by_shape: bool) -> Any:
    """A hashable value of a leaf: an array by digest, or by shape if ``by_shape``."""
    if isinstance(leaf, np.ndarray) or scimba.is_array(leaf):
        if scimba.is_tracing(leaf):
            raise TypeError("a traced leaf has no value")
        if scimba.xp.issubdtype(leaf.dtype, scimba.dtypes.prng_key):
            leaf = scimba.random.key_data(leaf)
        shape = (tuple(leaf.shape), str(leaf.dtype))
        return shape if by_shape else (shape, array_digest((leaf,)))
    hash(leaf)  # a leaf that is not an array must be hashable: TypeError
    return leaf


def tree_value_key(tree: Any, shape_only: Sequence[Any] = ()) -> tuple:
    """``(treedef, leaf values)``: equal for two pytrees holding equal numbers.

    Args:
        tree: A pytree with concrete leaves.
        shape_only: Leaves (by identity) described by shape and dtype only.

    Returns:
        A hashable key; ``TypeError`` for a traced or unhashable leaf.
    """
    ids = {id(leaf) for leaf in shape_only}
    leaves, treedef = scimba.tree_util.tree_flatten(tree)
    return treedef, tuple(_leaf_value(leaf, id(leaf) in ids) for leaf in leaves)


def model_value_key(model: Any) -> tuple:
    """The value of a physical model, its data residuals' data by shape only.

    Only the samplers read the data (numerical_solvers notes/projectors.md).

    Args:
        model: A physical model.

    Returns:
        A hashable key.
    """
    data = [
        array
        for residual in getattr(model, "data_residuals", {}).values()
        for array in (
            *getattr(residual, "data_args_dyn", ()),
            *getattr(residual, "data_vals", ()),
        )
    ]
    return tree_value_key(model, shape_only=data)


def space_value_key(space: Any, partition: Callable) -> tuple:
    """The value of a space, its active parameters by shape only.

    Args:
        space: An approximation space.
        partition: Splits it into ``(active, frozen)``.

    Returns:
        A hashable key.
    """
    active, frozen = partition(space)
    return (
        scimba.tree_util.tree_structure(space),
        tree_value_key(active, shape_only=scimba.tree_util.tree_leaves(active)),
        tree_value_key(frozen),
    )


def _flatten_jacobian(jacobian: Any, size: int) -> NDARRAY_TYPE:
    """A Jacobian pytree as one ``(size, n_params)`` matrix, leaves side by side."""
    leaves = scimba.tree_util.tree_leaves(jacobian)
    return scimba.xp.concatenate([leaf.reshape(size, -1) for leaf in leaves], axis=1)


def _make_jacrev_theta_partial(
    func: PARAMVEC_FUNC_TYPE,
    size: int,
    partition: PARTITION_FUNCTION_TYPE,
    combine: COMBINE_FUNCTION_TYPE,
) -> PARAMMAT_FUNC_TYPE:
    def func_combine(
        active_params: Any, frozen_params: Any, *args: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        return func(combine(active_params, frozen_params), *args)

    jacrev_f = scimba.jacrev(func_combine, argnums=0)  # diff w.r.t first variable

    def jacrev_theta(model: Any, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        active_params, frozen_params = partition(model)
        return _flatten_jacobian(jacrev_f(active_params, frozen_params, *args), size)

    return ParamMatrixFunction(func.dims, jacrev_theta, func.f_type)


def _make_value_and_jacrev_theta_partial(
    func: PARAMVEC_FUNC_TYPE,
    size: int,
    partition: PARTITION_FUNCTION_TYPE,
    combine: COMBINE_FUNCTION_TYPE,
) -> VALUE_AND_JAC_FUNC_TYPE:
    """Pointwise (value, jacobian-wrt-theta) in a single vjp pass."""

    def value_and_jacrev_theta(
        model: Any, *args: NDARRAY_TYPE
    ) -> tuple[NDARRAY_TYPE, NDARRAY_TYPE]:
        active_params, frozen_params = partition(model)
        value, vjp_fn = scimba.vjp(
            lambda ap: func(combine(ap, frozen_params), *args), active_params
        )
        basis = scimba.xp.eye(size, dtype=value.dtype).reshape((size, *value.shape))
        rows_pytree = scimba.vmap(lambda ct: vjp_fn(ct)[0])(basis)
        return value, _flatten_jacobian(rows_pytree, size)

    return value_and_jacrev_theta


def _batch_value_and_jactheta(
    fused_fn: VALUE_AND_JAC_FUNC_TYPE, f_type: str
) -> Callable:
    """Vectorize a pointwise (value, jac) function over the physical variables."""
    in_axes = get_vmap_axes(f_type)
    if in_axes == (None,):

        def batched(space, *args):
            value, jac = fused_fn(space, *args)
            return value[None, ...], jac[None, ...]

        return batched
    return scimba.vmap(fused_fn, in_axes=in_axes)


def _make_jacrev_intval(
    f_vector: PARAMVEC_FUNC_TYPE, size: int, index: int
) -> PARAMMAT_FUNC_TYPE:
    jacrev_f = scimba.jacrev(f_vector, argnums=index)  # diff w.r.t first variable

    def jacrev_theta(model, *args) -> scimba.xp.ndarray:
        return _flatten_jacobian(jacrev_f(model, *args), size)

    return ParamMatrixFunction(f_vector.dims, jacrev_theta, f_vector.f_type)


def _with_rhs_shift(batched_rhs: Callable, shift: Callable | None) -> Callable:
    """Apply a residual's ``rhs_shift`` to the batch before its vmapped rhs.

    The right-hand side is vmapped point by point; a map that is not local --
    ``f_rhs(phi(x))`` with ``phi`` a transported flow -- must see the whole
    batch, once, and this is the one place it does. See
    ``PhysicalResidual.rhs_shift``.

    Args:
        batched_rhs: the vmapped right-hand side, ``(*batch) -> values``.
        shift: ``(*batch) -> batch`` in ``model_type`` order, or None.

    Returns:
        The batched right-hand side, shifted or not.
    """
    if shift is None:
        return batched_rhs
    return lambda *args: batched_rhs(*shift(*args))


class Evaluator(KeyEquality):
    """A class for constructing functions/operators evaluators.

    Equal by value: the model (data by shape), the space (active parameters by
    shape), the partition and the combine (numerical_solvers notes/projectors.md).

    Args:
        physical_model: the physical model.
        approximation: the approximation space.
        partition: the partition function.
        combine: the combine function.

    Raises:
        NotImplementedError: a variable is a matrix function
    """

    physical_model: AbstractPhysicalModel
    #: The space it was built on, during ``__init__`` only (None afterwards).
    approximation: AbstractApproxSpace | None
    _variables: Sequence[PARAMVEC_FUNC_TYPE]
    _pointwise_evaluation: PARAMVEC_FUNC_TYPE
    _evaluation: Callable
    _pointwise_physical_residuals: dict[str, PARAMVEC_FUNC_TYPE]
    _rhs_physical_residuals: dict[str, NDARRAYS_FUNC_TYPE]
    _physical_residuals: dict[str, Callable]
    _jactheta_physical_residuals: dict[str, Callable]
    _jacintval_physical_residuals: dict[str, tuple[Callable, ...]]
    _pointwise_data_residuals: dict[str, PARAMVEC_FUNC_TYPE]
    _data_residuals: dict[str, Callable]
    _jactheta_data_residuals: dict[str, Callable]
    _jacintval_data_residuals: dict[str, tuple[PARAM_FUNC_TYPE, ...]]

    def __init__(
        self,
        physical_model: AbstractPhysicalModel,
        approximation: AbstractApproxSpace,
        partition: PARTITION_FUNCTION_TYPE = default_partition,
        combine: COMBINE_FUNCTION_TYPE = default_combine,
    ):
        self.physical_model = physical_model
        self.approximation = approximation
        self._partition = partition
        self._combine = combine
        variables = self.approximation.create_variables()
        if any(isinstance(var, ParamMatrixFunction) for var in variables):
            raise NotImplementedError(
                "Jacobian of ParamMatrixFunction not implemented yet"
            )
        self._variables = cast(Sequence[PARAMVEC_FUNC_TYPE], variables)

        self._pointwise_evaluation = self.construct_pointwise_evaluation(
            self._variables
        )

        # construct batched evaluation functions
        self._evaluation = self._pointwise_evaluation.vmap_on_physical_variables()

        # the residual jacobians below assume a scalar or vector variable
        if isinstance(self._pointwise_evaluation, ParamMatrixFunction):
            raise NotImplementedError(
                "Jacobian of ParamMatrixFunction not implemented yet"
            )

        model = self.physical_model
        self._pointwise_physical_residuals = {
            label: residual.pre_processed_construct_residual(*self._variables)
            for label, residual in model.physical_residuals.items()
        }
        (
            self._physical_residuals,
            self._jactheta_physical_residuals,
            self._value_and_jactheta_physical_residuals,
            self._jacintval_physical_residuals,
        ) = self._residual_families(
            self._pointwise_physical_residuals, model.physical_residuals
        )

        # construct batched evaluations of rhs
        self._rhs_physical_residuals = {}
        for label, residual in model.physical_residuals.items():
            rhs_axes = get_vmap_axes_rhs(residual.model_type)
            batched = (
                (lambda *args, f=residual.f_rhs: f(*args)[None, ...])
                if rhs_axes == tuple()
                else scimba.vmap(residual.f_rhs, in_axes=rhs_axes)
            )
            self._rhs_physical_residuals[label] = _with_rhs_shift(
                batched, getattr(residual, "rhs_shift", None)
            )

        self._pointwise_data_residuals = {
            label: residual.pre_processed_construct_residual(*self._variables)
            for label, residual in model.data_residuals.items()
        }
        (
            self._data_residuals,
            self._jactheta_data_residuals,
            self._value_and_jactheta_data_residuals,
            self._jacintval_data_residuals,
        ) = self._residual_families(
            self._pointwise_data_residuals, model.data_residuals
        )
        # The key is all that is read of the space from here on: computed now,
        # the space is dropped (a static Evaluator lives in jit and lru caches,
        # and would keep the space's arrays alive; notes/projectors.md).
        self._eq_key()
        self.approximation = None

    def _residual_families(self, pointwise: dict, residuals: dict) -> tuple[dict, ...]:
        """Per label: batched value, jactheta, fused (value, jactheta), jacintval."""
        families = {
            label: self._residual_family(pointwise[label], residuals[label].size)
            for label in residuals
        }
        return tuple({label: f[k] for label, f in families.items()} for k in range(4))

    def _residual_family(self, pointwise: Any, size: int) -> tuple:
        """The four batched functions of one pointwise residual."""
        # The composed residual's f_type (it carries the "dofsl" slot), not the
        # PDE's own model_type.
        axes = get_vmap_axes(pointwise.f_type)
        return (
            pointwise.vmap_on_physical_variables(),
            _make_jacrev_theta_partial(
                pointwise, size, self._partition, self._combine
            ).vmap_on_physical_variables(),
            # Fused (value, jactheta) in one vjp pass, for ENG's grad_from_jactheta.
            _batch_value_and_jactheta(
                _make_value_and_jacrev_theta_partial(
                    pointwise, size, self._partition, self._combine
                ),
                pointwise.f_type,
            ),
            tuple(
                scimba.vmap(
                    _make_jacrev_intval(pointwise, pointwise.size, index),
                    in_axes=axes,
                )
                for index in range(1, len(axes))
                if axes[index] is None
            ),
        )

    def _eq_key(self) -> Any:
        """What the evaluation functions bake in; computed once, at construction."""
        key = self.__dict__.get("_value_key")
        if key is None:
            try:
                key = (
                    model_value_key(self.physical_model),
                    space_value_key(self.approximation, self._partition),
                    self._partition,
                    self._combine,
                )
                hash(key)
            except (TypeError, ValueError):
                key = ("id", id(self))
            self.__dict__["_value_key"] = key
        return key

    @staticmethod
    def construct_pointwise_evaluation(
        variables: Sequence[PARAMVEC_FUNC_TYPE],
    ) -> PARAMVEC_FUNC_TYPE:
        """Construct the pointwise evaluation.

        If several variables are present, then we concatenate them.

        Args:
            variables: A sequence of parameterized functions.

        Returns:
            A parameterized function representing the pointwise evaluation.
        """
        if len(variables) > 1:
            return ParamVecFunction.cat(variables)
        else:
            return variables[0]

    def evaluate_variables_pointwise(
        self, space: AbstractApproxSpace, *input: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluate the variable at non-batched value.

        Args:
            space: approximation space.
            *input: spatial inputs (x, mu, …).

        Returns:
            the value of the variable.
        """
        return self._pointwise_evaluation(space, *input)

    def evaluate_variables(
        self, space: AbstractApproxSpace, *input_batch: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluate the variable at batched values.

        Args:
            space: approximation space.
            *input_batch: batched spatial inputs (x, mu, …).

        Returns:
            the value of the variable.
        """
        return self._evaluation(space, *input_batch)

    def evaluate_physical_residual(
        self,
        label: str,
        space: AbstractApproxSpace,
        *input_batch: NDARRAY_TYPE,
        precomputed: dict | None = None,
    ) -> NDARRAY_TYPE:
        """Evaluate the physical residual.

        With ``precomputed``, the residual is rebuilt with those values (at trace
        time).

        Args:
            label: residual key.
            space: approximation space.
            *input_batch: batched spatial inputs (x, mu, …).
            precomputed: dict of frozen values (zero gradient), or None.

        Returns:
            the value of the physical residual.
        """
        if not precomputed:
            return self._physical_residuals[label](space, *input_batch)
        # Rebuilt with precomputed in scope (once per JIT trace).
        pointwise = self._pointwise_residual_with(label, precomputed)
        return pointwise.vmap_on_physical_variables()(space, *input_batch)

    def _pointwise_residual_with(self, label: str, precomputed: dict) -> Any:
        """The pointwise residual built with ``precomputed`` in scope."""
        return self.physical_model.physical_residuals[
            label
        ].pre_processed_construct_residual(*self._variables, precomputed=precomputed)

    def evaluate_jactheta_physical_residual(
        self,
        label: str,
        space: AbstractApproxSpace,
        *input_batch: NDARRAY_TYPE,
        precomputed: dict | None = None,
    ) -> NDARRAY_TYPE:
        """Evaluate the jacobian of the physical residual at batched input.

        Args:
            label: residual key.
            space: approximation space.
            *input_batch: batched spatial inputs (x, mu, …).
            precomputed: dict of frozen values, as in
                :meth:`evaluate_physical_residual`, or None.

        Returns:
            the value of the jacobian of the physical residual.
        """
        if not precomputed:
            return self._jactheta_physical_residuals[label](space, *input_batch)
        return _make_jacrev_theta_partial(
            self._pointwise_residual_with(label, precomputed),
            self.physical_model.physical_residuals[label].size,
            self._partition,
            self._combine,
        ).vmap_on_physical_variables()(space, *input_batch)

    def evaluate_value_and_jactheta_physical_residual(
        self,
        label: str,
        space: AbstractApproxSpace,
        *input_batch: NDARRAY_TYPE,
        precomputed: dict | None = None,
    ) -> NDARRAY_TYPE:
        """Batched (residual values, jactheta) in a single vjp pass.

        Args:
            label: residual key.
            space: approximation space.
            *input_batch: batched inputs.
            precomputed: dict of frozen values, as in
                :meth:`evaluate_physical_residual`, or None.

        Returns:
            (values, jacs) of shapes (N, size) and (N, size, P).
        """
        return self.value_and_jactheta_function(label, precomputed)(space, *input_batch)

    def value_and_jactheta_function(
        self, label: str, precomputed: dict | None = None
    ) -> Callable:
        """The batched ``(space, *inputs) -> (values, jacs)`` of a physical residual.

        Args:
            label: residual key.
            precomputed: dict of frozen values, or None.

        Returns:
            The batched fused function.
        """
        if not precomputed:
            return self._value_and_jactheta_physical_residuals[label]
        pointwise = self._pointwise_residual_with(label, precomputed)
        return _batch_value_and_jactheta(
            _make_value_and_jacrev_theta_partial(
                pointwise,
                self.physical_model.physical_residuals[label].size,
                self._partition,
                self._combine,
            ),
            pointwise.f_type,
        )

    def evaluate_value_and_jactheta_data_residual(
        self, label: str, space: AbstractApproxSpace, *input_batch: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Batched (residual values, jactheta) in a single vjp pass.

        Args:
            label: residual key.
            space: approximation space.
            *input_batch: batched inputs.

        Returns:
            (values, jacs) of shapes (N, size) and (N, size, P).
        """
        return self._value_and_jactheta_data_residuals[label](space, *input_batch)

    def evaluate_rhs_physical_residual(
        self, label: str, *input_batch: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluate the rhs of the physical residual.

        Args:
            label: residual key.
            *input_batch: batched spatial inputs (x, mu, …).

        Returns:
            the value of the rhs of physical residual.

        Raises:
            ValueError: If ``f_rhs`` returns neither one value per point nor
                one per component of the residual.
        """
        rhs = self._rhs_physical_residuals[label](*input_batch)
        size = self.physical_model.physical_residuals[label].size
        width = rhs.shape[-1] if rhs.ndim > 1 else 1
        if width not in (1, size):
            raise ValueError(
                f"the right-hand side of {label!r} has {width} components per "
                f"point and its residual {size}: f_rhs must return an array of "
                f"size {size} (or 1)."
            )
        return rhs

    def evaluate_data_residual(
        self, label: str, space: AbstractApproxSpace, *input_batch: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluate the data residual.

        Args:
            label: residual key.
            space: approximation space.
            *input_batch: batched spatial inputs (x, mu, …).

        Returns:
            the value of the rhs of physical residual.
        """
        return self._data_residuals[label](space, *input_batch)

    def evaluate_jactheta_data_residual(
        self, label: str, space: AbstractApproxSpace, *input_batch: NDARRAY_TYPE
    ) -> NDARRAY_TYPE:
        """Evaluate the jacobian of the data residual.

        Args:
            label: residual key.
            space: approximation space.
            *input_batch: batched spatial inputs (x, mu, …).

        Returns:
            the value of the the jacobian of the data residual.
        """
        return self._jactheta_data_residuals[label](space, *input_batch)
