"""What a weak form and a post-processing operator have in common.

A formula written in ``ParamFunction`` and fields (``AbstractApproxSpace``
attributes or plain callables) turned into ``ParamFunction`` by ``get_fields``.
"""

import contextlib
import copy
import inspect
import types
import weakref
from collections.abc import Iterator, MutableMapping
from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamMatrixFunction,
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

#: The output shape of each static field function, per dimension: probed once
#: (``eval_shape`` runs the function on torch, at every ``get_fields``).
_FIELD_SHAPES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

#: ``{(id(fn), id(x)): (fn, x, value)}`` while :func:`static_field_memo` is
#: active: a static field read twice at the same point within one evaluation.
_STATIC_MEMO = scimba.context_var("scimba_static_field_memo", default=None)


@contextlib.contextmanager
def static_field_memo() -> Iterator[None]:
    """Evaluate each static field once per point within the block.

    A form reads its coefficients in several terms (the bilinear form, the
    mass, the known stages, the tangent): JAX merges the repeated
    evaluations in the compiled program, eager torch pays each of them (a
    field-aligned tensor from a spline gradient, 6 evaluations per point).
    The key holds the point object itself, so only the very same point at
    the same transformation level hits.

    Yields:
        None: the block runs with a fresh memo.
    """
    token = _STATIC_MEMO.set({})
    try:
        yield
    finally:
        _STATIC_MEMO.reset(token)


#: True while :func:`static_fields_as_zeros` is active.
_STATIC_AS_ZEROS = scimba.context_var("scimba_static_fields_as_zeros", default=False)


@contextlib.contextmanager
def static_fields_as_zeros() -> Iterator[None]:
    """Static fields of a known shape read as zeros within the block.

    For an evaluation whose values are discarded (which known fields does a
    form read?): eager torch evaluated every coefficient there, a spline
    and its gradient, once per Jacobian product.

    Yields:
        None: the block runs with the zero fields.
    """
    token = _STATIC_AS_ZEROS.set(True)
    try:
        yield
    finally:
        _STATIC_AS_ZEROS.reset(token)


#: True while :func:`static_fields_as_nan` is active.
_STATIC_AS_NAN = scimba.context_var("scimba_static_fields_as_nan", default=False)


@contextlib.contextmanager
def static_fields_as_nan() -> Iterator[None]:
    """Static fields read as NaN (of their shape) within the block.

    For a dependence test: a quantity computed in the block that is finite
    reads no static field value (sum factorisation's constant-coefficient
    test, ``galerkin/fem/sum_factorisation.py``).

    Yields:
        None: the block runs with the NaN fields.
    """
    token = _STATIC_AS_NAN.set(True)
    try:
        yield
    finally:
        _STATIC_AS_NAN.reset(token)


def _static_value(fn: Callable, x: Any) -> Any:
    """``fn(x)``, memoised within :func:`static_field_memo`."""
    if _STATIC_AS_NAN.get():
        return fn(x) * scimba.xp.nan
    if _STATIC_AS_ZEROS.get():
        shape = (
            _FIELD_SHAPES.get(fn, {}).get(int(x.shape[-1]))
            if isinstance(fn, types.FunctionType)
            else None
        )
        if shape is not None:
            return scimba.xp.zeros(tuple(x.shape[:-1]) + tuple(shape), dtype=x.dtype)
    memo = _STATIC_MEMO.get()
    if memo is None:
        return fn(x)
    key = (id(fn), id(x))
    hit = memo.get(key)
    if hit is not None and hit[0] is fn and hit[1] is x:
        return hit[2]
    value = fn(x)
    memo[key] = (fn, x, value)
    return value


class LazyFields(MutableMapping):
    """The model's fields at one point, each evaluated on its first read.

    A mapping; ``items()`` or ``dict(fields)`` evaluate every field.

    Args:
        fields: ``name -> callable``, what :meth:`get_fields` returns.
        evaluate: ``callable -> value``, the point and state closed over.
    """

    def __init__(self, fields: dict, evaluate: Any):
        self._fns = dict(fields)
        self._evaluate = evaluate
        self._values: dict = {}

    def __getitem__(self, name: str) -> Any:
        """The field's value at the point, computed on the first read."""
        if name not in self._values:
            if name not in self._fns:
                raise KeyError(name)
            self._values[name] = self._evaluate(self._fns[name])
        return self._values[name]

    def __setitem__(self, name: str, value: Any) -> None:
        """Store an already-evaluated value (``h_face``, say)."""
        self._values[name] = value

    def __delitem__(self, name: str) -> None:
        """Forget a field, evaluated or not."""
        self._fns.pop(name, None)
        self._values.pop(name, None)

    def __contains__(self, name: object) -> bool:
        """Membership without evaluating anything."""
        return name in self._values or name in self._fns

    def __iter__(self):
        """The names, declared ones first, without evaluating anything."""
        return iter(dict.fromkeys([*self._fns, *self._values]))

    def __len__(self) -> int:
        """How many names, without evaluating anything."""
        return len(set(self._fns) | set(self._values))


def _is_known_source(value: Any) -> bool:
    """Whether a field attribute is an ``abstract_weak_form.KnownSource``."""
    from scimba_jax.physical_models.abstract_weak_form import KnownSource

    return isinstance(value, KnownSource)


class AbstractFieldModel(ScimbaPytree):
    """A formula plus fields; the base of weak forms and of operators.

    Approximation spaces and callables are fields; scalars and arrays are read
    as ``self.<name>``.

    Args:
        dim: Physical dimension, when the formula needs it.
    """

    #: Injected transiently by the subclasses' ``_eval_*`` wrappers.
    _current_pde_accessor: Callable | None = None
    _scimba_transient_fields = ("_current_pde_accessor",)

    def __init__(self, dim: int | None = None):
        self.dim = dim

    def _with_accessor(self, callback: Callable, pde_accessor: Callable | None) -> Any:
        """``callback(obj)``, ``obj`` this model reading fields via ``pde_accessor``.

        A shallow copy carries the accessor, ``self`` is never written: torch.compile
        refuses a write to an outer object inside a ``vmap`` or ``grad`` body
        (and replays it on the real object otherwise), JAX does not mind either way.

        Args:
            callback: Function of the model, run with the accessor in place.
            pde_accessor: ``outer_pytree -> model``, or None (``self`` as it is).

        Returns:
            What ``callback`` returns.
        """
        if pde_accessor is None:
            return callback(self)
        obj = copy.copy(self)
        object.__setattr__(obj, "_current_pde_accessor", pde_accessor)
        return callback(obj)

    def get_fields(self, pde_accessor: Callable | None = None) -> dict:
        """Return ``{name: ParamXxxFunction}`` for every field attribute.

        Each has signature ``(pytree, x, u_val)``; ``u_val`` is used only by a
        callable of two required arguments ``(x, u_val)`` (DG fluxes).

        Args:
            pde_accessor: Callable ``outer_pytree -> pde``; defaults to the one
                injected by the ``_eval_*`` wrappers. Pass it from flux code.

        Returns:
            The field names mapped to their ParamFunction wrappers.

        Raises:
            ValueError: If an unsupported field type is encountered.
        """
        pde_accessor = (
            pde_accessor
            or getattr(self, "_current_pde_accessor", None)
            or (lambda pytree: pytree)
        )
        dims = {"x": self.dim, "mu": 0}

        fields = {}
        for name, val in vars(self).items():
            if name.startswith("_"):
                continue

            if isinstance(val, AbstractApproxSpace):

                def space_accessor(pytree, n=name):
                    return getattr(pde_accessor(pytree), n)

                def evaluate(pytree: Any, x: Any, i: int, sa: Any) -> Any:
                    """The space's model, pre- and post-processing included.

                    Args:
                        pytree: The outer pytree.
                        x: The spatial point.
                        i: The model index.
                        sa: The space accessor callable.

                    Returns:
                        The evaluated model output.
                    """
                    space = sa(pytree)
                    pre = getattr(space, "pre_processings", None)
                    post = getattr(space, "post_processings", None)
                    args = pre[i](x) if pre else (x,)
                    out = space.models[i](*args)
                    return post[i](out) if post else out

                vars_list = []
                for i, (type_field, size) in enumerate(
                    zip(val.types_models, val.size_models)
                ):
                    if type_field == "scalar":
                        var = ParamScalarFunction(
                            val.dims,
                            lambda pytree, x, u_val=None, i=i, sa=space_accessor: (
                                evaluate(pytree, x, i, sa)
                            ),
                            f_type="x",
                        )
                    elif type_field == "field":
                        var = ParamFieldFunction(
                            val.dims,
                            lambda pytree, x, u_val=None, i=i, sa=space_accessor: (
                                evaluate(pytree, x, i, sa)
                            ),
                            f_type="x",
                        )
                    elif type_field == "vec":
                        var = ParamVecFunction(
                            size,
                            val.dims,
                            lambda pytree, x, u_val=None, i=i, sa=space_accessor: (
                                evaluate(pytree, x, i, sa)
                            ),
                            f_type="x",
                        )
                    else:
                        raise ValueError(f"Type de champ non supporté: {type_field}")
                    vars_list.append(var)

                fields[name] = vars_list[0] if len(vars_list) == 1 else tuple(vars_list)

            elif _is_known_source(val):
                # a known FE field: read off the scheme's basis tables during
                # the assembly, never at points
                from scimba_jax.physical_models.abstract_weak_form import known_field

                fields[name] = known_field(val.space, val.dofsl, self.dim)

            elif callable(val):
                try:
                    # Required positional parameters only (`lambda x, side=side`).
                    n_params = sum(
                        1
                        for param in inspect.signature(val).parameters.values()
                        if param.default is inspect.Parameter.empty
                        and param.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        )
                    )
                except (ValueError, TypeError):
                    n_params = 1

                if n_params >= 2:
                    # State-dependent field: (x, u_val) -> value.
                    # Called from flux code which passes the solution trace.
                    fields[name] = ParamScalarFunction(
                        dims,
                        lambda pytree, x, u_val, fn=val: fn(x, u_val),
                        f_type="x",
                    )
                else:
                    # Static field: (x,) -> value.  u_val is accepted but ignored.
                    fields[name] = self._wrap_static_field(
                        val,
                        dims,
                        lambda pytree, x, u_val=None, fn=val: _static_value(fn, x),
                    )

        return fields

    def _wrap_static_field(self, fn: Any, dims: dict, wrapped: Any) -> Any:
        """Wrap a static field in the ParamFunction class its output calls for."""
        if self.dim is None:
            return ParamScalarFunction(dims, wrapped, f_type="x")
        try:
            # A RegionValue cannot be probed without a cell: it gives its shape.
            if hasattr(fn, "value_shape"):
                shape = fn.value_shape()
            else:
                shape = _field_shape(fn, self.dim)
        except Exception:
            return ParamScalarFunction(dims, wrapped, f_type="x")

        if len(shape) == 2:
            return ParamMatrixFunction(dims, wrapped, f_type="x")
        if len(shape) == 1 and shape[0] > 1:
            # Size == dim: a field (divergence and curl defined).
            if shape[0] == self.dim:
                return ParamFieldFunction(dims, wrapped, f_type="x")
            return ParamVecFunction(shape[0], dims, wrapped, f_type="x")
        return ParamScalarFunction(dims, wrapped, f_type="x")


def _field_shape(fn: Callable, dim: int) -> tuple:
    """The output shape of a static field ``x -> value``, cached per function."""
    cacheable = isinstance(fn, types.FunctionType)
    if cacheable:
        cached = _FIELD_SHAPES.get(fn, {}).get(dim)
        if cached is not None:
            return cached
    shape = tuple(scimba.eval_shape(fn, scimba.ShapeDtypeStruct((dim,), float)).shape)
    if cacheable:
        _FIELD_SHAPES.setdefault(fn, {})[dim] = shape
    return shape
