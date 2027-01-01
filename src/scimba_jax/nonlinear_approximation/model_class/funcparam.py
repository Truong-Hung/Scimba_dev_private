"""Tensor functions of models and arguments and operators on such likes."""

from __future__ import annotations

import contextvars
import functools
import inspect
import warnings
from typing import Any, Callable, cast

import scimba
from scimba_jax.utils.model_type import (
    get_var_dict,
    get_vmap_axes,
    model_type_with_local_size,
    model_type_with_normals,
    model_type_without_time,
)
from scimba_jax.utils.typing_protocols import (
    ANY_NDARRAYS_FUNC_TYPE,
    NDARRAY_TYPE,
    # NDARRAYS_FUNC_TYPE,
    PRE_PROCESSING_FUNC_TYPE,
)

VALUE_TYPE = float | int | NDARRAY_TYPE

# Variable order when promoting two f_types (f(x,mu) * g(t,x,mu) → h(t,x,mu)).
# May be overridden before building a model, e.g. ["x", "v", "t", "mu"].
CANONICAL_VARS: list[str] = ["t", "x", "n", "v", "mu"]

# Per-root-call memoization cache of ParamFunction.__call__ (None outside a call).
# BACKEND DIFFERENCE (torch): no memoization. It keys a ContextVar cache on
# id() of the arguments, neither of which torch.compile can trace; the function
# is pure, so the values are the same (dynamo may still share subexpressions).
_MEMOIZE = scimba.get_backend() == "jax"

_ACTIVE_EVAL_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "scimba_paramfunc_eval_cache", default=None
)


def _infer_common_f_type(base_type: str, other_type: str) -> str:
    """Compute the union f_type, preserving base_type's ordering."""
    base_vars = base_type.split("_")
    base_set = set(base_vars)
    new_vars = [v for v in other_type.split("_") if v not in base_set]
    if not new_vars:
        return base_type

    result = base_vars.copy()
    for v in new_vars:
        canon_pos_v = (
            CANONICAL_VARS.index(v) if v in CANONICAL_VARS else len(CANONICAL_VARS)
        )
        insert_pos = len(result)
        for i, existing in enumerate(result):
            ep = (
                CANONICAL_VARS.index(existing)
                if existing in CANONICAL_VARS
                else len(CANONICAL_VARS)
            )
            if canon_pos_v < ep:
                insert_pos = i
                break
        result.insert(insert_pos, v)
    return "_".join(result)


def directional_derivative(
    fn: Callable, args: tuple, index: int, direction: NDARRAY_TYPE, order: int = 1
) -> NDARRAY_TYPE:
    """``d^order/ds^order fn(args, args[index] + s direction)`` at ``s = 0``.

    Nested ``jvp``: forward mode along one direction, cheaper than a full
    Jacobian or Hessian when a single direction (or the diagonal) is needed.

    Args:
        fn: The function, called as ``fn(*args)``.
        args: Its arguments.
        index: The position of the differentiated argument.
        direction: The direction, shaped like ``args[index]``.
        order: The order of the derivative.

    Returns:
        The derivative, shaped like the output of ``fn``.
    """

    def along(z: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return fn(*args[:index], z, *args[index + 1 :])

    for _ in range(order):
        along = (lambda g: lambda y: scimba.jvp(g, (y,), (direction,))[1])(along)
    return along(args[index])


def axis_second_derivatives(fn: Callable, args: tuple, index: int) -> NDARRAY_TYPE:
    """``sum_i d²fn/dx_i²`` with ``x = args[index]``: the Laplacian, diagonal only.

    Args:
        fn: The function, called as ``fn(*args)``.
        args: Its arguments.
        index: The position of ``x``.

    Returns:
        The Laplacian, shaped like the output of ``fn``.
    """
    x = args[index]
    return sum(
        directional_derivative(fn, args, index, e, order=2)
        for e in scimba.xp.eye(x.shape[0], dtype=x.dtype)
    )


def _rewrapped(cls: type, name: str) -> Callable:
    """``cls.name``: the parent's method, its result converted by ``cls._like``.

    Args:
        cls: The subclass.
        name: The inherited method.

    Returns:
        The method.
    """
    parent = getattr(super(cls, cls), name)

    @functools.wraps(parent)
    def method(self: ParamFunction, *args: Any, **kwargs: Any) -> ParamFunction:
        return cls._like(self, getattr(super(cls, self), name)(*args, **kwargs))

    return method


class ParamFunction:
    """A function of a model and named arguments, with an operator algebra.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}).
        fn: The underlying callable function.
        f_type: The input signature, e.g. "x_mu" for f(model, x, mu).

    Raises:
        ValueError: If `f_type` is incompatible with `dims`.
    """

    dims: dict[str, int]
    fn: ANY_NDARRAYS_FUNC_TYPE
    f_type: str
    argnums: dict[str, int]

    def __init__(
        self,
        dims: dict[str, int],
        # shape: tuple[int, ...],
        fn: ANY_NDARRAYS_FUNC_TYPE,
        f_type: str = "x_mu",
    ):
        self.fn = fn
        self.dims = dims
        # self.shape = shape
        self.f_type = f_type  # possibilities F_TYPES
        self.argnums = get_var_dict(f_type, shift=1)

        if not (
            all(
                (symbol in self.dims and self.dims[symbol] > 0)
                or (symbol in self.dims and symbol == "mu")
                or symbol == "n"
                or symbol == "dofsl"
                for symbol in self.argnums
            )
            and all(
                symbol in self.argnums or self.dims[symbol] == 0 for symbol in self.dims
            )
        ):
            raise ValueError(
                f"f_type {self.f_type} is not compatible with dims {self.dims}"
            )

    #: Inherited operations a subclass returns in its own type, through its
    #: ``_like``; read from each subclass's own body only.
    _TYPE_PRESERVING: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs: Any):
        """Generate the subclass's ``_TYPE_PRESERVING`` methods."""
        super().__init_subclass__(**kwargs)
        for name in cls.__dict__.get("_TYPE_PRESERVING", ()):
            if name not in cls.__dict__:
                setattr(cls, name, _rewrapped(cls, name))

    def _like(self, pf: ParamFunction) -> ParamFunction:
        """``pf`` in this class (the base class: ``pf`` itself)."""
        return pf

    def __call__(self, *args: Any) -> NDARRAY_TYPE:
        """Calls the underlying function, with shared-subexpression memoization."""
        if not _MEMOIZE:
            return self.fn(*args)
        cache = _ACTIVE_EVAL_CACHE.get()
        if cache is None:
            # Root of this evaluation: open a fresh cache for the sub-DAG.
            token = _ACTIVE_EVAL_CACHE.set({})
            try:
                return self.fn(*args)
            finally:
                _ACTIVE_EVAL_CACHE.reset(token)
        key = (id(self), *map(id, args))
        hit = cache.get(key)
        if hit is not None:
            return hit[0]
        value = self.fn(*args)
        # Keep `args` AND `self` alive so that no id in `key` can be reused.
        cache[key] = (value, args, self)
        return value

    def vmap_on_physical_variables(self) -> Callable:
        """Get a batched version of underlying function.

        Returns:
            Underlying function batched on physical variables.
        """
        in_axes = get_vmap_axes(self.f_type)
        # No batched variable (e.g. an ODE initial condition depending on "t" only)
        if in_axes == (None,):
            return lambda *args: self(*args)[None, ...]
        return scimba.vmap(self, in_axes=in_axes)

    def get_args_extended_function(self, other: Callable):
        """Extend argument'list of other to match the one of self.

        Args:
            other: A function to be extended.

        Returns:
            A function with extended argument list.

        Raises:
            ValueError: If the argument names are not correct.
        """
        names_other = list(inspect.signature(other).parameters)
        if "args" in names_other:
            if names_other[-1] not in ["args", "kwargs"]:
                raise ValueError(
                    "args or kwargs must be the last argument "
                    + "in the function signature."
                )
            if names_other.index("args") == 0:
                return other
            else:
                raise ValueError(
                    "argsmust be the first argument in the function signature."
                )

        names_self = self.f_type.split("_")
        if not all(name in names_self for name in names_other):
            raise ValueError(
                "Argument names of other (%s) must " % names_other
                + "be a subset of this arguments names (%s)." % names_self
            )
        idx_other = [names_self.index(name) for name in names_other]

        def g_extended(*args):
            args_other = [args[i] for i in idx_other]
            return other(*args_other)

        return g_extended

    def compose_post_processing_with(
        self, post_processing: ANY_NDARRAYS_FUNC_TYPE
    ) -> ParamFunction:
        """Composes the function with a post-processing function.

        Args:
            post_processing: A function applied after this function's output.

        Returns:
            A new ParamFunction with post-processing applied.
        """
        return ParamFunction(
            self.dims,
            lambda m, *args: post_processing(self(m, *args), *args),
            f_type=self.f_type,
        )

    def compose_with_pre_processing(
        self, pre_processing: PRE_PROCESSING_FUNC_TYPE
    ) -> ParamFunction:
        """Composes the function with a pre-processing function.

        Args:
            pre_processing: A function applied before this function's input.

        Returns:
            A new ParamFunction with pre-processing applied.
        """

        # The `if` below is evaluated at trace time only
        def pre_processed_pre_processing(
            *args: NDARRAY_TYPE,
        ) -> tuple[NDARRAY_TYPE, ...]:
            pre_processed_args = pre_processing(*args)
            if isinstance(pre_processed_args, tuple):
                return pre_processed_args
            else:
                return (pre_processed_args,)

        return ParamFunction(
            self.dims,
            lambda m, *args: self(m, *(pre_processed_pre_processing(*args))),
            f_type=self.f_type,
        )

    def compose(
        self, g: Callable | ParamFunction | dict[str, Any], inverse: bool = False
    ) -> ParamFunction:
        """Composes this function with another function, ParamFunction, or dict.

        ``h = self(m, g(*args))`` (``g(m, *args)`` for a ParamFunction), or
        ``g(self(m, *args))`` if ``inverse``; a dict is :meth:`substitute`.

        Args:
            g: The function, ParamFunction, or dict of named substitutions to
                compose with.
            inverse: If True, performs inverse composition (g(f(x))). Not
                supported when g is a dict.

        Returns:
            A new ParamFunction representing the composition.

        Raises:
            TypeError: If g is not a Callable, ParamFunction, or dict.
            ValueError: If g is a dict and inverse=True.
        """
        if isinstance(g, dict):
            if inverse:
                raise ValueError(
                    "inverse composition is not supported with a dict of "
                    "named substitutions"
                )
            return self.substitute(**g)
        if isinstance(g, ParamFunction):
            return self.compose_with_mx(g, inverse=inverse)
        elif callable(g):
            return self.compose_with_fx(g, inverse=inverse)
        else:
            raise TypeError(
                "g must be a Callable, a ParamFunction, or a dict of named "
                "substitutions"
            )

    def substitute(
        self, **subs: ParamFunction | Callable | VALUE_TYPE
    ) -> ParamFunction:
        """Replaces named variables of self's signature, evaluated on self's own args.

        The other arguments pass through; also ``self << {"v": v_new}``.

        Args:
            **subs: variable name -> ParamFunction, callable or constant.

        Returns:
            A new ParamFunction with the same dims/f_type as self.

        Raises:
            ValueError: If a substituted variable name is not part of self's f_type.
        """
        idx_map: dict[int, ParamFunction] = {}
        for var, g in subs.items():
            if var not in self.argnums:
                raise ValueError(f"var {var!r} not in f_type {self.f_type!r}")
            idx_map[self.argnums[var] - 1] = self._to_paramfunc(g)

        def h(m: Any, *args: NDARRAY_TYPE, _idx_map: dict = idx_map) -> NDARRAY_TYPE:
            new_args = list(args)
            for i, g_pf in _idx_map.items():
                new_args[i] = g_pf(m, *args)
            return self(m, *new_args)

        return ParamFunction(self.dims, h, f_type=self.f_type)

    def pullback(self, **subs: ParamFunction | Callable | VALUE_TYPE) -> ParamFunction:
        """Precompose self with substitutes of a different (outer) signature.

        Every variable of self gets a substitute evaluated on the outer args; the
        result's signature is the union of the substitutes' ones.

        Args:
            **subs: var_name -> replacement, one for every variable of self.

        Returns:
            A new ParamFunction of the outer (substitutes') union f_type/dims.

        Raises:
            ValueError: If a substitute is missing for one of self's variables.
            TypeError: If no substitute is a ParamFunction.
        """
        missing = set(self.argnums) - set(subs)
        if missing:
            raise ValueError(
                f"pullback must give a substitute for every variable of "
                f"f_type {self.f_type!r}, missing {sorted(missing)}"
            )

        target_f_type: str | None = None
        for g in subs.values():
            if isinstance(g, ParamFunction):
                target_f_type = (
                    g.f_type
                    if target_f_type is None
                    else _infer_common_f_type(target_f_type, g.f_type)
                )
        if target_f_type is None:
            raise TypeError(
                "pullback needs at least one ParamFunction substitute to "
                "infer the outer signature"
            )
        target_dims: dict[str, int] = {}
        for g in subs.values():
            if isinstance(g, ParamFunction):
                for name, size in g.dims.items():
                    target_dims[name] = max(target_dims.get(name, 0), size)
        target_vars = target_f_type.split("_")

        def _promote(g: ParamFunction) -> ParamFunction:
            if g.f_type == target_f_type and g.dims == target_dims:
                return g
            own_vars = g.f_type.split("_")
            idx = [target_vars.index(v) for v in own_vars]

            def wrapper(
                m: Any, *args: NDARRAY_TYPE, _g: ParamFunction = g, _idx=idx
            ) -> NDARRAY_TYPE:
                return _g(m, *(args[i] for i in _idx))

            return ParamFunction(target_dims, wrapper, f_type=target_f_type)

        def _as_outer_paramfunc(g: "ParamFunction | Callable | VALUE_TYPE"):
            if isinstance(g, ParamFunction):
                return _promote(g)
            if callable(g):
                names = [n for n in inspect.signature(g).parameters if n in target_vars]
                if not names:
                    return ParamFunction(
                        target_dims, lambda *_: g(), f_type=target_f_type
                    )
                idx = [target_vars.index(n) for n in names]
                return ParamFunction(
                    target_dims,
                    lambda m, *args, _g=g, _idx=idx: _g(*(args[i] for i in _idx)),
                    f_type=target_f_type,
                )
            val = scimba.xp.asarray(g)
            return ParamFunction(target_dims, lambda *_: val, f_type=target_f_type)

        subs_pf = {var: _as_outer_paramfunc(g) for var, g in subs.items()}
        ordered_vars = sorted(self.argnums, key=lambda v: self.argnums[v])

        def h(m: Any, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            new_args = [subs_pf[var](m, *args) for var in ordered_vars]
            return self(m, *new_args)

        return ParamFunction(target_dims, h, f_type=target_f_type)

    def drop(self, var: str, dummy: VALUE_TYPE | None = None) -> ParamFunction:
        """Remove a named variable whose incoming value is never read.

        Typically the ``wrt`` slot of an :meth:`inverse` result, which Newton
        overwrites; ``dummy`` is passed in its place.

        Args:
            var: Name of the variable to drop from the signature.
            dummy: Placeholder for ``var`` (default zeros of ``self.dims[var]``).

        Returns:
            A new ParamFunction with ``var`` removed from dims/f_type.

        Raises:
            ValueError: If ``var`` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(f"var {var!r} not in f_type {self.f_type!r}")
        idx = self.argnums[var] - 1
        dummy_val = (
            scimba.xp.zeros(self.dims[var])
            if dummy is None
            else scimba.xp.asarray(dummy)
        )
        new_f_type = "_".join(v for v in self.f_type.split("_") if v != var)
        new_dims = {k: v for k, v in self.dims.items() if k != var}

        def h(m: Any, *args: NDARRAY_TYPE, _idx: int = idx, _dummy=dummy_val):
            new_args = list(args)
            new_args.insert(_idx, _dummy)
            return self(m, *new_args)

        return ParamFunction(new_dims, h, f_type=new_f_type)

    def compose_with_fx(self, g: Callable, inverse: bool = False) -> ParamFunction:
        """Composes f(m,g(x)) or g(f(m,x)).

        Args:
            g: The callable function to compose with.
            inverse: If True, performs inverse composition (g(f(m,x))).

        Returns:
            A new ParamFunction representing the composition.
        """
        if inverse:
            return ParamFunction(
                self.dims,
                lambda m, *args: g(self(m, *args)),
                f_type=self.f_type,
            )
        else:
            return ParamFunction(
                self.dims,
                lambda m, *args: self(m, g(*args)),
                f_type=self.f_type,
            )

    def compose_with_mx(self, g: ParamFunction, inverse: bool = False) -> ParamFunction:
        """Composes f(m, g(m, x)) or g(m, f(m, x)).

        The result takes the signature of the inner function.

        Args:
            g: The ParamFunction to compose with.
            inverse: If True, performs inverse composition (g(m, f(m,x))).

        Returns:
            A new ParamFunction representing the composition.
        """
        if inverse:
            return ParamFunction(
                self.dims,
                lambda m, *args: g(m, self(m, *args)),
                f_type=self.f_type,
            )
        else:
            # h = self ∘ g: h takes g's inputs → use g's dims and f_type
            return ParamFunction(
                g.dims,
                lambda m, *args: self(m, g(m, *args)),
                f_type=g.f_type,
            )

    def freeze(self, target: str = "model") -> ParamFunction:
        """Return a copy that does not carry gradients w.r.t. *target*.

        Args:
            target: ``"model"`` (default, the network parameters) or ``"dofsl"``
                (the linear DOFs of DG variables from ``local_variables``).

        Returns:
            A ParamFunction identical to `self` except gradients w.r.t.
            `target` are stopped.

        Raises:
            ValueError: If no frozen variant is registered for `target`
                (other than the default "model").
        """
        import scimba

        if target == "model":
            fn_orig = self.fn

            def _frozen(space, *args):
                return fn_orig(scimba.lax.stop_gradient(space), *args)

            return ParamFunction(self.dims, _frozen, f_type=self.f_type)

        fn_frozen = getattr(self, "_frozen_variants", {}).get(target)
        if fn_frozen is not None:
            return ParamFunction(self.dims, fn_frozen, f_type=self.f_type)

        raise ValueError(
            f"No frozen variant registered for target={target!r}. "
            f"Available: 'model'"
            + (
                ", "
                + ", ".join(f"'{k}'" for k in getattr(self, "_frozen_variants", {}))
                if getattr(self, "_frozen_variants", {})
                else ""
            )
        )

    def _register_frozen_variant(self, target: str, fn_frozen: ANY_NDARRAYS_FUNC_TYPE):
        """Register a frozen fn for a given target (used by DG local_variables)."""
        if not hasattr(self, "_frozen_variants"):
            self._frozen_variants = {}
        self._frozen_variants[target] = fn_frozen

    def with_normals(self, domain_var: str = "x") -> ParamFunction:
        """Returns a new ParamFunction with normals in its signature ('x_n_mu').

        The normal is accepted and ignored.

        Args:
            domain_var: The variable normals are attached to. Defaults to "x".

        Returns:
            A new ParamFunction with normals included in the input signature.
        """
        dims_with_n = (
            self.dims | {"n": self.dims[domain_var]}
            if self.dims[domain_var] > 0
            else self.dims
        )
        f_type_with_n = model_type_with_normals(self.f_type, domain_var)
        argnums_with_n = get_var_dict(f_type_with_n, shift=1)

        def fn(*args):
            return self(*args[: argnums_with_n["n"]], *args[argnums_with_n["n"] + 1 :])

        # Same class, same reason as `with_local_size`.
        try:
            return type(self)(dims_with_n, fn, f_type=f_type_with_n)
        except TypeError:
            return type(self)(
                size=self.size, dim=dims_with_n, fn=fn, f_type=f_type_with_n
            )

    def with_local_size(self, domain_var: str = "x") -> ParamFunction:
        """Returns a new ParamFunction carrying the local mesh size ``h``.

        As :meth:`with_normals`, the argument is ignored; ``h`` is a ``(1,)`` array.

        Args:
            domain_var: The variable the size is attached to. Defaults to "x".

        Returns:
            A new ParamFunction with ``h`` in the input signature.
        """
        dims_with_h = self.dims | {"h": 1}
        f_type_with_h = model_type_with_local_size(self.f_type, domain_var)
        argnums_with_h = get_var_dict(f_type_with_h, shift=1)

        def fn(*args):
            return self(*args[: argnums_with_h["h"]], *args[argnums_with_h["h"] + 1 :])

        # Rebuild in the same class, so that a scalar function keeps `.gradient`.
        try:
            return type(self)(dims_with_h, fn, f_type=f_type_with_h)
        except TypeError:
            # Vector-valued functions take (size=, dim=, fn=, f_type=) instead.
            return type(self)(
                size=self.size, dim=dims_with_h, fn=fn, f_type=f_type_with_h
            )

    def get_paramfunc_promoted(
        self, other: ParamFunction
    ) -> tuple[ParamFunction, ParamFunction]:
        """Promote self and other to the union f_type and dims.

        Allows e.g. f(x,v,t) * g(x,t) → h(x,v,t).

        Args:
            other: ParamFunction to promote with self

        Returns:
            self and other promoted to the union f_type and dims

        Raises:
            ValueError: input dimensions are not compatible
        """
        if self.dims == other.dims and self.f_type == other.f_type:
            return self, other

        common_f_type = _infer_common_f_type(self.f_type, other.f_type)
        comp1 = all(
            (
                (self.dims[key] == other.dims[key])
                or (self.dims[key] * other.dims[key] == 0)
            )
            if key in other.dims
            else True
            for key in self.dims
        )
        comp2 = all(
            (
                (self.dims[key] == other.dims[key])
                or (self.dims[key] * other.dims[key] == 0)
            )
            if key in self.dims
            else True
            for key in other.dims
        )
        if not (comp1 and comp2):
            raise ValueError(
                f"dims of input variables do not match: {self.dims} vs {other.dims}"
            )
        common_dims: dict[str, int] = {}
        for k in set(self.dims) | set(other.dims):
            common_dims[k] = max(self.dims.get(k, 0), other.dims.get(k, 0))

        target_vars = common_f_type.split("_")

        def _wrap(f: ParamFunction) -> ParamFunction:
            if f.f_type == common_f_type and f.dims == common_dims:
                return f
            func_vars = f.f_type.split("_")
            indices = [target_vars.index(v) for v in func_vars]

            def wrapper(space, *args, _f=f, _idx=indices):
                return _f(space, *(args[i] for i in _idx))

            return ParamFunction(common_dims, wrapper, f_type=common_f_type)

        return _wrap(self), _wrap(other)

    def _to_paramfunc(self, other: Any) -> ParamFunction:
        """Convert a callable or scalar to a ParamFunction compatible with self."""
        if isinstance(other, ParamFunction):
            return other

        if callable(other):
            names = list(inspect.signature(other).parameters)
            _ALL_KNOWN = set(CANONICAL_VARS)

            # *args-style callable: assume it takes variables in self's f_type order
            if names and names[0] == "args":
                return ParamFunction(
                    self.dims,
                    lambda space, *args, _f=other: _f(*args),
                    f_type=self.f_type,
                )

            func_vars = [n for n in names if n in _ALL_KNOWN]
            if not func_vars:
                other = cast(
                    ANY_NDARRAYS_FUNC_TYPE, other
                )  # a bit of help for the type checker
                return ParamFunction(
                    self.dims, lambda *args: other(), f_type=self.f_type
                )

            # Preserve the order given by the callable's argument list
            f_type_other = "_".join(func_vars)
            dims_other = {
                k: (self.dims.get(k, 0) if k in func_vars else 0) for k in self.dims
            }
            vars_canon = func_vars

            def fn(space, *args, _f=other, _vc=func_vars, _can=vars_canon):
                return _f(*(args[_can.index(v)] for v in _vc))

            return ParamFunction(dims_other, fn, f_type=f_type_other)

        # scalar / scimba.xp.ndarray constant
        if isinstance(other, (bool, int, float, complex)) or (
            isinstance(other, (list, tuple))
            and all(isinstance(o, (bool, int, float, complex)) for o in other)
        ):
            # Python numbers convert without warning; the capture below is
            # also what torch.compile cannot trace (warnings.simplefilter)
            val = scimba.xp.asarray(other)
            return ParamFunction(
                self.dims, lambda *_args, _v=val: _v, f_type=self.f_type
            )
        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                # capture all warnings in this bloc
                warnings.simplefilter("always")
                val = scimba.xp.asarray(other)
        except Exception:
            raise TypeError(f"Cannot convert {type(other)} to ParamFunction")

        for w in caught_warnings:
            warnings.warn_explicit(
                message=w.message,
                category=w.category,
                filename=w.filename,
                lineno=w.lineno,
                module=None,
                registry=None,
            )
        return ParamFunction(self.dims, lambda *_args, _v=val: _v, f_type=self.f_type)

    def __lshift__(
        self, other: "Callable | ParamFunction | dict[str, Any]"
    ) -> "ParamFunction":
        """``f << g`` is ``f(g(*inputs))``; a dict is :meth:`substitute`."""
        if not (
            isinstance(other, ParamFunction)
            or callable(other)
            or isinstance(other, dict)
        ):
            return NotImplemented
        return self.compose(other, inverse=False)

    def __rlshift__(self, other: Callable) -> ParamFunction:
        """``f << g`` when ``f`` is a plain callable: ``h = other(self(*inputs))``."""
        if not callable(other):
            return NotImplemented
        return self.compose(other, inverse=True)

    def __neg__(self) -> ParamFunction:
        """Returns the negation of the function."""
        return ParamFunction(self.dims, lambda *args: -self(*args), f_type=self.f_type)

    def __add__(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Adds another value, function, or ParamFunction to this function."""
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return s.add_mm(o)

    def add_mm(self, other: ParamFunction) -> ParamFunction:
        """Adds two ParamFunctions element-wise.

        Args:
            other: The other ParamFunction to add.

        Returns:
            A new ParamFunction representing the element-wise sum.
        """
        return ParamFunction(
            self.dims, lambda *args: self(*args) + other(*args), self.f_type
        )

    def __radd__(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Handles right-side addition, delegating to `__add__`."""
        return self.__add__(other)

    def __sub__(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Subtracts another value, function, or ParamFunction from this function."""
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return s.sub_mm(o)

    def sub_mm(self, other: ParamFunction) -> ParamFunction:
        """Subtracts another ParamFunction from this one element-wise.

        Args:
            other: The ParamFunction to subtract.

        Returns:
            A new ParamFunction representing the element-wise difference.
        """
        return ParamFunction(
            self.dims,
            lambda *args: self(*args) - other(*args),
            f_type=self.f_type,
        )

    def __rsub__(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Handles right-side subtraction, delegating to `-(self - other)`."""
        return -self.__sub__(other)

    def __mul__(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Multiplies this function by another value, function, or ParamFunction."""
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return s.mul_mm(o)

    def mul_mm(self, other: ParamFunction) -> ParamFunction:
        """Multiplies two ParamFunctions element-wise.

        Args:
            other: The other ParamFunction to multiply with.

        Returns:
            A new ParamFunction representing the element-wise product.
        """
        return ParamFunction(
            self.dims, lambda *args: self(*args) * other(*args), self.f_type
        )

    def __rmul__(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Handles right-side multiplication, delegating to `__mul__`."""
        return self.__mul__(other)

    def __truediv__(
        self, other: VALUE_TYPE | Callable | ParamFunction
    ) -> ParamFunction:
        """Divides this function by another value, function, or ParamFunction."""
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return s.div_mm(o)

    def __rtruediv__(
        self, other: VALUE_TYPE | Callable | ParamFunction
    ) -> ParamFunction:
        """``other / self`` (reflected division)."""
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return o.div_mm(s)

    def div_mm(self, other: ParamFunction) -> ParamFunction:
        """Divides this ParamFunction by another element-wise.

        Args:
            other: The other ParamFunction to divide by.

        Returns:
            A new ParamFunction representing the quotient.
        """
        return ParamFunction(
            self.dims,
            lambda *args: self(*args) / other(*args),
            f_type=self.f_type,
        )

    def minimum(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Elementwise minimum with a value, function, or ParamFunction.

        Args:
            other: The value, function or ParamFunction to compare with.

        Returns:
            A new ParamFunction, ``scimba.xp.minimum(self, other)``.
        """
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return ParamFunction(
            s.dims, lambda *args: scimba.xp.minimum(s(*args), o(*args)), f_type=s.f_type
        )

    def maximum(self, other: VALUE_TYPE | Callable | ParamFunction) -> ParamFunction:
        """Elementwise maximum with a value, function, or ParamFunction.

        Args:
            other: The value, function or ParamFunction to compare with.

        Returns:
            A new ParamFunction, ``scimba.xp.maximum(self, other)``.
        """
        s, o = self.get_paramfunc_promoted(self._to_paramfunc(other))
        return ParamFunction(
            s.dims, lambda *args: scimba.xp.maximum(s(*args), o(*args)), f_type=s.f_type
        )

    def d_t(self) -> ParamFunction:
        """Computes the first derivative with respect to time.

        Returns:
            A new ParamFunction representing ∂f/∂t.

        Raises:
            ValueError: model is time independent
        """
        if "t" not in self.argnums:
            raise ValueError(
                "trying to compute time derivative of a time-independent function."
            )
        t_index = self.argnums["t"]

        def f_t(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            one = scimba.xp.ones_like(args[t_index])
            return directional_derivative(self, args, t_index, one)

        return ParamFunction(self.dims, f_t, f_type=self.f_type)

    def d_tt(self) -> ParamFunction:
        """Computes the second derivative with respect to time.

        Returns:
            A new ParamFunction representing ∂²f/∂t².

        Raises:
            ValueError: model is time independent
        """
        if "t" not in self.argnums:
            raise ValueError(
                "trying to compute second order time derivative of "
                + "a time-independent function."
            )
        t_index = self.argnums["t"]

        def f_tt(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            one = scimba.xp.ones_like(args[t_index])
            return directional_derivative(self, args, t_index, one, order=2)

        return ParamFunction(self.dims, f_tt, f_type=self.f_type)

    def set_t_0(self, t0: float = 0.0) -> ParamFunction:
        """Specializes the function at a fixed time t = t0.

        Args:
            t0: The time value to fix (defaults to 0.0).

        Returns:
            A new ParamFunction without the time variable in its signature.

        Raises:
            ValueError: model is time independent
        """
        if "t" not in self.argnums:
            raise ValueError("trying to set time value of a time-independent function.")

        def nfunc(m, *args):
            nargs = (
                args[: self.argnums["t"] - 1]
                + (scimba.xp.array([t0]),)
                + args[self.argnums["t"] - 1 :]
            )
            return self(m, *nargs)

        ndims = {key: 0 if key == "t" else val for key, val in self.dims.items()}
        return ParamFunction(ndims, nfunc, f_type=model_type_without_time(self.f_type))

    def partial_derivative_wrt_arg(
        self, arg_index: int, component_index: int, rev: bool = False
    ) -> ParamFunction:
        """Computes a partial derivative with respect to a component of an argument.

        Args:
            arg_index: Index of the argument to differentiate with respect to.
            component_index: Index of the component of the argument.
            rev: Use reverse-mode differentiation if True, else forward-mode.

        Returns:
            A new ParamFunction representing the partial derivative.
        """
        if rev:
            f_t = scimba.jacrev(self, argnums=arg_index)
            return ParamFunction(
                self.dims,
                lambda *args: f_t(*args)[..., component_index],
                f_type=self.f_type,
            )

        def partial(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            e = scimba.at(scimba.xp.zeros_like(args[arg_index]))[component_index].set(
                1.0
            )
            return directional_derivative(self, args, arg_index, e)

        return ParamFunction(self.dims, partial, f_type=self.f_type)

    def partial_derivative(
        self, var: str, component_index: int, rev: bool = False
    ) -> ParamFunction:
        """Computes a partial derivative with respect to the named variable.

        Args:
            var: Name of the variable to differentiate w.r.t.
            component_index: Index of the component of the var. to differentiate w.r.t.
            rev: Use reverse-mode differentiation if True, else forward-mode.

        Returns:
            A new ParamFunction representing ∂f/∂var_i.

        Raises:
            ValueError: model is space independent.
        """
        if var not in self.argnums:
            raise ValueError("function does not depend on variable %s." % var)

        return self.partial_derivative_wrt_arg(
            arg_index=self.argnums[var], component_index=component_index, rev=rev
        )

    def jacobian_wrt_arg(self, arg_index: int, rev: bool = False) -> ParamFunction:
        """Computes the Jacobian with respect to an argument.

        Args:
            arg_index: Index of the argument to differentiate with respect to.
            rev: Use reverse-mode differentiation if True, else forward-mode.

        Returns:
            A new ParamFunction representing the Jacobian.
        """
        if rev:
            f_t = scimba.jacrev(self, argnums=arg_index)
        else:
            f_t = scimba.jacfwd(self, argnums=arg_index)
        return ParamFunction(self.dims, lambda *args: f_t(*args), f_type=self.f_type)

    def jacobian(self, var: str, rev: bool = False) -> ParamFunction:
        """Computes the Jacobian with respect to the named variable.

        Args:
            var: Name of the variable to differentiate w.r.t.
            rev: Use reverse-mode differentiation if True, else forward-mode.

        Returns:
            A new ParamFunction representing the Jacobian ∂f/∂var.

        Raises:
            ValueError: If `var` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(
                f"trying to compute {var}-derivative of a {var}-independent function."
            )
        return self.jacobian_wrt_arg(arg_index=self.argnums[var], rev=rev)
