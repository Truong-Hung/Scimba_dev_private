"""Matrix functions of models and arguments and operators on such likes."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    VALUE_TYPE,
    ParamFunction,
    _infer_common_f_type,
    axis_second_derivatives,
)
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.typing_protocols import (
    ANY_NDARRAYS_FUNC_TYPE,
    NDARRAY_TYPE,
)

#: Time step of a self-composition: none, a number, or read from the space.
TIME_STEP_TYPE = float | Callable[[Any], Any] | None


class ParamMatrixFunction(ParamFunction):
    """class for matrix functions of models and arguments and operators on such likes.

    Args:
        dims: A dictionary specifying the dimensions of input variables
            (e.g., {"x": 2, "t": 1, "mu": 0}).
        fn: The underlying callable function.
        f_type: The input signature, e.g. "x_mu" for f(model, x, mu).
    """

    _TYPE_PRESERVING = (
        "with_normals",
        "compose_post_processing_with",
        "compose_with_pre_processing",
        "compose",
        "pullback",
        "drop",
        "__neg__",
        "__add__",
        "minimum",
        "maximum",
        "__sub__",
        "__mul__",
        "__truediv__",
        "d_t",
        "d_tt",
        "set_t_0",
    )

    def __init__(
        self,
        dims: dict[str, int],
        fn: ANY_NDARRAYS_FUNC_TYPE,
        f_type: str = "x_mu",
    ):
        super().__init__(dims, fn, f_type)

    def _like(self, pf: ParamFunction) -> ParamMatrixFunction:
        """``pf`` as a ParamMatrixFunction."""
        return ParamMatrixFunction(pf.dims, pf.fn, pf.f_type)

    def det(self):
        """Return the determinant of the matrix as a :class:`ParamScalarFunction`.

        Assumes the matrix-valued function returns a square array of shape
        ``(n, n)`` at each evaluation point. Uses :func:`scimba.xp.linalg.det`.

        Returns:
            A :class:`~scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial.ParamScalarFunction`
            wrapping ``det(M(model, x, mu))``.
        """  # noqa E501
        from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
            ParamScalarFunction,
        )

        self_fn = self

        def _det(model, x, mu):
            M = self_fn(model, x, mu)
            return scimba.xp.array([scimba.xp.linalg.det(M)])

        return ParamScalarFunction(self.dims, _det, f_type=self.f_type)

    def abs_det(self):
        """Return the absolute value of the determinant as a :class:`ParamScalarFunction`.

        Equivalent to ``det().abs()`` but computed in a single pass.

        Returns:
            A :class:`~scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial.ParamScalarFunction`
            wrapping ``|det(M(model, x, mu))|``.
        """  # noqa E501
        from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
            ParamScalarFunction,
        )

        self_fn = self

        def _abs_det(model, x, mu):
            M = self_fn(model, x, mu)
            return scimba.xp.array([scimba.xp.abs(scimba.xp.linalg.det(M))])

        return ParamScalarFunction(self.dims, _abs_det, f_type=self.f_type)

    def trace(self) -> ParamScalarFunction:
        """Trace of this matrix-valued function, as a :class:`ParamScalarFunction`.

        Returns:
            A :class:`~scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial.ParamScalarFunction`
            wrapping ``trace(M(model, x, mu))``.
        """  # noqa E501
        from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
            ParamScalarFunction,
        )

        self_fn = self

        def _trace(*args):
            return scimba.xp.trace(self_fn(*args))[None]

        return ParamScalarFunction(self.dims, _trace, f_type=self.f_type)

    def divergence(self, var: str) -> ParamFunction:
        """Row-wise divergence ``(div M)_i = sum_j dM_ij / dvar_j``.

        For a flux tensor ``F(W)`` of shape ``(n, d)``, the ``n`` components of
        ``div F``. The result is untyped (its size is the number of rows): retype
        it with ``_like`` of a function of that size.

        Args:
            var: Name of the variable to take divergence w.r.t.

        Returns:
            A ParamFunction of shape ``(n,)``.
        """
        jac = self.jacobian(var)
        return ParamFunction(
            self.dims,
            lambda *args: scimba.xp.einsum("ijj->i", jac(*args)),
            f_type=self.f_type,
        )

    @property
    def T(self) -> ParamMatrixFunction:  # noqa N802
        """Transpose of this matrix-valued function.

        Returns:
            A :class:`ParamMatrixFunction` wrapping ``M(model, x, mu).T``.
        """
        return self.compose_post_processing_with(lambda M, *_: M.T)  # noqa N803

    def inverse(self) -> ParamMatrixFunction:
        """Inverse of this matrix-valued function.

        Returns:
            A :class:`ParamMatrixFunction` wrapping the inverse of ``M(model, x, mu)``.
        """
        return self.compose_post_processing_with(lambda M, *_: scimba.xp.linalg.inv(M))  # noqa N803

    def __getitem__(self, idx: Any) -> ParamMatrixFunction:
        """Slice the output matrix, e.g. ``d2L[n:, n:]`` for a Hessian block."""
        return self.compose_post_processing_with(lambda M, *_: M[idx])  # noqa N803

    def __matmul__(self, other: ParamFunction) -> ParamFunction:
        """Matrix product M @ other."""
        if isinstance(other, ParamMatrixFunction):
            return ParamMatrixFunction(
                self.dims,
                lambda *args: self(*args) @ other(*args),
                f_type=self.f_type,
            )
        if isinstance(other, ParamFieldFunction):
            return ParamFieldFunction(
                self.dims,
                lambda *args: self(*args) @ other(*args),
                f_type=self.f_type,
                main_var=other.main_var,
            )
        if isinstance(other, ParamVecFunction):
            return ParamVecFunction(
                other.size,
                self.dims,
                lambda *args: self(*args) @ other(*args),
                f_type=self.f_type,
            )
        return ParamFunction(
            self.dims,
            lambda *args: self(*args) @ other(*args),
            f_type=self.f_type,
        )


class ParamVecFunction(ParamFunction):
    """class for matrix functions of models and arguments and operators on such likes.

    Args:
        size: Output size of the wrapped function.
        dim: Dimension of each named variable in `f_type`.
        fn: The wrapped call, ``fn(space, *args) -> array``.
        f_type: The model_type string.
    """

    size: int

    _TYPE_PRESERVING = (
        "freeze",
        "with_normals",
        "compose_post_processing_with",
        "compose_with_pre_processing",
        "compose",
        "substitute",
        "pullback",
        "drop",
        "__neg__",
        "__add__",
        "minimum",
        "maximum",
        "__sub__",
        "__mul__",
        "__rmul__",
        "__truediv__",
        "d_t",
        "d_tt",
        "set_t_0",
        "partial_derivative",
    )

    def __init__(
        self,
        size: int,
        dim: dict[str, int],
        fn: ANY_NDARRAYS_FUNC_TYPE,
        f_type: str = "x_mu",
    ):
        super().__init__(dim, fn, f_type)

        self.size = size

    def _like(self, pf: ParamFunction) -> ParamVecFunction:
        """``pf`` as a ParamVecFunction of this size."""
        return ParamVecFunction(self.size, pf.dims, pf.fn, pf.f_type)

    def component(self, i: int) -> ParamScalarFunction:
        """Extract the i-th output component as a ParamScalarFunction.

        Args:
            i: Index of the component to extract.

        Returns:
            A ParamScalarFunction computing the i-th component.
        """
        return ParamScalarFunction(
            self.dims, lambda *args: self(*args)[i], f_type=self.f_type
        )

    def __getitem__(
        self, idx: int | slice | tuple
    ) -> ParamMatrixFunction | ParamVecFunction | ParamScalarFunction:
        """Slice/index the *output*: ``pf[i]`` is ``pf.component(i)``."""
        if isinstance(idx, tuple):
            return ParamMatrixFunction(
                self.dims, lambda *args: self(*args)[idx], self.f_type
            )
        if isinstance(idx, slice):
            size = len(range(*idx.indices(self.size)))
            return ParamVecFunction(
                size, self.dims, lambda *args: self(*args)[idx], self.f_type
            )
        return self.component(idx)

    def components(self) -> list[ParamScalarFunction]:
        """Split into a list of scalar ParamScalarFunctions, one per output component.

        Returns:
            A list of `self.size` ParamScalarFunctions.
        """
        return [
            ParamScalarFunction(
                self.dims, lambda *args, i=i: self(*args)[i], f_type=self.f_type
            )
            for i in range(self.size)
        ]

    def __matmul__(
        self, other: VALUE_TYPE | Callable | ParamFunction
    ) -> ParamVecFunction:
        """Matrix product ``self @ other``."""
        if isinstance(other, ParamFunction):
            return ParamVecFunction(
                self.size,
                self.dims,
                lambda *args: self(*args) @ other(*args),
                self.f_type,
            )
        elif callable(other):
            nother = self.get_args_extended_function(other)
            return ParamVecFunction(
                self.size,
                self.dims,
                lambda *args: self(*args) @ nother(*args[1:]),
                self.f_type,
            )
        else:
            return ParamVecFunction(
                self.size, self.dims, lambda *args: self(*args) @ other, self.f_type
            )

    def __rmatmul__(
        self, other: VALUE_TYPE | Callable | ParamFunction
    ) -> ParamVecFunction:
        """Matrix product ``other @ self``."""
        if isinstance(other, ParamFunction):
            return ParamVecFunction(
                self.size,
                self.dims,
                lambda *args: other(*args) @ self(*args),
                self.f_type,
            )
        elif callable(other):
            nother = self.get_args_extended_function(other)
            return ParamVecFunction(
                self.size,
                self.dims,
                lambda *args: nother(*args[1:]) @ self(*args),
                self.f_type,
            )
        else:
            return ParamVecFunction(
                self.size, self.dims, lambda *args: other @ self(*args), self.f_type
            )

    def jacobian(self, var: str, rev: bool = False) -> ParamMatrixFunction:
        """Return the Jacobian w.r.t. any named variable, as a ParamMatrixFunction.

        ``size`` need not match the variable's dimension.

        Args:
            var: Name of the variable to differentiate w.r.t.
            rev: Whether to use reverse-mode AD.

        Returns:
            A ParamMatrixFunction computing the Jacobian.

        Raises:
            ValueError: If `var` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(
                f"trying to compute {var}-derivative of a {var}-independent function."
            )
        base = self.jacobian_wrt_arg(arg_index=self.argnums[var], rev=rev)
        return ParamMatrixFunction(base.dims, base.fn, base.f_type)

    def roll(self, shift: int) -> ParamVecFunction:
        """Roll the output array along its (only) axis.

        Args:
            shift: Number of positions to roll by.

        Returns:
            A new ParamVecFunction.
        """
        return ParamVecFunction(
            self.size,
            self.dims,
            lambda *args, _s=shift: scimba.xp.roll(self(*args), shift=_s, axis=0),
            f_type=self.f_type,
        )

    def _self_compose_scan(
        self,
        n: int,
        *args: Any,
        time_step: TIME_STEP_TYPE = None,
        keep: str = "all",
    ) -> Any:
        """Applies `self` to its own output `n` times (``utils.rollout``).

        ``t`` advances by ``time_step`` per application when both are present.
        ``keep="all"`` returns the n new states stacked, ``"last"`` the final one.
        """
        state_vars = [
            v for v in self.f_type.split("_") if v not in ("t", "mu", "n", "dofsl")
        ]
        sizes = [self.dims[v] for v in state_vars]
        if sum(sizes) != self.size:
            raise ValueError(
                f"self_compose requires output size ({self.size}) to match "
                f"the total size of state variables {state_vars} ({sum(sizes)})."
            )
        offsets = [0]
        for s in sizes:
            offsets.append(offsets[-1] + s)

        var_names = self.f_type.split("_")
        space, *rest = args
        arg_by_name = dict(zip(var_names, rest))
        state0 = scimba.xp.concatenate([arg_by_name[v] for v in state_vars], axis=-1)
        cond_by_name = {v: a for v, a in arg_by_name.items() if v not in state_vars}
        state_idx = {v: i for i, v in enumerate(state_vars)}

        advance_time = time_step is not None and "t" in cond_by_name
        dt = time_step(space) if callable(time_step) else time_step

        def step(t: Any, state: Any, _mu: Any) -> Any:
            call_args = [
                state[offsets[state_idx[v]] : offsets[state_idx[v] + 1]]
                if v in state_idx
                else (t if v == "t" else cond_by_name[v])
                for v in var_names
            ]
            return self(space, *call_args)

        return rollout_steps(
            step,
            state0,
            cond_by_name.get("t"),
            dt if advance_time else None,
            n,
            keep=keep,
            first=False,
        )

    def self_compose(
        self, n: int, time_step: TIME_STEP_TYPE = None
    ) -> ParamVecFunction:
        """Composes a step ParamVecFunction with itself `n` times.

        Returns only the final state (n=1 returns self unchanged), without
        stacking the intermediate ones. See :meth:`self_compose_traj` to get
        every intermediate state instead.

        Args:
            n: Number of times to compose `self` with itself.
            time_step: None keeps ``t`` fixed (a conditioning input). A
                number, or a callable reading it from the space at call time,
                advances ``t`` by that much per application (a time step).

        Returns:
            A ParamVecFunction computing the state after n applications.
        """

        def fn(*args: Any, _n: int = n, _dt: TIME_STEP_TYPE = time_step) -> Any:
            return self._self_compose_scan(_n, *args, time_step=_dt, keep="last")

        return ParamVecFunction(self.size, self.dims, fn, f_type=self.f_type)

    def self_compose_traj(
        self, n: int, time_step: TIME_STEP_TYPE = None
    ) -> ParamVecFunction:
        """Like :meth:`self_compose`, but returns the states after 1, ..., n steps.

        They are concatenated into one flat vector, not stacked on a new axis.

        Args:
            n: Number of times to compose `self` with itself.
            time_step: As in :meth:`self_compose`.

        Returns:
            A ParamVecFunction computing the flat trajectory, shape
            ``(n * state_size,)``.
        """

        def fn(*args: Any, _n: int = n, _dt: TIME_STEP_TYPE = time_step) -> Any:
            return self._self_compose_scan(_n, *args, time_step=_dt).reshape(-1)

        return ParamVecFunction(n * self.size, self.dims, fn, f_type=self.f_type)

    def inverse(
        self,
        b: Any,
        wrt: str | Sequence[str] = "x",
        x0: VALUE_TYPE | Callable | ParamFunction | None = None,
        pin: dict[str, VALUE_TYPE | Callable | ParamFunction] | None = None,
        n_iter: int = 20,
    ) -> "ParamFieldFunction | tuple[ParamVecFunction, ...]":
        """Solve ``f(..., wrt, ...) = b`` for the ``wrt`` variable(s) via Newton.

        ``b``, ``x0`` and ``pin`` are evaluated once at the call args, so
        ``arg(f, wrt)`` means the value passed in. Several ``wrt`` are dropped.

        Args:
            b: the target value; a constant, callable or ParamFunction.
            wrt: the variable(s) to solve for, ``sum(dims[w]) == size``.
            x0: the Newton initial guess (default zero), promoted like ``b``.
            pin: other variable name -> value held fixed during Newton.
            n_iter: number of Newton iterations (``lax.fori_loop``).

        Returns:
            A ParamFieldFunction (main_var=wrt) for a single name, otherwise a
            tuple of ParamVecFunction, one per name.

        Raises:
            ValueError: If sum(dims[w] for w in wrt) != size.
        """
        single = isinstance(wrt, str)
        wrt_list = [wrt] if single else list(wrt)
        total_size = sum(self.dims[w] for w in wrt_list)
        if total_size != self.size:
            raise ValueError(
                f"inverse requires sum(dims[w] for w in wrt) ({total_size}) "
                f"== size ({self.size}) -- a square system."
            )
        pin = pin or {}
        pin_names = list(pin)
        x0_val = scimba.xp.zeros(self.size) if x0 is None else x0
        extras_raw = [self._to_paramfunc(b), self._to_paramfunc(x0_val)] + [
            self._to_paramfunc(pin[name]) for name in pin_names
        ]

        f = self
        for e in extras_raw:
            f, _ = f.get_paramfunc_promoted(e)
        wrapped = []
        for e in extras_raw:
            f, w = f.get_paramfunc_promoted(e)
            wrapped.append(w)
        target, x0_pf, *pin_pfs = wrapped
        pin_map = dict(zip(pin_names, pin_pfs))
        pin_argidx = {name: f.argnums[name] for name in pin_names}
        argidxs = [f.argnums[w] for w in wrt_list]
        sizes = [self.dims[w] for w in wrt_list]
        offsets = [0]
        for s in sizes:
            offsets.append(offsets[-1] + s)

        def fn(
            *call_args: Any,
            _f: ParamFunction = f,
            _target: ParamFunction = target,
            _x0: ParamFunction = x0_pf,
            _pin_map: dict = pin_map,
            _pin_argidx: dict = pin_argidx,
            _argidxs: list = argidxs,
            _offsets: list = offsets,
            _n_iter: int = n_iter,
        ) -> NDARRAY_TYPE:
            target_value = _target(*call_args)
            x0_value = _x0(*call_args)
            pin_values = {name: pf(*call_args) for name, pf in _pin_map.items()}

            def residual(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
                args = list(call_args)
                for i, idx in enumerate(_argidxs):
                    args[idx] = x[_offsets[i] : _offsets[i + 1]]
                for name, val in pin_values.items():
                    args[_pin_argidx[name]] = val
                return _f(*args) - target_value

            jac_residual = scimba.jacobian(residual)

            def body(_: int, x: NDARRAY_TYPE) -> NDARRAY_TYPE:
                return x - scimba.xp.linalg.solve(jac_residual(x), residual(x))

            return scimba.lax.fori_loop(0, _n_iter, body, x0_value)

        if single:
            return ParamFieldFunction(f.dims, fn, f_type=f.f_type, main_var=wrt)

        # Multiple wrt: throwaway candidate names, dropped from the signature.
        combined = ParamVecFunction(total_size, f.dims, fn, f_type=f.f_type)
        for name in wrt_list:
            combined = combined.drop(name)
        return tuple(
            combined[offsets[i] : offsets[i + 1]] for i in range(len(wrt_list))
        )

    @classmethod
    def cat(
        cls,
        sequence_of_funcs: Sequence[
            ParamScalarFunction | ParamFieldFunction | ParamVecFunction
        ],
    ) -> ParamVecFunction:
        """Concatenate several ParamFunctions' outputs into one ParamVecFunction.

        Each function's own f_type is promoted to their shared union f_type
        (see ``_infer_common_f_type``) before concatenating.

        Args:
            sequence_of_funcs: The ParamFunctions to concatenate, in order.

        Returns:
            A ParamVecFunction of size ``sum(f.size for f in sequence_of_funcs)``.
        """
        target_f_type = sequence_of_funcs[0].f_type
        for f in sequence_of_funcs[1:]:
            target_f_type = _infer_common_f_type(target_f_type, f.f_type)

        target_dims: dict[str, int] = {}
        for f in sequence_of_funcs:
            for k, v in f.dims.items():
                target_dims[k] = max(target_dims.get(k, 0), v)

        def _promote(f: ParamFunction) -> ParamFunction:
            if f.f_type == target_f_type and f.dims == target_dims:
                return f
            target_vars = target_f_type.split("_")
            func_vars = f.f_type.split("_")
            indices = [target_vars.index(v) for v in func_vars]

            def wrapper(space, *args, _f=f, _idx=indices):
                return _f(space, *(args[i] for i in _idx))

            return ParamFunction(target_dims, wrapper, f_type=target_f_type)

        promoted = [_promote(f) for f in sequence_of_funcs]

        return ParamVecFunction(
            size=sum(f.size for f in sequence_of_funcs),
            dim=target_dims,
            fn=lambda *args: scimba.xp.concatenate(
                [scimba.xp.atleast_1d(f(*args)) for f in promoted]
            ),
            f_type=target_f_type,
        )

    def __repr__(self) -> str:
        """Return a debug string summarizing f_type, size and dims."""
        return (
            f"ParamVecFunction {self.f_type}, of size (output dim) {self.size} "
            f"and dim (input dim) {self.dims}"
        )


def arg(pf: ParamFunction, var: str) -> ParamVecFunction:
    """The identity function on `var`, sharing `pf`'s dims/f_type.

    E.g. ``x_new = arg(F, "x") + dt * F``.

    Args:
        pf: A ParamFunction sharing `var`'s dims/f_type.
        var: Name of the variable to extract.

    Returns:
        g(space, *args) = the `var` argument, as a ParamVecFunction of size
        dims[var].

    Raises:
        ValueError: If `var` is not part of `pf`'s f_type.
    """
    if var not in pf.argnums:
        raise ValueError(f"var {var!r} not in f_type {pf.f_type!r}")
    i = pf.argnums[var] - 1
    return ParamVecFunction(
        pf.dims[var], pf.dims, lambda _space, *args, _i=i: args[_i], f_type=pf.f_type
    )


class ParamFieldFunction(ParamVecFunction):
    """class for field functions of models and arguments and operators on such likes.

    Args:
        dims: Dimension of each named variable in `f_type`.
        fn: The wrapped call, ``fn(space, *args) -> array``.
        f_type: The model_type string.
        main_var: Name of the variable whose dimension equals ``size``.

    Raises:
        ValueError: If `main_var` is not in `dims`.
    """

    main_var: str = "x"

    _TYPE_PRESERVING = (
        "with_normals",
        "compose_post_processing_with",
        "compose_with_pre_processing",
        "compose",
        "substitute",
        "__neg__",
        "__add__",
        "minimum",
        "maximum",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__matmul__",
        "__rmatmul__",
        "d_t",
        "d_tt",
        "set_t_0",
        "partial_derivative",
        "roll",
    )

    def __init__(
        self,
        dims: dict[str, int],
        fn: ANY_NDARRAYS_FUNC_TYPE,
        f_type: str = "x_mu",
        main_var: str = "x",
    ):
        if main_var not in dims:
            raise ValueError(f"the main variable {main_var} must be in dims")

        self.main_var = main_var
        super().__init__(dims[main_var], dims, fn, f_type)

    @classmethod
    def __from_paramvec_function(
        cls,
        param_function: ParamVecFunction,
        main_var: str,
    ) -> ParamFieldFunction:
        if not (param_function.dims[main_var] == param_function.size):
            raise ValueError(
                "size (%d) does not match the dimension"
                " of the main variable (%d)"
                % (param_function.size, param_function.dims[main_var])
            )
        return cls(
            param_function.dims, param_function.fn, param_function.f_type, main_var
        )

    def _like(self, pf: ParamFunction) -> ParamFieldFunction:
        """``pf`` (of the size of the main variable) as a ParamFieldFunction."""
        if isinstance(pf, ParamVecFunction):
            return ParamFieldFunction.__from_paramvec_function(pf, self.main_var)
        return ParamFieldFunction(pf.dims, pf.fn, pf.f_type, self.main_var)

    def dot(self, other: Any) -> ParamScalarFunction:
        """Dot product between this field and another field/callable/constant.

        Args:
            other: The other field, a plain callable, or a constant.

        Returns:
            A ParamScalarFunction computing the dot product.
        """
        o = self._to_paramfunc(other)
        s, o = self.get_paramfunc_promoted(o)

        def _dot(*args, _s=s, _o=o):
            sv = _s(*args)
            ov = scimba.xp.broadcast_to(_o(*args), sv.shape)
            return scimba.xp.dot(sv, ov)[None]

        return ParamScalarFunction(s.dims, _dot, f_type=s.f_type)

    def dot_mm(self, other: ParamFieldFunction) -> ParamScalarFunction:
        """Dot product between two ParamFieldFunction.

        Args:
            other: The other ParamFieldFunction to dot with.

        Returns:
            A ParamScalarFunction computing the dot product.

        Raises:
            ValueError: If self.size != other.size.
        """
        if self.size != other.size:
            raise ValueError("sizes must be equal; got {self.size} and {other.size}")
        return ParamScalarFunction(
            self.dims,
            lambda *args: scimba.xp.sum(
                self(*args) * other(*args), axis=-1, keepdims=True
            ),
            f_type=self.f_type,
        )

    def inverse(
        self,
        b: Any,
        wrt: str | None = None,
        x0: VALUE_TYPE | Callable | ParamFunction | None = None,
        pin: dict[str, VALUE_TYPE | Callable | ParamFunction] | None = None,
        n_iter: int = 20,
    ) -> ParamFieldFunction:
        """Like :meth:`ParamVecFunction.inverse`.

        Defaults ``wrt`` to this field's main_var, instead of unconditionally "x".

        Args:
            b: See :meth:`ParamVecFunction.inverse`.
            wrt: The variable to solve for; defaults to ``self.main_var``.
            x0: See :meth:`ParamVecFunction.inverse`.
            pin: See :meth:`ParamVecFunction.inverse`.
            n_iter: See :meth:`ParamVecFunction.inverse`.

        Returns:
            A ParamFieldFunction (main_var=wrt) computing the Newton
            solution for ``wrt``.
        """
        return super().inverse(
            b, wrt=self.main_var if wrt is None else wrt, x0=x0, pin=pin, n_iter=n_iter
        )

    def divergence(self, var: str) -> ParamScalarFunction:
        """Returns div f = trace of the Jacobian w.r.t. the named variable.

        Args:
            var: Name of the variable to take divergence w.r.t.

        Returns:
            A ParamScalarFunction computing div f.
        """
        jac = self.jacobian(var)
        return ParamScalarFunction(
            self.dims, lambda *args: scimba.xp.trace(jac(*args)), f_type=self.f_type
        )

    def curl(self, var: str) -> ParamScalarFunction | ParamFieldFunction:
        """Returns curl f w.r.t. the named variable, for a 2D or 3D vector field.

        Args:
            var: Name of the variable to take curl w.r.t.

        Returns:
            A ParamScalarFunction (2D field) or ParamFieldFunction (3D
            field) computing curl f.

        Raises:
            ValueError: If this field has fewer than 2 or more than 3
                components.
        """
        if self.size == 1:
            raise ValueError("Curl is not defined for 1D fields.")
        if self.size > 3:
            raise ValueError(
                "Curl is not defined for fields with more than 3 components."
            )

        def curl_components(*args: scimba.xp.ndarray) -> scimba.xp.ndarray:
            jac = self.jacobian(var)
            if self.size == 2:
                return scimba.xp.array(
                    [
                        jac(*args)[1, 0] - jac(*args)[0, 1],
                    ]  # y-component  # -x-component
                )
            else:  # self.size == 3:
                return scimba.xp.array(
                    [
                        jac(*args)[2, 1] - jac(*args)[1, 2],
                        jac(*args)[0, 2] - jac(*args)[2, 0],
                        jac(*args)[1, 0] - jac(*args)[0, 1],
                    ]  # y-component  # -x-component
                )

        if self.size == 2:
            return ParamScalarFunction(self.dims, curl_components, self.f_type)
        else:
            return ParamFieldFunction(
                self.dims, curl_components, self.f_type, self.main_var
            )

    def laplacian_wrt_arg(self, arg_index: int) -> ParamFieldFunction:
        """Returns Δf = trace of hessian matrix w.r.t. args[arg_index].

        Args:
            arg_index: Positional index of the variable to differentiate
                twice w.r.t.

        Returns:
            A ParamFieldFunction computing the Laplacian.
        """
        return ParamFieldFunction(
            self.dims,
            lambda *args: axis_second_derivatives(self, args, arg_index),
            f_type=self.f_type,
            main_var=self.main_var,
        )

    def laplacian(self, var: str) -> ParamFieldFunction:
        """Returns laplacian w.r.t. the named variable.

        Args:
            var: Name of the variable to differentiate twice w.r.t.

        Returns:
            A ParamFieldFunction computing the Laplacian.

        Raises:
            ValueError: If `var` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(
                f"trying to compute {var}-derivative of a {var}-independent function."
            )
        return self.laplacian_wrt_arg(self.argnums[var])

    @classmethod
    def cat(
        cls,
        sequence_of_funcs: Sequence[
            ParamScalarFunction | ParamFieldFunction | ParamVecFunction
        ],
        main_var: str = "x",
    ) -> ParamFieldFunction:
        """Concatenate several ParamFunctions' outputs into one ParamFieldFunction.

        Args:
            sequence_of_funcs: The ParamFunctions to concatenate, in order.
            main_var: Name of the variable whose dimension must equal the
                concatenated size.

        Returns:
            A ParamFieldFunction (main_var=main_var).

        Raises:
            ValueError: If dims[main_var] doesn't match the concatenated size.
        """
        res = ParamVecFunction.cat(sequence_of_funcs)
        if not res.dims[main_var] == res.size:
            raise ValueError(
                "%s input dim (%d) and output dim (%d) must coincide"
                % (main_var, res.dims[main_var], res.size)
            )
        return ParamFieldFunction.__from_paramvec_function(res, main_var)


class ParamScalarFunction(ParamVecFunction):
    """class for scalar functions of models and arguments and operators on such likes.

    Args:
        dims: Dimension of each named variable in `f_type`.
        fn: The wrapped call, ``fn(space, *args) -> array`` of size 1.
        f_type: The model_type string.
    """

    _TYPE_PRESERVING = (
        "freeze",
        "with_normals",
        "compose_post_processing_with",
        "compose_with_pre_processing",
        "compose",
        "substitute",
        "__neg__",
        "__add__",
        "minimum",
        "maximum",
        "__sub__",
        "__mul__",
        "__rmul__",
        "__truediv__",
        "d_t",
        "d_tt",
        "set_t_0",
        "partial_derivative",
    )

    def __init__(
        self,
        dims: dict[str, int],
        fn: ANY_NDARRAYS_FUNC_TYPE,
        f_type: str = "x_mu",
    ):
        super().__init__(1, dims, fn, f_type)

    @classmethod
    def __from_paramvec_function(
        cls,
        param_function: ParamVecFunction,
    ) -> ParamScalarFunction:
        if param_function.size != 1:
            raise ValueError("size must be 1 for ParamScalarFunction.")
        return cls(
            param_function.dims,
            param_function.fn,
            param_function.f_type,
        )

    def _like(self, pf: ParamFunction) -> ParamScalarFunction:
        """``pf`` (of size 1) as a ParamScalarFunction."""
        if isinstance(pf, ParamVecFunction):
            return ParamScalarFunction.__from_paramvec_function(pf)
        return ParamScalarFunction(pf.dims, pf.fn, pf.f_type)

    def __pow__(self, power: int):
        """Element-wise power ``self ** power``."""
        return ParamScalarFunction(
            self.dims, lambda *args: self(*args) ** power, f_type=self.f_type
        )

    def gradient_wrt_arg(self, var: str) -> ParamFieldFunction:
        """Returns gradient of f w.r.t. args[i], other args fixed.

        Args:
            var: Name of the variable to differentiate w.r.t.

        Returns:
            A ParamFieldFunction (main_var=var) computing the gradient.

        Raises:
            ValueError: If `var` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(f"var {var} not a valid symbol")

        f_arg = scimba.grad(
            lambda *args: scimba.xp.squeeze(self(*args)), argnums=self.argnums[var]
        )

        return ParamFieldFunction(self.dims, f_arg, f_type=self.f_type, main_var=var)

    # Public alias, for any variable name (gradient("p"), gradient("q")).
    gradient = gradient_wrt_arg

    def gradient_perp(self, var: str) -> ParamFieldFunction:
        """Returns ``grad^perp p = (-d_y p, d_x p)``, 2D only.

        Args:
            var: Name of the variable to differentiate w.r.t.

        Returns:
            A ParamFieldFunction (main_var=var) computing ``grad^perp p``.

        Raises:
            ValueError: If ``var`` is not two-dimensional.
        """
        if self.dims.get(var) != 2:
            raise ValueError(
                f"gradient_perp needs a 2D variable, {var!r} has dimension "
                f"{self.dims.get(var)}."
            )
        grad = self.gradient(var)

        def _perp(*args: scimba.xp.ndarray) -> scimba.xp.ndarray:
            g = grad(*args)
            return scimba.xp.array([-g[1], g[0]])

        return ParamFieldFunction(self.dims, _perp, f_type=self.f_type, main_var=var)

    def curl(self, var: str) -> ParamFieldFunction:
        """Returns the 2D vector curl of a scalar, ``(d_y s, -d_x s) = -grad^perp s``.

        Args:
            var: Name of the variable to differentiate w.r.t.

        Returns:
            A ParamFieldFunction (main_var=var) computing the vector curl.

        Raises:
            ValueError: If ``var`` is not two-dimensional.
        """
        if self.dims.get(var) != 2:
            raise ValueError(
                f"the vector curl of a scalar needs a 2D variable, {var!r} has "
                f"dimension {self.dims.get(var)}."
            )
        grad = self.gradient(var)

        def _vector_curl(*args: scimba.xp.ndarray) -> scimba.xp.ndarray:
            g = grad(*args)
            return scimba.xp.array([g[1], -g[0]])

        return ParamFieldFunction(
            self.dims, _vector_curl, f_type=self.f_type, main_var=var
        )

    def advection(
        self, var: str, v: Callable | ParamFieldFunction
    ) -> ParamScalarFunction:
        """Returns v · ∇_var f, the advection of f by the field v.

        Args:
            var: Name of the variable to differentiate w.r.t.
            v: The advection field. Either a ParamFieldFunction or a plain Callable.

        Returns:
            A new ParamScalarFunction representing v · ∇_var f.
        """
        return self.gradient(var).dot(v)

    def bracket(
        self, var: str, g: ParamScalarFunction, axis: int = 2
    ) -> ParamScalarFunction:
        """Returns the Poisson bracket (∇f × ∇g) · e_axis w.r.t the named variable.

        In 2D (axis=2): ∂f/∂x₀ ∂g/∂x₁ - ∂f/∂x₁ ∂g/∂x₀
        In 3D: component of ∇f × ∇g along the given axis (0=x, 1=y, 2=z).

        Args:
            var: Name of the variable to bracket w.r.t.
            g: The other ParamScalarFunction.
            axis: Which axis to project the cross product onto.

        Returns:
            A ParamScalarFunction computing the Poisson bracket.
        """
        i, j = (axis + 1) % 3, (axis + 2) % 3
        return self.partial_derivative(var, i) * g.partial_derivative(
            var, j
        ) - self.partial_derivative(var, j) * g.partial_derivative(var, i)

    def hessian_wrt_arg(self, arg_index: int) -> ParamScalarFunction:
        """Returns *args -> (∂f / ∂arg[arg_index]_component_index](*args) ∈ R^p.

        Where f : (*args) ↦ R^p and args[arg_index] ∈ R^n.

        Args:
            arg_index: Positional index of the variable to differentiate
                twice w.r.t.

        Returns:
            A ParamScalarFunction computing the full Hessian matrix.
        """
        hessian = scimba.hessian(
            lambda *args: scimba.xp.squeeze(self(*args)), argnums=arg_index
        )
        return ParamScalarFunction(
            self.dims,
            lambda *args: hessian(*args),
            f_type=self.f_type,
        )

    def hessian(self, var: str) -> ParamScalarFunction:
        """Returns ∇²f, the full Hessian w.r.t. the named variable, shape (d, d).

        Args:
            var: Name of the variable to differentiate twice w.r.t.

        Returns:
            A ParamScalarFunction computing the full Hessian matrix.

        Raises:
            ValueError: If `var` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(f"var {var} not a valid symbol")
        return self.hessian_wrt_arg(self.argnums[var])

    def det_hessian(self, var: str) -> ParamScalarFunction:
        """Returns det(∇²f), e.g. for the Monge-Ampère residual g(∇u) det(∇²u) − f.

        Args:
            var: Name of the variable to differentiate w.r.t.

        Returns:
            A ParamScalarFunction computing det(∇²f).
        """
        hessian = scimba.hessian(
            lambda *args: scimba.xp.squeeze(self(*args)), argnums=self.argnums[var]
        )
        return ParamScalarFunction(
            self.dims,
            lambda *args: scimba.xp.linalg.det(hessian(*args))[None],
            f_type=self.f_type,
        )

    def log_det_hessian(self, var: str) -> ParamScalarFunction:
        """Returns log det(∇²f) w.r.t. ``var``, computed with ``slogdet``.

        Args:
            var: Name of the variable to differentiate w.r.t.

        Returns:
            A ParamScalarFunction computing log det(∇²f).
        """
        hessian = scimba.hessian(
            lambda *args: scimba.xp.squeeze(self(*args)), argnums=self.argnums[var]
        )
        return ParamScalarFunction(
            self.dims,
            lambda *args: scimba.xp.linalg.slogdet(hessian(*args))[1][None],
            f_type=self.f_type,
        )

    def laplacian_wrt_arg(self, arg_index: int) -> ParamScalarFunction:
        """Returns Δf w.r.t. args[arg_index], the sum of the second derivatives.

        Each ``d²f/dx_i²`` is a ``jvp`` of a ``jvp`` along ``e_i``; the
        off-diagonal Hessian entries are never computed.

        Args:
            arg_index: Positional index of the variable to differentiate
                twice w.r.t.

        Returns:
            A ParamScalarFunction computing the Laplacian.
        """

        def laplacian(*args: NDARRAY_TYPE) -> NDARRAY_TYPE:
            def f(*a: NDARRAY_TYPE) -> NDARRAY_TYPE:
                return scimba.xp.squeeze(self(*a))

            return axis_second_derivatives(f, args, arg_index)[None]

        return ParamScalarFunction(
            self.dims,
            laplacian,
            f_type=self.f_type,
        )

    def laplacian(self, var: str) -> ParamScalarFunction:
        """Returns the laplacian w.r.t. the named variable.

        Args:
            var: Name of the variable to differentiate twice w.r.t.

        Returns:
            A ParamScalarFunction computing the Laplacian.

        Raises:
            ValueError: If `var` is not part of this function's f_type.
        """
        if var not in self.argnums:
            raise ValueError(f"var {var} not a valid symbol")
        return self.laplacian_wrt_arg(self.argnums[var])

    def anisotropic_laplacian(
        self, var: str, a: Callable | VALUE_TYPE
    ) -> ParamScalarFunction:
        """Anisotropic laplacian w.r.t var.

        Returns -trace( jacobian("x")( a(x) @ gradient("x")(f) ) )

        Args:
            var: Name of the variable to differentiate w.r.t.
            a: Function (x) -> square matrix (dim_x x dim_x), not depending
                on m.

        Returns:
            A ParamScalarFunction computing the anisotropic Laplacian.
        """
        grad_f = self.gradient(var)
        a_grad_f = a @ grad_f
        op = a_grad_f.divergence(var)

        return ParamScalarFunction(
            self.dims, lambda m, *args: -op(m, *args), f_type=self.f_type
        )

    def __repr__(self):
        """Return a debug string summarizing f_type, size and dims."""
        return (
            f"ParamScalarFunction {self.f_type}, of size (output dim) {self.size} "
            f"and dim (input dim) {self.dims}"
        )
