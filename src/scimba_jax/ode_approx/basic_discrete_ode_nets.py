"""Basic discrete ODE flows (JAX/ScimbaPytree).

A flow exposes ``self.step``, a ``ParamVecFunction`` of ``(t?, x, mu)`` called
as ``step(flow, ...)``; its vector field is an ``AbstractApproxSpace`` or a callable.
"""

from __future__ import annotations

import copy
import functools
import inspect
import warnings
from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
    arg,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

FlowTerm = AbstractApproxSpace | Callable


def _make_paramfunc(
    net: FlowTerm,
    out_size: int,
    dims: dict[str, int],
    f_type: str,
    attr: str,
) -> ParamVecFunction:
    """Wrap an approx-space/callable into a ParamVecFunction of the given signature."""
    # Read live through `getattr(flow, attr)`, so gradients reach it.
    if hasattr(net, "create_variables"):
        variables = net.create_variables()
        if len(variables) < 1:
            raise ValueError(
                "create_variables() must return at least one ParamFunction."
            )
        pf = variables[0]
        if pf.f_type != f_type:
            raise ValueError(
                f"the net must be built with model_type={f_type!r} (got {pf.f_type!r})."
            )
        return ParamVecFunction(
            out_size,
            pf.dims,
            lambda flow, *a, _pf=pf, _attr=attr: _pf(getattr(flow, _attr), *a),
            pf.f_type,
        )

    if not callable(net):
        raise TypeError(f"{net!r} must be an AbstractApproxSpace or a plain callable.")
    baked = _baked_trainables(net)
    if baked:
        warnings.warn(
            f"the field {attr!r} ({net!r}) reaches {baked} declared trainable reals "
            "through a closure, a bound method or a global: they are compile-time "
            "constants of the step and get no gradient (the flow trains nothing). "
            "Pass the network itself as the field, a pytree callable: e.g. "
            "GridStateField(fno, grid_shape) for a grid operator, or a "
            "ScimbaPytree with the network as a field and a __call__.",
            UserWarning,
            stacklevel=3,
        )

    # Arguments arrive in f_type's order. Read live too: a callable pytree may
    # carry trainable leaves, which a closure would bake in as constants.
    def fn(flow: FlowTerm, *args: NDARRAY_TYPE, _attr: str = attr) -> NDARRAY_TYPE:
        return scimba.xp.atleast_1d(getattr(flow, _attr)(*args))

    return ParamVecFunction(out_size, dims, fn, f_type=f_type)


def live_dt(
    like: ParamFunction,
    scale: Callable[[Any], Any] | None = None,
    built_with: Any = None,
) -> ParamFunction:
    """``scale(flow.dt)`` as a ParamFunction of ``like``'s signature, read at call time.

    The space a step is called with is the flow (``step(flow, ...)``), so the
    time step is read from it when the step runs: an array ``dt`` is a pytree
    leaf of the flow, traced, so a new value does not recompile; a Python
    number gives a compile-time constant. ``scale`` is applied to the number
    in Python (``dt / 2`` stays a Python division for a float ``dt``).

    Args:
        like: Gives the signature (dims, f_type) of the result.
        scale: Applied to ``flow.dt`` (default: none).
        built_with: The flow's ``dt`` when the step is built. A Python number
            is turned into its constant now, once, as the captured ``dt`` of
            the schemes was; the step then traces to the same program.

    Returns:
        A ParamFunction returning ``scale(flow.dt)``.
    """

    def scaled(dt: Any) -> Any:
        return dt if scale is None else scale(dt)

    def key(dt: Any) -> Any:
        return (type(dt), repr(dt)) if isinstance(dt, _NUMBER) else None

    built_key = key(built_with)
    built = None if built_key is None else scimba.xp.asarray(scaled(built_with))

    def fn(flow: Any, *_args: Any) -> Any:
        dt = flow.dt
        if built_key is not None and key(dt) == built_key:
            return built
        value = scaled(dt)
        # a constant made inside one trace and reused by the next one broke a
        # chunked training loop on JAX 0.11 (fewer executable arguments than
        # compiled): a changed number gets a fresh constant at each call
        return scimba.xp.asarray(value) if isinstance(value, _NUMBER) else value

    return ParamFunction(like.dims, fn, f_type=like.f_type)


_NUMBER = (bool, int, float, complex)


def _half(dt: Any) -> Any:
    return dt / 2


def _safe_n_trainable(obj: Any) -> int:
    """``n_trainable`` of a pytree holding a ``ScimbaPytree``, else 0."""
    if isinstance(obj, (list, tuple)):
        return sum(_safe_n_trainable(o) for o in obj)
    if isinstance(obj, dict):
        return sum(_safe_n_trainable(o) for o in obj.values())
    if not isinstance(obj, ScimbaPytree):
        return 0
    try:
        return n_trainable(obj)
    except Exception:  # noqa: BLE001 (a guard: never break a construction)
        return 0


def _baked_trainables(fn: Callable) -> int:
    """Declared trainable reals a plain callable reaches outside the pytree.

    A plain function, a lambda, a ``functools.partial`` or a bound method is
    not a pytree: it sits in the flow's ``aux_data``, and the networks it
    reaches through its closure, its defaults, its bound object, its partial
    arguments or the globals it names are constants of the compiled step.
    Measured: ``lambda u, mu: fno(u)`` in an ``Rk4Flow`` gives 0 trainable
    reals for an FNO of 7 665.

    Args:
        fn: The field.

    Returns:
        The number of such reals (0 for a pytree callable).
    """
    leaves = scimba.tree_util.tree_leaves(fn)
    if not (len(leaves) == 1 and leaves[0] is fn):
        return 0  # a registered pytree: its leaves are read live
    reached: list = []
    if inspect.ismethod(fn):
        reached.append(fn.__self__)
        fn = fn.__func__
    if isinstance(fn, functools.partial):
        reached += [*fn.args, *fn.keywords.values()]
        fn = fn.func
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            reached.append(cell.cell_contents)
        except ValueError:  # an empty cell
            pass
    reached += list(getattr(fn, "__defaults__", None) or ())
    code, globs = getattr(fn, "__code__", None), getattr(fn, "__globals__", {})
    if code is not None:
        reached += [globs[name] for name in code.co_names if name in globs]
    return sum(_safe_n_trainable(o) for o in reached)


class _DerivedStep:
    """The step of a flow in its ``aux_data``: equal to any other, hash 0.

    ``step`` is built by ``scheme`` from the flow's other fields alone (class,
    sizes, ``dt``, field, options), which are in the ``aux_data`` themselves,
    so two flows whose other fields compare equal have steps computing the
    same function: the step must not make their treedefs differ. A
    ``ParamVecFunction`` compares by identity (a closure), which made every
    rebuilt identical flow a new compilation. Same contract as
    ``scimba_pytree._StaticCaches``.

    Args:
        step: The flow's step.
    """

    __slots__ = ("step",)

    def __init__(self, step: ParamVecFunction | None):
        self.step = step

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _DerivedStep)

    def __hash__(self) -> int:
        return 0


class _Flow(ScimbaPytree):
    """What every flow shares: its trainable size, its live time step.

    ``step`` lives in ``__dict__["_scimba_step"]`` (outside the classified
    fields) and travels in the ``aux_data`` as a :class:`_DerivedStep`.
    """

    @property
    def step(self) -> ParamVecFunction:
        """The step ``x_n -> x_{n+1}``, called as ``step(flow, ...)``.

        Returns:
            The step.
        """
        return self.__dict__["_scimba_step"]

    @step.setter
    def step(self, value: ParamVecFunction) -> None:
        self.__dict__["_scimba_step"] = value

    def tree_flatten(self) -> tuple:
        """The ScimbaPytree flatten, the step added as a :class:`_DerivedStep`.

        Returns:
            The children and the auxiliary data.
        """
        children, aux = super().tree_flatten()
        aux = dict(aux)
        aux["derived_step"] = _DerivedStep(self.__dict__.get("_scimba_step"))
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data: dict, children: Any) -> "_Flow":
        """The ScimbaPytree unflatten, the step handed back.

        Args:
            aux_data: The auxiliary data.
            children: The children.

        Returns:
            The rebuilt flow.
        """
        aux = dict(aux_data)
        holder = aux.pop("derived_step", None)
        res = super().tree_unflatten(aux, children)
        if holder is not None and holder.step is not None:
            res.__dict__["_scimba_step"] = holder.step
        return res

    def with_dt(self, dt: Any) -> "_Flow":
        """A copy of the flow with another time step, the same step function.

        An array ``dt`` is a pytree leaf: flows that differ only by its value
        share one compiled program (a Python float is a compile-time constant).

        Args:
            dt: The new time step, a Python number or an array.

        Returns:
            The copy.
        """
        new = copy.copy(self)
        new.dt = dt
        return new

    def _dt(
        self, like: ParamFunction, scale: Callable[[Any], Any] | None = None
    ) -> ParamFunction:
        """:func:`live_dt` of this flow (its constant built from ``self.dt`` now).

        Args:
            like: Gives the signature of the result.
            scale: Applied to ``dt``.

        Returns:
            The live time step as a ParamFunction.
        """
        return live_dt(like, scale, self.dt)

    def _at_new_time(self, f: ParamVecFunction) -> ParamVecFunction:
        """``f`` read at ``t + dt``, the implicit part of backward Euler (NOTES)."""
        if not self.time_dependent:
            return f
        t = arg(f, "t")
        return f << {"t": t + self._dt(t)}

    def ndof(self) -> int:
        """Number of trainable reals, the optimiser's ``n_theta``.

        Returns:
            The size of the declared trainable leaves.
        """
        return n_trainable(self)


class _OneStepFlow(_Flow):
    """A flow of ``(t?, x, mu)`` built from one vector field ``F``.

    Subclasses write :meth:`scheme`; ``field_size`` is ``F``'s output size in
    units of ``dim``.

    Args:
        dim: Dimension of the state x.
        vector_field: Network mapping [x, cond] -> F (``field_size * dim`` outputs).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    field_size = 1

    def __init__(
        self,
        dim: int,
        vector_field: FlowTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        self.dim = dim
        self.dt = dt
        self.time_dependent = time_dependent
        self.params_dim = params_dim
        self.state_var = state_var
        self.F = vector_field

        f_type = ("t_" if time_dependent else "") + f"{state_var}_mu"
        dims = {"t": 1 if time_dependent else 0, state_var: dim, "mu": params_dim}
        size = self.field_size * dim
        self.step = self.scheme(_make_paramfunc(vector_field, size, dims, f_type, "F"))

    def _stage(
        self, state: ParamVecFunction, time_shift: Callable[[Any], Any] | None
    ) -> dict:
        """Substitutions of a Runge-Kutta stage at ``(t + time_shift(dt), state)``.

        Args:
            state: The stage's state, a ParamVecFunction of ``(t?, x, mu)``.
            time_shift: The stage's time offset from ``t`` as a function of
                ``dt`` (None: ``dt``).

        Returns:
            The ``<<`` substitutions, ``t`` included when time-dependent.
        """
        subs = {self.state_var: state}
        if self.time_dependent:
            t = arg(state, "t")
            subs["t"] = t + self._dt(t, time_shift)
        return subs

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """The step ``x_n -> x_{n+1}`` as a ParamVecFunction of ``(t?, x, mu)``.

        Args:
            f: ParamVecFunction, the vector field.

        Returns:
            The step as a ParamVecFunction.

        Raises:
            NotImplementedError: Always; a subclass writes its scheme.
        """
        raise NotImplementedError


class ExplicitEulerFlow(_OneStepFlow):
    """Explicit Euler flow: x_{n+1} = x_n + dt * F(x_n, cond).

    Args:
        dim: Dimension of the state x.
        vector_field: Network mapping [x, cond] -> x (same dim as x).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build the explicit-Euler step ``x -> x + dt * F(x, mu)``.

        Args:
            f: ParamVecFunction, the vector field.

        Returns:
            A ParamVecFunction of (t?, x, mu) computing x_new.
        """
        return arg(f, self.state_var) + f * self._dt(f)


class ImplicitEulerFlow(_OneStepFlow):
    """Implicit (backward) Euler flow: x_{n+1} = x_n + dt * F(t_{n+1}, x_{n+1}, cond).

    ``x_{n+1}`` is found by a fixed number of Newton iterations from ``x_n``.

    Args:
        dim: Dimension of the state x.
        vector_field: Network mapping [x, cond] -> x (same dim as x).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        newton_iter: Number of Newton iterations solving for x_{n+1} at
            each step (fixed, via ``scimba.lax.fori_loop``).
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    def __init__(
        self,
        dim: int,
        vector_field: FlowTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
        newton_iter: int = 10,
        state_var: str = "u",
    ):
        self.newton_iter = newton_iter
        super().__init__(dim, vector_field, dt, time_dependent, params_dim, state_var)

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build the implicit-Euler step: the root of ``x - dt F(x, mu) = x_old``.

        Args:
            f: ParamVecFunction, the vector field.

        Returns:
            A ParamVecFunction of (t?, x, mu) computing x_new.
        """
        f = self._at_new_time(f)
        g = arg(f, self.state_var) - f * self._dt(f)
        x_old = arg(g, self.state_var)
        return g.inverse(x_old, wrt=self.state_var, x0=x_old, n_iter=self.newton_iter)


class ImexEulerFlow(_Flow):
    """IMEX Euler: ``u_{n+1} = u_n + dt F_i(t_{n+1}, u_{n+1}) + dt F_e(t_n, u_n)``.

    The stiff ``F_impl`` is solved by Newton at the new state, ``F_expl`` is
    a forward step at the old one.

    Args:
        dim: Dimension of the state u.
        implicit_field: Network mapping [u, cond] -> the stiff rate, size dim.
        explicit_field: Network mapping [u, cond] -> the other rate, size dim.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        newton_iter: Number of Newton iterations solving the implicit part.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    def __init__(
        self,
        dim: int,
        implicit_field: FlowTerm,
        explicit_field: FlowTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
        newton_iter: int = 10,
        state_var: str = "u",
    ):
        self.dim = dim
        self.dt = dt
        self.time_dependent = time_dependent
        self.params_dim = params_dim
        self.newton_iter = newton_iter
        self.state_var = state_var
        self.Fi = implicit_field
        self.Fe = explicit_field

        f_type = ("t_" if time_dependent else "") + f"{state_var}_mu"
        dims = {"t": 1 if time_dependent else 0, state_var: dim, "mu": params_dim}
        fi = _make_paramfunc(implicit_field, dim, dims, f_type, "Fi")
        fe = _make_paramfunc(explicit_field, dim, dims, f_type, "Fe")
        self.step = self.scheme(fi, fe)

    def scheme(self, fi: ParamVecFunction, fe: ParamVecFunction) -> ParamVecFunction:
        """Build the IMEX step: the root of ``u - dt F_impl(u) = u_old + dt F_expl``.

        Args:
            fi: ParamVecFunction, the implicit (stiff) vector field.
            fe: ParamVecFunction, the explicit vector field.

        Returns:
            A ParamVecFunction of (t?, u, mu) computing u_new.
        """
        fi = self._at_new_time(fi)
        g = arg(fi, self.state_var) - fi * self._dt(fi)
        rhs = arg(fi, self.state_var) + fe * self._dt(fe)
        return g.inverse(rhs, wrt=self.state_var, x0=rhs, n_iter=self.newton_iter)


def exponential_phi(s: NDARRAY_TYPE) -> NDARRAY_TYPE:
    """``phi(s) = (e^s - 1) / s``, extended by continuity to ``1`` at ``s = 0``.

    Args:
        s: ``-nu * dt``, any shape.

    Returns:
        Same shape as ``s``.
    """
    safe = scimba.xp.where(scimba.xp.abs(s) > 1e-12, s, 1.0)
    return scimba.xp.where(scimba.xp.abs(s) > 1e-12, scimba.xp.expm1(safe) / safe, 1.0)


def exponential_euler_step(
    u: NDARRAY_TYPE, a: NDARRAY_TYPE, nu: NDARRAY_TYPE, dt: float
) -> NDARRAY_TYPE:
    """Exact update of ``du/dt = a - nu u`` with ``a``, ``nu`` frozen, elementwise.

    Args:
        u: The state, any shape.
        a: The forcing term, same shape as ``u``.
        nu: The decay rate, same shape as ``u``.
        dt: The time step.

    Returns:
        ``u e^{-nu dt} + a dt phi(-nu dt)``, same shape as ``u``.
    """
    s = -nu * dt
    return u * scimba.xp.exp(s) + a * dt * exponential_phi(s)


def noise_increment(
    xi: NDARRAY_TYPE,
    sigma: NDARRAY_TYPE,
    dt: float,
    rate: NDARRAY_TYPE | None = None,
) -> NDARRAY_TYPE:
    """The noise part of a Lie-split SDE step ``dz = a dt + sigma dW``.

    ``rate=None``: Euler-Maruyama, ``sigma sqrt(dt) xi``. With ``rate = nu``
    (the relaxation of an Ornstein-Uhlenbeck drift ``-nu (z - u)``, the drift
    then stepped by ``ExponentialEulerFlow``): the exact variance over the
    step, ``sigma^2 (1 - e^{-2 nu dt}) / (2 nu) = sigma^2 dt phi(-2 nu dt)``,
    so drift and noise together are the transition density at any ``nu dt``.
    The noise is an INPUT (drawn by the caller): the step stays
    differentiable by reparametrisation.

    Args:
        xi: standard normal draws, ``(m,)``.
        sigma: the diffusion, a scalar, ``(m,)`` or ``(m, m)``.
        dt: the time step.
        rate: ``nu``, broadcast to ``xi``; None for Euler-Maruyama.

    Returns:
        ``(m,)``.
    """
    if rate is None:
        spread = scimba.xp.full(xi.shape, scimba.xp.sqrt(dt))
    else:
        nu = scimba.xp.reshape(scimba.xp.asarray(rate, float), (-1,))
        nu = scimba.xp.broadcast_to(nu, xi.shape)
        spread = scimba.xp.sqrt(dt * exponential_phi(-2.0 * nu * dt))
    sigma = scimba.xp.asarray(sigma, float)
    return (sigma @ (spread * xi)) if sigma.ndim == 2 else sigma * spread * xi


class _FrozenCoefficientsFlow(_OneStepFlow):
    """A one-step flow whose affine coefficients are read at ``t + offset dt``."""

    def __init__(
        self,
        dim: int,
        vector_field: FlowTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
        time_offset: float = 0.5,
        state_var: str = "u",
    ):
        self.time_offset = float(time_offset)
        super().__init__(dim, vector_field, dt, time_dependent, params_dim, state_var)

    def _exact_affine_update(
        self, u: ParamVecFunction, f: ParamVecFunction
    ) -> ParamVecFunction:
        """``u e^{-nu dt} + a dt phi(-nu dt)``, ``(a, nu)`` f's first two blocks."""
        if self.time_dependent and self.time_offset != 0.0:
            t = arg(f, "t")
            offset = lambda dt, _o=self.time_offset: _o * dt  # noqa: E731
            f = f << {"t": t + self._dt(t, offset)}
        a, nu = f[: self.dim], f[self.dim : 2 * self.dim]
        s = nu * self._dt(nu, lambda dt: -dt)
        decay = s.compose_with_fx(scimba.xp.exp, inverse=True)
        phi = s.compose_with_fx(exponential_phi, inverse=True)
        return u * decay + (a * self._dt(a)) * phi


class ExponentialEulerFlow(_FrozenCoefficientsFlow):
    """Exponential Euler, exact for ``du/dt = a - nu u`` with ``a``, ``nu`` frozen.

    ``vector_field`` returns ``[a, nu]`` (size ``2 * dim``), read once at
    ``t + time_offset * dt``: no Newton, stable for ``nu >= 0``.

    Args:
        dim: Dimension of the state u.
        vector_field: Network mapping ``[u, cond] -> [a, nu]``, size ``2 * dim``.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        time_offset: ``a``, ``nu`` are read at ``t + time_offset * dt``
            (``0.5``: second order for smooth coefficients).
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    field_size = 2

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build the exponential-Euler step.

        Args:
            f: ParamVecFunction, ``[a, nu]`` concatenated.

        Returns:
            A ParamVecFunction of (t?, u, mu) computing u_new.
        """
        return self._exact_affine_update(arg(f, self.state_var), f)


class ImexExponentialFlow(_FrozenCoefficientsFlow):
    """Lie splitting: explicit Euler on ``g``, then the exact affine step.

    ``vector_field`` returns ``[a, nu, g]`` (size ``3 * dim``); ``g`` is read
    at ``(t, u_n)``, ``a``, ``nu`` at ``(t + time_offset dt, u_n)``.

    Args:
        dim: Dimension of the state u.
        vector_field: Network mapping ``[u, cond] -> [a, nu, g]``, size ``3 * dim``.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        time_offset: ``a``, ``nu`` are read at ``t + time_offset * dt``.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    field_size = 3

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build the IMEX step.

        Args:
            f: ParamVecFunction, ``[a, nu, g]`` concatenated.

        Returns:
            A ParamVecFunction of (t?, u, mu) computing u_new.
        """
        g = f[2 * self.dim :]
        u_star = arg(f, self.state_var) + g * self._dt(g)
        return self._exact_affine_update(u_star, f)


class Rk2Flow(_OneStepFlow):
    """Midpoint (RK2) flow: x_{n+1} = x_n + dt * k2.

        k1 = F(t, x, cond)
        k2 = F(t + dt/2, x + dt/2 * k1, cond)

    Args:
        dim: Dimension of the state x.
        vector_field: Network mapping [x, cond] -> x.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build the midpoint (RK2) step x -> x + dt * k2.

        Args:
            f: ParamVecFunction, the vector field.

        Returns:
            A ParamVecFunction of (t?, x, mu) computing x_new.
        """
        x = arg(f, self.state_var)
        k2 = f << self._stage(x + f * self._dt(f, _half), _half)
        return x + k2 * self._dt(k2)


class Rk4Flow(_OneStepFlow):
    """Classic RK4 flow: x_{n+1} = x_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4).

        k1 = F(t,        x,                cond)
        k2 = F(t + dt/2, x + dt/2 * k1, cond)
        k3 = F(t + dt/2, x + dt/2 * k2, cond)
        k4 = F(t + dt,   x + dt * k3,   cond)

    Args:
        dim: Dimension of the state x.
        vector_field: Network mapping [x, cond] -> x.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in ``self.step``'s f_type.
    """

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build the classic RK4 step ``x -> x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)``.

        Args:
            f: ParamVecFunction, the vector field.

        Returns:
            A ParamVecFunction of (t?, x, mu) computing x_new.
        """
        x = arg(f, self.state_var)
        k1 = f
        k2 = f << self._stage(x + k1 * self._dt(k1, _half), _half)
        k3 = f << self._stage(x + k2 * self._dt(k2, _half), _half)
        k4 = f << self._stage(x + k3 * self._dt(k3), None)
        k = k1 + 2 * k2 + 2 * k3 + k4
        return x + k * self._dt(k, lambda dt: dt / 6)


def bootstrap_multistep_window(
    starter: ScimbaPytree,
    x0: NDARRAY_TYPE,
    mu: NDARRAY_TYPE,
    k: int,
    t0: NDARRAY_TYPE | None = None,
) -> tuple[NDARRAY_TYPE, ...]:
    """Build the initial window of a k-step method by k-1 steps of a one-step flow.

    Args:
        starter: A one-step flow (exposes a ``.step`` ParamVecFunction of
            (t?, x, mu) and ``.dt``, e.g. ``Rk4Flow``) used to advance x0
            by k-1 steps.
        x0: Initial physical state, shape (dim,).
        mu: Parameter vector, shape (params_dim,).
        k: Number of steps of the target multistep method (2 for AB2, 3 for
            AB3).
        t0: Initial time, shape (1,). Required if `starter` is
            time-dependent.

    Returns:
        The initial window (x_{k-1}, ..., x_0), most recent first, k
        arrays of shape (dim,).
    """
    states = [x0]
    x, t = x0, t0
    for _ in range(k - 1):
        if t0 is not None:
            x = starter.step(starter, t, x, mu)
            t = t + starter.dt
        else:
            x = starter.step(starter, x, mu)
        states.append(x)
    return tuple(states[::-1])


class _AdamsBashforthFlow(_OneStepFlow):
    """Explicit Adams-Bashforth flow, ``coeffs`` most recent first.

    ``self.step`` of ``(t?, un, unm1, ..., mu)`` returns ``un_next``; use with
    ``MultistepFlowsApproxSpace``.
    """

    coeffs = ()

    def __init__(
        self,
        dim: int,
        vector_field: FlowTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
    ):
        super().__init__(dim, vector_field, dt, time_dependent, params_dim, "x")

    def scheme(self, f: ParamVecFunction) -> ParamVecFunction:
        """Build ``un_next = un + dt * sum_i coeffs[i] * F(u_{n-i}, t_n - i*dt)``.

        Args:
            f: ParamVecFunction, the vector field (state size `self.dim`).

        Returns:
            A ParamVecFunction of (t?, un, unm1, ..., mu) computing un_next.
        """
        window_vars = ["un"] + [f"unm{i}" for i in range(1, len(self.coeffs))]
        f_type = ("t_" if self.time_dependent else "") + "_".join(window_vars) + "_mu"
        dims = {"t": 1 if self.time_dependent else 0, "mu": self.params_dim}
        dims.update({var: self.dim for var in window_vars})

        # Never called: only carries the window signature for arg().
        ref = ParamVecFunction(self.dim, dims, lambda *_: None, f_type)
        windows = [arg(ref, var) for var in window_vars]
        mu = arg(ref, "mu")
        fs = []
        for i, window in enumerate(windows):
            if self.time_dependent:
                t = arg(ref, "t")
                t = t - self._dt(t, lambda dt, _i=i: _i * dt)
                fs.append(f.pullback(t=t, x=window, mu=mu))
            else:
                fs.append(f.pullback(x=window, mu=mu))
        total = sum(c * fi for c, fi in zip(self.coeffs, fs))
        return windows[0] + total * self._dt(total)


class AdamsBashforth2Flow(_AdamsBashforthFlow):
    """Explicit 2-step Adams-Bashforth (AB2) flow.

    ``x_{n+1} = x_n + dt/2 (3 F(x_n) - F(x_{n-1}))``, ``self.step`` of
    ``(t?, un, unm1, mu)``.

    Args:
        dim: Physical state dimension.
        vector_field: Network mapping [x, cond] -> F(x, cond), same dim as x.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
    """

    coeffs = (1.5, -0.5)


class AdamsBashforth3Flow(_AdamsBashforthFlow):
    """Explicit 3-step Adams-Bashforth (AB3) flow.

    ``x_{n+1} = x_n + dt/12 (23 F(x_n) - 16 F(x_{n-1}) + 5 F(x_{n-2}))``,
    ``self.step`` of ``(t?, un, unm1, unm2, mu)``.

    Args:
        dim: Physical state dimension.
        vector_field: Network mapping [x, cond] -> F(x, cond), same dim as x.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
    """

    coeffs = (23.0 / 12.0, -16.0 / 12.0, 5.0 / 12.0)
