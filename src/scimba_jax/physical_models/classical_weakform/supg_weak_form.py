r"""SUPG-stabilised advection-diffusion-reaction, with a pluggable ``tau`` model.

``-div(A grad u) + b . grad u + c u = f`` tested by ``v`` plus the
streamline-upwind Petrov-Galerkin term, cell by cell::

    a(u, v) + sum_K int_K tau_K (b . grad u + c u - f) (b . grad v) = l(v).

The diffusion is left out of the strong residual: it is exact for P1, and for
Q1 on rectangles with a constant isotropic ``A`` (``Delta u_h = 0`` in each
cell), the elements this form is meant for.

``tau_K`` is a model of the cell size ``h_K = |K|^(1/d)``, the velocity
``b(x)`` and the diffusion ``eps = tr(A(x)) / d``:

* :class:`ClassicalSUPGTau`, ``tau = h / (2 |b|) (coth Pe - 1 / Pe)``,
  ``Pe = |b| h / (2 eps)``, the optimal value of 1D linear elements;
* :class:`LearnedSUPGTau`, ``tau = h / (2 |b|) xi_theta(features)`` with
  ``xi_theta = softplus(N_theta)`` a network of the local features (by
  default ``log Pe`` and the direction ``|b_i| / |b|``). Its network is the
  only trainable part; :meth:`LearnedSUPGTau.feature_space` exposes it as an
  approximation space over the features, so that a ``Projector`` fits it to a
  target offline.

* :class:`FreeSUPGTau`, ``tau = h / (2 |b|) softplus(z_K)`` with one free
  value per cell (or one for the whole mesh): the oracle of a ``tau(x)``
  closure, fitted to fine solutions through the solve.

A ``tau`` model may also read the discrete solution (nonlinear SUPG):
:class:`NonlinearSUPGTau` adds to a :class:`LearnedSUPGTau` a bounded
correction ``N_phi(features, |grad u| h / U, cos(grad u, b), h |r| / (|b| U))``
written as ``ParamFunction`` expressions of the trial expansion ``u`` and of
the strong residual ``r = b . grad u + c u - f``. The whole SUPG term then
sits in the bilinear form, ``tau(u) r(u) (b . grad v)``, the scheme is
nonlinear and the FEM solve is a Newton (its Jacobian holds the ``dtau/du``
terms, by autodiff of the residual).

The cell size is read from the cell being assembled
(:func:`~scimba_jax.physical_models.abstract_weak_form.current_cell_context`).
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import current_cell_context
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

#: Below this Peclet number ``coth Pe - 1 / Pe`` is replaced by its Taylor
#: expansion ``Pe / 3 - Pe^3 / 45`` (the difference cancels in floating point).
_SMALL_PECLET = 1e-2
#: Added to ``|b|^2`` so that a vanishing velocity gives a finite ``tau``.
_TINY_SPEED2 = 1e-30


def optimal_xi(peclet: Any) -> Any:
    """``coth Pe - 1 / Pe``, safe (value and gradient) down to ``Pe = 0``.

    Args:
        peclet: The cell Peclet number(s), ``>= 0``.

    Returns:
        ``xi(Pe)``, in ``[0, 1)``, same shape.
    """
    xp = scimba.xp
    small = peclet < _SMALL_PECLET
    # the double `where`: the discarded branch must not see Pe = 0 (nan grad)
    safe = xp.where(small, 1.0, peclet)
    exact = 1.0 / xp.tanh(safe) - 1.0 / safe
    series = peclet / 3.0 - peclet**3 / 45.0
    return xp.where(small, series, exact)


def cell_peclet(h: Any, b: Any, eps: Any) -> tuple[Any, Any]:
    """``(|b|, Pe)`` with ``Pe = |b| h / (2 eps)``.

    Args:
        h: The cell size.
        b: The velocity at the point, ``(dim,)``.
        eps: The (scalar) diffusion.

    Returns:
        The speed (never exactly zero) and the cell Peclet number.
    """
    speed = scimba.xp.sqrt(scimba.xp.sum(b * b) + _TINY_SPEED2)
    return speed, speed * h / (2.0 * eps)


def supg_features(h: Any, b: Any, eps: Any) -> Any:
    """The default inputs of a learned ``xi``: ``(log Pe, |b_1| / |b|, ...)``.

    ``log Pe`` because the Peclet number of a family spans decades; the
    direction relative to the mesh axes (in absolute value, a reflection of
    the flow leaves a Cartesian mesh unchanged) because the optimal ``tau`` of
    a multi-dimensional element depends on it, which the 1D formula ignores.

    Args:
        h: The cell size.
        b: The velocity, ``(dim,)``.
        eps: The diffusion.

    Returns:
        ``(1 + dim,)``.
    """
    speed, peclet = cell_peclet(h, b, eps)
    return scimba.xp.concatenate(
        [scimba.xp.log(peclet)[None], scimba.xp.abs(b) / speed]
    )


def supg_features_square_cells(h: Any, b: Any, eps: Any) -> Any:
    """:func:`supg_features`, the direction sorted: ``(log Pe, sorted |b_i| / |b|)``.

    On a mesh whose cells are left unchanged by a permutation of the axes
    (squares, cubes), the optimal ``tau`` of a flow and of the flow with its
    components permuted are the same: sorting the direction makes the
    features say so, and a family needs no samples of both.

    Args:
        h: The cell size.
        b: The velocity, ``(dim,)``.
        eps: The diffusion.

    Returns:
        ``(1 + dim,)``.
    """
    speed, peclet = cell_peclet(h, b, eps)
    direction = scimba.xp.sort(scimba.xp.abs(b) / speed)
    return scimba.xp.concatenate([scimba.xp.log(peclet)[None], direction])


def softplus(z: Any) -> Any:
    """``log(1 + e^z)``, the positive map of a learned ``xi`` (stable form).

    Args:
        z: The network's output.

    Returns:
        ``softplus(z) > 0``.
    """
    xp = scimba.xp
    return xp.maximum(z, 0.0) + xp.log1p(xp.exp(-xp.abs(z)))


def inverse_softplus(xi: Any) -> Any:
    """``z`` with ``softplus(z) = xi`` (the initial value of a free ``z``).

    Args:
        xi: Positive values.

    Returns:
        ``log(e^xi - 1)``, same shape.
    """
    xp = scimba.xp
    return xp.log(xp.expm1(xp.asarray(xi, dtype=float)))


def _current_cell_size(caller: str) -> Any:
    """``h_K = |K|^(1/d)`` of the cell being assembled.

    Args:
        caller: Who asks, for the error message.

    Returns:
        A scalar.

    Raises:
        RuntimeError: Outside an assembly that knows its cell.
    """
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        _cell_size,
    )

    context = current_cell_context()
    if context is None or context.mesh is None:
        raise RuntimeError(
            f"{caller} reads the size of the cell being assembled: it is only "
            "defined in a volume assembly"
        )
    return _cell_size(context.mesh, context.cell_idx)


def _xi_post_processing(z: Any, *args: Any) -> Any:
    """The post-processing of :meth:`LearnedSUPGTau.feature_space` (``softplus``)."""
    return softplus(z)


class ClassicalSUPGTau(ScimbaPytree):
    """``tau = h / (2 |b|) (coth Pe - 1 / Pe)``, ``Pe = |b| h / (2 eps)``.

    No data: every instance is equal (it sits in an ``aux_data``).
    """

    def __call__(self, h: Any, b: Any, eps: Any) -> Any:
        """``tau`` at one point.

        Args:
            h: The cell size.
            b: The velocity, ``(dim,)``.
            eps: The diffusion.

        Returns:
            A scalar.
        """
        speed, peclet = cell_peclet(h, b, eps)
        return h / (2.0 * speed) * optimal_xi(peclet)

    def __eq__(self, other: object) -> bool:  # noqa: D105
        return type(other) is type(self)

    def __hash__(self) -> int:  # noqa: D105
        return hash(type(self))


class LearnedSUPGTau(ScimbaPytree):
    """``tau = h / (2 |b|) softplus(N_theta(features(h, b, eps)))``.

    The scaling ``h / (2 |b|)`` is kept from the classical formula, so the
    network learns the dimensionless ``xi``, whose 1D optimum
    ``coth Pe - 1 / Pe`` is a smooth function of ``log Pe`` in ``[0, 1)``.

    Args:
        network: ``(n_features,) -> (1,)``, the only trainable part (its own
            ``trainable`` declarations).
        features: ``(h, b, eps) -> (n_features,)``, a module-level function
            (it is a static field, compared by identity);
            :func:`supg_features` by default.
    """

    def __init__(self, network: Any, features: Callable = supg_features):
        self.network = network
        self.features = features

    def xi(self, features: Any) -> Any:
        """The dimensionless coefficient at given features.

        Args:
            features: ``(n_features,)``.

        Returns:
            A positive scalar.
        """
        return softplus(self.network(features)[0])

    def __call__(self, h: Any, b: Any, eps: Any) -> Any:
        """``tau`` at one point.

        Args:
            h: The cell size.
            b: The velocity, ``(dim,)``.
            eps: The diffusion.

        Returns:
            A scalar.
        """
        speed, _ = cell_peclet(h, b, eps)
        return h / (2.0 * speed) * self.xi(self.features(h, b, eps))

    def feature_space(self, n_features: int) -> Any:
        """The network as an approximation space over the features.

        Its output is ``xi`` (the positive map is the post-processing), so a
        ``Projector`` on a data residual fits ``xi_theta`` to target values,
        and :meth:`with_network` puts the fitted network back.

        Args:
            n_features: Length of the feature vector.

        Returns:
            An ``ApproximationSpace`` with ``model_type="x"``,
            ``dims={"x": n_features}``.
        """
        from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
            ApproximationSpace,
        )

        return ApproximationSpace(
            dims={"x": n_features},
            list_models=[(self.network, "scalar", 1)],
            model_type="x",
            post_processing=_xi_post_processing,
        )

    def with_network(self, network: Any) -> "LearnedSUPGTau":
        """The same model with another network (e.g. a fitted one).

        Args:
            network: The network.

        Returns:
            A new :class:`LearnedSUPGTau`.
        """
        return LearnedSUPGTau(network, self.features)


class FreeSUPGTau(ScimbaPytree):
    """``tau_K = h / (2 |b|) softplus(z_K)``, ``z`` free (one per cell, or one).

    The oracle of a ``tau(x)`` closure on a given mesh: fitted through the
    solve to a fine solution of ONE problem, it is the best any closure that
    only sets a value of ``tau`` per cell can do there. ``z`` is a trainable
    field; a scalar ``z`` is one ``xi`` for the whole mesh.

    Args:
        z: ``()`` or ``(n_cells,)``, the pre-softplus values.
    """

    z = trainable(True)

    def __init__(self, z: Any):
        self.z = scimba.xp.asarray(z, dtype=float)

    @classmethod
    def from_xi(cls, xi: Any, n_cells: int | None = None) -> "FreeSUPGTau":
        """Start from given values of ``xi`` (e.g. ``coth Pe - 1 / Pe``).

        Args:
            xi: A positive scalar, or ``(n_cells,)``.
            n_cells: Broadcast a scalar ``xi`` to one value per cell.

        Returns:
            The model.
        """
        z = inverse_softplus(xi)
        if n_cells is not None:
            z = z * scimba.xp.ones(n_cells)
        return cls(z)

    def xi(self) -> Any:
        """``xi`` of the cell being assembled.

        Returns:
            A positive scalar.

        Raises:
            RuntimeError: Per-cell values read outside a volume assembly.
        """
        if self.z.ndim == 0:
            return softplus(self.z)
        context = current_cell_context()
        if context is None:
            raise RuntimeError("a per-cell tau is only defined in a volume assembly")
        return softplus(self.z[context.cell_idx])

    def __call__(self, h: Any, b: Any, eps: Any) -> Any:
        """``tau`` at one point.

        Args:
            h: The cell size.
            b: The velocity, ``(dim,)``.
            eps: The diffusion.

        Returns:
            A scalar.
        """
        speed, _ = cell_peclet(h, b, eps)
        return h / (2.0 * speed) * self.xi()


class CellSizeField(ScimbaPytree):
    """``x -> h_K = |K|^(1/d)``, the size of the cell being assembled.

    A static field of a weak form (``get_fields`` wraps it), so that a form
    can write ``h`` in its ``ParamFunction`` expressions. No data: every
    instance is equal.
    """

    def __call__(self, x: Any) -> Any:
        """``h_K`` at ``x``, in the current cell.

        Args:
            x: The physical point, ``(dim,)``.

        Returns:
            A scalar.
        """
        return _current_cell_size("CellSizeField")

    def value_shape(self) -> tuple[int, ...]:
        """A scalar, known without a cell (``get_fields`` asks).

        Returns:
            ``()``.
        """
        return ()

    def __eq__(self, other: object) -> bool:  # noqa: D105
        return type(other) is type(self)

    def __hash__(self) -> int:  # noqa: D105
        return hash(type(self))


#: The solution features of :class:`NonlinearSUPGTau`, in this order.
SOLUTION_FEATURES = ("|grad u| h / U", "cos(grad u, b)", "h |r| / (|b| U)")
#: Added under square roots of squared norms (finite value and gradient at 0).
_TINY_NORM2 = 1e-30


def _norm_of_square(square: Any) -> Any:
    """``sqrt(square + tiny)``: a norm from its square, smooth at 0."""
    return scimba.xp.sqrt(square + _TINY_NORM2)


def _speed(b: Any) -> Any:
    """``|b|``, smooth at 0 (a field of size 1 is a scalar function in 1D)."""
    return _norm_of_square(scimba.xp.sum(b * b))


def _pointwise(fn: Callable, *functions: Any) -> ParamScalarFunction:
    """The scalar ``ParamFunction`` ``x -> fn(f_1(x), ..., f_k(x))``.

    Args:
        fn: Applied to the values, pointwise.
        *functions: ``ParamFunction`` operands sharing a signature.

    Returns:
        A :class:`ParamScalarFunction` with the first operand's signature.
    """
    first = functions[0]
    return ParamScalarFunction(
        first.dims,
        lambda *args: fn(*(f(*args) for f in functions)),
        f_type=first.f_type,
    )


def solution_features(
    u: ParamScalarFunction,
    residual: ParamScalarFunction,
    b: Any,
    h: ParamScalarFunction,
    u_scale: float,
) -> ParamVecFunction:
    """The dimensionless solution features of a nonlinear ``tau``, as expressions.

    ``|grad u| h / U`` (the jump of ``u`` across a cell against the problem
    scale ``U``), ``cos(grad u, b)`` (``+1`` along the flow, ``-1`` in an
    outflow layer where ``u`` drops against it, ``0`` across a crosswind
    layer) and ``h |r| / (|b| U)`` with ``r = b . grad u + c u - f`` (the
    local strong residual, the SOLD-type shock indicator). Everything is a
    ``ParamFunction`` of the trial expansion ``u``: the assembly evaluates it
    at the quadrature points.

    Args:
        u: The trial expansion.
        residual: The strong residual ``r(u)``.
        b: The velocity, a ``ParamFieldFunction``.
        h: The cell size, a ``ParamScalarFunction``.
        u_scale: ``U``, a scale of the solution of the family.

    Returns:
        A ``ParamVecFunction`` of size 3 (:data:`SOLUTION_FEATURES`).
    """
    grad_u = u.gradient("x")
    gradient_norm = _pointwise(_norm_of_square, grad_u.dot(grad_u))
    speed = _pointwise(_speed, b)
    jump = gradient_norm * h / u_scale
    alignment = grad_u.dot(b) / (gradient_norm * speed)
    indicator = _pointwise(scimba.xp.abs, residual) * h / (speed * u_scale)
    return ParamVecFunction.cat([jump, alignment, indicator])


class NonlinearSUPGTau(ScimbaPytree):
    """``tau = h / (2 |b|) softplus(N_theta(f) + c tanh(N_phi(f, s(u)) / c))``.

    ``N_theta`` is the network of a :class:`LearnedSUPGTau` on its features
    ``f(h, b, eps)``; ``N_phi`` a correction network that also reads the
    solution features ``s(u)`` (:func:`solution_features`), bounded by ``c``
    in the pre-softplus variable (``xi`` changes by at most a factor of about
    ``e^c``). With a zero output layer (:meth:`from_linear`) the correction is
    exactly zero: ``tau`` is then bitwise the linear one, whatever ``u``.

    Args:
        base: The :class:`LearnedSUPGTau` (its network trains too).
        correction: ``(n_features + 3,) -> (1,)``.
        u_scale: ``U``, a scale of the solution of the family (a constant).
        cap: ``c``, the bound of the correction.
    """

    #: Read by :class:`SUPGEllipticWeakForm`: this ``tau`` depends on ``u``.
    depends_on_solution = True

    def __init__(
        self, base: Any, correction: Any, u_scale: float = 1.0, cap: float = 2.0
    ):
        self.base = base
        self.correction = correction
        self.u_scale = float(u_scale)
        self.cap = float(cap)

    @classmethod
    def from_linear(
        cls,
        base: Any,
        n_features: int,
        hidden_sizes: tuple[int, ...] = (16, 16),
        key: Any = None,
        u_scale: float = 1.0,
        cap: float = 2.0,
    ) -> "NonlinearSUPGTau":
        """A correction MLP with a zero output layer: starts at ``base`` exactly.

        Args:
            base: The :class:`LearnedSUPGTau` (e.g. fitted offline).
            n_features: Length of ``base``'s feature vector.
            hidden_sizes: The correction's hidden layers.
            key: Its random generator state.
            u_scale: ``U``.
            cap: ``c``.

        Returns:
            The model.
        """
        import copy

        from scimba_jax.nonlinear_approximation.networks.mlp import MLP

        key = scimba.random.key(0) if key is None else key
        net = MLP(
            n_features + len(SOLUTION_FEATURES),
            1,
            hidden_sizes=list(hidden_sizes),
            key=key,
        )
        last = copy.copy(net.layers[-1])
        last.weight = scimba.xp.zeros_like(last.weight)
        last.bias = scimba.xp.zeros_like(last.bias)
        net.layers = (*net.layers[:-1], last)
        return cls(base, net, u_scale, cap)

    def pre_softplus(self, features: Any, solution: Any) -> Any:
        """``N_theta(f) + c tanh(N_phi(f, s) / c)``.

        Args:
            features: ``f``, ``(n_features,)``.
            solution: ``s``, ``(3,)``.

        Returns:
            A scalar.
        """
        inputs = scimba.xp.concatenate([features, solution])
        shift = self.cap * scimba.xp.tanh(self.correction(inputs)[0] / self.cap)
        return self.base.network(features)[0] + shift

    def tau_at(self, h: Any, b: Any, eps: Any, solution: Any) -> Any:
        """``tau`` at one point, from the values.

        Args:
            h: The cell size.
            b: The velocity, ``(dim,)``.
            eps: The diffusion.
            solution: The solution features there, ``(3,)``.

        Returns:
            A scalar.
        """
        speed, _ = cell_peclet(h, b, eps)
        features = self.base.features(h, b, eps)
        return h / (2.0 * speed) * softplus(self.pre_softplus(features, solution))

    def expression(
        self,
        u: ParamScalarFunction,
        residual: ParamScalarFunction,
        fields: dict,
        dim: int,
    ) -> ParamScalarFunction:
        """``tau(u)`` as a ``ParamFunction`` of the trial expansion.

        The network is applied pointwise to the features, themselves
        expressions of ``u`` (:func:`solution_features`) and of the form's
        fields; the assembly discretises everything at the quadrature points.

        Args:
            u: The trial expansion.
            residual: The strong residual ``r(u)``.
            fields: The form's fields (``A``, ``b``, ``cell_size``).
            dim: The spatial dimension.

        Returns:
            A :class:`ParamScalarFunction`.
        """
        h, b, diffusion = fields["cell_size"], fields["b"], fields["A"]
        solution = solution_features(u, residual, b, h, self.u_scale)

        def tau(*args):
            eps = scimba.xp.trace(diffusion(*args)) / dim
            return self.tau_at(h(*args), b(*args), eps, solution(*args))

        return ParamScalarFunction(u.dims, tau, f_type=u.f_type)


class SUPGTauField(ScimbaPytree):
    """``x -> tau_K(x)``: a ``tau`` model read in the cell being assembled.

    A static field of the weak form (``get_fields`` wraps it): the cell size
    comes from :func:`current_cell_context`, the velocity and the diffusion
    from the form's own coefficients.

    Args:
        model: ``(h, b, eps) -> tau``.
        A: The diffusion, ``x -> (dim, dim)``.
        b: The velocity, ``x -> (dim,)``.
    """

    def __init__(self, model: Any, A: Callable, b: Callable):  # noqa: N803
        self.model = model
        self.A = A
        self.b = b

    def __call__(self, x: Any) -> Any:
        """``tau`` at ``x``, in the current cell.

        Args:
            x: The physical point, ``(dim,)``.

        Returns:
            A scalar (outside an assembly that knows its cell, a
            ``RuntimeError``).
        """
        dim = x.shape[-1]
        h = _current_cell_size("the SUPG tau")
        eps = scimba.xp.trace(self.A(x)) / dim
        return self.model(h, self.b(x), eps)

    def value_shape(self) -> tuple[int, ...]:
        """A scalar, known without a cell (``get_fields`` asks).

        Returns:
            ``()``.
        """
        return ()


class SUPGEllipticWeakForm(EllipticWeakForm):
    """:class:`EllipticWeakForm` plus ``tau (b.grad u + c u - f) b.grad v`` (SUPG).

    Args:
        dim: Spatial dimension.
        A: Diffusion, ``x -> (dim, dim)`` (its trace gives ``eps``).
        b: Velocity, ``x -> (dim,)``.
        c: Reaction, ``x -> scalar``, or ``None``.
        f: Source, ``x -> scalar``, or ``None``.
        tau: ``(h, b, eps) -> tau``; :class:`ClassicalSUPGTau` by default.
            A model declaring ``depends_on_solution`` (:class:`NonlinearSUPGTau`)
            is a function of ``u``: the form is then nonlinear, its whole SUPG
            term in the bilinear form.
    """

    def __init__(
        self,
        dim: int,
        A: Callable,  # noqa: N803
        b: Callable,
        c: Callable | None = None,
        f: Callable | None = None,
        tau: Any = None,
    ):
        super().__init__(dim=dim, A=A, b=b, c=c, f=f)
        tau = tau if tau is not None else ClassicalSUPGTau()
        if getattr(tau, "depends_on_solution", False):
            # read in the bilinear form, with u: not a field of x
            self.tau_model = tau
            self.cell_size = CellSizeField()
        else:
            self.tau = SUPGTauField(tau, A, b)

    @property
    def nonlinear(self) -> bool:
        """Whether ``tau`` depends on the solution."""
        return hasattr(self, "tau_model")

    def bilinear_form(
        self, u: ParamScalarFunction, v: ParamScalarFunction
    ) -> ParamScalarFunction:
        """Galerkin terms plus ``tau (b.grad u + c u) (b.grad v)``.

        Args:
            u: The trial field.
            v: The test field.

        Returns:
            The bilinear form evaluated at ``u`` and ``v``.
        """
        fields = self.get_fields()
        streamline_v = v.gradient("x").dot(fields["b"])
        residual = u.gradient("x").dot(fields["b"])
        if self.c is not None:
            residual = residual + fields["c"] * u
        if not self.nonlinear:
            tau = fields["tau"]
            return super().bilinear_form(u, v) + tau * residual * streamline_v
        if self.f is not None:
            residual = residual - fields["f"]
        tau = self.tau_model.expression(u, residual, fields, self.dim)
        return super().bilinear_form(u, v) + tau * residual * streamline_v

    def linear_form(self, v: ParamScalarFunction) -> ParamScalarFunction:
        """``(f, v) + (tau f, b.grad v)`` (``(f, v)`` alone for a nonlinear tau).

        Args:
            v: The test field.

        Returns:
            The linear form evaluated at ``v``.
        """
        galerkin = super().linear_form(v)
        if self.f is None or self.nonlinear:
            # nonlinear tau: its f term sits in the bilinear form
            return galerkin
        fields = self.get_fields()
        return galerkin + fields["tau"] * fields["f"] * v.gradient("x").dot(fields["b"])
