"""Reduced residuals as functions of the latent code (level 1 of plan 3.3).

``z`` is a plain named variable of a ``ParamFunction``: the signatures are
``"z_mu"`` (a stationary model: ``Phi^T R(lifting + Phi z, mu)``) and
``"t_z_mu"`` (a time model: ``Phi^T R(lifting + Phi z, t, mu)``, or the
reduced field ``F_r``). Level 1 writes nothing: the physical model is reduced
automatically, by the hyper-reduction fitted on it, so the value reads the
sampled entities only. The function takes the ROM as its model argument and
is differentiable in ``z`` by the ParamFunction algebra (``jacobian("z")``).

Level 2 (:func:`reduced`): the user writes a pointwise residual of the decoded
field, as for a PINN (``(x, u, grad_u, mu) -> (m,)``); it is evaluated at given
points with given weights (a quadrature, or a sampled subset of it fitted by
:func:`fit_point_weights`) and tested by ``J(z)^T`` (Galerkin) or returned as
rows (LSPG). The field is decoded in full (the reference path, ``O(N)``: the
masked ``decode_at`` is phase M). Level 3 is a ``ParamFunction`` written in
``z`` by the user (``ReducedModel.energy_function``, ``reduced_operator``).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamVecFunction,
)
from scimba_jax.utils.nnls import nnls
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "PointwiseResidual",
    "collocated_rows",
    "ReducedResidual",
    "fit_point_weights",
    "reduced",
    "reduced_residual",
]

#: The tests of the reduced residual.
TESTS = ("galerkin", "lspg")

#: The tests of a level-1 reduced residual (``petrov``: the LSPG equations;
#: ``collocation``: the sampled rows of a ``CollocatedResidual``, phase T3).
LEVEL1_TESTS = TESTS + ("petrov", "collocation")


def collocated_rows(field: Any, t: Any, z: Any, mu: Any) -> Any:
    """``sqrt(W) S_P^T R(lifting + Phi z, t, mu)``, a ``CollocatedResidual``'s rows.

    Read exactly from the entities reaching the rows (cost independent of N).

    Args:
        field: The ``ReducedVectorField`` (or ``ManifoldVectorField``) of a
            model built with a ``CollocatedResidual``.
        t: The time (a scalar or a one-entry array).
        z: ``(n,)``.
        mu: The parameter.

    Returns:
        ``(m,)``.
    """
    from scimba_jax.rom.time_snapshots import extend

    hyper = field.hyper_reduction
    c = field.coordinates(z)  # the features phi(z) on a nonlinear manifold
    r_p, _ = hyper.magic_residual(field.problem, extend(mu, t), c)
    return scimba.xp.sqrt(hyper.weight) * r_p


#: The forms of a time model's value.
FORMS = ("weak", "rhs")


def reduced_residual(
    rom: Any, test: str = "galerkin", form: str = "weak", params_dim: int | None = None
) -> ParamVecFunction:
    """The reduced residual of a model as a ``ParamVecFunction`` of ``z``.

    For a time model (``ReducedModel``): signature ``"t_z_mu"``; ``form="weak"``
    is ``Phi^T R`` (the hyper-reduced Galerkin residual, zero on the
    stationary states), ``form="rhs"`` is the reduced field ``F_r = -M_r^{-1}
    Phi^T R`` to compare with ``z'``. For a stationary model (``LinearROM``,
    ``NonlinearROM``): signature ``"z_mu"``, the model's reduced residual.

    Args:
        rom: A ``ReducedModel``, ``LinearROM`` or ``NonlinearROM``.
        test: ``"galerkin"`` (the test space is the basis), ``"lspg"``,
            ``"petrov"`` (the test space ``Y J``, see below) or
            ``"collocation"`` (the sampled rows, time models).
        form: ``"weak"`` or ``"rhs"`` (time models).
        params_dim: The size of ``mu`` (stationary models; read from a time
            model).

    Returns:
        A ``ParamVecFunction`` called as ``f(rom, [t,] z, mu)``.

    ``test="lspg"`` (time models) is the gradient ``J^T W R`` of the Gauss-Newton
    problem ``min ||R(Phi z)||_{X^-1}``, zero at its optimum, from a
    hyper-reduction fitted with ``projection="lspg"``. ``test="petrov"`` is the
    same equations read as a Petrov-Galerkin projection: the test space is
    ``Y J(z)`` (``Y = P^T P`` or ``X^-1`` of the ``residual_metric`` the model
    was built with), the first-order condition of the LSPG problem
    (``J^T W R = 0`` is ``(Y J)^T R = 0``): the normal equations of a
    Gauss-Newton and a Petrov-Galerkin solve are one and the same.

    ``test="collocation"`` (time models built with a ``CollocatedResidual``)
    is the vector of the ``m`` sampled rows ``sqrt(W) S_P^T R`` itself, of
    size ``m`` (the residual a physics loss of a learned model drives to zero).

    Raises:
        NotImplementedError: For an unknown test, or LSPG without a
            hyper-reduction that gives the ``X^-1`` norm.
        ValueError: For an unknown form, or a stationary model without
            ``params_dim``.
    """
    if test not in LEVEL1_TESTS:
        raise NotImplementedError(f"test={test!r}: pick one of {LEVEL1_TESTS}")
    if form not in FORMS:
        raise ValueError(f"form={form!r}: pick one of {FORMS}")
    n = int(rom.n_reduced)
    if hasattr(rom, "field") and hasattr(rom.field, "residual"):
        p = int(rom.params_dim)
        if test == "collocation":
            from scimba_jax.rom.hyperreduction.collocation import CollocatedResidual

            hyper = rom.field.hyper_reduction
            if not isinstance(hyper, CollocatedResidual):
                raise ValueError(
                    "test='collocation' reads sampled rows: build with "
                    "projection='lspg', hyper_reduction=CollocatedResidual(...)"
                )
            if form != "weak":
                raise ValueError("test='collocation' has the weak form only")

            def rows_fn(model: Any, t: Any, z: Any, mu: Any) -> Any:
                return collocated_rows(model.field, t, z, mu)

            m = int(hyper.time_maps.shape[0])
            return ParamVecFunction(
                m, {"t": 1, "z": n, "mu": p}, rows_fn, f_type="t_z_mu"
            )
        if test in ("lspg", "petrov"):
            if getattr(rom, "manifold", None) is not None:

                def manifold_fn(model: Any, t: Any, z: Any, mu: Any) -> Any:
                    return model.field.lspg_gradient(t, z, mu)

                return ParamVecFunction(
                    n, {"t": 1, "z": n, "mu": p}, manifold_fn, f_type="t_z_mu"
                )
            if getattr(rom.field.hyper_reduction, "weight", None) is None:
                raise NotImplementedError(
                    f"test={test!r} needs a hyper-reduction fitted for the LSPG "
                    "norm (build with projection='lspg' and a ResidualDEIM)"
                )

            def lspg_fn(model: Any, t: Any, z: Any, mu: Any) -> Any:
                from scimba_jax.rom.time_snapshots import extend

                field = model.field
                return field.hyper_reduction.lspg(field.problem, extend(mu, t), z)[0]

            return ParamVecFunction(
                n, {"t": 1, "z": n, "mu": p}, lspg_fn, f_type="t_z_mu"
            )
        read = "residual" if form == "weak" else "__call__"

        def fn(model: Any, t: Any, z: Any, mu: Any) -> Any:
            field = model.field
            return field.residual(t, z, mu) if read == "residual" else field(t, z, mu)

        return ParamVecFunction(n, {"t": 1, "z": n, "mu": p}, fn, f_type="t_z_mu")
    if test == "collocation":
        raise ValueError(
            "test='collocation' is for a time ReducedModel (a stationary model: "
            "NonlinearROM(projection='lspg', hyper_reduction=CollocatedResidual()))"
        )
    if params_dim is None:
        raise ValueError("a stationary model needs params_dim (the size of mu)")

    def stationary(model: Any, z: Any, mu: Any) -> Any:
        return model.residual(z, mu)

    return ParamVecFunction(
        n, {"z": n, "mu": int(params_dim)}, stationary, f_type="z_mu"
    )


class PointwiseResidual(ScimbaPytree):
    """A pointwise residual of the decoded field, tested at points (level 2).

    Args:
        residual: ``(x, u, grad_u, mu) -> (m,)``: ``u`` is ``(nb,)`` and
            ``grad_u`` ``(nb, dim)`` at the point ``x``; ``m = nb`` for a
            Galerkin test. A stable (module-level) function.
        points: ``(K, dim)``.
        weights: ``(K,)``, the quadrature weights (zero: a point not sampled).
    """

    def __init__(self, residual: Callable, points: Any, weights: Any):
        self.residual = residual
        self.points = scimba.xp.asarray(points)
        self.weights = scimba.xp.asarray(weights)

    def decoded(self, rom: Any, t: Any, z: Any, mu: Any) -> tuple:
        """``(u (K, nb), grad_u (K, nb, dim))`` of ``lifting + Phi z`` at the points."""
        field = rom.decode(z, mu, t)
        return field.evaluate(self.points), field.gradient(self.points)

    def values(self, rom: Any, t: Any, z: Any, mu: Any) -> Any:
        """``(K, m)``: the residual at every point."""
        u, g = self.decoded(rom, t, z, mu)
        return scimba.vmap(lambda x, uu, gg: self.residual(x, uu, gg, mu))(
            self.points, u, g
        )

    def galerkin(self, rom: Any, t: Any, z: Any, mu: Any) -> Any:
        """``sum_k w_k r(x_k) . d u(x_k) / d z`` ``(n,)``."""
        r = self.values(rom, t, z, mu)
        du = scimba.jacfwd(lambda zz: self.decoded(rom, t, zz, mu)[0])(z)
        return scimba.xp.einsum("k,kc,kci->i", self.weights, r, du)

    def rows(self, rom: Any, t: Any, z: Any, mu: Any) -> Any:
        """``sqrt(w_k) r(x_k)`` flattened: the rows of the LSPG problem."""
        r = self.values(rom, t, z, mu)
        return (scimba.xp.sqrt(self.weights)[:, None] * r).reshape(-1)


class ReducedResidual(ScimbaPytree):
    """A level-2 reduced residual: the ROM and a :class:`PointwiseResidual` (a pytree).

    The weights and the ROM's leaves are traced: new values do not recompile.

    Args:
        rom: A time ``ReducedModel``.
        pointwise: The :class:`PointwiseResidual`.
        test: ``"galerkin"`` or ``"lspg"``.

    Raises:
        ValueError: For an unknown test.
    """

    def __init__(self, rom: Any, pointwise: PointwiseResidual, test: str = "galerkin"):
        if test not in TESTS:
            raise ValueError(f"test={test!r}: pick one of {TESTS}")
        self.rom = rom
        self.pointwise = pointwise
        self.test = test

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The reduced residual (``n`` entries, or the LSPG rows).

        Args:
            t: The time, a one-entry array.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)`` (Galerkin) or ``(K m,)`` (LSPG).
        """
        if self.test == "galerkin":
            return self.pointwise.galerkin(self.rom, t, z, mu)
        return self.pointwise.rows(self.rom, t, z, mu)

    def function(self) -> ParamVecFunction:
        """The same as a ``ParamVecFunction`` of signature ``"t_z_mu"``.

        Returns:
            The function, called as ``f(reduced_residual, t, z, mu)`` (this
            object is its model argument), differentiable in ``z``.
        """
        n, p = int(self.rom.n_reduced), int(self.rom.params_dim)
        probe = scimba.eval_shape(
            lambda m, t, z, mu: m(t, z, mu),
            self,
            scimba.xp.zeros(1),
            scimba.xp.zeros(n),
            scimba.xp.zeros(p),
        )
        return ParamVecFunction(
            int(probe.shape[0]),
            {"t": 1, "z": n, "mu": p},
            lambda model, t, z, mu: model(t, z, mu),
            f_type="t_z_mu",
        )


def reduced(
    rom: Any,
    residual: Callable,
    points: Any,
    weights: Any,
    test: str = "galerkin",
) -> ReducedResidual:
    """The reduced residual of a pointwise residual on the decoded field (level 2).

    Args:
        rom: A time :class:`~scimba_jax.rom.dynamics.ReducedModel`.
        residual: ``(x, u, grad_u, mu) -> (m,)`` (a stable function).
        points: ``(K, dim)``.
        weights: ``(K,)``, a quadrature or a subset of it
            (:func:`fit_point_weights`).
        test: ``"galerkin"``: ``J(z)^T W r`` (``n`` entries); ``"lspg"``: the
            rows ``sqrt(w) r`` (``K m`` entries, for a Gauss-Newton solve).

    Returns:
        The :class:`ReducedResidual` (``(t, z, mu)`` callable; ``.function()``
        gives the ``ParamVecFunction``).
    """
    return ReducedResidual(rom, PointwiseResidual(residual, points, weights), test)


def fit_point_weights(
    rom: Any,
    pointwise: PointwiseResidual,
    states: Any,
    mus: Any,
    times: Any,
    n_points: int | None = None,
    tol: float = 1e-10,
) -> Any:
    """Nonnegative weights on a subset of the points, reproducing the Galerkin residual.

    The ECSW fit of :class:`~scimba_jax.rom.hyperreduction.quadrature.
    EmpiricalQuadrature` on points instead of mesh entities: the columns are
    each point's contribution ``w_k r(x_k) . d u(x_k) / d z`` at the training
    states, the target their sum, solved by ``utils.nnls``.

    Args:
        rom: A time ``ReducedModel``.
        pointwise: The :class:`PointwiseResidual` with the full quadrature.
        states: ``(S, n)``, reduced training states.
        mus: ``(S, p)``.
        times: ``(S,)``.
        n_points: Largest number of points (all if None).
        tol: Relative residual of the fit.

    Returns:
        ``(K,)`` weights (zero where not sampled).
    """
    full = pointwise.weights

    def one(z: Any, mu: Any, t: Any) -> Any:
        r = pointwise.values(rom, t, z, mu)
        du = scimba.jacfwd(lambda zz: pointwise.decoded(rom, t, zz, mu)[0])(z)
        return scimba.xp.einsum("k,kc,kci->ik", full, r, du)  # (n, K)

    cols = scimba.vmap(one)(states, mus, times[:, None])  # (S, n, K)
    cols = np.asarray(scimba.device_get(cols))
    scale = np.maximum(np.linalg.norm(cols.sum(axis=2), axis=1), 1e-300)
    a = (cols / scale[:, None, None]).transpose(0, 1, 2).reshape(-1, cols.shape[2])
    # weights are relative to the full ones: x_k multiplies column k
    result = nnls(
        scimba.xp.asarray(a), scimba.xp.asarray(a.sum(axis=1)), n_points, tol, None
    )
    return full * result.x
