"""``ReducedTimeScheme``: the FOM time-discrete residual projected, one step per call.

Plan Q1: the continuous-time reduction (reduce the ODE, then any flow) is the
default; this is the discrete-time option and the only form of LSPG in time.
The FOM scheme is the implicit Euler step

    r_n(v) = X (v - v_n) / dt + R(lifting + v, t_{n+1}) = 0.

On the trial manifold ``v = Phi z`` (``v_n = Phi z_n``), with ``M = Phi^T X
Phi``, ``K = Phi^T J_R Phi`` and ``g = Phi^T R``:

- Galerkin (test space ``Phi``): ``f(z) = M (z - z_n) / dt + g(z) = 0``,
  Newton matrix ``M / dt + K``;
- LSPG (``min ||r_n(Phi z)||_{X^{-1}}``): Gauss-Newton matrix ``M / dt^2 +
  (K + K^T) / dt + H`` and gradient ``M d / dt^2 + g / dt + K^T d / dt + h``
  (``d = z - z_n``), where ``(h, H)`` is the LSPG system of the stationary
  residual given by a ``ResidualDEIM`` fitted for ``projection="lspg"``.
  With ``ReducedModel.build(..., residual_metric=Y)`` the norm is ``Y`` (an
  inner product or ``P^T P``) instead of ``X^{-1}``: ``min ||X Phi d / dt +
  R||_Y``, whose system uses ``S^T Y S`` and ``S^T Y U`` (``S = X Phi``) built
  offline (``ResidualDEIM.lspg_time``); ``X^{-1}`` is the case ``Y = X^{-1}``.

The step ``step(t, z, mu)`` is a pytree callable: the engine
``utils.rollout`` composes it like the step of any flow.

``scheme="bdf2"``: ``3 v_{n+1} - 4 v_n + v_{n-1} = 2 dt F(v_{n+1})`` is the
implicit Euler step of length ``dt' = 2 dt / 3`` from the base point ``vb =
(4 v_n - v_{n-1}) / 3``, so the same algebra (Galerkin, LSPG, ``lspg_time``)
runs with ``d = z - zb`` and ``dt'``. The state is the window ``(z_n,
z_{n-1})``; :meth:`ReducedTimeScheme.trajectories` starts it with one implicit
Euler step and keeps the newest slot (the AB2 / DVI idiom of ``rollout_steps``).
"""

from __future__ import annotations

from typing import Any

import scimba
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.time_snapshots import extend, trajectories_batch
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = ["ReducedTimeScheme", "time_system"]

#: The projections of the discrete residual.
PROJECTIONS = ("galerkin", "lspg")

#: The time schemes.
SCHEMES = ("implicit_euler", "bdf2")


def _closure_and_jacobian(closure: Any, t: Any, z: Any, mu: Any) -> tuple:
    """``(c(t, z, mu), dc/dz)`` of a learned closure (``t`` a scalar)."""
    t1 = scimba.xp.reshape(t, (1,))
    c = closure(t1, z, mu)
    return c, scimba.jacfwd(lambda zz: closure(t1, zz, mu))(z)


def time_system(
    hyper: Any,
    problem: Any,
    p: Any,
    a: Any,
    d: Any,
    dt: Any,
    mass: Any,
    projection: str,
    mask: Any = None,
) -> tuple:
    """One Newton (Galerkin) or Gauss-Newton (LSPG) system of the implicit step.

    The residual ``X Phi d / dt + R(lifting + Phi a)`` on the basis ``Phi`` the
    hyper-reduction was fitted on (the feature basis ``B`` of a manifold).

    Args:
        hyper: The fitted hyper-reduction.
        problem: The ``ParametricProblem``.
        p: The parameter with the time of the step.
        a: ``(n,)``, the iterate.
        d: ``(n,)``, ``a - a_base``.
        dt: The time step.
        mass: ``(n, n)``, ``Phi^T X Phi``.
        projection: ``"galerkin"`` or ``"lspg"``.
        mask: ``(n,)``, or None.

    Returns:
        ``(residual (n,), matrix (n, n))``: the Galerkin residual and its
        Jacobian, or the LSPG gradient and Gauss-Newton matrix.
    """
    if projection == "lspg" and hyper.time_maps is not None:
        # A residual metric Y (``build(residual_metric=...)``): the offline
        # maps S^T Y S, S^T Y U replace the X^{-1} identities (a collocation:
        # the rows S_P^T X Phi).
        residual, matrix = hyper.lspg_time(problem, p, a, d, dt)
        if mask is not None:
            residual = residual * mask
            matrix = matrix * mask[:, None] * mask[None, :]
            matrix = matrix + scimba.xp.diag(1.0 - mask)
        return residual, matrix
    r, k = hyper.galerkin(problem, p, a)
    if mask is not None:
        r, k = r * mask, k * mask[:, None]
    if projection == "galerkin":
        return mass @ d / dt + r, mass / dt + k
    h, big_h = hyper.lspg(problem, p, a)
    if mask is not None:
        h, big_h = h * mask, big_h * mask[:, None] * mask[None, :]
    residual = mass @ d / dt**2 + r / dt + k.T @ d / dt + h
    matrix = mass / dt**2 + (k + k.T) / dt + big_h
    if mask is not None:
        matrix = matrix + scimba.xp.diag(1.0 - mask)
    return residual, matrix


class ReducedTimeScheme(ScimbaPytree):
    """One implicit step of the projected FOM residual, ``n_iter`` iterations.

    Args:
        rom: The generic :class:`~scimba_jax.rom.dynamics.ReducedModel`; for
            ``"lspg"`` built with ``projection="lspg"`` and a ``ResidualDEIM``
            (or a ``CollocatedResidual``). On a nonlinear manifold (phase M4)
            the same residual is written in the feature coordinates ``c =
            phi(z)`` and pulled back by ``T = d phi / dz``
            (:func:`~scimba_jax.rom.manifold.time.manifold_time_system`).
        dt: The time step.
        projection: ``"galerkin"`` or ``"lspg"``.
        n_iter: Newton (Galerkin) or Gauss-Newton (LSPG) iterations per step,
            from ``z_n`` (BDF2: from the base point); one by default (the plan's
            one Gauss-Newton per step).
        scheme: ``"implicit_euler"`` (the state is ``z``) or ``"bdf2"`` (the
            state is the window ``(z_n, z_{n-1})``; :meth:`trajectories` starts
            it with one implicit Euler step).
        closure: None, or a learned correction ``c_theta(t, z, mu)`` of the
            reduced field (a ``LearnedReducedField``, phase T3): the Galerkin
            step solves ``M (z - z_n) / dt + g(z) - M c(z) = 0`` (Newton matrix
            ``M / dt + K - M dc/dz``, the last term by ``jacfwd``).

    Raises:
        ValueError: On an unknown projection or scheme, a structured model, an
            LSPG request on a hyper-reduction that gives no LSPG system, or a
            closure with LSPG or on a nonlinear manifold.
    """

    #: The learned correction (set on the instance only when given, so that a
    #: scheme without one keeps its treedef).
    closure: Any = None

    def __init__(
        self,
        rom: ReducedModel,
        dt: Any,
        projection: str = "galerkin",
        n_iter: int = 1,
        scheme: str = "implicit_euler",
        closure: Any = None,
    ):
        if projection not in PROJECTIONS:
            raise ValueError(f"projection={projection!r}: pick one of {PROJECTIONS}")
        if scheme not in SCHEMES:
            raise ValueError(f"scheme={scheme!r}: pick one of {SCHEMES}")
        if rom.structure != "generic":
            raise ValueError("ReducedTimeScheme projects the generic Galerkin field")
        if closure is not None and projection != "galerkin":
            raise ValueError(
                "closure= corrects the Galerkin step: use projection='galerkin', "
                "or a LearnedClosure in a flow (LearnedReducedModel)"
            )
        if closure is not None and rom.manifold is not None:
            raise ValueError(
                "closure= on a nonlinear manifold is not implemented (after M4): "
                "use a LearnedClosure in a flow (LearnedReducedModel)"
            )
        if (
            projection == "lspg"
            and getattr(rom.field.hyper_reduction, "weight", None) is None
            and not getattr(rom.field, "full_decode", False)
        ):
            raise ValueError(
                "projection='lspg' needs a hyper-reduction fitted for the "
                "X^-1 norm: ReducedModel.build(..., projection='lspg', "
                "hyper_reduction=ResidualDEIM(...))"
            )
        self.rom = rom
        self.dt = scimba.xp.asarray(dt, dtype=float)
        self.projection = projection
        self.n_iter = int(n_iter)
        self.scheme = scheme
        if closure is not None:
            self.closure = closure

    def __call__(self, t: Any, z_n: Any, mu: Any) -> Any:
        """The state one step later, at ``t + dt``.

        Args:
            t: The time of ``z_n``, a one-entry array.
            z_n: ``(n,)``; for ``"bdf2"`` the window ``(z_n, z_{n-1})``.
            mu: The parameter.

        Returns:
            ``(n,)``; for ``"bdf2"`` the window ``(z_{n+1}, z_n)``.
        """
        t_next = scimba.xp.reshape(t, ()) + self.dt
        if self.scheme == "bdf2":
            z_now, z_before = z_n
            start = (4.0 * z_now - z_before) / 3.0
            base = None
            if self.rom.manifold is not None:
                # the time derivative is linear in u: the base point is taken in
                # the feature coordinates, the iteration starts at ``start``
                field = self.rom.field
                base = (
                    4.0 * field.coordinates(z_now) - field.coordinates(z_before)
                ) / 3.0
            return self._implicit(t_next, start, mu, 2.0 * self.dt / 3.0, base), z_now
        return self._implicit(t_next, z_n, mu, self.dt)

    def _implicit(
        self, t_next: Any, z_n: Any, mu: Any, dt: Any, base: Any = None
    ) -> Any:
        """``n_iter`` iterations on ``X (v - v_base) / dt + R(v, t_next) = 0``."""
        field = self.rom.field
        p = extend(mu, t_next)
        if self.rom.manifold is not None:
            from scimba_jax.rom.manifold.time import manifold_time_system

            if base is None:
                base = field.coordinates(z_n)
            z = z_n
            for _ in range(self.n_iter):
                residual, matrix = manifold_time_system(
                    field, self.projection, p, z, base, dt
                )
                z = z - scimba.xp.linalg.solve(matrix, residual)
            return z
        mask = field.mask
        mass = scimba.xp.linalg.inv(field.mass_inverse)
        hyper = field.hyper_reduction
        z = z_n
        for _ in range(self.n_iter):
            residual, matrix = time_system(
                hyper, field.problem, p, z, z - z_n, dt, mass, self.projection, mask
            )
            if self.closure is not None:
                c, dc = _closure_and_jacobian(self.closure, t_next, z, mu)
                if mask is not None:
                    c, dc = c * mask, dc * mask[:, None]
                residual = residual - mass @ c
                matrix = matrix - mass @ dc
            z = z - scimba.xp.linalg.solve(matrix, residual)
        return z

    def trajectories(
        self, mus: Any, t0: float, n: int, keep: Any = "all", z0: Any = None
    ) -> Any:
        """The reduced trajectories of a batch of parameters (``vmap`` of the rollout).

        Args:
            mus: ``(B, p)``.
            t0: The initial time.
            n: The number of steps (static).
            keep: ``"all"`` or an int ``k``.
            z0: ``(B, n)``, or None (the model's initial states).

        Returns:
            ``(B, T, n)``.
        """
        mus = scimba.xp.asarray(mus)
        if z0 is None:
            z0 = self.rom.initial_batch(mus)
        t0 = scimba.xp.asarray([t0], dtype=float)
        if self.scheme == "bdf2":
            out = _bdf2_trajectories(self, z0, t0, mus, int(n))
            return out if keep == "all" else out[:, :: int(keep)]
        return trajectories_batch(self, z0, t0, self.dt, mus, n, keep)


def _bdf2_body(scheme: ReducedTimeScheme, z0: Any, t0: Any, mus: Any, n: int) -> Any:
    """``(B, n + 1, r)``: one implicit Euler step, then ``n - 1`` BDF2 steps."""

    def one(z, mu):
        z1 = scheme._implicit(scimba.xp.reshape(t0, ()) + scheme.dt, z, mu, scheme.dt)
        rest = rollout_steps(
            scheme,
            (z1, z),
            t0 + scheme.dt,
            scheme.dt,
            n - 1,
            mu,
            keep="all",
            first=True,
            observe=lambda window: window[0],
        )
        return scimba.xp.concatenate([z[None], rest])

    return scimba.vmap(one)(z0, mus)


_bdf2_trajectories = scimba.jit(_bdf2_body, static_argnums=(4,))
