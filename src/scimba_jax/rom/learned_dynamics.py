"""Learned reduced models (phase T3): a network propagator in the latent code.

With an autoencoder the reduced dynamics is often LEARNED on the encoded
trajectories instead of projected (plan ``notes/rom_hyperreduction_autoencoders_
plan.md``, section 4; ``notes/rom_time_and_manifold_plan.md``, 3.4). The slots:

- :class:`LearnedReducedField` ``F_theta(t, z, mu)``: the ``vector_field`` of an
  existing ``ode_approx`` flow (``Rk4Flow``, ``ImplicitEulerFlow``...) with
  ``state_var="z"``;
- :class:`LearnedClosure` ``F_r + c_theta``: the projected field of a
  ``ReducedModel`` plus a learned correction (also the ``closure=`` of
  ``ReducedTimeScheme``);
- :class:`LearnedReducedFlow` ``z_{n+1} = z_n + Psi_theta(t, z_n, mu)``: a learned
  step, composed by the rollout engine like ``ReducedTimeScheme``.

:class:`LearnedReducedModel` holds the coders (a time ``ReducedModel``, or
:class:`ManifoldCoders`: a trial manifold and the lifting of a ``TimeProblem``)
and one propagator. Nothing is integrated here: the flows are ``ode_approx``'s,
the composition is ``utils.rollout``.

Training goes through the ``Projector``: the losses are data residuals of an
``AbstractPhysicalModel`` on :class:`LearnedROMSpace`, an approximation space
whose variables are the ``k``-step rollout from ``(t_j, z_j, mu)``:

1. ``"latent"``: the encoded data, ``rollout_k(z_j) - E(u_{j+1..j+k})``;
2. ``"decoded"``: the decoder consistency, ``D(rollout_k(z_j)) - u_{j+1..j+k}``
   on given DOF rows (all by default; O(N) per sample then);
3. ``"physics"``: the collocated residual ``sqrt(W) S_P^T (X Phi (z_i -
   z_{i-1}) / dt + R(decode(z_i), t_i))`` of a ``ReducedModel`` built with a
   ``CollocatedResidual`` (target zero; cost independent of N);
4. ``"derivative"``: ``F_theta(t_j, z_j, mu) - dE/du F(u_j)`` (the projected
   derivatives of the stored FOM right-hand sides; continuous slots only).

:func:`learned_rom_projector` builds the ``Projector`` and :func:`project_learned`
runs it (``project_scan``). Schedules, freezing per stage, ENG settings and
hyper-reduction refits are phase L.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    default_post_processing,
    default_pre_processing,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.physical_models.abstract_residuals import DataResidual
from scimba_jax.rom.time_snapshots import FlowStep, trajectories_batch
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

__all__ = [
    "LOSSES",
    "LatentLossResidual",
    "LearnedClosure",
    "LearnedROMSpace",
    "LearnedReducedField",
    "LearnedReducedFlow",
    "LearnedReducedModel",
    "ManifoldCoders",
    "encode_derivatives",
    "encode_trajectories",
    "learned_losses",
    "learned_rom_data",
    "data_projector",
    "learned_rom_projector",
    "project_learned",
]

#: The losses of a learned reduced model (data residual labels).
LOSSES = ("latent", "decoded", "physics", "derivative")


def _inputs(t: Any, z: Any, mu: Any, time_dependent: bool) -> Any:
    """``[z, t, mu]`` (``t`` only when the slot reads it)."""
    parts = [z]
    if time_dependent:
        parts.append(scimba.xp.reshape(scimba.xp.asarray(t, dtype=z.dtype), (1,)))
    parts.append(mu)
    return scimba.xp.concatenate(parts)


# ----------------------------------------------------------------------
# The slots
# ----------------------------------------------------------------------


class LearnedReducedField(ScimbaPytree):
    """``dz/dt = F_theta(t, z, mu) = network([z, t?, mu])``.

    A pytree callable ``(t, z, mu)``: the ``vector_field`` of an ``ode_approx``
    flow with ``state_var="z"``. The network's own fields declare what is
    trained (a scimba ``MLP``: every weight).

    Args:
        network: A callable pytree ``(r + p [+ 1],) -> (r,)``.
        r: The size of ``z``.
        params_dim: The size of ``mu``.
        time_dependent: Whether ``t`` is an input of the network.
    """

    def __init__(
        self, network: Any, r: int, params_dim: int, time_dependent: bool = False
    ):
        self.network = network
        self.r = int(r)
        self.params_dim = int(params_dim)
        self.time_dependent = bool(time_dependent)

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The latent right-hand side.

        Args:
            t: The time (a scalar or a one-entry array).
            z: ``(r,)``.
            mu: ``(p,)``.

        Returns:
            ``(r,)``.
        """
        return self.network(_inputs(t, z, mu, self.time_dependent))


class LearnedClosure(ScimbaPytree):
    """``F_r(t, z, mu) + c_theta(t, z, mu)``: a projected field and a correction.

    Args:
        field: The projected field (``ReducedModel.field``, frozen: its leaves
            are not declared).
        closure: The correction, a :class:`LearnedReducedField`.
    """

    def __init__(self, field: Any, closure: LearnedReducedField):
        self.field = field
        self.closure = closure

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The corrected right-hand side.

        Args:
            t: The time, a one-entry array.
            z: ``(r,)``.
            mu: ``(p,)``.

        Returns:
            ``(r,)``.
        """
        return self.field(t, z, mu) + self.closure(t, z, mu)


class LearnedReducedFlow(ScimbaPytree):
    """A learned step ``z_{n+1} = z_n + network([z_n, t?, mu])`` (or ``network(...)``).

    A pytree callable ``(t, z, mu) -> z_{n+1}``, the step the rollout engine
    composes. The increment form is the default: with an untrained network
    near zero the step starts near the identity map.

    Args:
        network: A callable pytree ``(r + p [+ 1],) -> (r,)``.
        r: The size of ``z``.
        params_dim: The size of ``mu``.
        time_dependent: Whether ``t`` is an input of the network.
        increment: ``z + network(...)`` (True) or ``network(...)``.
    """

    def __init__(
        self,
        network: Any,
        r: int,
        params_dim: int,
        time_dependent: bool = False,
        increment: bool = True,
    ):
        self.network = network
        self.r = int(r)
        self.params_dim = int(params_dim)
        self.time_dependent = bool(time_dependent)
        self.increment = bool(increment)

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The next state.

        Args:
            t: The time of ``z``.
            z: ``(r,)``.
            mu: ``(p,)``.

        Returns:
            ``(r,)``.
        """
        out = self.network(_inputs(t, z, mu, self.time_dependent))
        return z + out if self.increment else out


def _is_continuous(propagator: Any) -> bool:
    return isinstance(propagator, (LearnedReducedField, LearnedClosure))


# ----------------------------------------------------------------------
# The coders
# ----------------------------------------------------------------------


class ManifoldCoders(ScimbaPytree):
    """The coders of a trial manifold: ``u = lifting(mu) + decode(z)``.

    What a learned model reads of a time ``ReducedModel`` (``encode``,
    ``decode_dofs``, ``initial_dofs``, sizes) for any
    :class:`~scimba_jax.rom.manifold.base.TrialManifold`, an autoencoder
    (``FeatureManifold(phi, modes=None, encoder=...)``) included; its networks
    are trained when a loss reaches them (``"decoded"``). No projected field:
    the ``"physics"`` loss needs a ``ReducedModel`` built on the manifold with a
    ``CollocatedResidual`` (phase M4).

    Args:
        problem: The ``TimeProblem`` (lifting, free DOFs, initial state).
        manifold: The trial manifold.
        params_dim: The size of ``mu``.
        t0: The time of the lifting (static Dirichlet data, as in T1).
    """

    def __init__(self, problem: Any, manifold: Any, params_dim: int, t0: float = 0.0):
        self.problem = problem
        self.manifold = manifold
        self.params_dim = int(params_dim)
        self.t0 = float(t0)

    @property
    def basis(self) -> Any:
        """The manifold's basis (spaces, ``n``, inner product).

        Returns:
            The basis.
        """
        return self.manifold.basis

    @property
    def n_reduced(self) -> int:
        """The size of ``z``.

        Returns:
            ``r``.
        """
        return int(self.manifold.n_reduced)

    def initial_dofs(self, mu: Any) -> Any:
        """The full DOFs of the initial state.

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        return self.problem.initial(self.problem.problem.shared, mu)

    def encode(self, dofs: Any, mu: Any, t0: Any = None) -> Any:
        """``E((u - lifting) * free)``.

        Args:
            dofs: ``(N,)``, the full DOFs.
            mu: The parameter.
            t0: The time of the lifting (the coders' ``t0`` if None).

        Returns:
            ``(r,)``.
        """
        t0 = self.t0 if t0 is None else t0
        v = (dofs - self.problem.lifting(mu, t0)) * self.problem.free(mu)
        return self.manifold.encode(v, mu)

    def decode_dofs(self, z: Any, mu: Any, t: Any = None) -> Any:
        """``lifting + decode(z)``.

        Args:
            z: ``(r,)``.
            mu: The parameter.
            t: The time of the lifting (the coders' ``t0`` if None).

        Returns:
            ``(N,)``.
        """
        t = self.t0 if t is None else t
        return self.problem.lifting(mu, t) + self.manifold.decode(z, mu)

    def initial(self, mu: Any) -> Any:
        """The encoded initial state.

        Args:
            mu: The parameter.

        Returns:
            ``(r,)``.
        """
        return self.encode(self.initial_dofs(mu), mu)


def _collocation(coders: Any) -> Any:
    """The ``CollocatedResidual`` of a ``ReducedModel``, or a refusal naming it."""
    from scimba_jax.rom.hyperreduction.collocation import CollocatedResidual

    field = getattr(coders, "field", None)
    hyper = getattr(field, "hyper_reduction", None)
    if not isinstance(hyper, CollocatedResidual):
        raise ValueError(
            "the 'physics' loss reads a collocated residual: build the coders as "
            "ReducedModel.build(..., projection='lspg', "
            "hyper_reduction=CollocatedResidual(...)), on a basis or a nonlinear "
            "manifold (a FullDecode or ManifoldCoders have no sampled rows)"
        )
    return hyper


# ----------------------------------------------------------------------
# The learned model
# ----------------------------------------------------------------------


class LearnedReducedModel(ScimbaPytree):
    """Coders and a learned propagator: ``u(t) = D(z(t))``, ``z`` advanced by the slot.

    The propagator is a continuous slot (:class:`LearnedReducedField`,
    :class:`LearnedClosure`), advanced by the ``ode_approx`` flow
    ``flow_cls``, or a step ``(t, z, mu) -> z_{n+1}``
    (:class:`LearnedReducedFlow`, or a ``ReducedTimeScheme`` with a learned
    ``closure``). It answers as a time ``ReducedModel`` where a
    ``ReducedPhysicNO`` reads one (``basis``, ``encode``, ``decode_dofs``,
    ``initial_dofs``, ``n_reduced``, ``params_dim``, ``t0``).

    Args:
        coders: A time ``ReducedModel`` or a :class:`ManifoldCoders`.
        propagator: The learned slot.
        dt: The time step (the data's).
        flow_cls: The flow of a continuous slot (``Rk4Flow`` if None); must
            be None for a step.
        flow_options: Extra constructor arguments of the flow.

    Raises:
        ValueError: On a flow class given with a step.
    """

    def __init__(
        self,
        coders: Any,
        propagator: Any,
        dt: Any,
        flow_cls: type | None = None,
        flow_options: dict | None = None,
    ):
        continuous = _is_continuous(propagator)
        if not continuous and flow_cls is not None:
            raise ValueError(
                f"{type(propagator).__name__} is a step (it advances z itself): "
                "give flow_cls=None, or a LearnedReducedField for a flow"
            )
        self.coders = coders
        self.propagator = propagator
        self.dt = scimba.xp.asarray(dt, dtype=float)
        self.flow_cls = (
            (Rk4Flow if flow_cls is None else flow_cls) if continuous else None
        )
        self.flow_options = tuple(sorted((flow_options or {}).items()))

    # -- sizes and coders -----------------------------------------------------
    @property
    def continuous(self) -> bool:
        """Whether the propagator is a field advanced by a flow.

        Returns:
            True for a field.
        """
        return self.flow_cls is not None

    @property
    def n_reduced(self) -> int:
        """The size of ``z``.

        Returns:
            ``r``.
        """
        return int(self.coders.n_reduced)

    @property
    def params_dim(self) -> int:
        """The size of ``mu``.

        Returns:
            ``p``.
        """
        return int(self.coders.params_dim)

    @property
    def t0(self) -> float:
        """The time of the coders' lifting.

        Returns:
            ``t0``.
        """
        return float(self.coders.t0)

    @property
    def basis(self) -> Any:
        """The coders' basis (FE/DG spaces, ``n``).

        Returns:
            The basis.
        """
        return self.coders.basis

    def encode(self, dofs: Any, mu: Any, t0: Any = None) -> Any:
        """The coders' encoder.

        Args:
            dofs: ``(N,)``.
            mu: The parameter.
            t0: The time of the lifting.

        Returns:
            ``(r,)``.
        """
        return self.coders.encode(dofs, mu, t0)

    def decode_dofs(self, z: Any, mu: Any, t: Any = None) -> Any:
        """The coders' decoder to full DOFs.

        Args:
            z: ``(r,)``.
            mu: The parameter.
            t: The time of the lifting.

        Returns:
            ``(N,)``.
        """
        return self.coders.decode_dofs(z, mu, t)

    def initial_dofs(self, mu: Any) -> Any:
        """The full DOFs of the initial state.

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        return self.coders.initial_dofs(mu)

    def initial(self, mu: Any) -> Any:
        """The encoded initial state.

        Args:
            mu: The parameter.

        Returns:
            ``(r,)``.
        """
        return self.encode(self.initial_dofs(mu), mu)

    # -- the propagator -------------------------------------------------------
    def flow(self) -> Any:
        """The ``ode_approx`` flow advancing a continuous slot.

        Returns:
            The flow, ``state_var="z"``, time-dependent.

        Raises:
            ValueError: For a step.
        """
        if not self.continuous:
            raise ValueError("a learned step has no flow: use step()")
        return self.flow_cls(
            dim=self.n_reduced,
            vector_field=self.propagator,
            dt=self.dt,
            time_dependent=True,
            params_dim=self.params_dim,
            state_var="z",
            **dict(self.flow_options),
        )

    def step(self) -> Any:
        """The ``step(t, z, mu)`` the rollout engine composes.

        Returns:
            A ``FlowStep`` of :meth:`flow`, or the step itself.
        """
        return FlowStep(self.flow()) if self.continuous else self.propagator

    def field_value(self, t: Any, z: Any, mu: Any) -> Any:
        """The latent right-hand side of a continuous slot.

        Args:
            t: The time, a one-entry array.
            z: ``(r,)``.
            mu: ``(p,)``.

        Returns:
            ``(r,)``.

        Raises:
            ValueError: For a step.
        """
        if not self.continuous:
            raise ValueError(
                "a learned step has no right-hand side: the 'derivative' loss "
                "needs a LearnedReducedField or a LearnedClosure"
            )
        return self.propagator(t, z, mu)

    def rollout(self, t0: Any, z0: Any, mu: Any, n: int) -> Any:
        """``n`` steps from ``(t0, z0)``, the start excluded.

        Args:
            t0: A one-entry array.
            z0: ``(r,)``.
            mu: ``(p,)``.
            n: The number of steps (static).

        Returns:
            ``(n, r)``.
        """
        return rollout_steps(
            self.step(), z0, t0, self.dt, int(n), mu, keep="all", first=False
        )

    def trajectories(
        self, mus: Any, t0: float, n: int, keep: Any = "all", z0: Any = None
    ) -> Any:
        """The latent trajectories of a batch (``vmap`` of the rollout), any ``n``.

        Args:
            mus: ``(B, p)``.
            t0: The initial time.
            n: The number of steps (static).
            keep: ``"all"`` or an int ``k``.
            z0: ``(B, r)``, or None (the encoded initial states).

        Returns:
            ``(B, T, r)``, the initial state included.
        """
        mus = scimba.xp.asarray(mus)
        if z0 is None:
            z0 = _initial_batch(self, mus)
        t0 = scimba.xp.asarray([t0], dtype=float)
        return trajectories_batch(self.step(), z0, t0, self.dt, mus, n, keep)

    def decode_states(self, z: Any, mus: Any) -> Any:
        """The full DOFs of trajectories ``(B, T, r)``.

        Args:
            z: ``(B, T, r)``.
            mus: ``(B, p)``.

        Returns:
            ``(B, T, N)``.
        """
        return _decode_states(self, z, scimba.xp.asarray(mus))

    def physics_rows(self, t0: Any, z0: Any, states: Any, mu: Any) -> Any:
        """The collocated implicit-Euler residual of a rollout, step by step.

        ``sqrt(W) (A (c_i - c_{i-1}) / dt + R_P(c_i, t_i))``, ``A = S_P^T X Phi``,
        the rows and weights of the coders' ``CollocatedResidual`` (``c = z``
        for a basis, ``c = phi(z)`` on a nonlinear manifold).

        Args:
            t0: The time of ``z0``, a one-entry array.
            z0: ``(r,)``.
            states: ``(k, r)``, the rollout from ``z0``.
            mu: ``(p,)``.

        Returns:
            ``(k, m)``.
        """
        from scimba_jax.rom.residual import collocated_rows

        hyper = _collocation(self.coders)
        k = int(states.shape[0])
        before = scimba.xp.concatenate([z0[None], states[:-1]])
        times = scimba.xp.reshape(t0, ()) + self.dt * scimba.xp.arange(1, k + 1)
        scale = scimba.xp.sqrt(hyper.weight)

        field = self.coders.field

        def one(z, zb, t):
            rows = collocated_rows(field, t, z, mu)
            d = field.coordinates(z) - field.coordinates(zb)
            return rows + scale * (hyper.time_maps @ d) / self.dt

        return scimba.vmap(one)(states, before, times)

    def gated(self, propagator: bool, encoder: bool = False, decoder: bool = False):
        """A copy whose slots not trained are frozen (``trainable(x, False)``).

        Args:
            propagator: Whether the propagator is trained.
            encoder: Whether the encoder network is trained (manifold coders).
            decoder: Whether the decoder network is trained (manifold coders).

        Returns:
            The copy (the leaves are shared; the user's objects are not marked).

        Raises:
            ValueError: On a coder slot that holds no network.
        """
        out = copy.copy(self)
        if not propagator:
            out.propagator = trainable(copy.copy(self.propagator), False)
        manifold = getattr(self.coders, "manifold", None)
        slots = {"encoder": ("encoder", encoder), "decoder": ("phi", decoder)}
        for slot, (name, wanted) in slots.items():
            part = None if manifold is None else getattr(manifold, name, None)
            if wanted and (part is None or n_trainable(part) == 0):
                raise ValueError(
                    f"trainable[{slot!r}]=True: the coders hold no {slot} network "
                    "(a POD basis); use ManifoldCoders with a FeatureManifold "
                    "whose phi / encoder is a network"
                )
        if manifold is not None and not (encoder and decoder):
            manifold = copy.copy(manifold)
            for slot, (name, wanted) in slots.items():
                part = getattr(manifold, name, None)
                if not wanted and part is not None:
                    setattr(manifold, name, trainable(copy.copy(part), False))
            coders = copy.copy(self.coders)
            coders.manifold = manifold
            out.coders = coders
        return out


@scimba.jit
def _initial_batch(model: LearnedReducedModel, mus: Any) -> Any:
    return scimba.vmap(model.initial)(mus)


@scimba.jit
def _decode_states(model: LearnedReducedModel, z: Any, mus: Any) -> Any:
    return scimba.vmap(
        lambda zz, mu: scimba.vmap(lambda s: model.decode_dofs(s, mu))(zz)
    )(z, mus)


# ----------------------------------------------------------------------
# Training data
# ----------------------------------------------------------------------


def _encode_all(coders: Any, full: Any, mus: Any) -> Any:
    return scimba.vmap(
        lambda traj, mu: scimba.vmap(lambda u: coders.encode(u, mu))(traj)
    )(full, mus)


_encode_all_jit = scimba.jit(_encode_all)


def encode_trajectories(coders: Any, tsnap: Any) -> Any:
    """The encoded FOM trajectories, ``E(u)`` at every stored time (``vmap``).

    Args:
        coders: A time ``ReducedModel``, a :class:`ManifoldCoders` or a
            :class:`LearnedReducedModel` (its coders).
        tsnap: The ``TimeSnapshots``.

    Returns:
        ``(B, T, r)``.
    """
    coders = getattr(coders, "coders", coders)
    return _encode_all_jit(coders, tsnap.full(), scimba.xp.asarray(tsnap.mus))


def _derivatives(coders: Any, full: Any, rhs: Any, mus: Any) -> Any:
    def one(u, f, mu):
        return scimba.jvp(lambda uu: coders.encode(uu, mu), (u,), (f,))[1]

    return scimba.vmap(
        lambda us, fs, mu: scimba.vmap(lambda u, f: one(u, f, mu))(us, fs)
    )(full, rhs, mus)


_derivatives_jit = scimba.jit(_derivatives)


def encode_derivatives(coders: Any, tsnap: Any) -> Any:
    """``dz/dt = dE/du F(u)``: the projected derivatives of the stored right-hand sides.

    For a linear encoder this is ``E(F)``; for a network encoder its tangent
    (``jvp``). The snapshots must be computed with ``store_rhs=True``.

    Args:
        coders: As :func:`encode_trajectories`.
        tsnap: The ``TimeSnapshots``.

    Returns:
        ``(B, T, r)``.

    Raises:
        ValueError: Without stored right-hand sides.
    """
    if tsnap.rhs is None:
        raise ValueError(
            "the derivatives read F(u): TimeSnapshots.compute(..., store_rhs=True)"
        )
    coders = getattr(coders, "coders", coders)
    return _derivatives_jit(
        coders, tsnap.full(), tsnap.rhs, scimba.xp.asarray(tsnap.mus)
    )


def learned_rom_data(
    model: LearnedReducedModel,
    tsnap: Any,
    rollout: int = 1,
    losses: Sequence[str] = ("latent",),
    rows: Any = None,
) -> dict:
    """The data of each loss: windows of ``rollout`` steps of the FOM trajectories.

    Every window starts at a stored ``(t_j, u_j)``, ``j + rollout < T``; the
    inputs are ``(t_j, E(u_j), mu)`` for every loss, the targets ``E(u_{j+1..
    j+k})`` (latent), ``u_{j+1..j+k}`` at ``rows`` (decoded), zeros (physics),
    ``dE/du F(u_j)`` (derivative).

    Args:
        model: The learned model (its coders encode, its ``dt`` must be the
            spacing of the stored times).
        tsnap: The ``TimeSnapshots``.
        rollout: ``k``.
        losses: Labels among :data:`LOSSES`.
        rows: DOF indices of the decoder consistency (all if None).

    Returns:
        ``{label: (t (S, 1), z (S, r), mu (S, p), target (S, size))}``.

    Raises:
        ValueError: On an unknown loss, a ``dt`` that is not the data's, or
            too short trajectories.
    """
    _check_losses(losses)
    k = int(rollout)
    times = np.asarray(tsnap.times, dtype=float)
    n_times = int(times.size)
    if n_times <= k:
        raise ValueError(f"rollout={k} needs more than {k} stored times")
    spacing = float(times[1] - times[0])
    if abs(spacing - float(model.dt)) > 1e-12 * max(1.0, abs(spacing)):
        raise ValueError(
            f"the model's dt={float(model.dt)} is not the spacing {spacing} of the "
            "stored times (keep='all' snapshots, or a model of that dt)"
        )
    z = encode_trajectories(model, tsnap)  # (B, T, r)
    b, r = int(z.shape[0]), int(z.shape[2])
    mus = scimba.xp.asarray(tsnap.mus)
    starts = np.arange(n_times - k)
    n_win = int(starts.size)
    t_in = scimba.xp.asarray(np.tile(times[starts], b)[:, None])
    z_in = z[:, starts].reshape(b * n_win, r)
    mu_in = scimba.xp.repeat(mus, n_win, axis=0)
    window = starts[:, None] + np.arange(1, k + 1)[None, :]  # (n_win, k)

    out = {}
    for label in losses:
        if label == "latent":
            target = z[:, window].reshape(b * n_win, k * r)
        elif label == "decoded":
            full = tsnap.full()
            if rows is not None:
                full = scimba.xp.take(full, scimba.xp.asarray(np.asarray(rows)), axis=2)
            target = full[:, window].reshape(b * n_win, -1)
        elif label == "physics":
            m = int(_collocation(model.coders).time_maps.shape[0])
            target = scimba.xp.zeros((b * n_win, k * m))
        else:
            dz = encode_derivatives(model, tsnap)
            target = dz[:, starts].reshape(b * n_win, r)
        out[label] = (t_in, z_in, mu_in, target)
    return out


def _check_losses(losses: Sequence[str]) -> None:
    for label in losses:
        if label not in LOSSES:
            raise ValueError(f"loss {label!r}: pick among {LOSSES}")
    if len(set(losses)) != len(losses):
        raise ValueError(f"losses={tuple(losses)}: each label once")


# ----------------------------------------------------------------------
# The approximation space of the losses
# ----------------------------------------------------------------------


class LearnedROMSpace(AbstractApproxSpace):
    """The learned model as an approximation space: one variable per loss.

    Inputs ``(t, z, mu)`` (``model_type="t_z_mu"``), the start of a window.
    The variables, in the order of ``losses``:

    - ``"latent"``: ``rollout_k(t, z, mu)`` flattened, ``(k r,)``;
    - ``"decoded"``: the decoded rollout at ``rows``, ``(k m,)``;
    - ``"physics"``: :meth:`LearnedReducedModel.physics_rows`, ``(k m,)``;
    - ``"derivative"``: ``F_theta(t, z, mu)``, ``(r,)``.

    The model's declared leaves are trained (the networks of its slots; a
    POD basis declares nothing).

    Args:
        model: The :class:`LearnedReducedModel`.
        rollout: ``k`` (static); inference runs any number of steps
            (:meth:`LearnedReducedModel.trajectories`).
        losses: Labels among :data:`LOSSES`.
        rows: DOF indices of ``"decoded"`` (all if None).

    Raises:
        ValueError: On an unknown loss, ``"derivative"`` with a step, or
            ``"physics"`` without a ``CollocatedResidual``.
    """

    rollout: int
    losses: tuple
    rows: Any

    def __init__(
        self,
        model: LearnedReducedModel,
        rollout: int = 1,
        losses: Sequence[str] = ("latent",),
        rows: Any = None,
    ):
        _check_losses(losses)
        if "derivative" in losses and not model.continuous:
            raise ValueError(
                "the 'derivative' loss reads a right-hand side: use a "
                "LearnedReducedField or a LearnedClosure (a step has none)"
            )
        if "physics" in losses:
            _collocation(model.coders)
        self.rollout = int(rollout)
        self.losses = tuple(losses)
        self.rows = None if rows is None else tuple(int(i) for i in np.asarray(rows))
        r, p = model.n_reduced, model.params_dim
        sizes = [self._size(model, label) for label in self.losses]
        n = len(self.losses)
        super().__init__(
            {"t": 1, "z": r, "mu": p},
            "t_z_mu",
            [model],
            ["vec"] * n,
            sizes,
            [default_pre_processing] * n,
            [default_post_processing] * n,
        )

    def _size(self, model: LearnedReducedModel, label: str) -> int:
        k, r = self.rollout, model.n_reduced
        if label == "latent":
            return k * r
        if label == "decoded":
            m = int(model.basis.n) if self.rows is None else len(self.rows)
            return k * m
        if label == "physics":
            return k * int(_collocation(model.coders).time_maps.shape[0])
        return r

    def compute_ndof(self) -> int:
        """The trainable reals of the model.

        Returns:
            The size of its declared trainable leaves.
        """
        return n_trainable(self.models[0]) if self.models else 0

    def _value(self, label: str, model: LearnedReducedModel, t, z, mu) -> Any:
        """One variable at one input (the model read live from the space)."""
        if label == "derivative":
            return model.field_value(t, z, mu)
        states = model.rollout(t, z, mu, self.rollout)
        if label == "latent":
            return states.reshape(-1)
        if label == "physics":
            return model.physics_rows(t, z, states, mu).reshape(-1)
        times = scimba.xp.reshape(t, ()) + model.dt * scimba.xp.arange(
            1, self.rollout + 1
        )
        dofs = scimba.vmap(lambda s, tt: model.decode_dofs(s, mu, tt))(states, times)
        if self.rows is not None:
            dofs = scimba.xp.take(dofs, scimba.xp.asarray(self.rows), axis=1)
        return dofs.reshape(-1)

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """One ``ParamVecFunction`` of ``(t, z, mu)`` per loss.

        Returns:
            The variables, in the order of ``losses``.
        """
        out = []
        for label, size in zip(self.losses, self.size_models):

            def fn(space, t, z, mu, _label=label):
                return space._value(_label, space.models[0], t, z, mu)

            out.append(ParamVecFunction(size, self.dims, fn, self.model_type))
        return tuple(out)

    def learned_model(self) -> LearnedReducedModel:
        """The (trained) model.

        Returns:
            ``models[0]``.
        """
        return self.models[0]


class LatentLossResidual(DataResidual):
    """A data residual reading one variable of a :class:`LearnedROMSpace`.

    Args:
        size: The size of the variable.
        data: ``(t, z, mu, target)`` (the inputs of ``model_type``, then the target).
        index: The variable's position (the loss's position in ``losses``).
        model_type: The space's inputs (``"t_z_mu"``; ``"u_z"`` for the coders
            of ``rom/training.py``).
    """

    index: int

    def __init__(self, size: int, data: tuple, index: int, model_type: str = "t_z_mu"):
        super().__init__(size, model_type, data=data, batchable_args=True)
        self.index = int(index)

    def construct_residual(self, *variables: Any) -> Any:
        """The variable of this loss.

        Args:
            *variables: The space's variables.

        Returns:
            ``variables[index]``.
        """
        return variables[self.index]


def learned_rom_projector(
    model: LearnedReducedModel,
    data: dict,
    rollout: int = 1,
    rows: Any = None,
    optimizer: str = "ENG",
    **kwargs: Any,
) -> Any:
    """The ``Projector`` of the losses in ``data`` on :class:`LearnedROMSpace`.

    The losses are data residuals of an ``AbstractPhysicalModel`` (the idiom
    of ``numerical_solvers.sample_fits.project_values``); their weights and
    the optimiser's settings go to the ``Projector`` (``weights={label: [...]}``).

    Args:
        model: The :class:`LearnedReducedModel` (the starting point).
        data: :func:`learned_rom_data`'s dict (its keys are the losses).
        rollout: ``k``.
        rows: The decoded rows (as given to :func:`learned_rom_data`).
        optimizer: A ``Projector`` optimiser name (``"ENG"`` by default).
        **kwargs: Passed to the ``Projector``.

    Returns:
        The ``Projector`` (``.space`` is the :class:`LearnedROMSpace`).
    """
    space = LearnedROMSpace(model, rollout, tuple(data), rows)
    return data_projector(space, data, optimizer, **kwargs)


def data_projector(
    space: Any, data: dict, optimizer: str = "ENG", **kwargs: Any
) -> Any:
    """The ``Projector`` of data residuals, one per variable of ``space``.

    ``data[label]`` holds the inputs of ``space.model_type`` then the target;
    the labels are in the order of the space's variables. The samplers only
    carry the data (``project_learned`` never draws collocation points).

    Args:
        space: An approximation space (:class:`LearnedROMSpace`, or
            ``rom.training.CoderSpace``).
        data: ``{label: (inputs..., target)}``.
        optimizer: A ``Projector`` optimiser name (``"ENG"`` by default).
        **kwargs: Passed to the ``Projector``.

    Returns:
        The ``Projector``.
    """
    from scimba_jax.nonlinear_approximation.integration.data_sampler import (
        DataSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        TensorizedSampler,
        UniformTimeSampler,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (  # noqa: E501
        UniformParametricSampler,
    )
    from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
        Projector,
    )
    from scimba_jax.physical_models.abstract_physical_model import (
        AbstractPhysicalModel,
    )

    losses = tuple(data)
    model_type = space.model_type
    pde = AbstractPhysicalModel(time_domain=(0.0, 1.0))
    for index, label in enumerate(losses):
        pde.add_data_residual(
            label,
            LatentLossResidual(
                space.size_models[index], data[label], index, model_type
            ),
        )
    samplers = [
        UniformTimeSampler((0.0, 1.0))
        if name == "t"
        else UniformParametricSampler([(0.0, 1.0)] * int(space.dims[name]))
        for name in model_type.split("_")
    ]
    sampler = TensorizedSampler(
        samplers,
        model_type=model_type,
        bc=False,
        ic=False,
        domain_vars=[],
        data_samplers={label: DataSampler(data[label]) for label in losses},
    )
    return Projector(pde, space, sampler, optimizer=optimizer, **kwargs)


def _n_samples(projector: Any) -> dict:
    return {
        label: int(res.data_vals[0].shape[0])
        for label, res in projector.model.data_residuals.items()
    }


def learned_losses(projector: Any) -> dict:
    """The losses of the projector's current space on all its data (one evaluation).

    Args:
        projector: :func:`learned_rom_projector`'s.

    Returns:
        The ``Projector``'s loss dict (``"total"`` and one entry per label).
    """
    _, sample = projector.sample_all_vars(
        scimba.random.key(0), 0, 0, 0, _n_samples(projector)
    )
    return projector.evaluate_losses(projector.space, sample)


def project_learned(
    projector: Any, n_epochs: int, key: Any = None, start: Any = None
) -> tuple:
    """Train by ``Projector.project_scan`` on all the data (no resampling).

    One ``Projector`` is one compiled training: a second call on it (more
    epochs of the same count, or ``start=`` other weights of the same
    structure) compiles nothing; a new ``Projector`` compiles again.

    Args:
        projector: :func:`learned_rom_projector`'s (or ``coder_projector``'s).
        n_epochs: The optimiser's steps.
        key: The random key (``key(0)`` if None).
        start: A model of the same structure to start from (its weights), or
            None for the projector's current one.

    Returns:
        ``(model, projector)``: the trained :class:`LearnedReducedModel` (the
        best epoch) and the trained ``Projector`` (its loss history).
    """
    key = scimba.random.key(0) if key is None else key
    if start is not None:
        space = copy.copy(projector.space)
        space.models = [start]
        projector = copy.copy(projector)
        projector.space = space
    _, projector = projector.project_scan(
        key,
        projector.space,
        int(n_epochs),
        n_colloc=0,
        n_bc_colloc=0,
        n_ic_colloc=0,
        n_dl_colloc=_n_samples(projector),
        resample=False,
    )
    return projector.space.learned_model(), projector
