"""A reduced model wrapped as a neural operator (skeleton of plan 3.4, phase T1).

:class:`ReducedPhysicNO` is an ``AbstractPhysicNO`` made of a time
:class:`~scimba_jax.rom.dynamics.ReducedModel`: the encoder / propagator /
decoder movements are the ROM's, handed as they are to
``PhysicNOApproximationSpace`` and the batched projectors. The code of a
problem is ``alpha = [state, mu]`` (the propagator and the decoder need ``mu``
for the lifting and the field).

``rom_coders="outside"``: encoder = initial DOFs then ROM encode (``alpha =
[z0, mu]``); propagator = the reduced flow; decoder = ROM decode (``Phi z +
lifting``) then the high-fidelity decoder (DOFs to the field at ``x``).
``"inside"``: the encoder and the decoder are the high-fidelity method's only
(``alpha = [u0 DOFs, mu]``); the ROM encode, flow and decode sit inside the
propagator. For the same weights both cuts give the same field.
``use_propagator=False`` skips the flow (``decode(encode(u))``); it is static:
the program has no scan. ``trainable`` is the gate of the learned slots
(phase T3): a true slot needs a
:class:`~scimba_jax.rom.learned_dynamics.LearnedReducedModel` as ``rom`` (its
propagator; the encoder / decoder networks of its manifold coders); a false
slot of such a model is frozen (``trainable(x, False)``). A projected model
has no learned slot and refuses a true one.
"""

from __future__ import annotations

from typing import Any, Callable

import scimba
from scimba_jax.neural_operator.discrete_no.abstract_neural_operator import (
    AbstractNeuralOperator,
)
from scimba_jax.neural_operator.physic_no.abstract_physic_no import AbstractPhysicNO
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.ode_approx.symplec_discrete_ode_nets import (
    DegenerateVariationalIntegratorFlow,
)
from scimba_jax.rom.dynamics import ReducedModel
from scimba_jax.rom.learned_dynamics import LearnedReducedModel
from scimba_jax.rom.time_scheme import ReducedTimeScheme
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

__all__ = [
    "ReducedOperator",
    "ReducedPhysicNO",
    "ReducedSolveOperator",
    "ReducedSolvePhysicNO",
]

#: The three movements a trainable gate names.
SLOTS = ("encoder", "propagator", "decoder")

#: The cuts of the ROM coders.
CODERS = ("outside", "inside")


def _gate(trainable: dict | None, learned: bool = False) -> tuple:
    """The trainable gate as a sorted tuple of items (static).

    A true slot needs a learned model (``learned``); otherwise it is refused.
    """
    gate = {slot: False for slot in SLOTS}
    for key, value in (trainable or {}).items():
        if key not in SLOTS:
            raise ValueError(f"trainable has no slot {key!r}: {SLOTS}")
        if value and not learned:
            raise NotImplementedError(
                f"trainable[{key!r}]=True: a projected model has no learned slot "
                "(T3: give rom=LearnedReducedModel(...), e.g. rom.learned(...))"
            )
        gate[key] = bool(value)
    return tuple(sorted(gate.items()))


def _check_refit(choice: str) -> str:
    if choice != "off" and not choice.startswith("refit_every("):
        raise ValueError(
            f"hyper_reduction_training={choice!r}: 'off' or 'refit_every(k)'"
        )
    return choice


class ReducedPhysicNO(AbstractPhysicNO):
    """A time ``ReducedModel`` as a ``PhysicNO``: the field at ``t0 + n_steps dt``.

    Args:
        rom: The time :class:`~scimba_jax.rom.dynamics.ReducedModel`, or a
            :class:`~scimba_jax.rom.learned_dynamics.LearnedReducedModel` (its
            coders and its learned propagator; ``flow_cls`` None).
        flow_cls: The ``ode_approx`` flow class advancing the reduced model
            (``Rk4Flow``, ``ImplicitEulerFlow``, ``ImexEulerFlow``,
            ``VerletFlowSep``...), or ``ReducedTimeScheme`` (then
            ``flow_options`` are its ``projection`` and ``n_iter``); built
            inside the propagator from ``rom`` (so the field is held once).
            None for a learned model (it carries its flow).
        dt: The time step of the flow (a learned model's own ``dt``).
        n_steps: The number of reduced steps of the propagator (static).
        mu_of: ``pde -> mu`` (a stable function): the parameter of a problem.
        rom_coders: ``"outside"`` or ``"inside"``.
        use_propagator: ``False``: no flow, ``decode(encode(u0))``.
        trainable: ``{"encoder", "propagator", "decoder": bool}``; a true slot
            needs a learned model.
        hyper_reduction_training: ``"off"`` or ``"refit_every(k)"`` (recorded).
        flow_options: Extra constructor arguments of the flow.

    Raises:
        ValueError: On an unknown cut, slot or refit rule; for a learned model,
            a ``flow_cls`` or a ``dt`` other than its own.
    """

    n_steps: int

    def __init__(
        self,
        rom: ReducedModel,
        flow_cls: type,
        dt: float,
        n_steps: int,
        mu_of: Callable,
        rom_coders: str = "outside",
        use_propagator: bool = True,
        trainable: dict | None = None,
        hyper_reduction_training: str = "off",
        flow_options: dict | None = None,
    ):
        if rom_coders not in CODERS:
            raise ValueError(f"rom_coders={rom_coders!r}: pick one of {CODERS}")
        learned = isinstance(rom, LearnedReducedModel)
        gate = _gate(trainable, learned)
        if learned:
            if flow_cls is not None:
                raise ValueError(
                    "a LearnedReducedModel carries its propagator: flow_cls=None"
                )
            if float(dt) != float(rom.dt):
                raise ValueError(
                    f"dt={float(dt)} is not the learned model's dt={float(rom.dt)}"
                )
            rom = rom.gated(**dict(gate))
        size = int(rom.basis.spaces[0].nb_variables)
        super().__init__(
            model_type="x",
            model_size=size,
            type_model="scalar" if size == 1 else "vec",
        )
        self.rom = rom
        self.flow_cls = flow_cls
        self.dt = scimba.xp.asarray(dt, dtype=float)
        self.n_steps = int(n_steps)
        self.mu_of = mu_of
        self.rom_coders = rom_coders
        self.use_propagator = bool(use_propagator)
        self.trainable_gate = gate
        self.hyper_reduction_training = _check_refit(hyper_reduction_training)
        self.flow_options = tuple(sorted((flow_options or {}).items()))

    # -- pieces ---------------------------------------------------------------
    def _split(self, code: NDARRAY_TYPE) -> tuple:
        """``(state, mu)`` of a code ``[state, mu]``."""
        p = self.rom.params_dim
        return code[:-p], code[-p:]

    def _hf_space(self) -> Any:
        return self.rom.basis.spaces[0]

    def _advance(
        self, z0: NDARRAY_TYPE, mu: NDARRAY_TYPE, keep: Any = "last"
    ) -> NDARRAY_TYPE:
        """The reduced flow, ``n_steps`` steps of the single rollout engine.

        ``keep="last"``: the final state ``(r,)``; ``"all"`` or an int ``k``:
        the states after every (k-th) step, ``(n_steps // k, r)``, the start
        excluded.
        """
        options = dict(self.flow_options)
        if isinstance(self.rom, LearnedReducedModel):
            step = self.rom.step()
        elif self.flow_cls is ReducedTimeScheme:
            step = ReducedTimeScheme(self.rom, self.dt, **options)
        else:
            if issubclass(self.flow_cls, DegenerateVariationalIntegratorFlow):
                raise NotImplementedError(
                    "the two-step window of the DVI is not a one-state propagator"
                )
            step = self.rom.step(self.rom.flow(self.flow_cls, self.dt, **options))
        t0 = scimba.xp.asarray([self.rom.t0], dtype=float)
        if keep == "last":
            return rollout_steps(step, z0, t0, self.dt, self.n_steps, mu, keep="last")
        return rollout_steps(
            step, z0, t0, self.dt, self.n_steps, mu, keep=keep, first=False
        )

    def kept_times(self, keep: Any = "last") -> NDARRAY_TYPE:
        """The times of the states a rollout keeps.

        Args:
            keep: As :meth:`discrete_operator`.

        Returns:
            ``(K,)``: ``t0 + k dt (1, ..., K)`` (``K = 1`` for ``"last"``).
        """
        stride = _stride(keep, self.n_steps)
        count = self.n_steps // stride
        return self.rom.t0 + self.dt * stride * scimba.xp.arange(1, count + 1)

    # -- the three movements --------------------------------------------------
    def encoder(self, pde: Any) -> NDARRAY_TYPE:
        """The code of a problem: its initial state (reduced or not) and ``mu``.

        Args:
            pde: A problem carrying its parameter (see ``mu_of``).

        Returns:
            ``[z0, mu]`` (outside) or ``[u0 DOFs, mu]`` (inside).
        """
        mu = self.mu_of(pde)
        u0 = self.rom.initial_dofs(mu)
        state = self.rom.encode(u0, mu) if self.rom_coders == "outside" else u0
        return scimba.xp.concatenate([state, mu])

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The reduced flow (outside), or ROM encode, flow, ROM decode (inside).

        Args:
            alpha: What :meth:`encoder` returned.

        Returns:
            ``beta``, of the same layout as ``alpha``.
        """
        state, mu = self._split(alpha)
        if self.rom_coders == "outside":
            if self.use_propagator:
                state = self._advance(state, mu)
            return scimba.xp.concatenate([state, mu])
        z0 = self.rom.encode(state, mu)
        z = self._advance(z0, mu) if self.use_propagator else z0
        return scimba.xp.concatenate([self.rom.decode_dofs(z, mu), mu])

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The field at a point: ROM decode (outside), then the high-fidelity one.

        Args:
            beta: What :meth:`propagator` returned.
            *args: The point ``x`` first.

        Returns:
            ``(nb_variables,)``.
        """
        state, mu = self._split(beta)
        dofs = (
            self.rom.decode_dofs(state, mu) if self.rom_coders == "outside" else state
        )
        space = self._hf_space()
        evaluate = type(space)._classical_local_evaluate_pure
        return evaluate(space, dofs.reshape(space.dofsl.shape), args[0])

    def ndof(self) -> int:
        """The trainable reals of the slots the gate opens (0: a projected model).

        Returns:
            The count.
        """
        if isinstance(self.rom, LearnedReducedModel):
            return n_trainable(self.rom)
        return 0

    def _width(self) -> int:
        n = (
            self.rom.n_reduced
            if self.rom_coders == "outside"
            else int(self.rom.basis.n)
        )
        return n + self.rom.params_dim

    def alpha_shape(self) -> tuple[int, ...]:
        """The shape of the code.

        Returns:
            ``(n + p,)`` (outside) or ``(N + p,)`` (inside).
        """
        return (self._width(),)

    def beta_shape(self) -> tuple[int, ...]:
        """The shape of the propagated code.

        Returns:
            Same as :meth:`alpha_shape`.
        """
        return (self._width(),)

    def discrete_operator(self, keep: Any = "last") -> "ReducedOperator":
        """The same reduced model as an operator between discrete functions.

        Args:
            keep: ``"last"`` (the DOFs at ``t0 + n_steps dt``), ``"all"`` (the
                decoded trajectory, every step) or an int ``k`` (every k-th
                step; ``k`` divides ``n_steps``): a trajectory loss for the
                ``DiscreteBatchedProjector``.

        Returns:
            The :class:`ReducedOperator` (for ``DiscreteBatchedProjector``).
        """
        return ReducedOperator(self, keep)


def _stride(keep: Any, n_steps: int) -> int:
    """The stride of a ``keep`` rule (``"last"``: ``n_steps``), or a refusal."""
    if keep == "last":
        return int(n_steps)
    if keep == "all":
        return 1
    if isinstance(keep, str) or int(keep) < 1 or int(n_steps) % int(keep):
        raise ValueError(
            f"keep={keep!r}: 'last', 'all' or an int k dividing n_steps={n_steps}"
        )
    return int(keep)


class ReducedOperator(AbstractNeuralOperator):
    """``(u0 DOFs, mu) -> DOFs at t0 + n_steps dt`` (or the kept trajectory).

    The same movements and cut as the :class:`ReducedPhysicNO` it wraps. With
    ``keep`` other than ``"last"`` the output is the decoded rollout ``(K,
    N)``, the states after every (k-th) step: the loss of a
    ``DiscreteBatchedProjector`` on FOM trajectories is then the error of the
    whole decoded ROM trajectory (end-to-end training through the reduced time
    integration).

    Args:
        no: The :class:`ReducedPhysicNO`.
        keep: ``"last"``, ``"all"`` or an int ``k`` dividing ``n_steps``.

    Raises:
        ValueError: On a bad ``keep``, or a trajectory without propagator.
    """

    keep: Any

    def __init__(self, no: ReducedPhysicNO, keep: Any = "last"):
        _stride(keep, no.n_steps)
        if keep != "last" and not no.use_propagator:
            raise ValueError(
                "keep= other than 'last' is a rollout: use_propagator=False has none"
            )
        self.no = no
        self.keep = keep

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """Advance one initial state.

        Args:
            u: ``(N,)``, the high-fidelity DOFs of the initial state.
            mu: ``(p,)``, the parameter.

        Returns:
            ``(N,)``, or ``(K, N)`` for a kept trajectory.
        """
        no = self.no
        state = no.rom.encode(u, mu)
        if self.keep == "last":
            z = no._advance(state, mu) if no.use_propagator else state
            return no.rom.decode_dofs(z, mu)
        states = no._advance(state, mu, self.keep)
        times = no.kept_times(self.keep)
        return scimba.vmap(lambda s, t: no.rom.decode_dofs(s, mu, t))(states, times)


def _manifold_of(rom: Any) -> Any:
    """The trial manifold of an elliptic model (the basis' linear one by default)."""
    from scimba_jax.rom.manifold.linear import LinearManifold

    manifold = getattr(rom, "manifold", None)
    return LinearManifold(rom.basis) if manifold is None else manifold


class ReducedSolvePhysicNO(AbstractPhysicNO):
    """An elliptic reduced model as a ``PhysicNO``: the field of the solve for ``mu``.

    ``rom`` is a ``LinearROM`` or a ``NonlinearROM`` (on a basis or on a trial
    manifold). The code is ``alpha = [state, mu]``. Encoder: the guess
    ``guess_of(mu)`` (full DOFs, the lifting by default) and, outside, its ROM
    encode ``z0``. Propagator: the reduced solve from ``z0`` (the data of the
    problem are ``mu``: the ROM encoder only gives the starting point).
    Decoder: ``lifting + decode(z)`` then the high-fidelity decoder. Same
    ``"outside"`` / ``"inside"`` cuts, static ``use_propagator`` and
    ``trainable`` gate (all false: the learned slots are phase T3) as
    :class:`ReducedPhysicNO`.

    Args:
        rom: The elliptic reduced model.
        mu_of: ``pde -> mu`` (a stable function), ``(params_dim,)``.
        params_dim: The size of ``mu``.
        rom_coders: ``"outside"`` or ``"inside"``.
        use_propagator: ``False``: no solve, ``decode(encode(guess))``.
        trainable: ``{"encoder", "propagator", "decoder": bool}`` (all false).
        hyper_reduction_training: ``"off"`` or ``"refit_every(k)"`` (recorded).
        guess_of: ``mu -> (N,)`` full DOFs of the initial guess (a stable
            function); the lifting if None.

    Raises:
        ValueError: On an unknown cut, slot or refit rule.
    """

    def __init__(
        self,
        rom: Any,
        mu_of: Callable,
        params_dim: int,
        rom_coders: str = "outside",
        use_propagator: bool = True,
        trainable: dict | None = None,
        hyper_reduction_training: str = "off",
        guess_of: Callable | None = None,
    ):
        if rom_coders not in CODERS:
            raise ValueError(f"rom_coders={rom_coders!r}: pick one of {CODERS}")
        size = int(rom.basis.spaces[0].nb_variables)
        super().__init__(
            model_type="x",
            model_size=size,
            type_model="scalar" if size == 1 else "vec",
        )
        self.rom = rom
        self.mu_of = mu_of
        self.params_dim = int(params_dim)
        self.rom_coders = rom_coders
        self.use_propagator = bool(use_propagator)
        self.trainable_gate = _gate(trainable)
        self.hyper_reduction_training = _check_refit(hyper_reduction_training)
        self.guess_of = guess_of

    # -- ROM coders -----------------------------------------------------------
    def guess_dofs(self, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The full DOFs of the initial guess.

        Args:
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        if self.guess_of is None:
            return self.rom.lifting(mu)
        return self.guess_of(mu)

    def encode(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The ROM encode of full DOFs: ``encode(u - lifting)``.

        Args:
            u: ``(N,)``.
            mu: The parameter.

        Returns:
            ``(r,)``.
        """
        return _manifold_of(self.rom).encode(u - self.rom.lifting(mu), mu)

    def decode_dofs(self, z: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The ROM decode to full DOFs: ``lifting + decode(z)``.

        Args:
            z: ``(r,)``.
            mu: The parameter.

        Returns:
            ``(N,)``.
        """
        return self.rom.lifting(mu) + _manifold_of(self.rom).decode(z, mu)

    def _solve(self, z0: NDARRAY_TYPE, mu: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The reduced solve from ``z0`` (``solve_with_implicit_diff``)."""
        return self.rom.solve_pure(mu, z0)[0]

    # -- the three movements --------------------------------------------------
    def _split(self, code: NDARRAY_TYPE) -> tuple:
        return code[: -self.params_dim], code[-self.params_dim :]

    def encoder(self, pde: Any) -> NDARRAY_TYPE:
        """The code of a problem: its guess (reduced or not) and ``mu``.

        Args:
            pde: A problem carrying its parameter (see ``mu_of``).

        Returns:
            ``[z0, mu]`` (outside) or ``[guess DOFs, mu]`` (inside).
        """
        mu = self.mu_of(pde)
        guess = self.guess_dofs(mu)
        state = self.encode(guess, mu) if self.rom_coders == "outside" else guess
        return scimba.xp.concatenate([state, mu])

    def propagator(self, alpha: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The reduced solve (outside), or ROM encode, solve, ROM decode (inside).

        Args:
            alpha: What :meth:`encoder` returned.

        Returns:
            ``beta``, of the same layout as ``alpha``.
        """
        state, mu = self._split(alpha)
        if self.rom_coders == "outside":
            if self.use_propagator:
                state = self._solve(state, mu)
            return scimba.xp.concatenate([state, mu])
        z0 = self.encode(state, mu)
        z = self._solve(z0, mu) if self.use_propagator else z0
        return scimba.xp.concatenate([self.decode_dofs(z, mu), mu])

    def decoder(self, beta: NDARRAY_TYPE, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        """The field at a point: ROM decode (outside), then the high-fidelity one.

        Args:
            beta: What :meth:`propagator` returned.
            *args: The point ``x`` first.

        Returns:
            ``(nb_variables,)``.
        """
        state, mu = self._split(beta)
        dofs = self.decode_dofs(state, mu) if self.rom_coders == "outside" else state
        space = self.rom.basis.spaces[0]
        evaluate = type(space)._classical_local_evaluate_pure
        return evaluate(space, dofs.reshape(space.dofsl.shape), args[0])

    def ndof(self) -> int:
        """The trainable reals: none in M1.

        Returns:
            0.
        """
        return 0

    def _width(self) -> int:
        n = (
            self.rom.n_reduced
            if self.rom_coders == "outside"
            else int(self.rom.basis.n)
        )
        return n + self.params_dim

    def alpha_shape(self) -> tuple[int, ...]:
        """The shape of the code.

        Returns:
            ``(r + p,)`` (outside) or ``(N + p,)`` (inside).
        """
        return (self._width(),)

    def beta_shape(self) -> tuple[int, ...]:
        """The shape of the propagated code.

        Returns:
            Same as :meth:`alpha_shape`.
        """
        return (self._width(),)

    def discrete_operator(self) -> "ReducedSolveOperator":
        """The same reduced model as an operator between discrete functions.

        Returns:
            The :class:`ReducedSolveOperator`.
        """
        return ReducedSolveOperator(self)


class ReducedSolveOperator(AbstractNeuralOperator):
    """``(guess DOFs, mu) -> DOFs of the reduced solve`` for one sample.

    Args:
        no: The :class:`ReducedSolvePhysicNO`.
    """

    def __init__(self, no: ReducedSolvePhysicNO):
        self.no = no

    def __call__(self, u: NDARRAY_TYPE, mu: NDARRAY_TYPE | None = None) -> NDARRAY_TYPE:
        """The solve for ``mu`` started from the encoded guess ``u``.

        Args:
            u: ``(N,)``, the full DOFs of the guess.
            mu: ``(p,)``, the parameter.

        Returns:
            ``(N,)``.
        """
        no = self.no
        state = no.encode(u, mu)
        z = no._solve(state, mu) if no.use_propagator else state
        return no.decode_dofs(z, mu)
