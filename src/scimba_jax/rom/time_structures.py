"""Structured reduced models of phase T2: energy, Hamiltonian, phase-space steps.

A structured model is not a new time integrator: it hands the reduced energy
or Hamiltonian to the vector field spaces and flows of ``ode_approx``
(``GradientFlowVectorFieldSpace``, ``HamiltonianVectorFieldSpace``,
``VerletFlowSep``, ``DegenerateVariationalIntegratorFlow``...).

:class:`ReducedEnergy` is the scalar those spaces differentiate. It is the
potential of the hyper-reduced Galerkin residual ``g(z) = Phi^T R``, by a line
integral over the sampled entities: for a variational problem ``R = grad E`` an
entity-wise weighted sum is the gradient of the weighted energy, so
nonnegative weights give an energy whose gradient flow decreases it. The field
is the gradient of this scalar, never a separately hyper-reduced field.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import scimba
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import _make_paramfunc
from scimba_jax.ode_approx.vector_fields import (
    GradientFlowVectorFieldSpace,
    HamiltonianVectorFieldSpace,
    NonCanonicalHamiltonianVectorFieldSpace,
    _signature,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

__all__ = [
    "CanonicalVectorPotential",
    "DVIStep",
    "PhaseHamiltonian",
    "PhasePotentials",
    "PhaseStep",
    "ReducedEnergy",
    "ReducedGradientFlowSpace",
    "ReducedHamiltonianSpace",
    "ReducedNonCanonicalSpace",
    "ReducedPotentials",
    "canonical_matrix",
]


def canonical_matrix(n: int) -> Any:
    """The canonical symplectic matrix ``J_r = [[0, I], [-I, 0]]`` (``n`` even).

    Args:
        n: The size, even.

    Returns:
        ``(n, n)``.

    Raises:
        ValueError: For an odd size.
    """
    if n % 2:
        raise ValueError(f"a canonical Hamiltonian system has an even size, got {n}")
    h = n // 2
    eye = scimba.xp.eye(h)
    zero = scimba.xp.zeros((h, h))
    return scimba.xp.block([[zero, eye], [-eye, zero]])


class ReducedEnergy(ScimbaPytree):
    """``E_r(t, z, mu) = int_0^1 <S g(t, s z, mu), z> ds``, shape ``(1,)``.

    ``g`` is the hyper-reduced Galerkin residual of the reduced field
    (``field.residual``), ``S`` the identity (a gradient flow, ``grad E_r =
    g``) or the canonical ``J_r`` (a Hamiltonian system, ``grad H_r = J_r g``,
    ``z' = -g``). The integral is a Gauss rule: exact when ``g`` is a
    polynomial of degree ``<= 2 n_nodes - 1`` in ``z`` (``n_nodes = 3``: the
    cubic reaction and quartic energy of the tests). Differentiable in every
    argument (the line integral is plain autodiff); the potential exists when
    the Jacobian of ``S g`` is symmetric, which :meth:`defect` measures.

    Args:
        field: The reduced vector field (``ReducedVectorField``), read through
            its ``residual``.
        rotation: ``S``, ``(n, n)``, or None (the identity).
        n_nodes: Number of Gauss nodes on ``[0, 1]``.
    """

    def __init__(self, field: Any, rotation: Any = None, n_nodes: int = 3):
        x, w = np.polynomial.legendre.leggauss(int(n_nodes))
        self.field = field
        self.rotation = rotation
        self.nodes = scimba.xp.asarray(0.5 * (x + 1.0))
        self.weights = scimba.xp.asarray(0.5 * w)

    def gradient(self, t: Any, z: Any, mu: Any) -> Any:
        """``S g(t, z, mu)``, the gradient of the energy.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        g = self.field.residual(t, z, mu)
        return g if self.rotation is None else self.rotation @ g

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The energy difference ``E_r(z) - E_r(0)``.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(1,)``.
        """
        values = scimba.vmap(lambda s: self.gradient(t, s * z, mu) @ z)(self.nodes)
        return (self.weights @ values)[None]

    def defect(self, t: Any, z: Any, mu: Any) -> Any:
        """The relative asymmetry of the Jacobian of ``S g`` (0 for a potential).

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            A scalar.
        """
        jac = scimba.jacfwd(lambda x: self.gradient(t, x, mu))(z)
        scale = scimba.xp.maximum(scimba.xp.linalg.norm(jac), 1e-300)
        return scimba.xp.linalg.norm(jac - jac.T) / scale


class PhaseHamiltonian(ScimbaPytree):
    """``H(t, q, p, mu) = E_r(t, [q; p], mu)`` for the phase-space flows (``(1,)``).

    Args:
        energy: The :class:`ReducedEnergy` (rotation ``J_r``).
    """

    def __init__(self, energy: Any):
        self.energy = energy

    def __call__(self, t: Any, q: Any, p: Any, mu: Any) -> Any:
        """The Hamiltonian at ``(q, p)``.

        Args:
            t: The time.
            q: ``(n/2,)``.
            p: ``(n/2,)``.
            mu: The parameter.

        Returns:
            ``(1,)``.
        """
        return self.energy(t, scimba.xp.concatenate([q, p]), mu)


class PhasePotentials(ScimbaPytree):
    """``[K(p), U(q)]`` with ``H = K(p) + U(q)``, read off one reduced energy.

    ``K(p) = E_r([0; p])`` and ``U(q) = E_r([q; 0])``: the two restrictions of the
    same potential (exact when the Hamiltonian is separable, which
    :meth:`ReducedModel.separability_defect` measures).

    Args:
        energy: The :class:`ReducedEnergy` (rotation ``J_r``).
    """

    def __init__(self, energy: Any):
        self.energy = energy

    def __call__(self, t: Any, q: Any, p: Any, mu: Any) -> Any:
        """``[K, U]``.

        Args:
            t: The time.
            q: ``(n/2,)``.
            p: ``(n/2,)``.
            mu: The parameter.

        Returns:
            ``(2,)``.
        """
        kinetic = self.energy(t, scimba.xp.concatenate([0.0 * q, p]), mu)
        potential = self.energy(t, scimba.xp.concatenate([q, 0.0 * p]), mu)
        return scimba.xp.concatenate([kinetic, potential])


class PhaseStep(ScimbaPytree):
    """``step(t, [q; p], mu)`` of a phase-space flow (q and p kept separate inside).

    Args:
        flow: A time-dependent flow of ``symplec_discrete_ode_nets``
            (``VerletFlowSep``...).
    """

    def __init__(self, flow: Any):
        self.flow = flow

    def __call__(self, t: Any, state: Any, mu: Any) -> Any:
        """One step.

        Args:
            t: The time, a one-entry array.
            state: ``(n,)``, ``[q; p]``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        h = state.shape[0] // 2
        return self.flow.step(self.flow, t, state[:h], state[h:], mu)


class CanonicalVectorPotential(ScimbaPytree):
    """``A(z) = b + gauge a``, the canonical vector potential of ``z = [a; b]``.

    ``L = A(z) . a' - H`` has the canonical equations ``a' = dH/db``,
    ``b' = -dH/da`` for every ``gauge`` (``gauge a`` is the differential of
    ``gauge |a|^2 / 2``, a gauge change); the discrete variational integrator
    needs a nonzero gauge (its initial guess inverts ``dA/da``).

    Args:
        gauge: The gauge coefficient.
    """

    def __init__(self, gauge: float = 0.0):
        self.gauge = float(gauge)

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The potential.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n/2,)``.
        """
        h = z.shape[0] // 2
        return z[h:] + self.gauge * z[:h]


class MinusVectorPotential(ScimbaPytree):
    """``phi(z) = -[A(z); 0]``, the 1-form of the non-canonical field space.

    ``NonCanonicalHamiltonianVectorFieldSpace`` writes ``F = W^-1 grad H`` with
    ``W = d phi - d phi^T``, the opposite sign of the Lagrangian ``A . a' - H``.

    Args:
        theta: The vector potential, a callable ``(t, z, mu) -> (n/2,)``.
    """

    def __init__(self, theta: Any):
        self.theta = theta

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """The 1-form.

        Args:
            t: The time.
            z: ``(n,)``.
            mu: The parameter.

        Returns:
            ``(n,)``.
        """
        a = self.theta(t, z, mu)
        return -scimba.xp.concatenate([a, 0.0 * a])


class ReducedPotentials(ScimbaPytree):
    """What ``DegenerateVariationalIntegratorFlow`` reads: ``(A, H)`` in ``(q, p)``.

    A stand-in for the flow's ``potentials_hamiltonian_space``: the model type
    and ``create_variables``; the functions read ``theta`` and the energy live
    from this object (leaves traced, nothing baked in). Autonomous: the
    flow's time-dependent path is not exercised by ``ode_approx``, so the
    energy is read at the fixed time ``t0``.

    Args:
        theta: The vector potential ``(t, z, mu) -> (n/2,)``.
        energy: The Hamiltonian ``(t, z, mu) -> (1,)``.
        n: The reduced size (even).
        params_dim: The size of ``mu``.
        t0: The time the potentials are read at.
    """

    model_type = "q_p_mu"

    def __init__(
        self, theta: Any, energy: Any, n: int, params_dim: int, t0: float = 0.0
    ):
        self.theta = theta
        self.energy = energy
        self.n = int(n)
        self.params_dim = int(params_dim)
        self.t0 = float(t0)

    def create_variables(self) -> tuple:
        """``(A, H)`` as ParamFunctions of ``(q, p, mu)``.

        Returns:
            ``(theta_pf, h_pf)``.
        """
        h = self.n // 2
        dims = {"q": h, "p": h, "mu": self.params_dim}

        def a_fn(model: Any, q: Any, p: Any, mu: Any) -> Any:
            t = scimba.xp.asarray([model.t0], dtype=q.dtype)
            return model.theta(t, scimba.xp.concatenate([q, p]), mu)

        def h_fn(model: Any, q: Any, p: Any, mu: Any) -> Any:
            t = scimba.xp.asarray([model.t0], dtype=q.dtype)
            return model.energy(t, scimba.xp.concatenate([q, p]), mu)[0]

        return (
            ParamVecFunction(h, dims, a_fn, "q_p_mu"),
            ParamScalarFunction(dims, h_fn, "q_p_mu"),
        )

    def ndof(self) -> int:
        """The trainable reals (none: analytic potentials).

        Returns:
            0.
        """
        return 0


class DVIStep(ScimbaPytree):
    """``step(t, [q; p; qm; pm], mu)`` of the discrete variational integrator.

    The state is the two-step window; one step returns ``[q+; p+; q; p]``.

    Args:
        flow: An autonomous ``DegenerateVariationalIntegratorFlow``.
    """

    def __init__(self, flow: Any):
        self.flow = flow

    def __call__(self, t: Any, window: Any, mu: Any) -> Any:
        """One step of the window.

        Args:
            t: The time, a one-entry array.
            window: ``(2 n,)`` with ``n = 2 (n/2)``: ``[q, p, qm, pm]``.
            mu: The parameter.

        Returns:
            The shifted window.
        """
        h = window.shape[0] // 4
        q, p, qm, pm = (window[i * h : (i + 1) * h] for i in range(4))
        out = self.flow.step(self.flow, q, p, qm, pm, mu)
        return scimba.xp.concatenate([out, q, p])


class _DerivedFunctions:
    """The ParamFunctions a vector field space derives (``aux_data``): equal to any.

    A space builds ``E``, ``G``, ``H``... (``ParamFunction`` objects with
    closures, compared by identity) from its other fields alone, which sit in
    the ``aux_data`` themselves: two spaces built alike compute the same
    function, so they must not make their treedefs differ (a rebuilt model
    would recompile). Same contract as ``_DerivedStep`` of ``ode_approx``.

    Args:
        functions: ``{name: ParamFunction or None}``.
    """

    __slots__ = ("functions",)

    def __init__(self, functions: dict):
        self.functions = functions

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _DerivedFunctions)

    def __hash__(self) -> int:
        return 0


class _ValueEqualSpace:
    """Mixin: the derived ParamFunctions of an ``ode_approx`` space, held by value."""

    _DERIVED: tuple = ()

    def tree_flatten(self) -> tuple:
        """The ScimbaPytree flatten, the derived functions held by value-equal holder.

        Returns:
            The children and the auxiliary data.
        """
        children, aux = super().tree_flatten()
        aux = dict(aux)
        static = dict(aux.get("unmarked_static", {}))
        held = {name: static.pop(name) for name in self._DERIVED if name in static}
        aux["unmarked_static"] = static
        aux["derived_functions"] = _DerivedFunctions(held)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data: dict, children: Any) -> Any:
        """The ScimbaPytree unflatten, the derived functions handed back.

        Args:
            aux_data: The auxiliary data.
            children: The children.

        Returns:
            The rebuilt space.
        """
        aux = dict(aux_data)
        holder = aux.pop("derived_functions", None)
        res = super().tree_unflatten(aux, children)
        if holder is not None:
            res.__dict__.update(holder.functions)
        return res


class EnergyGradient(ScimbaPytree):
    """``(t, z, mu) -> S g``: the gradient of a :class:`ReducedEnergy`, read exactly.

    The energy is a line integral of ``S g``; its gradient is ``S g`` itself
    when ``S g`` has a symmetric Jacobian, which ``ReducedModel.build``
    certifies. Autodiff of the line integral would cost ``n_nodes`` residuals
    and their derivatives per evaluation (3.5x the Galerkin field, measured).

    Args:
        energy: The :class:`ReducedEnergy`.
    """

    def __init__(self, energy: Any):
        self.energy = energy

    def __call__(self, t: Any, z: Any, mu: Any) -> Any:
        """``S g(t, z, mu)``, ``(n,)``."""
        return self.energy.gradient(t, z, mu)


class _ExactGradient:
    """Mixin: ``dE``, the energy's gradient as a ParamFunction, read exactly."""

    def _hold_gradient(
        self,
        energy: Any,
        dim: int,
        time_dependent: bool,
        params_dim: int,
        state_var: str,
    ) -> None:
        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.energy_gradient = EnergyGradient(energy)
        self.dE = _make_paramfunc(
            self.energy_gradient, dim, dims, f_type, "energy_gradient"
        )


class ReducedGradientFlowSpace(
    _ValueEqualSpace, _ExactGradient, GradientFlowVectorFieldSpace
):
    """``-G grad E_r`` with ``grad E_r = g`` read exactly (value-equal treedefs)."""

    _DERIVED = ("E", "G", "dE")

    def __init__(
        self,
        dim: int,
        energy: Any,
        metric: Any = None,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        super().__init__(dim, energy, metric, time_dependent, params_dim, state_var)
        self._hold_gradient(energy, dim, time_dependent, params_dim, state_var)

    def create_variables(self) -> tuple:
        """``F = -G dE`` (``-dE`` without a metric)."""
        return (-self.dE if self.G is None else -(self.G @ self.dE),)


class ReducedHamiltonianSpace(
    _ValueEqualSpace, _ExactGradient, HamiltonianVectorFieldSpace
):
    """``J grad H_r`` with ``grad H_r = J_r g`` read exactly (value-equal treedefs)."""

    _DERIVED = ("H", "dE")

    def __init__(
        self,
        dim: int,
        hamiltonian: Any,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        super().__init__(dim, hamiltonian, time_dependent, params_dim, state_var)
        self._hold_gradient(hamiltonian, dim, time_dependent, params_dim, state_var)

    def create_variables(self) -> tuple:
        """``F = [dH/dp | -dH/dq]``."""
        n = self.space_dim
        return (ParamVecFunction.cat([self.dE[n:], -self.dE[:n]]),)


class ReducedNonCanonicalSpace(
    _ValueEqualSpace, _ExactGradient, NonCanonicalHamiltonianVectorFieldSpace
):
    """``W^-1 grad H_r``, ``grad H_r`` read exactly (value-equal treedefs)."""

    _DERIVED = ("Phi", "H", "dE")

    def __init__(
        self,
        dim: int,
        phi: Any,
        hamiltonian: Any,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        super().__init__(dim, phi, hamiltonian, time_dependent, params_dim, state_var)
        self._hold_gradient(hamiltonian, dim, time_dependent, params_dim, state_var)

    def create_variables(self) -> tuple:
        """``F = W^-1 dE``, ``W = d(phi) - d(phi)^T``."""
        jac_phi = self.Phi.jacobian(self.state_var)
        return ((jac_phi - jac_phi.T).inverse() @ self.dE,)
