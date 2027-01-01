"""Symplectic discrete ODE flows (JAX/ScimbaPytree).

A flow exposes ``self.step``, a ``ParamVecFunction`` of ``(t?, q, p, mu)`` (q and
p kept separate) called as ``step(flow, ...)``.
"""

from __future__ import annotations

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam import ParamFunction
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
    arg,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    FlowTerm,
    _Flow,
    _half,
    _make_paramfunc,
)

EnergyTerm = FlowTerm


def _phase_space_signature(
    space_dim: int,
    params_dim: int,
    time_dependent: bool,
    pos_var: str,
    vel_var: str,
) -> tuple[dict[str, int], str]:
    """``(dims, f_type)`` of a ``"(t_){pos_var}_{vel_var}_mu"`` signature."""
    f_type = ("t_" if time_dependent else "") + f"{pos_var}_{vel_var}_mu"
    dims = {
        "t": 1 if time_dependent else 0,
        pos_var: space_dim,
        vel_var: space_dim,
        "mu": params_dim,
    }
    return dims, f_type


class _SeparableFlow(_Flow):
    """A phase-space flow from one potentials network with 2 outputs ``[K, U]``.

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        potentials_net: Network with 2 outputs [K, U] -> ([p, cond] -> K,
            [q, cond] -> U).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
    """

    def __init__(
        self,
        dim: int,
        potentials_net: EnergyTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
        pos_var: str = "q",
        vel_var: str = "p",
    ):
        assert dim % 2 == 0, "dim must be even for Hamiltonian systems."
        self.space_dim = dim // 2
        self.dt = dt
        self.time_dependent = time_dependent
        self.params_dim = params_dim
        self.pos_var = pos_var
        self.vel_var = vel_var
        self.potentials = potentials_net

        dims, f_type = _phase_space_signature(
            self.space_dim, params_dim, time_dependent, pos_var, vel_var
        )
        self.step = self.scheme(
            _make_paramfunc(potentials_net, 2, dims, f_type, "potentials")
        )

    def scheme(self, potentials: ParamVecFunction) -> ParamVecFunction:
        """The step ``(q, p) -> (q_new, p_new)``.

        Args:
            potentials: ParamVecFunction with 2 components [K, U].

        Returns:
            The step as a ParamVecFunction.

        Raises:
            NotImplementedError: Always; a subclass writes its scheme.
        """
        raise NotImplementedError


class _NonSeparableFlow(_Flow):
    """A phase-space flow from one scalar Hamiltonian network ``H(q, p)``.

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        hamiltonian_net: Network [q, p, cond] -> H (scalar).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        newton_iter: Number of Newton iterations of each implicit stage
            (fixed, via ``scimba.lax.fori_loop``).
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
    """

    def __init__(
        self,
        dim: int,
        hamiltonian_net: EnergyTerm,
        dt: float = 0.01,
        time_dependent: bool = False,
        params_dim: int = 0,
        newton_iter: int = 10,
        pos_var: str = "q",
        vel_var: str = "p",
    ):
        assert dim % 2 == 0, "dim must be even for Hamiltonian systems."
        self.space_dim = dim // 2
        self.dt = dt
        self.time_dependent = time_dependent
        self.params_dim = params_dim
        self.newton_iter = newton_iter
        self.pos_var = pos_var
        self.vel_var = vel_var
        self.hamiltonian = hamiltonian_net

        dims, f_type = _phase_space_signature(
            self.space_dim, params_dim, time_dependent, pos_var, vel_var
        )
        h = _make_paramfunc(hamiltonian_net, 1, dims, f_type, "hamiltonian")
        self.step = self.scheme(h.component(0))

    def scheme(self, h: ParamScalarFunction) -> ParamVecFunction:
        """The step ``(q, p) -> (q_new, p_new)``.

        Args:
            h: ParamScalarFunction, the Hamiltonian.

        Returns:
            The step as a ParamVecFunction.

        Raises:
            NotImplementedError: Always; a subclass writes its scheme.
        """
        raise NotImplementedError


class SymplecticEulerFlowSep(_SeparableFlow):
    """Symplectic Euler flow driven by a single potentials network [K, U].

    ``p_{n+1} = p_n - dt dU/dq(q_n)``, ``q_{n+1} = q_n + dt dK/dp(p_{n+1})``.

    There is no raw-array ``__call__``: the flow is exposed as
    ``self.step``, a ``ParamVecFunction`` of ``(t?, x, v, mu)`` -- x = q, v =
    p kept separate (phase-space convention, *not*
    ``AbstractFlowsApproxSpace``'s merged single-x convention) -- called
    with ``space`` = this flow object itself (``step(flow, ...)``).
    ``PhaseSpaceFlowApproximationSpace.create_variables()`` (in
    ``flow_approximation_spaces.py``) picks it up directly and composes it
    ``rollout`` times via ``ParamVecFunction.self_compose``.

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        potentials_net: Network with 2 outputs [K, U] -> ([p, cond] -> K,
            [q, cond] -> U).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
    """

    def scheme(self, potentials: ParamVecFunction) -> ParamVecFunction:
        """Build the symplectic-Euler step (x, v) -> (x_new, v_new).

        Args:
            potentials: ParamVecFunction with 2 components [K, U].

        Returns:
            A ParamVecFunction of (t?, x, v, mu) computing (x_new, v_new).
        """
        K, U = potentials.components()
        du_dx = U.gradient(self.pos_var)  # dU/dx, still typed (t?, x, v, mu)
        dk_dv = K.gradient(self.vel_var)  # dK/dv, still typed (t?, x, v, mu)

        v_new = arg(du_dx, self.vel_var) - du_dx * self._dt(du_dx)
        dk_dv_at_v_new = dk_dv << {self.vel_var: v_new}
        x_new = arg(du_dx, self.pos_var) + dk_dv_at_v_new * self._dt(dk_dv_at_v_new)

        return ParamVecFunction.cat([x_new, v_new])


class VerletFlowSep(_SeparableFlow):
    """Störmer-Verlet (leapfrog) flow for a separable ``H = K(p) + U(q)``.

    Half kick, drift, half kick, from a single potentials network [K, U].

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        potentials_net: Network with 2 outputs [K, U] -> ([p, cond] -> K,
            [q, cond] -> U).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
    """

    def scheme(self, potentials: ParamVecFunction) -> ParamVecFunction:
        """Build the Störmer-Verlet step (x, v) -> (x_new, v_new).

        Args:
            potentials: ParamVecFunction with 2 components [K, U].

        Returns:
            A ParamVecFunction of (t?, x, v, mu) computing (x_new, v_new).
        """
        K, U = potentials.components()
        du_dx = U.gradient(self.pos_var)  # dU/dx, still typed (t?, x, v, mu)
        dk_dv = K.gradient(self.vel_var)  # dK/dv, still typed (t?, x, v, mu)

        v_half = arg(du_dx, self.vel_var) - du_dx * self._dt(du_dx, _half)
        dk_dv_at_v_half = dk_dv << {self.vel_var: v_half}
        x_new = arg(du_dx, self.pos_var) + dk_dv_at_v_half * self._dt(dk_dv_at_v_half)
        du_dx_at_x_new = du_dx << {self.pos_var: x_new}
        v_new = v_half - du_dx_at_x_new * self._dt(du_dx_at_x_new, _half)

        return ParamVecFunction.cat([x_new, v_new])


class SymplecticEulerFlowNonSep(_NonSeparableFlow):
    """Symplectic Euler flow for a possibly non-separable Hamiltonian H(q, p).

    ``p_{n+1} = p_n - dt dH/dq(q_n, p_{n+1})`` (Newton in p), then
    ``q_{n+1} = q_n + dt dH/dp(q_n, p_{n+1})``.

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        hamiltonian_net: Network [q, p, cond] -> H (scalar).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        newton_iter: Number of Newton iterations solving for p_{n+1} at
            each step (fixed, via ``scimba.lax.fori_loop``).
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
    """

    def scheme(self, h: ParamScalarFunction) -> ParamVecFunction:
        """Build the (possibly implicit) symplectic-Euler step (x, v) -> (x_new, v_new).

        Args:
            h: ParamScalarFunction, the Hamiltonian.

        Returns:
            A ParamVecFunction of (t?, x, v, mu) computing (x_new, v_new).
        """
        dH_dq = h.gradient(self.pos_var)  # dH/dq, still typed (t?, x, v, mu)
        dH_dp = h.gradient(self.vel_var)  # dH/dp, still typed (t?, x, v, mu)

        Gp = arg(dH_dq, self.vel_var) + dH_dq * self._dt(dH_dq)
        p_old = arg(Gp, self.vel_var)
        v_new = Gp.inverse(p_old, wrt=self.vel_var, x0=p_old, n_iter=self.newton_iter)
        dH_dp_new = dH_dp << {self.vel_var: v_new}
        x_new = arg(dH_dp, self.pos_var) + dH_dp_new * self._dt(dH_dp_new)

        return ParamVecFunction.cat([x_new, v_new])


class VerletFlowNonSep(_NonSeparableFlow):
    """Generalised Störmer-Verlet flow for a possibly non-separable H(q, p).

    Two half-steps of size dt/2 (p implicit then q implicit), Hairer, Lubich &
    Wanner, *Geometric Numerical Integration*, VI.3.

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        hamiltonian_net: Network [q, p, cond] -> H (scalar).
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        newton_iter: Number of Newton iterations solving each of the two
            implicit half-stages (fixed, via ``scimba.lax.fori_loop``).
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".
    """

    def scheme(self, h: ParamScalarFunction) -> ParamVecFunction:
        """Build the generalized (non-separable) Störmer-Verlet step.

        Args:
            h: ParamScalarFunction, the Hamiltonian.

        Returns:
            A ParamVecFunction of (t?, x, v, mu) computing (x_new, v_new).
        """
        dH_dq = h.gradient(self.pos_var)  # dH/dq, still typed (t?, x, v, mu)
        dH_dp = h.gradient(self.vel_var)  # dH/dp, still typed (t?, x, v, mu)

        def half(pf: ParamVecFunction) -> ParamVecFunction:
            return pf * self._dt(pf, _half)

        # Stage A (half-step): v implicit given x = q_n, then x explicit.
        Gp = arg(dH_dq, self.vel_var) + half(dH_dq)
        p_old = arg(Gp, self.vel_var)
        v_mid = Gp.inverse(p_old, wrt=self.vel_var, x0=p_old, n_iter=self.newton_iter)
        x_mid = arg(dH_dp, self.pos_var) + half(dH_dp << {self.vel_var: v_mid})

        # Stage B (half-step): x implicit with v pinned to v_mid (not `<<`).
        Gq = arg(dH_dp, self.pos_var) - half(dH_dp)
        x_new = Gq.inverse(
            x_mid,
            wrt=self.pos_var,
            x0=x_mid,
            pin={self.vel_var: v_mid},
            n_iter=self.newton_iter,
        )
        v_new = v_mid - half(dH_dq << {self.pos_var: x_new, self.vel_var: v_mid})

        return ParamVecFunction.cat([x_new, v_new])


class DegenerateVariationalIntegratorFlow(_Flow):
    """Discrete variational integrator (DVI) of ``L = theta(q, p) . qdot - H(q, p)``.

    Discrete Euler-Lagrange equations of Franck, *Learning non-canonical
    Hamiltonian ODEs*, eq. (10); a 2-step method on ``(t?, q, p, qm, pm, mu)``,
    for ``MultistepPhaseSpaceApproxSpace``.

    Args:
        dim: Total (merged) state dimension (must be even; space_dim =
            dim // 2).
        potentials_hamiltonian_space: ``"(t_){pos_var}_{vel_var}_mu"`` space whose
            ``create_variables()`` returns ``(theta, H)``, theta of size dim // 2.
        dt: Time step.
        time_dependent: Whether t is included in the conditioning input.
        newton_iter: Number of Newton iterations of the joint 2n x 2n system.
        pos_var: Name of the position variable. Defaults to "q".
        vel_var: Name of the velocity/momentum variable. Defaults to "p".

    Raises:
        ValueError: If ``potentials_hamiltonian_space``'s model_type
            doesn't match the expected "(t_){pos_var}_{vel_var}_mu"
            signature.
    """

    space_dim: int
    dt: float
    time_dependent: bool
    newton_iter: int
    pos_var: str
    vel_var: str
    potentials_hamiltonian: AbstractApproxSpace

    def __init__(
        self,
        dim: int,
        potentials_hamiltonian_space: AbstractApproxSpace,
        dt: float = 0.01,
        time_dependent: bool = False,
        newton_iter: int = 20,
        pos_var: str = "q",
        vel_var: str = "p",
    ):
        assert dim % 2 == 0, "dim must be even (q and p have the same size)."
        self.space_dim = dim // 2
        self.dt = dt
        self.time_dependent = time_dependent
        self.newton_iter = newton_iter
        self.pos_var = pos_var
        self.vel_var = vel_var
        self.potentials_hamiltonian = potentials_hamiltonian_space

        f_type_qp = ("t_" if time_dependent else "") + f"{pos_var}_{vel_var}_mu"
        if potentials_hamiltonian_space.model_type != f_type_qp:
            raise ValueError(
                "potentials_hamiltonian_space must be built with model_type="
                f"{f_type_qp!r} (got {potentials_hamiltonian_space.model_type!r})."
            )

        theta_raw, H_raw = potentials_hamiltonian_space.create_variables()
        # theta has n components: a plain ParamVecFunction, not a field.
        theta_pf = ParamVecFunction(
            theta_raw.size,
            theta_raw.dims,
            lambda space, *a, _pf=theta_raw: _pf(space.potentials_hamiltonian, *a),
            theta_raw.f_type,
        )
        h_pf = ParamScalarFunction(
            H_raw.dims,
            lambda space, *a, _pf=H_raw: _pf(space.potentials_hamiltonian, *a),
            H_raw.f_type,
        )
        self.step = self.scheme(theta_pf, h_pf)

    def scheme(
        self, theta: ParamVecFunction, h_pf: ParamScalarFunction
    ) -> ParamVecFunction:
        """Build the DVI step as ONE ParamVecFunction of (t?, q, p, qm, pm, mu).

        Args:
            theta: The (n-component) structure 1-form, f_type
                "(t?)pos_var_vel_var_mu".
            h_pf: The Hamiltonian, f_type "(t?)pos_var_vel_var_mu".

        Returns:
            A ParamVecFunction of (t?, pos_var, vel_var, pos_var+"m",
            vel_var+"m", mu) computing u_next = [q_next, p_next], size
            dim = 2 * space_dim.
        """
        n = self.space_dim
        dim = 2 * n

        def h(pf: ParamFunction) -> ParamFunction:
            return pf * self._dt(pf)

        td = self.time_dependent
        pos_var = self.pos_var
        vel_var = self.vel_var
        qm_var = f"{pos_var}m"
        pm_var = f"{vel_var}m"

        dH_dq = h_pf.gradient(pos_var)  # ParamVecFunction, size n
        dH_dp = h_pf.gradient(vel_var)  # ParamVecFunction, size n
        Dq_theta = theta.jacobian(pos_var)  # ParamMatrixFunction, (n, n)
        Dp_theta = theta.jacobian(vel_var)  # ParamMatrixFunction, (n, n)

        out_f_type = ("t_" if td else "") + f"{pos_var}_{vel_var}_{qm_var}_{pm_var}_mu"
        out_dims = {
            "t": 1 if td else 0,
            pos_var: n,
            vel_var: n,
            qm_var: n,
            pm_var: n,
            "mu": theta.dims["mu"],
        }
        outer = ParamVecFunction(dim, out_dims, lambda *_: None, out_f_type)
        q_n = arg(outer, pos_var)
        p_n = arg(outer, vel_var)
        q_nm1 = arg(outer, qm_var)
        # pm_var (p_{n-1}) is in the window signature but unused.
        mu = arg(outer, "mu")
        t = arg(outer, "t") if td else None

        def _pb_at(pf, q_expr, p_expr):
            kwargs = {pos_var: q_expr, vel_var: p_expr, "mu": mu}
            if td:
                kwargs["t"] = t
            return pf.pullback(**kwargs)

        theta_n = _pb_at(theta, q_n, p_n)
        dH_dq_n = _pb_at(dH_dq, q_n, p_n)
        dH_dp_n = _pb_at(dH_dp, q_n, p_n)
        Dq_theta_n = _pb_at(Dq_theta, q_n, p_n)
        Dp_theta_n = _pb_at(Dp_theta, q_n, p_n)

        # eq. (1), explicit: z_{n+1} = theta_n + D_q(theta)_n^T (q_n - q_{n-1})
        # - h grad_q H_n.
        z_next = theta_n + Dq_theta_n.T @ (q_n - q_nm1) - h(dH_dq_n)

        # eqs. (2)-(3), one joint Newton system in "cq"/"cp" (q_{n+1}, p_{n+1}):
        #   theta(cq, cp) = z_{n+1},  D_p(theta)(cq, cp)^T (cq - q_n) = h grad_p H.
        cand_f_type = ("t_" if td else "") + "cq_cp_" + out_f_type
        cand_dims = dict(out_dims, cq=n, cp=n)
        cand_ref = ParamVecFunction(dim, cand_dims, lambda *_: None, cand_f_type)
        q_cand = arg(cand_ref, "cq")
        p_cand = arg(cand_ref, "cp")

        theta_cand = _pb_at(theta, q_cand, p_cand)
        dH_dp_cand = _pb_at(dH_dp, q_cand, p_cand)
        Dp_theta_cand = _pb_at(Dp_theta, q_cand, p_cand)

        residual_z = theta_cand - z_next
        residual_q = Dp_theta_cand.T @ (q_cand - q_n) - h(dH_dp_cand)
        G = ParamVecFunction.cat([residual_z, residual_q])  # size dim

        # Initial guess: an explicit-Euler step of F = W^-1 grad H at (q_n, p_n).
        p_dot_n = -Dq_theta_n.T.inverse() @ dH_dq_n
        q_dot_n = Dq_theta_n.inverse() @ (
            dH_dp_n + (Dp_theta_n - Dp_theta_n.T) @ (-p_dot_n)
        )
        x0 = ParamVecFunction.cat([q_n, p_n]) + h(
            ParamVecFunction.cat([q_dot_n, p_dot_n])
        )

        q_next, p_next = G.inverse(
            scimba.xp.zeros(dim), wrt=["cq", "cp"], x0=x0, n_iter=self.newton_iter
        )
        return ParamVecFunction.cat([q_next, p_next])
