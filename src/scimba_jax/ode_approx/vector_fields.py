"""Hamiltonian, Lagrangian, gradient-flow and metriplectic vector fields.

Each one plugs as the vector field of a generic integrator (``Rk4Flow``...).
Every potential is an ``AbstractApproxSpace`` or a plain callable.
"""

from __future__ import annotations

from scimba_jax.nonlinear_approximation.model_class.funcparam import (
    ParamFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
    arg,
    project_off,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import (
    FlowTerm,
    _make_paramfunc,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def _signature(
    dim: int, time_dependent: bool, params_dim: int, state_var: str
) -> tuple[dict[str, int], str]:
    """Build the ``(dims, f_type)`` of a ``"(t_){state_var}_mu"`` signature."""
    f_type = ("t_" if time_dependent else "") + f"{state_var}_mu"
    dims = {"t": 1 if time_dependent else 0, state_var: dim, "mu": params_dim}
    return dims, f_type


def _scalar_pf(
    net: FlowTerm, dims: dict[str, int], f_type: str, attr: str
) -> ParamScalarFunction:
    """Wrap a scalar potential (callable or ApproxSpace) as a ParamScalarFunction."""
    return _make_paramfunc(net, 1, dims, f_type, attr).component(0)


def _matrix_pf(
    net: FlowTerm, rows: int, cols: int, dims: dict[str, int], f_type: str, attr: str
) -> ParamMatrixFunction:
    """Wrap a matrix potential of shape (rows, cols), from a flat row-major output."""
    vec = _make_paramfunc(net, rows * cols, dims, f_type, attr)
    return ParamMatrixFunction(
        vec.dims,
        lambda space, *a, _pf=vec, _r=rows, _c=cols: _pf(space, *a).reshape(_r, _c),
        vec.f_type,
    )


class _VectorFieldSpace(ScimbaPytree):
    """What every vector field shares: its trainable size."""

    def ndof(self) -> int:
        """Number of trainable reals, the optimiser's ``n_theta``.

        Returns:
            The size of the declared trainable leaves.
        """
        return n_trainable(self)


class HamiltonianVectorFieldSpace(_VectorFieldSpace):
    """``F(x, mu) = J grad_x H = [dH/dp | -dH/dq]``, ``x = [q, p]``.

    ``hamiltonian``: an ``AbstractApproxSpace`` (``"(t_){state_var}_mu"``, one
    scalar model) or a callable ``H(x, mu) -> (1,)``.

    Args:
        dim: Total state dimension (must be even; space_dim = dim // 2).
        hamiltonian: The Hamiltonian H, callable or AbstractApproxSpace.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    space_dim: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        hamiltonian: FlowTerm,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        assert dim % 2 == 0, "dim must be even for Hamiltonian systems."
        self.space_dim = dim // 2
        self.state_var = state_var
        self.hamiltonian = hamiltonian  # raw potential (pytree child / static)

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.H = _scalar_pf(
            hamiltonian, dims, f_type, "hamiltonian"
        )  # as ParamFunction

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build F = J grad H = [dH/dp | -dH/dq] as a single ParamVecFunction.

        Returns:
            (F,).
        """
        dh = self.H.gradient(self.state_var)  # one gradient, two slices
        n = self.space_dim
        F = ParamVecFunction.cat([dh[n:], -dh[:n]])
        return (F,)


class LagrangianVectorFieldSpace(_VectorFieldSpace):
    """``F(x, mu) = [vel | S]``, the Euler-Lagrange field, ``x = [pos | vel]``.

    ``S = (d2L/dvdv)^-1 [dL/dpos - d2L/dposdv . vel]``.

    Args:
        dim: Total state dimension (must be even; pos and vel have equal size).
        lagrangian: The Lagrangian L, callable or AbstractApproxSpace.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    space_dim: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        lagrangian: FlowTerm,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        assert dim % 2 == 0, "dim must be even (pos and vel have the same size)."
        self.space_dim = dim // 2
        self.state_var = state_var
        self.lagrangian = lagrangian  # raw potential

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.L = _scalar_pf(lagrangian, dims, f_type, "lagrangian")  # as ParamFunction

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build F = [vel | S] from the Euler-Lagrange acceleration.

        Returns:
            (F,).
        """
        n = self.space_dim
        d_lag = self.L.gradient(self.state_var)  # dL/d[pos|vel], size 2n
        d2_lag = self.L.hessian(self.state_var)  # Hessian w.r.t. [pos|vel], (2n, 2n)

        vel = arg(self.L, self.state_var)[n:]
        d_lag_pos = d_lag[:n]
        # H_vv = d2L/dvel dvel ; H_xv[i, j] = d2L/dvel_i dpos_j.
        h_vv = d2_lag[n:, n:]
        h_xv = d2_lag[n:, :n]

        accel = h_vv.inverse() @ (d_lag_pos - h_xv @ vel)
        F = ParamVecFunction.cat([vel, accel])
        return (F,)


class NonCanonicalHamiltonianVectorFieldSpace(_VectorFieldSpace):
    """``F(x, mu) = W^-1 grad_x H``, ``W_ij = d phi_i/dx_j - d phi_j/dx_i``.

    Non-canonical Hamiltonian system; ``W`` is closed by construction.

    Args:
        dim: Total state dimension (no q/p split).
        phi: The 1-form potential, callable or AbstractApproxSpace ("vec", dim).
        hamiltonian: The Hamiltonian H, callable or AbstractApproxSpace.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    dim: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        phi: FlowTerm,
        hamiltonian: FlowTerm,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        self.dim = dim
        self.state_var = state_var
        self.phi = phi  # raw potentials
        self.hamiltonian = hamiltonian

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.Phi = _make_paramfunc(phi, dim, dims, f_type, "phi")  # as ParamFunctions
        self.H = _scalar_pf(hamiltonian, dims, f_type, "hamiltonian")

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build F = W^-1 grad H with W = d(phi) - d(phi)^T.

        Returns:
            (F,).
        """
        jac_phi = self.Phi.jacobian(self.state_var)  # d phi_i / d x_j
        w = jac_phi - jac_phi.T  # W_ij = d phi_i/dx_j - d phi_j/dx_i
        F = w.inverse() @ self.H.gradient(self.state_var)
        return (F,)


class LagrangianDegenerateVectorFieldSpace(_VectorFieldSpace):
    """Non-canonical field of ``L(q, p, qdot) = theta(q, p) . qdot - H(q, p)``.

    ``F = W^-1 grad H`` with ``W = d(phi) - d(phi)^T``, ``phi = (0, theta)``,
    solved blockwise.

    Args:
        dim: Total state dimension (must be even; q and p have equal size).
        theta: The structure 1-form, callable or AbstractApproxSpace
            ("vec", dim // 2).
        hamiltonian: The Hamiltonian H, callable or AbstractApproxSpace.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    space_dim: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        theta: FlowTerm,
        hamiltonian: FlowTerm,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        assert dim % 2 == 0, "dim must be even (q and p have the same size)."
        self.space_dim = dim // 2
        self.state_var = state_var
        self.theta = theta  # raw potentials
        self.hamiltonian = hamiltonian

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.Theta = _make_paramfunc(theta, dim // 2, dims, f_type, "theta")
        self.H = _scalar_pf(hamiltonian, dims, f_type, "hamiltonian")

    def create_variables(self) -> tuple[ParamVecFunction, ...]:
        """Build F = (qdot, pdot) from the degenerate-Lagrangian formula.

        Returns:
            (F,)
        """
        n = self.space_dim
        dh = self.H.gradient(self.state_var)  # size dim = 2n
        dh_dq = dh[:n]
        dh_dp = dh[n:]

        jac_theta = self.Theta.jacobian(self.state_var)  # (n, dim)
        d_q_theta = jac_theta[:, :n]  # (n, n)
        d_p_theta = jac_theta[:, n:]  # (n, n)

        p_dot = -d_q_theta.T.inverse() @ dh_dq
        q_dot = d_q_theta.inverse() @ (dh_dp + (d_p_theta - d_p_theta.T) @ (-p_dot))
        F = ParamVecFunction.cat([q_dot, p_dot])
        return (F,)


class GradientFlowVectorFieldSpace(_VectorFieldSpace):
    """``F(x, mu) = -G grad_x E``, a gradient flow (``G = I`` without a metric).

    ``E`` decreases when ``G`` is symmetric PSD, which is not enforced.

    Args:
        dim: State dimension.
        energy: The energy E, callable or AbstractApproxSpace.
        metric: Optional metric G (matrix), callable or AbstractApproxSpace.
            ``None`` (default) means the identity metric, i.e. F = -grad E.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    dim: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        energy: FlowTerm,
        metric: FlowTerm | None = None,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        self.dim = dim
        self.state_var = state_var
        self.energy = energy  # raw potentials
        self.metric = metric

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.E = _scalar_pf(energy, dims, f_type, "energy")  # as ParamFunction
        self.G = (
            None
            if metric is None
            else _matrix_pf(metric, dim, dim, dims, f_type, "metric")
        )

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Build F = -G grad E (or F = -grad E if no metric).

        Returns:
            F: ParamVecFunction, the vector field.
        """
        d_energy = self.E.gradient(self.state_var)
        F = -d_energy if self.G is None else -(self.G @ d_energy)
        return (F,)


class GenericVectorFieldSpace(_VectorFieldSpace):
    """The GENERIC / metriplectic field ``F = J grad_x H + G grad_x S``.

    The metriplectic structure (``J`` skew, ``G`` symmetric PSD, ``J grad S = 0``,
    ``G grad H = 0``) is not enforced.

    Args:
        dim: State dimension.
        J: Poisson/reversible operator (matrix), callable or AbstractApproxSpace.
        H: Energy (scalar), callable or AbstractApproxSpace.
        G: Friction/metric operator (matrix), callable or AbstractApproxSpace.
        S: Entropy (scalar), callable or AbstractApproxSpace.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    dim: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        J: FlowTerm,  # noqa N803
        H: FlowTerm,  # noqa N803
        G: FlowTerm,  # noqa N803
        S: FlowTerm,  # noqa N803
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        self.dim = dim
        self.state_var = state_var
        self.J = J  # raw potentials
        self.H = H
        self.G = G
        self.S = S

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.J_mat = _matrix_pf(J, dim, dim, dims, f_type, "J")  # as ParamFunctions
        self.G_mat = _matrix_pf(G, dim, dim, dims, f_type, "G")
        self.H_pf = _scalar_pf(H, dims, f_type, "H")
        self.S_pf = _scalar_pf(S, dims, f_type, "S")

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Build F = J grad H + G grad S.

        Returns:
            F: The flow term.
        """
        F = self.J_mat @ self.H_pf.gradient(self.state_var) + self.G_mat @ (
            self.S_pf.gradient(self.state_var)
        )
        return (F,)


class GenericVectorFieldWithProjectionSpace(_VectorFieldSpace):
    """Metriplectic field ``F = L grad H + M grad S`` with the degeneracy built in.

    ``L = P⊥_S A P⊥_S`` and ``M = P⊥_H (B D Bᵀ) P⊥_H`` (Theorem 3.4), so
    ``L grad S = 0`` and ``M grad H = 0``; ``A`` skew and ``D`` PSD are not enforced.

    Args:
        dim: State dimension ``n``.
        A: Reversible generator (``(dim, dim)``, skew for a true metriplectic
            system), callable or AbstractApproxSpace.
        H: Energy (scalar), callable or AbstractApproxSpace.
        B: Friction factor (``(dim, rank)``), callable or AbstractApproxSpace.
        D: Friction core (``(rank, rank)``, symmetric PSD for a true
            metriplectic system), callable or AbstractApproxSpace.
        S: Entropy (scalar), callable or AbstractApproxSpace.
        rank: Column count ``r`` of ``B`` / size of ``D``. Defaults to ``dim``.
        time_dependent: Whether t is included in the conditioning input.
        params_dim: Dimension of mu.
        state_var: Name of the state variable in the signature. Defaults to "u".
    """

    dim: int = 0
    rank: int = 0
    state_var: str = "u"

    def __init__(
        self,
        dim: int,
        A: FlowTerm,  # noqa N803
        H: FlowTerm,  # noqa N803
        B: FlowTerm,  # noqa N803
        D: FlowTerm,  # noqa N803
        S: FlowTerm,  # noqa N803
        rank: int | None = None,
        time_dependent: bool = False,
        params_dim: int = 0,
        state_var: str = "u",
    ):
        self.dim = dim
        self.rank = dim if rank is None else rank
        self.state_var = state_var
        self.A = A  # raw potentials
        self.H = H
        self.B = B
        self.D = D
        self.S = S

        dims, f_type = _signature(dim, time_dependent, params_dim, state_var)
        self.A_mat = _matrix_pf(A, dim, dim, dims, f_type, "A")  # as ParamFunctions
        self.B_mat = _matrix_pf(B, dim, self.rank, dims, f_type, "B")
        self.D_mat = _matrix_pf(D, self.rank, self.rank, dims, f_type, "D")
        self.H_pf = _scalar_pf(H, dims, f_type, "H")
        self.S_pf = _scalar_pf(S, dims, f_type, "S")

    def create_variables(self) -> tuple[ParamFunction, ...]:
        """Build F = P⊥_S A P⊥_S grad H + P⊥_H B D Bᵀ P⊥_H grad S, matrix-free.

        Returns:
            F: The flow term.
        """
        d_h = self.H_pf.gradient(self.state_var)
        d_s = self.S_pf.gradient(self.state_var)

        # Reversible part: L grad H = P⊥_S A (P⊥_S grad H).
        l_grad_h = project_off(self.A_mat @ project_off(d_h, d_s), d_s)

        # Irreversible part: M grad S = P⊥_H B D Bᵀ (P⊥_H grad S).
        w = project_off(d_s, d_h)
        m_grad_s = project_off(self.B_mat @ (self.D_mat @ (self.B_mat.T @ w)), d_h)

        F = l_grad_h + m_grad_s
        return (F,)
