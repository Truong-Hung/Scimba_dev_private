"""The structured time-dependent test problems of phase T2 (module-level functions).

- Allen-Cahn 2D: ``u_t = eps^2 laplace u - (u^3 - u)``, a gradient flow of
  ``E(u) = int eps^2/2 |grad u|^2 + (u^2 - 1)^2 / 4``; ``mu = (eps, a)``,
  ``u_0 = a sin(pi x) sin(pi y)``;
- reaction-diffusion, split: linear part ``-kappa laplace u`` (implicit),
  nonlinear part ``r u (u - 1)`` (explicit); ``mu = (kappa, r)``;
- wave in ``(q, p)``, 1D: ``q_t = p``, ``p_t = c^2 q_xx - lam q^3``, one FE space
  with two components, Hamiltonian ``H = int p^2/2 + c^2 q_x^2/2 + lam q^4/4``;
  ``mu = (c, a)``, ``q_0 = a sin(pi x)``, ``p_0 = 0``.

The FE spaces are the ``shared`` data of the problems.
"""

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.semilinear import SemilinearTimeProblem
from scimba_jax.rom.time_snapshots import (
    FlowStep,
    TimeProblem,
    TimeSnapshots,
    trajectories_batch,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree
from tests.test_jax.helpers import rom_time_cases as base

space = base.space
nodes = base.nodes
uniform = base.uniform


def zero(x):
    return scimba.xp.zeros(1)


def zero2(x):
    return scimba.xp.zeros(2)


# ----------------------------------------------------------------------
# Allen-Cahn
# ----------------------------------------------------------------------
class EpsSquared(ScimbaPytree):
    """``eps^2 I`` (``eps = mu[0]``), a state-dependent diffusion."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return self.mu[0] ** 2 * scimba.xp.eye(2)


def double_well(x, u):
    """``u^2 - 1``: with ``c u v`` the term ``(u^3 - u) v``."""
    return u[0] * u[0] - 1.0


def build_allen_cahn(variables, mu, t):
    form = NLEllipticWeakForm(dim=2, A=EpsSquared(mu), c=double_well)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def initial_amplitude(variables, mu):
    """``a sin(pi x) sin(pi y)``."""
    x = nodes(variables)
    return mu[1] * scimba.xp.asarray(np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]))


def allen_cahn(n_cells):
    return TimeProblem(build_allen_cahn, initial_amplitude, space(n_cells))


# ----------------------------------------------------------------------
# Reaction-diffusion, split
# ----------------------------------------------------------------------
class Kappa(ScimbaPytree):
    """``kappa I`` (``kappa = mu[0]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[0] * scimba.xp.eye(2)


class Growth(ScimbaPytree):
    """``r (u - 1)`` (``r = mu[1]``): with ``c u v``, the term ``r u (u - 1) v``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return self.mu[1] * (u[0] - 1.0)


def build_diffusion(variables, mu, t):
    form = EllipticWeakForm(dim=2, A=Kappa(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def build_logistic(variables, mu, t):
    form = NLEllipticWeakForm(dim=2, c=Growth(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def initial_bump(variables, mu):
    return base.initial_bump(variables, mu)


def reaction_diffusion(n_cells):
    return SemilinearTimeProblem(
        build_diffusion, build_logistic, initial_bump, space(n_cells)
    )


def imex_snapshots(problem, mus, t0, dt, n):
    """The FOM trajectories advanced by ``ImexEulerFlow`` (diffusion implicit)."""
    from scimba_jax.ode_approx.basic_discrete_ode_nets import ImexEulerFlow

    mus = scimba.xp.asarray(mus)
    linear, nonlinear = problem.fom_field(mus[0]).fields
    n_dofs = int(linear.free.shape[0])
    dt_a = scimba.xp.asarray(dt, dtype=float)
    t0_a = scimba.xp.asarray([t0], dtype=float)
    flow = ImexEulerFlow(
        dim=n_dofs,
        implicit_field=linear,
        explicit_field=nonlinear,
        dt=dt_a,
        time_dependent=True,
        params_dim=int(mus.shape[1]),
        state_var="u",
    )
    v0 = scimba.vmap(lambda m: problem.initial_state(m, t0))(mus)
    states = trajectories_batch(FlowStep(flow), v0, t0_a, dt_a, mus, n, "all")
    times = t0 + dt * scimba.xp.arange(n + 1)
    return TimeSnapshots(states, 0.0 * states, times, mus, problem.spaces_at(mus[0]))


# ----------------------------------------------------------------------
# Wave in (q, p)
# ----------------------------------------------------------------------
class SpeedSquared(ScimbaPytree):
    """``c^2`` (``c = mu[0]``), a scalar field of ``x``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[0] ** 2


class WaveSystemWeakForm(AbstractWeakForm):
    """``a(u, v) = -p v_q + c^2 q_x . v_p,x + lam q^3 v_p`` for ``u = (q, p)``.

    ``M q' + (-M p) = 0`` and ``M p' + (c^2 K q + lam q^3) = 0``: the
    first-order form of ``q_tt = c^2 q_xx - lam q^3``.

    Args:
        dim: Spatial dimension.
        c2: The squared speed, a callable of ``x``.
        lam: The cubic coefficient (0: the linear wave).
    """

    def __init__(self, dim, c2, lam=0.0):
        super().__init__(dim=dim)
        self.c2 = c2
        self.lam = float(lam)

    def bilinear_form(self, u, v):
        q, p = u.components()
        vq, vp = v.components()
        c2 = self.get_fields()["c2"]
        potential = c2 * q.gradient("x").dot(vp.gradient("x"))
        if self.lam != 0.0:
            potential = potential + self.lam * q * q * q * vp
        return ParamVecFunction.cat([-(p * vq), potential])

    def linear_form(self, v):
        return ParamVecFunction.cat([c * 0.0 for c in v.components()])


def wave_space(n_cells):
    mesh = cartesian_mesh(n_cells=(n_cells,), quad_order=4)
    basis = lagrange_basis(mesh, 1, out_dim=2, basis_type="vec", by_logical=False)
    return VariablesFE(basis=basis, nb_variables=2)


def build_wave(variables, mu, t):
    return _wave(variables, mu, 0.0)


def build_wave_cubic(variables, mu, t):
    return _wave(variables, mu, 1.0)


def _wave(variables, mu, lam):
    form = WaveSystemWeakForm(dim=1, c2=SpeedSquared(mu), lam=lam)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero2), variables
    )


def initial_wave(variables, mu):
    """``(q, p) = (a (sin pi x + sin 2 pi x / 2 + ...), 0)``, node by node."""
    x = np.asarray(variables.boundary_dof_positions(np.arange(variables.n_nodes_total)))
    shape = sum(
        w * np.sin(k * np.pi * x[:, 0])
        for k, w in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.2))
    )
    q = mu[1] * scimba.xp.asarray(shape)
    return scimba.xp.stack([q, 0.0 * q], axis=1).reshape(-1)


def wave(n_cells, cubic=False):
    return TimeProblem(
        build_wave_cubic if cubic else build_wave, initial_wave, wave_space(n_cells)
    )


# ----------------------------------------------------------------------
# Shared measuring helpers
# ----------------------------------------------------------------------
def intermediate_dims(fn, *args):
    """Every dimension of every intermediate value of ``fn(*args)``."""
    jaxpr = jax.make_jaxpr(fn)(*args)
    dims = set()

    def walk(jp):
        for eqn in jp.eqns:
            for v in eqn.outvars:
                dims.update(getattr(v.aval, "shape", ()))
            for sub in eqn.params.values():
                inner = getattr(sub, "jaxpr", None)
                if inner is not None:
                    walk(getattr(inner, "jaxpr", inner))

    walk(jaxpr.jaxpr)
    return dims
