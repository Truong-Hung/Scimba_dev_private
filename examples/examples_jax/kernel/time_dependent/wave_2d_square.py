r"""2D wave equation as a first-order hyperbolic system, with TimeDiscreteCollocationScheme.

.. math::

    \partial_t v + \nabla \cdot \mathbf{w} &= 0, \\
    \partial_t \mathbf{w} + c^2 \nabla v &= 0,

on :math:`(0, 1)^2`, with :math:`v = \partial_t u` and :math:`\mathbf{w} = -c^2
\nabla u` for :math:`\partial_{tt} u = c^2 \Delta u`, :math:`c = 1`. The initial
condition is the Gaussian pulse of
``examples_jax/pinns/time_dependent_pdes/hyperbolic_systems/wave_nd.py``,
:math:`u_0 = \exp(-75\,|\mathbf{x} - (\tfrac12, \tfrac12)|^2)` at rest, so
:math:`v_0 = 0` and :math:`\mathbf{w}_0 = -c^2 \nabla u_0`.

- ``v``, ``w1``, ``w2`` live on one 3-component Gaussian ``KernelBasis``
  (``basis_type="vec"``); the residual returns
  :math:`(\nabla \cdot \mathbf{w},\ c^2 \nabla v)`.
- Dirichlet on ``v`` only (:math:`v = 0`, i.e. :math:`u = 0` on the boundary),
  through the boundary weights ``[1.0, 0.0, 0.0]``; ``w`` is left to the
  interior residual there. The pulse does not reach the boundary by
  :math:`T = 0.2`.
- Crank-Nicolson time stepping: the system is linear and non-stiff, and the
  scheme does not damp the wave.
- ``sigma_factor = 1.2``, narrower than for diffusion problems: the pulse is
  narrow (standard deviation about 0.08), and wide kernels give an overshoot
  at the domain edges. This roughly halves the error of every field compared
  with ``sigma_factor = 3.0``.
- Reference: leapfrog finite differences on :math:`u` with :math:`u = 0` on
  the boundary, :math:`(v, \mathbf{w})` read off by central differences.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_solve import GaussNewton
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.time_discrete.butcher_tableau import build_crank_nicolson_tableau

DIM = 2

# ── Problem parameters (same 2D test case as wave_nd.py) ─────────────────────

C = 1.0  # wave speed (WaveResidual/wave_nd.py's implicit c=1)
A_LO, A_HI = 0.0, 1.0  # domain (0, 1)^2
X_MID, Y_MID = 0.5, 0.5  # Gaussian pulse center


def u0_scalar(xy):
    """Gaussian bump, exactly wave_nd.py's f_init (its u0, not its u0/dt=0 pair)."""
    x, y = xy[0], xy[1]
    r2 = (x - X_MID) ** 2 + (y - Y_MID) ** 2
    return scimba.xp.exp(-75.0 * r2)


def initial_condition(xy, mu=None):
    """(v0, w0) = (0, -c^2 grad(u0)), from u0's zero initial time-derivative."""
    grad_u0 = scimba.grad(u0_scalar)(xy)
    v0 = scimba.xp.zeros((1,))
    w0 = -(C**2) * grad_u0
    return scimba.xp.concatenate([v0, w0])


# ── Residual: dU/dt + A(U) = 0, first-order hyperbolic wave system ───────────


class WaveSystemResidual(InteriorResidual):
    r"""``A(v, w) = (div(w), c^2 grad(v))`` such that :math:`\partial_t U + A(U) = 0`.

    Written directly (no bilinear/linear split: see the module docstring),
    the same shape as :class:`~scimba_jax.physical_models.elliptic_pde.
    general_elliptic.GeneralEllipticResidual` -- linear in ``(v, w)``, so
    there is no nonlinear term and nothing to guard against under vmap.
    """

    def __init__(self, domain, model_type: str = "x_mu"):
        super().__init__(
            domain=domain,
            size=3,
            model_type=model_type,
            f_rhs=lambda x, mu: scimba.xp.zeros(3),
        )

    def construct_residual(self, *vars: ParamVecFunction) -> ParamVecFunction:
        v, w1, w2 = vars[0].components()
        w_field = ParamFieldFunction.cat([w1, w2], main_var="x")
        res_v = w_field.divergence("x")
        res_w = (C**2) * v.gradient("x")
        return ParamVecFunction.cat([res_v, res_w])


# ── Kernel collocation space and solve ────────────────────────────────────────


def make_variables(n_points_per_dim: int, sigma_factor: float = 1.2):
    """Build a Gaussian-kernel ``out_dim=3`` collocation space on a grid over (0,1)^2.

    The grid (interior + boundary) doubles as kernel centers and interior
    collocation points, and its boundary points become the boundary
    collocation points, where ``v = 0`` is imposed.
    """
    spacing = (A_HI - A_LO) / (n_points_per_dim - 1)
    sigma = sigma_factor * spacing
    xs = scimba.xp.linspace(A_LO, A_HI, n_points_per_dim)
    xx, yy = scimba.xp.meshgrid(xs, xs, indexing="ij")
    xy_centers = scimba.xp.stack([xx.ravel(), yy.ravel()], axis=-1)
    on_boundary = ((xx == A_LO) | (xx == A_HI) | (yy == A_LO) | (yy == A_HI)).ravel()
    xy_centers_bc = xy_centers[on_boundary]

    domain = Square2D([(A_LO, A_HI), (A_LO, A_HI)], is_main_domain=True)
    basis = KernelBasis(
        dim=DIM,
        output_dim=3,
        kernel_function=GaussianKernel(sigma=sigma),
        centers=xy_centers,
        basis_type="vec",
    )
    variables = CollocationVariables(basis=basis, nb_variables=3)
    return variables, domain, xy_centers, xy_centers_bc


def solve(n_points_per_dim: int, dt: float, nt: int, sigma_factor: float = 1.2):
    variables, domain, xy_centers, xy_centers_bc = make_variables(
        n_points_per_dim, sigma_factor
    )
    spatial_residual_factory = lambda t: WaveSystemResidual(domain=domain)  # noqa: E731
    scheme = TimeDiscreteCollocationScheme(
        spatial_residual_factory=spatial_residual_factory,
        variables=variables,
        collocation_points=xy_centers,
        bc_collocation_points=xy_centers_bc,
        main_domain=domain,
        butcher_tableau=build_crank_nicolson_tableau(),
        dt=dt,
        dirichlet_factory=lambda t: (lambda x, n, mu: scimba.xp.zeros(3)),
        # Only v is actually constrained at the boundary (weight 1); w's two
        # components get weight 0 in the "boundary" block, i.e. dropped from
        # that residual entirely (see the module docstring) -- w is left to
        # whatever the interior residual (which is also evaluated at every
        # boundary point, see EllipticCollocationScheme._assembly_scheme_pure)
        # determines there, rather than additionally pinned to 0.
        weights={"interior": [1.0, 1.0, 1.0], "boundary": [1.0, 0.0, 0.0]},
        solver=GaussNewton(max_iter=10, tol=1e-10),
    )
    dofsl_init = scheme.initialize(initial_condition)
    dofsl_final, history = scheme.solve(dofsl_init, t0=0.0, nt=nt)
    return variables, dofsl_final, history


# ── Reference: leapfrog finite-difference solve of u_tt = c^2 Delta(u) ───────
# Independent of the collocation solve: standard explicit central differences
# in time and space, homogeneous Dirichlet (zero-padded Laplacian/gradient --
# boundary nodes are never updated and stay at 0), same BC as the collocation
# solve above.

N_FD = 160
_dx_fd = (A_HI - A_LO) / (N_FD - 1)
_x_fd = scimba.xp.linspace(A_LO, A_HI, N_FD)
_xx_fd, _yy_fd = scimba.xp.meshgrid(_x_fd, _x_fd, indexing="ij")
_xy_fd = scimba.xp.stack([_xx_fd.reshape(-1), _yy_fd.reshape(-1)], axis=-1)


def _lap_dirichlet(u):
    u_pad = scimba.xp.pad(u, 1)
    return (
        u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] + u_pad[1:-1, 2:] + u_pad[1:-1, :-2] - 4 * u
    ) / _dx_fd**2


def _grad_dirichlet(u):
    u_pad = scimba.xp.pad(u, 1)
    dudx = (u_pad[2:, 1:-1] - u_pad[:-2, 1:-1]) / (2 * _dx_fd)
    dudy = (u_pad[1:-1, 2:] - u_pad[1:-1, :-2]) / (2 * _dx_fd)
    return dudx, dudy


def _zero_boundary(u):
    u = scimba.at(u)[0, :].set(0.0)
    u = scimba.at(u)[-1, :].set(0.0)
    u = scimba.at(u)[:, 0].set(0.0)
    return scimba.at(u)[:, -1].set(0.0)


@scimba.jit
def _leapfrog_step_fd(u_prev, u_curr, dt_fd):
    u_next = 2 * u_curr - u_prev + (C * dt_fd) ** 2 * _lap_dirichlet(u_curr)
    return _zero_boundary(u_next)


def fd_reference(t_final: float, dt_fd: float = 1e-3):
    """Independent (v, w1, w2) at ``t_final``, from a leapfrog FD solve of u."""
    n_steps = int(round(t_final / dt_fd))
    u0 = scimba.vmap(u0_scalar)(_xy_fd).reshape(N_FD, N_FD)
    u0 = _zero_boundary(u0)
    # First leapfrog step, from u_t(0) = 0 (standard ghost-point formula).
    u1 = _zero_boundary(u0 + 0.5 * (C * dt_fd) ** 2 * _lap_dirichlet(u0))
    u_prev, u_curr = u0, u1
    for _ in range(n_steps - 1):
        u_prev, u_curr = u_curr, _leapfrog_step_fd(u_prev, u_curr, dt_fd)
    # One extra step past t_final, so v = du/dt at t_final can be read off by
    # the same central difference the leapfrog scheme itself is built on.
    u_after = _leapfrog_step_fd(u_prev, u_curr, dt_fd)
    v_fd = (u_after - u_prev) / (2 * dt_fd)
    dudx, dudy = _grad_dirichlet(u_curr)
    w1_fd, w2_fd = -(C**2) * dudx, -(C**2) * dudy
    return np.asarray(v_fd), np.asarray(w1_fd), np.asarray(w2_fd)


if __name__ == "__main__":
    N_POINTS_PER_DIM = 20
    SIGMA_FACTOR = 1.2
    DT = 1e-2
    NT = 20
    T_FINAL = DT * NT

    print(
        f"Solving the wave system with kernel collocation: "
        f"n_points_per_dim={N_POINTS_PER_DIM}, sigma_factor={SIGMA_FACTOR}, "
        f"dt={DT:.1e}, nt={NT} (T_final={T_FINAL:.4f}) -- Crank-Nicolson, Dirichlet"
    )
    t0 = time.time()
    variables, dofsl_final, _history = solve(N_POINTS_PER_DIM, DT, NT, SIGMA_FACTOR)
    # block_until_ready: the solve is dispatched asynchronously, so a plain
    # time.time() delta here would just measure dispatch, not compute.
    scimba.block_until_ready(dofsl_final)
    print(f"Collocation solve done in {time.time() - t0:.1f}s")

    print(
        "Solving independent leapfrog/FD reference "
        f"on a {N_FD}x{N_FD} Dirichlet grid..."
    )
    t0 = time.time()
    v_ref, w1_ref, w2_ref = fd_reference(T_FINAL)
    print(f"FD reference done in {time.time() - t0:.1f}s")

    variables.dofsl = dofsl_final
    vw_colloc = np.asarray(scimba.vmap(lambda xy: variables.evaluate(xy))(_xy_fd))
    v_colloc = vw_colloc[:, 0].reshape(N_FD, N_FD)
    w1_colloc = vw_colloc[:, 1].reshape(N_FD, N_FD)
    w2_colloc = vw_colloc[:, 2].reshape(N_FD, N_FD)

    fields = [
        ("v", v_colloc, v_ref),
        ("w_1", w1_colloc, w1_ref),
        ("w_2", w2_colloc, w2_ref),
    ]
    errs = {}
    for name, colloc, ref in fields:
        err = np.abs(colloc - ref)
        rel_l2 = np.linalg.norm(err) / np.linalg.norm(ref)
        errs[name] = (err, rel_l2)
        print(
            f"{name}: rel. L2 error vs. FD reference = {rel_l2:.3e}, "
            f"max abs = {err.max():.3e}"
        )

    # ── Plot: collocation vs. FD reference vs. |difference|, one row per field ─
    X, Y = np.asarray(_x_fd), np.asarray(_x_fd)
    fig, axes = plt.subplots(3, 3, figsize=(15, 13.5))
    for row, (name, colloc, ref) in enumerate(fields):
        err, rel_l2 = errs[name]
        panels = [
            (colloc, f"${name}$ collocation"),
            (ref, f"${name}$ FD reference"),
            (err, rf"$|{name}^\mathrm{{colloc}} - {name}^\mathrm{{FD}}|$"),
        ]
        for col, (grid, title) in enumerate(panels):
            ax = axes[row, col]
            # grid[i, j] holds the value at (xs[i], xs[j]) (axis 0 = x-index,
            # from the "ij"-indexed meshgrid above), but pcolormesh(X, Y, C)
            # expects C's first axis to index Y and second to index X -- so
            # without the transpose, every panel renders x and y swapped
            # (e.g. a feature that is really a function of x alone would show
            # up varying along y instead).
            im = ax.pcolormesh(X, Y, grid.T, cmap="turbo", shading="auto")
            fig.colorbar(im, ax=ax, pad=0.02)
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")
    fig.suptitle(
        rf"Wave system 2D, kernel collocation (Crank-Nicolson, "
        rf"{N_POINTS_PER_DIM}x{N_POINTS_PER_DIM} points, Dirichlet) "
        rf"vs. FD reference at $t={T_FINAL:.4f}$"
    )
    fig.tight_layout()
    plt.show()
