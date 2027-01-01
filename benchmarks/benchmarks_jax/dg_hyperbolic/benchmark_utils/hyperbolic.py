"""Explicit/implicit DG for hyperbolic problems: degree, face flux, limiter, error.

Four problems, each with the constants of its former example, all in a
broken Taylor ``Q_p`` space stepped by ``TimeDiscreteDGscheme``:

==============  ==========================================  ==================
dataset         problem                                     reference at T
==============  ==========================================  ==================
``transport_1d``  ``u_t + u_x = 0``, periodic, Shu-Osher      ``u0`` (``T = 1``,
                  four-feature profile, 100 cells            one period)
``transport_2d``  ``u_t + (1, 1).grad u = 0``, periodic,      ``u0`` (``T = 1``,
                  Gaussian or top-hat pulse, 32 x 32 cells   one period)
``burgers``       ``u_t + (u^2/2)_x = 0``, ``u0 = sin(2 pi x)``, characteristics
                  ``u = 0`` at both ends, 100 cells          (``T = 0.15``)
``sod``           Euler, Sod's tube, 64 cells, Cartesian or  exact Riemann
                  non-uniform (3x finer right of ``x0``)     (``T = 0.2``)
==============  ==========================================  ==================

The solver axes are what the former examples varied: the degree ``p``
(0-2), the face ``flux`` (``llf`` -- local Lax-Friedrichs / Rusanov, the only
one defined for the scalar problems, where it is the exact upwind flux; on
Sod also ``hll``, ``hllc``, ``roe``, the finite-volume Riemann solvers applied
to the DG traces through ``HyperbolicFluxDG``), the ``tableau`` and the
Persson-Peraire artificial viscosity: the ``limiter`` axis is the on/off switch
of that ``ArtificialViscosity`` (not a slope limiter). Every row uses its
example's own time step rule:

* transport 1D, RK4: ``dt = 0.05 h / (2p + 1)``, limiter on or off;
* transport 2D, RK4: ``dt = C h / ((2p + 1) max|a|)``, ``C = 0.3`` without
  limiter, ``0.05`` with it (the example's smooth / discontinuous runs: the
  limiter's added diffusion has its own, parabolic, step limit);
* Burgers: explicit Euler ``dt = 0.15 h / (2p + 1)``, implicit Euler
  ``dt = 0.01``, its Newton steps solved by GMRES. The former example kept
  the default CG (symmetric positive definite only) on this non-symmetric
  system: measured 2026-09-25, P1 turns non-finite at step 4 with CG and
  runs clean with GMRES (P0 is identical with both, 2.72e-02 in L1);
* Sod, SSPRK3: ``dt = 0.15 h_min / ((2p + 1) 3)``, artificial viscosity
  always on (``kappa = 0.5``, ``nu0 = 0.15``), ``quad_order = 3``.

Other tableaux are skipped: no step rule was ever recorded for them.

The errors are sampled at 2000 cell-free midpoints ``(i + 1/2)/2000`` in 1D,
a 200 x 200 grid of them in 2D: ``l1 = mean |u_h - u|`` (the L1 norm, the
domain has measure one) and ``l2`` the relative L2 error, on ``u`` -- on the
density for Sod, whose ``l1_velocity`` and ``l1_pressure`` travel next to it.
The time loop runs twice: ``time_first`` includes its compilation,
``time_second`` does not.

Burgers: the reference is the method of characteristics, valid only before
the break time ``t_b = 1 / (2 pi) ~ 0.159``; the former example overlaid it
on its snapshots up to ``t = 0.15`` and showed the later ones (``t = 0.30``)
as DG-only. The benchmark measures what it measured: the error at
``t = 0.15``, when the front is at ``94 %`` of its break steepness. Nothing
past the shock is measured.

Recorded by the former examples
-------------------------------
* Sod (``1d_sod_shock_tube.py``, ``p = 2``, 64 cells): ``nu0 = 0.15`` was
  picked from a sweep over ``[2, 0.02]``; it halves the contact's width
  against ``nu0 = 2`` (about 0.035 against 0.07 in ``x``), with the minimum
  density within 0.001 of the exact 0.125. Below ``nu0 ~ 0.05`` HLL (and LLF
  at ``p = 1``) grows a spurious stationary spike at ``x0 = 0.5``, a strong
  shock starting on a cell interface; HLLC and Roe are robust to it. At
  ``nu0 = 0.15`` the four fluxes' density profiles differ by only 0.2-0.5 %
  of the density range.
* Transport 2D: with ``a = (1, 1)`` the isotropic Rusanov bound
  ``max(|a_x|, |a_y|)`` equals ``|a.n|`` on every face of the Cartesian mesh,
  so LLF is the exact upwind flux there too.

Measured 2026-09-25 (``make run_test``)
---------------------------------------
============================  ===============  ========  ========  =====  ===========
row                           dataset          L1        L2 rel.   steps  run / first
============================  ===============  ========  ========  =====  ===========
P1, LLF, RK4                  transport_1d     5.56e-02  7.76e-02  6000   0.40 / 4.9 s
P1, LLF, RK4                  2D Gaussian      1.53e-03  4.65e-03  320    0.55 / 9.1 s
P1, LLF, explicit Euler       burgers          1.40e-03  7.32e-03  300    0.004 / 0.9 s
P1, LLF, implicit Euler       burgers          1.31e-02  3.27e-02  15     0.016 / 2.7 s
P2, HLLC, SSPRK3, AV          sod, Cartesian   4.68e-03  1.83e-02  1280   0.27 / 11.5 s
P2, HLLC, SSPRK3, AV          sod, non-unif.   6.70e-03  2.09e-02  1920   0.52 / 20.8 s
============================  ===============  ========  ========  =====  ===========

(Sod: L1 of the density; velocity / pressure 8.96e-03 / 3.93e-03 on the
Cartesian mesh, 1.08e-02 / 6.10e-03 on the non-uniform one.) "first" is the
first time loop, compilation included: it is 10 to 150 times the second.

⚠ The non-uniform mesh, three times finer where the contact and the shock
travel, is LESS accurate than the Cartesian one at the same cell count, on
all three variables. Its left half is twice as coarse as the Cartesian mesh,
and the rarefaction lives there; which region the extra error sits in was
not measured.

⚠ ``ArtificialViscosity`` sits in the time scheme's ``aux_data``. It had no
value equality when this was measured (a fresh one per row recompiled the
whole time loop, Sod: 11.7 s for every repetition); it is a ``ValueEquality``
now (``dg/notes/other_dg_schemes.md``), so equal ones share the executable.
The problems below still build theirs once; with that, the second benchopt
repetition of a Sod row fell to 0.27 s.

Former examples (``dg/time_dependent/2d_transport_equation.py`` and
``1d_burgers_equation.py`` no longer exist, they were folded into this
benchmark), and the comparisons of ``1d_sod_shock_tube.py``
(kept, reduced to its Cartesian mesh and the HLLC flux) and of
``1d_transport_equation.py`` (kept as it is).
"""

from __future__ import annotations

import functools
import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
    EulerHLLCFlux,
    EulerRoeFlux,
    HLLFlux,
    euler_hll_wave_speeds,
)
from scimba_jax.linear_approximation.galerkin.dg.artificial_viscosity import (
    ArtificialViscosity,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    HyperbolicFluxDG,
    LocalLaxFriedrichsFlux,
)
from scimba_jax.linear_approximation.galerkin.dg.periodic_dg_scheme import (
    PeriodicEllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.advection_reaction_weak_form import (  # noqa: E501
    AdvectionReactionWeakForm,
    make_advection_flux_fns,
)
from scimba_jax.physical_models.classical_weakform.conservation_law_fluxes import (
    burgers_flux,
    dburgers_flux,
    make_linear_advection_flux_fns,
)
from scimba_jax.physical_models.classical_weakform.conservation_law_weak_form import (
    ConservationLawWeakForm1D,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    EulerWeakForm1D,
    euler_exact_riemann,
    make_euler_flux_fns,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.time_discrete.butcher_tableau import (
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_rk4_tableau,
    build_ssprk3_tableau,
)

TABLEAUX = {
    "rk4": build_rk4_tableau,
    "ssprk3": build_ssprk3_tableau,
    "explicit_euler": build_explicit_euler_tableau,
    "implicit_euler": build_implicit_euler_tableau,
}
FLUXES = ("llf", "hll", "hllc", "roe")
N_SAMPLES = {1: 2000, 2: 200}  # midpoints per axis for the sampled errors


# ── Transport 1D: the Shu-Osher profile (1d_transport_equation.py) ───────────

TRANSPORT_1D_SPEED = 1.0
transport_flux, dtransport_flux = make_linear_advection_flux_fns(TRANSPORT_1D_SPEED)


def _gaussian(x, beta, z):
    return scimba.xp.exp(-beta * (x - z) ** 2)


def _ellipse(x, alpha, a):
    return scimba.xp.sqrt(scimba.xp.maximum(1.0 - alpha**2 * (x - a) ** 2, 0.0))


def shu_osher(x):
    """Shu & Osher's four features, rescaled to ``[0, 1]`` and lifted to ``[1, 2]``."""
    x0 = 2.0 * x[0] - 1.0
    a, z, delta, alpha = 0.5, -0.7, 0.005, 10.0
    beta = scimba.xp.log(2.0) / (36.0 * delta**2)
    gaussian_bump = (
        _gaussian(x0, beta, z - delta)
        + _gaussian(x0, beta, z + delta)
        + 4.0 * _gaussian(x0, beta, z)
    ) / 6.0
    ellipse_bump = (
        _ellipse(x0, alpha, a - delta)
        + _ellipse(x0, alpha, a + delta)
        + 4.0 * _ellipse(x0, alpha, a)
    ) / 6.0
    triangle = 1.0 - scimba.xp.abs(10.0 * (x0 - 0.1))
    val = scimba.xp.where(
        (x0 >= -0.8) & (x0 <= -0.6),
        gaussian_bump,
        scimba.xp.where(
            (x0 >= -0.4) & (x0 <= -0.2),
            1.0,
            scimba.xp.where(
                (x0 >= 0.0) & (x0 <= 0.2),
                triangle,
                scimba.xp.where((x0 >= 0.4) & (x0 <= 0.6), ellipse_bump, 0.0),
            ),
        ),
    )
    return val + 1.0


def shu_osher_at(x, t):
    """Exact solution: one full period returns ``u0``."""
    return shu_osher(x)


# ── Transport 2D: Gaussian / top-hat pulses (2d_transport_equation.py) ───────

TRANSPORT_2D_SPEED = scimba.xp.array([1.0, 1.0])
advection_flux_fn, advection_dflux_fn = make_advection_flux_fns(TRANSPORT_2D_SPEED)


def gaussian_pulse(x):
    """Smooth Gaussian pulse, off-centre so the advection shows in x and y."""
    x0, y0, sigma = 0.3, 0.3, 0.08
    r2 = (x[0] - x0) ** 2 + (x[1] - y0) ** 2
    return 1.0 + scimba.xp.exp(-r2 / (2.0 * sigma**2))


def top_hat(x):
    """Discontinuous top-hat pulse."""
    x0, x1, y0, y1 = 0.2, 0.4, 0.2, 0.4
    inside = (x[0] >= x0) & (x[0] <= x1) & (x[1] >= y0) & (x[1] <= y1)
    return 1.0 + scimba.xp.where(inside, 1.0, 0.0)


def gaussian_pulse_at(x, t):
    """Exact solution: one full period returns ``u0``."""
    return gaussian_pulse(x)


def top_hat_at(x, t):
    """Exact solution: one full period returns ``u0``."""
    return top_hat(x)


# ── Burgers (1d_burgers_equation.py) ─────────────────────────────────────────

BURGERS_T_BREAK = 1.0 / (2.0 * np.pi)


def burgers_u0(x):
    """``sin(2 pi x)``, elementwise (a point of shape ``(1,)`` or a scalar)."""
    return scimba.xp.sin(2.0 * scimba.xp.pi * x)


def _burgers_du0(x):
    return 2.0 * scimba.xp.pi * scimba.xp.cos(2.0 * scimba.xp.pi * x)


def burgers_at(x, t):
    """Method of characteristics: ``x = x0 + u0(x0) t`` by Newton, ``t < t_b``."""

    def newton_step(x0, _):
        residual = x0 + burgers_u0(x0) * t - x[0]
        return x0 - residual / (1.0 + _burgers_du0(x0) * t), None

    x0, _ = scimba.lax.scan(newton_step, x[0], xs=None, length=50)
    return burgers_u0(x0)


def zero_datum(x):
    """Homogeneous Dirichlet datum."""
    return scimba.xp.zeros(1)


# ── Sod (1d_sod_shock_tube.py) ───────────────────────────────────────────────

GAMMA = 1.4
SOD_X0 = 0.5
SOD_LEFT = (1.0, 0.0, 1.0)  # (rho, u, p)
SOD_RIGHT = (0.125, 0.0, 0.1)
SOD_XI_B = 0.25  # logical breakpoint: this fraction of cells covers the left half
SOD_SPEED_SCALE = 3.0
euler_flux, euler_wave_speed = make_euler_flux_fns(GAMMA)
euler_pde = EulerPDE(dim=1, gamma=GAMMA)
_sod_exact = euler_exact_riemann(SOD_LEFT, SOD_RIGHT, GAMMA)


def sod_state(x):
    """Riemann data, also the Dirichlet datum (no wave reaches the ends)."""
    rho = scimba.xp.where(x[0] < SOD_X0, SOD_LEFT[0], SOD_RIGHT[0])
    p = scimba.xp.where(x[0] < SOD_X0, SOD_LEFT[2], SOD_RIGHT[2])
    u = scimba.xp.where(x[0] < SOD_X0, SOD_LEFT[1], SOD_RIGHT[1])
    mom = rho * u
    energy = p / (GAMMA - 1.0) + 0.5 * rho * u * u
    return scimba.xp.stack([rho, mom, energy])


def _refine_forward(xi):
    """Logical -> physical, piecewise linear, ``phi(XI_B) = X0``."""
    t = xi[0]
    left = (SOD_X0 / SOD_XI_B) * t
    right = SOD_X0 + ((1.0 - SOD_X0) / (1.0 - SOD_XI_B)) * (t - SOD_XI_B)
    return scimba.xp.where(t <= SOD_XI_B, left, right).reshape(1)


def _refine_backward(x):
    """Physical -> logical, the exact inverse of ``_refine_forward``."""
    y = x[0]
    left = (SOD_XI_B / SOD_X0) * y
    right = SOD_XI_B + ((1.0 - SOD_XI_B) / (1.0 - SOD_X0)) * (y - SOD_X0)
    return scimba.xp.where(y <= SOD_X0, left, right).reshape(1)


_MAPPING_REFINE = InvertibleFunction(_refine_forward, _refine_backward)


# ── Problems ─────────────────────────────────────────────────────────────────


def _transport_1d_dt(h, order, limiter, tableau):
    return 0.05 * h / (2 * order + 1)


def _transport_2d_dt(h, order, limiter, tableau):
    cfl = 0.05 if limiter else 0.3
    speed_max = float(scimba.xp.max(scimba.xp.abs(TRANSPORT_2D_SPEED)))
    return cfl * h / ((2 * order + 1) * speed_max)


def _burgers_dt(h, order, limiter, tableau):
    return 0.01 if tableau == "implicit_euler" else 0.15 * h / (2 * order + 1)


def _sod_dt(h, order, limiter, tableau):
    return 0.15 * h / ((2 * order + 1) * SOD_SPEED_SCALE)


@functools.lru_cache(maxsize=None)
def problem(name, variant=None):
    """The problem's data, one object per ``(name, variant)`` (a stable key)."""
    if name == "transport_1d":
        return dict(
            name=name,
            dim=1,
            out_dim=1,
            n_cells=100,
            t_final=1.0,
            weak_form=ConservationLawWeakForm1D(dim=1, flux_fn=transport_flux),
            fluxes={"llf": LocalLaxFriedrichsFlux(transport_flux, dtransport_flux)},
            artificial_viscosity=ArtificialViscosity(wave_speed=dtransport_flux),
            tableaux=("rk4",),
            limiters=(False, True),
            dt_rule=_transport_1d_dt,
            u0=shu_osher,
            exact=shu_osher_at,
            dirichlet=None,
            periodic=True,
            quad_order=None,
            mesh=None,
        )
    if name == "transport_2d":
        u0, exact = {
            "gaussian": (gaussian_pulse, gaussian_pulse_at),
            "top_hat": (top_hat, top_hat_at),
        }[variant]
        return dict(
            name=name,
            dim=2,
            out_dim=1,
            n_cells=32,
            t_final=1.0,
            weak_form=AdvectionReactionWeakForm(dim=2, speed=TRANSPORT_2D_SPEED),
            fluxes={
                "llf": LocalLaxFriedrichsFlux(advection_flux_fn, advection_dflux_fn)
            },
            artificial_viscosity=ArtificialViscosity(wave_speed=advection_dflux_fn),
            tableaux=("rk4",),
            limiters=(False, True),
            dt_rule=_transport_2d_dt,
            u0=u0,
            exact=exact,
            dirichlet=None,
            periodic=True,
            quad_order=None,
            mesh=None,
        )
    if name == "burgers":
        return dict(
            name=name,
            dim=1,
            out_dim=1,
            n_cells=100,
            t_final=0.15,
            weak_form=ConservationLawWeakForm1D(dim=1, flux_fn=burgers_flux),
            fluxes={"llf": LocalLaxFriedrichsFlux(burgers_flux, dburgers_flux)},
            artificial_viscosity=ArtificialViscosity(wave_speed=dburgers_flux),
            tableaux=("explicit_euler", "implicit_euler"),
            limiters=(False, True),
            dt_rule=_burgers_dt,
            u0=burgers_u0,
            exact=burgers_at,
            dirichlet=zero_datum,
            periodic=False,
            quad_order=None,
            mesh=None,
        )
    if name == "sod":
        return dict(
            name=name,
            dim=1,
            out_dim=3,
            n_cells=64,
            t_final=0.2,
            weak_form=EulerWeakForm1D(dim=1, gamma=GAMMA),
            fluxes={
                "llf": LocalLaxFriedrichsFlux(euler_flux, euler_wave_speed),
                "hll": HyperbolicFluxDG(
                    HLLFlux(euler_hll_wave_speeds(GAMMA)), euler_pde
                ),
                "hllc": HyperbolicFluxDG(EulerHLLCFlux(GAMMA), euler_pde),
                "roe": HyperbolicFluxDG(EulerRoeFlux(GAMMA), euler_pde),
            },
            artificial_viscosity=ArtificialViscosity(
                wave_speed=euler_wave_speed, kappa=0.5, nu0=0.15
            ),
            tableaux=("ssprk3",),
            limiters=(True,),
            dt_rule=_sod_dt,
            u0=sod_state,
            exact=None,
            dirichlet=sod_state,
            periodic=False,
            quad_order=3,
            mesh=variant,
        )
    raise ValueError(f"unknown problem {name!r}")


# ── Discretisation ───────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def local_basis(order, out_dim):
    """The reference Taylor basis callable, one object per ``(order, out_dim)``."""
    return lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=out_dim)


def make_mesh(prob, order):
    """The mesh and its smallest cell size."""
    dim, n = prob["dim"], prob["n_cells"]
    quad_order = prob["quad_order"] or order + 3
    if prob["mesh"] == "nonuniform":
        h_min = min(SOD_X0 / (SOD_XI_B * n), (1.0 - SOD_X0) / ((1.0 - SOD_XI_B) * n))
        mesh = Mesh(
            dim=1,
            n_cells=[n],
            ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
            mapping=Mapping(mappings=[_MAPPING_REFINE]),
            is_identity_mapping=False,
        )
        return mesh, h_min
    return cartesian_mesh(n_cells=[n] * dim, quad_order=quad_order), 1.0 / n


def build(prob, order, flux, tableau, limiter):
    """The row's time scheme and step count."""
    mesh, h_min = make_mesh(prob, order)
    out_dim = prob["out_dim"]
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** prob["dim"],
        out_dim=out_dim,
        mesh=mesh,
        local_basis=local_basis(order, out_dim),
        basis_type="scalar" if out_dim == 1 else "vec",
    )
    variables = VariablesDG(basis=basis, nb_variables=out_dim)
    dt = prob["dt_rule"](h_min, order, limiter, tableau)
    nt = round(prob["t_final"] / dt)
    extra = {"scheme_cls": PeriodicEllipticDGscheme} if prob["periodic"] else {}
    if tableau == "implicit_euler":
        # The Newton system is non-symmetric (advection): GMRES, not the
        # default CG (see the module docstring).
        extra["solver"] = NewtonKrylov(tol=1e-13, cg_solver="gmres")
    # One ArtificialViscosity per problem, built with it: the object sits in
    # the scheme's aux_data (it compares by value now; built once anyway).
    av = prob["artificial_viscosity"] if limiter else None
    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=prob["weak_form"],
        variables=variables,
        flux=prob["fluxes"][flux],
        butcher_tableau=TABLEAUX[tableau](),
        dt=dt,
        dirichlet=prob["dirichlet"],
        artificial_viscosity=av,
        **extra,
    )
    return scheme, nt, dt


# ── Errors ───────────────────────────────────────────────────────────────────


def sample_points(dim):
    """Cell-free midpoints of a uniform grid of the unit square."""
    n = N_SAMPLES[dim]
    axis = (np.arange(n) + 0.5) / n
    grids = np.meshgrid(*([axis] * dim), indexing="ij")
    return scimba.xp.asarray(np.stack([g.ravel() for g in grids], axis=1))


def errors(prob, variables, t):
    """``(l1, l2, l1_velocity, l1_pressure)`` against the reference at ``t``."""
    x = sample_points(prob["dim"])
    values = np.asarray(variables.evaluate(x))
    if prob["name"] == "sod":
        mom, energy = values[:, 1], values[:, 2]
        rho = values[:, 0]
        vel = mom / rho
        pressure = (GAMMA - 1.0) * (energy - 0.5 * mom * vel)
        rho_ex, vel_ex, p_ex = _sod_exact(np.asarray(x[:, 0]) - SOD_X0, t)
        field, exact = rho, rho_ex
        l1_velocity = float(np.mean(np.abs(vel - vel_ex)))
        l1_pressure = float(np.mean(np.abs(pressure - p_ex)))
    else:
        field = values[:, 0]
        exact = np.asarray(scimba.vmap(lambda p: prob["exact"](p, t))(x))
        l1_velocity = l1_pressure = float("nan")
    diff = field - exact
    l1 = float(np.mean(np.abs(diff)))
    l2 = float(np.sqrt(np.mean(diff**2) / np.mean(exact**2)))
    return l1, l2, l1_velocity, l1_pressure


def skip_reason(prob, order, flux, tableau, limiter):
    """Why a row is not run, or ``None``."""
    if flux not in prob["fluxes"]:
        return "HLL / HLLC / Roe are Euler Riemann solvers: Sod only"
    if tableau not in prob["tableaux"]:
        return f"no time step rule recorded for {tableau} on {prob['name']}"
    if limiter not in prob["limiters"]:
        return "Sod always ran with artificial viscosity (nu0 = 0.15 tuned for it)"
    return None


def run_row(prob, order, flux, tableau, limiter):
    """One benchmark row."""
    scheme, nt, dt = build(prob, order, flux, tableau, limiter)
    dofs = scheme.initialize(prob["u0"])
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        final, _ = scheme.solve(dofs, t0=0.0, nt=nt, no_tqdm=True, keep_history=False)
        final = scimba.block_until_ready(final)
        timings.append(time.perf_counter() - start)
    stable = bool(np.all(np.isfinite(np.asarray(final))))
    if stable:
        l1, l2, l1_velocity, l1_pressure = errors(prob, scheme.variables, nt * dt)
    else:
        l1 = l2 = l1_velocity = l1_pressure = float("inf")
    return dict(
        l1=l1,
        l2=l2,
        l1_velocity=l1_velocity,
        l1_pressure=l1_pressure,
        n_cells=prob["n_cells"],
        n_dofs=int(scimba.xp.size(final)),
        nt=nt,
        stable=stable,
        time_first=timings[0],
        time_second=timings[1],
    )
