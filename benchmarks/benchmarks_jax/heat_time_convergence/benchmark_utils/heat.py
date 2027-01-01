"""Runge-Kutta in time, FEM (Lagrange / B-splines) or DG in space, on the heat equation.

    du/dt - Delta u = 0   on (0,1)^d,   u = 0 on the boundary,
    u(x, 0) = prod_k sin(pi x_k),        u(x, t) = exp(-d pi^2 t) u(x, 0),

solved by ``TimeDiscreteFEscheme`` (a stationary ``LaplacianWeakForm`` plus a
Butcher tableau), ``T = 0.1`` in 1D and ``0.05`` in 2D -- the constants of
the former examples. ``discretisation="dg"`` solves the same problem with
``TimeDiscreteDGscheme`` in a broken ``Q_p`` Taylor space, the setup of the
former DG examples: SIPG flux with ``sigma = (p + 1)(p + 2)`` over the global
``h = 1/n`` (the mesh is uniform), ``quad_order = 4``, Dirichlet imposed
weakly through the flux. A third problem isolates the Runge-Kutta bookkeeping:
``du/dt = -u`` (the reaction weak form ``c u v``, no derivative), one step,
whose local error must fall at order ``p + 1``.

Two studies per row, each from three runs:

* ``time``: fixed mesh, ``N``, ``2N``, ``4N`` steps. The order is measured by
  SELF-convergence, ``log2(|u_N - u_2N| / |u_2N - u_4N|)``: the spatial error
  cancels exactly, where comparing to the exact solution mixes it in (the
  former example needed a fine P2 mesh to see explicit Euler's order 1);
* ``space``: fixed ``dt``, ``n``, ``2n``, ``4n`` cells, error against the
  exact solution; the order ``p + 1`` in L2. Only for tableaux of order >= 2:
  with a first-order tableau the time error masks the spatial order unless
  the step count reaches the tens of thousands (the former example used
  ``2^15`` steps).

⚠ Found by this benchmark, fixed in ``TimeDiscreteFEscheme.initialize``: the
initial projection ignored the Dirichlet datum, its boundary DOFs were
``O(h^3)`` off, and the first step's jolt cost a term ``C h^3 dt`` -- RK4 read
order 1.00 (differences 2.93e-8, 1.46e-8, 7.32e-9), Heun drifted towards 2.
With the constrained projection: RK4 4.00, Heun 2.00, Pareschi-Russo 2.01.

Explicit tableaux run on Q1 only, at ``dt = 0.8`` times the stability limit
``2 / lambda_max`` (``2.785 / lambda_max`` for RK4), with ``lambda_max(M^-1 K)
= 12 d / h^2`` for consistent-mass Q1: ``dt/h^2 = 0.167`` in 1D, the
threshold the former example measured. The limit shrinks fast with the
degree, so higher degrees are left to the implicit tableaux.

DG has no such closed form (the SIPG penalty adds to the stiffness, the
broken mass has no inter-cell coupling), so its limit is COMPUTED, not
guessed: ``lambda_max`` is the largest generalized eigenvalue of the scheme's
own assembled stiffness and mass Jacobians (``scipy.linalg.eigh``), as the
former ``1d_heat_equation_with_diagnostics.py`` did. It recorded
``dt_crit / h^2 ~ 0.034`` for explicit Euler on 10 P1 cells, about 5 times
stricter than FEM's 0.167.

Measured 2026-09-25 (``make run_test``, 1D time study, 16 cells): the
computed DG limit gives ``dt_crit / h^2 = 0.0337`` on 10 P1 cells (the
recorded 0.034) and 0.0335 on 16, so explicit Euler takes 3824 steps where
FEM Q1 takes a few hundred. Observed orders, DG P1 / P2 (FEM Q1 / Q2):
implicit Euler 0.95 / 0.95 (0.95 / 0.95), Crank-Nicolson 1.93 / 2.00
(2.00 / 2.00), explicit Euler 1.00 on P1; final relative errors within 1 %
of the FEM ones (implicit Euler 1.20e-02 against 1.20e-02 on degree 1).
DG P1 Crank-Nicolson is the only row that trails its FEM twin: CN is not
L-stable, and the SIPG penalty puts the top of the DG spectrum 5 times
higher, where CN damps least -- a plausible cause, not a measured one.

Former examples: ``fem/solve/time_dependent/1d_heat_equation.py``,
``1d_heat_equation_with_diagnostics.py``, ``2d_heat_equation_with_diagnostics.py``;
``dg/time_dependent/1d_heat_equation.py`` and
``1d_heat_equation_with_diagnostics.py`` (the DG rows).
"""

from __future__ import annotations

import functools
import math

import numpy as np
import scipy.linalg

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_bspline_basis,
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap, LagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_crank_nicolson_tableau,
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
    build_rk2_tableau,
    build_rk4_tableau,
)

# name -> (builder, order, explicit, stability constant of the real axis)
TABLEAUX = {
    "explicit_euler": (build_explicit_euler_tableau, 1, True, 2.0),
    "heun": (build_rk2_tableau, 2, True, 2.0),
    "rk4": (build_rk4_tableau, 4, True, 2.785),
    "implicit_euler": (build_implicit_euler_tableau, 1, False, None),
    "crank_nicolson": (build_crank_nicolson_tableau, 2, False, None),
    "pareschi_russo": (build_pareschi_russo_tableau, 2, False, None),
}
T_FINAL = {1: 0.1, 2: 0.05}
# Time study: the mesh, and N for the implicit tableaux (N, 2N, 4N steps).
TIME_CELLS = {1: 16, 2: 10}
TIME_STEPS = {1: 8, 2: 4}
# Space study: cells n, 2n, 4n at a step count that keeps the time error below.
SPACE_CELLS = {1: 4, 2: 4}
SPACE_STEPS = {1: 1024, 2: 256}
ODE_STEPS = (0.1, 0.05)
DG_QUAD_ORDER = 4  # the former DG examples' quadrature


# ── Spaces: module-level callables, one object per key (a stable compile key) ─


def identity(x):
    """The identity mapping of the unit cube."""
    return x


def zero_source(x):
    """No source."""
    return scimba.xp.zeros(())


def zero_datum(x):
    """Homogeneous Dirichlet datum."""
    return scimba.xp.zeros(1)


@functools.lru_cache(maxsize=None)
def local_basis(family, order, regularity):
    """The reference basis callable, one object per ``(family, order, r)``."""
    if family == "lagrange":
        return lambda y, i, m: local_lagrange_basis(y, i, m, order=order, out_dim=1)
    if family == "taylor":
        return lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1)
    return lambda y, i, m: local_bspline_basis(
        y, i, m, order=order, regularity=regularity, out_dim=1
    )


def make_variables(dim, n_cells, family, order, regularity):
    """``Q_p`` Lagrange or ``S^{p,r}`` B-splines on ``n_cells^dim`` cells."""
    mesh = Mesh(
        dim=dim,
        n_cells=(n_cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=max(4, order + 2)),
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )
    extra = {} if family == "lagrange" else {"spline_regularity": regularity}
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=local_basis(family, order, regularity),
        **extra,
    )
    dof_map = LagrangeDofMap if family == "lagrange" else BSplineDofMap
    return VariablesFE(basis=basis, nb_variables=1, dof_map=dof_map)


def make_dg_variables(dim, n_cells, order):
    """Broken ``Q_p`` Taylor space on ``n_cells^dim`` cells (the former DG setup)."""
    mesh = cartesian_mesh(n_cells=[n_cells] * dim, quad_order=DG_QUAD_ORDER)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=local_basis("taylor", order, 0),
    )
    return VariablesDG(basis=basis, nb_variables=1)


# ── The heat problem ──────────────────────────────────────────────────────────


def u0(x):
    """``prod_k sin(pi x_k)``."""
    return scimba.xp.prod(scimba.xp.sin(scimba.xp.pi * x))


def u_exact(t, x):
    """``exp(-d pi^2 t) u0(x)``."""
    return scimba.xp.exp(-x.shape[0] * scimba.xp.pi**2 * t) * u0(x)


def dg_scheme(dim, tableau, order, n_cells, dt):
    """The former DG examples' scheme: SIPG, ``sigma = (p + 1)(p + 2)``, ``h = 1/n``."""
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=dim, f=zero_source),
        variables=make_dg_variables(dim, n_cells, order),
        flux=SIPGFlux(sigma=(order + 1) * (order + 2), h=1.0 / n_cells),
        butcher_tableau=TABLEAUX[tableau][0](),
        dt=dt,
        dirichlet=zero_datum,
    )


def heat_solve(discretisation, dim, tableau, family, order, regularity, n_cells, nt):
    """``u_h(T)`` after ``nt`` steps: ``(variables, dofs)``."""
    if discretisation == "dg":
        scheme = dg_scheme(dim, tableau, order, n_cells, T_FINAL[dim] / nt)
        dofs, _ = scheme.solve(
            scheme.initialize(u0), t0=0.0, nt=nt, no_tqdm=True, keep_history=False
        )
        return scheme.variables, scimba.block_until_ready(dofs)
    variables = make_variables(dim, n_cells, family, order, regularity)
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=dim, f=zero_source),
        variables=variables,
        butcher_tableau=TABLEAUX[tableau][0](),
        dt=T_FINAL[dim] / nt,
        dirichlet=zero_datum,
    )
    dofs, _ = scheme.solve(scheme.initialize(u0), t0=0.0, nt=nt)
    return variables, scimba.block_until_ready(dofs)


def l2_norms(variables, dofs, t):
    """``(||u_h - u(t)||, ||u(t)||)`` by the mesh's quadrature."""
    variables.dofsl = dofs
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    values = variables.evaluate_quad(points)
    exact = scimba.vmap(scimba.vmap(lambda x: u_exact(t, x)))(points).reshape(
        values.shape
    )
    error = scimba.xp.sum(weights[:, :, None] * (values - exact) ** 2)
    norm = scimba.xp.sum(weights[:, :, None] * exact**2)
    return float(scimba.xp.sqrt(error)), float(scimba.xp.sqrt(norm))


def difference(variables, first, second):
    """``||u_first - u_second||`` in L2, on one mesh."""
    variables.dofsl = first - second
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    values = variables.evaluate_quad(points)
    return float(scimba.xp.sqrt(scimba.xp.sum(weights[:, :, None] * values**2)))


@functools.lru_cache(maxsize=None)
def dg_lambda_max(dim, n_cells, order):
    """``lambda_max(M^-1 K)`` of the DG scheme, from its assembled Jacobians.

    The generalized symmetric eigenproblem ``K x = lambda M x`` on the
    stiffness (volume + SIPG faces + weak Dirichlet) and the broken mass, as
    the former ``1d_heat_equation_with_diagnostics.py`` computed it.
    """
    scheme = dg_scheme(dim, "explicit_euler", order, n_cells, 1.0)
    dofs = scheme.initialize(u0)
    spatial = scheme._build_spatial_scheme(
        0.0, scheme.spatial_weak_form_factory, scheme.flux
    )
    stiffness = np.asarray(EllipticDGscheme._jacobian_scheme(spatial, dofs))
    mass = np.asarray(EllipticDGscheme._jacobian_scheme(scheme._mass_scheme, dofs))
    return float(np.max(scipy.linalg.eigh(stiffness, mass, eigvals_only=True)))


def explicit_steps(discretisation, dim, tableau, n_cells):
    """Steps to reach ``T`` at 0.8 of the explicit stability limit.

    FEM: the Q1 consistent-mass ``lambda_max = 12 d / h^2``; DG: computed
    (:func:`dg_lambda_max`, P1 -- explicit rows run on degree 1 only).
    """
    if discretisation == "dg":
        lambda_max = dg_lambda_max(dim, n_cells, 1)
    else:
        lambda_max = 12.0 * dim * n_cells**2
    dt = 0.8 * TABLEAUX[tableau][3] / lambda_max
    return math.ceil(T_FINAL[dim] / dt)


# ── The studies ───────────────────────────────────────────────────────────────


def _row(error, rate, expected, n_cells, nt, n_dofs):
    finite = bool(np.isfinite(error)) and error < 1.0
    return dict(
        error=error if finite else float("inf"),
        rate=rate if finite else float("nan"),
        expected=expected,
        n_cells=n_cells,
        nt=nt,
        n_dofs=n_dofs,
        stable=finite,
    )


def time_study(discretisation, dim, tableau, family, order, regularity):
    """Self-convergence in ``dt`` on a fixed mesh (see the module docstring)."""
    n = TIME_CELLS[dim]
    base = (
        explicit_steps(discretisation, dim, tableau, n)
        if TABLEAUX[tableau][2]
        else TIME_STEPS[dim]
    )
    runs = [
        heat_solve(discretisation, dim, tableau, family, order, regularity, n, k * base)
        for k in (1, 2, 4)
    ]
    variables = runs[0][0]
    coarse = difference(variables, runs[0][1], runs[1][1])
    fine = difference(variables, runs[1][1], runs[2][1])
    error, norm = l2_norms(variables, runs[2][1], T_FINAL[dim])
    return _row(
        error / norm,
        math.log2(coarse / fine) if fine > 0 else float("nan"),
        TABLEAUX[tableau][1],
        n,
        4 * base,
        int(scimba.xp.size(variables.dofsl)),
    )


def space_study(discretisation, dim, tableau, family, order, regularity):
    """Convergence in ``h`` against the exact solution, time error negligible."""
    errors, variables = [], None
    cells = [SPACE_CELLS[dim] * k for k in (1, 2, 4)]
    for n in cells:
        nt = (
            explicit_steps(discretisation, dim, tableau, n)
            if TABLEAUX[tableau][2]
            else SPACE_STEPS[dim]
        )
        variables, dofs = heat_solve(
            discretisation, dim, tableau, family, order, regularity, n, nt
        )
        error, norm = l2_norms(variables, dofs, T_FINAL[dim])
        errors.append(error / norm)
    return _row(
        errors[-1],
        math.log2(errors[-2] / errors[-1]),
        order + 1,
        cells[-1],
        nt,
        int(scimba.xp.size(variables.dofsl)),
    )


_REACTION = EllipticWeakForm(
    dim=1,
    A=lambda x: scimba.xp.zeros((1, 1)),
    b=lambda x: scimba.xp.zeros(1),
    c=lambda x: scimba.xp.ones(()),
    f=lambda x: scimba.xp.zeros(()),
)


def ode_study(tableau):
    """``du/dt = -u`` from ``u = 1``, one step: the local error, order ``p+1``."""
    errors = []
    for dt in ODE_STEPS:
        variables = make_variables(1, 2, "lagrange", 1, 0)
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=_REACTION,
            variables=variables,
            butcher_tableau=TABLEAUX[tableau][0](),
            dt=dt,
        )
        u1 = scheme.step(scimba.xp.ones_like(variables.dofsl), 0.0)
        errors.append(float(scimba.xp.abs(u1.reshape(-1)[0] - scimba.xp.exp(-dt))))
    return _row(
        errors[-1],
        math.log(errors[0] / errors[1]) / math.log(ODE_STEPS[0] / ODE_STEPS[1]),
        TABLEAUX[tableau][1] + 1,
        2,
        1,
        3,
    )


def skip_reason(problem, study, discretisation, tableau, family, order, regularity):
    """Why a row is not run, or ``None``."""
    explicit = TABLEAUX[tableau][2]
    if discretisation == "dg" and family != "taylor":
        return "DG runs the broken Taylor basis of the former DG examples"
    if discretisation == "fem" and family == "taylor":
        return "the Taylor basis is discontinuous: DG only"
    if family == "bspline" and regularity >= order:
        return "continuity r must be below the degree p"
    if problem == "ode" and discretisation == "dg":
        return "the ODE check depends on the tableau only (run once, with FEM)"
    if problem == "ode":
        if study != "time" or family != "lagrange" or order != 1:
            return "the ODE check depends on the tableau only (one row each)"
        return None
    if explicit and order != 1:
        return "explicit tableaux run on Q1: their dt ~ h^2 limit shrinks with p"
    if study == "space" and TABLEAUX[tableau][1] < 2:
        return "a first-order tableau masks the spatial order at affordable dt"
    return None


def run_row(problem, dim, study, discretisation, tableau, family, order, regularity):
    """One benchmark row."""
    if problem == "ode":
        return ode_study(tableau)
    if study == "time":
        return time_study(discretisation, dim, tableau, family, order, regularity)
    return space_study(discretisation, dim, tableau, family, order, regularity)
