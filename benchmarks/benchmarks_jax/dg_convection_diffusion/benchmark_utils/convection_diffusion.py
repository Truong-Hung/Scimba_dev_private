"""1D DG convection-diffusion: which face terms, which regime, which basis.

    -div(A grad u) + b.grad u + c u = f   on (0, 1),   u = 0 at both ends,

solved by ``EllipticDGscheme`` in a broken Q_p space (Lagrange or Taylor
local basis), with the constants of the former examples:

    regime                          A        b   c   exact solution
    diffusion                       1 + x    0   0   sin(pi x)
    diffusion_advection             1 + x    2   0   sin(pi x)
    diffusion_advection_reaction    1 + x    2   1   sin(pi x)
    convection_dominated            1 / Pe   1   0   boundary layer, Pe = 90
    advection_dominated             1 / Pe   1   0   boundary layer, Pe = 500

The two boundary-layer regimes solve ``u' - u''/Pe = r``, ``r = 1.5``, whose
solution is ``u = r (x - (exp(Pe x) - 1) / (exp(Pe) - 1))``: a ramp and an
exponential layer of width ``1/Pe`` at ``x = 1``. ``Pe = 90`` is test case
mu(2) of the reference paper; ``Pe = 500`` is the former upwind example's
case, where the centred scheme has no chance: the layer is ``2e-3`` wide, so
every mesh below ~500 cells leaves it unresolved, with a cell Peclet number
``Pe h`` far above one.

The face terms (``flux``)
-------------------------
scimba writes the advection term in NON-CONSERVATIVE form: ``EllipticWeakForm``
contributes ``sum_K int_K (b.grad u) v``, a pure volume term with no face
contribution. Relative to that form, integrating the conservative form by parts
cell by cell gives the face term

    -(b.n) [[u]] {{v}}   +   1/2 |b.n| [[u]] [[v]]
     ^ coupling: consistency    ^ penalty: stability

and the four rows compose the diffusion penalty with none, one or both halves:

* ``sipg``: SIPG alone, no advection face term (what the former copies did);
* ``sipg_centred``: SIPG + the coupling only (``UpwindFlux(scale=0)``, which
  its docstring calls "the centred scheme"; ``CenteredFlux`` is the average
  of ``u`` itself, with no ``b.n`` -- not a face term of this weak form);
* ``sipg_upwind``: SIPG + coupling + ``1/2 |b.n|`` jump penalty
  (``SumFlux([SIPGFlux, UpwindFlux()])``, the kept example's flux);
* ``nipg_upwind``: the same with the non-symmetric interior penalty.

The penalty is ``sigma = p (p + 1)`` on the LOCAL face size, the value of the
former examples (their global ``h = 1/n`` is the same on a uniform mesh). With
``b = 0`` the advection face term vanishes, so ``sipg_centred`` and
``sipg_upwind`` repeat the ``sipg`` row and are skipped on ``diffusion``.

What the upwind term buys, and why a penalty is no substitute
-------------------------------------------------------------
``UpwindFlux`` used to carry only the penalty -- and a penalty alone is not
upwinding: it damps jumps symmetrically without carrying anything downstream.
Recorded by the former ``solve_1d_advection_dominated_upwind.py`` at
``Pe = 500``, Q1 Lagrange, 16 cells (the same numbers are in ``UpwindFlux``'s
docstring):

==============================  ===========  ==========
flux                            L2 relative  overshoot
==============================  ===========  ==========
SIPG alone                      4.7e-02      1.4e-03
SIPG + penalty only (old)       4.1e-01      1.20
SIPG + full upwind term         1.1e-02      1e-17
==============================  ===========  ==========

The overshoot (``overshoot`` below: the largest excursion of ``u_h`` outside
the exact range, in the units of ``u``, whose amplitude is ``r = 1.5``) is the
diagnostic that separates them: a real upwind scheme is monotone and prints
zero to machine precision, long before the L2 error says anything. Below
~500 cells the layer is unresolved and an order of convergence is
meaningless at ``Pe = 500``; the former example recorded the order coming
back past it, 2 for Q1: ``6.30e-03 -> 1.92e-03 -> 4.76e-04`` at
``n = 512 / 1024 / 2048``. The penalty-only flux no longer exists in the
library, so it is not a row here.

Measured 2026-09-25 (``make run_test``: Q1 Lagrange, refinement 0), relative
L2 error / overshoot at the fine mesh:

================  =================  =================  ===================
flux              DAR, 10 cells      Pe = 90, 10 cells  Pe = 500, 16 cells
================  =================  =================  ===================
``sipg``          6.4e-03 / 5.0e-03  7.7e-02 / -1.6e-4  4.73e-02 / 1.42e-03
``sipg_centred``  8.0e-03 / 2.0e-03  3.7e-01 / 0.96     4.8e-01 / 1.01
``sipg_upwind``   7.9e-03 / 1.9e-03  6.7e-02 / 5e-12    1.11e-02 / 1e-16
``nipg_upwind``   6.7e-03 / 1.3e-02  2.9e-01 / 0.87     4.9e-01 / 1.43
================  =================  =================  ===================

The recorded 16-cell lesson is reproduced to the digits. Observed orders on
DAR (5 -> 10 cells): 2.54, 2.16, 2.06, 2.17. The centred coupling alone
oscillates as badly as the old penalty alone: both halves are needed.

⚠ The ``nipg_upwind`` row of this table was measured BEFORE 2026-11-13, when
``NIPGFlux`` gained the ``n.<A>.n`` scaling of its penalty (as ``SIPGFlux``);
it is therefore the unscaled NIPG and no longer what ``make run_test`` gives.
Re-measure before quoting it.

⚠ ``nipg_upwind`` was NOT monotone on the layers, where ``sipg_upwind`` is.
Cause measured the same day (the scaling below was absent then):
``SIPGFlux`` scales its penalty by ``n.<A>.n``,
``NIPGFlux`` does not, so at ``A = 1/Pe`` the NIPG jump penalty is ``Pe``
times stronger than the SIPG one and pins the solution towards a continuous
one, which oscillates on an unresolved layer like continuous Galerkin does.
``NIPGFlux(sigma=2/500)`` (the scaling by hand) at ``Pe = 500``, 16 cells:
2.2e-02 / overshoot 9.3e-02, against 4.9e-01 / 1.43 unscaled.

The solve
---------
The system is NON-SYMMETRIC as soon as ``b != 0``. The former copies called
``EllipticDGscheme.solve`` with its defaults -- Newton-Krylov with CG
(``cg_solver="lax"``, symmetric positive definite only), which may stall or
diverge on it; the former upwind example sidestepped it with the assembled
dense Jacobian (``matrix_free=False``). Here every row is one Newton-Krylov
solve with flexible GMRES (``fgmres``, which reports its iteration count), no
preconditioner, ``tol = 1e-10``: the problem is linear, one Newton step
suffices when the Krylov solve reaches the tolerance.

Each row solves at ``n / 2`` and ``n`` cells, ``n = base * 2**refinement``
(``base = 10``: the former ``[5, 10, 20, 40, 80]`` lists; ``base = 16`` at
``Pe = 500``: the former ``[16, ..., 512]`` list, whose 16-cell numbers the
table above records), and reports the
relative L2 error at ``n``, the observed order between the two, the overshoot,
the DOF count, the Krylov count and the two solve timings (first = compile +
solve, second = solve).

Former examples: ``dg/classical_approach/general_elliptic/solve_1d_diffusion.py``,
``solve_1d_diffusion_advection.py``, ``solve_1d_diffusion_advection_reaction.py``,
``solve_1d_convection-dominated_regime.py``, and the comparisons of
``solve_1d_advection_dominated_upwind.py`` (kept, reduced to its single
Pe = 90 case, as ``solve_1d_convection_diffusion.py``).
"""

from __future__ import annotations

import functools
import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    NIPGFlux,
    SIPGFlux,
    SumFlux,
    UpwindFlux,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)

TOL = 1e-10
KRYLOV = "fgmres:100"
FLUXES = ("sipg", "sipg_centred", "sipg_upwind", "nipg_upwind")
R_VAL = 1.5  # source of the boundary-layer regimes
B_VAL = 2.0  # advection of the smooth regimes
C_VAL = 1.0  # reaction of the smooth regime that has one


# ── Coefficients: module-level callables, one object each (a stable compile key)


def identity(x):
    """The identity mapping of (0, 1)."""
    return x


def zero_datum(x):
    """Homogeneous Dirichlet datum."""
    return scimba.xp.zeros(1)


def variable_diffusion(x):
    """``A = (1 + x) I``."""
    return (1.0 + x[0]) * scimba.xp.eye(1)


def no_advection(x):
    """``b = 0``."""
    return scimba.xp.zeros(1)


def advection(x):
    """``b = 2``."""
    return scimba.xp.array([B_VAL])


def unit_advection(x):
    """``b = 1``."""
    return scimba.xp.array([1.0])


def no_reaction(x):
    """``c = 0``."""
    return scimba.xp.zeros(())


def reaction(x):
    """``c = 1``."""
    return scimba.xp.array(C_VAL)


def sine(x):
    """``u = sin(pi x)``, the smooth regimes' exact solution."""
    return scimba.xp.sin(scimba.xp.pi * x[0])


def diffusion_source(x):
    """``f = -((1 + x) u')'`` for ``u = sin(pi x)``."""
    return -scimba.xp.pi * scimba.xp.cos(scimba.xp.pi * x[0]) + scimba.xp.pi**2 * (
        1.0 + x[0]
    ) * scimba.xp.sin(scimba.xp.pi * x[0])


def diffusion_advection_source(x):
    """``f = -((1 + x) u')' + 2 u'`` for ``u = sin(pi x)``."""
    return (
        -scimba.xp.pi * scimba.xp.cos(scimba.xp.pi * x[0])
        + scimba.xp.pi**2 * (1.0 + x[0]) * scimba.xp.sin(scimba.xp.pi * x[0])
        + B_VAL * scimba.xp.pi * scimba.xp.cos(scimba.xp.pi * x[0])
    )


def diffusion_advection_reaction_source(x):
    """``f = -((1 + x) u')' + 2 u' + u`` for ``u = sin(pi x)``."""
    return (
        scimba.xp.pi**2 * (1.0 + x[0]) * scimba.xp.sin(scimba.xp.pi * x[0])
        - scimba.xp.pi * scimba.xp.cos(scimba.xp.pi * x[0])
        + B_VAL * scimba.xp.pi * scimba.xp.cos(scimba.xp.pi * x[0])
        + C_VAL * scimba.xp.sin(scimba.xp.pi * x[0])
    )


def layer_diffusion(x, pe):
    """``A = (1 / Pe) I``."""
    return (1.0 / pe) * scimba.xp.eye(1)


def constant_source(x):
    """``f = r``."""
    return scimba.xp.array(R_VAL)


def boundary_layer(x, pe):
    """``u = r (x - (exp(Pe x) - 1) / (exp(Pe) - 1))``: a layer at ``x = 1``."""
    return R_VAL * (x[0] - (scimba.xp.exp(pe * x[0]) - 1.0) / (scimba.xp.exp(pe) - 1.0))


def _layer(pe):
    """The boundary-layer regime at Peclet number ``pe``."""
    return dict(
        A=functools.partial(layer_diffusion, pe=pe),
        b=unit_advection,
        c=no_reaction,
        f=constant_source,
        u_exact=functools.partial(boundary_layer, pe=pe),
    )


def _smooth(b, c, f):
    """A ``u = sin(pi x)`` regime with ``A = 1 + x``."""
    return dict(A=variable_diffusion, b=b, c=c, f=f, u_exact=sine)


#: name -> coefficients, exact solution, coarsest fine mesh.
REGIMES = {
    "diffusion": dict(
        _smooth(no_advection, no_reaction, diffusion_source), base_cells=10
    ),
    "diffusion_advection": dict(
        _smooth(advection, no_reaction, diffusion_advection_source), base_cells=10
    ),
    "diffusion_advection_reaction": dict(
        _smooth(advection, reaction, diffusion_advection_reaction_source),
        base_cells=10,
    ),
    "convection_dominated": dict(_layer(90.0), base_cells=10),
    "advection_dominated": dict(_layer(500.0), base_cells=16),
}


@functools.lru_cache(maxsize=None)
def problem(regime):
    """The regime's weak form, exact solution and coarsest fine mesh."""
    spec = REGIMES[regime]
    weak_form = EllipticWeakForm(
        dim=1, A=spec["A"], b=spec["b"], c=spec["c"], f=spec["f"]
    )
    return dict(
        regime=regime,
        weak_form=weak_form,
        u_exact=spec["u_exact"],
        base_cells=spec["base_cells"],
    )


# ── Discretisation ────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def local_basis(basis, order):
    """The reference basis callable, one object per ``(basis, order)``."""
    local = local_lagrange_basis if basis == "lagrange" else local_taylor_basis
    return lambda y, i, m: local(y, i, m, order=order, out_dim=1)


def flux_for(name, order):
    """The face terms of a row (see the module docstring)."""
    sigma = order * (order + 1)
    if name == "sipg":
        return SIPGFlux(sigma=sigma)  # h read on each face
    if name == "sipg_centred":
        return SumFlux([SIPGFlux(sigma=sigma), UpwindFlux(scale=0.0)])
    if name == "sipg_upwind":
        return SumFlux([SIPGFlux(sigma=sigma), UpwindFlux()])
    if name == "nipg_upwind":
        return SumFlux([NIPGFlux(sigma=sigma), UpwindFlux()])
    raise ValueError(f"unknown flux {name!r}")


def build(prob, n_cells, basis, order, flux):
    """The DG scheme of one row at one mesh size."""
    mesh = Mesh(
        dim=1,
        n_cells=(n_cells,),
        # 3 Gauss points as in the former examples (their degrees 1 and 2),
        # p + 1 beyond.
        ref_quad=UnitSquareTensorized(dim=1, order=max(3, order + 1)),
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )
    analytic = AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=local_basis(basis, order),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        prob["weak_form"], dirichlet=zero_datum
    )
    return EllipticDGscheme(
        model, VariablesDG(basis=analytic, nb_variables=1), flux_for(flux, order)
    )


def overshoot(solved, u_exact, n_points=3000):
    """Largest excursion of ``u_h`` outside the exact range; zero iff monotone."""
    x = scimba.xp.linspace(0.0, 1.0, n_points)[:, None]
    u_h = scimba.xp.ravel(solved.variables.evaluate(x))
    u_ex = scimba.xp.ravel(scimba.vmap(u_exact)(x))
    return float(
        scimba.xp.maximum(
            scimba.xp.max(u_h) - scimba.xp.max(u_ex),
            scimba.xp.min(u_ex) - scimba.xp.min(u_h),
        )
    )


def solve_once(prob, n_cells, basis, order, flux):
    """Build and solve at one size: error, overshoot, DOFs, Krylov, timings."""
    scheme = build(prob, n_cells, basis, order, flux)
    solver = NewtonKrylov(tol=TOL, cg_solver=KRYLOV)
    start = time.perf_counter()
    solved, report = EllipticDGscheme.solve(scheme, solver=solver, return_report=True)
    scimba.block_until_ready(solved.variables.dofsl)
    first = time.perf_counter() - start
    start = time.perf_counter()
    again, _ = EllipticDGscheme.solve(scheme, solver=solver, return_report=True)
    scimba.block_until_ready(again.variables.dofsl)
    second = time.perf_counter() - start
    return dict(
        l2=float(l2_error(solved, prob["u_exact"], relative=True)),
        overshoot=overshoot(solved, prob["u_exact"]),
        n_dofs=int(scimba.xp.size(solved.variables.dofsl)),
        n_linear=int(report.n_linear),
        converged=bool(report.converged),
        first=first,
        second=second,
    )


def skip_reason(regime, flux):
    """Why a row is not run, or ``None``."""
    if regime == "diffusion" and flux in ("sipg_centred", "sipg_upwind"):
        return "b = 0: the advection face term vanishes, same row as sipg"
    return None


def refinement_study(prob, refinement, basis, order, flux):
    """The row at ``refinement`` and its observed order against the mesh below."""
    n_fine = prob["base_cells"] * 2**refinement
    coarse = solve_once(prob, n_fine // 2, basis, order, flux)
    fine = solve_once(prob, n_fine, basis, order, flux)
    fine["n_cells"] = n_fine
    fine["rate"] = float(np.log2(coarse["l2"] / fine["l2"]))
    fine["converged"] = fine["converged"] and coarse["converged"]
    return fine
