"""Five nonlinear strategies on one quasi-linear elliptic problem, four spaces.

    -div((1 + lambda u^2) grad u) = 50 sin(pi x) sin(pi y),  u = 0 on the sides

``lambda`` is the one knob: at 0 a Laplacian, at 10 a diffusion that varies
by a factor 7 between zero and the solution. The source is deliberately
strong -- with ``u`` small the coefficient is 1 everywhere and every method
agrees for a reason without interest.

The strategies, all driven to the same ``||F|| <= tol`` from ``u = 0``:

* ``newton-lu``      Newton with the assembled Jacobian, dense LU each step;
* ``newton-jacobi``  Newton-Krylov (BiCGSTAB: the Jacobian of a quasi-linear
                     elliptic is NOT symmetric, ``int A'(u) w grad u . grad v``
                     does not treat ``w`` and ``v`` alike) preconditioned by
                     the coloured point Jacobi probed at the start, frozen;
* ``inexact-newton`` Newton-Krylov with Eisenstat-Walker forcing: the early
                     steps are solved loosely, the tolerance tightens as the
                     residual falls;
* ``newton-mg``      Newton-Krylov preconditioned by a linear multigrid that
                     FOLLOWS the Jacobian (``MG.relinearise`` every ``every``
                     steps -- the point of linearisation of each level, the
                     smoother's diagonal, the coarse operator; never the
                     transfers, which are geometry);
* ``fas``            the nonlinear multigrid: no global linearisation, the
                     restricted SOLUTION goes down with Brandt's tau
                     correction, a nonlinear smoother, a Newton on the
                     coarsest level; with the relinearised smoother and the
                     nested start, without which it produces NaN (measured,
                     all four combinations, in the former example).

The four spaces: CG-FEM in the Lagrange Q_p basis or in ``S^{p,p-1}``
B-splines, DG-SIPG in the Lagrange or the Taylor local basis. ⚠ The one
column where a Newton step and a FAS cycle compare is the TOTAL time from
nothing, setup and compilation included; the counts mean different things.

Measured on the short target (16x16, Q2, lambda = 10, tol 1e-9): all five
converge on both CG-FEM spaces -- Newton-LU fastest at 1 089 DOFs, Newton-MG
in 9 steps and ~80 Krylov iterations, FAS in 12-14 cycles. ⚠ In DG the
SMOOTHER decides: with the damped point Jacobi, Newton-MG converges on the
Lagrange basis (266 Krylov) but diverges on Taylor (||F|| 2e20); with the
additive Schwarz on cell patches -- relinearised with the multigrid, which
needed its block extraction made traceable -- it converges on both (Taylor:
9 steps, 166 Krylov; Lagrange: 88). FAS has no Schwarz regime (the smoother
would need local Newton solves, the plan's T11) and with the point Jacobi
it stalls on DG-Lagrange and gives NaN on DG-Taylor: it is skipped on the
DG spaces.

Former examples: ``fem/solve/classical_approach/compare_newton_mg_vs_fas.py``.
"""

from __future__ import annotations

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
from scimba_jax.linear_approximation.galerkin.dg.flux import NLSIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import (
    MG,
    newton_krylov_relinearised,
)
from scimba_jax.linear_approximation.solvers.newton import NewtonKrylov, NewtonSolver
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
    cell_patches,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

DIM = 2
SPACES = ("fem-lagrange", "fem-bspline", "dg-lagrange", "dg-taylor")
MAX_OUTER = 30


def source(x):
    return (
        50.0 * scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])
    )


def make_scheme(n_cells, lam, space, order):
    """The scheme of the problem on an ``n_cells`` grid, in one of the four spaces.

    Args:
        n_cells: Cells per direction, a tuple (what ``build_hierarchy_structured``
            hands over) or an int.
        lam: The strength of ``A(u) = 1 + lam u^2``.
        space: One of :data:`SPACES`.
        order: Polynomial degree.
    """
    n_cells = tuple(n_cells) if not isinstance(n_cells, int) else (n_cells,) * DIM
    method, family = space.split("-")
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=2 * order + 2)
    kwargs = dict(order=order, out_dim=1)
    if family == "lagrange":
        local = lambda y, i, m: local_lagrange_basis(y, i, m, **kwargs)  # noqa: E731
        extra = {}
    elif family == "bspline":
        local = lambda y, i, m: local_bspline_basis(  # noqa: E731
            y, i, m, regularity=order - 1, **kwargs
        )
        extra = {"spline_regularity": order - 1}
    else:
        local = lambda y, i, m: local_taylor_basis(y, i, m, **kwargs)  # noqa: E731
        extra = {}
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        local_basis=local,
        basis_type="scalar",
        **extra,
    )
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main",
        NLEllipticWeakForm(
            dim=DIM, A=lambda x, u: (1.0 + lam * u * u) * scimba.xp.eye(DIM), f=source
        ),
    )
    model.add_boundary_condition("boundary", Dirichlet(lambda x: scimba.xp.zeros(1)))
    if method == "fem":
        dof_map = BSplineDofMap if family == "bspline" else LagrangeDofMap
        return EllipticFEscheme(
            model, VariablesFE(basis=basis, nb_variables=1, dof_map=dof_map)
        )
    return EllipticDGscheme(
        model,
        VariablesDG(basis=basis, nb_variables=1),
        NLSIPGFlux(sigma=10.0 * order * (order + 1)),  # h read on each face
    )


def make_hierarchy(n, lam, space, order, n_levels):
    """The levels, coarsest to finest, on the SAME physics."""
    return build_hierarchy_structured(
        lambda counts: make_scheme(counts, lam, space, order), (n, n), n_levels
    )


# ── The five strategies: each returns (dofsl, n_outer, n_inner, ||F||) ────────


def _report(solved, report):
    return (
        solved.variables.dofsl,
        int(report.n_iter),
        int(report.n_linear),
        float(report.residual),
    )


def solve_newton_lu(scheme, tol):
    """Newton with the assembled Jacobian, factorised at every step."""
    solver = NewtonSolver(max_iter=MAX_OUTER, tol=tol)
    solved, report = type(scheme).solve(
        scheme, solver=solver, matrix_free=False, return_report=True
    )
    return _report(solved, report)


def solve_newton_jacobi(scheme, tol):
    """Newton-BiCGSTAB with the coloured Jacobi probed at ``u = 0``, frozen."""
    jacobi = coloured_jacobi(scheme)
    solver = NewtonKrylov(
        max_iter=MAX_OUTER, tol=tol, cg_solver="bicgstab", preconditioner=jacobi
    )
    solved, report = type(scheme).solve(scheme, solver=solver, return_report=True)
    return _report(solved, report)


def solve_inexact_newton(scheme, tol):
    """Newton-BiCGSTAB with Eisenstat-Walker forcing, no preconditioner."""
    solver = NewtonKrylov(
        max_iter=MAX_OUTER, tol=tol, cg_solver="bicgstab", forcing="eisenstat_walker"
    )
    solved, report = type(scheme).solve(scheme, solver=solver, return_report=True)
    return _report(solved, report)


SMOOTHERS = {
    "jacobi": lambda: DampedJacobiSmoother(omega=0.6),
    "schwarz": lambda: Schwarz(patches=cell_patches),
}


def solve_newton_mg(scheme, hierarchy, tol, every, smoother="jacobi"):
    """Newton-Krylov + linear multigrid relinearised every ``every`` steps.

    ``smoother``: the damped point Jacobi of the former example, or the
    additive Schwarz on cell patches -- the one a broken space needs (the
    point Jacobi diverges on DG-Taylor, measured), relinearised with the
    rest of the multigrid now that its block extraction can be traced.
    """
    mg = MG(hierarchy, SMOOTHERS[smoother](), nu_pre=2, nu_post=2)
    dofsl, n_newton, n_krylov, norm = newton_krylov_relinearised(
        scheme, scheme._initial_dofs(), mg, tol=tol, max_iter=MAX_OUTER, every=every
    )
    return dofsl, n_newton, n_krylov, norm


def solve_fas(scheme, hierarchy, tol):
    """FAS with the relinearised smoother and the nested start."""
    mg = MG(
        hierarchy,
        DampedJacobiSmoother(omega=0.6, nonlinear=True),
        nu_pre=2,
        nu_post=2,
        fas=True,
        coarse_solver=NewtonSolver(max_iter=30, tol=1e-13),
    )
    zeros = scheme._initial_dofs()
    dofsl, n_cycles, norm = mg.solve(
        scimba.xp.zeros(scimba.xp.size(zeros)),
        u0=mg.nested_start(),
        tol=tol,
        max_cycles=MAX_OUTER,
        relinearise=True,
    )
    return dofsl.reshape(zeros.shape), n_cycles, 0, float(norm)


def residual_norm(scheme, dofsl):
    """``||F(u)||`` recomputed outside any solver: the judge."""
    assembly_fn = type(scheme)._make_assembly_fn()
    return float(scimba.xp.linalg.norm(assembly_fn(scheme, dofsl)))


def run_strategy(name, space, order, n, lam, n_levels, tol, every=1, smoother="jacobi"):
    """Build from nothing and solve; what one row of the benchmark measures.

    Returns the final residual as the judge computes it, the outer and inner
    counts, the DOF count and the setup time of the hierarchy when one is
    needed (the caller times the whole).
    """
    scimba.clear_caches()
    scheme = make_scheme(n, lam, space, order)
    if name in ("newton-mg", "fas"):
        hierarchy = make_hierarchy(n, lam, space, order, n_levels)
        if name == "newton-mg":
            dofsl, outer, inner, _ = solve_newton_mg(
                scheme, hierarchy, tol, every, smoother
            )
        else:
            dofsl, outer, inner, _ = solve_fas(scheme, hierarchy, tol)
    elif name == "newton-lu":
        dofsl, outer, inner, _ = solve_newton_lu(scheme, tol)
    elif name == "newton-jacobi":
        dofsl, outer, inner, _ = solve_newton_jacobi(scheme, tol)
    elif name == "inexact-newton":
        dofsl, outer, inner, _ = solve_inexact_newton(scheme, tol)
    else:
        raise ValueError(f"unknown strategy {name!r}")
    scimba.block_until_ready(dofsl)
    return dict(
        residual=residual_norm(scheme, dofsl),
        n_outer=outer,
        n_inner=inner,
        n_dofs=int(scimba.xp.size(dofsl)),
    )
