"""The conforming elements under a refinement study: builders and the measure.

Three problems, each coercive on its space so that one space suffices and the
system stays symmetric positive definite (the point is the ELEMENT, not the
solver):

    H^1     :  -Delta u = f,         u = 0        (Lagrange Q_p, B-splines S^{p,r})
    H(div)  :  u - grad(div u) = f,  u.n = 0      (Raviart-Thomas RT_k, splines)
    H(curl) :  u + curl(curl u) = f, u x n = 0    (Nedelec, splines)

The manufactured solutions are products of sines, deliberately NOT polynomial
(a polynomial of degree <= p lies in the space whatever r, and every rate
would then measure round-off). Expected L2 orders: p+1 for Lagrange and for
a degree-p spline whatever its continuity r (what r changes is the DOF
count); k+1 for RT_k / Nedelec_k; p for the de Rham splines of degree p (the
reduced direction caps it), so spline degree p sits against RT_{p-1}.

Former examples: ``solve_bspline_iga.py``, ``solve_hdiv_rt_2d.py``,
``solve_hcurl_nedelec_2d.py``, ``solve_hdiv_hcurl_splines.py``.
"""

from __future__ import annotations

import time

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    bspline_derham_nb_basis,
    lagrange_space,
    local_bspline_basis,
    local_bspline_derham_basis,
    local_nedelec_basis,
    local_rt_basis,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDerhamDofMap,
    BSplineDofMap,
    LagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

#: Coarsest mesh per dimension; ``refinement`` doubles it.
BASE_CELLS = {1: 8, 2: 4, 3: 2}
CG_TOL = 1e-10
MAX_CG = 8000


# ── The three problems ────────────────────────────────────────────────────────


def _bump(x, dim):
    """``prod sin(pi x_d)``: vanishes on every face of the cube."""
    value = scimba.xp.sin(scimba.xp.pi * x[0])
    for d in range(1, dim):
        value = value * scimba.xp.sin(scimba.xp.pi * x[d])
    return value


def laplacian_problem(dim):
    """``-Delta u = f``, ``u = prod sin``: exact, source, weak form, out_dim."""

    def u_exact(x):
        return scimba.xp.array([_bump(x, dim)])

    def source(x):
        return dim * scimba.xp.pi**2 * _bump(x, dim)

    return dict(
        kind="h1",
        dim=dim,
        u_exact=u_exact,
        weak_form=LaplacianWeakForm(dim=dim, f=source),
        out_dim=1,
    )


def hdiv_problem(dim):
    """``u - grad(div u) = f``, ``u = (bump, 0, ...)``: normal trace zero."""

    def u_exact(x):
        return scimba.at(scimba.xp.zeros(dim))[0].set(_bump(x, dim))

    def divergence(x):
        return scimba.jacfwd(u_exact)(x).trace()

    def source(x):
        return u_exact(x) - scimba.grad(divergence)(x)

    return dict(
        kind="hdiv",
        dim=dim,
        u_exact=u_exact,
        weak_form=HdivWeakForm(dim=dim, f=source),
        out_dim=dim,
    )


def hcurl_problem(dim):
    """``u + curl(curl u) = f``: tangential trace zero.

    2D: the quarter turn of the H(div) solution. 3D: ``(0, 0, u_z)`` with
    ``u_z`` vanishing on the x- and y-faces and ``cos(pi z)`` in z -- with a
    z-INDEPENDENT solution the reduced factor of the spline space reproduces
    it exactly and the cap the table exists to show disappears.
    """

    def u_exact(x):
        if dim == 2:
            return scimba.xp.array([0.0, _bump(x, 2)])
        return scimba.xp.array(
            [0.0, 0.0, _bump(x, 2) * scimba.xp.cos(scimba.xp.pi * x[2])]
        )

    field = ParamFieldFunction(
        {"x": dim, "mu": 0}, lambda _p, x: u_exact(x), f_type="x"
    )
    curl_curl = field.curl("x").curl("x")

    def source(x):
        return u_exact(x) + curl_curl(None, x)

    return dict(
        kind="hcurl",
        dim=dim,
        u_exact=u_exact,
        weak_form=HcurlWeakForm(dim=dim, f=source),
        out_dim=dim,
    )


# ── The elements ──────────────────────────────────────────────────────────────


def _mesh(dim, n_cells, quad_order):
    return Mesh(
        dim=dim,
        n_cells=(n_cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _scheme(problem, variables):
    model = AbstractPhysicalWeakModel.from_weak_form(
        problem["weak_form"], dirichlet=lambda x: scimba.xp.zeros(problem["out_dim"])
    )
    return EllipticFEscheme(model, variables)


def lagrange(problem, n_cells, order):
    """Nodal Q_p on the H^1 problem."""
    dim = problem["dim"]
    mesh = _mesh(dim, n_cells, order + 2)
    return _scheme(
        problem, lagrange_space(mesh, order, by_logical=False, dof_map=LagrangeDofMap)
    )


def bspline(problem, n_cells, order, regularity):
    """``S^{p,r}`` on the H^1 problem; ``r = 0`` is Q_p in another basis."""
    dim = problem["dim"]
    mesh = _mesh(dim, n_cells, order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_bspline_basis(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        spline_regularity=regularity,
    )
    return _scheme(
        problem, VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    )


def raviart_thomas(problem, n_cells, order):
    """``RT_k`` on the H(div) problem (2D, 3D): face fluxes, contravariant Piola."""
    dim = problem["dim"]
    mesh = _mesh(dim, n_cells, order + 4)
    layout = rt_dof_layout(order, dim)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(dim),
        out_dim=dim,
        mesh=mesh,
        local_basis=lambda y, i, m: local_rt_basis(y, i, m, order=order, out_dim=dim),
        basis_type="field",
        dof_layout=layout,
    )
    return _scheme(problem, VariablesVectorElement(basis=basis, nb_variables=dim))


def nedelec(problem, n_cells, order):
    """``Nedelec_k`` on the H(curl) problem (2D, 3D): circulations, covariant Piola."""
    dim = problem["dim"]
    mesh = _mesh(dim, n_cells, order + 4)
    layout = nedelec_dof_layout(order, dim)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(dim),
        out_dim=dim,
        mesh=mesh,
        local_basis=lambda y, i, m: local_nedelec_basis(
            y, i, m, order=order, out_dim=dim
        ),
        basis_type="field",
        dof_layout=layout,
    )
    return _scheme(problem, VariablesVectorElement(basis=basis, nb_variables=dim))


def bspline_derham(problem, n_cells, order, regularity):
    """The isogeometric H(div) / H(curl) space of degree ``p``: no signs, any dim."""
    dim, kind = problem["dim"], problem["kind"]
    mesh = _mesh(dim, n_cells, order + 3)
    basis = AnalyticBasis(
        nb_basis=bspline_derham_nb_basis(order, regularity, dim, kind),
        out_dim=dim,
        mesh=mesh,
        local_basis=lambda y, i, m: local_bspline_derham_basis(
            y, i, m, order=order, regularity=regularity, out_dim=dim, kind=kind
        ),
        basis_type="field",
        spline_order=order,
        spline_regularity=regularity,
        spline_kind=kind,
    )
    return _scheme(
        problem,
        VariablesVectorElement(
            basis=basis, nb_variables=dim, dof_map=BSplineDerhamDofMap
        ),
    )


# ── The measure ───────────────────────────────────────────────────────────────


def relative_l2(scheme, problem, n_cells, per_cell=6):
    """Sampled relative L2 error at a fixed number of points PER CELL.

    Not a fixed grid: a fixed one resolves the coarse end of a refinement
    study better than the fine end, and a RATE compares the two (measured on
    the H(div) p=2 3D column: 1.15 on a fixed 12^3 grid, 1.96 on 48^3).
    """
    dim = problem["dim"]
    n_side = per_cell * n_cells
    grid = (np.arange(n_side) + 0.5) / n_side
    points = scimba.xp.asarray(
        np.stack(np.meshgrid(*([grid] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
    )
    got = scheme.variables.evaluate(points).reshape(points.shape[0], -1)
    want = scimba.vmap(problem["u_exact"])(points).reshape(points.shape[0], -1)
    return float(scimba.xp.linalg.norm(got - want) / scimba.xp.linalg.norm(want))


def solve_once(build, problem, n_cells):
    """Build and solve at one size; the two timings and the error.

    ``first`` is the solve with its compilation, ``second`` the same solve
    compiled -- the arithmetic alone. One Newton step: the problem is linear.
    """
    scheme = build(problem, n_cells)
    start = time.perf_counter()
    solved, report = EllipticFEscheme.solve(
        scheme,
        return_report=True,
        max_iter=1,
        tol=CG_TOL,
        cg_solver="lax",
        max_iter_linear=MAX_CG,
    )
    scimba.block_until_ready(solved.variables.dofsl)
    first = time.perf_counter() - start
    start = time.perf_counter()
    again, _ = EllipticFEscheme.solve(
        scheme,
        return_report=True,
        max_iter=1,
        tol=CG_TOL,
        cg_solver="lax",
        max_iter_linear=MAX_CG,
    )
    scimba.block_until_ready(again.variables.dofsl)
    second = time.perf_counter() - start
    return dict(
        l2=relative_l2(solved, problem, n_cells),
        n_dofs=int(scimba.xp.size(solved.variables.dofsl)),
        n_linear=int(report.n_linear),  # as the solve report counts it
        first=first,
        second=second,
    )


def refinement_study(build, problem, refinement):
    """The row at ``refinement`` and its observed order against the mesh below.

    ``build(problem, n_cells) -> scheme``. Returns the fine row's metrics plus
    ``rate = log2(e_coarse / e_fine)``.
    """
    n_fine = BASE_CELLS[problem["dim"]] * 2**refinement
    coarse = solve_once(build, problem, n_fine // 2)
    fine = solve_once(build, problem, n_fine)
    fine["n_cells"] = n_fine
    fine["rate"] = float(np.log2(coarse["l2"] / fine["l2"]))
    return fine
