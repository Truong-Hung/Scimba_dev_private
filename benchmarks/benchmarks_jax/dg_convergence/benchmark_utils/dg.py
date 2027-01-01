"""DG-SIPG on the Laplacian under refinement: the two local bases, the measure.

    -Delta u = f on the unit cube, u = 0 on the boundary, u = prod sin(pi x_d)

A broken Q_p space written in the tensor Lagrange basis (nodal) or in the
Taylor basis (monomials about the cell centre, scaled by h -- see CLAUDE.md
on the normalisation): the SAME space, so the same discrete solution to
round-off, and the same L2 order p+1. What differs is the conditioning of
the local block and what a nodal versus a modal basis costs to evaluate;
that is what the two rows compare. The interior penalty is the symmetric
one (SIPG, ``sigma = 10 p (p+1)`` with the LOCAL face size) by default, the
non-symmetric NIPG and the Babuska-Zlamal penalty as options.

Former examples: ``dg/solve/classical_approach/solve_1d_laplacian.py``,
``solve_1d_laplacian_matrix_free.py``,
``solve_2d_laplacian.py``, ``solve_2d_laplacian_compare.py``.
"""

from __future__ import annotations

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
    BabuSkaZlamalFlux,
    NIPGFlux,
    SIPGFlux,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

#: Coarsest mesh per dimension; ``refinement`` doubles it.
BASE_CELLS = {1: 8, 2: 4}
TOL = 1e-10


def _bump(x, dim):
    value = scimba.xp.sin(scimba.xp.pi * x[0])
    for d in range(1, dim):
        value = value * scimba.xp.sin(scimba.xp.pi * x[d])
    return value


def laplacian_problem(dim):
    """``-Delta u = f``, ``u = prod sin``: exact solution and weak form."""

    def u_exact(x):
        return scimba.xp.array([_bump(x, dim)])

    def source(x):
        return dim * scimba.xp.pi**2 * _bump(x, dim)

    return dict(
        dim=dim, u_exact=u_exact, weak_form=LaplacianWeakForm(dim=dim, f=source)
    )


LOCAL_BASES = {
    "lagrange": local_lagrange_basis,
    "taylor": local_taylor_basis,
}


def flux_for(name, order, n_cells):
    """The interior-penalty flux of a row."""
    sigma = 10.0 * order * (order + 1)
    if name == "sipg":
        return SIPGFlux(sigma=sigma)  # h read on each face
    if name == "nipg":
        return NIPGFlux(sigma=sigma, h=1.0 / n_cells)
    if name == "bz":
        return BabuSkaZlamalFlux(mu=1.0 / (1.0 / n_cells) ** (2 * order + 1))
    raise ValueError(f"unknown flux {name!r}")


def build(problem, n_cells, basis, order, flux):
    dim = problem["dim"]
    mesh = Mesh(
        dim=dim,
        n_cells=(n_cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=order + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    local = LOCAL_BASES[basis]
    analytic = AnalyticBasis(
        nb_basis=(order + 1) ** dim,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local(y, i, m, order=order, out_dim=1),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        problem["weak_form"], dirichlet=lambda x: scimba.xp.zeros(1)
    )
    return EllipticDGscheme(
        model,
        VariablesDG(basis=analytic, nb_variables=1),
        flux_for(flux, order, n_cells),
    )


def solve_once(problem, n_cells, basis, order, flux):
    """Build and solve at one size: error, DOFs, the two solve timings."""
    scheme = build(problem, n_cells, basis, order, flux)
    start = time.perf_counter()
    solved, report = EllipticDGscheme.solve(
        scheme, return_report=True, max_iter=1, tol=TOL
    )
    scimba.block_until_ready(solved.variables.dofsl)
    first = time.perf_counter() - start
    start = time.perf_counter()
    again, _ = EllipticDGscheme.solve(scheme, return_report=True, max_iter=1, tol=TOL)
    scimba.block_until_ready(again.variables.dofsl)
    second = time.perf_counter() - start
    return dict(
        l2=float(l2_error(solved, problem["u_exact"], relative=True)),
        n_dofs=int(scimba.xp.size(solved.variables.dofsl)),
        n_linear=int(report.n_linear),  # as the solve report counts it
        first=first,
        second=second,
    )


def refinement_study(problem, refinement, basis, order, flux):
    """The row at ``refinement`` and its observed order against the mesh below."""
    n_fine = BASE_CELLS[problem["dim"]] * 2**refinement
    coarse = solve_once(problem, n_fine // 2, basis, order, flux)
    fine = solve_once(problem, n_fine, basis, order, flux)
    fine["n_cells"] = n_fine
    fine["rate"] = float(np.log2(coarse["l2"] / fine["l2"]))
    return fine
