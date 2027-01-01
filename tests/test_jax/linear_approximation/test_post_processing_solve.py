r"""A Galerkin solve whose unknown is post-processed: ``U = Op(u_h)``, FEM and DG.

    -U'' = -2  on (0, 1),   U = (1+x)**2,   Op(u) = u**2

``U`` is a quadratic, but ``U = u**2`` with ``u = 1+x`` LINEAR: with the
operator, a degree-1 space holds the solution exactly, while plain degree 1
does not. That exactness is the property: it only survives if the weak form
differentiates ``Op(u_h)`` (the operator receives the expansion as a
``ParamFunction``), the DG fluxes see its traces, and the Newton of the solve
handles the residual being nonlinear in the DOFs.

The asymmetry pinned by ``test_fem_dirichlet_data_must_be_precomposed``: DG
imposes Dirichlet weakly, through the flux, on ``Op(u_h)`` -- one gives ``g``.
FEM imposes it strongly, on the DOFs, which are the expansion -- one must give
``Op^{-1}(g)``. Given ``g``, FEM solves another problem without a word.

Known limit, not tested (it is a failure, not a property): a solution that
touches zero makes the exact root degenerate, ``d(u**p)/du`` vanishing there.
On ``U = ((1-x)(2-x))**4`` in DG Q2 the exact solution is a root of the
discrete system to 1e-12, and Newton from ``u = 1`` still converges to another.

Former examples:
``{fem,dg}/solve/classical_approach/solve_1d_laplacian_post_processing.py``.
"""

import functools

import pytest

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
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

N_CELLS = 4
QUAD = UnitSquareTensorized(dim=1, order=8)


class Square(AbstractPostProcessingOp):
    """``Op(u) = u**2``, as a product: no power under vmap."""

    def __init__(self):
        super().__init__(dim=1, linear=False, kills_constants=False)

    def formula(self, u):
        return u * u


def identity(x):
    return x


def u_exact(x):
    """``U = (1+x)**2``."""
    return scimba.xp.array([(1.0 + x[0]) ** 2])


def u_line(x):
    """``Op^{-1}(U) = 1+x``: what the FEM DOFs must equal on the ends."""
    return scimba.xp.array([1.0 + x[0]])


def source(x):
    """``f = -U'' = -2``."""
    return scimba.xp.full((1,), -2.0)


@functools.lru_cache(maxsize=None)
def _local_basis(family, order):
    local = local_lagrange_basis if family == "lagrange" else local_taylor_basis
    return lambda c, i, m: local(c, i, m, order=order, out_dim=1)


def _basis(family, order):
    mesh = Mesh(
        dim=1,
        n_cells=[N_CELLS],
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )
    return AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=_local_basis(family, order),
        basis_type="scalar",
    )


def _model(dirichlet):
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=1, f=source), dirichlet=dirichlet
    )


def fem_error(op, dirichlet, order=1):
    """L2 error on ``U`` of the CG-FEM solve, from ``u_h = 1``."""
    variables = VariablesFE(
        basis=_basis("lagrange", order), nb_variables=1, post_processing=op
    )
    scheme = EllipticFEscheme(_model(dirichlet), variables)
    # Away from u = 0, where the Jacobian of u**2 is singular.
    start = scimba.xp.ones_like(variables.dofsl)
    solved = EllipticFEscheme.solve(scheme, dofsl_init=start, max_iter=30)
    return float(l2_error(solved, u_exact))


def dg_error(op, order=1):
    """L2 error on ``U`` of the DG-SIPG solve, Dirichlet ``g = U`` on ``Op(u_h)``."""
    variables = VariablesDG(
        basis=_basis("taylor", order), nb_variables=1, post_processing=op
    )
    scheme = EllipticDGscheme(
        _model(u_exact),
        variables,
        SIPGFlux(sigma=order * (order + 1), h=1.0 / N_CELLS),
    )
    # The first Taylor coefficient is the value at the centroid: u_h = 1.
    start = scimba.at(scimba.xp.zeros_like(variables.dofsl))[:, 0, :].set(1.0)
    solved = EllipticDGscheme.solve(scheme, dofsl_init=start, max_iter=30)
    return float(l2_error(solved, u_exact))


@pytest.mark.parametrize("discretisation", ["fem", "dg"])
def test_degree_one_with_the_square_is_exact(discretisation):
    error = (
        fem_error(Square(), u_line) if discretisation == "fem" else dg_error(Square())
    )
    assert error < 1e-8  # measured 4e-16 (FEM), 5e-16 (DG)


@pytest.mark.parametrize("discretisation", ["fem", "dg"])
def test_degree_one_without_the_operator_is_not(discretisation):
    """The control: without ``Op``, degree 1 cannot hold a quadratic."""
    error = fem_error(None, u_exact) if discretisation == "fem" else dg_error(None)
    assert error > 1e-3  # measured 1.1e-2 (FEM), 2.4e-2 (DG) at 4 cells


def test_fem_dirichlet_data_must_be_precomposed():
    """``g`` given to the FEM DOFs means ``Op(u_h) = Op(g)`` on the ends."""
    assert fem_error(Square(), u_exact) > 1.0  # measured 6.9
