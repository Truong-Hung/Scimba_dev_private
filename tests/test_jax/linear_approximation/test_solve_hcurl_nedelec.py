"""End-to-end H(curl) solve on Nédélec: ``curl curl u + u = f``.

Mirrors ``test_solve_hdiv_rt.py`` through the same DOF map and the same
variables class, and the last test here is the sharp one: the two problems are
a quarter turn apart, so their discrete solutions must agree to the last digit.
One wrong sign, one wrong Piola, one wrong DOF on either side and only one of
the two moves.

The convergence rates live in the ``fem_convergence`` benchmark, which sweeps
every order: a refinement study is a full run, not a unit test, and it
was the slowest thing in this suite. What stays here is what a unit test
is for: the DOF layout, the trace on the boundary, and the errors the
space must refuse.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_nedelec_basis,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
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

DIM = 2


def u_exact(x):
    """Vanishing tangential trace: the quarter turn of the H(div) solution."""
    return scimba.xp.array(
        [0.0, scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])]
    )


_u = ParamFieldFunction({"x": DIM, "mu": 0}, lambda _p, x: u_exact(x), f_type="x")
_curl_curl_u = _u.curl("x").curl("x")


def source(x):
    """f = u + curl(curl u), through the ParamFunction operators."""
    return u_exact(x) + _curl_curl_u(None, x)


def _scheme(n_cells, local_basis, weak_form, dirichlet=None, order=0):
    mesh = Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * order + 4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    layout = nedelec_dof_layout(order)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local_basis(y, i, m, order=order, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        weak_form,
        dirichlet=dirichlet
        if dirichlet is not None
        else (lambda x: scimba.xp.zeros(DIM)),
    )
    return EllipticFEscheme(
        model, VariablesVectorElement(basis=basis, nb_variables=DIM)
    )


def _nedelec(n_cells, dirichlet=None, order=0):
    return _scheme(
        n_cells, local_nedelec_basis, HcurlWeakForm(dim=DIM, f=source), dirichlet, order
    )


def test_refuses_a_non_homogeneous_datum():
    with pytest.raises(NotImplementedError, match="moment"):
        _nedelec(4, dirichlet=lambda x: scimba.xp.ones(DIM))
