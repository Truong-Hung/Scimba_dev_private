"""Several Nedelec fields in ONE space (``VariablesVectorElement(n_fields=...)``).

Two fields share the basis, the DOF map and its signs, as two scalar
unknowns share a Lagrange space (``VariablesFE(nb_variables=2)``). A form
reads the trial function as a tuple of fields, tests with one field and
returns one row per field. What this guards:

* two DECOUPLED problems in one space are the two one-field problems, to the
  last digits (the rows, the signs and the Dirichlet moments of the second
  field go where the first field's go);
* a COUPLED problem, the real and imaginary parts of a complex coefficient,
  converges to its exact solution (the coupling terms reach the other row).
"""

import numpy as np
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
from scimba_jax.linear_approximation.solvers import LinearSolve
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

DIM = 2
COEFFICIENTS = (1.0, 3.0)  # c in curl curl u + c u = f, one per field
ALPHA = (1.0, 0.5)  # real and imaginary parts of the complex coefficient


def u_exact(x):
    """Vanishing tangential trace on the unit square."""
    return scimba.xp.array(
        [0.0, scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])]
    )


_curl_curl_u = (
    ParamFieldFunction({"x": DIM, "mu": 0}, lambda _p, x: u_exact(x), f_type="x")
    .curl("x")
    .curl("x")
)


def source(c, scale):
    """``f`` for ``u = scale * u_exact``: ``scale (curl curl u_exact + c u_exact)``."""
    return lambda x: scale * (_curl_curl_u(None, x) + c * u_exact(x))


class _OneField(AbstractWeakForm):
    def __init__(self, c, f):
        super().__init__(dim=DIM)
        self.c = c
        self.f = f

    def bilinear_form(self, u, v):
        return u.curl("x") * v.curl("x") + self.c * u.dot(v)

    def linear_form(self, v):
        return v.dot(self.get_fields()["f"])


class _TwoDecoupled(AbstractWeakForm):
    def __init__(self):
        super().__init__(dim=DIM)
        self.f0 = source(COEFFICIENTS[0], 1.0)
        self.f1 = source(COEFFICIENTS[1], -2.0)

    def bilinear_form(self, u, v):
        rows = [
            e.curl("x") * v.curl("x") + c * e.dot(v) for e, c in zip(u, COEFFICIENTS)
        ]
        return ParamVecFunction.cat(rows)

    def linear_form(self, v):
        fields = self.get_fields()
        return ParamVecFunction.cat([v.dot(fields["f0"]), v.dot(fields["f1"])])


class _Complex(AbstractWeakForm):
    """``(curl E, curl v) + alpha (E, v) = (f, v)``, ``E = E_re + i E_im``."""

    def __init__(self):
        super().__init__(dim=DIM)
        # E = (1 + 2i) u_exact: f = (1 + 2i)(curl curl + alpha) u_exact.
        a, b = ALPHA
        self.f_re = lambda x: _curl_curl_u(None, x) + (a - 2 * b) * u_exact(x)
        self.f_im = lambda x: 2 * _curl_curl_u(None, x) + (2 * a + b) * u_exact(x)

    def bilinear_form(self, u, v):
        e_re, e_im = u
        a, b = ALPHA
        re = e_re.curl("x") * v.curl("x") + a * e_re.dot(v) - b * e_im.dot(v)
        im = e_im.curl("x") * v.curl("x") + a * e_im.dot(v) + b * e_re.dot(v)
        return ParamVecFunction.cat([re, im])

    def linear_form(self, v):
        fields = self.get_fields()
        return ParamVecFunction.cat([v.dot(fields["f_re"]), v.dot(fields["f_im"])])


def _scheme(n_cells, weak_form, n_fields):
    mesh = Mesh(
        dim=DIM,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=DIM, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    layout = nedelec_dof_layout(0)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local_nedelec_basis(y, i, m, order=0, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        weak_form, dirichlet=lambda x: scimba.xp.zeros(DIM * n_fields)
    )
    variables = VariablesVectorElement(basis=basis, nb_variables=DIM, n_fields=n_fields)
    return EllipticFEscheme(model, variables)


def _solve(scheme):
    dofs, _ = EllipticFEscheme.solve_pure(scheme, solver=LinearSolve())
    return dofs


def test_the_dofs_are_one_column_per_field():
    variables = _scheme(3, _TwoDecoupled(), 2).variables
    assert variables.dofsl.shape == (variables.n_nodes_total, 2)
    with pytest.raises(ValueError, match="n_fields"):
        VariablesVectorElement(
            basis=variables.trial_basis, nb_variables=DIM, n_fields=0
        )


def test_two_decoupled_fields_are_the_two_one_field_problems():
    n = 6
    both = _solve(_scheme(n, _TwoDecoupled(), 2))
    form = _TwoDecoupled()
    first = _solve(_scheme(n, _OneField(COEFFICIENTS[0], form.f0), 1))
    second = _solve(_scheme(n, _OneField(COEFFICIENTS[1], form.f1), 1))
    np.testing.assert_allclose(both[:, 0], first[:, 0], atol=1e-12)
    np.testing.assert_allclose(both[:, 1], second[:, 0], atol=1e-12)


def _complex_error(n):
    scheme = _scheme(n, _Complex(), 2)
    dofs = _solve(scheme)
    variables = scheme.variables
    points = scimba.xp.asarray(np.random.default_rng(0).uniform(0.05, 0.95, (300, DIM)))
    values = scimba.vmap(
        lambda p: VariablesVectorElement._classical_local_evaluate_pure(
            variables, dofs, p
        )
    )(points)
    exact = scimba.vmap(u_exact)(points)
    re, im = values[:, :DIM], values[:, DIM:]
    return float(
        scimba.xp.max(scimba.xp.abs(re - exact))
        + scimba.xp.max(scimba.xp.abs(im - 2 * exact))
    )
