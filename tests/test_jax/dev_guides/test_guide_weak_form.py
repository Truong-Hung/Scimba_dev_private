"""Worked example of doc_dev/guide_weak_form.html: a new weak form, end to end.

The form is ``-div(A grad u) + c u = f`` written from scratch as an
``AbstractWeakForm``. The same class is then
  - read pointwise (the flux N and its tangent D at the quadrature points),
  - solved by CG-FEM (Lagrange, B-splines) and by DG (SIPG),
  - used as a strong-form residual, which vanishes on the exact solution.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_bspline_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.pointwise import pointwise
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

xp = scimba.xp
DIM = 2


# ---------------------------------------------------------------------------
# 1. The weak form: one class, two methods, ParamFunction expressions only.
# ---------------------------------------------------------------------------
class DiffusionReactionWeakForm(AbstractWeakForm):
    """``a(u, v) = (A grad u) . grad v + c u v``,  ``l(v) = f v``.

    The attribute names ``A``, ``c`` and ``f`` are the form's FIELDS: plain
    functions of ``x``. ``get_fields()`` turns each into a ParamFunction whose
    type follows its output shape (matrix for ``A``, scalar for ``c`` and ``f``).
    The name ``A`` is the one the DG interior-penalty flux reads.
    """

    def __init__(self, dim, A, c, f):  # noqa: N803
        super().__init__(dim=dim)
        self.A = A
        self.c = c
        self.f = f

    def bilinear_form(self, u, v):
        fields = self.get_fields()
        return v.gradient("x").dot(fields["A"] @ u.gradient("x")) + fields["c"] * u * v

    def linear_form(self, v):
        return self.get_fields()["f"] * v

    def strong_residual(self, u):
        """``-div(A grad u) + c u - f``: the same fields, one level up."""
        fields = self.get_fields()
        return (
            -(fields["A"] @ u.gradient("x")).divergence("x")
            + fields["c"] * u
            - (fields["f"])
        )


# ---------------------------------------------------------------------------
# 2. Data: module-level functions (one object, one treedef, one compilation).
# ---------------------------------------------------------------------------
def u_exact(x):
    return xp.sin(xp.pi * x[..., 0:1]) * xp.sin(xp.pi * x[..., 1:2])


def coeff_a(x):
    return xp.array([[1.0 + x[0], 0.3], [0.3, 1.0 + x[1]]])


def coeff_c(x):
    return 2.0 + x[0] * x[1]


def _scalar_u(x):
    return u_exact(x)[0]


def source(x):
    """``f = -div(A grad u) + c u`` by autodiff of the exact solution."""
    flux = lambda y: coeff_a(y) @ scimba.grad(_scalar_u)(y)  # noqa: E731
    return -xp.trace(scimba.jacfwd(flux)(x)) + coeff_c(x) * _scalar_u(x)


def make_form():
    return DiffusionReactionWeakForm(DIM, coeff_a, coeff_c, source)


def make_model():
    return AbstractPhysicalWeakModel.from_weak_form(make_form(), dirichlet=u_exact)


# ---------------------------------------------------------------------------
# 3. Discretisations: only the basis and the scheme change.
# ---------------------------------------------------------------------------
def fem_scheme(n, order, kind="lagrange"):
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    if kind == "lagrange":
        variables = lagrange_space(mesh, order, by_logical=False)
    else:  # C^(order-1) B-splines
        basis = AnalyticBasis(
            nb_basis=(order + 1) ** DIM,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=lambda y, i, m: local_bspline_basis(
                y, i, m, order=order, regularity=order - 1, out_dim=1
            ),
            spline_regularity=order - 1,
        )
        variables = VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)
    return EllipticFEscheme(make_model(), variables)


def dg_scheme(n, order):
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=1),
    )
    flux = SIPGFlux(sigma=4.0 * order * (order + 1))  # h from each face
    return EllipticDGscheme(make_model(), VariablesDG(basis, nb_variables=1), flux)


def solve_error(scheme):
    cls = type(scheme)
    solved = cls.solve(scheme, max_iter=3, matrix_free=False)
    return float(l2_error(solved, u_exact))


def rates(errors):
    return np.log2(np.array(errors[:-1]) / np.array(errors[1:]))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_strong_residual_vanishes_on_the_exact_solution():
    """The strong form reuses the weak form's fields: zero up to rounding."""
    form = make_form()
    u = ParamScalarFunction({"x": DIM, "mu": 0}, lambda _p, x: _scalar_u(x), "x")
    residual = scimba.vmap(form.strong_residual(u), in_axes=(None, 0))
    x = scimba.random.uniform(scimba.random.key(0), (8, DIM))
    assert float(xp.max(xp.abs(residual(None, x)))) < 1e-10


def test_pointwise_flux_and_tangent_are_the_coefficients():
    """At the quadrature points: ``D = [[c, 0], [0, A]]``, ``N(0) = (-f, 0)``.

    ``a(u, v) - l(v)`` depends on the test jet ``(v, grad v)`` through the
    flux ``N`` and on the trial jet ``(u, grad u)`` through ``D = dN/djet(u)``.
    """
    scheme = fem_scheme(2, 1)
    tangents = pointwise(scheme)  # linearised at the zero DOFs
    (n_flux, (d_tan,)) = tangents.values[tangents.kind("cells")[0]]
    mesh = scheme.variables.mesh
    _, x_q = mesh._local_weights_points(1)  # the quadrature points of cell 1
    n1, d1 = np.asarray(n_flux[1, :, 0]), np.asarray(d_tan[1, :, 0])
    c_q = np.asarray(scimba.jit(scimba.vmap(coeff_c))(x_q))
    a_q = np.asarray(scimba.jit(scimba.vmap(coeff_a))(x_q))
    f_q = np.asarray(scimba.jit(scimba.vmap(source))(x_q))
    for q in range(x_q.shape[0]):
        assert np.allclose(d1[q, 0, 0], c_q[q])
        assert np.allclose(d1[q, 1:, 1:], a_q[q])
        assert np.allclose(d1[q, 0, 1:], 0.0) and np.allclose(d1[q, 1:, 0], 0.0)
        assert np.allclose(n1[q, 0], -f_q[q])
        assert np.allclose(n1[q, 1:], 0.0)


@pytest.mark.parametrize("kind, order, expected", [("lagrange", 1, 2.0)])
def test_fem_converges_at_the_optimal_rate(kind, order, expected):
    errors = [solve_error(fem_scheme(n, order, kind)) for n in (4, 8)]
    assert rates(errors)[0] > expected - 0.2, (errors, rates(errors))


def test_bspline_space_reads_the_same_form():
    errors = [solve_error(fem_scheme(n, 2, "bspline")) for n in (4, 8)]
    assert rates(errors)[0] > 2.8, (errors, rates(errors))


def test_dg_sipg_reads_the_same_form():
    errors = [solve_error(dg_scheme(n, 1)) for n in (4, 8)]
    assert rates(errors)[0] > 1.8, (errors, rates(errors))
