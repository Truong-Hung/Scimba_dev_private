"""Multi-space (saddle-point) problems on structured hexahedra.

Each problem is solved on 2 and 4 cells per direction and its L2 rates are
checked; the thresholds sit below the measured rates by the margin quoted in
each test (2 -> 4 is pre-asymptotic for some, which the margins absorb).

* Stokes, Taylor-Hood ``Q2 / Q1``: velocity order 3, pressure order 2.
* Mixed Poisson ``RT_k x DQ_k``: ``(sigma, tau) + (u, div tau) = 0``,
  ``(div sigma, v) = (f, v)``, order ``k + 1`` for both.
* Maxwell with a Lagrange multiplier, ``N_k x Q_{k+1}``:
  ``(curl E, curl v) + (grad p, v) = (f, v)``, ``(E, grad q) = -(div E, q)``,
  i.e. the curl-curl problem gauged by its multiplier (``p = 0``).

The mono-space grad-div (RT) and curl-curl (Nedelec) problems are in
``test_vector_elements_3d.py``.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_space,
    local_nedelec_basis,
    local_rt_basis,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm

DIM = 3
PI = np.pi
xp = scimba.xp
LEVELS = (2, 4)


def _mesh(n, quad):
    return Mesh(
        dim=DIM,
        n_cells=(n,) * DIM,
        ref_quad=UnitSquareTensorized(dim=DIM, order=quad),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _lagrange(mesh, order, out_dim=1, dof_map=LagrangeDofMap):
    basis_type = "scalar" if out_dim == 1 else "field"
    return lagrange_space(
        mesh,
        order,
        out_dim,
        basis_type,
        by_logical=False,
        dof_map=dof_map,
        value_equal=True,
    )


def _vector(kind, order, mesh):
    function, layout = {
        "rt": (local_rt_basis, rt_dof_layout(order, DIM)),
        "nedelec": (local_nedelec_basis, nedelec_dof_layout(order, DIM)),
    }[kind]
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=LocalBasis(function, order=order, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


def _relative_l2(space, exact, n, centre=False):
    """Relative discrete L2 error at 3 points per cell and direction."""
    axis = (np.arange(3 * n) + 0.5) / (3 * n)
    points = xp.asarray(
        np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, DIM)
    )
    got = np.asarray(space.evaluate(points)).reshape(points.shape[0], -1)
    want = np.asarray(scimba.vmap(exact)(points)).reshape(points.shape[0], -1)
    if centre:  # a pressure is defined up to a constant
        got, want = got - got.mean(0), want - want.mean(0)
    return np.linalg.norm(got - want) / np.linalg.norm(want)


def _rates(errors):
    """``log2`` of consecutive ratios, per column."""
    errors = np.asarray(errors)
    return np.log2(errors[0] / errors[1])


def _solve_dense(scheme):
    dofs, _ = EllipticSaddleScheme.solve_pure(scheme, None, solver=LinearSolve())
    scheme._store_dofs(dofs)
    return scheme.variables_list


# -- Stokes, Taylor-Hood Q2 / Q1 ----------------------------------------------


def _stream(x):
    """A polynomial vector potential vanishing to second order on the boundary.

    ⚠ Not ``sin^2``: with it the velocity's Laplacian is ~40 times the pressure
    gradient, the pressure error is the velocity's H1 error divided by that
    small pressure, and the relative pressure error at 4 cells came out at 0.40
    (0.20 at 2, 0.03 at 8), pre-asymptotic noise where a rate was wanted.
    """
    return 1000.0 * xp.prod(x * (1.0 - x)) ** 2


def _stokes_velocity(x):
    """``curl (g, g, g)``: divergence-free, zero on the boundary."""
    d = scimba.grad(_stream)(x)
    return xp.stack([d[1] - d[2], d[2] - d[0], d[0] - d[1]])


def _stokes_pressure(x):
    return (xp.cos(PI * x[0]) * xp.cos(PI * x[1]) * xp.cos(PI * x[2]))[None]


def _stokes_source(x):
    hessian = scimba.jacfwd(scimba.jacfwd(_stokes_velocity))(x)
    laplacian = xp.trace(hessian, axis1=1, axis2=2)
    return -laplacian + scimba.grad(lambda y: _stokes_pressure(y)[0])(x)


# -- Mixed Poisson, RT_k x DQ_k -----------------------------------------------


def _potential(x):
    return (xp.sin(PI * x[0]) * xp.sin(PI * x[1]) * xp.sin(PI * x[2]))[None]


def _flux(x):
    return scimba.grad(lambda y: _potential(y)[0])(x)


class _MixedPoisson(AbstractWeakForm):
    """``sigma = grad u``, ``div sigma = f``; ``u = 0`` on the boundary is natural."""

    def __init__(self):
        super().__init__(dim=DIM)
        self.f = lambda x: -3.0 * PI**2 * _potential(x)

    def bilinear_form(self, u, v):
        sigma, p = u
        tau, q = v
        return ParamVecFunction.cat(
            [sigma.dot(tau) + p * tau.divergence("x"), sigma.divergence("x") * q]
        )

    def linear_form(self, v):
        tau, q = v
        return ParamVecFunction.cat(
            [0.0 * tau.divergence("x"), self.get_fields()["f"] * q]
        )


# -- Maxwell with a Lagrange multiplier, N_k x Q_{k+1} -------------------------


def _electric(x):
    """Zero tangential trace; ``(1 + x_a^2)`` so that no component is constant
    along its own axis (which ``N_k`` would reproduce exactly)."""
    s = xp.sin(PI * x)
    return xp.stack(
        [
            (1.0 + x[0] ** 2) * s[1] * s[2],
            (1.0 + x[1] ** 2) * s[0] * s[2],
            (1.0 + x[2] ** 2) * s[0] * s[1],
        ]
    )


def _curl(field):
    def curl(x):
        jac = scimba.jacfwd(field)(x)
        return xp.stack(
            [jac[2, 1] - jac[1, 2], jac[0, 2] - jac[2, 0], jac[1, 0] - jac[0, 1]]
        )

    return curl


class _MaxwellMultiplier(AbstractWeakForm):
    """``(curl E, curl v) + (grad p, v)`` and ``(E, grad q)``; ``p = 0`` exactly."""

    def __init__(self):
        super().__init__(dim=DIM)
        self.f = _curl(_curl(_electric))
        # (E, grad q) = -(div E, q) for q vanishing on the boundary.
        self.g = lambda x: -xp.trace(scimba.jacfwd(_electric)(x))[None]

    def bilinear_form(self, u, v):
        e, p = u
        v_e, q = v
        return ParamVecFunction.cat(
            [
                e.curl("x").dot(v_e.curl("x")) + p.gradient("x").dot(v_e),
                e.dot(q.gradient("x")),
            ]
        )

    def linear_form(self, v):
        v_e, q = v
        fields = self.get_fields()
        return ParamVecFunction.cat([v_e.dot(fields["f"]), fields["g"] * q])


def test_taylor_hood_reproduces_a_polynomial_pressure_gradient_exactly():
    """``u = 0``, ``p = x_0`` (in ``Q1``): the source is ``grad p = e_0`` and the
    discrete solution is exact, the pressure up to its mean."""
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
        StokesWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    mesh = _mesh(2, 4)
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main", StokesWeakForm(dim=DIM, f=lambda x: xp.asarray([1.0, 0.0, 0.0]))
    )
    model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(DIM)))
    scheme = EllipticSaddleScheme(model, [_lagrange(mesh, 2, DIM), _lagrange(mesh, 1)])
    scheme = EllipticSaddleScheme.solve(
        scheme, tol=1e-12, max_iter=1, max_iter_linear=2000
    )
    velocity, pressure = scheme.variables_list
    points = xp.asarray(np.random.default_rng(0).uniform(size=(40, DIM)))
    assert np.abs(np.asarray(velocity.evaluate(points))).max() < 1e-8
    p = np.asarray(pressure.evaluate(points))[:, 0]
    q = np.asarray(points[:, 0])
    assert np.abs((p - p.mean()) - (q - q.mean())).max() < 1e-7
