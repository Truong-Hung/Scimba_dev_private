"""Linear elasticity on a Lagrange ``"field"`` space: the form and the assembly.

No solve, per the rule of this suite. What is checked is algebraic:

* the Lame conversion, plane stress included;
* the weak form's per-component convention -- equation ``k`` IS
  ``sigma(u) : eps(phi e_k)`` -- against a hand-written tensor contraction;
* the vector assembly as a whole (volume term, Neumann tractions, Dirichlet
  lift): the Timoshenko-Goodier cantilever is a cubic, so its Q3 nodal
  interpolant must have a residual at rounding level, while the Q2 one must
  not. The convergence study lives in
  ``examples/.../solve_2d_linear_elasticity_cantilever.py``.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
    lame_parameters,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann

DIM = 2
YOUNG, POISSON = 1.0e3, 0.3
MU, LAM = lame_parameters(YOUNG, POISSON, plane_stress=True)
# A short beam: two cells along it are enough for a nodal interpolant.
LENGTH, DEPTH, LOAD = 2.0, 1.0, 1.0
INERTIA = DEPTH**3 / 12.0


def test_lame_parameters():
    """Plane strain is the textbook pair; plane stress keeps mu and lowers lambda."""
    mu, lam = lame_parameters(YOUNG, POISSON)
    assert np.isclose(mu, YOUNG / (2 * (1 + POISSON)))
    assert np.isclose(
        lam + 2 * mu, YOUNG * (1 - POISSON) / ((1 + POISSON) * (1 - 2 * POISSON))
    )
    mu_ps, lam_ps = lame_parameters(YOUNG, POISSON, plane_stress=True)
    assert mu_ps == mu
    # Plane stress: lambda* = E nu / (1 - nu^2).
    assert np.isclose(lam_ps, YOUNG * POISSON / (1 - POISSON**2))
    assert lam_ps < lam


def test_equation_k_is_stress_against_test_strain_of_component_k():
    """``bilinear_form(u, v)[k] == sigma(u) : eps(phi e_k)`` with ``phi = v_k``.

    The ``"field"`` convention hands the test slot one scalar per component
    (the same shape function in every slot), and differentiates equation
    ``k`` w.r.t. the coefficients of component ``k``: the form must then be
    the tensor contraction tested against ``phi e_k`` alone.
    """
    form = LinearElasticityWeakForm(dim=DIM, mu=3.0, lam=5.0)

    def trial(x):
        return scimba.xp.array([x[0] ** 2 + x[1], x[0] * x[1]])

    def phi(x):
        return scimba.xp.sin(x[0]) * x[1]

    u = ParamFieldFunction({"x": DIM}, fn=lambda model, x: trial(x), f_type="x")
    v = ParamFieldFunction(
        {"x": DIM}, fn=lambda model, x: scimba.xp.full((DIM,), phi(x)), f_type="x"
    )
    x = scimba.xp.array([0.3, 0.7])

    jac = scimba.jacfwd(trial)(x)
    eps = 0.5 * (jac + jac.T)
    sigma = 2 * 3.0 * eps + 5.0 * scimba.xp.trace(eps) * scimba.xp.eye(DIM)
    grad_phi = scimba.grad(phi)(x)
    expected = []
    for k in range(DIM):
        grad_v = scimba.xp.outer(scimba.xp.eye(DIM)[k], grad_phi)  # grad(phi e_k)
        expected.append(scimba.xp.sum(sigma * 0.5 * (grad_v + grad_v.T)))

    assert np.allclose(form.bilinear_form(u, v)(None, x), scimba.xp.array(expected))
    assert np.allclose(form.stress(u)(None, x), sigma)
    assert form.bilinear_form(u, v)(None, x).shape == (DIM,)


# -- The cantilever, assembled but not solved --------------------------------


def u_exact(x):
    """Timoshenko-Goodier cantilever, plane stress, end shear ``P``: a cubic."""
    X, Y = x[0], x[1]
    scale = LOAD / (6.0 * YOUNG * INERTIA)
    u_x = (
        -scale * Y * ((6 * LENGTH - 3 * X) * X + (2 + POISSON) * (Y * Y - DEPTH**2 / 4))
    )
    u_y = scale * (
        3 * POISSON * Y * Y * (LENGTH - X)
        + (4 + 5 * POISSON) * DEPTH**2 * X / 4
        + (3 * LENGTH - X) * X * X
    )
    return scimba.xp.array([u_x, u_y])


def sigma_exact(x):
    jac = scimba.jacfwd(u_exact)(x)
    eps = 0.5 * (jac + jac.T)
    return 2.0 * MU * eps + LAM * scimba.xp.trace(eps) * scimba.xp.eye(DIM)


class _Cantilever(AbstractPhysicalWeakModel):
    def __init__(self):
        super().__init__(dim=DIM)
        self.weak_forms = {
            "interior": LinearElasticityWeakForm(dim=DIM, mu=MU, lam=LAM)
        }
        self.boundary_conditions = {
            "west": Dirichlet(u_exact),
            "east": Neumann(lambda x: sigma_exact(x) @ scimba.xp.array([1.0, 0.0])),
            "south": Neumann(lambda x: scimba.xp.zeros(DIM)),
            "north": Neumann(lambda x: scimba.xp.zeros(DIM)),
        }


def _scheme(order):
    to_beam = InvertibleFunction(
        lambda x: scimba.xp.array([LENGTH * x[0], DEPTH * (x[1] - 0.5)]),
        lambda y: scimba.xp.array([y[0] / LENGTH, y[1] / DEPTH + 0.5]),
    )
    mesh = Mesh(
        dim=DIM,
        n_cells=(2, 1),
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * order + 1),
        mapping=Mapping(mappings=[to_beam]),
        is_identity_mapping=False,
    )
    variables = lagrange_space(mesh, order, DIM, basis_type="field")
    return EllipticFEscheme(_Cantilever(), variables)


def _interpolant_residual(order):
    scheme = _scheme(order)
    n_nodes = scheme.variables.dofsl.shape[0]
    nodes = scimba.xp.asarray(
        scheme.variables.boundary_dof_positions(np.arange(n_nodes))
    )
    dofsl = scimba.vmap(u_exact)(nodes)
    residual = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(scheme, dofsl)
    # The residual at zero DOFs is the load: the scale the residual is small
    # against.
    load = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(
        scheme, scimba.xp.zeros_like(dofsl)
    )
    return float(scimba.xp.abs(residual).max() / scimba.xp.abs(load).max())


def test_reference_is_in_equilibrium():
    """``div sigma_exact = 0`` and the long faces are traction-free (autodiff)."""
    points = scimba.xp.array([[0.3, 0.2], [1.5, -0.4], [1.9, 0.49]])
    div_sigma = scimba.vmap(
        lambda x: scimba.xp.trace(scimba.jacfwd(sigma_exact)(x), axis1=1, axis2=2)
    )
    assert float(scimba.xp.abs(div_sigma(points)).max()) < 1e-10
    faces = scimba.xp.array([[0.5, DEPTH / 2], [1.5, -DEPTH / 2]])
    normal_traction = scimba.vmap(
        lambda x: sigma_exact(x) @ scimba.xp.array([0.0, 1.0])
    )
    assert float(scimba.xp.abs(normal_traction(faces)).max()) < 1e-10


def test_q3_interpolant_of_the_cubic_has_zero_residual():
    """Volume term, tractions and Dirichlet lift, all at once, at rounding level.

    Measured 1.3e-12 relative on Q3; the Q2 interpolant, which cannot carry
    the cubic, sits at 6e-2 -- so the check is on the assembly, not on the
    tolerance.
    """
    assert _interpolant_residual(3) < 1e-10
    assert _interpolant_residual(2) > 1e-3
