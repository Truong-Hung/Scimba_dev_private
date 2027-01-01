"""Energy weak forms, hyperelasticity: first variations, small strain, invariance."""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonKrylov
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.energy_weak_form import (
    EnergyBoundaryWeakForm,
    EnergyWeakForm,
)
from scimba_jax.physical_models.classical_weakform.hyperelasticity_weak_form import (  # noqa: E501
    HyperelasticWeakForm,
    NeoHookean,
    SaintVenantKirchhoff,
)
from scimba_jax.physical_models.classical_weakform.linear_elasticity_weak_form import (  # noqa: E501
    LinearElasticityWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann

xp = scimba.xp
DIMS = {"x": 2, "mu": 0}
X = xp.asarray([0.3, 0.7])
MU0 = xp.zeros(0)
MU, LAM = 1.3, 0.7
GRAD_V = np.array([[0.2, -0.4], [0.5, 0.1]])


def _field(fn):
    return ParamFieldFunction(DIMS, lambda th, x, mu: fn(x), "x_mu")


def _test_v(x):
    return xp.asarray(GRAD_V) @ x


def _at(form, u_fn):
    """The equations of ``form`` at ``X`` for the trial ``u_fn``, test ``GRAD_V x``."""
    out = form.bilinear_form(_field(u_fn), _field(_test_v))(None, X, MU0)
    return np.asarray(out).reshape(-1)


def _affine(grad):
    return lambda x: xp.asarray(grad) @ x


def test_neo_hookean_is_the_closed_form_piola_stress():
    grad = np.array([[0.1, 0.3], [-0.2, 0.05]])
    F = np.eye(2) + grad  # noqa: N806
    inv_t = np.linalg.inv(F).T
    piola = MU * (F - inv_t) + LAM * np.log(np.linalg.det(F)) * inv_t
    form = HyperelasticWeakForm(2, NeoHookean(MU, LAM))
    expected = np.einsum("kj,kj->k", piola, GRAD_V)  # (P grad v_k)_k
    assert np.allclose(_at(form, _affine(grad)), expected, atol=1e-12)


def test_saint_venant_kirchhoff_is_f_times_s():
    grad = np.array([[0.1, 0.3], [-0.2, 0.05]])
    F = np.eye(2) + grad  # noqa: N806
    green = 0.5 * (F.T @ F - np.eye(2))
    piola = F @ (2 * MU * green + LAM * np.trace(green) * np.eye(2))
    form = HyperelasticWeakForm(2, SaintVenantKirchhoff(MU, LAM))
    assert np.allclose(_at(form, _affine(grad)), np.einsum("kj,kj->k", piola, GRAD_V))


@pytest.mark.parametrize(
    "material", [NeoHookean(MU, LAM), SaintVenantKirchhoff(MU, LAM)]
)
def test_small_strain_limit_is_linear_elasticity(material):
    grad = 1e-6 * np.array([[0.1, 0.3], [-0.2, 0.05]])
    nonlinear = _at(HyperelasticWeakForm(2, material), _affine(grad))
    linear = _at(LinearElasticityWeakForm(2, mu=MU, lam=LAM), _affine(grad))
    assert np.allclose(nonlinear, linear, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize(
    "material", [NeoHookean(MU, LAM), SaintVenantKirchhoff(MU, LAM)]
)
def test_a_finite_rotation_is_stress_free(material):
    angle = 0.8
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    residual = _at(HyperelasticWeakForm(2, material), _affine(rotation - np.eye(2)))
    assert np.abs(residual).max() < 1e-12


def test_energy_form_differentiates_the_value_too():
    """``psi = |u|^2 / 2 - f.u``: the variation is ``(u - f).v``."""
    f = np.array([0.4, -1.1])

    def psi(x, u, grad):
        return 0.5 * xp.dot(u, u) - xp.dot(xp.asarray(f), u)

    u_fn = _affine(np.array([[1.0, 2.0], [0.5, -1.0]]))
    expected = (np.asarray(u_fn(X)) - f) * np.asarray(_test_v(X))
    assert np.allclose(_at(EnergyWeakForm(2, psi), u_fn), expected)


@pytest.mark.parametrize("law", [NeoHookean, SaintVenantKirchhoff])
def test_two_forms_built_alike_share_their_treedef(law):
    """Otherwise every load step recompiles the solve."""
    structures = [
        scimba.tree_util.tree_structure(HyperelasticWeakForm(2, law(mu, LAM), _zero))
        for mu in (MU, MU, 2 * MU)
    ]
    assert structures[0] == structures[1] != structures[2]


# ── In a scheme: a small load is linear elasticity; the boundary energy works ──

LOAD = np.array([0.0, -1e-4])


def _dead_traction(x, n, u, grad):
    return -xp.dot(xp.asarray(LOAD), u)


def _traction(x):
    return xp.asarray(LOAD)


def _zero(x):
    return xp.zeros(2)


def _identity(x):
    return x


def _space():
    mesh = Mesh(
        dim=2,
        n_cells=(4, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=5),
        mapping=Mapping([InvertibleFunction(_identity, _identity)]),
        is_identity_mapping=False,
    )
    return lagrange_space(mesh, 2, 2, "field")


def test_newton_on_the_energy_matches_linear_elasticity_at_small_load():
    def model(interior, top):
        m = AbstractPhysicalWeakModel(dim=2)
        m.weak_forms = {"interior": interior}
        m.boundary_conditions = {
            "south": Dirichlet(_zero),
            "north": top,
            "west": Neumann(_zero, dim=2),
            "east": Neumann(_zero, dim=2),
        }
        return m

    nonlinear = EllipticFEscheme(
        model(
            HyperelasticWeakForm(2, NeoHookean(MU, LAM)),
            EnergyBoundaryWeakForm(_dead_traction),
        ),
        _space(),
    )
    linear = EllipticFEscheme(
        model(LinearElasticityWeakForm(2, mu=MU, lam=LAM), Neumann(_traction, dim=2)),
        _space(),
    )
    solver = NewtonKrylov(tol=1e-14, cg_solver="gmres", max_iter=10)
    u_nl, report = EllipticFEscheme.solve_pure(nonlinear, solver=solver)
    u_lin, _ = EllipticFEscheme.solve_pure(linear, solver=solver)
    u_nl, u_lin = np.asarray(u_nl), np.asarray(u_lin)
    assert bool(report.converged)
    assert np.abs(u_lin).max() > 1e-5
    # Second order in the load: the gap is ~ (|u| / L) |u|.
    assert np.abs(u_nl - u_lin).max() < 1e-2 * np.abs(u_lin).max()
