"""Contact with a rigid obstacle: the pressure law, and a block pressed on a floor."""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import NewtonSolver
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.contact_weak_form import Contact
from scimba_jax.physical_models.classical_weakform.hyperelasticity_weak_form import (  # noqa: E501
    HyperelasticWeakForm,
    SaintVenantKirchhoff,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
MU, LAM = 0.4, 0.6
MATERIAL = SaintVenantKirchhoff(MU, LAM)
DOWN = np.array([0.0, -1.0])


def _height(y):
    return y[1]


def _floor_at(params, y):
    return y[1] - params["height"]


@pytest.mark.parametrize("height, expected", [(-0.02, 2.0), (0.01, 0.0)])
def test_penalty_pressure_is_k_times_the_penetration(height, expected):
    contact = Contact(_height, sigma=10.0)
    x, u = xp.asarray([0.3, 0.0]), xp.asarray([0.0, height])
    p = contact.pressure(x, xp.asarray(DOWN), 0.1, u, xp.zeros((2, 2)))
    assert np.isclose(float(p), expected)


def test_nitsche_pressure_is_minus_the_normal_stress_at_zero_gap():
    grad = np.diag([0.0, -0.1])
    F = np.eye(2) + grad  # noqa: N806
    green = 0.5 * (F.T @ F - np.eye(2))
    piola = F @ (2 * MU * green + LAM * np.trace(green) * np.eye(2))
    contact = Contact(_height, 10.0, MATERIAL)
    p = contact.pressure(
        xp.zeros(2), xp.asarray(DOWN), 0.1, xp.zeros(2), xp.asarray(grad)
    )
    assert np.isclose(float(p), -piola[1, 1])


# ── A unit block pushed down by 0.02: uniaxial strain, u = -0.02 y exactly ──

PUSH = 0.02


def _no_slide(x):
    return xp.zeros(2)


def _uniaxial(x):
    return xp.stack([xp.zeros(()), -PUSH * x[1]])


def _identity(x):
    return x


def _solve(contact, n=4):
    mesh = Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=5),
        mapping=Mapping([InvertibleFunction(_identity, _identity)]),
        is_identity_mapping=False,
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.weak_forms = {"interior": HyperelasticWeakForm(2, MATERIAL)}
    model.boundary_conditions = {
        "south": contact,
        **{side: Dirichlet(_uniaxial) for side in ("north", "west", "east")},
    }
    scheme = EllipticFEscheme(model, lagrange_space(mesh, 2, 2, "field"))
    dofs, report = EllipticFEscheme.solve_pure(
        scheme, solver=NewtonSolver(tol=1e-12, max_iter=20)
    )
    assert bool(report.converged)
    scheme.variables.dofsl = dofs
    return scheme.variables


def _error(space):
    pts = xp.asarray(np.random.default_rng(0).uniform(0.05, 0.95, (50, 2)))
    exact = scimba.vmap(_uniaxial)(pts)
    return float(np.abs(np.asarray(space.evaluate(pts) - exact)).max())


def test_nitsche_passes_the_patch_test():
    assert _error(_solve(Contact(_height, 50.0, MATERIAL))) < 1e-10


def test_penalty_error_is_first_order_in_one_over_sigma():
    coarse, fine = (_error(_solve(Contact(_height, s))) for s in (50.0, 500.0))
    assert 8.0 < coarse / fine < 12.0


def test_an_obstacle_below_the_block_is_not_seen():
    """A floor out of reach: the free surface of the same block."""
    floor = ParametricField(_floor_at, {"height": xp.asarray(-1.0)})
    far = _solve(Contact(floor, 50.0)).dofsl
    free = _solve(Neumann(_no_slide, dim=2)).dofsl
    assert np.allclose(np.asarray(far), np.asarray(free), atol=1e-11)
