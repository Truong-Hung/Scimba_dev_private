"""Tests for the enriched-basis DG-PINNs approach (scimba_jax.
linear_approximation.galerkin.dg.enriched_approach).

Franck, Michel-Dansac, Navoret, "Approximately well-balanced Discontinuous
Galerkin methods using bases enriched with Physics-Informed Neural Networks",
arXiv:2310.14754.

The enrichment mechanism (``enriched_basis.py``) is equation-agnostic: it is
checked against the plain Taylor / Lagrange bases with a smooth dummy prior.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.galerkin.dg.enriched_approach.enriched_basis import (  # noqa: E501
    enriched_local_basis,
    make_variables,
    mixed_enriched_local_basis,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import build_explicit_euler_tableau
from tests.test_jax.helpers.linear_approximation import identity_mapping

xp = scimba.xp
DIM = 1
ORDER = 1
X = xp.array([0.37])
_PLAIN = {"taylor": local_taylor_basis, "lagrange": local_lagrange_basis}


def _dummy_prior(x):
    """A generic, smooth, nonzero prior -- unrelated to any specific PDE."""
    return xp.sin(3.0 * x) + 1.5


def _dummy_vec_prior(x):
    """Component 0 stays positive, components 1/2 cross zero."""
    return xp.array([1.5 + xp.sin(3.0 * x[0]), 0.4 * (x[0] - 0.5), -0.3 * (x[0] - 0.5)])


def _make_mesh(n_cells=6):
    return Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=ORDER + 3),
        mapping=identity_mapping(),
    )


@pytest.mark.parametrize("base", ["taylor", "lagrange"])
def test_enrichment_categories_against_the_plain_basis(base):
    """``no_prior`` is the plain basis; ``additive`` replaces only the LAST
    mode (T_0 is what DG's mean transport relies on, see enriched_basis.py);
    ``multiplicative`` scales every mode by the prior."""
    mesh = _make_mesh()
    plain = _PLAIN[base](X, 0, mesh, order=ORDER, out_dim=1)
    prior = _dummy_prior(X)

    def enriched(category, prior_fn=_dummy_prior):
        return enriched_local_basis(
            X, 0, mesh, order=ORDER, out_dim=1, prior_fn=prior_fn,
            category=category, base_basis=base,
        )  # fmt: skip

    assert xp.array_equal(enriched("no_prior", None), plain)
    additive = enriched("with_prior_additive")
    assert xp.allclose(additive[-1], prior)
    assert xp.allclose(additive[:-1], plain[:-1])
    assert xp.allclose(enriched("with_prior_multiplicative"), plain * prior)


@pytest.mark.parametrize("base", ["taylor", "lagrange"])
def test_the_basis_gradient_differentiates_through_the_prior(base):
    """``make_variables`` forwards ``base_basis``; the basis derivative is the
    autodiff of the closure (chain rule through the prior)."""
    mesh = _make_mesh()
    variables = make_variables(
        mesh, ORDER, 1, _dummy_prior, "with_prior_multiplicative", base_basis=base
    )
    x = xp.array([0.61])
    got = variables.trial_basis.derivative(0, x[None, :])[0]

    def basis_fn(y):
        return enriched_local_basis(
            y, 0, mesh, order=ORDER, out_dim=1, prior_fn=_dummy_prior,
            category="with_prior_multiplicative", base_basis=base,
        )  # fmt: skip

    assert xp.allclose(got, scimba.jacobian(basis_fn)(x))


@pytest.mark.parametrize("kwargs", [{"category": "bogus"}, {"base_basis": "bogus"}])
def test_an_unknown_category_or_base_basis_raises(kwargs):
    options = {"category": "no_prior", **kwargs}
    with pytest.raises(ValueError):
        enriched_local_basis(
            X, 0, _make_mesh(), order=ORDER, out_dim=1, prior_fn=_dummy_prior,
            **options,
        )  # fmt: skip


@pytest.mark.parametrize("multiplicative", [(), (0,)])
def test_mixed_enrichment_is_multiplicative_on_the_given_indices(multiplicative):
    """Additive by default; multiplicative only on ``multiplicative_indices``."""
    mesh = _make_mesh()
    taylor = local_taylor_basis(X, 0, mesh, order=ORDER, out_dim=3)
    prior = _dummy_vec_prior(X)
    got = mixed_enriched_local_basis(
        X, 0, mesh, order=ORDER, out_dim=3, prior_fn=_dummy_vec_prior,
        **({"multiplicative_indices": multiplicative} if multiplicative else {}),
    )  # fmt: skip
    for col in range(3):
        if col in multiplicative:
            assert xp.allclose(got[:, col], taylor[:, col] * prior[col])
        else:
            assert xp.allclose(got[-1, col], prior[col])
            assert xp.allclose(got[:-1, col], taylor[:-1, col])


def _heat_step_with_prior_at(mu):
    """One explicit Euler step of the heat equation, basis enriched by
    ``1 + mu x``: under ``vmap`` the space is traced through a closure only."""

    def prior(x):
        return 1.0 + mu * x

    mesh = _make_mesh(2)
    variables = make_variables(mesh, ORDER, 1, prior, "with_prior_multiplicative")
    scheme = TimeDiscreteDGscheme(
        spatial_weak_form_factory=LaplacianWeakForm(dim=DIM, f=lambda x: xp.zeros(())),
        variables=variables,
        flux=SIPGFlux(sigma=6.0, h=0.5),
        butcher_tableau=build_explicit_euler_tableau(),
        dt=1e-3,
        dirichlet=lambda x: xp.zeros(1),
        solver=NewtonSolver(tol=1e-13),
    )
    dofsl = scheme.initialize(lambda x: xp.sin(xp.pi * x))
    return scheme.solve(dofsl, t0=0.0, nt=1)[0]


def test_vmapped_solve_with_a_prior_closing_over_the_parameter_matches_a_loop():
    """Regression: the mass scheme's fast plan read concrete tables while the
    prior closed over a traced ``mu`` (``TracerArrayConversionError`` on JAX,
    vmapped axis mixed with the cell axis on torch)."""
    mus = xp.array([0.3, 0.7])
    batched = scimba.vmap(_heat_step_with_prior_at)(mus)
    looped = xp.stack([_heat_step_with_prior_at(mu) for mu in mus])
    assert float(xp.max(xp.abs(batched - looped))) < 1e-12


def _constant_second_prior(x):
    """Component 0 varies, component 1 is a constant (a ``q = Q0`` prior)."""
    return xp.array([1.5 + xp.sin(3.0 * x[0]), 0.7])


def test_additive_enrichment_keeps_a_constant_prior_component_polynomial():
    """A constant additive prior would duplicate ``T_0`` (singular local mass):
    that component keeps ``T_p``, the other is enriched, and a projection
    reproduces a polynomial of degree ``p`` in it."""
    mesh = _make_mesh()
    for category in ("with_prior_additive", "with_prior_mixed"):
        variables = make_variables(mesh, ORDER, 2, _constant_second_prior, category)
        got = variables.trial_basis.local_basis(X, 0, mesh)
        plain = local_taylor_basis(X, 0, mesh, order=ORDER, out_dim=2)
        assert xp.allclose(got[:, 1], plain[:, 1])
        assert xp.allclose(got[-1, 0], _constant_second_prior(X)[0])

        def target(y):
            return xp.stack([1.5 + xp.sin(3.0 * y[..., 0]), 2.0 * y[..., 0]], axis=-1)

        variables.project(target)
        points = xp.array([[0.12], [0.55], [0.93]])
        assert xp.allclose(variables.evaluate(points), target(points), atol=1e-10)


def _nearly_constant_prior(x):
    """``1 - 1e-3 x^2``: close to ``T_0`` on a cell (an ill-conditioned mass)."""
    return 1.0 - 1e-3 * x * x


@pytest.mark.parametrize("stored", [False, True])
def test_a_nearly_constant_additive_prior_is_projected_exactly(stored):
    """The prior is in the space: its projection is exact to rounding, by the
    plain solve and by ``factorise_mass()`` (``"auto"`` picks Cholesky on this
    ill-conditioned mass; a stored explicit inverse lost 3e-8)."""
    points = xp.linspace(0.0, 1.0, 9)[:, None]
    variables = make_variables(
        _make_mesh(2), ORDER, 1, _nearly_constant_prior, "with_prior_additive"
    )
    if stored:
        variables.factorise_mass()
        assert variables.mass_factorisation[0] == "cholesky"
    variables.project(_nearly_constant_prior)
    error = xp.max(xp.abs(variables.evaluate(points) - _nearly_constant_prior(points)))
    error = float(error)
    assert error < 1e-11, error
