"""Worked example of doc_dev/guide_physical_model.html: a two-equation model.

Steady reaction-diffusion system, unknowns ``(u, v)``::

    -d1 lap(u) + R(u, v)     = f1
    -d2 lap(v) - R(u, v) + v = f2,      R(u, v) = u v^2

written ONCE as a physical model with
  - a weak form (CG-FEM and DG), the diffusivities ``d`` being a pytree leaf;
  - a strong-form residual (PINNs) that calls the same reaction law;
  - boundary conditions registered by side name (Dirichlet and Neumann);
  - a batch of models (one ``d`` per member) solved by ONE vmapped program.
"""

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import DiagonalSIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField
from scimba_jax.utils.scimba_pytree import ScimbaPytree

xp = scimba.xp
DIM = 2


# ---------------------------------------------------------------------------
# 1. The physics, written once: the reaction law on ParamFunctions.
# ---------------------------------------------------------------------------
def reaction(u, v):
    """``R(u, v) = u v^2``: works on any ParamScalarFunction pair."""
    return u * v * v


# ---------------------------------------------------------------------------
# 2. Weak form. ``d`` is a jnp array of shape (2,): a leaf, so a batch of
#    models may differ by it and a new value does not recompile.
# ---------------------------------------------------------------------------
class Diffusivities(ScimbaPytree):
    """``x -> (d1, d2)``: a callable pytree whose values are a leaf.

    Named ``D`` in the form because ``DiagonalSIPGFlux`` (DG) reads
    ``fields["D"]``.
    """

    def __init__(self, values):
        self.values = xp.asarray(values)

    def __call__(self, x):
        return self.values


class TwoSpeciesWeakForm(AbstractWeakForm):
    """One "vec" space with two components; one scalar integrand per equation."""

    def __init__(self, d, source):
        super().__init__(dim=DIM)
        self.D = Diffusivities(d)  # a leaf inside: batchable, no recompilation
        self.source = source  # ParametricField or plain callable, (2,)-valued

    def bilinear_form(self, u, v):
        u1, u2 = u.components()
        v1, v2 = v.components()
        d = self.get_fields()["D"].components()
        r = reaction(u1, u2)
        return ParamVecFunction.cat(
            [
                d[0] * u1.gradient("x").dot(v1.gradient("x")) + r * v1,
                d[1] * u2.gradient("x").dot(v2.gradient("x")) + (u2 - r) * v2,
            ]
        )

    def linear_form(self, v):
        f = self.get_fields()["source"]
        f1, f2 = f.components()
        v1, v2 = v.components()
        return ParamVecFunction.cat([f1 * v1, f2 * v2])


# ---------------------------------------------------------------------------
# 3. Strong form (PINN side): the same law, evaluated on the network output.
# ---------------------------------------------------------------------------
class TwoSpeciesResidual(InteriorResidual):
    """``(-d1 lap u + R, -d2 lap v - R + v)``; ``f_rhs`` is compared by the loss."""

    def __init__(self, domain, d, f_rhs=None):
        super().__init__(domain=domain, size=2, model_type="x", f_rhs=f_rhs)
        self.d = xp.asarray(d)

    def construct_residual(self, rho):
        u1, u2 = rho.components()
        r = reaction(u1, u2)
        return ParamVecFunction.cat(
            [
                -self.d[0] * u1.laplacian("x") + r,
                -self.d[1] * u2.laplacian("x") + u2 - r,
            ]
        )


class TwoSpeciesPINN(AbstractPhysicalModel):
    def __init__(self, domain, d, f_rhs=None, g=None):
        super().__init__(main_domain=domain)
        self.physical_residuals = {
            domain.get_label(): TwoSpeciesResidual(domain, d, f_rhs)
        }
        # one boundary residual per boundary label: physical_residuals[label]
        self.add_on_every_boundary(DirichletResidual, size=2, model_type="x", f_rhs=g)


# ---------------------------------------------------------------------------
# 4. Weak model: interior form + boundary conditions keyed by side name.
# ---------------------------------------------------------------------------
class TwoSpeciesModel(AbstractPhysicalWeakModel):
    def __init__(self, d, mixed=False):
        super().__init__(dim=DIM)
        # jnp, not a tuple of floats: a Python float stored as a model attribute
        # is static data, and create_batch would keep the first member's value
        # (a ParametricField converts its own parameters, a plain attribute not)
        d = xp.asarray(d)
        # the manufactured source depends on d: a ParametricField, whose
        # parameters are leaves (a closure over d would be shared by a batch)
        self.add_weak_form("main", TwoSpeciesWeakForm(d, ParametricField(_source, d)))
        if not mixed:
            self.add_boundary_condition("boundary", Dirichlet(exact))
        else:
            for side in ("west", "east"):
                self.add_boundary_condition(side, Dirichlet(exact))
            for side in ("south", "north"):
                self.add_boundary_condition(
                    side, Neumann(ParametricField(_flux, (d, sign(side))))
                )


def exact(x):
    """``(u, v)``, vanishing nowhere in particular; not polynomial."""
    s = xp.sin(xp.pi * x[0]) * xp.sin(xp.pi * x[1])
    return xp.stack([1.0 + s, 0.5 + x[0] * x[1] * (1.0 - s)])


def _source(d, x):
    """``f = (-d1 lap u + R, -d2 lap v - R + v)`` by autodiff of ``exact``."""
    u = lambda y: exact(y)[0]  # noqa: E731
    v = lambda y: exact(y)[1]  # noqa: E731
    lap = lambda fn: xp.trace(scimba.jacfwd(scimba.grad(fn))(x))  # noqa: E731
    r = u(x) * v(x) ** 2
    return xp.stack([-d[0] * lap(u) + r, -d[1] * lap(v) + v(x) - r])


def sign(side):
    """Outward normal ``n_y`` of the south (-1) and north (+1) sides."""
    return xp.asarray(-1.0 if side == "south" else 1.0)


def _flux(params, x):
    """Outward normal flux ``d_i du_i/dn`` on a south or north side."""
    d, n_y = params
    return d * n_y * scimba.jacfwd(exact)(x)[:, 1]  # (2, 2): component, direction


# ---------------------------------------------------------------------------
# 5. Schemes: the model is the same, only the discretisation changes.
# ---------------------------------------------------------------------------
def fem_scheme(model, n, order=2):
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    space = lagrange_space(mesh, order, 2, basis_type="vec", by_logical=False)
    return EllipticFEscheme(model, space)


def dg_scheme(model, n, order=1):
    mesh = cartesian_mesh((n, n), quad_order=order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=2,
        mesh=mesh,
        basis_type="vec",
        local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=order, out_dim=2),
    )
    return EllipticDGscheme(
        model,
        VariablesDG(basis, nb_variables=2),
        DiagonalSIPGFlux(sigma=8.0 * order * (order + 1)),
    )


D = (0.7, 1.3)


def exact_error(scheme, **kw):
    solved = type(scheme).solve(scheme, max_iter=12, matrix_free=False, **kw)
    return float(l2_error(solved, exact))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_weak_model_registration_and_accessors():
    model = TwoSpeciesModel(D)
    assert list(model.get_weak_forms()) == ["main"]
    assert list(model.get_boundary_conditions()) == ["boundary"]
    assert model.weak_form is model.weak_forms["main"]
    assert len(model.dirichlet_conditions()) == 1


def test_fem_system_converges():
    errors = [exact_error(fem_scheme(TwoSpeciesModel(D), n)) for n in (4, 8)]
    assert float(np.log2(errors[0] / errors[1])) > 2.7, errors


def test_mixed_boundary_conditions_by_side_name():
    """Dirichlet west/east, Neumann south/north: the scheme chooses how."""
    model = TwoSpeciesModel(D, mixed=True)
    assert sorted(model.boundary_conditions) == ["east", "north", "south", "west"]
    errors = [
        exact_error(fem_scheme(TwoSpeciesModel(D, mixed=True), n)) for n in (4, 8)
    ]
    assert float(np.log2(errors[0] / errors[1])) > 2.7, errors


def test_strong_residual_shares_the_reaction_law():
    domain = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
    pinn = TwoSpeciesPINN(domain, D)
    labels = sorted(pinn.physical_residuals)
    assert len(labels) == 1 + len(domain.get_all_boundaries())
    residual = pinn.physical_residuals[domain.get_label()]
    rho = ParamVecFunction(2, {"x": DIM, "mu": 0}, lambda _p, x, *_: exact(x), "x")
    res = scimba.vmap(residual.construct_residual(rho), in_axes=(None, 0, 0))
    x = scimba.random.uniform(scimba.random.key(1), (6, DIM))
    got = res(None, x, xp.zeros((6, 0)))
    want = scimba.vmap(lambda y: _source(xp.asarray(D), y))(x)
    assert np.allclose(got, want, atol=1e-8)


def test_a_batch_of_models_is_one_program():
    """``create_batch`` stacks the leaves; ``d`` varies, the structure does not."""
    models = [TwoSpeciesModel((0.5 + 0.2 * k, 1.0 + 0.1 * k)) for k in range(3)]
    batch = TwoSpeciesModel.create_batch(models)
    assert batch.weak_forms["main"].D.values.shape == (3, 2)

    mesh = cartesian_mesh((4, 4), quad_order=4)
    space = lagrange_space(mesh, 2, 2, basis_type="vec", by_logical=False)

    def solve_one(model):
        scheme = EllipticFEscheme(model, space)
        return EllipticFEscheme.solve_pure(scheme, max_iter=12, matrix_free=False)[0]

    batched = scimba.jit(scimba.vmap(solve_one))(batch)
    for k, model in enumerate(models):
        assert np.allclose(batched[k], solve_one(model), atol=1e-9)
    # d reached the assembly of each member: the discretisation error depends on
    # it (the source follows d, so the continuous solutions coincide)
    assert float(xp.max(xp.abs(batched[0] - batched[2]))) > 1e-6


def test_python_floats_become_leaves():
    """Python floats are converted to array leaves, so a batch stacks them."""
    as_floats = ParametricField(_source, (0.5, 1.0))
    as_array = ParametricField(_source, xp.asarray([0.5, 1.0]))
    assert len(scimba.tree_util.tree_leaves(as_floats)) == 2
    assert len(scimba.tree_util.tree_leaves(as_array)) == 1
    batch = scimba.tree_util.tree_map(
        lambda *a: xp.stack(a),
        ParametricField(_source, (0.5, 1.0)),
        ParametricField(_source, (0.7, 2.0)),
    )
    assert np.allclose(batch.params[0], [0.5, 0.7])
    assert np.allclose(batch.params[1], [1.0, 2.0])


def test_space_keys_are_indices_not_names():
    """``"1/west"`` is the second space; a name like ``"u/west"`` is refused."""
    import pytest

    from scimba_jax.physical_models.weak_boundary_conditions import split_space_key

    assert split_space_key("1/west") == ("1", "west")
    assert split_space_key("west") == (None, "west")
    mesh = cartesian_mesh((2, 2), quad_order=2)
    space = lagrange_space(mesh, 1, by_logical=False)
    scheme = EllipticFEscheme(TwoSpeciesModel((1.0, 1.0)), space)
    assert scheme._resolve_key("0/west") == [(0, "west")]
    with pytest.raises(KeyError, match="not a space index"):
        scheme._resolve_key("u/west")
