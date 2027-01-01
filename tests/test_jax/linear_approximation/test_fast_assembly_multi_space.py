"""``EllipticFEscheme``: fast volume assembly against its general path.

Same residual, blocks (one per (equation, trial space) pair) and operator on
Stokes and Navier-Stokes in Taylor-Hood (Q2 field + Q1 scalar) and on a
coupled two-space system of different orders. The pressure-pressure pair of
Stokes and Navier-Stokes must be found zero (never computed). Meshes are the
smallest that exercise each branch: Dirichlet sides, mixed orders, a mapped
mesh.
"""

import jax
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa: E501
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (
    NavierStokesWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)


def _identity(x):
    return x


def _stretch(x):
    return x + 0.4 * x**2


def _stretch_inv(y):
    return (-1.0 + scimba.xp.sqrt(1.0 + 1.6 * y)) / 0.8


MAPPINGS = {
    "uniform": Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    "stretched": Mapping(mappings=[InvertibleFunction(_stretch, _stretch_inv)]),
}


def _mesh(mesh_kind, n_cells=3):
    return Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=MAPPINGS[mesh_kind],
    )


def _space(mesh, order, out_dim, basis_type):
    return lagrange_space(
        mesh, order, out_dim, basis_type, by_logical=False, dof_map=LagrangeDofMap
    )


def _source(x):
    return scimba.xp.array([1.0, x[0]])


def _zero2(x):
    return scimba.xp.zeros(2)


def _flow(form):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", form)
    for side in ("west", "north", "south"):
        model.add_boundary_condition(f"0/{side}", Dirichlet(_zero2))
    return model


class _Coupled(AbstractWeakForm):
    """Two scalar spaces of different orders, coupled by reaction and advection."""

    def __init__(self):
        super().__init__(dim=2)

    def bilinear_form(self, u, v):
        u1, u2 = u
        v1, v2 = v
        g1, g2 = u1.gradient("x"), u2.gradient("x")
        eq1 = g1.dot(v1.gradient("x")) + (1.0 + u1 * u1) * u2 * v1
        eq2 = 0.5 * g2.dot(v2.gradient("x")) + g1.component(0) * v2 + u1 * v2
        return _cat(eq1, eq2)

    def linear_form(self, v):
        v1, v2 = v
        return _cat(1.0 * v1, 2.0 * v2)


def _cat(a, b):
    from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
        ParamVecFunction,
    )

    return ParamVecFunction.cat([a, b])


def _zero1(x):
    return scimba.xp.zeros(1)


def _coupled_model():
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", _Coupled())
    model.add_boundary_condition("0/west", Dirichlet(_zero1))
    model.add_boundary_condition("1/east", Dirichlet(_zero1))
    return model


CASES = {
    "Stokes TH": (
        lambda: _flow(StokesWeakForm(dim=2, f=_source, viscosity=0.1)),
        ((2, 2, "field"), (1, 1, "scalar")),
    ),
    "Navier-Stokes TH": (
        lambda: _flow(NavierStokesWeakForm(dim=2, f=_source, viscosity=0.1)),
        ((2, 2, "field"), (1, 1, "scalar")),
    ),
    "coupled Q2 + Q1": (_coupled_model, ((2, 1, "scalar"), (1, 1, "scalar"))),
}


def _pair(case, mesh_kind):
    make_model, spaces = CASES[case]
    mesh = _mesh(mesh_kind)
    model = make_model()

    def variables():
        return [_space(mesh, *spec) for spec in spaces]

    general = EllipticFEscheme(model, variables(), assembly="general")
    fast = EllipticFEscheme(model, variables()).prepare()
    return general, fast


@pytest.mark.parametrize(
    "case, mesh_kind",
    [
        ("Stokes TH", "uniform"),
        ("Navier-Stokes TH", "stretched"),
        ("coupled Q2 + Q1", "stretched"),
    ],
)
def test_residual_blocks_and_jvp_match(case, mesh_kind):
    general, fast = _pair(case, mesh_kind)
    assert fast._fast_plan is not None
    dofs = 0.3 * scimba.random.normal(
        scimba.random.key(0), general._initial_dofs().shape
    )

    res_g = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(general, dofs)
    res_f = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(fast, dofs)
    scale = scimba.xp.max(scimba.xp.abs(res_g))
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= 1e-12 * scale

    blocks_g, res2_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofs
    )
    blocks_f, res2_f = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        fast, dofs
    )
    assert scimba.xp.max(scimba.xp.abs(res2_f - res2_g)) <= 1e-12 * scale
    for row_g, row_f in zip(blocks_g, blocks_f):
        for b_g, b_f in zip(row_g, row_f):
            assert b_f.shape == b_g.shape
            b_scale = max(float(scimba.xp.max(scimba.xp.abs(b_g))), 1.0)
            assert scimba.xp.max(scimba.xp.abs(b_f - b_g)) <= 1e-12 * b_scale

    direction = scimba.random.normal(scimba.random.key(1), dofs.shape)
    jv_g = scimba.jit(EllipticFEscheme._jacobian_vector_product)(
        general, dofs, direction
    )
    jv_f = scimba.jit(EllipticFEscheme._jacobian_vector_product)(fast, dofs, direction)
    assert scimba.xp.max(scimba.xp.abs(jv_f - jv_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(jv_g)
    )


@pytest.mark.skipif(
    not scimba.has("jaxpr"),
    reason="JAX only: the zero pair is read from the jaxpr (torch keeps every pair)",
)
@pytest.mark.parametrize("case", ["Stokes TH", "Navier-Stokes TH"])
def test_pressure_pressure_pair_is_skipped(case):
    """The continuity equation reads the velocity only: pair (p, p) is zero,
    found from the jaxpr, and never computed."""
    _, fast = _pair(case, "uniform")
    plan = {p.s: tuple(pair.t for pair in p.pairs) for p in fast._fast_plan}
    assert plan[0] == (0, 1)  # momentum reads velocity and pressure
    assert plan[1] == (0,)  # continuity reads the velocity only
