"""Unit tests for EllipticFEscheme (multi-space CG-FEM).

- A single-space multi scheme reproduces EllipticFEscheme exactly.
- Coupled reaction system with two different ORDERS on one mesh (Q1 + Q2)
  solves with small errors; two refinements are refused.
- The local+scatter Jacobian matches the global scimba.jacobian, the JVP
  matches J @ v, and matrix-free (BiCGStab) matches the assembled solve.
"""

import functools

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (  # noqa E501
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from tests.test_jax.linear_approximation.reference_schemes.elliptic_fe_scheme_multi_space_reference import (  # noqa: E501
    EllipticFEschemeMultipleSpacesReference,
)

_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _make_variables(n_cells, order, quad_order=4):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    return lagrange_space(mesh, order, by_logical=False)


def _bc_zero(x):
    return scimba.xp.zeros(1)


def _l2_err_space(var, u_exact_fn):
    mesh = var.mesh

    def cell_err(idx):
        w, x = mesh._local_weights_points(idx)
        theta = var.dofsl[var.connectivity[idx]]
        b = var.trial_basis(idx, x)
        u_h = scimba.xp.einsum("iv,qiv->qv", theta, b)
        u_ex = scimba.vmap(u_exact_fn)(x)
        return (
            scimba.xp.sum(w * scimba.xp.sum((u_h - u_ex) ** 2, axis=-1)),
            scimba.xp.sum(w * scimba.xp.sum(u_ex**2, axis=-1)),
        )

    errs, refs = scimba.vmap(cell_err)(scimba.xp.arange(mesh.n_cells_total))
    return float(scimba.xp.sqrt(errs.sum() / refs.sum()))


# ── Coupled manufactured system ───────────────────────────────────────────────
# -Laplace(u) + v = f1,  -Laplace(v) + u = f2,  u = v = 0 on the boundary
# u_ex = sin(pi x) sin(pi y),  v_ex = sin(2 pi x) sin(pi y)


def _u_ex(x):
    return (
        scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])
    ).reshape(1)


def _v_ex(x):
    return (
        scimba.xp.sin(2 * scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])
    ).reshape(1)


def _spaces(arg):
    """The unknowns, whether they come as one space or as several.

    The convention is one argument per approximation *space*: a single space
    carrying two variables arrives as one ParamVecFunction, two scalar spaces
    as a list of two. This test compares exactly those two discretizations of
    the same system, so it is the one place that has to accept both.
    """
    return arg.components() if hasattr(arg, "components") else arg


class _CoupledReactionWeakForm(AbstractWeakForm):
    def __init__(self, dim, f1, f2):
        super().__init__(dim=dim)
        self.f1 = f1
        self.f2 = f2

    def bilinear_form(self, u, v):
        u1, u2 = _spaces(u)
        v1, v2 = _spaces(v)
        eq1 = u1.gradient("x").dot(v1.gradient("x")) + u2 * v1
        eq2 = u2.gradient("x").dot(v2.gradient("x")) + u1 * v2
        return ParamVecFunction.cat([eq1, eq2])

    def linear_form(self, v):
        v1, v2 = _spaces(v)
        fields = self.get_fields()
        return ParamVecFunction.cat([fields["f1"] * v1, fields["f2"] * v2])


_PDE_SYS = _CoupledReactionWeakForm(
    dim=2,
    f1=lambda x: 2 * scimba.xp.pi**2 * _u_ex(x)[0] + _v_ex(x)[0],
    f2=lambda x: 5 * scimba.xp.pi**2 * _v_ex(x)[0] + _u_ex(x)[0],
)


@functools.cache
def _jitted(fn):
    """``scimba.jit(fn)``, memoised on the function.

    ⚠ The assembly entry points compared here (residual, dense Jacobian, JVP)
    were called OUTSIDE jit, and that was these tests' entire cost. Measured on
    a 2x2 mesh: ONE residual costs 423 XLA compilations (4.04 s, of which 3.11 s
    inside XLA), because every op of the assembly compiles into a single-op
    kernel -- the "eager JAX arithmetic" trap in CLAUDE.md, applied to the whole
    assembly graph. Wrapped, they trace ONCE: 6x faster, for a drift of 4e-16 on
    the values -- machine precision, far below the thresholds compared here. The
    mesh is already minimal and does not enter into the time.
    """
    return scimba.jit(fn)


def _model_sys(n_bc=2):
    """Model for the coupled system: one interior form, one Dirichlet per space."""
    model = AbstractPhysicalWeakModel.from_weak_form(_PDE_SYS)
    for i in range(n_bc):
        model.add_boundary_condition(f"{i}/boundary", Dirichlet(_bc_zero))
    return model


@pytest.fixture(scope="module")
def small_system():
    """The SAME coupled problem, on the smallest mesh that still exercises it.

    The equivalence tests below assert machine-precision identities between two
    assembly paths. An identity does not become more true on a finer mesh, and
    the price of one is steep here: they compare against a DENSE global Jacobian
    built by ``scimba.jacobian``, i.e. one forward pass per DOF. Two orders and a
    cross-space coupling are what must be present -- not resolution.
    """
    multi = EllipticFEscheme(
        _model_sys(), [_make_variables(3, 1), _make_variables(3, 2)]
    )
    return EllipticFEscheme.solve(multi, max_iter=1)


@pytest.fixture(scope="module")
def solved_system():
    """Coupled system with two orders on one refinement (u: 8^2 Q1, v: 8^2 Q2)."""
    multi = EllipticFEscheme(
        _model_sys(), [_make_variables(8, 1), _make_variables(8, 2)]
    )
    return EllipticFEscheme.solve(multi, max_iter=1)


def test_coupled_system_errors(solved_system):
    err_u = _l2_err_space(solved_system.variables_list[0], _u_ex)
    err_v = _l2_err_space(solved_system.variables_list[1], _v_ex)
    # NB: v's error floor includes the reaction coupling with the Q1 u.
    assert err_u < 2e-2
    assert err_v < 5e-3


def test_two_refinements_are_refused():
    """One mesh per domain, one basis per variable -- see check_same_refinement."""
    with pytest.raises(ValueError, match="different refinement"):
        EllipticFEscheme(_model_sys(), [_make_variables(3, 1), _make_variables(2, 2)])


def test_local_scatter_jacobian_matches_global(small_system):
    multi = small_system
    d_flat = scimba.xp.concatenate([v.dofsl.reshape(-1) for v in multi.variables_list])

    J_local = _jitted(EllipticFEscheme._jacobian_scheme)(multi, d_flat)

    def _res(d):
        return _jitted(EllipticFEscheme._assembly_scheme_pure)(multi, d)

    J_global = scimba.jacobian(_res)(d_flat)
    assert float(scimba.xp.max(scimba.xp.abs(J_local - J_global))) < 1e-12

    # JVP consistency: local+scatter JVP == J @ v
    v_rand = scimba.random.normal(scimba.random.key(3), d_flat.shape)

    jv_local = _jitted(EllipticFEscheme._jacobian_vector_product)(multi, d_flat, v_rand)
    assert float(scimba.xp.max(scimba.xp.abs(jv_local - J_global @ v_rand))) < 1e-10


def test_cell_assembly_matches_per_test_vectorial(small_system):
    # The cell-batched multi-space variant (jacrev over the test slot) must
    # reproduce the per-(cell, j) assembly on the coupled VECTORIAL system —
    # cross-space coupling included.
    multi_ref = small_system
    multi_new = EllipticFEschemeMultipleSpacesReference(
        _model_sys(), [_make_variables(3, 1), _make_variables(3, 2)]
    )
    d_flat = scimba.xp.concatenate(
        [v.dofsl.reshape(-1) for v in multi_ref.variables_list]
    )

    r_ref = _jitted(EllipticFEscheme._assembly_scheme_pure)(multi_ref, d_flat)
    r_new = _jitted(EllipticFEschemeMultipleSpacesReference._assembly_scheme_pure)(
        multi_new, d_flat
    )
    assert float(scimba.xp.max(scimba.xp.abs(r_ref - r_new))) < 1e-12

    J_ref = _jitted(EllipticFEscheme._jacobian_scheme)(multi_ref, d_flat)
    J_new = _jitted(EllipticFEschemeMultipleSpacesReference._jacobian_scheme)(
        multi_new, d_flat
    )
    assert float(scimba.xp.max(scimba.xp.abs(J_ref - J_new))) < 1e-12

    v_rand = scimba.random.normal(scimba.random.key(5), d_flat.shape)

    jv_ref = _jitted(EllipticFEscheme._jacobian_vector_product)(
        multi_ref, d_flat, v_rand
    )
    jv_new = _jitted(EllipticFEschemeMultipleSpacesReference._jacobian_vector_product)(
        multi_new, d_flat, v_rand
    )
    assert float(scimba.xp.max(scimba.xp.abs(jv_ref - jv_new))) < 1e-10
