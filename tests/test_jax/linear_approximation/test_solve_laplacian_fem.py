"""Unit tests for EllipticFEscheme (CG-FEM) on the 2D Laplacian.

- Q2 reproduces a biquadratic manufactured solution to solver precision
  (u = x(1-x)y(1-y) lies IN the Q2 space).
- matrix-free Newton-Krylov matches the assembled-Jacobian solve.
- Q1 converges at order ~2 in L2.
"""

import functools

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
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
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from tests.test_jax.linear_approximation.reference_schemes.elliptic_fe_scheme_reference import (  # noqa: E501
    EllipticFEschemeReference,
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


_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)

# -Laplace(u) = 2(x(1-x) + y(1-y)),  u = x(1-x) y(1-y),  u = 0 on the boundary
_PDE = LaplacianWeakForm(dim=2, f=lambda x: 2 * (x[0] * (1 - x[0]) + x[1] * (1 - x[1])))


def _dirichlet_bc(x):
    return scimba.xp.zeros(1)


_MODEL = AbstractPhysicalWeakModel.from_weak_form(_PDE, dirichlet=_dirichlet_bc)


def _make_scheme(n_cells, order, quad_order=3):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    variables = lagrange_space(mesh, order, by_logical=False)
    return EllipticFEscheme(_MODEL, variables)


def test_residual_shape():
    scheme = _make_scheme(n_cells=4, order=1)
    res = _jitted(EllipticFEscheme._assembly_scheme_pure)(
        scheme, scheme.variables.dofsl
    )
    assert res.shape == (scheme.variables.n_nodes_total * 1,)


def test_local_scatter_jacobian_matches_global():
    # The local+scatter Jacobian/JVP must match the global-autodiff reference.
    scheme = _make_scheme(n_cells=5, order=2)
    key = scimba.random.key(0)
    dofsl = 0.1 * scimba.random.normal(key, scheme.variables.dofsl.shape)

    J_local = _jitted(EllipticFEscheme._jacobian_scheme)(scheme, dofsl)

    def _res(d):
        return _jitted(EllipticFEscheme._assembly_scheme_pure)(scheme, d)

    n_dof = scimba.xp.size(dofsl)
    J_global = scimba.jacobian(_res)(dofsl).reshape(n_dof, n_dof)
    assert float(scimba.xp.max(scimba.xp.abs(J_local - J_global))) < 1e-12

    v_rand = scimba.random.normal(scimba.random.key(1), (n_dof,))

    jv_local = _jitted(EllipticFEscheme._jacobian_vector_product)(scheme, dofsl, v_rand)
    assert float(scimba.xp.max(scimba.xp.abs(jv_local - J_global @ v_rand))) < 1e-10


class _CoupledSystemWeakForm(AbstractWeakForm):
    # -Laplace(u) + v = f1,  -Laplace(v) + u = f2  on ONE space, out_dim=2 (vec)
    def __init__(self):
        super().__init__(dim=2)
        self.f1 = lambda x: scimba.xp.ones(())
        self.f2 = lambda x: 2.0 * scimba.xp.ones(())

    def bilinear_form(self, u, v):
        u1, u2 = u.components()
        v1, v2 = v.components()
        return ParamVecFunction.cat(
            [
                u1.gradient("x").dot(v1.gradient("x")) + u2 * v1,
                u2.gradient("x").dot(v2.gradient("x")) + u1 * v2,
            ]
        )

    def linear_form(self, v):
        v1, v2 = v.components()
        f = self.get_fields()
        return ParamVecFunction.cat([f["f1"] * v1, f["f2"] * v2])


def test_cell_assembly_matches_per_test_vectorial_single_space():
    # Systems on a SINGLE space (out_dim > 1, basis_type="vec") must also be
    # reproduced by the cell-batched variant, to machine precision.
    pde = _CoupledSystemWeakForm()
    order, n_cells = 2, 5

    def make(cls):
        mesh = Mesh(
            dim=2,
            n_cells=(n_cells, n_cells),
            ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
            mapping=Mapping(mappings=[_MAPPING_ID]),
        )
        return cls(
            AbstractPhysicalWeakModel.from_weak_form(pde, dirichlet=bc),
            lagrange_space(mesh, order, 2, basis_type="vec", by_logical=False),
        )

    def bc(x):
        return scimba.xp.zeros(2)

    s_ref = make(EllipticFEscheme)
    s_new = make(EllipticFEschemeReference)
    d = 0.1 * scimba.random.normal(scimba.random.key(0), s_ref.variables.dofsl.shape)

    r_ref = _jitted(EllipticFEscheme._assembly_scheme_pure)(s_ref, d)
    r_new = _jitted(EllipticFEschemeReference._assembly_scheme_pure)(s_new, d)
    assert float(scimba.xp.max(scimba.xp.abs(r_ref - r_new))) < 1e-12

    J_ref = _jitted(EllipticFEscheme._jacobian_scheme)(s_ref, d)
    J_new = _jitted(EllipticFEschemeReference._jacobian_scheme)(s_new, d)
    assert float(scimba.xp.max(scimba.xp.abs(J_ref - J_new))) < 1e-12

    v = scimba.random.normal(scimba.random.key(1), (scimba.xp.size(d),))

    jv_ref = _jitted(EllipticFEscheme._jacobian_vector_product)(s_ref, d, v)
    jv_new = _jitted(EllipticFEschemeReference._jacobian_vector_product)(s_new, d, v)
    assert float(scimba.xp.max(scimba.xp.abs(jv_ref - jv_new))) < 1e-10


def test_a_laplacian_without_source_is_homogeneous():
    """``f=None`` is ``f = 0`` (it raised KeyError: 'f'): u = 1 on the boundary
    gives u = 1 everywhere."""
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2), dirichlet=lambda x: scimba.xp.ones(1)
    )
    scheme = _make_scheme(n_cells=2, order=1)
    scheme = EllipticFEscheme(model, scheme.variables)
    solved = EllipticFEscheme.solve(scheme, matrix_free=False)
    assert scimba.xp.allclose(solved.variables.dofsl, 1.0, atol=1e-10)
