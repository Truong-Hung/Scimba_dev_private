"""``linearization="blocks"`` on the multi-space FEM scheme: one block per pair.

Equation ``eq`` on space ``s`` reads every space ``t`` in the same cell, so its
element matrix is a row of rectangular blocks ``(k_s, o_s, k_t, o_t)`` -- the
mixed-order case (Q1 + Q2, Taylor-Hood) costs the ``einsum`` nothing. The
oracle is the dense ``_jacobian_scheme``. Cross-mesh spaces are refused: a
foreign-mesh component is read by point evaluation, which has no element block.
"""

from test_jax.linear_approximation import test_multi_space_fem as multi

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

# ── The DG multi-space scheme: per cell and per face through the test field ──


def _mesh(n_cells):
    return Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[multi._MAPPING_ID]),
    )


def _space(mesh, order):
    return lagrange_space(mesh, order, by_logical=False)


def _spaces(arg):
    """The unknowns, whether they come as one space or as several.

    The convention is one argument per approximation *space*: a single space
    carrying two variables arrives as one ParamVecFunction, two scalar spaces
    as a list of two. This test compares exactly those two discretizations of
    the same system, so it is the one place that has to accept both.
    """
    return arg.components() if hasattr(arg, "components") else arg


class SystemDiffAdv(AbstractWeakForm):
    def __init__(self, dim, eps, b1, b2, c1, c2, f):
        super().__init__(dim=dim)
        self.A = lambda x: eps * scimba.xp.eye(dim)
        self.b1 = b1
        self.b2 = b2
        self.c1 = c1
        self.c2 = c2
        self.f = f

    def bilinear_form(self, u: ParamVecFunction, v: ParamVecFunction):
        u_1, u_2 = _spaces(u)
        v_1, v_2 = _spaces(v)
        grad_u1 = u_1.gradient("x")
        grad_u2 = u_2.gradient("x")
        grad_v1 = v_1.gradient("x")
        grad_v2 = v_2.gradient("x")
        fields = self.get_fields()
        A = fields["A"]
        b1 = fields["b1"]
        b2 = fields["b2"]
        c1 = fields["c1"]
        c2 = fields["c2"]
        diff_u = grad_v1.dot(A @ grad_u1)
        adv_u = grad_u1.dot(b1) * v_1
        cross_adv_u = grad_u2.dot(c1) * v_1
        diff_v = grad_v2.dot(A @ grad_u2)
        adv_v = grad_u2.dot(b2) * v_2
        cross_adv_v = grad_u1.dot(c2) * v_2
        return ParamVecFunction.cat(
            [diff_u + adv_u + cross_adv_u, diff_v + adv_v + cross_adv_v]
        )

    def linear_form(self, v: ParamVecFunction):
        v_1, v_2 = _spaces(v)
        f = self.get_fields()["f"]
        return ParamVecFunction.cat([f * v_1, f * v_2])


def _dg_system(orders, n_cells, linearization):
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (  # noqa: E501
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG

    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=max(orders) + 1),
        mapping=Mapping(mappings=[multi._MAPPING_ID]),
    )

    def space(order):
        basis = lagrange_basis(mesh, order, by_logical=False)
        return VariablesDG(basis=basis, nb_variables=1)

    pde = SystemDiffAdv(
        dim=2,
        eps=0.1,
        b1=lambda x: scimba.xp.array([1.0, 0.0]),
        b2=lambda x: scimba.xp.array([-1.0, 0.0]),
        c1=lambda x: scimba.xp.array([0.0, 0.3]),
        c2=lambda x: scimba.xp.array([0.0, -0.3]),
        f=lambda x: scimba.xp.ones(()),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(pde)
    for i in range(2):
        model.add_boundary_condition(
            f"{i}/boundary", Dirichlet(lambda x: scimba.xp.zeros(1))
        )
    flux = SIPGFlux(sigma=10.0, h=1.0 / n_cells)
    return EllipticDGscheme(
        pde=model,
        variables_list=[space(orders[0]), space(orders[1])],
        flux_list=[flux, flux],
        equation_spaces=[0, 1],
        linearization=linearization,
    )


def test_dg_system_blocks_equal_the_dense_jacobian_and_residual():
    """Two Q1 spaces on 2 x 2 cells: blocks and residual against the dense ones."""
    scheme = _dg_system((1, 1), 2, "blocks")
    cls = type(scheme)
    n = int(sum(scimba.xp.size(v.dofsl) for v in scheme.variables_list))
    dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    dense = scimba.jit(cls._jacobian_scheme)(scheme, dofsl).reshape(n, n)
    reference = scimba.jit(cls._assembly_scheme_pure)(scheme, dofsl)
    blocks, residual = scimba.jit(cls.element_matrices_and_residual)(scheme, dofsl)
    assert float(scimba.xp.max(scimba.xp.abs(residual - reference))) < 1e-14
    from_blocks = scimba.jit(
        lambda s, b: (
            scimba.vmap(lambda e: cls._block_apply(s, b, e))(scimba.xp.eye(n)).T
        )
    )(scheme, blocks)
    assert float(scimba.xp.max(scimba.xp.abs(from_blocks - dense))) < 1e-13
