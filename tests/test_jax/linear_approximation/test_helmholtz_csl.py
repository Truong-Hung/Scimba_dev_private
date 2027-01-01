"""Helmholtz in vector algebra, the absorbing condition, the shifted-Laplacian solver.

Small on purpose (24 x 24 Q1, k = 20): every property here is algebraic or a
convergence that shows at that size; the k = 100 numbers live in the examples.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import (
    shifted_laplacian_preconditioner,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamScalarFunction,
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    AbstractBoundaryWeakForm,
    ComplexRobin,
    Sommerfeld,
)

jax.config.update("jax_enable_x64", True)

K, N, SIGMA = 20.0, 24, 0.05
X0 = scimba.xp.array([0.5, 0.2])
SIDES = ("west", "east", "south", "north")


def identity(x):
    return x


def make_variables(n_cells):
    n = n_cells[0]
    mesh = Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )
    return lagrange_space(mesh, 1, 2, basis_type="vec", by_logical=False)


def f_source(x):
    bump = scimba.xp.exp(-scimba.xp.sum((x - X0) ** 2) / (2.0 * SIGMA**2)) / (
        2 * scimba.xp.pi * SIGMA**2
    )
    return scimba.xp.array([bump, 0.0])


def scheme_factory(n_cells, shift=0.0, kappa=K**2, f=f_source, robin=None):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", HelmholtzWeakForm(2, kappa, f, kappa_im=shift))
    for side in SIDES:
        model.add_boundary_condition(side, Sommerfeld(K) if robin is None else robin)
    return EllipticFEscheme(model, make_variables(n_cells))


# -- the component-wise forms, as the library and the examples wrote them ----
class ComponentHelmholtz(AbstractWeakForm):
    """``-grad u . grad v + (kr + i ki) u v`` with four component gradients."""

    def __init__(self, dim, kr, ki, f):
        super().__init__(dim=dim)
        self.kr, self.ki, self.f = float(kr), float(ki), f

    def bilinear_form(self, u, v):
        kr, ki = self.kr, self.ki
        u_re, u_im = u.components()
        v_re, v_im = v.components()
        eq_re = (
            -u_re.gradient("x").dot(v_re.gradient("x")) + (kr * u_re - ki * u_im) * v_re
        )
        eq_im = (
            -u_im.gradient("x").dot(v_im.gradient("x")) + (kr * u_im + ki * u_re) * v_im
        )
        return ParamVecFunction.cat([eq_re, eq_im])

    def linear_form(self, v):
        f = self.f
        v_re, v_im = v.components()
        dims = {"x": self.dim, "mu": 0}
        f_re = ParamScalarFunction(dims, lambda p, x: f(x)[0:1], f_type="x")
        f_im = ParamScalarFunction(dims, lambda p, x: f(x)[1:2], f_type="x")
        return ParamVecFunction.cat([f_re * v_re, f_im * v_im])


class ComponentRobin(AbstractBoundaryWeakForm):
    """``d_n u + (beta_re + i beta_im) u = 0``, component-wise."""

    def __init__(self, beta_re, beta_im):
        super().__init__(dim=None)
        self.beta_re, self.beta_im = beta_re, beta_im

    def value(self, x):
        return scimba.xp.zeros(2)

    def bilinear_form(self, u, v):
        u_re, u_im = u.components()
        v_re, v_im = v.components()
        eq_re = -self.beta_re * u_re * v_re + self.beta_im * u_im * v_re
        eq_im = -self.beta_im * u_re * v_im - self.beta_re * u_im * v_im
        return ParamVecFunction.cat([eq_re, eq_im])

    def linear_form(self, v):
        return None


def blocks_of(scheme):
    return scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        scheme, scheme._initial_dofs()
    )


def test_vector_form_is_the_component_form_to_rounding():
    """Same blocks and residual as four component gradients, real and shifted."""
    for shift in (0.0, 2 * K):
        mine = scheme_factory((N, N), shift)
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", ComponentHelmholtz(2, K**2, shift, f_source))
        for side in SIDES:
            model.add_boundary_condition(side, ComponentRobin(0.0, -K))
        ref = EllipticFEscheme(model, make_variables((N, N)))
        b1, r1 = blocks_of(mine)
        b2, r2 = blocks_of(ref)
        assert np.allclose(b1, b2, atol=1e-14) and np.allclose(r1, r2, atol=1e-14)


def test_heterogeneous_coefficients_and_complex_robin_data():
    """Callable ``kappa`` / ``kappa_im`` equal the constants they reduce to; ``g``."""
    const = scheme_factory((N, N), 2 * K)
    hetero = scheme_factory((N, N), lambda x: 2 * K, kappa=lambda x: K**2)
    b1, r1 = blocks_of(const)
    b2, r2 = blocks_of(hetero)
    assert np.allclose(b1, b2, atol=1e-14) and np.allclose(r1, r2, atol=1e-14)
    # a genuinely varying kappa changes the blocks
    varying = scheme_factory((N, N), kappa=lambda x: K**2 * (1 + x[0]))
    assert not np.allclose(blocks_of(varying)[0], b1)
    # ComplexRobin with data: the linear form is -g v on the boundary rows only
    with_g = scheme_factory(
        (N, N), robin=ComplexRobin(0.0, -K, g=lambda x: scimba.xp.array([1.0, 0.5]))
    )
    _, r_g = blocks_of(with_g)
    _, r_0 = blocks_of(scheme_factory((N, N)))
    diff = np.asarray(r_g - r_0).reshape(-1, 2)
    inner = np.abs(diff).sum(axis=1) == 0
    assert 0 < inner.sum() < diff.shape[0]  # some rows untouched (interior), some not


def test_two_identical_schemes_share_one_treedef():
    """No fresh lambda in the library classes: the solve's executable is shared."""
    _, t1 = scimba.tree_util.tree_flatten(scheme_factory((N, N), 2 * K))
    _, t2 = scimba.tree_util.tree_flatten(scheme_factory((N, N), 2 * K))
    assert t1 == t2


def test_bad_arguments():
    with pytest.raises(ValueError):
        shifted_laplacian_preconditioner(scheme_factory, (N, N), 2 * K, cycle="F")
