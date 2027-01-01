"""``VariablesFE`` projection with a post-processing operator: fit and gradients.

The projection solves ``Op(u_h) = f`` weakly by a global Newton, stopped at
convergence and differentiated implicitly. Checked here: the fit is exact when
``f`` is ``Op`` of a function the space holds, and the implicit gradients with
respect to a parameter of the operator and to one of the target agree with
finite differences. The DG twin of the gradient check is in
``test_variables_dg_projection.py``.
"""

import jax

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
)

jax.config.update("jax_enable_x64", True)


def _identity(x):
    return x


def _space(op, cls=VariablesFE):
    mesh = Mesh(
        dim=1,
        n_cells=(4,),
        ref_quad=UnitSquareTensorized(dim=1, order=6),
        mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    )
    basis = lagrange_basis(mesh, 1, by_logical=False)
    return cls(basis=basis, nb_variables=1, post_processing=op)


class ScaledSquare(AbstractPostProcessingOp):
    """``Op(u) = a u**2``, ``a`` a field of the operator (what a learned one is)."""

    def __init__(self, a):
        super().__init__(dim=1, linear=False, kills_constants=False)
        self.a = scimba.xp.asarray(a)

    def formula(self, u):
        return self.a * u * u


def test_the_fit_is_exact_for_a_representable_target():
    """``f = a (1 + x)**2`` is Op of a function Q1 holds: the fit is exact."""
    variables = _space(ScaledSquare(2.0))

    def target(x):
        return 2.0 * (1.0 + x) ** 2

    dofs = VariablesFE.projector(variables, target)
    nodes = scimba.xp.linspace(0.0, 1.0, 5)
    assert (
        scimba.xp.max(scimba.xp.abs(dofs[:, 0] - (1.0 + nodes))) < 1e-10
    )  # measured 1e-15


def _finite_difference(loss, a, step=1e-6):
    return float((loss(a + step) - loss(a - step)) / (2 * step))


def test_the_gradients_through_the_projection():
    """Implicit adjoint against finite differences, operator and target."""

    def through_the_operator(a):
        variables = _space(ScaledSquare(a))
        return scimba.xp.sum(VariablesFE.projector(variables, lambda x: 1.5 + x) ** 2)

    def through_the_target(b):
        variables = _space(ScaledSquare(1.3))
        return scimba.xp.sum(VariablesFE.projector(variables, lambda x: b + x) ** 2)

    for loss, value in ((through_the_operator, 1.3), (through_the_target, 1.5)):
        gradient = float(scimba.grad(loss)(value))
        finite = _finite_difference(loss, value)
        # The adjoint carries the 1e-6 regularisation of the linear systems.
        assert abs(gradient - finite) <= 1e-4 * abs(finite)


def test_the_dg_gradient_reaches_the_target():
    """The DG adjoint returned a zero cotangent for the target."""

    def loss(b):
        variables = _space(ScaledSquare(1.3), VariablesDG)
        return scimba.xp.sum(VariablesDG.projector(variables, lambda x: b + x) ** 2)

    gradient = float(scimba.grad(loss)(1.5))
    finite = _finite_difference(loss, 1.5)
    assert abs(gradient - finite) <= 1e-4 * abs(finite)
