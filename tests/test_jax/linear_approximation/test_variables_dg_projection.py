"""The local L2 projection of ``VariablesDG``: exactness, post-processing, bases.

Former examples: ``examples_jax/dg/variables/variable.py``,
``variable_post_processing_op.py`` and ``variable_mixed_basis.py``.
"""

import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import (
    AnalyticBasis,
    CellwiseParametricBasis,
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping

N_CELLS = 4


def _mesh(quad_order):
    return Mesh(
        dim=1,
        n_cells=(N_CELLS,),
        ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
        mapping=identity_mapping(),
    )


def taylor_q2(coords, i, mesh):
    return local_taylor_basis(coords, i, mesh, order=2, out_dim=1)


def _taylor_q2(mesh, post_processing=None):
    basis = AnalyticBasis(
        nb_basis=3, out_dim=1, mesh=mesh, local_basis=taylor_q2, basis_type="scalar"
    )
    return VariablesDG(basis=basis, nb_variables=1, post_processing=post_processing)


def _relative_error(variables, target):
    weights, points = variables.mesh.evaluate_mesh_weights_points()
    got = variables.evaluate_quad(points)
    want = scimba.vmap(target)(points).reshape(got.shape)
    error = scimba.xp.sum(weights[:, :, None] * (got - want) ** 2)
    return float(scimba.xp.sqrt(error / scimba.xp.sum(weights[:, :, None] * want**2)))


def test_the_local_projection_reproduces_q2():
    variables = _taylor_q2(_mesh(3))
    for target in (
        lambda x: scimba.xp.ones((x.shape[0], 1)),
        lambda x: x + 1.0,
        lambda x: 2 * x**2 - 0.2 * x + 1,
    ):
        variables.dofsl = variables.projector(target)
        assert _relative_error(variables, target) < 1e-12  # measured ~1e-16


class Fourth(AbstractPostProcessingOp):
    """``Op(u) = u**4``, as products (no power under vmap)."""

    def __init__(self):
        super().__init__(dim=1, linear=False, kills_constants=False)

    def formula(self, u):
        square = u * u
        return square * square


def quartic_of_a_quadratic(x):
    """``((1-x)(2-x))**4``: degree 8, the fourth power of a quadratic."""
    q = (1.0 - x) * (2.0 - x)
    return (q * q) * (q * q)


def test_the_operator_carries_the_nonlinearity():
    """With ``Op = u**4`` a Q2 space holds a degree-8 target exactly.

    The expansion only has to hold the quadratic ``(1-x)(2-x)``. Without the
    operator Q2 is far off: the control.
    """
    with_op = _taylor_q2(_mesh(8), Fourth())
    with_op.dofsl = with_op.projector(quartic_of_a_quadratic)
    plain = _taylor_q2(_mesh(8))
    plain.dofsl = plain.projector(quartic_of_a_quadratic)
    assert _relative_error(with_op, quartic_of_a_quadratic) < 1e-8  # measured 1.9e-10
    assert _relative_error(plain, quartic_of_a_quadratic) > 1e-3  # measured 8.0e-3


def times_network(u, coords, i, mesh):
    return taylor_q2(coords, i, mesh) * u


def test_a_patchwise_trial_refuses_a_cellwise_test():
    """The test basis is analytic or of the trial's type (Petrov-Galerkin)."""
    mesh = _mesh(3)
    key = scimba.random.key(0)

    patchwise = PatchwiseParametricBasis(
        nb_basis=3,
        out_dim=1,
        mesh=mesh,
        patchwise_parametric_function=MLP(
            in_size=1, out_size=1, hidden_sizes=[4], key=key
        ),
        local_basis=times_network,
        basis_type="scalar",
    )
    cellwise = CellwiseParametricBasis(
        nb_basis=3,
        out_dim=1,
        mesh=mesh,
        cellwise_parametric_functions=scimba.vmap(
            lambda k: MLP(in_size=1, out_size=1, hidden_sizes=[4], key=k)
        )(scimba.random.split(key, N_CELLS)),
        local_basis=times_network,
        basis_type="scalar",
    )
    with pytest.raises(TypeError):
        VariablesDG(trial_basis=patchwise, nb_variables=1, test_basis=cellwise)


class ScaledSquare(AbstractPostProcessingOp):
    """``Op(u) = a u**2``, ``a`` a field of the operator (what a learned one is)."""

    def __init__(self, a):
        super().__init__(dim=1, linear=False, kills_constants=False)
        self.a = scimba.xp.asarray(a)

    def formula(self, u):
        return self.a * u * u


def test_the_gradient_through_the_projection_has_the_right_sign():
    """The implicit adjoint of the local Newton, against finite differences.

    It used to return F_p^T (-lambda) where F_p^T lambda is due: every
    gradient through a post-processed DG projection had the wrong sign
    (+9.893 against -9.894 measured on the 2D version of this check). The
    remaining gap is the adjoint's 1e-6 regularisation.
    """

    def target(x):
        return 1.5 + 0.5 * scimba.xp.sin(3.0 * x)

    def loss(a):
        variables = _taylor_q2(_mesh(4), ScaledSquare(a))
        return scimba.xp.sum(variables.projector(target) ** 2)

    a = 1.3
    gradient = float(scimba.grad(loss)(a))
    step = 1e-6
    finite = float((loss(a + step) - loss(a - step)) / (2 * step))
    assert abs(gradient - finite) <= 1e-4 * abs(finite)
