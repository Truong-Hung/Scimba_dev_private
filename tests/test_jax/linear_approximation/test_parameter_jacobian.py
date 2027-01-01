"""The parameter Jacobian of a Galerkin residual, ``dF/dtheta`` at fixed DOFs.

A scheme may provide ``parameter_jacobian`` (its local rows differentiated
cell by cell, one reverse pass in theta then forward in the test
coefficients); every other scheme falls back on
``forward_parameter_jacobian`` (one JVP of the whole assembly per parameter).
The two must agree exactly: the local one exists for speed (18x on a 3D Q2
advection, 729 DOFs, 271 parameters).
"""

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_inverse_linear_problem import (  # noqa: E501
    LaplacianReactionWeakFormLearnableCoeff,
)

ORDER = 2


def _zero(x):
    return scimba.xp.zeros(1)


def _source(x):
    return scimba.xp.array(1.0)


def _model_and_basis():
    """A learned reaction coefficient, Dirichlet sides, a Q2 basis on 3 x 3 cells."""
    # 337 parameters: above LOCAL_JACOBIAN_MIN_RATIO x the local coefficients
    # (9 per cell, 18 per DG face), so the local Jacobian is the one taken.
    net = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=scimba.random.key(0))
    coefficient = ApproximationSpace({"x": 2}, [(net, "scalar", None)])
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianReactionWeakFormLearnableCoeff(dim=2, c=coefficient, f=_source),
        dirichlet=_zero,
    )
    mesh = cartesian_mesh(n_cells=(3, 3), quad_order=2 * ORDER + 2)
    return model, lagrange_basis(mesh, ORDER, by_logical=False)


def _space(scheme):
    return DGEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1}, list_assemblers=[scheme], model_type="x_dofsl"
    )


def _fem_space():
    """FEM: volume rows, Dirichlet rows imposed strongly."""
    model, basis = _model_and_basis()
    return _space(EllipticFEscheme(model, VariablesFE(basis=basis, nb_variables=1)))


def _dg_space():
    """DG: volume rows, SIPG interior faces, weak Dirichlet on the boundary faces."""
    model, basis = _model_and_basis()
    flux = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)
    return _space(
        EllipticDGscheme(model, VariablesDG(basis=basis, nb_variables=1), flux)
    )


SPACES = {"fem": _fem_space, "dg": _dg_space}


def test_few_parameters_take_the_forward_jacobian():
    """One parameter per local coefficient or less: the local Jacobian declines.

    Measured on a 2D DG mapping with 1 parameter: the local one was 13 % slower
    over the whole run.
    """
    space = _fem_space()
    scheme = space.assemblers[0]
    theta = scimba.xp.zeros(3)
    dofs = scheme._initial_dofs()
    assert type(scheme).parameter_jacobian(lambda p: scheme, theta, dofs, 4) is None
