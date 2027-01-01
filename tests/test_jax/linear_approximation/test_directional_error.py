"""``directional_error``: a directional derivative's error over a weighted region.

On a solved Poisson problem (bicubic HB, 4 x 4 cells): the two axis
directions add up to the H1 semi-norm error, no direction and no weight is
the L2 error, a mask restricts the integrals to a region, and the squared
integrals add up over pieces.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.error_analysis import (
    directional_error,
    h1_seminorm_error,
    l2_error,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


def _exact(x):
    return xp.sin(np.pi * x[..., 0:1]) * xp.sin(np.pi * x[..., 1:2])


def _source(x):
    return 2.0 * np.pi**2 * _exact(x)


def _scalar(x):
    return _exact(x)[..., 0]


def _ex(x):
    return xp.asarray([1.0, 0.0])


def _ey(x):
    return xp.asarray([0.0, 1.0])


def _left(x):
    return xp.where(x[0] < 0.5, 1.0, 0.0)


def _right(x):
    return 1.0 - _left(x)


def _solved():
    mesh = cartesian_mesh((4, 4), quad_order=4)
    space = VariablesFE(
        basis=hermite_bezier_basis(mesh, 1), nb_variables=1, dof_map=HermiteBezierDofMap
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_source), dirichlet=_exact
    )
    scheme = EllipticFEscheme(model, space)
    return type(scheme).solve(scheme, max_iter=1, matrix_free=False)


def test_directions_values_and_masks():
    scheme = _solved()
    l2 = float(l2_error(scheme, _exact))
    h1 = float(h1_seminorm_error(scheme, _exact))
    assert abs(directional_error(scheme, _scalar) - l2) < 1e-12 * l2
    ex2, _ = directional_error(scheme, _scalar, _ex, squared=True)
    ey2, _ = directional_error(scheme, _scalar, _ey, squared=True)
    assert abs(np.sqrt(ex2 + ey2) - h1) < 1e-10 * h1
    # the halves of the square (cell faces at x = 0.5) add up
    left = directional_error(scheme, _scalar, _ex, _left, squared=True)
    right = directional_error(scheme, _scalar, _ex, _right, squared=True)
    assert abs(left[0] + right[0] - ex2) < 1e-12 * ex2
    # symmetric solution: the x-derivative's error is the same on both halves
    assert abs(left[0] - right[0]) < 1e-6 * ex2
    relative = directional_error(scheme, _scalar, _ex, relative=True)
    _, norm2 = directional_error(scheme, _scalar, _ex, squared=True)
    assert abs(relative - np.sqrt(ex2 / norm2)) < 1e-12
    # exact norm of d_x u over the square: pi^2 / 4
    assert abs(norm2 - np.pi**2 / 4) < 1e-6


def test_points_outside_the_region_are_not_read():
    """A non-finite exact value where the weight is 0 does not reach the sums."""
    scheme = _solved()

    def poisoned(x):
        return xp.where(x[0] < 0.5, _scalar(x), xp.nan)

    e2, n2 = directional_error(scheme, poisoned, _ex, _left, squared=True)
    reference = directional_error(scheme, _scalar, _ex, _left, squared=True)
    assert np.isfinite(e2) and abs(e2 - reference[0]) < 1e-12 * reference[0]
