"""Parametric-frame Hermite-Bezier spaces: DOFs along a patch's logical axes (S1).

On a curved patch (an annulus sector) the physical frame is refused; the
parametric one is the pull-back of the HB space, so bicubic Poisson keeps its
order 4. On an axis-aligned patch the two frames are the same space: the
discrete solutions agree, DOF by DOF up to the factor ``L^q`` between a
logical and a physical derivative.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp
_HALF_PI = 0.5 * np.pi


def _sector_forward(y):
    r, t = 1.0 + y[..., 0], _HALF_PI * y[..., 1]
    return xp.stack([r * xp.cos(t), r * xp.sin(t)], axis=-1)


def _sector_backward(x):
    r = xp.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])
    return xp.stack([r - 1.0, xp.arctan2(x[..., 1], x[..., 0]) / _HALF_PI], axis=-1)


_SECTOR = Mapping(mappings=[InvertibleFunction(_sector_forward, _sector_backward)])

_LX, _LY = 2.0, 0.5


def _box_forward(y):
    return xp.stack([_LX * y[..., 0], -0.25 + _LY * y[..., 1]], axis=-1)


def _box_backward(x):
    return xp.stack([x[..., 0] / _LX, (x[..., 1] + 0.25) / _LY], axis=-1)


_BOX = Mapping(mappings=[InvertibleFunction(_box_forward, _box_backward)])


def _exact(x):
    return xp.sin(2.0 * x[..., 0:1]) * xp.cos(x[..., 1:2])


def _source(x):
    return 5.0 * _exact(x)


def _mesh(mapping, n):
    return Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=6),
        mapping=mapping,
        is_identity_mapping=False,
    )


def _solve(mesh, frame):
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_source), dirichlet=_exact
    )
    variables = VariablesFE(
        basis=hermite_bezier_basis(mesh, 1, frame=frame),
        nb_variables=1,
        dof_map=HermiteBezierDofMap,
    )
    scheme = EllipticFEscheme(model, variables)
    return type(scheme).solve(scheme, max_iter=1, matrix_free=False)


def test_bicubic_poisson_error_on_a_curved_patch():
    # The order-four rate under refinement is a convergence study, kept out of
    # the tests.
    error = float(l2_error(_solve(_mesh(_SECTOR, 2), "parametric"), _exact))
    # Measured 5.0e-2 at n = 2 (3.7e-3, 2.4e-4 at n = 4, 8: rates 3.75, 3.93).
    assert error < 0.07, error


def test_parametric_and_physical_frames_agree_on_an_axis_aligned_patch():
    """Same space: ``d^q u / dY^q = L^q d^q u / dx^q`` at every vertex."""
    mesh = _mesh(_BOX, 3)
    physical = np.asarray(_solve(mesh, "physical").variables.dofsl)[:, 0]
    parametric = np.asarray(_solve(mesh, "parametric").variables.dofsl)[:, 0]
    q = HermiteBezierDofMap(hermite_bezier_basis(mesh, 1)).multi_indices(
        np.arange(physical.size)
    )
    scale = _LX ** q[:, 0] * _LY ** q[:, 1]
    # Measured 1.5e-11 on a mixed derivative of size 0.7 (7e-12 of the largest
    # DOF): the rounding of two direct solves of differently scaled systems
    # (the derivative DOFs make the HB matrices ill-conditioned).
    assert np.abs(parametric - scale * physical).max() < 1e-10 * np.abs(physical).max()
