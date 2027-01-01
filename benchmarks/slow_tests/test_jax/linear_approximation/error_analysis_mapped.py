"""Slow runs moved from tests/test_jax/linear_approximation/test_error_analysis_mapped.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_error_analysis_mapped import (
    _exact,
    _patch_scheme,
    _scalar,
    xp,
)

import scimba
from scimba_jax.linear_approximation.error_analysis import (
    _grad_u_h_quad,
    directional_error,
    h1_seminorm_error,
    l2_error,
    linf_error,
)
from scimba_jax.mapping.quad_mappings import _bilinear_inverse


def bench_the_errors_are_finite_on_a_curved_patch():
    scheme, mesh = _patch_scheme()
    h1 = float(h1_seminorm_error(scheme, _exact))
    # measured 0.29 (6 x 6 cells over 220 degrees of arc; 0.50 on 3 x 3)
    assert np.isfinite(h1) and h1 < 0.4, h1
    assert np.isfinite(float(l2_error(scheme, _exact)))
    assert np.isfinite(float(linf_error(scheme, _exact)))
    # the two directions add up to the H1 error
    ex = lambda x: xp.asarray([1.0, 0.0])  # noqa: E731
    ey = lambda x: xp.asarray([0.0, 1.0])  # noqa: E731
    e2 = directional_error(scheme, _scalar, ex, squared=True)[0]
    e2 += directional_error(scheme, _scalar, ey, squared=True)[0]
    assert abs(np.sqrt(e2) - h1) < 1e-10 * h1
    # the reference-point gradient is the one through the (converged) inverse
    variables = scheme.variables
    _, x = mesh.evaluate_mesh_weights_points()
    derivative = scimba.vmap(
        lambda idx, pts: scimba.xp.einsum(
            "iv,qivd->qvd",
            variables.local_dofs(idx),
            variables.trial_basis.derivative(idx, pts),
        )
    )(mesh.cells_idx, x)
    gradient = np.asarray(_grad_u_h_quad(scheme, x))
    assert np.isfinite(gradient).all()
    mask = np.isfinite(np.asarray(derivative))
    assert np.abs(np.asarray(derivative)[mask] - gradient[mask]).max() < 1e-8


def bench_the_inverse_is_differentiable_where_the_patch_bows_out_of_its_corners():
    _, mesh = _patch_scheme()
    mapping = mesh.mapping.mappings[0]
    _, x = mesh.evaluate_mesh_weights_points()
    points = x.reshape(-1, 2)
    corners = mapping.physical_corners()
    seed = scimba.vmap(scimba.jacobian(lambda q: _bilinear_inverse(corners, q)))
    # the seed (negative discriminant there) is differentiable too since the safe
    # square root; the inverse's derivative is the Newton steps' either way
    assert np.isfinite(np.asarray(seed(points))).all()
    inverse = np.asarray(scimba.vmap(scimba.jacobian(mapping.backward))(points))
    assert np.isfinite(inverse).all()
    # d F^-1 = J^-1 where Newton has converged
    preimages = scimba.vmap(mapping.backward)(points)
    jac = np.asarray(scimba.vmap(scimba.jacfwd(mapping.forward))(preimages))
    assert np.abs(inverse @ jac - np.eye(2)).max() < 1e-8
