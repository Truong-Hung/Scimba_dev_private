"""Errors of a solved scheme on a mapped patch: no inversion of the cell map.

A patch that curves away from its corner quadrilateral has quadrature points
where the bilinear seed of the inverse map has a negative discriminant. The
reverse-mode derivative of that seed is NaN there (the clamped square root has
an infinite slope times a zero cotangent), and so was the H1 error computed by
inverting the map at each point (flux-aligned JET and MAST-U containers).
The errors read the basis at the known reference quadrature points instead.
"""

import numpy as np
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


PARAMS = np.array([1.18, 0.679, 0.269, 3.843, 0.507, 0.069])


def _swirl(p, a):
    """A curved patch, in polar form.

    Radius ``a0 + a1 u + a2 u (1 - u)``, angle ``a3 v + a4 u + a5 u v``.

    About 220 degrees of arc, so that the bilinear seed of the inverse map
    misses most of the interior (negative discriminant at 45 of 81 test points).
    """
    r = a[0] + a[1] * p[0] + a[2] * p[0] * (1.0 - p[0])
    theta = a[3] * p[1] + a[4] * p[0] + a[5] * p[0] * p[1]
    return xp.stack([r * xp.cos(theta), r * xp.sin(theta)])


def _curved_patch():
    mapping = FunctionQuadMapping(_swirl, PARAMS)
    corners = np.array(
        [
            np.asarray(mapping.forward(xp.asarray(c, dtype=float)))
            for c in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
    )  # tensor corner order (y0, y1)
    return MacroMesh(corners, np.array([[0, 1, 2, 3]]), 1, [mapping], ["swirl"])


def _exact(x):
    return xp.sin(1.3 * x[..., 0:1]) * xp.cos(0.9 * x[..., 1:2])


def _scalar(x):
    return _exact(x)[..., 0]


def _patch_scheme():
    block = g1._block(_curved_patch(), 6, 4)
    mesh = block.meshes[0]
    space = g1._space(mesh, "bs")
    space.project(_exact)  # the L2 projection reads the known preimages
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=lambda x: 0.0 * x[..., 0:1]), dirichlet=_exact
    )
    return EllipticFEscheme(model, space), mesh


def test_the_directional_errors_add_up_to_the_h1_error_on_a_curved_patch():
    """Finite errors (no NaN from the inverse seed) and ``e_x^2 + e_y^2 = h1^2``."""
    from scimba_jax.linear_approximation.error_analysis import (
        directional_error,
        h1_seminorm_error,
        l2_error,
    )

    scheme, _ = _patch_scheme()
    h1 = float(h1_seminorm_error(scheme, _exact))
    assert np.isfinite(h1) and np.isfinite(float(l2_error(scheme, _exact)))
    ex = lambda x: xp.asarray([1.0, 0.0])  # noqa: E731
    ey = lambda x: xp.asarray([0.0, 1.0])  # noqa: E731
    e2 = directional_error(scheme, _scalar, ex, squared=True)[0]
    e2 += directional_error(scheme, _scalar, ey, squared=True)[0]
    assert abs(np.sqrt(e2) - h1) < 1e-10 * h1
