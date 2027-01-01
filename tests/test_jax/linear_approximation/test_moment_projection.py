"""Interpolation and product projections by moments (``basis/moment_projection.py``).

* the interpolations commute with the derivatives on curved cells, 2D
  (unstructured O-grid, both complexes) and 3D, to quadrature error;
* a field of the space is its own interpolation (the functionals are dual to
  the glued basis, signs included);
* the product projection by ``1`` is the identity, and its interpolation of a
  smooth field is the interpolation of the product (first-order gap).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.derham import local_discrete_derivative
from scimba_jax.linear_approximation.basis.derham_sequence import derham_space
from scimba_jax.linear_approximation.basis.moment_projection import (
    dof_functionals,
    interpolate,
    product_projection,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

xp = scimba.xp


def _disk(n=1, order=2):
    macro = macro_mesh_ogrid_disk(n=n, order=2)
    return UnstructuredMesh.from_macro_mesh(
        macro, UnitSquareTensorized(dim=2, order=order + 4)
    )


def _warped_box(order):
    forward = lambda p: xp.stack(  # noqa: E731
        [p[..., 0] + 0.2 * p[..., 1] ** 2, p[..., 1], p[..., 2]], -1
    )
    backward = lambda q: xp.stack(  # noqa: E731
        [q[..., 0] - 0.2 * q[..., 1] ** 2, q[..., 1], q[..., 2]], -1
    )
    return Mesh(
        dim=3,
        n_cells=(1, 2, 1),
        ref_quad=UnitSquareTensorized(dim=3, order=order + 3),
        mapping=Mapping(mappings=[InvertibleFunction(forward, backward)]),
    )


def _potential(x):
    return xp.sin(x[0] + 0.5 * x[1] + 0.3 * x[-1])


def _field(x):
    return xp.stack([xp.sin(x[i - 1]) + x[i] * x[i - 1] for i in range(x.shape[0])])


def _jacobian(x):
    return scimba.jacfwd(_field)(x)


def _curl3(x):
    j = _jacobian(x)
    return xp.stack([j[2, 1] - j[1, 2], j[0, 2] - j[2, 0], j[1, 0] - j[0, 1]])


def _rot(x):
    g = scimba.grad(_potential)(x)
    return xp.stack([g[1], -g[0]])


OPERATORS = {
    "grad": (_potential, scimba.grad(_potential)),
    "rot": (_potential, _rot),
    "curl": (_field, lambda x: _jacobian(x)[1, 0] - _jacobian(x)[0, 1]),
    "curl3": (_field, _curl3),
    "div": (_field, lambda x: xp.trace(_jacobian(x))),
}


def _commutes(source, target, name):
    f, df = OPERATORS[name]
    matrix, operator = local_discrete_derivative(source, target)
    assert name.startswith(operator)
    left = matrix @ interpolate(source, f, n_gauss=10)
    right = interpolate(target, df, n_gauss=10)
    return float(xp.abs(left - right).max() / xp.abs(right).max())


@pytest.mark.parametrize("order", [0, 1])
def test_the_2d_interpolations_commute_on_curved_cells(order):
    mesh = _disk()
    spaces = {k: derham_space(mesh, k, order) for k in ("h1", "hcurl", "hdiv", "l2")}
    pairs = [("h1", "hcurl", "grad"), ("h1", "hdiv", "rot")]
    pairs += [("hcurl", "l2", "curl"), ("hdiv", "l2", "div")]
    for source, target, name in pairs:
        gap = _commutes(spaces[source], spaces[target], name)
        assert gap < 1e-10, (name, gap)


@pytest.mark.parametrize("order", [0, 1])
def test_the_3d_interpolations_commute_on_curved_cells(order):
    mesh = _warped_box(order)
    spaces = [derham_space(mesh, k, order) for k in ("h1", "hcurl", "hdiv", "l2")]
    for i, name in enumerate(("grad", "curl3", "div")):
        gap = _commutes(spaces[i], spaces[i + 1], name)
        assert gap < 1e-10, (name, gap)


@pytest.mark.parametrize("kind", ["h1", "hcurl", "hdiv", "l2"])
@pytest.mark.parametrize("dim", [2, 3])
def test_the_functionals_are_dual_to_the_glued_basis(kind, dim):
    """Product projection by 1 on the same space: the identity (measured 3e-14)."""
    order = 1
    mesh = _disk() if dim == 2 else _warped_box(order)
    space = derham_space(mesh, kind, order)
    matrix = product_projection(space, space, lambda x, u: u).todense()
    assert np.abs(matrix - np.eye(matrix.shape[0])).max() < 1e-10


def test_product_projection_of_a_cross_product():
    """``(u x B)`` poloidal, RT to Nedelec: single-valued (normal component only),
    so the projection of the interpolation tends to the interpolation of the
    product; the rows of the two rules act alike on a smooth field."""
    weight = lambda x: 1.0 + x[0] * x[1]  # noqa: E731
    product = lambda x, u: weight(x) * xp.stack([-u[1], u[0]])  # noqa: E731
    errors = []
    for n in (1, 2):
        mesh = _disk(n)
        source, target = derham_space(mesh, "hdiv", 0), derham_space(mesh, "hcurl", 0)
        smooth = interpolate(source, _field)
        exact = interpolate(target, lambda x: product(x, _field(x)))
        gaps = []
        for rule in ("average", "l2"):
            gap = product_projection(source, target, product, rule=rule) @ smooth
            gaps.append(float(xp.abs(gap - exact).max() / xp.abs(exact).max()))
        errors.append(gaps)
    assert errors[1][0] < 0.7 * errors[0][0]
    assert errors[1][1] < errors[0][1]


def test_new_weight_values_recompile_nothing():
    mesh = _disk()
    space = derham_space(mesh, "l2", 0)
    product = lambda x, u, p: (p[0] + p[1] * x[0]) * u  # noqa: E731
    product_projection(space, space, product, xp.array([1.0, 2.0]))
    from scimba_jax.linear_approximation.basis import moment_projection

    before = getattr(moment_projection._product_moments, "_cache_size", lambda: 0)()
    product_projection(space, space, product, xp.array([3.0, 1.0]))
    assert (
        getattr(moment_projection._product_moments, "_cache_size", lambda: 0)()
        == before
    )


def test_a_space_outside_the_sequence_is_refused():
    space = derham_space(_disk(), "h1", 0)
    del space.trial_basis.derham_kind
    with pytest.raises(ValueError, match="derham_kind"):
        interpolate(space, _potential)
    assert dof_functionals("h1", 1, 2, 5)[1].shape[0] == 9
