"""Hermite-Bezier (HB) C^n elements: the 1D basis, the tensor space, Poisson, frames.

Each defining property on the smallest case that breaks when it is broken: the
closed forms and delta identities of the 1D basis; the interpolant (and the L2
projector) exact on polynomials of degree ``N = 2n + 1`` per direction, the
cubic error constant; C^n across a face; a cubic Poisson solution reproduced
(Dirichlet on derivative DOFs); the parametric frame on a curved patch;
refusals.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_1d,
    hermite_bezier_basis,
    hermite_bezier_interpolation,
    partial_derivative,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (
    cartesian_mesh,
    rectilinear_mesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


def _space(mesh, order, frame="physical"):
    basis = hermite_bezier_basis(mesh, order, frame=frame)
    return VariablesFE(basis=basis, nb_variables=1, dof_map=HermiteBezierDofMap)


def _evaluate(variables, dofs, points):
    variables.dofsl = dofs
    return np.asarray(variables.evaluate(xp.asarray(points)))[..., 0]


def _poisson(mesh, order, exact, source, frame="physical"):
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=mesh.dim, f=source), dirichlet=exact
    )
    scheme = EllipticFEscheme(model, _space(mesh, order, frame))
    return type(scheme).solve(scheme, max_iter=1, matrix_free=False)


def _sine(x):
    return xp.sin(np.pi * x[..., 0:1]) * xp.sin(np.pi * x[..., 1:2])


def _sine_source(x):
    return 2.0 * np.pi**2 * _sine(x)


def _mapped_mesh(forward, backward, n):
    mapping = Mapping(mappings=[InvertibleFunction(forward, backward)])
    quad = UnitSquareTensorized(dim=2, order=6)
    return Mesh(
        dim=2, n_cells=(n, n), ref_quad=quad, mapping=mapping, is_identity_mapping=False
    )


# ── the 1D basis ─────────────────────────────────────────────────────────────


def test_the_closed_forms_and_the_delta_identities():
    """The note's polynomials (left vertex), the mirror ``H^p_1(s) = (-1)^p
    H^p_0(1 - s)`` and ``d^q H^p_k (vertex l) = delta_qp delta_kl`` (``n = 1``).

    The note prints 30 s^3 in the septic's first function: 20 s^3 is what the
    general formula and the delta identities give.
    """
    s = np.linspace(0.0, 1.0, 11)
    closed = {
        1: [2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s],
        2: [
            (6 * s**2 + 3 * s + 1) * (1 - s) ** 3,
            s * (3 * s + 1) * (1 - s) ** 3,
            s**2 * (1 - s) ** 3 / 2,
        ],
        3: [
            (20 * s**3 + 10 * s**2 + 4 * s + 1) * (1 - s) ** 4,
            s * (10 * s**2 + 4 * s + 1) * (1 - s) ** 4,
            s**2 * (4 * s + 1) * (1 - s) ** 4 / 2,
            s**3 * (1 - s) ** 4 / 6,
        ],
    }
    for order, expected in closed.items():
        values = np.asarray(hermite_bezier_1d(xp.asarray(s), order))
        np.testing.assert_allclose(values[:, : order + 1].T, expected, atol=1e-13)
        mirror = np.asarray(hermite_bezier_1d(xp.asarray(1.0 - s), order))
        signs = np.array([(-1.0) ** p for p in range(order + 1)])
        np.testing.assert_allclose(
            values[:, order + 1 :], signs * mirror[:, : order + 1], atol=1e-14
        )
    for index in range(4):  # k = index // 2, p = index % 2
        d = lambda t, i=index: hermite_bezier_1d(t, 1)[..., i]  # noqa: E731
        for q in range(2):
            for vertex in (0, 1):
                expected = float(vertex == index // 2 and q == index % 2)
                assert abs(float(d(xp.asarray(float(vertex)))) - expected) < 1e-12
            d = scimba.grad(d)


# ── interpolation ────────────────────────────────────────────────────────────


def _poly(order, dim):
    """A polynomial of degree exactly ``N = 2n + 1`` in every variable."""
    degree = 2 * order + 1

    def f(x):
        out, prod = 1.0 + 0.0 * x[0], 1.0 + 0.0 * x[0]
        for a in range(dim):
            out = out + (x[a] - 0.3 * (a + 1)) ** degree
            prod = prod * x[a] ** degree
        return (out + 0.7 * prod)[None]

    return f


@pytest.mark.parametrize(
    "order, mesh",
    [
        (1, lambda: rectilinear_mesh(((0.0, 0.3, 1.0), (0.0, 0.6, 1.0)), 4)),
        (1, lambda: cartesian_mesh((1, 1, 2), quad_order=4)),
    ],
    ids=["rectilinear-2d", "3d"],
)
def test_the_interpolant_is_exact_on_degree_n_polynomials(order, mesh):
    """And so is the L2 projector (2D); the DOF count is vertices x (n+1)^d."""
    mesh = mesh()
    variables = _space(mesh, order)
    n_vertices = np.prod(np.asarray(mesh.n_cells) + 1)
    assert variables.n_nodes_total == n_vertices * (order + 1) ** mesh.dim
    f = _poly(order, mesh.dim)
    dofs = hermite_bezier_interpolation(variables, f)
    lo = np.asarray(mesh.mapping.local_mapping(xp.zeros((1, mesh.dim))))[0]
    hi = np.asarray(mesh.mapping.local_mapping(xp.ones((1, mesh.dim))))[0]
    points = lo + (hi - lo) * np.random.default_rng(0).uniform(size=(40, mesh.dim))
    exact = np.asarray(scimba.jit(scimba.vmap(f))(xp.asarray(points)))[:, 0]
    assert np.max(np.abs(_evaluate(variables, dofs, points) - exact)) < 1e-11
    if mesh.dim == 2:
        projected = variables.projector(lambda x: scimba.vmap(f)(x))
        # Measured 3e-10 on a mixed-derivative DOF: the Jacobi-scaled mass has
        # condition ~2e3 and its CG stops at 1e-13.
        assert float(xp.max(xp.abs(projected - dofs))) < 1e-8


def test_the_cubic_interpolation_error_constant():
    """``f - Pi f = h^4 f''''(x) s^2 (1 - s)^2 / 24 + O(h^5)`` (``n = 1``, exp)."""
    n_cells = 16
    variables = _space(cartesian_mesh((n_cells,), quad_order=4), 1)
    dofs = hermite_bezier_interpolation(variables, lambda x: xp.exp(x))
    h = 1.0 / n_cells
    ratios = []
    for s in (0.25, 0.5):
        x = (np.arange(n_cells) + s) * h
        error = np.exp(x) - _evaluate(variables, dofs, x[:, None])
        ratios.append(error / (h**4 * np.exp(x) * s**2 * (1 - s) ** 2 / 24.0))
    # Measured |ratio - 1| = 1.3e-2 at s = 1/4 (the O(h) term), 6.5e-5 at 1/2.
    assert np.max(np.abs(np.concatenate(ratios) - 1.0)) < 3e-2


# ── continuity, Poisson ──────────────────────────────────────────────────────


def test_a_random_field_is_cn_across_an_interior_face():
    """``d^a_x d^b_y`` (``a, b <= 1``) agree across ``x = 0.3`` between cells of
    different widths (the ``h^p`` scaling); ``d^2_x`` does jump (exactly C^1)."""
    variables = _space(rectilinear_mesh(((0.0, 0.3, 1.0), (0.0, 0.45, 1.0)), 4), 1)
    dofs = xp.asarray(np.random.default_rng(2).normal(size=variables.dofsl.shape))
    point = xp.asarray([0.3, 0.2])  # on the face between cells 0 and 2

    def side(cell, index):
        u = lambda x: VariablesFE.local_expansion_pure(variables, dofs, cell, x)[0]  # noqa: E731
        return float(partial_derivative(u, index)(point))

    for index in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        left, right = side(0, index), side(2, index)
        assert abs(left - right) < 1e-10 * max(1.0, abs(left))
    assert abs(side(0, (2, 0)) - side(2, (2, 0))) > 1e-3


def test_a_cubic_solution_is_reproduced():
    """Non-homogeneous Dirichlet on value AND tangential-derivative DOFs (the
    value alone, or the normal derivative, would leave an O(1) error)."""

    def exact(x):
        x0, x1 = x[..., 0:1], x[..., 1:2]
        return x0**3 - 2 * x0 * x1**2 + x1**3 + 1

    def source(x):
        return -(2 * x[..., 0:1] + 6 * x[..., 1:2])

    mesh = rectilinear_mesh(((0.0, 0.4, 1.0), (-0.5, 0.2, 0.5)), 4)
    assert float(l2_error(_poisson(mesh, 1, exact, source), exact)) < 1e-11


def test_the_parametric_frame():
    """Curved annulus sector: the parametric frame (the pull-back) keeps bicubic
    accuracy. Axis-aligned box: the two frames are the same space, DOF by DOF
    up to ``L^q`` between a logical and a physical derivative."""

    def exact(x):
        return xp.sin(2.0 * x[..., 0:1]) * xp.cos(x[..., 1:2])

    def sector(y):
        r, t = 1.0 + y[..., 0], 0.5 * np.pi * y[..., 1]
        return xp.stack([r * xp.cos(t), r * xp.sin(t)], axis=-1)

    def sector_inv(x):
        r = xp.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2)
        t = xp.arctan2(x[..., 1], x[..., 0]) / (0.5 * np.pi)
        return xp.stack([r - 1.0, t], axis=-1)

    def solve(mesh, frame):
        return _poisson(mesh, 1, exact, lambda x: 5.0 * exact(x), frame)

    curved = solve(_mapped_mesh(sector, sector_inv, 2), "parametric")
    # Measured 5.0e-2 at n = 2 (3.7e-3, 2.4e-4 at n = 4, 8: rates 3.75, 3.93).
    assert float(l2_error(curved, exact)) < 0.07
    lx, ly = 2.0, 0.5
    box = _mapped_mesh(
        lambda y: xp.stack([lx * y[..., 0], -0.25 + ly * y[..., 1]], axis=-1),
        lambda x: xp.stack([x[..., 0] / lx, (x[..., 1] + 0.25) / ly], axis=-1),
        2,
    )
    physical = np.asarray(solve(box, "physical").variables.dofsl)[:, 0]
    parametric = np.asarray(solve(box, "parametric").variables.dofsl)[:, 0]
    q = HermiteBezierDofMap(hermite_bezier_basis(box, 1)).multi_indices(
        np.arange(physical.size)
    )
    # Measured 1.5e-11 of a DOF of size 0.7 at n = 3: two direct solves of
    # differently scaled, ill-conditioned systems.
    scaled = lx ** q[:, 0] * ly ** q[:, 1] * physical
    assert np.abs(parametric - scaled).max() < 1e-10 * np.abs(physical).max()


def test_refusals():
    """Order 0; a bent cell and the O-grid disk's curved patches (no frame shared
    by the vertex DOFs: phase 2)."""
    with pytest.raises(ValueError, match=">= 1"):
        hermite_bezier_basis(cartesian_mesh((2,)), 0)
    bent = _mapped_mesh(
        lambda x: xp.stack([x[..., 0], x[..., 1] + 0.1 * x[..., 0] ** 2], axis=-1),
        lambda y: xp.stack([y[..., 0], y[..., 1] - 0.1 * y[..., 0] ** 2], axis=-1),
        2,
    )
    with pytest.raises(ValueError, match="phase 2"):
        _space(bent, 1)
    disk = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    block = BlockStructuredMesh(disk, 2, UnitSquareTensorized(dim=2, order=4))
    with pytest.raises(ValueError, match="phase 2"):
        for mesh in block.meshes:  # the centre patch is affine, a ring patch is not
            _space(mesh, 1)
