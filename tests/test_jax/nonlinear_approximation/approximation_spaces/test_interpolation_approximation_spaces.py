"""Interpolation spaces: exactness, rates, prepared points, batches, compilations.

The weights are interpolation data (nodal values, Greville values, HB vertex
jets) and ``u = B . (M theta)``. Checked: the 1D quasi-interpolant is exact
on ``P_p`` and the collocation interpolates; each space reproduces the
polynomials of its degree (values, gradients, Hessians) on a mapped patch;
the convergence orders (Lagrange q + 1, B-splines p + 1, bicubic HB 4) on a
patch, a C^1 container (four annulus sectors, curved) and an unstructured
mesh; prepared, unprepared and pointwise (``ParamFunction``) evaluations
agree, a batch of weights is the loop over it; the trainable leaves are the
weights alone; one trace per configuration, none for new weights.
"""

import itertools

import jax
import numpy as np
import pytest
from scipy.interpolate import BSpline
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation import test_evaluate_on_pieces as pieces

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    bspline_knots,
    lagrange_space,
    local_bspline_basis,
    local_bspline_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDofMap,
    UnstructuredLagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.interpolation_approximation_spaces import (  # noqa: E501
    BSplineInterpolationSpace,
    HermiteBezierInterpolationSpace,
    LagrangeInterpolationSpace,
    bspline_interpolation_1d,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
    auto_partition,
)

jax.config.update("jax_enable_x64", True)
xp = scimba.xp
SCALE = np.array([2.0, 1.0])


def _smooth(x):
    return xp.sin(1.3 * x[..., 0:1] + 0.4) * xp.cos(1.1 * x[..., 1:2])


def _cubic(x):
    """In ``Q_3`` (degree 3 per direction), not in ``Q_2``."""
    a, b = x[..., 0:1], x[..., 1:2]
    return 1.0 + a + 2.0 * b - a * b + 0.5 * a * a * b * b + a * a * a * b


def _quadratic(x):
    a, b = x[..., 0:1], x[..., 1:2]
    return 1.0 - a + 0.5 * a * a * b * b + a * b


# ── Spaces on one mapped patch ──────────────────────────────────────────────


def _mesh(n):
    return Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping(
            mappings=[
                InvertibleFunction(
                    lambda x: x * xp.asarray(SCALE), lambda y: y / xp.asarray(SCALE)
                )
            ]
        ),
    )


def _bspline(mesh, p, r):
    params = dict(order=p, regularity=r, out_dim=1)
    basis = AnalyticBasis(
        nb_basis=(p + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(local_bspline_basis, **params),
        local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **params),
        spline_regularity=r,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


def _hermite(mesh, n):
    return VariablesFE(
        basis=hermite_bezier_basis(mesh, n), nb_variables=1, dof_map=HermiteBezierDofMap
    )


CASES = {
    "lagrange3": (
        lambda m: lagrange_space(m, 3, value_equal=True),
        LagrangeInterpolationSpace,
        {},
    ),
    "bspline3_qi": (lambda m: _bspline(m, 3, 2), BSplineInterpolationSpace, {}),
    "bspline3_collocation": (
        lambda m: _bspline(m, 3, 2),
        BSplineInterpolationSpace,
        {"coefficients": "collocation"},
    ),
    "bspline2_c0": (lambda m: _bspline(m, 2, 0), BSplineInterpolationSpace, {}),
    "hermite1": (lambda m: _hermite(m, 1), HermiteBezierInterpolationSpace, {}),
}


def _points(n, seed=0):
    return xp.asarray(np.random.default_rng(seed).random((n, 2)) * SCALE)


def _jets(f, x):
    def scalar(z):
        return f(z)[0]

    return (
        f(x),
        scimba.vmap(scimba.jacfwd(scalar))(x),
        scimba.vmap(scimba.hessian(scalar))(x),
    )


# ── 1D operators ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("p,r", [(1, 0), (2, 1), (3, 2), (3, 0), (4, 2)])
def test_the_1d_quasi_interpolant_is_exact_on_polynomials(p, r):
    """The spline of the quasi-interpolant coefficients of ``x^k``, ``k <= p``,
    is ``x^k``; the collocation interpolates at the Greville points."""
    knots = bspline_knots(5, p, r)
    x = np.linspace(0.0, 1.0, 37)
    for kind in ("quasi_interpolant", "collocation"):
        greville, matrix = bspline_interpolation_1d(5, p, r, kind)
        for k in range(p + 1):
            spline = BSpline(knots, matrix @ greville**k, p)
            assert np.abs(spline(x) - x**k).max() < 1e-12
    # local: p + 1 entries per row
    _, matrix = bspline_interpolation_1d(5, p, r)
    assert (np.abs(matrix) > 0).sum(axis=1).max() <= p + 1
    greville, inverse = bspline_interpolation_1d(5, p, r, "collocation")
    data = np.random.default_rng(0).random(greville.size)
    assert np.abs(BSpline(knots, inverse @ data, p)(greville) - data).max() < 1e-12


# ── One patch ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", [n for n in sorted(CASES) if n != "bspline2_c0"])
def test_a_patch_reproduces_its_polynomials_with_derivatives(name):
    make, cls, kwargs = CASES[name]
    poly = _quadratic if name == "bspline2_c0" else _cubic
    space = cls(make(_mesh(3)), function=poly, **kwargs)
    x = _points(60)
    prepared = space.prepare(x, derivatives=2)
    values, gradients, hessians = space.evaluate(prepared, derivatives=2)
    exact = _jets(poly, x)
    assert float(xp.max(xp.abs(values - exact[0]))) < 1e-12
    assert float(xp.max(xp.abs(gradients[:, 0] - exact[1]))) < 1e-11
    assert float(xp.max(xp.abs(hessians[:, 0] - exact[2]))) < 1e-10
    # same values unprepared and pointwise (the ParamFunction path)
    assert float(xp.max(xp.abs(space.evaluate(x) - values))) < 1e-13
    assert abs(float(space.local_evaluate(x[3])[0] - values[3, 0])) < 1e-13


@pytest.mark.parametrize(
    "name,rate",
    [
        ("lagrange3", 3.7),
        ("bspline3_qi", 3.7),
        ("hermite1", 3.7),
    ],
)
def test_the_patch_rates(name, rate):
    """Max error at random points, 4 then 8 cells per side. Measured: Lagrange
    Q3 4.0, B-spline QI 3.8, collocation 4.3, HB 4.0."""
    make, cls, kwargs = CASES[name]
    x = _points(300)
    errors = [
        float(
            xp.max(
                xp.abs(
                    cls(make(_mesh(n)), function=_smooth, **kwargs).evaluate(x)
                    - _smooth(x)
                )
            )
        )
        for n in (4, 8)
    ]
    assert np.log2(errors[0] / errors[1]) > rate, errors


def test_a_batch_of_weights_is_the_loop_and_new_weights_do_not_retrace():
    space = BSplineInterpolationSpace(_bspline(_mesh(4), 3, 2), function=_smooth)
    x = _points(50, seed=1)
    prepared = space.prepare(x, derivatives=1)
    batch = xp.stack([space.weights, -2.0 * space.weights, space.weights**2])
    values, gradients = space.evaluate(prepared, batch, derivatives=1)
    assert values.shape == (3, 50, 1) and gradients.shape == (3, 50, 1, 2)
    for k in range(3):
        one = space.evaluate(prepared, batch[k], derivatives=1)
        assert float(xp.max(xp.abs(one[0] - values[k]))) < 1e-13
        assert float(xp.max(xp.abs(one[1] - gradients[k]))) < 1e-12
    unprepared = space.evaluate(x, batch)
    assert float(xp.max(xp.abs(unprepared - values))) < 1e-13
    before = dict(space.traces)
    space.evaluate(prepared, 3.0 * batch, derivatives=1)
    space.evaluate(_points(50, seed=2), batch)
    space.prepare(_points(50, seed=3), derivatives=1)
    assert dict(space.traces) == before


def test_the_weights_are_the_only_trainable_leaves():
    """``n_theta == n_weights x nb_variables``: the geometry, the bases and
    the operator ``M`` stay frozen."""
    space = BSplineInterpolationSpace(_bspline(_mesh(3), 3, 2), nb_variables=2)
    active, _ = auto_partition(space)
    n_active = sum(int(scimba.xp.size(a)) for a in scimba.tree_util.tree_leaves(active))
    assert n_active == space.n_weights * 2 == space.ndof


def test_the_variable_is_differentiable_in_the_point():
    """``u.gradient("x")`` of the pointwise variable is the prepared gradient."""
    space = HermiteBezierInterpolationSpace(_hermite(_mesh(3), 1), function=_smooth)
    x = _points(5, seed=4)
    _, gradients = space.evaluate(space.prepare(x, derivatives=1), derivatives=1)
    (c,) = space.get_intermediate_values()
    (variable,) = space.create_variables()
    for i in range(5):
        g = scimba.grad(lambda z: variable(space, z, c)[0])(x[i])
        assert float(xp.max(xp.abs(g - gradients[i, 0]))) < 1e-12


# ── A C^1 container: four curved annulus sectors ────────────────────────────


def _annulus(kind, n):
    block = g1._block(macro_mesh_annulus_sectors(1.0, 2.0, g1.RING), n, 4)
    spaces, _, extraction, _ = g1._glued(block, kind, 1)
    return spaces, extraction, block


def _ring_points(n, seed=0):
    rng = np.random.default_rng(seed)
    r, t = 1.0 + rng.random(n), 2.0 * np.pi * rng.random(n)
    return xp.asarray(np.stack([r * np.cos(t), r * np.sin(t)], axis=1))


@pytest.mark.parametrize(
    "kind,cls,levels,rate",
    [
        ("bs", BSplineInterpolationSpace, (8, 16), 3.3),
        ("hb1", HermiteBezierInterpolationSpace, (4, 8), 3.8),
    ],
)
def test_the_glued_container_rates(kind, cls, levels, rate):
    """C^1 cubic B-splines (Greville values merged on the interfaces, local
    quasi-interpolants, ``E L``) and bicubic HB (frame DOFs). Measured max
    error ratios: B-splines 2.2, 3.1, 3.6, 3.9 from 2 to 32 cells (the
    curved sectors are pre-asymptotic below 16), HB 3.7, 4.1, 4.0."""
    x = _ring_points(400)
    errors = []
    for n in levels:
        spaces, extraction, block = _annulus(kind.split("_")[0], n)
        options = {"coefficients": "collocation"} if "collocation" in kind else {}
        space = cls(
            spaces, extraction=extraction, block_mesh=block, function=_smooth, **options
        )
        prepared = space.prepare(x)
        assert bool(xp.all(prepared.ok))
        errors.append(float(xp.max(xp.abs(space.evaluate(prepared) - _smooth(x)))))
    assert np.log2(errors[0] / errors[1]) > rate, errors


def test_the_glued_bspline_space_merges_its_greville_points():
    """Fewer data points than the patches' Greville points (merged on the
    interfaces), more than the glued DOFs, which are the weights; the
    patchwise collocation through ``L`` gives back the DOFs of a field of the
    glued space exactly."""
    spaces, extraction, block = _annulus("bs", 2)
    space = BSplineInterpolationSpace(spaces, extraction=extraction, block_mesh=block)
    per_patch = sum(int(v.n_nodes_total) for v in spaces)
    assert extraction.n_global < space.n_points < per_patch
    assert space.n_weights == extraction.n_global
    collocation = BSplineInterpolationSpace(
        spaces, extraction=extraction, block_mesh=block, coefficients="collocation"
    )
    # a random glued field, its values at the merged Greville points
    g = xp.asarray(np.random.default_rng(0).normal(size=(extraction.n_global, 1)))
    c = xp.concatenate(extraction.apply(g))
    prepared = collocation.prepare(collocation.points)
    values = xp.einsum("nb,nbk->nk", prepared.values, c[prepared.rows])
    dofs = collocation.interpolate(values)
    assert float(xp.max(xp.abs(dofs - g))) < 1e-10
    assert float(xp.max(xp.abs(collocation.coefficients(dofs) - c))) < 1e-10


def test_a_lagrange_container_is_exact_on_q2():
    """A C^0 Q2 container (3 x 3 patches) given as its scheme: the weights are
    the global nodal values."""
    container = pieces._lagrange_grid(3, 2)
    space = LagrangeInterpolationSpace(container, function=_quadratic)
    assert space.n_weights == container.extraction.n_global
    x = xp.asarray(np.random.default_rng(1).random((200, 2)))
    assert float(xp.max(xp.abs(space.evaluate(x) - _quadratic(x)))) < 1e-12


# ── An unstructured mesh ────────────────────────────────────────────────────


def _warp(p):
    return p + 0.05 * np.stack(
        [
            np.sin(np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1]),
            np.sin(2 * np.pi * p[:, 0]) * np.sin(np.pi * p[:, 1]),
        ],
        axis=1,
    )


def _unstructured(n, q):
    """``n x n`` curved Q_q cells of a smoothly warped square."""
    side = n * q + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = _warp(np.array([[a, b] for a in axis for b in axis]))
    cells = np.array(
        [
            [
                (r * q + a) * side + (c * q + b)
                for a, b in itertools.product(range(q + 1), repeat=2)
            ]
            for r in range(n)
            for c in range(n)
        ]
    )
    mesh = UnstructuredMesh(
        nodes=nodes,
        cells=cells,
        ref_quad=UnitSquareTensorized(dim=2, order=q + 1),
        order=q,
    )
    return lagrange_space(mesh, q, dof_map=UnstructuredLagrangeDofMap, value_equal=True)


def test_an_unstructured_mesh_rate_and_hint_cells():
    """Q2 on curved cells: rate 3 (measured 2.6 from 4 to 8, 2.9 from 8 to
    16). The cells of a prepared set, given as hints for points moved a
    little, give the same values as a fresh location."""
    x = xp.asarray(_warp(0.02 + 0.96 * np.random.default_rng(0).random((300, 2))))
    errors = []
    for n in (4, 8):
        space = LagrangeInterpolationSpace(_unstructured(n, 2), function=_smooth)
        prepared = space.prepare(x)
        assert bool(xp.all(prepared.ok))
        errors.append(float(xp.max(xp.abs(space.evaluate(prepared) - _smooth(x)))))
    assert np.log2(errors[0] / errors[1]) > 2.4, errors
    moved = x + 0.01
    fresh = space.evaluate(moved)
    hinted = space.evaluate(moved, hint_cells=prepared.cells)
    assert float(xp.max(xp.abs(hinted - fresh))) < 1e-13
    assert space.traces["prepare0h"] == 1


# ── One cell family, and the compilations ──────────────────────────────────


def test_the_cell_family_path_is_the_switch_path():
    """B-splines given as ``LocalBasis`` form one cell family (one kernel for
    every cell, no group switch for the values); the same space with plain
    callables goes through the group switch. Same values and gradients."""
    from scimba_jax.linear_approximation.basis.continuity import (
        VariablesPatchSpace,
        block_interfaces,
        continuity_extraction,
    )

    block = g1._block(macro_mesh_annulus_sectors(1.0, 2.0, g1.RING), 2, 4)
    family = [_bspline(mesh, 3, 2) for mesh in block.meshes]
    extraction = continuity_extraction(
        [VariablesPatchSpace(v) for v in family], block_interfaces(block, 1)
    )[0]
    spaces, _, plain_extraction, _ = g1._glued(block, "bs", 1)
    x = _ring_points(60, seed=3)
    out = []
    for patches, e in ((family, extraction), (spaces, plain_extraction)):
        space = BSplineInterpolationSpace(
            patches, extraction=e, block_mesh=block, function=_smooth
        )
        out.append(space.evaluate(space.prepare(x, derivatives=1), derivatives=1))
        out[-1] += (space.pieces.family_key is not None,)
    assert out[0][2] and not out[1][2]
    assert float(xp.max(xp.abs(out[0][0] - out[1][0]))) < 1e-12
    assert float(xp.max(xp.abs(out[0][1] - out[1][1]))) < 1e-11


def test_no_compilation_for_new_points_or_weights():
    """Perf guard: once a configuration ran, new points (same count) and new
    weights (same batch) compile nothing (JAX's pxla log)."""
    import logging

    class Counter(logging.Filter):
        count = 0

        def filter(self, record):
            if "Compiling" in record.getMessage():
                Counter.count += 1
            return False

    spaces, extraction, block = _annulus("bs", 2)
    space = BSplineInterpolationSpace(
        spaces, extraction=extraction, block_mesh=block, function=_smooth
    )
    batch = xp.stack([space.weights, 2.0 * space.weights])
    prepared = space.prepare(_ring_points(40), derivatives=1)
    space.evaluate(prepared, batch, derivatives=1)
    space.evaluate(_ring_points(40, seed=1), batch)
    new_points = (_ring_points(40, seed=2), _ring_points(40, seed=3))
    new_weights = (3.0 * batch, -batch)  # eager products, compiled here
    logger = logging.getLogger("jax._src.interpreters.pxla")
    saved = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    logger.addFilter(Counter())
    try:
        prepared = space.prepare(new_points[0], derivatives=1)
        space.evaluate(prepared, new_weights[0], derivatives=1)
        space.evaluate(new_points[1], new_weights[1])
    finally:
        logger.filters.clear()
        jax.config.update("jax_log_compiles", saved)
    assert Counter.count == 0
    assert all(count == 1 for count in space.traces.values()), dict(space.traces)


# ── Periodic spline interpolation (semi-Lagrangian, 2026-11-10) ─────────────


@pytest.mark.parametrize("p", [3])
def test_periodic_1d_interpolant_interpolates_is_periodic_and_converges(p):
    """``n`` periodic Greville points; the derivatives up to ``p - 1`` match at
    the ends; measured max-error rate 16 -> 32 cells: 3.4 (p = 2), 4.3 (p = 3)."""

    def f(x):
        return np.sin(2 * np.pi * x) + 0.3 * np.cos(6 * np.pi * x)

    errors = []
    for n in (16, 32):
        points, a = bspline_interpolation_1d(n, p, p - 1, "collocation", periodic=True)
        assert points.shape == (n,) and a.shape == (n + p, n)
        knots = bspline_knots(n, p, p - 1)
        spline = BSpline(knots, a @ f(points), p)
        np.testing.assert_allclose(spline(points), f(points), atol=1e-13)
        for j in range(p):
            d = spline.derivative(j) if j else spline
            assert abs(d(0.0) - d(1.0)) < 1e-9 * (1 + abs(d(0.0)))
        x = np.linspace(0.0, 1.0, 1001)
        errors.append(np.abs(spline(x) - f(x)).max())
    assert np.log2(errors[0] / errors[1]) > p
    with pytest.raises(ValueError):
        bspline_interpolation_1d(8, 3, 2, "quasi_interpolant", periodic=True)


def test_periodic_axis_of_a_spline_space():
    """``periodic=(0,)`` on a rectangle: periodic in ``x`` (value and gradient at
    the two ends), interpolating, ``n`` points along the axis."""

    def g(x):
        return xp.sin(xp.pi * x[..., 0:1]) * xp.cos(1.1 * x[..., 1:2])  # period 2

    n = 8
    variables = _bspline(_mesh(n), 3, 2)
    space = BSplineInterpolationSpace(
        variables, function=g, coefficients="collocation", periodic=(0,)
    )
    assert space.n_points == n * (n + 3)  # n periodic Greville points x n + 3
    assert space.n_weights == (n + 3) ** 2  # the patch's raw coefficients
    pts = np.asarray(space.points)
    np.testing.assert_allclose(
        np.asarray(space.evaluate(pts)), np.asarray(g(xp.asarray(pts))), atol=1e-12
    )
    y = np.linspace(0.05, 0.95, 5)
    ends = np.concatenate([np.stack([0 * y, y], 1), np.stack([0 * y + 2.0, y], 1)])
    values, grads = space.evaluate(ends, derivatives=1)
    np.testing.assert_allclose(
        np.asarray(values[:5]), np.asarray(values[5:]), atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(grads[:5]), np.asarray(grads[5:]), atol=1e-10)
    with pytest.raises(ValueError):
        BSplineInterpolationSpace(variables, periodic=(0,))  # needs collocation


@pytest.mark.parametrize("coefficients", ["quasi_interpolant", "collocation"])
@pytest.mark.parametrize("mass", ["samples", "space"])
def test_the_glued_sample_projection_reproduces_an_element_of_the_glued_space(
    mass, coefficients
):
    """``sample_projection`` on a container (``E^T Phi^T W Phi E g = E^T Phi^T
    W y``, CG): a field of the glued space, sampled at scattered weighted
    points, comes back as its own DOFs, with the samples' mass (exact least
    squares) and with the block mesh's (the L2 projection of an element of
    the space). The DOFs are stored as they are, so the data map ``A`` plays
    no part: exact with the quasi-interpolant too, which does not reproduce
    the spline space from its values (4e-3 off on this annulus)."""
    spaces, extraction, block = _annulus("bs", 8)
    space = BSplineInterpolationSpace(
        spaces,
        extraction=extraction,
        block_mesh=block,
        function=_smooth,
        coefficients=coefficients,
    )
    x = _ring_points(6000, seed=1)
    weights = xp.asarray(np.random.default_rng(2).random(6000))
    values = space.evaluate(x)
    if mass == "space":
        # a quadrature of the field itself: the projection is the identity
        w_q, x_q = block.evaluate_mesh_weights_points()
        x, weights = xp.reshape(x_q, (-1, 2)), xp.reshape(w_q, (-1,))
        values = space.evaluate(x)
    theta = space.sample_projection(x, values, weights, mass=mass)
    np.testing.assert_allclose(
        np.asarray(theta), np.asarray(space.weights), rtol=0, atol=1e-9
    )
    # stored as they are, the data read back at the points
    new = space.with_weights(theta)
    probe = _ring_points(500, seed=3)
    np.testing.assert_allclose(
        np.asarray(new.evaluate(probe)),
        np.asarray(space.evaluate(probe)),
        rtol=0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(new.values), np.asarray(space.evaluate(space.points)), atol=1e-9
    )


def test_a_bspline_space_stores_its_coefficients_and_its_data():
    """The weights are the spline coefficients (``A`` applied once, at the
    data): on one patch ``evaluate`` reads them as they are (``E = I``, no
    operator); ``values`` keeps the data; ``with_values`` interpolates new
    data once, ``with_weights`` reads the data of new coefficients back."""
    variables = _bspline(_mesh(6), 3, 2)
    space = BSplineInterpolationSpace(
        variables, function=_smooth, coefficients="collocation"
    )
    assert space.operator is None
    np.testing.assert_array_equal(
        np.asarray(space.coefficients()), np.asarray(space.weights)
    )
    data = space.values_of(_smooth)
    np.testing.assert_array_equal(np.asarray(space.values), np.asarray(data))
    np.testing.assert_allclose(
        np.asarray(space.weights), np.asarray(space.interpolate(data)), atol=0
    )
    doubled = space.with_values(2.0 * data)
    np.testing.assert_allclose(
        np.asarray(doubled.weights), 2.0 * np.asarray(space.weights), atol=1e-12
    )
    back = space.with_weights(2.0 * space.weights)
    np.testing.assert_allclose(
        np.asarray(back.values), 2.0 * np.asarray(data), atol=1e-12
    )
    leaves_a, tree_a = scimba.tree_util.tree_flatten(space)
    leaves_b, tree_b = scimba.tree_util.tree_flatten(back)
    assert tree_a == tree_b and len(leaves_a) == len(leaves_b)


def test_the_glued_sample_projection_refuses_a_dof_no_sample_sees():
    """Samples in one sector only: the other sectors' glued DOFs have an empty
    row of the sample mass, refused on concrete points."""
    spaces, extraction, block = _annulus("bs", 4)
    space = BSplineInterpolationSpace(
        spaces, extraction=extraction, block_mesh=block, function=_smooth
    )
    rng = np.random.default_rng(0)
    r, t = 1.0 + rng.random(500), 0.3 * rng.random(500)
    x = xp.asarray(np.stack([r * np.cos(t), r * np.sin(t)], axis=1))
    with pytest.raises(ValueError, match="sample point"):
        space.sample_projection(x, space.evaluate(x))


def test_the_glued_sample_projection_from_seed_starts_is_the_same():
    """``hint=(patches, logical)``: the samples located from nearby seeds
    (``locate_from``), the same projection as the full location."""
    spaces, extraction, block = _annulus("bs", 8)
    space = BSplineInterpolationSpace(
        spaces,
        extraction=extraction,
        block_mesh=block,
        function=_smooth,
        coefficients="collocation",
    )
    seeds = _ring_points(3000, seed=5)
    locator = space.pieces.locator
    p0, c0, x0, _ = locator.locate(seeds)
    starts = (p0, locator.logical_points(p0, c0, x0))
    moved = seeds * 1.002  # a little outward, inside the annulus
    values = space.evaluate(moved) * 1.1
    weights = xp.asarray(np.random.default_rng(6).random(3000))
    plain = space.sample_projection(moved, values, weights)
    started = space.sample_projection(moved, values, weights, hint=starts)
    np.testing.assert_allclose(
        np.asarray(started), np.asarray(plain), rtol=0, atol=1e-10
    )


def test_the_quadrature_weights_integrate_the_interpolant():
    """Glued C^1 cubic B-splines on four annulus sectors (collocation): the
    weights at the Greville points integrate the interpolant of any data
    (the mesh's rule on the same space), the constants to the area 3 pi."""
    spaces, extraction, block = _annulus("bs", 4)
    space = BSplineInterpolationSpace(
        spaces,
        extraction=extraction,
        block_mesh=block,
        function=_smooth,
        coefficients="collocation",
    )
    omega = np.asarray(space.quadrature_weights())
    assert omega.shape == (space.n_points,)
    assert abs(omega.sum() - 3.0 * np.pi) < 1e-10
    w_q, x_q = block.evaluate_mesh_weights_points()
    w_q, x_q = np.asarray(w_q).reshape(-1), xp.reshape(x_q, (-1, 2))
    data = np.random.default_rng(0).standard_normal(space.n_points)
    theta = space.interpolate(xp.asarray(data)[:, None])
    exact = float(np.sum(w_q * np.asarray(space.evaluate(x_q, theta))[:, 0]))
    assert abs(float(omega @ data) - exact) < 1e-10 * max(1.0, abs(exact))
