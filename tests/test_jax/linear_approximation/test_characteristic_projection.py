"""The backward semi-Lagrangian DG remap with the upstream cells cut by the mesh."""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.characteristic_projection import (
    _candidates,
    _counter_clockwise,
    _located_candidates,
    _meeting,
    clip_by_quad,
    cut_cell_backward_projection,
    cut_cell_plan,
    unstructured_tables,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

xp = scimba.xp


def _box(n, degree, quad_order=4):
    low, width = np.array([-1.0, -1.0]), np.array([2.0, 2.0])
    mesh = Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        mapping=Mapping(
            mappings=[
                InvertibleFunction(
                    lambda y: xp.asarray(low) + y * xp.asarray(width),
                    lambda z: (z - xp.asarray(low)) / xp.asarray(width),
                )
            ]
        ),
    )
    return VariablesDG(basis=lagrange_basis(mesh, degree, value_equal=True))


def _sheared(n, degree):
    """An n x n grid of parallelograms (a shear), as an unstructured mesh."""
    g = np.linspace(-1.0, 1.0, n + 1)
    x, y = np.meshgrid(g, g, indexing="ij")
    nodes = np.stack([x + 0.3 * y, y], axis=-1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    k = (i * (n + 1) + j).ravel()
    # tensor order: (0,0), (0,1), (1,0), (1,1)
    cells = np.stack([k, k + 1, k + n + 1, k + n + 2], axis=1)
    mesh = UnstructuredMesh(nodes, cells, UnitSquareTensorized(dim=2, order=4))
    return VariablesDG(basis=lagrange_basis(mesh, degree, value_equal=True))


def _disk(h, degree):
    """gmsh quadrilaterals of the unit disk, curved (Q2) on the wall."""
    macro = macro_mesh_from_loops(
        ExactCircle(0.0, 0.0, 1.0), order=2, mesh_size=lambda x, y: h
    )
    mesh = UnstructuredMesh.from_macro_mesh(
        macro, UnitSquareTensorized(dim=2, order=degree + 2)
    )
    return VariablesDG(basis=lagrange_basis(mesh, degree, value_equal=True))


def _with(variables, f):
    variables.dofsl = variables.projector(f)
    return variables


def _integrals(variables):
    w, x = variables.mesh.evaluate_mesh_weights_points()
    w, x = xp.reshape(w, (-1,)), xp.reshape(x, (-1, 2))
    f = variables.evaluate(x)[:, 0]
    return float(xp.sum(w * f)), float(xp.sum(w * f**2))


@pytest.mark.parametrize("convex", [True, False])
def test_clipping_a_square_by_a_shifted_square(convex):
    """Two unit squares, one shifted by (0.3, 0.6): their intersection is the
    rectangle [0.3, 1] x [0.6, 1], area 0.28, four vertices (the others
    repeated). Two squares sharing a side: nothing. A square and itself
    (every vertex on the clipping lines): the square."""
    square = xp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    shifts = xp.asarray([[0.3, 0.6], [1.0, 0.0], [0.0, 0.0]])
    x, y = clip_by_quad(
        square + shifts[:, None], xp.broadcast_to(square, (3, 4, 2)), convex
    )
    x, y = np.asarray(x), np.asarray(y)
    area = 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
    np.testing.assert_allclose(area, [0.28, 0.0, 1.0], atol=1e-14)
    vertices = {tuple(p) for p in np.round(np.stack([x[0], y[0]], axis=1), 12)}
    assert vertices == {(0.3, 0.6), (1.0, 0.6), (1.0, 1.0), (0.3, 1.0)}


@pytest.mark.parametrize("degree", [1, 2])
def test_a_still_foot_gives_the_field_back(degree):
    variables = _with(_box(6, degree), lambda x: xp.sin(3 * x[..., :1]) * x[..., 1:])
    dofs, ok = cut_cell_backward_projection(variables, lambda z: z)
    assert bool(ok)
    np.testing.assert_allclose(
        np.asarray(dofs), np.asarray(variables.dofsl), rtol=0, atol=1e-12
    )


def test_a_translated_linear_field_is_exact():
    """``f = 1 + x + 2 y`` is in DG Q1 and continuous: its translate is
    projected exactly, whatever the cells the upstream cells straddle (the
    cells whose upstream cell leaves the box, the inflow, are left out)."""
    n = 6
    variables = _with(_box(n, 1), lambda x: 1.0 + x[..., :1] + 2.0 * x[..., 1:])
    shift = xp.asarray([0.07, -0.11])  # a fraction of a cell (h = 1/3)
    dofs, ok = cut_cell_backward_projection(variables, lambda z: z - shift)
    expected = variables.projector(
        lambda x: 1.0 + (x[..., :1] - 0.07) + 2.0 * (x[..., 1:] + 0.11)
    )
    assert bool(ok)
    # feet at x - 0.07 and y + 0.11: the first column and the last row leave
    i0, i1 = np.divmod(np.arange(n * n), n)
    inside = (i0 >= 1) & (i1 <= n - 2)
    np.testing.assert_allclose(
        np.asarray(dofs)[inside], np.asarray(expected)[inside], atol=1e-12
    )


def test_a_rotated_step_keeps_its_mass_and_does_not_grow():
    """A disk indicator rotated 40 steps (exact backward feet, Courant 0.6 at
    the corners): ``int f^2`` never grows -- a projection of an isometry,
    integrated exactly piece by piece (the cells' own Gauss rule makes it
    grow) -- and the mass is kept to round-off while nothing reaches the
    box. (Measured: the Gibbs tails of the step, 1e-4, spread a cell per
    step and leave through the box from the 5th step, 1e-5 of the mass by
    the 40th.)"""
    variables = _with(
        _box(16, 1),
        lambda x: xp.where(
            (x[..., :1] - 0.3) ** 2 + x[..., 1:] ** 2 < 0.2**2, 1.0, 0.0
        ),
    )
    angle = 0.05
    c, s = np.cos(angle), np.sin(angle)

    @scimba.jit
    def foot(z):  # backward rotation
        return xp.stack([c * z[0] + s * z[1], -s * z[0] + c * z[1]])

    mass0, l2_prev = _integrals(variables)
    for step in range(40):
        dofs, ok = cut_cell_backward_projection(variables, foot)
        assert bool(ok)
        variables.dofsl = dofs
        mass, l2 = _integrals(variables)
        if step < 3:
            assert abs(mass - mass0) < 1e-13 * mass0
        assert l2 <= l2_prev * (1 + 1e-12)
        l2_prev = l2


def test_unstructured_parallelograms_move_a_linear_field_exactly():
    """On parallelograms, given as an unstructured mesh, a translated linear
    field is exact (to round-off). One degree (2: the higher quadrature of
    the pieces); the still foot is the test of the quads below, the degrees
    and sizes: the benchmark of the same name."""
    variables = _with(_sheared(4, 2), lambda x: 1.0 + x[..., :1] + 2.0 * x[..., 1:])
    shift = xp.asarray([0.07, -0.11])
    dofs, ok = cut_cell_backward_projection(variables, lambda z: z - shift)
    expected = variables.projector(
        lambda x: 1.0 + (x[..., :1] - 0.07) + 2.0 * (x[..., 1:] + 0.11)
    )
    # the cells whose upstream cell leaves the domain (inflow) are left out
    inside = ~unstructured_tables(variables.mesh)["on_boundary"]
    assert bool(ok)
    np.testing.assert_allclose(
        np.asarray(dofs)[inside], np.asarray(expected)[inside], atol=1e-12
    )


def test_unstructured_quads_still_foot_gives_the_field_back():
    """Quadrilaterals that are no parallelograms (an unstructured mesh): each
    piece is integrated in its cell's unit square, where ``f^n psi |det|`` is
    a polynomial (exact with ``2p + 2`` points), so a still foot gives the
    field back to round-off. The wall cells, cut as straight quadrilaterals,
    are out. (The gmsh disk, degrees 1 and 2: the benchmark of the same
    name.)"""
    variables = _with(
        _distorted(4, 2), lambda x: xp.sin(3 * x[..., :1]) * x[..., 1:] + 1.0
    )
    inner = ~unstructured_tables(variables.mesh)["on_boundary"]
    assert inner.sum() == 4
    dofs, ok = cut_cell_backward_projection(variables, lambda z: z)
    error = np.abs(np.asarray(dofs) - np.asarray(variables.dofsl))[inner]
    assert bool(ok) and error.max() < 1e-12


def test_unstructured_disk_rotated_step_keeps_mass_and_does_not_grow():
    """A step rotated 10 times on the gmsh disk (exact backward feet): no
    cell flagged, ``int f^2`` never grows, the mass kept to round-off while
    nothing reaches the wall (the Gibbs tails spread a cell per step: the
    first steps; the wall's chords then lose 1e-8 by the 20th)."""
    variables = _with(
        _disk(0.1, 1),
        lambda x: xp.where(
            (x[..., :1] - 0.3) ** 2 + x[..., 1:] ** 2 < 0.25**2, 1.0, 0.0
        ),
    )
    c, s = np.cos(0.05), np.sin(0.05)

    @scimba.jit
    def foot(z):
        return xp.stack([c * z[0] + s * z[1], -s * z[0] + c * z[1]])

    mass0, l2_prev = _integrals(variables)
    for step in range(10):
        dofs, ok = cut_cell_backward_projection(variables, foot)
        assert bool(ok)
        variables.dofsl = dofs
        mass, l2 = _integrals(variables)
        if step < 3:
            assert abs(mass - mass0) < 1e-13 * mass0
        assert l2 <= l2_prev * (1 + 1e-12)
        l2_prev = l2


def test_a_plan_gives_the_remap_without_it():
    """The tables made once (:func:`cut_cell_plan`): the same DOFs as the
    remap that makes them, and the same compiled program at two remaps."""
    variables = _with(
        _disk(0.35, 1), lambda x: xp.exp(-8 * (x[..., :1] ** 2 + x[..., 1:] ** 2))
    )
    plan = cut_cell_plan(variables)

    @scimba.jit
    def foot(z):
        return z + 0.02 * xp.stack([-z[1], z[0]]) * (1.0 - xp.sum(z * z))

    with_plan, ok = cut_cell_backward_projection(variables, foot, plan=plan)
    without, _ = cut_cell_backward_projection(variables, foot)
    assert bool(ok)
    np.testing.assert_allclose(np.asarray(with_plan), np.asarray(without), atol=1e-14)


def test_the_cells_around_give_what_the_located_feet_give():
    """A small displacement takes the candidates around each cell, nothing
    located (``plan.reach``); the cells met are those met among the located
    candidates. A displacement larger than the reach is a displacement the
    feet must be located for. (The remap of a rotation, exact on a linear
    field, with the located feet: the benchmark of the same name.)"""
    variables = _with(_sheared(4, 1), lambda x: 1.0 + x[..., :1] - 2.0 * x[..., 1:])
    plan = cut_cell_plan(variables)
    corners = xp.asarray(plan.corners)
    quads = plan.vertices[corners]

    def rotated(angle):
        c, s = np.cos(angle), np.sin(angle)
        return lambda z: xp.stack([c * z[0] + s * z[1], -s * z[0] + c * z[1]])

    small, large = rotated(0.02), rotated(0.5)
    feet = scimba.vmap(small)(plan.vertices)
    moved = xp.max(xp.linalg.norm(feet - plan.vertices, axis=1))
    assert float(moved) < float(xp.min(plan.reach))
    around, _, _ = _candidates(variables.mesh, plan, feet, quads)
    located, ok = _located_candidates(variables.mesh, plan, feet, quads)
    assert bool(xp.all(ok))
    # the same pairs meet
    ccw = _counter_clockwise(quads)
    pairs = []
    for cand in (located, around):
        met = np.asarray(_meeting(feet[corners], ccw, cand))
        cells = np.repeat(np.arange(cand.shape[0])[:, None], cand.shape[1], axis=1)
        pairs.append(set(zip(cells[met], np.asarray(cand)[met])))
    assert pairs[0] == pairs[1]
    far = scimba.vmap(large)(plan.vertices)
    assert float(xp.max(xp.linalg.norm(far - plan.vertices, axis=1))) > float(
        xp.max(plan.reach)
    )


def test_a_non_convex_quadrilateral_is_clipped():
    """A dart above ``y = 3 / 4`` (the general pass): its two horns, a
    triangle of width 1/8 and height 1/4 each."""
    dart = xp.asarray([[[0.5, 0.0], [1.0, 1.0], [0.5, 0.5], [0.0, 1.0]]])
    square = xp.asarray([[[-1.0, 0.75], [2.0, 0.75], [2.0, 2.0], [-1.0, 2.0]]])
    x, y = clip_by_quad(dart, square, convex=False)
    x, y = np.asarray(x)[0], np.asarray(y)[0]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    np.testing.assert_allclose(area, 2 * 0.5 * 0.125 * 0.25, atol=1e-14)


def _distorted(n, degree):
    """An n x n grid of ``[-1, 1]^2`` with its inner nodes moved (no parallelogram)."""
    g = np.linspace(-1.0, 1.0, n + 1)
    x, y = np.meshgrid(g, g, indexing="ij")
    moved = np.random.default_rng(0).uniform(-0.2, 0.2, (2, n + 1, n + 1)) * 2.0 / n
    moved[:, [0, -1], :], moved[:, :, [0, -1]] = 0.0, 0.0
    nodes = np.stack([x + moved[0], y + moved[1]], axis=-1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    k = (i * (n + 1) + j).ravel()
    cells = np.stack([k, k + 1, k + n + 1, k + n + 2], axis=1)
    mesh = UnstructuredMesh(nodes, cells, UnitSquareTensorized(dim=2, order=4))
    return VariablesDG(basis=lagrange_basis(mesh, degree, value_equal=True))


def _shear(rate):
    """The exact foot of a rotation of angular speed ``1 - r^2``, inside ``r = 1``."""

    @scimba.jit  # one program, not one per primitive in the eager vmaps
    @scimba.jit
    def foot(z):
        a = -rate * xp.maximum(1.0 - xp.sum(z * z), 0.0)
        c, s = xp.cos(a), xp.sin(a)
        return xp.stack([c * z[0] - s * z[1], s * z[0] + c * z[1]])

    return foot


def _mean_defect(variables, foot, curved):
    """The largest ``|mean of T(1) - 1|`` over the cells inside ``r = 0.8``."""
    variables.dofsl = xp.ones_like(variables.dofsl)
    plan = cut_cell_plan(variables, curved=curved)
    dofs, ok = cut_cell_backward_projection(variables, foot, plan=plan)
    assert bool(ok)
    w, x = variables.mesh.evaluate_mesh_weights_points()
    variables.dofsl = dofs
    values = variables.evaluate_quad(x).reshape(w.shape)
    defect = xp.abs(xp.sum(w * (values - 1.0), axis=1) / xp.sum(w, axis=1))
    r = np.linalg.norm(np.asarray(plan.vertices)[plan.corners], axis=-1).max(axis=1)
    return float(np.asarray(defect)[r < 0.8].max())


def test_the_constant_is_reproduced_on_cells_that_are_no_parallelograms():
    """A rigid rotation (the upstream cells exact, straight): the remap of 1 is
    1 to the parabolas' error in the unit squares. Measured 8.1e-5 (straight
    sides there: 4e-3, in proportion to the displacement, whatever the mesh)."""

    @scimba.jit
    def foot(z):
        c, s = np.cos(0.02), np.sin(0.02)
        return xp.stack([c * z[0] + s * z[1], -s * z[0] + c * z[1]])

    assert _mean_defect(_distorted(8, 1), foot, curved=False) < 4e-4


def test_parabolic_upstream_sides_are_of_higher_order_in_a_shear():
    """The remap of 1 in a frozen shear, some vertices still (outside the unit
    disk): with straight upstream sides the area defect of the upstream cells
    (measured 1.3e-2 at this displacement), with the feet of the edges' middles
    1e-5."""
    foot = _shear(0.1)
    straight, curved = (
        _mean_defect(_distorted(8, 1), foot, curved=c) for c in (False, True)
    )
    assert 1e-3 < straight < 2e-2
    assert curved < 0.01 * straight


def test_parabolic_upstream_sides_keep_the_mass():
    """A bump moved once in a frozen shear, DG Q2, parabolic upstream sides:
    the mass kept to the quadrature of the bent pieces (1e-11 per remap on
    these cells; asserted 1e-9). (Ten steps against the exact solution, the
    error divided by 1.5 over straight sides: the benchmark of the same
    name.)"""

    @scimba.jit
    def bump(x):
        return xp.exp(-30.0 * ((x[..., :1] - 0.35) ** 2 + x[..., 1:] ** 2))

    variables = _with(_distorted(6, 2), bump)
    plan = cut_cell_plan(variables, curved=True)
    mass0, _ = _integrals(variables)
    dofs, ok = cut_cell_backward_projection(variables, _shear(0.1), plan=plan)
    assert bool(ok)
    variables.dofsl = dofs
    mass, _ = _integrals(variables)
    assert 0.1 < mass0 < 1.0 and abs(mass - mass0) < 1e-9 * mass0
