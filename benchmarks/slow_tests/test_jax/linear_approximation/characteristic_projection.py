"""Slow runs moved from tests/test_jax/linear_approximation/test_characteristic_projection.py (end-to-end versions of unit tests); run by hand, not by pytest."""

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

from test_jax.linear_approximation.test_characteristic_projection import (_candidates, _counter_clockwise, _disk, _distorted, _integrals, _located_candidates, _meeting, _shear, _sheared, _with, cut_cell_backward_projection, cut_cell_plan, np, pytest, scimba, unstructured_tables, xp)  # noqa: F401



@pytest.mark.parametrize("degree", [1, 2])
def bench_unstructured_disk_still_foot_gives_the_field_back(degree):
    """gmsh quadrilaterals, not parallelograms: each piece is integrated in
    its cell's unit square, where ``f^n psi |det|`` is a polynomial (exact
    with ``2p + 2`` points). The wall cells, curved, are cut as straight
    quadrilaterals: out."""
    variables = _with(
        _disk(0.1, degree), lambda x: xp.sin(3 * x[..., :1]) * x[..., 1:] + 1.0
    )
    inner = ~unstructured_tables(variables.mesh)["on_boundary"]
    dofs, ok = cut_cell_backward_projection(variables, lambda z: z)
    error = np.abs(np.asarray(dofs) - np.asarray(variables.dofsl))[inner]
    assert bool(ok) and error.max() < 1e-12


@pytest.mark.parametrize("degree", [1, 2])
def bench_unstructured_parallelograms_move_a_linear_field_exactly(degree):
    """On parallelograms, given as an unstructured mesh, a still foot gives
    the field back and a translated linear field is exact (to round-off)."""
    variables = _with(
        _sheared(6, degree), lambda x: xp.sin(3 * x[..., :1]) * x[..., 1:]
    )
    dofs, ok = cut_cell_backward_projection(variables, lambda z: z)
    assert bool(ok)
    np.testing.assert_allclose(
        np.asarray(dofs), np.asarray(variables.dofsl), rtol=0, atol=1e-12
    )
    variables = _with(variables, lambda x: 1.0 + x[..., :1] + 2.0 * x[..., 1:])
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


def bench_the_cells_around_give_what_the_located_feet_give():
    """A small displacement takes the candidates around each cell, nothing
    located (``plan.reach``); the cells met are those met among the located
    candidates. A displacement larger than the reach locates the feet, and the
    remap of a rotation is exact on a linear field (parallelograms)."""
    variables = _with(_sheared(7, 1), lambda x: 1.0 + x[..., :1] - 2.0 * x[..., 1:])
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
    dofs, _ = cut_cell_backward_projection(variables, large, plan=plan)
    expected = variables.projector(
        lambda x: scimba.vmap(lambda z: (1.0 + large(z)[0] - 2.0 * large(z)[1])[None])(
            x.reshape(-1, 2)
        ).reshape(x.shape[:-1] + (1,))
    )
    # the cells whose upstream cell stays in the box
    r = np.linalg.norm(np.asarray(quads), axis=-1).max(axis=1)
    inner = r < 0.6
    np.testing.assert_allclose(
        np.asarray(dofs)[inner], np.asarray(expected)[inner], atol=1e-11
    )


def bench_parabolic_upstream_sides_keep_the_mass_and_the_accuracy():
    """A bump in a frozen shear, DG Q2, against the exact solution: parabolic
    sides divide the error by more than 1.5 in 10 steps, the mass kept to
    the quadrature of the bent pieces (1e-11 per remap on these cells)."""
    rate, n_steps = 0.1, 10

    @scimba.jit
    def bump(x):
        return xp.exp(-30.0 * ((x[..., :1] - 0.35) ** 2 + x[..., 1:] ** 2))

    back = _shear(rate * n_steps)
    step = _shear(rate)  # one function: a fresh closure per remap recompiles it
    errors = []
    for curved in (False, True):
        variables = _with(_distorted(12, 2), bump)
        plan = cut_cell_plan(variables, curved=curved)
        mass0, _ = _integrals(variables)
        for _ in range(n_steps):
            dofs, ok = cut_cell_backward_projection(variables, step, plan=plan)
            assert bool(ok)
            variables.dofsl = dofs
        mass, _ = _integrals(variables)
        assert abs(mass - mass0) < 1e-9 * mass0
        w, x = variables.mesh.evaluate_mesh_weights_points()
        exact = bump(scimba.vmap(back)(x.reshape(-1, 2)))
        values = variables.evaluate_quad(x).reshape(-1, 1)
        errors.append(float(xp.sqrt(xp.sum(w.reshape(-1, 1) * (values - exact) ** 2))))
    assert errors[1] < errors[0] / 1.5
