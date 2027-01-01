"""Critical points of a field: cell by cell (FEM, DG), on a grid (smooth fields).

A quadratic ``(x - a)^2 + s (y - b)^2`` is held exactly by Q2: the cell-wise
Newton lands on its critical point to round-off and tells a saddle (``s < 0``)
from a minimum, whether the space is continuous or not.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.physical_models.pre_computation import with_dofs
from scimba_jax.utils.critical_points import grid_critical_points

CENTRE = np.array([0.4, 0.55])


def _square(n_cells=3):
    side = 2 * n_cells + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    cells = np.array(
        [
            [
                (2 * r + a) * side + (2 * c + b)
                for a, b in itertools.product(range(3), repeat=2)
            ]
            for r in range(n_cells)
            for c in range(n_cells)
        ]
    )
    return UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=2, order=4), order=2
    )


def _quadratic(sign):
    """The field on a batch of points, ``(q, 2) -> (q, 1)`` (DG's projector)."""

    def f(x):
        return ((x[:, 0] - CENTRE[0]) ** 2 + sign * (x[:, 1] - CENTRE[1]) ** 2)[:, None]

    return f


@pytest.mark.parametrize("space", ["fem", "dg"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_cellwise_search_finds_the_critical_point(space, sign):
    mesh = _square()
    if space == "fem":
        variables = lagrange_space(mesh, 2, dof_map=UnstructuredLagrangeDofMap)
        positions = np.asarray(
            variables.boundary_dof_positions(np.arange(variables.dofsl.shape[0]))
        )
        dofsl = scimba.xp.asarray(
            (
                (positions[:, 0] - CENTRE[0]) ** 2
                + sign * (positions[:, 1] - CENTRE[1]) ** 2
            )[:, None]
        )
    else:
        variables = VariablesDG(basis=lagrange_basis(mesh, 2), nb_variables=1)
        dofsl = variables.projector(_quadratic(sign))
    field = with_dofs(variables, dofsl)
    crit = scimba.jit(lambda f: f.critical_points())(field)
    found = np.asarray(crit.found)
    # One cell holds the point (none of its faces does): exactly one finds it.
    assert found.sum() == 1
    assert np.max(np.abs(np.asarray(crit.x)[found] - CENTRE)) < 1e-10
    assert bool(np.asarray(crit.saddle)[found][0]) == (sign < 0)
    assert abs(float(np.asarray(crit.value)[found][0])) < 1e-10


def test_compiled_search_matches_eager():
    """``compiled=True`` gives the eager search's points, with extra seeds too."""

    def f(x):
        return ((x[0] - 0.5) ** 2 - 0.04) ** 2 + x[1] ** 2

    for seeds in ([[0.32, 0.03]],):  # no seeds: the other tests
        eager = grid_critical_points(f, (0.0, -0.4), (1.0, 0.4), 0.05, seeds=seeds)
        fast = grid_critical_points(
            f, (0.0, -0.4), (1.0, 0.4), 0.05, seeds=seeds, compiled=True
        )
        np.testing.assert_array_equal(np.asarray(fast.found), np.asarray(eager.found))
        keep = np.asarray(eager.found)
        np.testing.assert_allclose(
            np.asarray(fast.x)[keep], np.asarray(eager.x)[keep], atol=1e-12
        )


def _double_well(x, params):
    """Minima at ``x0 +- sqrt(c)``, a saddle at ``x0``: ``params = (x0, c)``."""
    x0, c = params
    return ((x[0] - x0) ** 2 - c) ** 2 + x[1] ** 2


def _inside_disc(x, radius):
    return scimba.xp.sum((x - 0.5) ** 2, axis=-1) < radius**2


def test_traced_params_share_one_program():
    """``params``: the field's data traced, one program for two fields of one
    structure (a closure per field compiled the search per field); the points
    are those of the closure."""
    import logging

    import jax

    class Count(logging.Handler):
        count = 0

        def emit(self, record):
            if record.getMessage().startswith("Compiling "):
                Count.count += 1

    logger = logging.getLogger("jax._src.interpreters.pxla")
    handler = Count()
    logger.addHandler(handler)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        found = []
        for x0 in (0.5, 0.52):
            params = (scimba.xp.asarray(x0), scimba.xp.asarray(0.04))
            before = Count.count
            crit = grid_critical_points(
                _double_well,
                (0.0, -0.4),
                (1.0, 0.4),
                0.05,
                _inside_disc,
                compiled=True,
                params=params,
                inside_params=scimba.xp.asarray(0.6),
            )
            found.append((crit, Count.count - before))

            def closure(x, x0=x0):
                return ((x[0] - x0) ** 2 - 0.04) ** 2 + x[1] ** 2

            reference = grid_critical_points(closure, (0.0, -0.4), (1.0, 0.4), 0.05)
            keep = np.asarray(crit.found)
            np.testing.assert_array_equal(keep, np.asarray(reference.found) & keep)
            assert keep.sum() == 3
            np.testing.assert_allclose(
                np.asarray(crit.x)[keep], np.asarray(reference.x)[keep], atol=1e-12
            )
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(handler)
    assert found[1][1] == 0, f"{found[1][1]} compilations for new params"


def test_extra_seeds_are_polished():
    """With one grid seed only (the saddle), a given seed finds a minimum too."""

    def f(x):
        return ((x[0] - 0.5) ** 2 - 0.04) ** 2 + x[1] ** 2

    crit = grid_critical_points(
        f, (0.0, -0.4), (1.0, 0.4), 0.05, n_seeds=1, seeds=[[0.32, 0.03]]
    )
    found = np.asarray(crit.found)
    x = np.asarray(crit.x)[found]
    assert found.sum() == 2
    assert np.min(np.linalg.norm(x - [0.3, 0.0], axis=1)) < 1e-10


def test_cellwise_search_returns_physical_points_under_a_mapping():
    """A structured mesh with a mapping: the points come back physical.

    Measured before the fix: the logical point of the box (JET's magnetic
    axis found at (0.25, 0.44) on a multi-patch mesh, the patch's unit square).
    """
    from scimba_jax.linear_approximation.meshes.mesh import Mesh
    from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

    affine = InvertibleFunction(
        lambda x: x * scimba.xp.asarray([2.0, 3.0]) + scimba.xp.asarray([1.0, -1.0]),
        lambda y: (y - scimba.xp.asarray([1.0, -1.0])) / scimba.xp.asarray([2.0, 3.0]),
    )
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[affine]),
    )
    centre = np.array([1.8, 0.65])
    variables = VariablesDG(basis=lagrange_basis(mesh, 2), nb_variables=1)
    dofsl = variables.projector(
        lambda x: ((x[:, 0] - centre[0]) ** 2 - (x[:, 1] - centre[1]) ** 2)[:, None]
    )
    crit = with_dofs(variables, dofsl).critical_points()
    found = np.asarray(crit.found)
    assert found.sum() == 1
    assert np.max(np.abs(np.asarray(crit.x)[found][0] - centre)) < 1e-8


@pytest.mark.parametrize("where", ["line", "vertex"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("cubic", [-0.2, 0.2])
def test_a_critical_point_on_a_face_is_found_once(where, sign, cubic):
    """A point exactly on a mesh line (or a vertex) of a continuous field.

    The cells around it are mirror images: their own Newtons all land inside
    (several candidates) or all outside (none), by the sign of the cubic
    term. Either way one candidate must remain. Before, the outside case lost the
    point and the extremum search took another one, silently.
    """
    centre = np.array([0.4 if where == "line" else 1.0 / 3.0, 1.0 / 3.0])
    variables = lagrange_space(_square(), 2, dof_map=UnstructuredLagrangeDofMap)
    d = (
        np.asarray(
            variables.boundary_dof_positions(np.arange(variables.dofsl.shape[0]))
        )
        - centre
    )
    values = d[:, 0] ** 2 + sign * d[:, 1] ** 2
    # a quadratic per cell does not hold this: each side gets its own slope
    values = values + cubic * np.abs(d[:, 1]) ** 3
    if where == "vertex":
        values = values + cubic * np.abs(d[:, 0]) ** 3
    field = with_dofs(variables, scimba.xp.asarray(values[:, None]))
    crit = scimba.jit(lambda f: f.critical_points())(field)
    found = np.asarray(crit.found)
    near = np.linalg.norm(np.asarray(crit.x) - centre, axis=1) < 0.05
    assert (found & near).sum() == 1
    index = np.flatnonzero(found & near)[0]
    assert np.linalg.norm(np.asarray(crit.x)[index] - centre) < 0.02
    assert bool(np.asarray(crit.saddle)[index]) == (sign < 0)
