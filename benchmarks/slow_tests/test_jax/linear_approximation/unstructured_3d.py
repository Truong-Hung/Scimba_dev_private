"""Slow runs moved from tests/test_jax/linear_approximation/test_unstructured_3d.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_unstructured_3d import (
    _cell_values,
    _l2_error,
    _mg_iterations,
    _product,
    _scheme,
    _signature,
    _turned_box,
)

import scimba
from scimba_jax.linear_approximation.basis.dof_map import (
    LagrangeDofMap,
    UnstructuredLagrangeDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy


@pytest.mark.parametrize(
    "kind, order, dof_map",
    [
        ("fe", 1, UnstructuredLagrangeDofMap),
        ("fe", 2, UnstructuredLagrangeDofMap),
        ("fe", 3, UnstructuredNodalDofMap),
        ("dg", 1, None),
        ("dg", 2, None),
    ],
)
def bench_the_turned_box_solves_like_the_structured_box(kind, order, dof_map):
    """Two code paths, one answer: equal nodal values at equal positions.

    Measured differences 4e-16 (Q1) to 5e-15 (FE Q3). Q3 is there for the
    gluing: four nodes on each face, none of them fixed by a symmetry, so a
    face read through the wrong symmetry moves them (Q1 and Q2 cannot see it).
    """
    quad_order = order + 2
    geometry = 1 if dof_map is UnstructuredNodalDofMap else order
    turned = _turned_box(2, geometry, quad_order)
    # The premise: interior faces of both axis orders and of every flip pattern.
    interior = turned.internal_faces_idx
    assert len(np.unique(turned.faces_right_perm[interior], axis=0)) == 2
    assert len(np.unique(turned.faces_right_flip[interior], axis=0)) == 4

    structured = cartesian_mesh((2, 2, 2), quad_order=quad_order)
    reference_map = LagrangeDofMap if kind == "fe" else None
    values_s = _cell_values(_scheme(kind, structured, order, reference_map))
    values_t = _cell_values(_scheme(kind, turned, order, dof_map))
    rows_s = _signature(structured, values_s, order)
    rows_t = _signature(turned, values_t, order)
    np.testing.assert_allclose(rows_t[:, :6], rows_s[:, :6], atol=1e-12)
    np.testing.assert_allclose(rows_t[:, 6], rows_s[:, 6], atol=1e-11)


@pytest.mark.parametrize(
    "kind, order, mesh_kind",
    [
        ("fe", 1, "product"),
        ("fe", 2, "turned"),
        ("dg", 1, "product"),
        ("dg", 2, "turned"),
    ],
)
def bench_the_l2_error_falls_at_order_p_plus_one(kind, order, mesh_kind):
    """Two nested levels (one split into 8): rate ``log2(e_H / e_h)``.

    Isoparametric (geometry of degree ``p``, curved). Measured rates on these
    two coarsest levels: FE Q1 1.97 (product), FE Q2 2.75 (turned), DG Q1 2.00
    (product), DG Q2 3.05 (turned); the next level gives 1.99, 2.95, 2.01,
    3.05. The bar ``p + 0.5`` leaves 0.25 at least; a wrong gluing or face
    pairing stalls the error instead (rate near 0).
    """
    quad_order = order + 2
    coarse = (
        _product(order, quad_order)
        if mesh_kind == "product"
        else _turned_box(2, order, quad_order, warp=0.1, seed=2)
    )
    levels = unstructured_mesh_hierarchy(coarse, 2).levels
    errors = [
        _l2_error(mesh, _cell_values(_scheme(kind, mesh, order)), order)
        for mesh in levels
    ]
    rate = np.log2(errors[0] / errors[1])
    assert rate > order + 0.5, f"errors {errors}, rate {rate:.2f}"


def bench_points_are_located_in_curved_hexahedra():
    """``locate`` on a warped, turned box: every point found, exact preimage.

    The ``rings`` search: on twisted hexahedra the corner planes misrank more
    often than on quads, and ``greedy`` reports a few points it could not
    repair (``ok=False``, see meshes/NOTES.md); ``rings`` found all of them.
    """
    mesh = _turned_box(3, 2, quad_order=3, warp=0.1, seed=1)
    points = scimba.xp.asarray(
        np.random.default_rng(0).uniform(0.02, 0.98, size=(100, 3))
    )
    cells, x_hat, ok = mesh.locate(points, strategy="rings")
    assert bool(np.all(np.asarray(ok)))
    back = scimba.vmap(lambda c, y: mesh._unit_hypercube_to_cell(c, y[None])[0])(
        cells, x_hat
    )
    assert float(scimba.xp.max(scimba.xp.abs(back - points))) < 1e-12


def bench_the_v_cycle_count_does_not_grow_with_the_levels_dg():
    two, _ = _mg_iterations("dg", 1, 2)
    three, plain = _mg_iterations("dg", 1, 3)
    assert three <= two + 3, f"MG iterations {two} -> {three}"
    assert three <= 13
    assert three < plain / 2, f"MG {three}, plain CG {plain}"
