# ruff: noqa: F821
"""Convergence studies moved from tests/test_jax/linear_approximation/test_gmsh_io.py (rates under refinement)."""

import pytest
import test_jax.linear_approximation.test_gmsh_io as _src

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


@needs_gmsh
@pytest.mark.parametrize(
    "shape, kind, order",
    # Order 1 only: the order 2 rates (3.04 / 3.15 disk, 2.95 / 2.83 cylinder)
    # are what ``fem_convergence`` (Lagrange) and ``dg_convergence`` record
    # (2026-11-14, test-time reduction); the Gmsh path itself is the same.
    [(s, k, 1) for s in ("disk", "cylinder") for k in ("fe", "dg")],
)
def bench_the_laplacian_converges_at_order_p_plus_one(shape, kind, order):
    """A Gmsh mesh and its split (``unstructured_mesh_hierarchy``): the rate.

    Dirichlet on a named side, read from the physical group and carried to
    the fine level. Disk: recombined quads, h = 0.6 (12 cells). Cylinder:
    extruded recombined quads, h = 0.6, 2 layers (24 hexahedra). Measured
    rates, FE Q1/Q2 then DG Q1/Q2: disk 1.99, 3.04, 1.92, 3.15; cylinder
    1.94, 2.95, 2.03, 2.83. The bar ``p + 0.5`` sits below all of them; a
    wrong gluing or side stalls the error (rate near 0).
    """
    if shape == "disk":
        gmsh_mesh = gmsh_shapes.gmsh_quad_disk(mesh_size=0.6, order=order)
    else:
        gmsh_mesh = gmsh_shapes.gmsh_hex_cylinder(
            mesh_size=0.6, height=_H, n_layers=2, order=order
        )
    coarse = gmsh_mesh.unstructured_mesh(_quad(gmsh_mesh.dim, order + 2))
    errors = [
        _l2_error(kind, mesh, order)
        for mesh in unstructured_mesh_hierarchy(coarse, 2).levels
    ]
    rate = math.log2(errors[0] / errors[1])
    assert rate > order + 0.5, f"errors {errors}, rate {rate:.2f}"
