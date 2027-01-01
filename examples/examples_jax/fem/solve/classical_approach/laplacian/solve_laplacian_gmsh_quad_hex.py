"""-Delta u = f on quadrilateral and hexahedral meshes read from Gmsh files.

Two meshes are written as ``.msh`` files by the Gmsh builders of
``meshes/gmsh_shapes.py`` and read back by ``UnstructuredMesh.from_gmsh``,
which is how a mesh made elsewhere (a ``.geo`` script, the Gmsh GUI) enters
scimba:

- a 2D annulus of recombined, curved (Q2) quadrilaterals, physical curves
  ``"outer"`` and ``"inner"``;
- a 3D cylinder of hexahedra, recombined quadrilaterals extruded in layers,
  physical surfaces ``"side"``, ``"bottom"`` and ``"top"``.

The physical groups become named boundary sides, so a boundary condition is
registered under the group's name. The annulus takes Dirichlet data on both
circles; the cylinder takes Dirichlet data on its side and the natural
condition on its ends (the exact solution has ``du/dz = 0`` there). Each mesh
is then split twice (``unstructured_mesh_hierarchy``, the names follow) and the
L2 error falls at order ``p + 1``.

Run (needs the optional ``gmsh`` package, extra ``mesh``)::

    python examples/examples_jax/fem/solve/classical_approach/laplacian/solve_laplacian_gmsh_quad_hex.py

or, on your own quadrilateral or hexahedral ``.msh`` (``-Delta u = 1``,
``u = 0`` on the whole boundary; the side names are printed)::

    python .../solve_laplacian_gmsh_quad_hex.py my_mesh.msh
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mesh_hierarchy import unstructured_mesh_hierarchy
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet


def solve(mesh, order, source, dirichlet):
    """Lagrange Q``order`` on ``mesh``; ``dirichlet`` maps side names to data."""
    model = AbstractPhysicalWeakModel(dim=mesh.dim)
    model.add_weak_form("main", LaplacianWeakForm(dim=mesh.dim, f=source))
    for side, data in dirichlet.items():
        model.add_boundary_condition(side, Dirichlet(data))
    variables = lagrange_space(mesh, order, dof_map=UnstructuredLagrangeDofMap)
    scheme = EllipticFEscheme(model, variables)
    return EllipticFEscheme.solve(scheme, max_iter=1)


def l2_error(scheme, exact):
    """``||u_h - u||_L2`` with the mesh's quadrature."""
    weights, points = scheme.variables.mesh.evaluate_mesh_weights_points()
    flat = points.reshape(-1, points.shape[-1])
    values = scheme.variables.evaluate(flat)[:, 0].reshape(weights.shape)
    return float(scimba.xp.sqrt(scimba.xp.sum(weights * (values - exact(points)) ** 2)))


def study(name, path, order, exact, source, dirichlet):
    """Read the file, solve on it and on two splits, print the errors."""
    start = time.perf_counter()
    mesh = UnstructuredMesh.from_gmsh(
        path, UnitSquareTensorized(dim=3 if "cylinder" in name else 2, order=order + 2)
    )
    print(
        f"\n{name}: {mesh.n_cells_total} cells of degree {mesh.order}, read in "
        f"{time.perf_counter() - start:.2f} s; sides "
        f"{ {k: len(v) for k, v in mesh.boundary_groups.items()} }"
    )
    print(f"{'cells':>8}{'DOFs':>9}{'L2 error':>12}{'rate':>7}{'time [s]':>10}")
    previous = None
    for level in unstructured_mesh_hierarchy(mesh, 3).levels:
        start = time.perf_counter()
        scheme = solve(level, order, source, dirichlet)
        error = l2_error(scheme, exact)
        rate = "" if previous is None else f"{np.log2(previous / error):7.2f}"
        previous = error
        print(
            f"{level.n_cells_total:>8}{scheme.variables.n_nodes_total:>9}"
            f"{error:>12.3e}{rate:>7}{time.perf_counter() - start:>10.2f}"
        )


def own_mesh(path):
    """``-Delta u = 1``, ``u = 0`` on the whole boundary of a user's mesh."""
    from scimba_jax.linear_approximation.meshes.gmsh_io import read_gmsh

    gmsh_mesh = read_gmsh(path)
    print(gmsh_mesh)
    mesh = gmsh_mesh.unstructured_mesh(
        UnitSquareTensorized(dim=gmsh_mesh.dim, order=gmsh_mesh.order + 2)
    )
    scheme = solve(
        mesh,
        gmsh_mesh.order,
        lambda x: scimba.xp.ones((1,)),
        {"boundary": lambda x: scimba.xp.zeros(1)},
    )
    print(f"max u = {float(scimba.xp.max(scheme.variables.dofsl)):.6f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        own_mesh(sys.argv[1])
        sys.exit()

    from scimba_jax.linear_approximation.meshes.gmsh_shapes import (
        gmsh_hex_cylinder,
        gmsh_quad_disk,
    )

    def u_annulus(x):
        return scimba.xp.sin(1.3 * x[..., 0]) * scimba.xp.exp(0.7 * x[..., 1])

    def u_cylinder(x):
        return (
            scimba.xp.sin(x[..., 0])
            * scimba.xp.exp(0.5 * x[..., 1])
            * scimba.xp.cos(scimba.xp.pi * x[..., 2])
        )

    with tempfile.TemporaryDirectory() as folder:
        annulus = Path(folder) / "annulus_q2.msh"
        cylinder = Path(folder) / "cylinder_q2.msh"
        gmsh_quad_disk(radius=1.0, hole=0.4, mesh_size=0.3, order=2, path=annulus)
        gmsh_hex_cylinder(mesh_size=0.5, height=1.0, n_layers=2, order=2, path=cylinder)

        def data(exact):
            return lambda x: exact(x).reshape(1)

        study(
            "annulus (Q2 quads, Dirichlet on 'outer' and 'inner')",
            annulus,
            2,
            u_annulus,
            lambda x: (1.2 * u_annulus(x)).reshape(1),
            {"outer": data(u_annulus), "inner": data(u_annulus)},
        )
        study(
            "cylinder (Q2 hexahedra, Dirichlet on 'side', natural on the ends)",
            cylinder,
            2,
            u_cylinder,
            lambda x: ((0.75 + scimba.xp.pi**2) * u_cylinder(x)).reshape(1),
            {"side": data(u_cylinder)},
        )
    print("\nRates near 3 = order p + 1 for isoparametric Q2.")
