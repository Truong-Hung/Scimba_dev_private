"""Builders of the transfer tests (linear_approximation, family ``transfers``)."""

import itertools

import numpy as np

from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_bspline_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from tests.test_jax.helpers.linear_approximation import identity_mapping


def box_mesh(n_cells, quad_order):
    """An identity-mapped Cartesian mesh of the unit box (``dim = len(n_cells)``)."""
    dim = len(n_cells)
    return Mesh(
        dim=dim,
        n_cells=tuple(n_cells),
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=identity_mapping(),
    )


def lagrange_box(n_cells, order):
    """A Q{order} Lagrange space on :func:`box_mesh`."""
    return lagrange_space(box_mesh(n_cells, order + 2), order, by_logical=False)


def spline_box(n_cells, order, regularity):
    """A 2D tensor B-spline space of degree ``order`` and continuity ``regularity``."""
    mesh = box_mesh(n_cells, order + 2)
    basis = AnalyticBasis(
        nb_basis=(order + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m, k=order, r=regularity: local_bspline_basis(
            y, i, m, order=k, regularity=r, out_dim=1
        ),
        spline_regularity=regularity,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


def macro_grid(nx, ny, skew=0.15):
    """A skewed quad mesh: not a tensor grid, so tensor shortcuts cannot hide."""
    points, index = [], {}
    for i, j in itertools.product(range(nx + 1), range(ny + 1)):
        x = i / nx + skew * (i / nx) * (1 - i / nx) * (j / ny)
        y = j / ny - skew * (j / ny) * (1 - j / ny) * (i / nx)
        index[(i, j)] = len(points)
        points.append([x, y])
    cells = [
        [index[(i, j)], index[(i, j + 1)], index[(i + 1, j)], index[(i + 1, j + 1)]]
        for i, j in itertools.product(range(nx), range(ny))
    ]
    return MacroMesh.from_lagrange(np.array(points), np.array(cells), order=1)


def unstructured_lagrange(macro, order):
    """A Lagrange space on the unstructured mesh of ``macro`` (logical basis)."""
    mesh = UnstructuredMesh.from_macro_mesh(
        macro, ref_quad=UnitSquareTensorized(dim=2, order=order + 2)
    )
    return lagrange_space(mesh, order, dof_map=UnstructuredNodalDofMap)


def two_patch_macro():
    """The unit square cut in two along x."""
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    return MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)


def spline_laplace_scheme(n_cells, order=2, regularity=1):
    """The Dirichlet Laplacian (source 1) on :func:`spline_box`."""
    import scimba
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        LaplacianWeakForm(dim=2, f=lambda x, mu=None: scimba.xp.ones_like(x[..., 0:1])),
    )
    for side in ("south", "north", "west", "east"):
        model.add_boundary_condition(
            side, Dirichlet(lambda x, mu=None: scimba.xp.zeros_like(x[..., 0:1]))
        )
    n_cells = (n_cells,) * 2 if np.isscalar(n_cells) else tuple(n_cells)
    return EllipticFEscheme(model, spline_box(n_cells, order, regularity))


def contraction(apply_once, matvec, b, n_steps=5):
    """Average residual reduction per application of ``apply_once`` (jitted here).

    ⚠ A V-cycle is a few dozen eager JAX ops: its cost is dispatch, so it is
    jitted once here. ``matvec`` must come ALREADY jitted (``Level.matvec``
    rebuilds its closure on every access: jitting it per call recompiles).
    """
    import scimba

    apply_once = scimba.jit(apply_once)
    u = scimba.xp.zeros_like(b)
    norms = [float(scimba.xp.linalg.norm(b - matvec(u)))]
    for _ in range(n_steps):
        u = apply_once(u)
        norms.append(float(scimba.xp.linalg.norm(b - matvec(u))))
    return (norms[-1] / norms[0]) ** (1.0 / n_steps), norms
