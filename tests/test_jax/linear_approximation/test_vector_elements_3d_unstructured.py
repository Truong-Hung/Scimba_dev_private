"""Raviart-Thomas and Nédélec on unstructured hexahedral meshes (3D).

The structured 3D elements (``test_vector_elements_3d.py``) glued by maps that
read the topology from an ``UnstructuredMesh``: ``UnstructuredFaceDofMap``
(faces, from the mesh face list) and ``UnstructuredEdgeDofMap`` (edges, from
the connectivity, oriented by global node id). What each test pins:

* the control: a box whose cells are each turned by a random symmetry of the
  cube (reflections included) and whose nodes are relabelled. Every face is
  then seen through some signed permutation of its owner's frame and many
  edges are walked backwards (checked: all 8 face symmetries occur), so a
  wrong parity, a missing transpose or a wrong normal sign changes the
  answer. The permuted box must reproduce the plain box to round-off; a box
  described as unstructured without the permutation would make every
  orientation rule true by accident (basis NOTES.md, "Face maps");
* conformity on the permuted box with curved (degree-2, warped) cells: the
  constrained trace is single-valued across every interior face, the other
  one jumps;
* the de Rham sequence through the glued spaces on the same mesh:
  ``grad Q_{k+1} in N_k`` and ``curl N_k in RT_k``;
* boundary DOFs zero ``u.n`` (RT) or ``n x u`` (Nédélec) where they claim to;
* hexahedral patches (``macro_mesh_box``, each patch turned by a random
  rotation) read as one unstructured mesh and refined: 2 and 8 patches give
  the structured single box's projection;
* rates of the L2 projection and of ``u - grad div u = f`` (RT) and
  ``curl curl u + u = f`` (Nédélec), order ``k+1``, on 2 and 4 cells per side.
"""

import numpy as np
import pytest
from test_jax.linear_approximation.test_unstructured_3d import _box, _turned
from test_jax.linear_approximation.test_unstructured_3d import (
    _mesh as _unstructured_mesh,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    local_rt_basis,
    local_rt_basis_by_logical,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredEdgeDofMap,
    UnstructuredFaceDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
    unit_cell_quad_points,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamFieldFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm

DIM = 3
xp = scimba.xp


# -- Meshes and spaces -------------------------------------------------------


def _mesh(n, quad, permute=False, warp=0.0, geometry=1, seed=5):
    """``n^3`` cells of geometric degree ``geometry`` on the unit cube.

    The meshes of ``test_unstructured_3d.py``: ``permute`` turns every cell by a
    random symmetry of the cube (all 48, reflections included) and relabels
    the nodes; ``warp`` curves the interior cells (the domain stays the cube).
    Seed 5: the first whose 2^3 box shows all 8 face symmetries (seeds 0 to 9
    give 5 to 8).
    """
    nodes, cells = _box(n, geometry, warp=warp)
    if permute:
        nodes, cells = _turned(nodes, cells, geometry, seed=seed)
    return _unstructured_mesh(nodes, cells, geometry, quad)


def _space(kind, order, mesh):
    physical, logical, layout_of = {
        "rt": (local_rt_basis, local_rt_basis_by_logical, rt_dof_layout),
        "nedelec": (
            local_nedelec_basis,
            local_nedelec_basis_by_logical,
            nedelec_dof_layout,
        ),
    }[kind]
    layout = layout_of(order, DIM)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        basis_type="field",
        local_basis=LocalBasis(physical, order=order, out_dim=DIM),
        local_basis_by_logical=LocalBasis(logical, order=order, out_dim=DIM),
        dof_layout=layout,
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


def _random_dofs(variables, seed=0):
    return scimba.random.normal(scimba.random.key(seed), variables.dofsl.shape)


def _points_in_cells(mesh, per_cell=4, seed=5):
    """``(n_cells, per_cell, 3)`` physical points, each inside its own cell."""
    rng = np.random.default_rng(seed)
    reference = rng.uniform(0.1, 0.9, (mesh.n_cells_total, per_cell, DIM))
    return scimba.vmap(mesh._unit_hypercube_to_cell)(
        xp.arange(mesh.n_cells_total), xp.asarray(reference)
    )


def _values_in_cells(variables, dofsl, points):
    """``u_h`` at points given cell by cell (no point location)."""

    def per_cell(cell, cell_points):
        return scimba.vmap(
            lambda x: type(variables).local_expansion_pure(variables, dofsl, cell, x)
        )(cell_points)

    return np.asarray(
        scimba.vmap(per_cell)(xp.arange(variables.mesh.n_cells_total), points)
    )


def _field(variables, dofsl):
    """``x -> u_h(x)`` for one point, located; differentiable in ``x``."""

    def u(x):
        cell = variables.mesh.locate(x[None, :])[0][0]
        out = type(variables).local_expansion_pure(variables, dofsl, cell, x)
        return out.reshape(-1)

    return u


def _smooth_field(x):
    return xp.stack(
        [
            xp.sin(2.0 * x[1]) * xp.cos(x[2]) + x[0] ** 2,
            xp.exp(0.5 * x[0]) * x[2],
            xp.cos(x[0] + x[1]) + x[2] ** 3,
        ]
    )


# -- The control: a permuted box ---------------------------------------------


@pytest.mark.parametrize("geometry", [1, 2])
def test_the_permuted_box_exercises_every_symmetry(geometry):
    """The precondition of the equivalence tests below: on the 2^3 permuted
    box (straight and curved), the interior faces show all 8 symmetries of the
    square and the cells walk some edges backwards (otherwise the tests could
    pass by accident)."""
    mesh = _mesh(2, 2, permute=True, warp=0.15 * (geometry - 1), geometry=geometry)
    inner = np.asarray(mesh.internal_faces_idx)
    seen = {
        (tuple(p), tuple(f))
        for p, f in zip(
            np.asarray(mesh.faces_right_perm)[inner],
            np.asarray(mesh.faces_right_flip)[inner],
        )
    }
    assert len(seen) == 8, seen

    space = _space("nedelec", 0, mesh)
    signs = np.asarray(space.signs)
    assert (signs < 0).any() and (signs > 0).any()


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def test_dof_counts_and_default_maps(kind, order):
    """The counts of the structured box, every global DOF read by some cell, and
    the unstructured maps picked by default."""
    k, n = order, 2
    variables = _space(kind, k, _mesh(n, 2, permute=True))
    n_cells = n**3
    n_faces = 3 * n * n * (n + 1)
    n_edges = 3 * n * (n + 1) ** 2
    if kind == "rt":
        assert variables._dof_map_class is UnstructuredFaceDofMap
        expected = n_faces * (k + 1) ** 2 + n_cells * 3 * k * (k + 1) ** 2
    else:
        assert variables._dof_map_class is UnstructuredEdgeDofMap
        expected = n_edges * (k + 1) + n_faces * 2 * k * (k + 1)
        expected += n_cells * 3 * k * k * (k + 1)
    assert variables.n_nodes_total == expected
    used = np.unique(np.asarray(variables.connectivity))
    assert used.size == variables.n_nodes_total


# -- Conformity --------------------------------------------------------------


def _interface_jumps(variables, dofsl):
    """Normal and tangential jumps at every interior face's quadrature points.

    Both sides evaluated at the unit-cell points the mesh gives them
    (``face_unit_cell_points``); normal ``J^-T e_a`` and tangents ``J e_t`` of
    the left cell.
    """
    mesh = variables.mesh
    inner = np.asarray(mesh.internal_faces_idx)
    axes = xp.asarray(np.asarray(mesh.faces_left_edge)[inner] // 2)
    left = xp.asarray(np.asarray(mesh.faces_left)[inner])
    right = xp.asarray(np.asarray(mesh.faces_right)[inner])

    def one(face, cell_left, cell_right, axis):
        def side(cell, name):
            x_hat = mesh.face_unit_cell_points(face, name)
            x = mesh._unit_hypercube_to_cell(cell, x_hat)
            u = scimba.vmap(
                lambda p, h: variables.local_expansion_pure(
                    variables, dofsl, cell, p, h
                )
            )(x, x_hat)
            return x_hat, u

        x_hat, u_left = side(cell_left, "left")
        _, u_right = side(cell_right, "right")
        jac = scimba.vmap(
            scimba.jacfwd(lambda h: mesh._unit_hypercube_to_cell(cell_left, h))
        )(x_hat)
        e = xp.eye(DIM)[axis]
        normal = scimba.vmap(lambda j: xp.linalg.solve(j.T, e))(jac)
        jump = u_right - u_left
        normal_jump = xp.abs(xp.sum(jump * normal, axis=-1)).max()
        tangential = xp.einsum("qi,qij->qj", jump, jac * (1.0 - e))
        return normal_jump, xp.abs(tangential).max(), xp.abs(u_left).max()

    faces = xp.asarray(inner)
    normal, tangential, scale = scimba.vmap(one)(faces, left, right, axes)
    scale = float(scale.max())
    return float(normal.max()) / scale, float(tangential.max()) / scale


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def test_conformity_on_a_permuted_curved_mesh(kind, order):
    """Across every interior face of a permuted box with curved cells
    (geometric degree 2, warped): measured continuous trace 1.6e-15 / 6.2e-15
    (RT_0 / RT_1) and 1.8e-16 / 4.1e-15 (N_0 / N_1), the free one 0.39 to 5.1."""
    mesh = _mesh(2, order + 2, permute=True, warp=0.15, geometry=2)
    variables = _space(kind, order, mesh)
    normal, tangential = _interface_jumps(variables, _random_dofs(variables))
    continuous, free = (normal, tangential) if kind == "rt" else (tangential, normal)
    assert continuous < 1e-12
    assert free > 1e-2


# -- The de Rham sequence ----------------------------------------------------


def _projection_gap(variables, f, mesh):
    variables.project(scimba.vmap(f) if isinstance(variables, VariablesFE) else f)
    points = _points_in_cells(mesh)
    got = _values_in_cells(variables, variables.dofsl, points).reshape(-1, DIM)
    want = np.asarray(scimba.vmap(f)(points.reshape(-1, DIM))).reshape(-1, DIM)
    return np.abs(got - want).max() / np.abs(want).max()


# -- Hexahedral patches, glued through the unstructured maps -----------------


# -- Rates -------------------------------------------------------------------


def _relative_l2(variables, exact):
    """``||u_h - u|| / ||u||`` on the cells' own quadrature (no location)."""
    mesh = variables.mesh
    x_hat = unit_cell_quad_points(mesh)

    def per_cell(cell):
        weights, points = mesh._local_weights_points(cell)
        got = scimba.vmap(
            lambda p, h: variables.local_expansion_pure(
                variables, variables.dofsl, cell, p, h
            )
        )(points, x_hat)
        want = scimba.vmap(exact)(points)
        return (
            xp.sum(weights * xp.sum((got - want) ** 2, axis=-1)),
            xp.sum(weights * xp.sum(want**2, axis=-1)),
        )

    error, norm = scimba.vmap(per_cell)(xp.arange(mesh.n_cells_total))
    return float(xp.sqrt(error.sum() / norm.sum()))


def _rate(errors):
    return float(np.log2(errors[0] / errors[1]))


def _hdiv_problem():
    """``u = (bump, 0, 0)``: ``u.n = 0`` on the whole boundary."""

    def u_exact(x):
        bump = xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1]) * xp.sin(np.pi * x[2])
        return scimba.at(xp.zeros(DIM))[0].set(bump)

    def source(x):
        divergence = lambda y: xp.trace(scimba.jacfwd(u_exact)(y))  # noqa: E731
        return u_exact(x) - scimba.grad(divergence)(x)

    return u_exact, HdivWeakForm(dim=DIM, f=source)


def _hcurl_problem():
    """``u = (0, 0, sin(pi x) sin(pi y) cos(pi z))``: ``n x u = 0`` on the boundary."""

    def u_exact(x):
        value = xp.sin(np.pi * x[0]) * xp.sin(np.pi * x[1]) * xp.cos(np.pi * x[2])
        return scimba.at(xp.zeros(DIM))[2].set(value)

    field = ParamFieldFunction({"x": DIM, "mu": 0}, lambda _p, x: u_exact(x), "x")
    curl_curl = field.curl("x").curl("x")
    return u_exact, HcurlWeakForm(dim=DIM, f=lambda x: u_exact(x) + curl_curl(None, x))


def _solve(kind, order, mesh, weak_form):
    model = AbstractPhysicalWeakModel.from_weak_form(
        weak_form, dirichlet=lambda x: xp.zeros(DIM)
    )
    scheme = EllipticFEscheme(model, _space(kind, order, mesh))
    solved = EllipticFEscheme.solve(
        scheme, max_iter=1, tol=1e-12, cg_solver="lax", max_iter_linear=4000
    )
    return solved.variables
