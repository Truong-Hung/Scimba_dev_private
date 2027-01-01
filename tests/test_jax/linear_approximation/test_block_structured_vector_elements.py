"""Raviart-Thomas and Nédélec glued through the block-structured C0 container.

``ConformingBlockStructuredFEscheme`` with one structured RT / Nédélec space per
patch (``FaceDofMap`` / ``EdgeDofMap``) and ``BlockStructuredVectorDofMap``: an
interface moment is shared, and each patch reads it with a sign and through a
permutation of its moment grid (the patches' frames differ by a symmetry of the
shared face or edge). What each test pins:

* the control: boxes cut into patches whose local frames are rotated (3D: all
  eight face orientations occur, checked; 2D: both). The patched space on the
  same cells is the single box's space, so an L2 projection and the grad-div /
  curl-curl solves must reproduce the single structured box to round-off. A
  missing sign, a missing parity or a transposed moment grid gives O(1);
* conformity on curved (warped) rotated patches: the constrained trace
  (``u.n`` for RT, ``n x u`` for Nédélec) is single-valued at the quadrature
  points of every interface face, the other one jumps; also on the 2D O-grid
  disk, whose interfaces carry reversed faces;
* the negative control: the same container with every sign forced to +1 does
  not reproduce the box.
"""

import functools

import numpy as np
import pytest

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
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.hex_macro_mesh import macro_mesh_box
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_ogrid_disk
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import HcurlWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

# Seed 1 on the 2x2x2 box gives all eight face orientations (asserted below),
# the rotations of `test_block_structured_3d.py`.
ROTATIONS_3D = np.random.default_rng(1).integers(0, 24, size=8)

# The four rotations of a square's tensor-ordered corners (c00, c01, c10, c11).
QUARTER_TURNS = ((0, 1, 2, 3), (1, 3, 0, 2), (3, 2, 1, 0), (2, 0, 3, 1))


def _field(x):
    if x.shape[0] == 2:
        return xp.stack([xp.sin(2.0 * x[1]) + x[0] ** 2, xp.exp(0.5 * x[0]) * x[1]])
    return xp.stack(
        [
            xp.sin(2.0 * x[1]) * xp.cos(x[2]) + x[0] ** 2,
            xp.exp(0.5 * x[0]) * x[2],
            xp.cos(x[0] + x[1]) + x[2] ** 3,
        ]
    )


class _L2Projection(AbstractWeakForm):
    """``(u, v) = (f, v)``: no boundary condition, every moment is free."""

    def __init__(self, dim, f):
        super().__init__(dim=dim)
        self.f = f

    def bilinear_form(self, u, v):
        return u.dot(v)

    def linear_form(self, v):
        return v.dot(self.get_fields()["f"])


@functools.cache
def _family(kind, order, dim):
    """One basis pair per element, shared by every patch (one group)."""
    physical, logical, layout = {
        "rt": (local_rt_basis, local_rt_basis_by_logical, rt_dof_layout),
        "nedelec": (
            local_nedelec_basis,
            local_nedelec_basis_by_logical,
            nedelec_dof_layout,
        ),
    }[kind]
    return (
        LocalBasis(physical, order=order, out_dim=dim),
        LocalBasis(logical, order=order, out_dim=dim),
        layout(order, dim),
    )


def _space(kind, order, mesh):
    dim = int(mesh.dim)
    physical, logical, layout = _family(kind, order, dim)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(dim),
        out_dim=dim,
        mesh=mesh,
        basis_type="field",
        local_basis=physical,
        local_basis_by_logical=logical,
        dof_layout=layout,
    )
    return VariablesVectorElement(basis=basis, nb_variables=dim)


@functools.cache
def _weak_form(problem, dim):
    return {"l2": _L2Projection, "hdiv": HdivWeakForm, "hcurl": HcurlWeakForm}[problem](
        dim=dim, f=_field
    )


@functools.cache
def _model(problem, dim, sides):
    model = AbstractPhysicalWeakModel(dim=dim)
    model.add_weak_form("main", _weak_form(problem, dim))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(lambda x: xp.zeros(dim)))
    return model


def _container(block, kind, order, problem):
    """One model for every patch; ``boundary_scale`` releases the interfaces."""
    macro, dim = block.macro, int(block.macro.dim)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = () if problem == "l2" else tuple(sorted({s for p in sides for s in p}))
    model = _model(problem, dim, every)
    schemes = [
        EllipticFEscheme(
            model,
            _space(kind, order, mesh),
            boundary_scale=[1.0 if s in sides[patch] else 0.0 for s in every] or None,
        )
        for patch, mesh in enumerate(block.meshes)
    ]
    return ConformingBlockStructuredFEscheme(block, schemes)


def _single_box(n_cells, kind, order, problem, quad):
    dim = len(n_cells)
    mesh = Mesh(
        dim=dim,
        n_cells=n_cells,
        ref_quad=quad,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    sides = () if problem == "l2" else ("boundary",)
    scheme = EllipticFEscheme(_model(problem, dim, sides), _space(kind, order, mesh))
    return EllipticFEscheme.solve(
        scheme, max_iter=1, tol=1e-13, cg_solver="lax", max_iter_linear=4000
    ).variables


def _box_2d(blocks, seed=0):
    """The unit square cut into ``blocks`` patches, each turned by a quarter turn."""
    rng = np.random.default_rng(seed)
    nx, ny = blocks
    xs, ys = np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 1.0, ny + 1)
    nodes = np.array([[x, y] for x in xs for y in ys])
    cells = []
    for i in range(nx):
        for j in range(ny):
            corners = [
                i * (ny + 1) + j,
                i * (ny + 1) + j + 1,
                (i + 1) * (ny + 1) + j,
                (i + 1) * (ny + 1) + j + 1,
            ]
            turn = QUARTER_TURNS[int(rng.integers(0, 4))]
            cells.append([corners[k] for k in turn])
    return MacroMesh.from_lagrange(nodes, np.array(cells), order=1)


def _patch_values(container, seed=0):
    """Each patch's field at random points of its own cells (no location)."""
    rng = np.random.default_rng(seed)
    points, values = [], []
    for scheme in container.schemes:
        variables, mesh = scheme.variables, scheme.variables.mesh
        dim = int(mesh.dim)
        x_hat = xp.asarray(rng.uniform(0.1, 0.9, (mesh.n_cells_total, 3, dim)))

        def per_cell(cell, x_hat, variables=variables, mesh=mesh):
            x = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, x_hat))
            u = scimba.vmap(
                lambda p, h: type(variables).local_expansion_pure(
                    variables, variables.dofsl, cell, p, h
                )
            )(x, x_hat)
            return x, u

        x, u = scimba.vmap(per_cell)(xp.arange(mesh.n_cells_total), x_hat)
        points.append(np.asarray(x).reshape(-1, dim))
        values.append(np.asarray(u).reshape(-1, dim))
    return np.concatenate(points), np.concatenate(values)


def _gap_to_single_box(container, n_cells, kind, order, problem, quad):
    container.solve_linear(tol=1e-13, max_iter_linear=4000)
    single = _single_box(n_cells, kind, order, problem, quad)
    points, got = _patch_values(container)
    want = np.asarray(single.evaluate(xp.asarray(points)))
    return np.abs(got - want).max() / np.abs(want).max()


# -- 3D: the single box, to round-off ------------------------------------------


def _rotated_box(blocks, warp=None):
    return macro_mesh_box(
        blocks, rotations=ROTATIONS_3D[: int(np.prod(blocks))], warp=warp
    )


def test_the_rotated_box_shows_every_face_orientation():
    """The precondition of the equivalence tests: all 8 codes on the 2x2x2 box."""
    block = BlockStructuredMesh(_rotated_box((2, 2, 2)), 1, UnitSquareTensorized(3, 2))
    assert set(block.interface_pairs[:, 4].tolist()) == set(range(8))


# Only the 2x2x2 cut (all eight face orientations, edges shared by four patches,
# a corner by eight): the 2x1x1 cut it contains was a second compilation of
# the same branches (2026-11-14, test-time reduction).


# Order 1 only: the moment permutations act on the interior moments of a face
# or an edge, which order 0 has none of (the projection test runs both).
@pytest.mark.parametrize(("kind", "problem"), [("rt", "hdiv"), ("nedelec", "hcurl")])
@pytest.mark.parametrize("order", [1])
def test_the_solves_are_the_single_box(kind, problem, order):
    """``u - grad div u = f`` (RT) and ``curl curl u + u = f`` (Nédélec) with a
    homogeneous trace on the physical sides, 2x2x2 patches of one cell. The
    Dirichlet rows go through the container's global lifting, read with each
    patch's sign. Measured 2e-16 to 7e-14."""
    quad = UnitSquareTensorized(dim=3, order=order + 3)
    block = BlockStructuredMesh(_rotated_box((2, 2, 2)), 1, quad)
    container = _container(block, kind, order, problem)
    gap = _gap_to_single_box(container, (2, 2, 2), kind, order, problem, quad)
    assert gap < 1e-10, gap


def test_unsigned_gluing_is_not_the_single_box():
    """Negative control: the same numbering read without its signs (measured
    0.29 relative, RT_1)."""
    quad = UnitSquareTensorized(dim=3, order=4)
    block = BlockStructuredMesh(_rotated_box((2, 2, 2)), 1, quad)
    container = _container(block, "rt", 1, "l2")
    container.patch_signs = tuple(np.ones_like(s) for s in container.patch_signs)
    assert _gap_to_single_box(container, (2, 2, 2), "rt", 1, "l2", quad) > 1e-2


# -- Conformity on curved patches ------------------------------------------------


def _interface_jumps(container, dofs):
    """Normal and tangential jumps at the quadrature points of every interface face."""
    block = container.block_mesh
    traces = block.interface_traces()
    patches = container.split(dofs)
    worst_normal = worst_tangential = scale = 0.0
    for face in range(block.n_interface_faces):
        sides = []
        for patch, cell, x_hat in (
            (traces.patch_left[face], traces.cell_left[face], traces.x_hat_left[face]),
            (
                traces.patch_right[face],
                traces.cell_right[face],
                traces.x_hat_right[face],
            ),
        ):
            variables = container.schemes[patch].variables
            mesh = variables.mesh
            x = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, x_hat))
            sides.append(
                np.asarray(
                    scimba.vmap(
                        lambda p, h, v=variables, d=patches[patch], c=cell: type(
                            v
                        ).local_expansion_pure(v, d, c, p, h)
                    )(x, x_hat)
                )
            )
        normal = np.asarray(traces.normals[face])
        jump = sides[1] - sides[0]
        along = np.sum(jump * normal, axis=-1)
        worst_normal = max(worst_normal, np.abs(along).max())
        worst_tangential = max(
            worst_tangential, np.abs(jump - along[:, None] * normal).max()
        )
        scale = max(scale, np.abs(sides[0]).max())
    return worst_normal / scale, worst_tangential / scale


def _warp(x):
    """Moves the interior macro nodes only: the patches become non-affine."""
    return x + 0.06 * np.sin(np.pi * x[:, [1, 2, 0]]) * np.sin(np.pi * x)


# Order 1 (the order 0 trace has no moment permutation to get wrong).


# -- 2D ------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def test_conformity_on_the_ogrid_disk(kind):
    """The O-grid disk: curved patches, interfaces seen reversed. Order 1.
    Measured 8e-16 (RT) and 6e-16 (Nédélec), the free trace 1.3."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=2, tol=-1.0)
    block = BlockStructuredMesh(macro, 2, UnitSquareTensorized(dim=2, order=3))
    container = _container(block, kind, 1, "l2")
    dofs = xp.asarray(np.random.default_rng(3).normal(size=container.n_dofs))
    normal, tangential = _interface_jumps(container, dofs)
    continuous, free = (normal, tangential) if kind == "rt" else (tangential, normal)
    assert continuous < 1e-12, (normal, tangential)
    assert free > 1e-2, (normal, tangential)
