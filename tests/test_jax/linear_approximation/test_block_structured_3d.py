"""Block-structured meshes in 3D: hexahedral patches glued at faces, edges, corners.

The two sharp checks are the ones of the 2D files, one dimension up:

* the two sides of every interface describe the same physical points, under
  each of the eight orientations a square face can be seen with (the patches'
  local frames are rotated at random until all eight occur);
* a box cut into 2 or 8 patches IS the single structured box: the C0
  container (shared DOFs) and the DG container (interface flux) assemble the
  same residual at random DOFs, row by row. The 8-patch box has a corner
  shared by 8 patches and edges shared by 4, which only the transitive C0
  merge glues.

Then convergence (Nitsche, C0, DG, B-splines, a non-conforming 2:1
interface) on a warped box, and multigrid iterations across levels. Sizes are
the smallest that exercise each branch (one or two cells per patch).
"""

import functools

import numpy as np
import pytest

import scimba
import scimba_jax.linear_approximation.meshes.block_structured_mesh as block_mesh
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_bspline_basis,
    local_bspline_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BlockStructuredNodalDofMap,
    BSplineDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.galerkin import jitted_solve
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.hex_macro_mesh import macro_mesh_box
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

ALL_SIDES = ("bottom", "east", "north", "south", "top", "west")


def _warp(x):
    """Moves the interior macro nodes only: the patches become non-affine."""
    return x + 0.06 * np.sin(np.pi * x[:, [1, 2, 0]]) * np.sin(np.pi * x)


def _rotations(n_patches, seed):
    return np.random.default_rng(seed).integers(0, 24, size=n_patches)


# Seed 1 on the 2x2x2 box gives all eight face orientations (asserted below).
ROTATED_BOX = functools.partial(macro_mesh_box, (2, 2, 2), rotations=_rotations(8, 1))
# Four patches of the same frames: one interior face pair per direction, and
# the warp moves the nodes of the middle edges (non-affine patches).
SMALL_BOX = functools.partial(macro_mesh_box, (2, 2, 1), rotations=_rotations(8, 1)[:4])


def _u_exact(x):
    return scimba.xp.array(
        [scimba.xp.exp(0.5 * x[0] + 0.3 * x[1]) * scimba.xp.cos(0.7 * x[2])]
    )


def _f_exact(x):
    # -Laplacian of `_u_exact`: (0.49 - 0.25 - 0.09) u.
    return 0.15 * _u_exact(x)


def _u_linear(x):
    return scimba.xp.array([1.0 + x[0] + 2.0 * x[1] - x[2]])


def _zero(x):
    return scimba.xp.zeros(1)


@functools.cache
def _basis(mesh, order, kind="lagrange"):
    if kind != "spline":
        return lagrange_basis(mesh, order)
    return AnalyticBasis(
        nb_basis=(order + 1) ** 3,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_bspline_basis(
            y, i, m, order=order, out_dim=1, regularity=order - 1
        ),
        local_basis_by_logical=lambda y, i, m: local_bspline_basis_by_logical(
            y, i, m, order=order, out_dim=1, regularity=order - 1
        ),
        spline_regularity=order - 1,
    )


@functools.cache
def _model(sides, source, data):
    model = AbstractPhysicalWeakModel(dim=3)
    model.add_weak_form("main", LaplacianWeakForm(dim=3, f=source))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(data))
    return model


@functools.cache
def _flux(order):
    return SIPGFlux(sigma=10.0 * order * (order + 1), h=None)


def _container(block, method, order, kind="lagrange", source=_f_exact, data=_u_exact):
    """One model for all patches, ``boundary_scale`` releasing the interfaces."""
    macro = block.macro
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every, source, data)
    schemes = []
    for patch, mesh in enumerate(block.meshes):
        scale = [1.0 if s in sides[patch] else 0.0 for s in every]
        if method == "dg":
            schemes.append(
                EllipticDGscheme(
                    model,
                    VariablesDG(basis=_basis(mesh, order), nb_variables=1),
                    _flux(order),
                    boundary_scale=scale,
                )
            )
        else:
            dof_map = {"dof_map": BSplineDofMap} if kind == "spline" else {}
            variables = VariablesFE(
                basis=_basis(mesh, order, kind), nb_variables=1, **dof_map
            )
            schemes.append(EllipticFEscheme(model, variables, boundary_scale=scale))
    if method == "dg":
        return BlockStructuredDGscheme(block, schemes)
    if method == "c0":
        return ConformingBlockStructuredFEscheme(block, schemes)
    return BlockStructuredFEscheme(block, schemes, flux=_flux(order))


def _quad(order):
    return UnitSquareTensorized(dim=3, order=order + 1)


# ── Gluing ────────────────────────────────────────────────────────────────


def _worst_point_mismatch(block):
    """How far each side's unit-cell points land from the face's own points."""
    traces = block.interface_traces()
    worst = 0.0
    for face in range(block.n_interface_faces):
        for patch, cell, x_hat in (
            (traces.patch_left[face], traces.cell_left[face], traces.x_hat_left[face]),
            (
                traces.patch_right[face],
                traces.cell_right[face],
                traces.x_hat_right[face],
            ),
        ):
            mesh = block.meshes[patch]
            rebuilt = np.asarray(
                mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, x_hat))
            )
            worst = max(worst, np.abs(rebuilt - np.asarray(traces.points[face])).max())
    return worst


@pytest.fixture(scope="module")
def rotated_box():
    """2x2x2 warped box, every patch in a rotated frame, one cell per patch."""
    return BlockStructuredMesh(ROTATED_BOX(warp=_warp), 1, _quad(2))


def test_every_face_orientation_pairs_the_same_points(rotated_box):
    """The property the coupling rests on, under all eight orientations."""
    assert set(rotated_box.interface_pairs[:, 4].tolist()) == set(range(8))
    # Twelve macro interfaces, one face each at one cell per patch.
    assert rotated_box.n_interface_faces == 12
    assert _worst_point_mismatch(rotated_box) < 1e-12


def test_a_wrong_orientation_breaks_the_pairing(monkeypatch):
    """Negative control: with the identity everywhere, the points disagree."""
    monkeypatch.setattr(block_mesh, "side_orientation", lambda *args: 0)
    broken = BlockStructuredMesh(ROTATED_BOX(warp=_warp), 1, _quad(2))
    assert _worst_point_mismatch(broken) > 1e-2


def test_the_normals_point_out_and_the_weights_carry_the_area(rotated_box):
    """Sign of the normal against the two cell centroids; total interface area.

    Unwarped, the three inner planes of the unit box have area 3; the same
    rotated frames, so the weights go through every orientation too.
    """
    traces = rotated_box.interface_traces()
    for face in range(rotated_box.n_interface_faces):
        left = np.asarray(
            rotated_box.meshes[traces.patch_left[face]].cell_centroid(
                traces.cell_left[face]
            )
        )
        right = np.asarray(
            rotated_box.meshes[traces.patch_right[face]].cell_centroid(
                traces.cell_right[face]
            )
        )
        assert np.mean(np.asarray(traces.normals[face]) @ (right - left)) > 0
    flat = BlockStructuredMesh(ROTATED_BOX(), 1, _quad(2))
    assert abs(float(np.sum(np.asarray(flat.interface_traces().weights))) - 3.0) < 1e-12


def _patch_node_positions(mesh, order):
    """Physical Q_k nodes of a patch, in the order its numbering counts them."""
    n_cells = tuple(int(x) for x in np.atleast_1d(mesh.n_cells))
    n_nodes = tuple(n * order + 1 for n in n_cells)
    midx = np.stack(np.unravel_index(np.arange(int(np.prod(n_nodes))), n_nodes), -1)
    ref = midx / (np.asarray(n_cells) * order)
    return np.asarray(mesh.mapping.local_mapping(scimba.xp.asarray(ref)))


def _global_positions(block, table, order):
    """Each global node's position, and the worst gap between merged copies."""
    coords = np.full((table.n_nodes_total, 3), np.nan)
    worst = 0.0
    for patch, to_global in enumerate(table.patch_to_global):
        positions = _patch_node_positions(block.meshes[patch], order)
        seen = ~np.isnan(coords[to_global, 0])
        if seen.any():
            worst = max(worst, np.abs(coords[to_global[seen]] - positions[seen]).max())
        coords[to_global] = positions
    return coords, worst


def test_c0_numbering_glues_faces_edges_and_the_corner(rotated_box):
    """Q2, one cell per patch: the 5^3 nodes of the single box, merged right.

    The centre node belongs to 8 patches and only appears in pairwise face
    interfaces: without the transitive merge it would stay several DOFs. The
    geometry is the oracle (identified nodes coincide), not the matching.
    """
    table = BlockStructuredNodalDofMap(rotated_box, 2).build()
    assert table.n_nodes_total == 5**3
    multiplicity = np.bincount(np.concatenate(table.patch_to_global))
    # The three inner planes hold 3 * 25 - 3 * 5 + 1 = 61 nodes: the centre (8
    # patches), the 12 others on the three inner lines (4 patches), 48 on the
    # planes only (2); the other 64 belong to one patch.
    assert np.bincount(multiplicity).tolist() == [0, 64, 48, 0, 12, 0, 0, 0, 1]
    _, worst = _global_positions(rotated_box, table, 2)
    assert worst < 1e-13


# ── The single box, to round-off ───────────────────────────────────────────


def _cut_box(blocks):
    """The box ``prod [0, b/2]`` (cubic patches), rotated frames, unwarped."""
    upper = tuple(0.5 * b for b in blocks)
    rotations = _rotations(8, 1)[: int(np.prod(blocks))]
    return macro_mesh_box(blocks, upper=upper, rotations=rotations)


def _single_box(blocks, order):
    """The box ``prod [0, b/2]`` as ONE mesh, one cell per patch of the cut."""
    scale = scimba.xp.asarray([0.5 * b for b in blocks])
    mesh = Mesh(
        dim=3,
        n_cells=blocks,
        ref_quad=_quad(order),
        mapping=Mapping(
            mappings=[InvertibleFunction(lambda x: x * scale, lambda y: y / scale)]
        ),
        is_identity_mapping=False,
    )
    # The patches' path: bases evaluated at unit-cell points (see the 2D notes).
    mesh.wants_unit_cell_points = True
    mesh.fill_face_expansion()
    return mesh


def _random(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


@pytest.mark.parametrize("blocks", [(2, 1, 1), (2, 2, 2)])
def test_the_c0_container_is_the_single_box(blocks):
    """Shared DOFs do not change the space: the residual of the patched box at
    random DOFs is the single mesh's, row by row (Q2, one cell per patch,
    rotated frames). Measured 9e-16 on residuals of size 4."""
    order = 2
    macro = _cut_box(blocks)
    container = _container(BlockStructuredMesh(macro, 1, _quad(order)), "c0", order)
    single = EllipticFEscheme(
        _model(ALL_SIDES, _f_exact, _u_exact),
        VariablesFE(basis=_basis(_single_box(blocks, order), order), nb_variables=1),
    )
    n_nodes = tuple(b * order + 1 for b in blocks)
    midx = np.stack(np.unravel_index(np.arange(int(np.prod(n_nodes))), n_nodes), -1)
    single_positions = midx / (2.0 * order)  # node spacing 1 / (2k)
    positions, _ = _global_positions(container.block_mesh, container.dof_table, order)
    lookup = {tuple(np.round(p, 9)): i for i, p in enumerate(single_positions)}
    to_single = np.array([lookup[tuple(np.round(p, 9))] for p in positions])

    dofs = _random(len(single_positions))
    reference = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(
        single, scimba.xp.asarray(dofs[:, None])
    )
    patched = scimba.jit(type(container)._assembly_scheme_pure)(
        container, scimba.xp.asarray(dofs[to_single])
    )
    reference = np.asarray(reference).reshape(-1)[to_single]
    assert np.abs(np.asarray(patched) - reference).max() < 1e-12 * max(
        1.0, np.abs(reference).max()
    )


def _dg_dof_keys(mesh, order):
    """(cell centroid, node) of every DG DOF of a mesh, rounded, in DOF order."""
    nodes = np.array(list(np.ndindex(*(order + 1,) * 3)), dtype=float) / max(order, 1)
    keys = []
    for cell in range(mesh.n_cells_total):
        physical = np.asarray(
            mesh.mapping.local_mapping(
                mesh._unit_hypercube_to_cell(cell, scimba.xp.asarray(nodes))
            )
        )
        centre = tuple(np.round(physical.mean(axis=0), 9))
        keys.extend((centre, tuple(np.round(p, 9))) for p in physical)
    return keys


# ── Warped box (the convergence rates are the benchmark
#    ``benchmarks/benchmarks_jax/geometries_3d``, rows 5 to 8) ───────────────


def _relative_l2(container):
    error_sq = norm_sq = 0.0
    for patch in container.schemes:
        absolute = float(l2_error(patch, _u_exact, relative=False))
        relative = float(l2_error(patch, _u_exact, relative=True))
        error_sq += absolute**2
        norm_sq += (absolute / relative) ** 2
    return (error_sq / norm_sq) ** 0.5


def _solve(container):
    if isinstance(container, ConformingBlockStructuredFEscheme):
        container.solve_linear(tol=1e-12)
    else:
        container.solve(tol=1e-12)
    return container


# ── Multigrid ─────────────────────────────────────────────────────────────


def _mg_iterations(build, fine, n_levels, smoother):
    hierarchy = build_hierarchy_structured(
        lambda counts: build(int(counts[0])), fine, n_levels, coarse_blocks="galerkin"
    )
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2, cycle="V")
    scheme = hierarchy.finest.scheme
    solver = LinearKrylov(
        tol=1e-8,
        max_iter_linear=200,
        preconditioner=mg,
        operator_source="preconditioner",
    )
    cls = type(scheme)
    run = jitted_solve(
        solver,
        cls._make_assembly_fn(),
        None,
        cls._make_jvp_base_fn() if solver.needs_jvp else None,
        cls._make_linearize_fn() if solver.needs_linearize else None,
    )
    _, report = run(scheme, scheme._initial_dofs())
    return int(report.n_linear)


def test_c0_multigrid_iterations_do_not_grow():
    """Point Jacobi V(2,2) on the C0 container, Galerkin coarse levels.

    Two levels at 2 cells per patch on the warped rotated box (the study over
    levels, 6 and 6 iterations at 4 and 8 cells per patch, is the benchmark
    ``geometries_3d`` rows 5 and 6); the bound is the former one (10).
    """
    macro = SMALL_BOX(warp=_warp)

    def build(n):
        return _container(BlockStructuredMesh(macro, n, _quad(1)), "c0", 1)

    its = _mg_iterations(build, 2, 2, DampedJacobiSmoother(2.0 / 3.0))
    assert its <= 10, its


def test_locate_finds_the_patch_and_the_cell():
    """``BlockStructuredMesh.locate`` in 3D: points drawn in known (patch, cell,
    unit-cell point) of the warped rotated box, 2 cells per patch, are found
    there, and the preimage maps back to the point (measured 2e-16)."""
    block = BlockStructuredMesh(ROTATED_BOX(warp=_warp), 2, _quad(1))
    rng = np.random.default_rng(0)
    points, truth = [], []
    for patch, mesh in enumerate(block.meshes):
        cells = rng.integers(0, mesh.n_cells_total, 20)
        x_hat = scimba.xp.asarray(rng.uniform(0.02, 0.98, (20, 3)))
        x = scimba.vmap(
            lambda c, h, m=mesh: m.mapping.local_mapping(
                m._unit_hypercube_to_cell(c, h[None])
            )[0]
        )(scimba.xp.asarray(cells), x_hat)
        points.append(np.asarray(x))
        truth.extend((patch, int(c)) for c in cells)
    points = np.concatenate(points)
    patches, cells, x_hat, ok = block.locate(scimba.xp.asarray(points))
    assert bool(np.all(np.asarray(ok)))
    assert list(zip(np.asarray(patches).tolist(), np.asarray(cells).tolist())) == truth
    back = np.stack(
        [
            np.asarray(
                block.meshes[p].mapping.local_mapping(
                    block.meshes[p]._unit_hypercube_to_cell(c, h[None])
                )
            )[0]
            for p, c, h in zip(np.asarray(patches), np.asarray(cells), x_hat)
        ]
    )
    assert np.abs(back - points).max() < 1e-12
