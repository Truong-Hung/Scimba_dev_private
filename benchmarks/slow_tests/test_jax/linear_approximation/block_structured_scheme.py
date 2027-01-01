"""Slow runs moved from tests/test_jax/linear_approximation/test_block_structured_scheme.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_block_structured_scheme import (
    _FLUX,
    _LAGRANGE,
    _TAYLOR,
    ORDER,
    QUAD,
    _container,
    _same_cells_as_one_mesh,
    _source,
    _zero,
    two_patch_square,
)

import scimba
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.interface_flux import (
    interface_flux_rows,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet


def bench_the_curved_o_grid_disk_is_one_mesh_cut_in_five():
    """DG on the 5-patch O-grid disk == DG on one mesh with the same cells.

    The square above has straight faces and no flipped pairing; this disk has
    curved petals, eight interfaces, and two of them whose face pairing runs in
    opposite directions on the two sides. A wrong flip, orientation or normal
    moves the residual by O(1); measured 7e-15 on a residual of size 39.

    The whole RESIDUAL at random DOFs, not a solve: sharper (every row, not an
    error norm) and cheaper (no Krylov). ``tol=-1`` gives the straight centre
    cell the same Lagrange mapping as the petals and as the single mesh, and
    with the shared model and ``boundary_scale`` puts the five patches in ONE
    group -- 5 s instead of 24 s, most of which was compiling two groups.
    """
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=2, tol=-1.0)
    block = BlockStructuredMesh(macro, 1, QUAD)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({side for patch in sides for side in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(_zero))

    def basis(mesh):
        return AnalyticBasis(
            nb_basis=(ORDER + 1) ** 2,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=_LAGRANGE[0],
            local_basis_by_logical=_LAGRANGE[1],
        )

    container = BlockStructuredDGscheme(
        block,
        [
            EllipticDGscheme(
                model,
                VariablesDG(basis=basis(mesh), nb_variables=1),
                _FLUX,
                boundary_scale=[1.0 if side in sides[p] else 0.0 for side in every],
            )
            for p, mesh in enumerate(block.meshes)
        ],
    )
    single = EllipticDGscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            LaplacianWeakForm(dim=2, f=_source), dirichlet=_zero
        ),
        VariablesDG(basis=basis(_same_cells_as_one_mesh(block)), nb_variables=1),
        _FLUX,
    )
    dofs = scimba.xp.asarray(
        np.random.default_rng(0).standard_normal(single.variables.dofsl.shape)
    )
    # Jitted, the scheme as an ARGUMENT: eager, each residual compiled op by op
    # (7 s and 12 s measured).
    reference = scimba.jit(EllipticDGscheme._assembly_scheme_pure)(single, dofs)
    patched = scimba.jit(type(container)._assembly_scheme_pure)(container, dofs.ravel())
    reference = np.asarray(reference).ravel()
    assert np.abs(np.asarray(patched).ravel() - reference).max() < 1e-12 * max(
        1.0, np.abs(reference).max()
    )


def bench_the_patches_group(two_patch_square):
    """Two patches of the same kind, ONE group -- and different bases, two.

    The second half is the negative control: the key must separate what JAX
    would retrace. Taylor and Lagrange span the same Q_k and have the same
    ``nb_basis``, so a key taken on shapes would merge them wrongly; taken on
    the treedef it separates them with nothing written for it.
    """
    _, block = two_patch_square
    assert len(_container(block).group_members) == 1
    assert len(_container(block, [_TAYLOR, _LAGRANGE]).group_members) == 2


@pytest.mark.parametrize("discontinuous", [True, False])
def bench_a_zero_boundary_scale_is_not_registering_the_condition(discontinuous):
    """``boundary_scale=0`` on a side == never registering that side.

    The whole point of the flag: it moves "is this side really a boundary?"
    from the model's STRUCTURE into a pytree child, so patches that disagree
    about it still share a traced signature. That is only legitimate if the two
    spellings solve the same problem, which is what this pins -- separately for
    DG, where a Dirichlet side is a face term, and for CG-FEM, where it is a
    constraint on DOFs and therefore touches six different places (five in
    ``elliptic_fe_scheme``, one in ``BlockStructuredFEscheme._finalise``).

    Missing the sixth is not a loud failure: everything still solves, the
    constrained nodes are simply pinned. Hence a test rather than a review.
    """
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )

    def scheme_with(sides, scale):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(_zero))
        basis = AnalyticBasis(
            nb_basis=(ORDER + 1) ** 2,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=_LAGRANGE[0],
            local_basis_by_logical=_LAGRANGE[1],
        )
        if discontinuous:
            return EllipticDGscheme(
                model,
                VariablesDG(basis=basis, nb_variables=1),
                _FLUX,
                boundary_scale=scale,
            )
        return EllipticFEscheme(
            model,
            VariablesFE(basis=basis, nb_variables=1),
            boundary_scale=scale,
        )

    # "south only" against "south and north, north switched off".
    lean = scheme_with(("south",), None)
    masked = scheme_with(("south", "north"), [1.0, 0.0])
    cls = type(lean)
    dofs = scimba.xp.asarray(
        np.random.default_rng(2).normal(size=lean.variables.dofsl.shape)
    )
    # ⚠ Jitted DELIBERATELY, and this is the regression test for it: sides
    # were "south", "north" -- deliberately NOT alphabetical -- because a
    # positional `boundary_scale[i]` used to pair the wrong scale with the
    # wrong side as soon as the scheme crossed a jit boundary. JAX's generic
    # dict-pytree flattening sorts `pde.boundary_conditions` by KEY ("north"
    # < "south"), while `boundary_scale` used to be a plain positional array
    # built from the caller's ORIGINAL side order and did not get reordered
    # to match -- reproducible with bare
    # `scimba.tree_util.tree_flatten({"south": 1, "north": 2})`, which comes
    # back as `PyTreeDef({'north': *, 'south': *})`. Fixed by keying
    # `boundary_scale` itself by boundary NAME instead of position (see
    # `EllipticDGscheme.boundary_scale`'s docstring): both dicts are
    # `dynamic()` pytree children, so they get reordered identically and a
    # name-keyed lookup is invariant to it.
    assembly = scimba.jit(cls._assembly_scheme_pure)
    assert (
        np.abs(
            np.asarray(
                assembly(lean, dofs).reshape(-1) - assembly(masked, dofs).reshape(-1)
            )
        ).max()
        < 1e-13
    )


def bench_the_batched_residual_is_the_per_face_loop(two_patch_square):
    """Grouping is a rearrangement, so it must not move a digit.

    Checked at a RANDOM DOF vector, not at zero: at zero only the load vector is
    exercised, and the bug that grouping first exposed (a patch losing
    ``wants_unit_cell_points`` through the pytree round-trip) lived entirely in
    the stiffness part.
    """
    _, block = two_patch_square
    container = _container(block)
    dofs = scimba.xp.asarray(np.random.default_rng(0).normal(size=container.n_dofs))

    # ⚠ The patch residual and the batched residual are each traced into ONE
    # graph. Called op by op in eager mode they compile one XLA kernel per op --
    # the "eager JAX arithmetic" trap in CLAUDE.md -- and that was this test's
    # cost, not the size of the mesh (two patches).
    # ⚠⚠ The loop over faces stays EAGER, and must: `interface_flux_rows` reaches
    # `Mesh._local_weights_points`, which reads CONCRETE cell indices. Under an
    # enclosing jit they become tracers and the trace breaks with
    # `ConcretizationTypeError`. That is also what keeps this loop an independent
    # reference for the batched path.
    patch_residual = scimba.jit(container._patch_residual)
    blocks = container.split(dofs)
    parts = [
        patch_residual(scheme, blk).reshape(shape)
        for scheme, blk, shape in zip(container.schemes, blocks, container.block_shapes)
    ]
    for face in range(block.n_interface_faces):
        trace = block.interface_trace(face)
        rows_left, rows_right = interface_flux_rows(
            container.schemes[trace.patch_left],
            container.schemes[trace.patch_right],
            blocks[trace.patch_left],
            blocks[trace.patch_right],
            trace,
            flux=container.flux,
        )
        parts[trace.patch_left] = scimba.at(parts[trace.patch_left])[
            trace.cell_left
        ].add(rows_left)
        parts[trace.patch_right] = scimba.at(parts[trace.patch_right])[
            trace.cell_right
        ].add(rows_right)
    reference = scimba.xp.concatenate([part.reshape(-1) for part in parts])

    assert (
        np.abs(np.asarray(scimba.jit(container.residual)(dofs) - reference)).max()
        < 1e-12
    )
