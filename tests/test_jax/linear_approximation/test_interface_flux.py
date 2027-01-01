"""The DG flux across a patch interface, against the same face inside one mesh.

The sharp test the multipatch plan asks for, and the reason it wanted DG first:
a DG space is already discontinuous everywhere, so cutting a mesh into patches
does not change the discrete problem at all. The face at ``x = 1/2`` is an
interior face of one mesh and an interface of two patches, and both must produce
the SAME rows -- not to a tolerance, exactly.

It earned its place immediately: it failed by a factor of two before passing,
on the clamp described in ``Mesh.local_inverse_expansion``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme_mono_space import (  # noqa: E501
    EllipticDGschemeMonoSpace,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.interface_flux import (
    interface_flux_rows,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from tests.test_jax.helpers.linear_approximation import identity_mapping

N = 2
ORDER = 1
NB_BASIS = (ORDER + 1) ** 2
QUAD = UnitSquareTensorized(dim=2, order=3)


def _scheme(mesh, with_logical=True):
    basis = lagrange_basis(mesh, ORDER, by_logical=with_logical)
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )
    return EllipticDGscheme(
        model,
        VariablesDG(basis=basis, nb_variables=1),
        SIPGFlux(sigma=ORDER * (ORDER + 1)),
    )


def _two_patch_and_single():
    """The unit square as two patches, and as one ``2N x N`` mesh."""
    single = Mesh(
        dim=2,
        n_cells=(2 * N, N),
        ref_quad=QUAD,
        mapping=identity_mapping(),
    )
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    return single, BlockStructuredMesh(macro, N, QUAD)


# Jitted, every argument a pytree (the face index traced, as the assembly
# vmaps it): called eagerly face by face, the two compiled every operation on
# their own -- 404 compilations, 6.4 s for 10 faces.
_interior_flux_rows = scimba.jit(
    EllipticDGschemeMonoSpace._assembly_local_interior_flux_face_pure
)
_interface_flux_rows = scimba.jit(interface_flux_rows)


def test_the_interface_flux_equals_the_interior_flux_of_one_mesh():
    """Same face, same rows, exactly.

    Patch ``p`` cell ``c`` is single-mesh cell ``p N^2 + c`` -- checked by
    centroid when this was written, and the DOFs are copied along it so both
    sides carry the same discrete function.
    """
    single, block = _two_patch_and_single()
    single_scheme = _scheme(single)
    patch_schemes = [_scheme(mesh) for mesh in block.meshes]

    generator = np.random.default_rng(0)
    dofs = scimba.xp.asarray(generator.standard_normal((2 * N * N, NB_BASIS, 1)))
    patch_dofs = [dofs[patch * N * N : (patch + 1) * N * N] for patch in (0, 1)]

    reference = {}
    for local, face in enumerate(np.asarray(single.internal_faces_idx)):
        _, points = single._local_weights_points_interface(int(face))
        points = np.asarray(points)
        if not np.allclose(points[:, 0], 0.5):
            continue
        left, right = single._face_fidx_to_neighbors_fidx(scimba.xp.array([int(face)]))
        rows = _interior_flux_rows(single_scheme, dofs, local)
        reference[round(float(points.mean(0)[1]), 9)] = (
            int(left[0]),
            int(right[0]),
            np.asarray(rows[0]),
            np.asarray(rows[1]),
        )
    assert len(reference) == block.n_interface_faces == N

    for pair in range(block.n_interface_faces):
        trace = block.interface_trace(pair)
        rows_left, rows_right = _interface_flux_rows(
            patch_schemes[trace.patch_left],
            patch_schemes[trace.patch_right],
            patch_dofs[trace.patch_left],
            patch_dofs[trace.patch_right],
            trace,
        )
        cell_left = trace.patch_left * N * N + trace.cell_left
        cell_right = trace.patch_right * N * N + trace.cell_right

        key = round(float(np.asarray(trace.points).mean(0)[1]), 9)
        reference_left, reference_right, rows_a, rows_b = reference[key]
        if (cell_left, cell_right) == (reference_right, reference_left):
            rows_a, rows_b = rows_b, rows_a
        else:
            assert (cell_left, cell_right) == (reference_left, reference_right)

        assert np.abs(np.asarray(rows_left) - rows_a).max() < 1e-13
        assert np.abs(np.asarray(rows_right) - rows_b).max() < 1e-13

    # A basis that must invert the patch map is refused rather than falling
    # back (the fallback runs and is wrong by two).
    trace = block.interface_trace(0)
    unlogical = _scheme(block.meshes[0], with_logical=False)
    with pytest.raises(ValueError, match="local_basis_by_logical"):
        interface_flux_rows(unlogical, unlogical, *patch_dofs, trace)


def test_inverting_the_patch_map_keeps_the_gradient_on_the_boundary():
    """The trap, now closed -- pinned so that it stays closed.

    ``_QuadMapping.inverse`` used to clamp to ``[0,1]^2`` with a plain clip, and
    JAX differentiates the clamp's ``min`` at a tie by averaging its branches, so
    a basis reached through the inverse had exactly half its gradient ON the
    patch edge (the VALUE stayed right, which is why this cost a debugging
    session rather than raising). The inverse is now exact for the bilinear map
    and ``_project_to_cube`` keeps the derivative of a point within round-off of
    the cube, so the gradient on the edge is the full one. An interface is
    exactly that edge, so this holds at every interface point.
    """
    _, block = _two_patch_and_single()
    mesh = block.meshes[0]  # covers x in [0, 1/2]

    def basis(x):
        return local_lagrange_basis(x, 2, mesh, order=ORDER, out_dim=1)[:, 0]

    inside = scimba.jacfwd(basis)(scimba.xp.asarray([0.4999999, 0.25]))[:, 0]
    on_edge = scimba.jacfwd(basis)(scimba.xp.asarray([0.5, 0.25]))[:, 0]
    assert np.allclose(np.asarray(on_edge), np.asarray(inside))

    # The expansion the coupling uses gives the same gradient.
    def exact(x):
        y = mesh.local_inverse_expansion(2, scimba.xp.asarray([1.0, 0.5]), x)
        return local_lagrange_basis_by_logical(y, 2, mesh, order=ORDER, out_dim=1)[:, 0]

    assert np.allclose(
        np.asarray(scimba.jacfwd(exact)(scimba.xp.asarray([0.5, 0.25]))[:, 0]),
        np.asarray(inside),
    )


def test_patch_meshes_round_trip_and_batch_as_pytrees():
    """Two regressions of the patch meshes as pytrees.

    ``wants_unit_cell_points`` is set on the INSTANCE: unless it travels in the
    ``aux_data`` a flattened patch evaluates through the clamped inverse again
    (gradients halved on the patch boundary, nothing raised; cost 3e-2). And
    two patches of the same kind share a treedef (node coordinates are leaves,
    not ``static()`` bound methods), so a stack of them vmaps.
    """
    _, block = _two_patch_and_single()
    left, right = block.meshes[0], block.meshes[1]
    assert left.wants_unit_cell_points
    leaves, treedef = scimba.tree_util.tree_flatten(left)
    assert scimba.tree_util.tree_unflatten(treedef, leaves).wants_unit_cell_points
    assert treedef == scimba.tree_util.tree_structure(right)

    stacked = scimba.tree.map(lambda *xs: scimba.xp.stack(xs), left, right)
    point = scimba.xp.asarray([[0.25, 0.5]])
    batched = scimba.vmap(lambda m: m.mapping.local_mapping(point)[0])(stacked)
    for slot, mesh in enumerate((left, right)):
        assert np.allclose(
            np.asarray(batched[slot]), np.asarray(mesh.mapping.local_mapping(point)[0])
        )
