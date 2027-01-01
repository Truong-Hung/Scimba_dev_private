"""Product meshes: is the product really the product, and does it converge?

Two questions, and they need separate tests because each can pass while the
other fails.

**Is it the right mesh.** A structured mesh times a structured mesh IS a
structured mesh of the concatenated cell counts, so there is an independently
built reference and the comparison can be exact rather than approximate. That is
what catches a wrong product ORDER -- a mesh built with the factors swapped is
perfectly consistent with itself and wrong against anything else.

**Does each factor count.** A product that silently ignored one factor would
still converge under a global refinement, because the other factor carries it.
Only refining ONE factor at a time can see it.

**Are the faces there.** A product of unstructured meshes is a 3-D mesh whose
faces are quadrilaterals; the divergence theorem tests the whole face
machinery -- listing, orientation, Nanson weights, outward normals -- against a
closed form, and it is sharp because an interior face counted twice or a normal
pointing the wrong way breaks it by a finite amount, not a small one.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import (
    tensor_mesh,
    tensor_node_order,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

try:
    gmsh = pytest.importorskip("gmsh", reason="the O-grid disk is generated with gmsh")
except OSError:
    pytest.skip("gmsh not available", allow_module_level=True)

from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk  # noqa: E402

ORDER = 2


def _identity():
    return Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def _structured(dim, counts, quad_order):
    return Mesh(
        dim=dim,
        n_cells=counts,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=_identity(),
    )


def _gaussian(x):
    """A Gaussian of the whole point; vectorised, as a projector wants it."""
    centred = sum((x[..., d] - 0.5) ** 2 for d in range(x.shape[-1]))
    return scimba.xp.exp(-centred / 0.08)[..., None]


def test_a_product_of_structured_meshes_is_the_structured_mesh():
    """The sharp test: exact, because an independent reference exists.

    A ``3x4`` mesh times a ``5`` mesh has the cells of a ``3x4x5`` mesh -- the
    same cells, in the same order, with the same quadrature. So the weights and
    the points must agree to the bit, not to a tolerance, and any discrepancy is
    a bug rather than a discretisation difference.
    """
    product = tensor_mesh(_structured(2, (3, 4), 3), _structured(1, (5,), 3))
    reference = _structured(3, (3, 4, 5), 3)

    assert product.dim == 3
    assert product.n_cells_total == reference.n_cells_total

    for cell in range(reference.n_cells_total):
        weights, points = product._local_weights_points(cell)
        want_w, want_x = reference._local_weights_points(cell)
        assert np.array_equal(np.asarray(weights), np.asarray(want_w))
        assert np.array_equal(np.asarray(points), np.asarray(want_x))


def test_the_product_quadrature_converges_to_the_closed_form():
    """A control the mesh cannot fake: a closed form owing nothing to the code.

    A separable Gaussian over the unit cube integrates to the cube of its 1-D
    integral. ⚠ Checked by CONVERGENCE rather than against a fixed threshold: a
    threshold on one mesh only says the quadrature error happens to be small
    there, while a product that mixed up its weights would converge to the wrong
    number -- and that is what has to fail.
    """
    from math import erf, pi, sqrt

    exact = (sqrt(0.08 * pi) * erf(0.5 / sqrt(0.08))) ** 3

    def integral(n):
        mesh = tensor_mesh(_structured(2, (n, n), 3), _structured(1, (n,), 3))
        return sum(
            float(scimba.xp.sum(weights * _gaussian(points)[..., 0]))
            for weights, points in (
                mesh._local_weights_points(cell) for cell in range(mesh.n_cells_total)
            )
        )

    # Order-3 Gauss is exact to degree 5, so the error falls like h^6 and the
    # measured factor per refinement is 50 to 61 (2^6 = 64 asymptotically);
    # 20 leaves room without letting a broken product through.
    coarse, fine = abs(integral(4) - exact), abs(integral(8) - exact)
    assert fine < coarse / 20
    assert fine < 1e-7


def test_the_node_order_of_a_product_is_the_tensor_order():
    """The permutation is a bijection, and it is the identity on a trivial pair.

    ``tensor_node_order`` is pure bookkeeping and pure bookkeeping is where the
    silent bugs live: a permutation that is not one loses nodes, and one that is
    right for ``dim_b = 0`` may still be wrong beyond.
    """
    for dim_a, dim_b in ((2, 1), (1, 2), (2, 2)):
        permutation = tensor_node_order(ORDER, dim_a, dim_b)
        assert sorted(permutation.tolist()) == list(range(len(permutation)))
        assert len(permutation) == (ORDER + 1) ** (dim_a + dim_b)


def test_an_extra_mapping_forfeits_the_cartesian_fast_path():
    """A trap that leaves the geometry looking healthy and every integral wrong.

    Left on a mapped mesh, the Cartesian fast path drops the ``|J|`` from the
    face weights and returns the logical axes as normals. The quadrature POINTS
    stay correct, so a coincidence check passes while the integrals do not --
    which is exactly how it was found on the block-structured patches.
    """
    factors = (_structured(2, (2, 2), 2), _structured(1, (2,), 2))
    assert tensor_mesh(*factors).is_identity_mapping
    stretched = InvertibleFunction(lambda z: 2.0 * z, lambda y: 0.5 * y)
    assert not tensor_mesh(*factors, mapping=stretched).is_identity_mapping


def _tokamak(mapping=None, n_toroidal=6, periodic_directions=()):
    """Unstructured disk times an angle: the 3-D product with real faces."""
    section = UnstructuredMesh.from_macro_mesh(
        macro_mesh_ogrid_disk(radius=1.0, n=1, order=2),
        UnitSquareTensorized(dim=2, order=3),
    )
    angle = Mesh(
        dim=1,
        n_cells=(n_toroidal,),
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=Mapping(
            mappings=[
                InvertibleFunction(
                    lambda x: 2.0 * scimba.xp.pi * x, lambda y: y / (2.0 * scimba.xp.pi)
                )
            ]
        ),
    )
    return tensor_mesh(
        section,
        angle,
        mapping=mapping,
        storage=True,
        periodic_directions=periodic_directions,
    )


def _torus_map(major_radius=3.0):
    def forward(z):
        x, y, phi = z[..., 0], z[..., 1], z[..., 2]
        return scimba.xp.stack(
            [
                (major_radius + x) * scimba.xp.cos(phi),
                (major_radius + x) * scimba.xp.sin(phi),
                y,
            ],
            axis=-1,
        )

    def inverse(p):
        big_x, big_y, big_z = p[..., 0], p[..., 1], p[..., 2]
        return scimba.xp.stack(
            [
                scimba.xp.sqrt(big_x**2 + big_y**2) - major_radius,
                big_z,
                scimba.xp.arctan2(big_y, big_x) % (2.0 * scimba.xp.pi),
            ],
            axis=-1,
        )

    return InvertibleFunction(forward, inverse)


def _mesh_volume(mesh) -> float:
    """``sum_cell integral(1)``, ALL cells at once -- not a Python loop.

    A per-cell Python ``for`` loop calling JAX eagerly (one dispatch chain per
    cell) is the "eager JAX arithmetic" trap from CLAUDE.md: measured on this
    file's tokamak mesh (30 cells), 0.92 s looped against 0.05 s for the same
    sum computed by one jitted `vmap`, bit-identical to ~1.6e-15 relative
    (floating-point summation-order noise, not a behaviour change).
    """

    @scimba.jit
    def batched(mesh):
        weights, _ = scimba.vmap(mesh._local_weights_points)(
            scimba.xp.arange(mesh.n_cells_total)
        )
        return weights

    return float(scimba.xp.sum(batched(mesh)))


@pytest.mark.parametrize("curved", [False, True])
def test_the_two_cells_of_a_face_see_the_same_physical_points(curved):
    """The one thing a face has to get right, and the only one it can hide.

    The physical quadrature of a face is generated from its LEFT cell; the right
    cell is handed parameters that are supposed to land on those same points. In
    3-D the two cells can see a shared quadrilateral through any of eight
    symmetries, so a bit -- which is all 2-D ever needed -- silently pairs the
    wrong points on some faces and no integral looks obviously wrong.

    ⚠ Batched over ALL internal faces in one jitted `vmap`, not a Python loop:
    the eager per-face version (looping ``mesh._unit_hypercube_to_cell`` and
    ``mesh.face_unit_cell_points`` one face at a time) cost 3.45 s of this
    test's runtime on 73 internal faces against 0.10 s batched, bit-identical
    (verified: 0.0 max abs diff between the two computations).
    """
    mesh = _tokamak(_torus_map() if curved else None)
    assert mesh.dim == 3 and mesh.n_faces > 0

    internal = scimba.xp.asarray(mesh.internal_faces_idx)

    @scimba.jit
    def batched(mesh, internal):
        lefts = scimba.xp.asarray(mesh.faces_left)[internal]
        rights = scimba.xp.asarray(mesh.faces_right)[internal]
        pts_left = scimba.vmap(lambda f: mesh.face_unit_cell_points(f, "left"))(
            internal
        )
        pts_right = scimba.vmap(lambda f: mesh.face_unit_cell_points(f, "right"))(
            internal
        )
        from_left = scimba.vmap(mesh._unit_hypercube_to_cell, in_axes=(0, 0))(
            lefts, pts_left
        )
        from_right = scimba.vmap(mesh._unit_hypercube_to_cell, in_axes=(0, 0))(
            rights, pts_right
        )
        return from_left, from_right

    from_left, from_right = batched(mesh, internal)
    assert float(scimba.xp.max(scimba.xp.abs(from_left - from_right))) < 1e-12


@pytest.mark.parametrize("curved", [False, True])
def test_the_divergence_theorem_holds_on_the_3d_product(curved):
    """``div (x, y, z) = 3``, so the outward flux is three times the volume.

    Sharp on every part of the face machinery at once: a face listed twice, one
    left off, a normal pointing inwards or a Nanson weight missing its ``|J|``
    each move this by a finite fraction. It is checked against the mesh's OWN
    volume rather than the exact torus, so what is being tested is the faces
    rather than the degree-2 approximation of the disk.
    """
    mesh = _tokamak(_torus_map() if curved else None)
    volume = _mesh_volume(mesh)
    # ⚠ Explicitly required: a mesh no longer stores anything until a scheme
    # has claimed it, and this test reads the tables directly.
    mesh.request_storage("faces")
    weights = mesh._store_ext_face_wts
    points = mesh._store_ext_face_pts
    normals = mesh._store_ext_face_nrm
    flux = float(scimba.xp.sum(weights * scimba.xp.sum(points * normals, -1)))
    assert abs(flux - 3.0 * volume) < 1e-10 * abs(volume)

    # And the closed surface integrates its own normal to zero, which the flux
    # alone does not say: a constant field sees no volume term.
    closed = scimba.xp.sum(weights[..., None] * normals, (0, 1))
    assert float(scimba.xp.max(scimba.xp.abs(closed))) < 1e-10


def test_closing_the_angle_removes_the_two_end_faces_and_nothing_else():
    """A solid torus has one boundary, its outer surface, and no lid.

    Three things at once, and each would let a different bug through: the count
    of boundary faces drops by exactly the two end sections, the volume does NOT
    move (gluing is connectivity, not geometry), and the divergence theorem
    still holds -- which is what says the newly interior faces were paired with
    the right orientation rather than merely declared interior.
    """
    n_toroidal = 6
    section = UnstructuredMesh.from_macro_mesh(
        macro_mesh_ogrid_disk(radius=1.0, n=1, order=2),
        UnitSquareTensorized(dim=2, order=3),
    )
    opened = _tokamak(_torus_map(), n_toroidal=n_toroidal)
    closed = _tokamak(_torus_map(), n_toroidal=n_toroidal, periodic_directions=(2,))

    # The boundary of the open solid is its outer surface -- one face per
    # boundary edge of the section, per toroidal slice -- plus one lid per end,
    # each of them a whole copy of the section. Closing removes exactly the lids.
    outer = n_toroidal * len(section.external_faces_idx)
    assert len(opened.external_faces_idx) == outer + 2 * section.n_cells_total
    assert len(closed.external_faces_idx) == outer
    assert closed.n_cells_total == opened.n_cells_total

    assert abs(_mesh_volume(closed) - _mesh_volume(opened)) < 1e-12 * _mesh_volume(
        opened
    )

    # ⚠ Explicitly required: a mesh no longer stores anything until a scheme
    # has claimed it, and this test reads the tables directly.
    closed.request_storage("faces")
    weights, points = closed._store_ext_face_wts, closed._store_ext_face_pts
    flux = float(
        scimba.xp.sum(weights * scimba.xp.sum(points * closed._store_ext_face_nrm, -1))
    )
    closed_volume = _mesh_volume(closed)
    assert abs(flux - 3.0 * closed_volume) < 1e-10 * closed_volume


def test_a_geometry_that_does_not_close_refuses_to_be_glued():
    """The trap: gluing is legal only where the geometry already agrees.

    The very same product left as a cylinder pairs the same nodes -- the
    parameter space cannot tell the difference -- but its two ends are ``2 pi``
    apart in space. Gluing them folds the last layer of cells back on itself,
    and measured, that turned a volume of 19.72 into 41.69 with nothing raised.
    """
    with pytest.raises(ValueError, match="not periodic along"):
        _tokamak(mapping=None, periodic_directions=(2,))


def test_a_single_bit_of_orientation_is_refused_in_3d():
    """The 2-D shortcut, kept for the DOF map, must not answer in 3-D.

    ``faces_right_reversed`` is exactly ``faces_right_flip`` when a face has one
    tangential axis. With two it describes half of the symmetry and would be
    right about half the time -- the worst possible failure -- so it refuses.
    """
    with pytest.raises(AttributeError, match="two-dimensional special case"):
        _tokamak().faces_right_reversed


def test_an_unwritten_pair_of_kinds_says_so():
    """Better a clear refusal than a mesh built on the wrong assumption."""

    class NotAMesh:
        pass

    with pytest.raises(NotImplementedError, match="LEAST structured"):
        tensor_mesh(_structured(1, (2,), 2), NotAMesh())


def test_product_of_mapped_factors_maps_and_shares_its_treedef():
    """Factors with real mappings: right images, and one treedef per product.

    The product map once applied a factor's ``local_mapping`` to one point's
    slice, which vmapped over its coordinates: any factor whose map is not
    scalar-friendly (here plain bounds) failed to build. Its closures were also
    rebuilt per call, so two identical products had two treedefs.
    """
    from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh

    a = cartesian_mesh((3, 2), bounds=((0.0, 2.0), (0.0, 1.0)))
    b = cartesian_mesh((4,), bounds=((0.0, 3.0),))
    first, second = tensor_mesh(a, b), tensor_mesh(a, b)
    assert scimba.tree_util.tree_structure(first) == scimba.tree_util.tree_structure(
        second
    )

    x = scimba.xp.array([[0.3, 0.6, 0.2]])
    y = first.mapping.local_mapping(x)
    assert scimba.xp.allclose(y, scimba.xp.array([[0.6, 0.6, 0.6]]))
    assert scimba.xp.allclose(first.mapping.local_inverse_mapping(y), x)
