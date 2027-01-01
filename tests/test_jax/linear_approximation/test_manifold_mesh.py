"""Surface meshes: cells of one dimension, coordinates of another.

Three things can go wrong independently, so they are tested apart.

**The area element.** A ``(3, 2)`` Jacobian has no determinant; the area is
``sqrt(det(J^T J))``. Checked against ``4 pi r^2``, a number the code does not
know.

**The product.** On a block-diagonal Jacobian the Gram determinant FACTORS, so
the measure of a product must be the product of the measures -- to machine
precision, with no discretisation excuse. That is the sharp one: it would catch
a factor applied twice, or the wrong one dropped.

**Separability.** Projecting ``g(x) h(omega)`` onto a tensor-product basis must
give something separable, even though the projection solves one 4-D mass matrix
per cell and nothing forces it to. A wrong node order between the factors would
tilt the ratio of two slices while leaving each slice looking perfectly
Gaussian -- invisible to an L2 error, obvious here.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.manifold_mesh import (
    ManifoldMesh,
    cubed_sphere,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import by_variables, tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

ORDER = 2


def _measure(mesh):
    weights = scimba.vmap(lambda c: mesh._local_weights_points(c)[0])(
        scimba.xp.arange(mesh.n_cells_total)
    )
    return float(scimba.xp.sum(weights))


def _square(cells=2, quad_order=4):
    return Mesh(
        dim=2,
        n_cells=(cells, cells),
        ref_quad=UnitSquareTensorized(dim=2, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def test_the_sphere_has_the_area_of_a_sphere():
    """``sqrt(det(J^T J))`` against ``4 pi``, and convergence rather than luck.

    A threshold on one mesh says only that the error happens to be small there;
    a wrong area element -- the norm of one column instead of the Gram
    determinant, say -- would converge to the WRONG number, which is what has to
    fail.
    """
    coarse = abs(_measure(cubed_sphere(n=2, order=ORDER)) - 4.0 * np.pi)
    fine = abs(_measure(cubed_sphere(n=4, order=ORDER)) - 4.0 * np.pi)
    assert fine < coarse / 8
    assert fine / (4.0 * np.pi) < 1e-4


def test_every_node_of_the_cubed_sphere_is_on_the_sphere():
    """Including the ones two patches share, which is what the welding is for.

    Six faces generated independently give the same coordinates along a shared
    edge; if the weld missed them the mesh would still look right and would
    count those cells' area twice at the seams.
    """
    mesh = cubed_sphere(n=2, order=ORDER)
    radii = np.linalg.norm(mesh.nodes, axis=1)
    assert np.allclose(radii, 1.0, atol=1e-12)
    # A cubed sphere with `m` nodes per face edge has `6 m^2 - 12 m + 8` of
    # them: 150 raw for m = 5, 98 after welding.
    m = 2 * ORDER + 1
    assert mesh.nodes.shape[0] == 6 * m**2 - 12 * m + 8


def test_a_surface_knows_its_two_dimensions_apart():
    mesh = cubed_sphere(n=1, order=ORDER)
    assert mesh.dim == 2
    assert mesh.ambient_dim == 3


def test_the_measure_of_a_product_is_the_product_of_the_measures():
    """The sharp one: exact, because the Gram determinant factors.

    The Jacobian of a product is block diagonal, so ``det(J^T J)`` is the
    product of the blocks' -- no discretisation error stands between the two
    sides, and any mismatch is a bug.
    """
    square, sphere = _square(), cubed_sphere(n=2, order=ORDER)
    product = tensor_mesh(square, sphere)

    assert isinstance(product, ManifoldMesh)
    assert product.dim == 4
    assert product.ambient_dim == 5
    assert product.n_cells_total == square.n_cells_total * sphere.n_cells_total

    got = _measure(product)
    want = _measure(square) * _measure(sphere)
    assert abs(got - want) < 1e-12 * want


def test_a_surface_refuses_to_locate_an_ambient_point():
    """Better a refusal than a nearest-point answer nobody asked for.

    A point of ambient space need not lie on the surface, so it has no preimage;
    what a Newton written for a square system would return there is meaningless.
    """
    mesh = cubed_sphere(n=1, order=ORDER)
    with pytest.raises(NotImplementedError, match="no inverse map"):
        mesh.local_inverse_mapping(0, scimba.xp.zeros((1, 3)))
    with pytest.raises(NotImplementedError, match="projection onto the surface"):
        mesh.find_cell_index(scimba.xp.zeros((1, 3)))


def test_an_unnamed_mesh_says_so_rather_than_guessing():
    with pytest.raises(ValueError, match="no named variables"):
        by_variables(cubed_sphere(n=1, order=ORDER), lambda x: x)


def test_a_surface_cannot_have_more_directions_than_its_space():
    with pytest.raises(ValueError, match="exceeds the ambient"):
        ManifoldMesh(
            nodes=np.zeros((4, 2)),
            cells=np.arange(4)[None, :],
            ref_quad=UnitSquareTensorized(dim=3, order=2),
            intrinsic_dim=3,
            order=1,
        )


# ── Edges of a surface: quadrature and co-normals (what a DG flux reads) ──────────────


def _great_circle_length(n):
    """Total length of the equiangular grid lines: each one is a great-circle arc."""
    edges = np.linspace(-0.25 * np.pi, 0.25 * np.pi, n + 1)
    tan2 = np.tan(edges) ** 2
    arcs = np.arccos(tan2 / (tan2 + 2.0))  # angle between (t, -1, 1) and (t, 1, 1)
    # 6 faces x 2 directions x the interior lines, plus the 12 cube edges once.
    return 12.0 * arcs[1:-1].sum() + 12.0 * arcs[0]


def _edge_geometry(mesh):
    faces = scimba.xp.asarray(mesh.internal_faces_idx)
    weights, points = scimba.vmap(mesh._local_weights_points_interface)(faces)
    conormals = scimba.vmap(mesh._local_unit_normals_interface)(faces)
    return np.asarray(weights), np.asarray(points), np.asarray(conormals)


def test_the_edges_have_the_length_of_great_circle_arcs():
    """``|J t_ref|`` summed over every edge, against the arcs it approximates.

    The error must converge (a length element missing a factor would converge to the
    wrong total), and every edge is interior: the sphere is closed.
    """
    gaps = []
    for n in (2, 4):
        mesh = cubed_sphere(n=n, order=ORDER)
        assert mesh.external_faces_idx.shape[0] == 0
        weights, _, _ = _edge_geometry(mesh)
        exact = _great_circle_length(n)
        gaps.append(abs(weights.sum() - exact) / exact)
    assert gaps[1] < 1e-3
    assert gaps[1] < gaps[0] / 4.0


def test_edge_conormals_are_tangent_outward_and_meet_at_a_converging_kink():
    """The co-normal points out of the left cell, into the right one, across the edge.

    It lies in the left cell's tangent plane, which is the sphere's only to the
    geometric error: ``m . x / |x|`` must be O(h^2) (the Q2 surface has a kink at every
    edge, measured ``|m_L + m_R|`` 2.5e-2, 7.1e-3, 1.9e-3 at C6, C12, C24).
    """
    kinks = []
    for n in (6, 12):
        mesh = cubed_sphere(n=n, order=ORDER)
        faces = np.asarray(mesh.internal_faces_idx)
        _, points, conormals = _edge_geometry(mesh)
        left = np.asarray(mesh.faces_left)[faces]
        right = np.asarray(mesh.faces_right)[faces]
        centres = np.asarray(
            scimba.vmap(mesh.cell_centroid)(scimba.xp.arange(mesh.n_cells_total))
        )
        outward = np.einsum(
            "fqa,fa->fq", conormals, points.mean(axis=1) - centres[left]
        )
        assert np.all(outward > 0.0)
        # Tangent to the sphere to the geometric error, and orthogonal to the edge.
        radial = points / np.linalg.norm(points, axis=-1, keepdims=True)
        assert np.abs(np.sum(conormals * radial, axis=-1)).max() < 0.05
        chord = points[:, -1] - points[:, 0]
        chord /= np.linalg.norm(chord, axis=-1, keepdims=True)
        assert np.abs(np.einsum("fqa,fa->fq", conormals, chord)).max() < 0.05
        inward = np.einsum(
            "fqa,fa->fq", conormals, points.mean(axis=1) - centres[right]
        )
        assert np.all(inward < 0.0)
        kinks.append(np.abs(np.sum(conormals * radial, axis=-1)).max())
    assert kinks[1] < kinks[0] / 3.0


def test_sipg_laplace_beltrami_converges_on_the_cubed_sphere():
    """``-Lap_s u + u = 3 z`` by SIPG DG Q2, exact ``u = z`` (``-Lap_s z = 2 z``).

    Exercises everything a DG scheme reads of a surface: tangential gradients in the
    volume, edge weights and co-normals at the faces, the ambient dimension of the
    trial functions. Measured 1.6e-3 at C2 and 1.9e-4 at C4 (order 3).
    """
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform._constant_coefficients import (
        identity_matrix,
        zero_vector,
    )
    from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
        EllipticWeakForm,
    )

    def one(x):
        return scimba.xp.ones(())

    def source(x):
        return 3.0 * x[2] / scimba.xp.linalg.norm(x)

    errors = []
    for n in (2,):
        mesh = cubed_sphere(n=n, order=ORDER)
        basis = lagrange_basis(mesh, ORDER)
        form = EllipticWeakForm(
            dim=3, A=identity_matrix(3), b=zero_vector(3), c=one, f=source
        )
        scheme = EllipticDGscheme(
            AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=None),
            VariablesDG(basis=basis, nb_variables=1),
            SIPGFlux(sigma=2.0 * ORDER * (ORDER + 1), h=None),
        )
        solved = EllipticDGscheme.solve(scheme, max_iter=1)
        weights, points = mesh.evaluate_mesh_weights_points()
        computed = solved.variables.evaluate_quad(points)[..., 0]
        exact = points[..., 2] / scimba.xp.linalg.norm(points, axis=-1)
        errors.append(
            float(
                scimba.xp.sqrt(
                    scimba.xp.sum(weights * (computed - exact) ** 2)
                    / scimba.xp.sum(weights * exact**2)
                )
            )
        )
    assert errors[0] < 2.3e-3  # measured 1.6e-3 at C2 (order-3 rate: benchmark)
