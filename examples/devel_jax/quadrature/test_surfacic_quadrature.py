import jax
import jax.numpy as jnp
import numpy as np

from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping


def test_surfacic_points_on_faces_1d():
    """
    Test that 1D surfacic quadrature places its points on the boundary of [0,1].
    In 1D there are 2 faces (the two endpoints x=0 and x=1), each with a single
    quadrature point (order^0 = 1) and weight 1 (the 0D measure).
    """
    print("\n--- Testing 1D Surfacic Quadrature Structure ---")

    order = 3
    quad = UnitSquareTensorized(dim=1, order=order)

    assert quad.surfacic_points.shape == (2, 1, 1)
    assert quad.surfacic_weights.shape == (2, 1)

    # Face 0: x=0  /  Face 1: x=1
    assert jnp.allclose(quad.surfacic_points[0], jnp.array([[0.0]]))
    assert jnp.allclose(quad.surfacic_points[1], jnp.array([[1.0]]))

    # 0D measure = 1 for both faces
    assert jnp.allclose(quad.surfacic_weights[0], jnp.array([1.0]))
    assert jnp.allclose(quad.surfacic_weights[1], jnp.array([1.0]))

    print("[OK] 1D surfacic quadrature: points at x=0 and x=1, weights = 1.")


def test_surfacic_points_on_faces_2d():
    """
    Test that 2D surfacic quadrature places points on the four edges of [0,1]^2.

    Face ordering (by construction in UnitSquareTensorized._make_ref_surfacic_quad):
        face 0 : x = 0 (dim_idx=0, fixed_val=0)
        face 1 : x = 1 (dim_idx=0, fixed_val=1)
        face 2 : y = 0 (dim_idx=1, fixed_val=0)
        face 3 : y = 1 (dim_idx=1, fixed_val=1)
    """
    print("\n--- Testing 2D Surfacic Quadrature Structure ---")

    order = 3
    quad = UnitSquareTensorized(dim=2, order=order)

    assert quad.surfacic_points.shape == (4, order, 2)
    assert quad.surfacic_weights.shape == (4, order)

    # x-component is 0 on face 0, 1 on face 1
    assert jnp.allclose(quad.surfacic_points[0, :, 0], 0.0)
    assert jnp.allclose(quad.surfacic_points[1, :, 0], 1.0)

    # y-component is 0 on face 2, 1 on face 3
    assert jnp.allclose(quad.surfacic_points[2, :, 1], 0.0)
    assert jnp.allclose(quad.surfacic_points[3, :, 1], 1.0)

    # All surfacic points lie in [0, 1]^2
    assert jnp.all(quad.surfacic_points >= 0.0)
    assert jnp.all(quad.surfacic_points <= 1.0)

    # Each edge has 1D measure 1: weights on each face sum to 1
    for k in range(4):
        assert jnp.allclose(jnp.sum(quad.surfacic_weights[k]), 1.0, atol=1e-12)

    print("[OK] 2D surfacic quadrature: points on all 4 edges, weights sum to 1.")


def test_surfacic_polynomial_integration_1d():
    """
    Test that 1D surfacic quadrature evaluates polynomials at the boundary.

    In 1D the 'surface integral' reduces to point evaluation:
        sum_faces f * w  =  f(0) * 1 + f(1) * 1.
    """
    print("\n--- Testing 1D Surfacic Polynomial Evaluation ---")

    order = 3
    quad = UnitSquareTensorized(dim=1, order=order)

    np.random.seed(7)
    coefs = np.random.randn(6)

    def poly(x):
        return sum(c * x[0] ** i for i, c in enumerate(coefs))

    total = sum(
        jnp.sum(quad.surfacic_weights[k] * jax.vmap(poly)(quad.surfacic_points[k]))
        for k in range(2)
    )
    expected = poly(jnp.array([0.0])) + poly(jnp.array([1.0]))

    assert jnp.allclose(total, expected, atol=1e-12), (
        f"Expected f(0)+f(1)={expected}, got {total}"
    )

    print("[OK] 1D surfacic quadrature gives f(0) + f(1).")


def test_surfacic_polynomial_integration_2d():
    """
    Test that 2D surfacic quadrature integrates polynomials exactly on each edge.

    An n-point Gauss rule integrates polynomials of degree <= 2n-1 exactly.
    We integrate f(t) = sum_i c_i * t^i over the tangential coordinate t in [0,1].
    """
    print("\n--- Testing 2D Surfacic Polynomial Integration ---")

    order = 3
    degree = 2 * order - 1
    quad = UnitSquareTensorized(dim=2, order=order)

    np.random.seed(42)
    coefs = np.random.randn(degree + 1)

    def poly_y(x):
        # integrate along the y-direction
        return sum(c * x[1] ** i for i, c in enumerate(coefs))

    def poly_x(x):
        # integrate along the x-direction
        return sum(c * x[0] ** i for i, c in enumerate(coefs))

    exact = sum(c / (i + 1) for i, c in enumerate(coefs))

    # Face 0 (x=0) and face 1 (x=1): tangential direction is y
    for k in range(2):
        val = jnp.sum(
            quad.surfacic_weights[k] * jax.vmap(poly_y)(quad.surfacic_points[k])
        )
        assert jnp.allclose(val, exact, rtol=1e-12, atol=1e-12), (
            f"Face {k} (x={'0' if k == 0 else '1'}): expected {exact}, got {val}"
        )

    # Face 2 (y=0) and face 3 (y=1): tangential direction is x
    for k in range(2, 4):
        val = jnp.sum(
            quad.surfacic_weights[k] * jax.vmap(poly_x)(quad.surfacic_points[k])
        )
        assert jnp.allclose(val, exact, rtol=1e-12, atol=1e-12), (
            f"Face {k} (y={'0' if k == 2 else '1'}): expected {exact}, got {val}"
        )

    print(
        f"[OK] 2D surfacic Gauss order {order} integrates degree {degree} polynomial exactly on all 4 faces."
    )


def test_mesh_boundary_measure_1d():
    """
    Test that summing all external face quadrature weights over a 1D mesh with
    identity mapping gives 2 (the two boundary endpoints each with 0D measure = 1).
    """
    print("\n--- Testing 1D Mesh Boundary Measure ---")

    id_map = InvertibleFunction(lambda x: x, lambda y: y)
    mesh = Mesh(
        dim=1,
        n_cells=(4,),
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=Mapping([id_map]),
    )

    total_w = sum(
        jnp.sum(mesh._local_weights_points_interface(int(f))[0])
        for f in mesh.external_faces_idx
    )

    assert jnp.allclose(total_w, 2.0, atol=1e-12), (
        f"Expected boundary measure 2, got {total_w}"
    )

    print("[OK] 1D mesh boundary measure = 2 (two endpoints).")


def test_mesh_boundary_measure_2d():
    """
    Test that summing all external face quadrature weights over a 2D mesh on [0,1]^2
    with identity mapping gives 4 (the perimeter of the unit square).
    """
    print("\n--- Testing 2D Mesh Boundary Measure ---")

    id_map = InvertibleFunction(lambda x: x, lambda y: y)
    mesh = Mesh(
        dim=2,
        n_cells=(3, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping([id_map]),
    )

    total_w = sum(
        jnp.sum(mesh._local_weights_points_interface(int(f))[0])
        for f in mesh.external_faces_idx
    )

    assert jnp.allclose(total_w, 4.0, atol=1e-12), (
        f"Expected perimeter 4, got {total_w}"
    )

    print("[OK] 2D mesh boundary measure = 4 (perimeter of unit square).")


def test_mesh_boundary_polynomial_integration_2d():
    """
    Test numerical integration of a polynomial over one boundary face of a 2D mesh
    on [0,1]^2 with identity mapping.

    Integral of f(y) = sum_i c_i * y^i over y in [0,1] should be exact for
    degree <= 2*order - 1.
    """
    print("\n--- Testing 2D Mesh Boundary Polynomial Integration ---")

    order = 3
    degree = 2 * order - 1

    id_map = InvertibleFunction(lambda x: x, lambda y: y)
    mesh = Mesh(
        dim=2,
        n_cells=(3, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=order),
        mapping=Mapping([id_map]),
    )

    np.random.seed(0)
    coefs = np.random.randn(degree + 1)

    def poly(x):
        # f depends only on x[1] = y
        return sum(c * x[1] ** i for i, c in enumerate(coefs))

    # Identify the x=0 boundary faces (face_type=0, multi-index [:,0]==0)
    ext_faces = mesh.external_faces_idx
    midx, ftypes = mesh._face_fidx_to_face_midx_and_face_type(ext_faces)
    x0_faces = ext_faces[(ftypes == 0) & (midx[:, 0] == 0)]

    quad_integral = sum(
        jnp.sum(
            mesh._local_weights_points_interface(int(f))[0]
            * jax.vmap(poly)(mesh._local_weights_points_interface(int(f))[1])
        )
        for f in x0_faces
    )

    exact_integral = sum(c / (i + 1) for i, c in enumerate(coefs))

    assert jnp.allclose(quad_integral, exact_integral, rtol=1e-12, atol=1e-12), (
        f"x=0 boundary integral error. Expected {exact_integral}, got {quad_integral}"
    )

    print(
        f"[OK] 2D mesh x=0 boundary: Gauss order {order} integrates degree {degree} polynomial exactly."
    )


def test_mesh_boundary_weights_and_points_mapped_1d():
    """
    Test that a 1D mesh mapped to [a, b] places boundary points at a and b,
    and that each boundary face weight equals 1 (the 0D physical measure).

    After the Nanson correction the formula gives:
        w = det_J * ||J^{-T} e_0|| * surf_wts * scale
          = (b-a) * (1/(b-a)) * 1 * 1 = 1

    The 0D boundary of a 1D segment has measure 1 per endpoint regardless
    of the domain length, consistent with the trace interpretation.
    """
    print("\n--- Testing 1D Mapped Mesh Boundary Weights and Points ---")

    a, b = 1.0, 4.0

    def fwd(x):
        return (b - a) * x + a

    def inv(y):
        return (y - a) / (b - a)

    mapping = Mapping([InvertibleFunction(fwd, inv)])
    mesh = Mesh(
        dim=1,
        n_cells=(5,),
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=mapping,
    )

    left_idx, right_idx = (
        int(mesh.external_faces_idx[0]),
        int(mesh.external_faces_idx[1]),
    )
    w_left, x_left = mesh._local_weights_points_interface(left_idx)
    w_right, x_right = mesh._local_weights_points_interface(right_idx)

    # Each boundary face weight = 1 (Nanson factor cancels the stretch)
    assert jnp.allclose(w_left, 1.0, atol=1e-12), (
        f"Left face weight: expected 1, got {w_left}"
    )
    assert jnp.allclose(w_right, 1.0, atol=1e-12), (
        f"Right face weight: expected 1, got {w_right}"
    )

    # Boundary points are at the physical endpoints
    assert jnp.allclose(x_left, jnp.array([[a]]), atol=1e-12), (
        f"Left face point: expected {a}, got {x_left}"
    )
    assert jnp.allclose(x_right, jnp.array([[b]]), atol=1e-12), (
        f"Right face point: expected {b}, got {x_right}"
    )

    print(
        f"[OK] 1D mapped mesh [{a}, {b}]: boundary weights = 1, points at {a} and {b}."
    )


def test_mesh_boundary_polynomial_integration_mapped_2d():
    """
    Test surfacic quadrature over the x=a1 boundary of a 2D mesh mapped to
    [a1, b1] x [a2, b2] with an affine mapping.

    With the Nanson correction the face weights give the correct physical surface
    measure, so integrating f(y) over the x=a1 boundary yields the true 1D
    physical integral:

        sum_j  w_j * f(y_j)  =  integral_{a2}^{b2} f(y) dy

    A Gauss rule of order n integrates polynomials of degree <= 2n - 1 exactly.
    """
    print("\n--- Testing 2D Mapped Mesh Boundary Polynomial Integration ---")

    a1, b1 = 1.0, 4.0  # x range
    a2, b2 = 0.0, 2.0  # y range

    def fwd(x):
        return jnp.array([(b1 - a1) * x[0] + a1, (b2 - a2) * x[1] + a2])

    def inv(y):
        return jnp.array([(y[0] - a1) / (b1 - a1), (y[1] - a2) / (b2 - a2)])

    mapping = Mapping([InvertibleFunction(fwd, inv)])

    order = 3
    degree = 2 * order - 1
    mesh = Mesh(
        dim=2,
        n_cells=(3, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=order),
        mapping=mapping,
    )

    np.random.seed(12)
    coefs = np.random.randn(degree + 1)

    def poly(x):
        # f depends only on x[1] = y (physical coordinate)
        return sum(c * x[1] ** i for i, c in enumerate(coefs))

    def primitive_poly(x):
        # Primitive of f with respect to y, used for expected integral
        return sum(c * x[1] ** (i + 1) / (i + 1) for i, c in enumerate(coefs))

    # Gather x=a1 boundary faces (face_type=0, multi-index [:,0] == 0)
    ext_faces = mesh.external_faces_idx
    midx, ftypes = mesh._face_fidx_to_face_midx_and_face_type(ext_faces)
    x_a1_faces = ext_faces[(ftypes == 0) & (midx[:, 0] == 0)]

    quad_integral = sum(
        jnp.sum(
            mesh._local_weights_points_interface(int(f))[0]
            * jax.vmap(poly)(mesh._local_weights_points_interface(int(f))[1])
        )
        for f in x_a1_faces
    )

    # Expected: integral_{a2}^{b2} poly(y) dy (true physical surface integral)
    expected = primitive_poly(jnp.array([0, b2])) - primitive_poly(jnp.array([0, a2]))

    assert jnp.allclose(quad_integral, expected, rtol=1e-12, atol=1e-12), (
        f"x={a1} boundary integral error. Expected {expected}, got {quad_integral}"
    )

    print(
        f"[OK] 2D mapped mesh x={a1} boundary: degree {degree} polynomial integrated exactly "
        f"(physical integral = integral_{{a2}}^{{b2}} f(y) dy)."
    )


def test_mesh_boundary_normals_are_unit_2d():
    """
    Test that physical unit normals returned by _local_unit_normals_interface have
    unit length on all boundary faces of a 2D mesh.
    """
    print("\n--- Testing 2D Mesh Boundary Normal Unit Length ---")

    id_map = InvertibleFunction(lambda x: x, lambda y: y)
    mesh = Mesh(
        dim=2,
        n_cells=(3, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=3),
        mapping=Mapping([id_map]),
    )

    for fidx in mesh.external_faces_idx:
        normals = mesh._local_unit_normals_interface(int(fidx))  # (n_gauss_surf, 2)
        norms = jnp.linalg.norm(normals, axis=-1)
        assert jnp.allclose(norms, 1.0, atol=1e-12), (
            f"Face {fidx}: normals are not unit. Got norms {norms}"
        )

    print("[OK] All boundary face normals have unit length.")


def test_mesh_boundary_normals_are_unit_3d():
    """
    Test that physical unit normals have unit length on all boundary faces of a
    3D mesh with identity mapping.
    """
    print("\n--- Testing 3D Mesh Boundary Normal Unit Length ---")

    id_map = InvertibleFunction(lambda x: x, lambda y: y)
    mesh = Mesh(
        dim=3,
        n_cells=(2, 3, 2),
        ref_quad=UnitSquareTensorized(dim=3, order=2),
        mapping=Mapping([id_map]),
    )

    for fidx in mesh.external_faces_idx:
        normals = mesh._local_unit_normals_interface(int(fidx))  # (n_gauss_surf, 3)
        norms = jnp.linalg.norm(normals, axis=-1)
        assert jnp.allclose(norms, 1.0, atol=1e-12), (
            f"Face {fidx}: normals are not unit. Got norms {norms}"
        )

    print("[OK] All 3D boundary face normals have unit length.")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)

    test_surfacic_points_on_faces_1d()
    test_surfacic_points_on_faces_2d()
    test_surfacic_polynomial_integration_1d()
    test_surfacic_polynomial_integration_2d()
    test_mesh_boundary_measure_1d()
    test_mesh_boundary_measure_2d()
    test_mesh_boundary_polynomial_integration_2d()
    test_mesh_boundary_weights_and_points_mapped_1d()
    test_mesh_boundary_polynomial_integration_mapped_2d()
    test_mesh_boundary_normals_are_unit_2d()
    test_mesh_boundary_normals_are_unit_3d()

    print("\nAll surfacic quadrature tests passed successfully! ✅")
