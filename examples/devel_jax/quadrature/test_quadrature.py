import jax
import jax.numpy as jnp
import numpy as np

from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping


def test_1d_gauss_legendre_quadrature():
    """
    Test 1D Gauss-Legendre quadrature integration exactness.
    An n-point Gauss quadrature rule integrates polynomials of degree up to 2n - 1 exactly.
    Here our domain is mapped to [0, 1] instead of [-1, 1].
    """
    print("\n--- Testing 1D Gauss-Legendre Quadrature ---")

    # Polynomial: f(x) = c_0 + c_1*x + c_2*x^2 + ... + c_k*x^k
    # We will test order n=3, which should integrate exactly up to degree 5.
    order = 3
    degree = 5  # 2*n - 1

    # Generate random polynomial coefficients
    np.random.seed(42)
    coefs = np.random.randn(degree + 1)

    def poly(x):
        # x is of shape (d,)
        val = 0.0
        for i, c in enumerate(coefs):
            val += c * (x[0] ** i)
        return val

    # Analytical integral of f(x) from 0 to 1
    # \int_0^1 c_i x^i dx = c_i / (i + 1)
    exact_integral = sum(c / (i + 1) for i, c in enumerate(coefs))

    # Quadrature
    quad = UnitSquareTensorized(dim=1, order=order, rule="gauss")

    # Evaluate at quadrature points
    # volumic_points shape: (n_points, dim)
    # volumic_weights shape: (n_points,)
    f_vals = jax.vmap(poly)(quad.volumic_points)
    quad_integral = jnp.sum(quad.volumic_weights * f_vals)

    assert jnp.allclose(quad_integral, exact_integral, rtol=1e-12, atol=1e-12), (
        f"1D Quadrature error. Expected: {exact_integral}, Got: {quad_integral}"
    )

    print(
        f"[OK] 1D Gauss-Legendre order {order} successfully integrated degree {degree} polynomial."
    )


def test_mesh1d_quadrature():
    """
    Test numerical integration over a 1D mesh with multiple cells and a mapping.
    """
    print("\n--- Testing 1D Mesh Integration ---")

    # Let's map [0, 1] to [a, b] = [1, 4]
    a, b = 1.0, 4.0

    # Create an affine mapping x -> (b-a)*x + a
    def mapping_fn(x):
        return (b - a) * x + a

    def inverse_mapping_fn(y):
        return (y - a) / (b - a)

    inv_map = InvertibleFunction(f=mapping_fn, f_inv=inverse_mapping_fn)
    mapping = Mapping(mappings=[inv_map])

    # Create mesh
    dim = 1
    n_cells = 4
    order = 3
    quad = UnitSquareTensorized(dim=dim, order=order)
    mesh = Mesh(dim=dim, n_cells=(n_cells,), ref_quad=quad, mapping=mapping)

    # Get all points and weights
    weights, points = mesh.evaluate_mesh_weights_points()

    # The mesh gives us points per cell: shape (n_cells, n_points, dim)
    # Weights are: shape (n_cells, n_points)

    def poly(x):
        return 3.0 * x[0] ** 2 + 2.0 * x[0] + 1.0

    # Vectorized evaluation over cells and points
    f_vals = jax.vmap(jax.vmap(poly))(points)

    # Integrate: sum the dot product of weights and values over all cells
    quad_integral = jnp.sum(weights * f_vals)

    # Analytically: \int_1^4 (3x^2 + 2x + 1) dx
    # [x^3 + x^2 + x]_1^4
    # (4^3 + 4^2 + 4) - (1^3 + 1^2 + 1)
    # (64 + 16 + 4) - (1 + 1 + 1) = 84 - 3 = 81
    exact_integral = 81.0

    assert jnp.allclose(quad_integral, exact_integral, rtol=1e-12, atol=1e-12), (
        f"Mesh quadrature error. Expected: {exact_integral}, Got: {quad_integral}"
    )

    # Also test area (integral of 1)
    total_length = jnp.sum(weights)
    assert jnp.allclose(total_length, b - a, rtol=1e-12, atol=1e-12), (
        f"Mesh length error. Expected: {b - a}, Got: {total_length}"
    )

    print(
        f"[OK] 1D Mesh ({n_cells} cells) over [{a}, {b}] successfully integrated a quadratic function."
    )


def test_2d_gauss_legendre_quadrature():
    """
    Test 2D Gauss-Legendre quadrature integration exactness on [0,1]^2.

    Using a separable polynomial f(x,y) = p(x) * q(y):
        integral_0^1 integral_0^1 f(x,y) dx dy = (integral_0^1 p dx) * (integral_0^1 q dy)
    An n-point rule integrates polynomials of degree up to 2n-1 exactly in each direction.
    """
    print("\n--- Testing 2D Gauss-Legendre Quadrature ---")

    order = 3
    degree = 2 * order - 1  # = 5

    np.random.seed(13)
    coefs_x = np.random.randn(degree + 1)
    coefs_y = np.random.randn(degree + 1)

    def poly(x):
        px = sum(c * x[0] ** i for i, c in enumerate(coefs_x))
        qy = sum(c * x[1] ** i for i, c in enumerate(coefs_y))
        return px * qy

    exact_x = sum(c / (i + 1) for i, c in enumerate(coefs_x))
    exact_y = sum(c / (i + 1) for i, c in enumerate(coefs_y))
    exact_integral = exact_x * exact_y

    quad = UnitSquareTensorized(dim=2, order=order, rule="gauss")

    f_vals = jax.vmap(poly)(quad.volumic_points)
    quad_integral = jnp.sum(quad.volumic_weights * f_vals)

    assert jnp.allclose(quad_integral, exact_integral, rtol=1e-12, atol=1e-12), (
        f"2D Quadrature error. Expected: {exact_integral}, Got: {quad_integral}"
    )

    print(
        f"[OK] 2D Gauss-Legendre order {order} integrated degree {degree} separable polynomial exactly."
    )


def test_mesh2d_quadrature():
    """
    Test numerical integration over a 2D mesh with multiple cells and an affine mapping.

    Domain: [1,4] x [0,2] via mapping [0,1]^2 -> [a1,b1] x [a2,b2].
    Integrand: f(x,y) = (3x^2 + 2x + 1) * (y^2 + 1).

    Exact integral (separable):
        integral_1^4 (3x^2 + 2x + 1) dx = [x^3 + x^2 + x]_1^4 = 84 - 3 = 81
        integral_0^2 (y^2 + 1) dy = [y^3/3 + y]_0^2 = 8/3 + 2 = 14/3
        Total = 81 * 14/3 = 378
    """
    print("\n--- Testing 2D Mesh Integration ---")

    a1, b1 = 1.0, 4.0
    a2, b2 = 0.0, 2.0

    def fwd(x):
        return jnp.array([(b1 - a1) * x[0] + a1, (b2 - a2) * x[1] + a2])

    def inv(y):
        return jnp.array([(y[0] - a1) / (b1 - a1), (y[1] - a2) / (b2 - a2)])

    mapping = Mapping([InvertibleFunction(fwd, inv)])

    order = 3
    mesh = Mesh(
        dim=2,
        n_cells=(3, 4),
        ref_quad=UnitSquareTensorized(dim=2, order=order),
        mapping=mapping,
    )

    weights, points = mesh.evaluate_mesh_weights_points()

    def poly(x):
        px = 3.0 * x[0] ** 2 + 2.0 * x[0] + 1.0
        qy = x[1] ** 2 + 1.0
        return px * qy

    f_vals = jax.vmap(jax.vmap(poly))(points)
    quad_integral = jnp.sum(weights * f_vals)

    exact_integral = 81.0 * (14.0 / 3.0)  # 378

    assert jnp.allclose(quad_integral, exact_integral, rtol=1e-12, atol=1e-12), (
        f"Mesh2D Quadrature error. Expected: {exact_integral}, Got: {quad_integral}"
    )

    area = jnp.sum(weights)
    assert jnp.allclose(area, (b1 - a1) * (b2 - a2), rtol=1e-12, atol=1e-12), (
        f"Mesh2D area error. Expected: {(b1 - a1) * (b2 - a2)}, Got: {area}"
    )

    print(
        f"[OK] 2D Mesh (3x4 cells) over [{a1},{b1}]x[{a2},{b2}] integrated "
        f"f(x,y) = (3x^2+2x+1)*(y^2+1) exactly (result = {float(quad_integral):.6f})."
    )


def test_mesh3d_quadrature():
    """
    Test numerical integration over a 3D mesh with multiple cells and an affine mapping.

    Domain: [1,2] x [0,3] x [-1,1] via mapping [0,1]^3 -> [a1,b1] x [a2,b2] x [a3,b3].
    Integrand: f(x,y,z) = x^2 * y * (z^2 + 1) (separable in x, y, z).

    Exact integral:
        integral_1^2 x^2 dx = [x^3/3]_1^2 = 7/3
        integral_0^3 y dy   = [y^2/2]_0^3 = 9/2
        integral_{-1}^1 (z^2+1) dz = [z^3/3+z]_{-1}^1 = 8/3
        Total = 7/3 * 9/2 * 8/3 = 28
    """
    print("\n--- Testing 3D Mesh Integration ---")

    a1, b1 = 1.0, 2.0
    a2, b2 = 0.0, 3.0
    a3, b3 = -1.0, 1.0

    def fwd(x):
        return jnp.array(
            [
                (b1 - a1) * x[0] + a1,
                (b2 - a2) * x[1] + a2,
                (b3 - a3) * x[2] + a3,
            ]
        )

    def inv(y):
        return jnp.array(
            [
                (y[0] - a1) / (b1 - a1),
                (y[1] - a2) / (b2 - a2),
                (y[2] - a3) / (b3 - a3),
            ]
        )

    mapping = Mapping([InvertibleFunction(fwd, inv)])

    order = 3
    mesh = Mesh(
        dim=3,
        n_cells=(2, 3, 2),
        ref_quad=UnitSquareTensorized(dim=3, order=order),
        mapping=mapping,
    )

    weights, points = mesh.evaluate_mesh_weights_points()

    def f(x):
        return x[0] ** 2 * x[1] * (x[2] ** 2 + 1.0)

    f_vals = jax.vmap(jax.vmap(f))(points)
    quad_integral = jnp.sum(weights * f_vals)

    exact_integral = (7.0 / 3.0) * (9.0 / 2.0) * (8.0 / 3.0)  # 28

    assert jnp.allclose(quad_integral, exact_integral, rtol=1e-12, atol=1e-12), (
        f"Mesh3D Quadrature error. Expected: {exact_integral}, Got: {quad_integral}"
    )

    volume = jnp.sum(weights)
    expected_volume = (b1 - a1) * (b2 - a2) * (b3 - a3)
    assert jnp.allclose(volume, expected_volume, rtol=1e-12, atol=1e-12), (
        f"Mesh3D volume error. Expected: {expected_volume}, Got: {volume}"
    )

    print(
        f"[OK] 3D Mesh (2x3x2 cells) over [{a1},{b1}]x[{a2},{b2}]x[{a3},{b3}] "
        f"integrated f(x,y,z) = x^2*y*(z^2+1) exactly (result = {float(quad_integral):.6f})."
    )


if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)

    test_1d_gauss_legendre_quadrature()
    test_mesh1d_quadrature()
    test_2d_gauss_legendre_quadrature()
    test_mesh2d_quadrature()
    test_mesh3d_quadrature()
    print("\nAll tests passed successfully! ✅")
