import jax
import pytest

import scimba
from scimba_jax.domains.domain_mapping import DomainMapping

jax.config.update("jax_enable_x64", True)

N_COLLOC = 10

center = scimba.xp.array([1.0, 1.0], dtype=scimba.xp.float64)
radius = 0.5


def map_circle(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return (
        center
        + scimba.xp.concatenate([scimba.xp.cos(theta), scimba.xp.sin(theta)], axis=-1)
        * radius
    )


def jac_circle(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    return (
        scimba.xp.concatenate([-scimba.xp.sin(x), scimba.xp.cos(x)], axis=-1) * radius
    )[:, None]


def inv_circle(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    y = (x - center) / radius
    theta = scimba.xp.arctan2(y[1], y[0])[None]
    theta = scimba.xp.where(theta < 0, theta + 2 * scimba.xp.pi, theta)
    return theta


def jacobian_inv_circle(point: scimba.xp.ndarray) -> scimba.xp.ndarray:
    translated_point = point - center
    x_translated = translated_point[0]
    y_translated = translated_point[1]

    dtheta_dx = -y_translated / (radius**2)
    dtheta_dy = x_translated / (radius**2)

    return scimba.xp.stack([dtheta_dx, dtheta_dy], axis=-1)[None, :]


def test_circle_inv_circle():
    key = scimba.random.key(0)
    keytheta, key = scimba.random.split(key, 2)
    thetas = scimba.random.uniform(
        keytheta, shape=(N_COLLOC, 1), minval=0.0, maxval=2.0 * scimba.xp.pi
    )

    assert all(
        scimba.xp.allclose(inv_circle(map_circle(thetas)[i]), thetas[i])
        for i in range(len(thetas))
    )


def test_init():
    key = scimba.random.key(0)
    keytheta, key = scimba.random.split(key, 2)
    thetas = scimba.random.uniform(
        keytheta, shape=(N_COLLOC, 1), minval=0.0, maxval=2.0 * scimba.xp.pi
    )

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, None, None, None)

    assert circle.from_dim == 1
    assert circle.to_dim == 2
    assert circle.jac is None
    assert circle.inv is None
    assert circle.jac_inv is None
    assert not circle.is_invertible

    points_on_circle = circle.evaluate(thetas)
    jac_points_on_circle = circle.evaluate_jacobian(thetas)
    point_on_circle = circle.evaluate_pointwise(thetas[0])
    jac_point_on_circle = circle.evaluate_jacobian_pointwise(thetas[0])
    #
    assert points_on_circle.shape == (N_COLLOC, 2)
    assert jac_points_on_circle.shape == (N_COLLOC, 2, 1)
    assert point_on_circle.shape == (2,)
    assert jac_point_on_circle.shape == (2, 1)
    assert all(
        scimba.xp.allclose(jac_points_on_circle[i], jac_circle(thetas[i]))
        for i in range(len(thetas))
    )

    with pytest.raises(ValueError):
        circle.evaluate_inverse(points_on_circle)

    with pytest.raises(ValueError):
        circle.evaluate_inverse_pointwise(points_on_circle[0])

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, jac_circle, None, None)

    assert circle.jac is not None
    assert circle.inv is None
    assert circle.jac_inv is None
    assert not circle.is_invertible

    jac_points_on_circle = circle.evaluate_jacobian(thetas)
    jac_point_on_circle = circle.evaluate_jacobian_pointwise(thetas[0])
    #
    assert jac_points_on_circle.shape == (N_COLLOC, 2, 1)
    assert jac_point_on_circle.shape == (2, 1)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, jac_circle, inv_circle, None)

    assert circle.jac is not None
    assert circle.inv is not None
    assert circle.jac_inv is None
    assert circle.is_invertible

    points_on_circle = circle.evaluate(thetas)
    recovered_thetas = circle.evaluate_inverse(points_on_circle)
    jacobian_recovered_thetas = circle.evaluate_jacobian_inverse(points_on_circle)
    point_on_circle = circle.evaluate_pointwise(thetas[0])
    recovered_theta = circle.evaluate_inverse_pointwise(point_on_circle)
    jacobian_recovered_theta = circle.evaluate_jacobian_inverse_pointwise(
        point_on_circle
    )
    assert scimba.xp.allclose(recovered_thetas, thetas)
    assert scimba.xp.allclose(recovered_theta, thetas[0])
    assert scimba.xp.allclose(
        jacobian_recovered_theta, jacobian_inv_circle(point_on_circle)
    )
    assert all(
        scimba.xp.allclose(
            jacobian_recovered_thetas[i], jacobian_inv_circle(points_on_circle[i])
        )
        for i in range(len(thetas))
    )

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(
        1, 2, map_circle, jac_circle, inv_circle, jacobian_inv_circle
    )

    assert circle.jac is not None
    assert circle.inv is not None
    assert circle.jac_inv is not None
    assert circle.is_invertible

    points_on_circle = circle.evaluate(thetas)
    recovered_thetas = circle.evaluate_inverse(points_on_circle)
    jacobian_recovered_thetas = circle.evaluate_jacobian_inverse(points_on_circle)
    point_on_circle = circle.evaluate_pointwise(thetas[0])
    recovered_theta = circle.evaluate_inverse_pointwise(point_on_circle)
    jacobian_recovered_theta = circle.evaluate_jacobian_inverse_pointwise(
        point_on_circle
    )
    assert scimba.xp.allclose(recovered_thetas, thetas)
    assert scimba.xp.allclose(recovered_theta, thetas[0])
    assert scimba.xp.allclose(
        jacobian_recovered_theta, jacobian_inv_circle(point_on_circle)
    )
    assert all(
        scimba.xp.allclose(
            jacobian_recovered_thetas[i], jacobian_inv_circle(points_on_circle[i])
        )
        for i in range(len(thetas))
    )


def test_compose_error():
    circle1 = DomainMapping(1, 2, map_circle, None, None, None)
    circle2 = DomainMapping(1, 2, map_circle, None, None, None)

    with pytest.raises(ValueError):
        DomainMapping.compose(circle1, circle2)


def test_compose():
    key = scimba.random.key(0)
    keytheta, key = scimba.random.split(key, 2)
    thetas = scimba.random.uniform(
        keytheta, shape=(N_COLLOC, 1), minval=0.0, maxval=2.0 * scimba.xp.pi
    )

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, None, None, None)
    inverse_circle = DomainMapping(2, 1, inv_circle, None, None, None)

    identity = DomainMapping.compose(circle, inverse_circle)

    assert identity.from_dim == circle.from_dim
    assert identity.to_dim == inverse_circle.to_dim
    assert identity.jac is None
    assert identity.inv is None
    assert identity.jac_inv is None
    assert not identity.is_invertible

    theta_ = identity(thetas)
    assert scimba.xp.allclose(theta_, thetas)
    jac_theta_ = identity.evaluate_jacobian(thetas)
    assert scimba.xp.allclose(jac_theta_, scimba.xp.ones_like(jac_theta_))

    identity = DomainMapping.compose(inverse_circle, circle)

    assert identity.from_dim == inverse_circle.from_dim
    assert identity.to_dim == circle.to_dim
    assert identity.jac is None
    assert identity.inv is None
    assert identity.jac_inv is None
    assert not identity.is_invertible

    points = circle.evaluate(thetas)

    points_ = identity(points)
    assert scimba.xp.allclose(points_, points)
    jac_points_ = identity.evaluate_jacobian(points)
    assert jac_points_.shape == (N_COLLOC, 2, 2)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, jac_circle, inv_circle, None)
    inverse_circle = DomainMapping(2, 1, inv_circle, None, None, None)

    identity = DomainMapping.compose(circle, inverse_circle)

    assert identity.from_dim == circle.from_dim
    assert identity.to_dim == inverse_circle.to_dim
    assert identity.jac is None
    assert identity.inv is None
    assert identity.jac_inv is None
    assert not identity.is_invertible

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(
        1, 2, map_circle, jac_circle, inv_circle, jacobian_inv_circle
    )
    inverse_circle = DomainMapping(
        2, 1, inv_circle, jacobian_inv_circle, map_circle, jac_circle
    )

    identity = DomainMapping.compose(circle, inverse_circle)

    assert identity.from_dim == circle.from_dim
    assert identity.to_dim == inverse_circle.to_dim
    assert identity.jac is not None
    assert identity.inv is not None
    assert identity.jac_inv is not None
    assert identity.is_invertible

    theta_ = identity(thetas)
    assert scimba.xp.allclose(theta_, thetas)
    jac_theta_ = identity.evaluate_jacobian(thetas)
    assert scimba.xp.allclose(jac_theta_, scimba.xp.ones_like(jac_theta_))
    inv_theta_ = identity.evaluate_inverse(thetas)
    assert scimba.xp.allclose(inv_theta_, thetas)
    jac_inv_theta_ = identity.evaluate_jacobian_inverse(thetas)
    assert scimba.xp.allclose(jac_inv_theta_, scimba.xp.ones_like(jac_inv_theta_))

    identity = DomainMapping.compose(inverse_circle, circle)

    assert identity.from_dim == inverse_circle.from_dim
    assert identity.to_dim == circle.to_dim
    assert identity.jac is not None
    assert identity.inv is not None
    assert identity.jac_inv is not None
    assert identity.is_invertible

    points = circle.evaluate(thetas)

    points_ = identity(points)
    assert scimba.xp.allclose(points_, points)
    jac_points_ = identity.evaluate_jacobian(points)
    assert jac_points_.shape == (N_COLLOC, 2, 2)
    inv_points_ = identity.evaluate_inverse(points)
    assert scimba.xp.allclose(inv_points_, points)
    jac_inv_points_ = identity.evaluate_jacobian_inverse(points)
    assert jac_inv_points_.shape == (N_COLLOC, 2, 2)


def test_invert():
    key = scimba.random.key(0)
    keytheta, key = scimba.random.split(key, 2)
    thetas = scimba.random.uniform(
        keytheta, shape=(N_COLLOC, 1), minval=0.0, maxval=2.0 * scimba.xp.pi
    )

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, None, None, None)

    with pytest.raises(ValueError):
        DomainMapping.invert(circle)

    # %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    circle = DomainMapping(1, 2, map_circle, None, inv_circle, None)

    invert_circle = DomainMapping.invert(circle)

    assert invert_circle.from_dim == circle.to_dim
    assert invert_circle.to_dim == circle.from_dim
    assert invert_circle.jac is None
    assert invert_circle.inv is not None
    assert invert_circle.jac_inv is None
    assert invert_circle.is_invertible

    points = circle.evaluate(thetas)
    thetas_ = invert_circle(points)
    assert scimba.xp.allclose(thetas_, thetas)


def test_circle():
    with pytest.raises(ValueError):
        DomainMapping.circle(scimba.xp.array([0.0, 1.0, 2.0]), radius)

    circle = DomainMapping.circle(center, radius)

    assert circle.from_dim == 1
    assert circle.to_dim == 2
    assert circle.jac is not None
    assert circle.inv is None
    assert circle.jac_inv is None
    assert not circle.is_invertible

    key = scimba.random.key(0)
    keytheta, key = scimba.random.split(key, 2)
    thetas = scimba.random.uniform(
        keytheta, shape=(N_COLLOC, 1), minval=0.0, maxval=2.0 * scimba.xp.pi
    )

    points = circle(thetas)
    assert scimba.xp.allclose(
        scimba.xp.sum((points - center) ** 2, axis=-1),
        scimba.xp.ones(N_COLLOC) * (radius**2),
    )
    jac_points = circle.evaluate_jacobian(thetas)
    assert jac_points.shape == (N_COLLOC, 2, 1)


def test_sphere():
    with pytest.raises(ValueError):
        DomainMapping.sphere(scimba.xp.array([1.0, 2.0]), radius)

    center_sphere = scimba.xp.array([1.0, 2.0, 3.0])
    sphere = DomainMapping.sphere(center_sphere, radius)

    assert sphere.from_dim == 2
    assert sphere.to_dim == 3
    assert sphere.jac is not None
    assert sphere.inv is None
    assert sphere.jac_inv is None
    assert not sphere.is_invertible

    key = scimba.random.key(0)
    keyphi, keyrho, key = scimba.random.split(key, 3)
    phi = scimba.random.uniform(
        keyphi, shape=(N_COLLOC, 1), minval=0.0, maxval=2.0 * scimba.xp.pi
    )
    rho = scimba.random.uniform(
        keyrho, shape=(N_COLLOC, 1), minval=0.0, maxval=scimba.xp.pi
    )
    phirhos = scimba.xp.concatenate((phi, rho), axis=-1)

    points = sphere(phirhos)
    assert scimba.xp.allclose(
        scimba.xp.sum((points - center_sphere) ** 2, axis=-1),
        scimba.xp.ones(N_COLLOC) * (radius**2),
    )
    jac_points = sphere.evaluate_jacobian(phirhos)
    assert jac_points.shape == (N_COLLOC, 3, 2)


def test_n_sphere_error():
    with pytest.raises(ValueError):
        DomainMapping.n_sphere(scimba.xp.array([[1.0, 2.0]]), radius)

    with pytest.raises(ValueError):
        DomainMapping.n_sphere(scimba.xp.array([1.0]), radius)


def test_segment():
    with pytest.raises(ValueError):
        DomainMapping.segment(scimba.xp.array([1.0, 2.0]), scimba.xp.array([1.0]))

    pt1 = scimba.xp.array([3.0, 3])
    pt2 = scimba.xp.array([6.0, 0.0])
    segment = DomainMapping.segment(pt1, pt2)

    assert segment.from_dim == 1
    assert segment.to_dim == 2
    assert segment.jac is not None
    assert segment.inv is not None
    assert segment.jac_inv is None
    assert segment.is_invertible

    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 1), minval=0.0, maxval=1.0)

    y = segment(x)
    jac_y = segment.evaluate_jacobian(x)
    assert y.shape == (N_COLLOC, 2)
    assert jac_y.shape == (N_COLLOC, 2, 1)

    test = scimba.vmap(scimba.jacfwd(segment.map))
    assert scimba.xp.allclose(jac_y, test(x))

    x_ = segment.evaluate_inverse(y)
    assert x_.shape == x.shape
    assert scimba.xp.allclose(x_, x)

    dx = segment.evaluate_jacobian_inverse(y)
    assert dx.shape == (N_COLLOC, 1, 2)


def test_rectangle():
    origin = scimba.xp.array([1.0, 1.0, 0.0])

    with pytest.raises(ValueError):
        DomainMapping.rectangle(
            origin, scimba.xp.array([1.0, 2.0, 0.0]), scimba.xp.array([1.0])
        )

    with pytest.raises(ValueError):
        DomainMapping.rectangle(
            origin, scimba.xp.array([1.0, 2.0, 0.0]), scimba.xp.array([1.0, 1.0, 0.0])
        )

    x_dir = scimba.xp.array([1.0, 2.0, 0.0])
    y_dir = scimba.xp.array([-2.0, 1.0, 0.0])

    rectangle = DomainMapping.rectangle(origin, x_dir, y_dir)

    assert rectangle.from_dim == 2
    assert rectangle.to_dim == 3
    assert rectangle.jac is not None
    assert rectangle.inv is None
    assert rectangle.jac_inv is None
    assert not rectangle.is_invertible

    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 2), minval=0.0, maxval=1.0)

    y = rectangle(x)
    jac_y = rectangle.evaluate_jacobian(x)
    assert y.shape == (N_COLLOC, 3)
    assert jac_y.shape == (N_COLLOC, 3, 2)

    test = scimba.vmap(scimba.jacfwd(rectangle.map))
    assert scimba.xp.allclose(jac_y, test(x))


def test_hypersquare(to_dim=3):
    origin = scimba.xp.ones((to_dim,))

    basis = scimba.xp.eye(to_dim)
    with pytest.raises(ValueError, match="basis must have shape"):
        DomainMapping.hypersquare(origin, basis)

    basis = scimba.xp.ones((to_dim, to_dim))[:-1, ...]
    with pytest.raises(
        ValueError, match="basis must be a family of orthogonal vectors"
    ):
        DomainMapping.hypersquare(origin, basis)

    basis = scimba.xp.eye(to_dim)[:-1, ...]
    hypersquare = DomainMapping.hypersquare(origin, basis)

    assert hypersquare.from_dim == to_dim - 1
    assert hypersquare.to_dim == to_dim
    assert hypersquare.jac is not None
    assert hypersquare.inv is None
    assert hypersquare.jac_inv is None
    assert not hypersquare.is_invertible

    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(
        keyx, shape=(N_COLLOC, to_dim - 1), minval=0.0, maxval=1.0
    )

    y = hypersquare(x)
    jac_y = hypersquare.evaluate_jacobian(x)
    assert y.shape == (N_COLLOC, to_dim)
    assert jac_y.shape == (N_COLLOC, to_dim, to_dim - 1)

    test = scimba.vmap(scimba.jacfwd(hypersquare.map))
    assert scimba.xp.allclose(jac_y, test(x))


def test_rot_2d():
    center = scimba.xp.array([1.0, 1.0])
    angle = scimba.xp.pi / 3

    rot = DomainMapping.rot_2d(angle, center)

    assert rot.from_dim == 2
    assert rot.to_dim == 2
    assert rot.jac is not None
    assert rot.inv is not None
    assert rot.jac_inv is not None
    assert rot.is_invertible

    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 2), minval=0.0, maxval=1.0)

    test = scimba.vmap(scimba.jacfwd(rot.map))
    inv_test = scimba.vmap(scimba.jacfwd(rot.inv))

    y = rot(x)
    assert y.shape == x.shape
    x_ = rot.evaluate_inverse(y)
    assert x_.shape == y.shape
    assert scimba.xp.allclose(x_, x)

    jac_y = rot.evaluate_jacobian(x)
    assert jac_y.shape == (N_COLLOC, 2, 2)
    assert scimba.xp.allclose(jac_y, test(x))

    jac_y = rot.evaluate_jacobian_inverse(x)
    assert jac_y.shape == (N_COLLOC, 2, 2)
    assert scimba.xp.allclose(jac_y, inv_test(x))


def test_rot_3d():
    axis = scimba.xp.array([1.0, 1.0, 1.0])
    center = scimba.xp.array([1.0, 1.0, 1.0])
    angle = scimba.xp.pi / 3

    rot = DomainMapping.rot_3d(axis, angle, center)

    assert rot.from_dim == 3
    assert rot.to_dim == 3
    assert rot.jac is not None
    assert rot.inv is not None
    assert rot.jac_inv is not None
    assert rot.is_invertible

    key = scimba.random.key(0)
    keyx, key = scimba.random.split(key, 2)
    x = scimba.random.uniform(keyx, shape=(N_COLLOC, 3), minval=0.0, maxval=1.0)

    test = scimba.vmap(scimba.jacfwd(rot.map))
    inv_test = scimba.vmap(scimba.jacfwd(rot.inv))

    y = rot(x)
    assert y.shape == x.shape
    x_ = rot.evaluate_inverse(y)
    assert x_.shape == y.shape
    assert scimba.xp.allclose(x_, x)

    jac_y = rot.evaluate_jacobian(x)
    assert jac_y.shape == (N_COLLOC, 3, 3)
    assert scimba.xp.allclose(jac_y, test(x))

    jac_y = rot.evaluate_jacobian_inverse(x)
    assert jac_y.shape == (N_COLLOC, 3, 3)
    assert scimba.xp.allclose(jac_y, inv_test(x))
