import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.utils.scimba_pytree import ScimbaPytree

# from scimba_jax.nonlinear_approximation.networks.invertible_net import (
#     AffineCoupling,
#     RealNVP2D,
# )


class LearnableQuadratic(ScimbaPytree):
    """f(x) = alpha * x^2 avec alpha apprenable."""

    def __init__(self, init_value: float = 1.0):
        self.alpha = scimba.xp.array(init_value)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return self.alpha * x**2

    def inverse(self, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.sqrt(y / self.alpha)


@pytest.fixture(scope="module")
def mapping_id():
    return InvertibleFunction(lambda x: x, lambda y: y)


@pytest.fixture(scope="module")
def quad():
    return UnitSquareTensorized(dim=1, order=4)


def test_mesh_points_shape(mapping_id, quad):
    mesh = Mesh(
        dim=1, n_cells=[5], ref_quad=quad, mapping=Mapping(mappings=[mapping_id])
    )
    pts = mesh.evaluate_mesh_points()
    assert pts.ndim == 3
    assert pts.shape[0] == 5


def test_learnable_quadratic_inverse():
    model = LearnableQuadratic(init_value=2.5)
    x = scimba.xp.array([0.1, 0.5, 1.2])
    y = model(x)
    x_rec = model.inverse(y)
    assert scimba.xp.allclose(x_rec, x, rtol=1e-6, atol=1e-6)


def test_mesh_loss_decreases(mapping_id, quad):
    model = LearnableQuadratic(init_value=2.0)
    target = LearnableQuadratic(init_value=3.0)

    def loss_fn(model_param):
        mesh_pred = Mesh(
            dim=1,
            n_cells=[6],
            ref_quad=quad,
            mapping=Mapping(mappings=[mapping_id, model_param]),
        )
        mesh_target = Mesh(
            dim=1,
            n_cells=[6],
            ref_quad=quad,
            mapping=Mapping(mappings=[mapping_id, target]),
        )
        y_pred = mesh_pred.evaluate_mesh_points()
        y_target = mesh_target.evaluate_mesh_points()
        return scimba.xp.mean((y_pred - y_target) ** 2)

    grad_fn = scimba.grad(loss_fn)
    loss_before = loss_fn(model)
    grads = grad_fn(model)
    model_updated = scimba.tree_util.tree_map(lambda p, g: p - 0.1 * g, model, grads)
    loss_after = loss_fn(model_updated)

    assert loss_after < loss_before
