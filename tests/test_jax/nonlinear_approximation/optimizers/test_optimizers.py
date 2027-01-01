from __future__ import annotations

from typing import Any

import jax
import pytest

import scimba
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    AbstractApproxSpace,
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    SAMPLE_TYPE,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.losses import LOSS_VALUE_TYPE
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractOptimizer,
    _make_grad_theta_partial,
    lstsq_qr,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel

PDE_TYPE = AbstractPhysicalModel

NDARRAY_TYPE = scimba.xp.ndarray

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("mn", [(10, 10), (10, 9)])
def test_lstsq_qr(mn):
    m, n = mn
    key = scimba.random.key(0)
    keyA, keyb, key = scimba.random.split(key, 3)
    A = scimba.random.uniform(keyA, shape=(m, n), minval=-2.0, maxval=2.0)
    x = scimba.random.uniform(keyb, shape=(n, 1), minval=-2.0, maxval=2.0)

    b = A @ x

    x_app = lstsq_qr(A, b)
    assert isinstance(x, NDARRAY_TYPE)
    assert x.shape == (n, 1)

    assert scimba.xp.allclose(x_app, x, atol=1e-6)


@scimba.tree_util.register_pytree_node_class
class NetworkT:
    weight: NDARRAY_TYPE  # shape = (in_features, out_features)
    in_features: int
    out_features: int

    def __init__(self, in_features: int, out_features: int = 1):
        # all weights initialized at 2π
        self.in_features = in_features
        self.out_features = out_features
        self.weights = scimba.xp.full((in_features, out_features), 2 * scimba.xp.pi)

    def __call__(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE:
        x = scimba.xp.concatenate(args, axis=0)
        return scimba.xp.sin(x @ self.weights)

    def ndof(self) -> int:
        return self.in_features

    def tree_flatten(self):
        children = self.weights
        aux_data = {
            "in_features": self.in_features,
            "out_features": self.out_features,
        }
        return (children,), aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        res = cls.__new__(cls)

        res.weights = children[0]
        res.in_features = aux_data["in_features"]
        res.out_features = aux_data["out_features"]

        return res

    def get_column(self, column_index: int) -> NDARRAY_TYPE:
        return self.weights[:, column_index : column_index + 1]

    @classmethod
    def set_column(cls, column: NDARRAY_TYPE, column_index: int, other: NetworkT):
        res = cls.__new__(cls)
        res.in_features = other.in_features
        res.out_features = other.out_features
        res.weights = scimba.at(other.weights)[:, column_index : column_index + 1].set(
            column
        )
        return res


def test_make_grad_theta_partial():
    nn = NetworkT(2, 2)

    def loss_fn(net: NetworkT, x: NDARRAY_TYPE, y: NDARRAY_TYPE) -> NDARRAY_TYPE:
        return scimba.xp.mean((net(x) - y) ** 2)

    xy = scimba.xp.array([1.0, 2.0])
    z = scimba.xp.array([0.0, 0.0])
    assert scimba.xp.allclose(loss_fn(nn, xy, z), scimba.xp.array(0.0))

    def partition0(net: NetworkT):
        active = net
        all = None
        return active, all

    def combine0(active, all) -> NetworkT:
        return active

    grad_theta_partial = _make_grad_theta_partial(loss_fn, partition0, combine0)
    grad_theta = grad_theta_partial(nn, xy, z)
    # print(grad_theta.shape)
    assert grad_theta.shape == (4,)
    assert scimba.xp.allclose(grad_theta, scimba.xp.zeros((4,)))

    def partition1(net: NetworkT):
        active = net.get_column(0)
        all = net
        return active, all

    def combine1(active, all) -> NetworkT:
        return NetworkT.set_column(active, 0, all)

    grad_theta_partial = _make_grad_theta_partial(loss_fn, partition1, combine1)
    grad_theta = grad_theta_partial(nn, xy, z)
    # print(grad_theta.shape)
    assert grad_theta.shape == (2,)
    assert scimba.xp.allclose(grad_theta, scimba.xp.zeros((2,)))

    nn.weights = scimba.xp.array([[1.0, 2 * scimba.xp.pi], [2.0, 2 * scimba.xp.pi]])
    grad_theta = grad_theta_partial(nn, xy, z)
    # print(grad_theta.shape)
    assert grad_theta.shape == (2,)
    assert scimba.xp.allclose(grad_theta, scimba.xp.array([-0.27201056, -0.54402111]))


N_LAYERS = [2, 2]
N_IN = 1
N_OUT = 1
N_COLLOC = 11


def get_approx_space():
    key = scimba.random.key(0)

    nn = MLP(in_size=N_IN, out_size=N_OUT, hidden_sizes=N_LAYERS, key=key)
    space = ApproximationSpace(
        {"x": 2},
        [(nn, "scalar", None)],
        model_type="x",
    )
    return space


def partition_last_active(space: AbstractApproxSpace) -> tuple[Any, Any]:
    dyn = space.models[0].get_layer(-1)
    sta = space
    return dyn, sta


def combine_last_active(layer: Any, space: ApproximationSpace) -> ApproximationSpace:
    res = ApproximationSpace.__new__(ApproximationSpace)

    res.models = [MLP.set_layer(layer, -1, space.models[0])]
    res.dims = space.dims
    res.model_type = space.model_type
    res.types_models = space.types_models
    res.size_models = space.size_models
    res.pre_processings = space.pre_processings
    res.post_processings = space.post_processings
    res.ndof = space.ndof

    return res


def partition_last_frozen(space: AbstractApproxSpace):
    dyn = space.models[0].get_layers(slice(0, -1))
    sta = space
    return dyn, sta


def combine_last_frozen(layer, space: ApproximationSpace) -> ApproximationSpace:
    res = ApproximationSpace.__new__(ApproximationSpace)

    res.models = [MLP.set_layers(layer, slice(0, -1), space.models[0])]
    res.dims = space.dims
    res.model_type = space.model_type
    res.types_models = space.types_models
    res.size_models = space.size_models
    res.pre_processings = space.pre_processings
    res.post_processings = space.post_processings
    res.ndof = space.ndof

    return res


def f_rhs(x: NDARRAY_TYPE) -> NDARRAY_TYPE:
    return scimba.xp.cos(x)


def losses_function(
    space: ApproximationSpace, sample: SAMPLE_TYPE
) -> dict[str, NDARRAY_TYPE]:
    res = {}
    for key in sample:
        lhs = scimba.vmap(lambda space, x: space.models[0](x), in_axes=(None, 0))(
            space, *(sample[key])
        )
        rhs = scimba.vmap(f_rhs, in_axes=(0,))(*(sample[key]))
        res[key] = scimba.xp.mean((lhs - rhs) ** 2)
    return res


def sample(key: NDARRAY_TYPE, n: int) -> tuple[NDARRAY_TYPE, SAMPLE_TYPE]:
    key, subkey = scimba.random.split(key)
    x = scimba.random.uniform(subkey, shape=(n, 1))
    return key, {"total": (x,)}


class DummyOptimizer(AbstractOptimizer):
    def update(
        self,
        space: AbstractApproxSpace,
        sample_dict: SAMPLE_TYPE,
        batched_pdes: PDE_TYPE | None = None,
    ) -> tuple[LOSS_VALUE_TYPE, AbstractApproxSpace, AbstractOptimizer]:
        active_params, frozen_params = self.partition(space)
        theta, unravel = scimba.ravel(active_params)
        grad = self.grad_loss_function(space, sample_dict)
        new_theta = theta - grad
        new_active_params = unravel(new_theta)
        new_space = self.combine(new_active_params, frozen_params)
        loss = self.losses_function(new_space, sample_dict)

        return loss, new_space, self


def test_AbstractOptimizer_init():
    space = get_approx_space()

    opt = DummyOptimizer(space, losses_function, default_partition, default_combine)

    # The base class READS space (for n_theta) and deliberately does not KEEP
    # it: stored, it travelled in aux_data across `NOProjector._one_step`'s jit
    # boundary, making the initial weights compile constants and giving two
    # optimizers of the same architecture different treedefs. Only the
    # physics-informed branch, which actually reads a stored space, keeps one.
    assert not hasattr(opt, "space")
    assert opt.n_theta == space.ndof
    assert opt.losses_function is losses_function
    assert opt.partition is default_partition
    assert opt.combine is default_combine
    assert callable(opt.grad_loss_function)
    assert isinstance(opt.n_theta, int)
    assert opt.n_theta == space.ndof

    key = scimba.random.key(0)

    key, sample_dict = sample(key, N_COLLOC)
    grad = opt.grad_loss_function(space, sample_dict)
    assert grad.shape == (opt.n_theta,)

    opt = DummyOptimizer(
        space, losses_function, partition_last_active, combine_last_active
    )

    assert opt.n_theta == N_LAYERS[1] * N_OUT + 1
    grad = opt.grad_loss_function(space, sample_dict)
    assert grad.shape == (opt.n_theta,)

    opt = DummyOptimizer(
        space, losses_function, partition_last_frozen, combine_last_frozen
    )

    assert opt.n_theta == N_LAYERS[0] * (N_IN + 1) + N_LAYERS[1] * (N_LAYERS[0] + 1)
    grad = opt.grad_loss_function(space, sample_dict)
    assert grad.shape == (opt.n_theta,)


def test_eng_block_preconditioner_adds_the_regularisation_once():
    """The blocks are ``inv(G_ii)`` of the Gram, which already holds ``eps I``.

    Regression: ``_compute_block_diagonal_preconditioner`` added ``eps I`` to
    each block of a Gram assembled with ``eps I`` (``A_i^T A_i + 2 eps I``),
    unlike the matrix-free ``block_diagonal_gram`` (``+ eps I`` once).
    """
    import types

    from scimba_jax.nonlinear_approximation.optimizers.optimizers import ENGOptimizer

    eps = 0.5  # large, so a double count shows
    rows = scimba.random.normal(scimba.random.key(0), (7, 4))
    gram = rows.T @ rows + eps * scimba.xp.eye(4)
    fake = types.SimpleNamespace(
        n_subdomains=2,
        matrix_regularization=eps,
        _DAMPING_FLOOR=ENGOptimizer._DAMPING_FLOOR,
    )
    got = ENGOptimizer._compute_block_diagonal_preconditioner(fake, gram)
    expected = scimba.scipy.linalg.block_diag(
        scimba.xp.linalg.inv(gram[:2, :2]), scimba.xp.linalg.inv(gram[2:, 2:])
    )
    assert scimba.xp.allclose(got, expected, atol=1e-12)
