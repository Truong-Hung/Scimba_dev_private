"""MLP, ResNet and PirateNet: the same contract, checked once per network.

Construction (layers, ndof), the output activation, jit / vmap / grad and the
input embeddings, on one small size.
"""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.pirate_net import PirateNet
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet

xp = scimba.xp
IN, OUT = 2, 3


def _net(name, key=scimba.random.key(0), **kwargs):
    if name == "mlp":
        return MLP(in_size=IN, out_size=OUT, hidden_sizes=[4, 3], key=key, **kwargs)
    if name == "resnet":
        block = {"in_size": 4, "out_size": 4, "hidden_sizes": [5], "activation": "relu"}
        return ResNet(IN, OUT, MLP, block, n_blocks=2, key=key, **kwargs)
    return PirateNet(
        in_size=IN, out_size=OUT, hidden_size=4, n_blocks=2, key=key, **kwargs
    )


NETS = ["mlp", "resnet", "pirate"]


@pytest.mark.parametrize("name", NETS)
def test_build_forward_and_output_activation(name):
    model = _net(name, activation="sin")
    assert callable(model.activation)
    assert len(getattr(model, "layers", getattr(model, "blocks", None))) in (2, 3)
    assert model(xp.ones(IN)).shape == (OUT,)
    leaves = scimba.tree_util.tree_leaves(model)
    assert 0 < model.ndof() <= sum(scimba.xp.size(leaf) for leaf in leaves)
    if name == "mlp":  # (2*4 + 4) + (4*3 + 3) + (3*3 + 3)
        assert model.ndof() == 39
    x = scimba.random.normal(scimba.random.key(9), (10, IN))
    raw = scimba.vmap(_net(name, activation="tanh"))(x)
    positive = scimba.vmap(_net(name, activation="tanh", activation_output="relu4"))(x)
    assert xp.any(raw < 0.0)
    assert xp.allclose(positive, scimba.nn.relu(raw) ** 4)


@pytest.mark.parametrize("name", NETS)
def test_jit_vmap_and_grad(name):
    model = _net(name, activation="tanh")
    xs = scimba.random.normal(scimba.random.key(7), (4, IN))
    loop = xp.stack([model(x) for x in xs])
    assert xp.allclose(scimba.jit(scimba.vmap(model))(xs), loop, atol=1e-6)
    assert xp.allclose(scimba.jit(model)(xs[0]), loop[0], atol=1e-6)
    grads = scimba.grad(lambda m, x: xp.sum(m(x) ** 2))(model, xs[0])
    flat = scimba.tree_util.tree_leaves(grads)
    assert flat and all(bool(xp.all(xp.isfinite(g))) for g in flat)
    if name == "pirate":  # no residual block: the tree holds an empty tuple
        bare = PirateNet(in_size=IN, out_size=OUT, hidden_size=4, n_blocks=0)
        scimba.grad(lambda m, x: xp.sum(m(x) ** 2))(bare, xs[0])


def test_pirate_net_with_zero_alpha_is_linear_in_the_embedding():
    model = _net("pirate", key=scimba.random.key(1), alpha_init=0.0)
    x = scimba.random.normal(scimba.random.key(1), (IN,))
    assert all(block.alpha == 0.0 for block in model.blocks)
    assert xp.allclose(model(x), model.output_layer(model.embedding(x)))


@pytest.mark.parametrize("name", NETS)
@pytest.mark.parametrize(
    "embedding, axes",
    [("neumann_square", None), ("fourier", (0,)), (["periodic", "fourier"], (1,))],
)
def test_embeddings(name, embedding, axes):
    n_axes = IN if axes is None else len(axes)
    model = _net(
        name,
        embedding=embedding,
        embedding_axes=axes,
        periods=[1.0] * n_axes,
        domain_bounds=[[-1.0, 1.0]] * n_axes,
        n_fourier_features=2,
    )
    assert model(xp.ones(IN)).shape == (OUT,)
