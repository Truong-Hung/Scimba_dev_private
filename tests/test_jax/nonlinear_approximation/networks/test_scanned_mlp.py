import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.scanned_mlp import ScannedMLP

in_outs = [[2, 1]]
homogeneous_h_sizes = [[3], [3, 3, 3]]


@pytest.mark.parametrize("in_out", in_outs)
@pytest.mark.parametrize("h_size", homogeneous_h_sizes)
def test_matches_mlp(in_out, h_size):
    """Same key + homogeneous hidden_sizes must give identical params/predictions."""
    key = scimba.random.key(0)

    mlp = MLP(
        in_size=in_out[0],
        out_size=in_out[1],
        hidden_sizes=h_size,
        activation="tanh",
        key=key,
    )
    scanned = ScannedMLP(
        in_size=in_out[0],
        out_size=in_out[1],
        hidden_sizes=h_size,
        activation="tanh",
        key=key,
    )

    assert scanned.ndof() == mlp.ndof()

    x = scimba.random.normal(scimba.random.key(1), (in_out[0],))
    assert scimba.xp.allclose(mlp(x), scanned(x))


@pytest.mark.parametrize("in_out", in_outs)
@pytest.mark.parametrize("h_size", homogeneous_h_sizes)
def test_jit_vmap_grad_compatibility(in_out, h_size):
    key = scimba.random.key(2)

    model = ScannedMLP(
        in_size=in_out[0],
        out_size=in_out[1],
        hidden_sizes=h_size,
        activation="tanh",
        key=key,
    )

    xs = scimba.random.normal(scimba.random.key(3), (10, in_out[0]))
    ys = scimba.jit(scimba.vmap(model))(xs)

    assert ys.shape == (10, in_out[1])

    def loss_fn(model, x):
        return scimba.xp.sum(model(x) ** 2)

    grads = scimba.grad(loss_fn)(model, xs[0])
    flat_grads, _ = scimba.tree_util.tree_flatten(grads)
    assert all(scimba.xp.all(scimba.xp.isfinite(g)) for g in flat_grads)


def test_rejects_empty_hidden_sizes():
    with pytest.raises(ValueError):
        ScannedMLP(in_size=2, out_size=2, hidden_sizes=[])


def test_rejects_heterogeneous_hidden_sizes():
    with pytest.raises(ValueError):
        ScannedMLP(in_size=2, out_size=2, hidden_sizes=[3, 4])


def test_layer_accessors_not_supported():
    model = ScannedMLP(in_size=2, out_size=2, hidden_sizes=[3, 3])
    with pytest.raises(NotImplementedError):
        model.get_layer(0)
    with pytest.raises(NotImplementedError):
        model.get_layers(slice(0, -1))
    with pytest.raises(NotImplementedError):
        ScannedMLP.set_layer(model.last_layer, -1, model)
    with pytest.raises(NotImplementedError):
        ScannedMLP.set_layers([model.last_layer], slice(0, -1), model)


def test_scanned_layers_are_trainable():
    """``n_theta`` equals MLP's, and a gradient step moves the scanned layers.

    Regression: ``scan_weight`` / ``scan_bias`` were not declared
    ``trainable``, so only the first and last layers were optimised (33 of
    177 reals for ``[8, 8, 8]``).
    """
    from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (  # noqa: E501
        auto_combine,
        auto_partition,
        n_trainable,
    )

    key = scimba.random.key(0)
    kwargs = dict(in_size=2, out_size=1, hidden_sizes=[8, 8, 8], key=key)
    scanned = ScannedMLP(**kwargs)
    assert n_trainable(MLP(**kwargs)) == 177
    assert n_trainable(scanned) == 177

    xs = scimba.random.normal(scimba.random.key(1), (16, 2))
    active, frozen = auto_partition(scanned)

    def loss(active):
        model = auto_combine(active, frozen)
        return scimba.xp.sum(scimba.vmap(model)(xs) ** 2)

    grads = scimba.grad(loss)(active)
    stepped = auto_combine(
        scimba.tree_util.tree_map(lambda a, g: a - 0.1 * g, active, grads), frozen
    )
    assert (
        float(scimba.xp.max(scimba.xp.abs(stepped.scan_weight - scanned.scan_weight)))
        > 0
    )
    assert (
        float(scimba.xp.max(scimba.xp.abs(stepped.scan_bias - scanned.scan_bias))) > 0
    )
