"""Tests des couches modulees par un parametre mu."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.layers.grid_based.convolution import (
    Convolution,
    ModulatedConvolution,
)
from scimba_jax.neural_operator.layers.modulated_linear import ModulatedLinear

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)
MU = scimba.xp.array([0.3, -1.2])


@pytest.mark.parametrize("dim, shape", [(1, (32,)), (2, (16, 16)), (3, (8, 8, 8))])
def test_modulated_convolution_shapes(dim, shape):
    """Le noyau effectif a la forme d'un noyau ordinaire."""
    layer = ModulatedConvolution(dim, 3, 5, 3, 2, KEY, latent_size=4)
    assert layer.kernel(MU).shape == (*[3] * dim, 3, 5)
    assert layer(scimba.xp.ones((*shape, 3)), MU).shape == (*shape, 5)


def test_the_kernel_really_depends_on_mu():
    """Deux parametres doivent donner deux noyaux, sinon rien n'est module."""
    layer = ModulatedConvolution(2, 3, 5, 3, 2, KEY, latent_size=4)
    other = scimba.xp.array([1.0, 2.0])
    assert not scimba.xp.allclose(layer.kernel(MU), layer.kernel(other))


def test_modulated_convolution_is_the_plain_one_on_its_effective_kernel():
    """Une fois le noyau contracte, c'est exactement la convolution ordinaire."""
    layer = ModulatedConvolution(2, 3, 5, 3, 2, KEY, latent_size=4, use_bias=False)
    plain = Convolution(2, 3, 5, 3, KEY, use_bias=False)
    plain.weight = layer.kernel(MU)
    u = scimba.random.normal(KEY, (8, 8, 3))
    assert scimba.xp.allclose(layer(u, MU), plain(u))


def test_ndof_is_the_tensor_plus_the_bias_plus_phi():
    """n_theta doit valoir exactement la somme des champs declares."""
    in_c, out_c, ksize, q, p = 3, 5, 3, 4, 2
    layer = ModulatedConvolution(
        2, in_c, out_c, ksize, p, KEY, latent_size=q, hidden_sizes=(16, 16)
    )
    tensor = ksize * ksize * in_c * out_c * q
    phi = p * 16 + 16 + 16 * 16 + 16 + 16 * q + q
    total = sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(layer))
    assert total == tensor + out_c + phi


def test_a_batch_carries_one_mu_per_sample():
    """Ecrite pour un echantillon, la couche se lotit avec SON parametre."""
    layer = ModulatedConvolution(2, 3, 4, 3, 2, KEY, latent_size=4)
    batch_u = scimba.xp.ones((6, 8, 8, 3))
    batch_mu = scimba.random.normal(KEY, (6, 2))
    out = scimba.vmap(layer)(batch_u, batch_mu)
    assert out.shape == (6, 8, 8, 4)
    # deux echantillons de parametres differents ne donnent pas la meme sortie
    assert not scimba.xp.allclose(out[0], out[1])


def test_a_shared_mu_can_be_broadcast():
    """Un seul mu pour tout le lot : in_axes=(0, None)."""
    layer = ModulatedConvolution(2, 3, 4, 3, 2, KEY, latent_size=4)
    out = scimba.vmap(layer, in_axes=(0, None))(scimba.xp.ones((6, 8, 8, 3)), MU)
    assert out.shape == (6, 8, 8, 4)
    assert scimba.xp.allclose(out[0], out[1])  # meme entree, meme mu


def test_modulated_linear_is_pointwise_and_support_agnostic():
    """La version ponctuelle vaut sur n'importe quel support."""
    layer = ModulatedLinear(3, 5, 2, KEY, latent_size=4)
    assert layer.matrix(MU).shape == (3, 5)
    assert layer(scimba.xp.ones((16, 3)), MU).shape == (16, 5)  # nuage
    assert layer(scimba.xp.ones((8, 8, 3)), MU).shape == (8, 8, 5)  # grille
    u = scimba.random.normal(KEY, (16, 3))
    assert scimba.xp.allclose(layer(u, MU), u @ layer.matrix(MU) + layer.bias)


def test_modulated_channel_mlp_is_pointwise_and_depends_on_mu():
    """Meme role que ChannelMLP, avec des matrices qui suivent ``mu``."""
    from scimba_jax.neural_operator.layers.channel_mlp import ModulatedChannelMLP

    net = ModulatedChannelMLP(6, 3, 2, scimba.random.key(0), n_layers=3)
    u = scimba.random.normal(scimba.random.key(1), (5, 7, 6))
    mu = scimba.xp.array([0.2, -1.0])

    out = net(u, mu)
    assert out.shape == (5, 7, 3)
    # point par point : deux positions ne se parlent jamais
    single = net(u[2:3, 4:5], mu)
    assert scimba.xp.allclose(single[0, 0], out[2, 4])
    # et le parametre agit
    assert not scimba.xp.allclose(out, net(u, scimba.xp.array([1.0, 1.0])))


def test_each_layer_of_a_modulated_channel_mlp_has_its_own_phi():
    """Deux couches doivent pouvoir reagir differemment au meme parametre."""
    from scimba_jax.neural_operator.layers.channel_mlp import ModulatedChannelMLP

    net = ModulatedChannelMLP(4, 4, 1, scimba.random.key(0), n_layers=3)

    assert len(net.layers) == 3
    assert all(hasattr(layer, "phi") for layer in net.layers)
    assert net.layers[0].phi is not net.layers[1].phi
