"""Tests des couches lineaires dans l'espace des modes."""

import jax

import scimba
from scimba_jax.neural_operator.layers.grid_based.spectral_linear import (
    ModulatedSpectralLinear,
    SpectralLinear,
)
from scimba_jax.neural_operator.layers.grid_based.spectral_transforms import (
    CosineTransform,
    FourierTransform,
    InverseFourierTransform,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)
MU = scimba.xp.array([0.3, -1.2])

N = 16


def test_shapes_and_channel_mixing():
    """Les axes de modes passent, seuls les canaux changent de taille."""
    spectrum = FourierTransform(2, n_modes=4)(scimba.random.normal(KEY, (N, N, 3)))
    layer = SpectralLinear(spectrum.shape[:-1], 3, 5, KEY)
    assert layer(spectrum).shape == (*spectrum.shape[:-1], 5)


def test_the_layer_does_not_mix_modes():
    """Le coeur du contrat : bloc-diagonale en mode.

    Perturber UN mode de l'entree ne doit changer QUE ce mode en sortie. Un
    test de formes ne verrait rien de cela.
    """
    shape = (6, 4)
    layer = SpectralLinear(shape, 2, 3, KEY)
    spectrum = scimba.xp.zeros((*shape, 2), dtype=complex)
    perturbed = scimba.at(spectrum)[2, 1, :].set(1.0 + 0.5j)

    difference = scimba.xp.abs(layer(perturbed) - layer(spectrum))
    assert difference[2, 1].max() > 1e-6  # le mode touche a bouge
    difference = scimba.at(difference)[2, 1].set(0.0)
    assert difference.max() == 0.0  # et aucun autre


def test_the_layer_does_mix_channels():
    """Mode par mode, les canaux se melangent bien."""
    shape = (4,)
    layer = SpectralLinear(shape, 3, 3, KEY)
    spectrum = scimba.xp.zeros((*shape, 3), dtype=complex)
    only_first_channel = scimba.at(spectrum)[1, 0].set(1.0)
    out = layer(only_first_channel)[1]
    assert scimba.xp.abs(out[1]) > 1e-6 and scimba.xp.abs(out[2]) > 1e-6


def test_a_spectral_layer_is_a_circular_convolution():
    """Un operateur diagonal en Fourier EST une convolution circulaire.

    C'est la propriete qui justifie la couche ; on la verifie contre une
    convolution calculee a la main, ce qui controle du meme coup la
    convention de l'einsum et l'aller-retour des transformees.
    """
    signal = scimba.random.normal(KEY, (N, 1))
    kernel = scimba.random.normal(scimba.random.key(1), (N,))

    layer = SpectralLinear((N // 2 + 1,), 1, 1, KEY)
    kernel_spectrum = scimba.xp.fft.rfft(kernel)
    layer.weight_real = kernel_spectrum.real[:, None, None]
    layer.weight_imag = kernel_spectrum.imag[:, None, None]

    forward = FourierTransform(1)
    inverse = InverseFourierTransform(1, (N,))
    obtained = inverse(layer(forward(signal)))[:, 0]

    expected = scimba.xp.real(
        scimba.xp.fft.ifft(scimba.xp.fft.fft(signal[:, 0]) * scimba.xp.fft.fft(kernel))
    )
    assert scimba.xp.allclose(obtained, expected, atol=1e-10)


def test_ndof_is_exactly_the_declared_parameters():
    """Deux tableaux reels pour un poids complexe, et rien d'autre."""
    layer = SpectralLinear((6, 4), 3, 5, KEY)
    assert (
        sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(layer))
        == 2 * 6 * 4 * 3 * 5
    )
    real_only = SpectralLinear((6, 4), 3, 5, KEY, complex_spectrum=False)
    assert (
        sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(real_only))
        == 6 * 4 * 3 * 5
    )


def test_a_real_spectrum_stays_real():
    """Avec une DCT, aucune partie imaginaire n'est creee."""
    spectrum = CosineTransform(2, n_modes=4)(scimba.random.normal(KEY, (N, N, 3)))
    layer = SpectralLinear(spectrum.shape[:-1], 3, 5, KEY, complex_spectrum=False)
    assert layer.weight_imag is None
    assert not scimba.xp.iscomplexobj(layer(spectrum))


def test_the_modulated_layer_depends_on_mu():
    """Deux parametres, deux tenseurs de poids."""
    layer = ModulatedSpectralLinear((4, 3), 2, 2, 2, KEY, latent_size=3)
    assert not scimba.xp.allclose(
        layer.matrix(MU), layer.matrix(scimba.xp.array([1.0, 2.0]))
    )


def test_the_modulated_layer_batches_one_mu_per_sample():
    """vmap(layer)(spectres, parametres) : in_axes=(0, 0)."""
    layer = ModulatedSpectralLinear((4, 3), 2, 2, 2, KEY, latent_size=3)
    spectra = scimba.xp.ones((5, 4, 3, 2), dtype=complex)
    parameters = scimba.random.normal(KEY, (5, 2))
    out = scimba.vmap(layer)(spectra, parameters)
    assert out.shape == (5, 4, 3, 2)
    assert not scimba.xp.allclose(out[0], out[1])


def test_the_modulated_layer_is_the_plain_one_on_its_effective_tensor():
    """Une fois contracte, c'est exactement la couche ordinaire."""
    modulated = ModulatedSpectralLinear((4, 3), 2, 2, 2, KEY, latent_size=3)
    plain = SpectralLinear((4, 3), 2, 2, KEY)
    effective = modulated.matrix(MU)
    plain.weight_real = effective.real
    plain.weight_imag = effective.imag
    spectrum = scimba.random.normal(KEY, (4, 3, 2)) + 0j
    assert scimba.xp.allclose(modulated(spectrum, MU), plain(spectrum))
