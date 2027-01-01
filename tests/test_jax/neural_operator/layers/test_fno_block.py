"""Tests of the FNO layer (paper 2512.01421, sections 3.4.3 to 3.4.5)."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.layers.grid_based.fno_block import (
    FNOBlock,
    SpectralConvolution,
    truncated_mode_shape,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)

SHAPE = (32, 32)
CHANNELS = 16
MODES = 8


def test_the_truncated_spectrum_is_not_square():
    """Pitfall: the shape is not (k, ..., k).

    On a full-FFT axis the truncation is symmetric (2k-1 entries),
    the last axis carries only a half spectrum (k).
    """
    assert truncated_mode_shape(2, SHAPE, MODES) == (2 * MODES - 1, MODES)
    assert truncated_mode_shape(3, (16, 16, 16), 4) == (7, 7, 4)


def test_nyquist_is_enforced_at_construction():
    """More modes than Nyquist allows must raise immediately."""
    with pytest.raises(ValueError, match="violates Nyquist"):
        truncated_mode_shape(1, (16,), 9)


def test_the_parameter_count_decomposes_as_the_paper_says():
    """Each term is the announced one, which checks the whole structure."""
    block = FNOBlock(2, SHAPE, CHANNELS, MODES, KEY)
    total = sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(block))

    modes = truncated_mode_shape(2, SHAPE, MODES)
    spectral = 2 * modes[0] * modes[1] * CHANNELS * CHANNELS  # real + imaginary
    hidden = int(0.5 * CHANNELS)  # channel_mlp_expansion is 0.5
    channel_mlp = CHANNELS * hidden + hidden + hidden * CHANNELS + CHANNELS
    skip_linear = CHANNELS * CHANNELS  # "linear" : C^2
    skip_gating = 2 * CHANNELS  # "soft-gating": w and b
    assert total == spectral + channel_mlp + skip_linear + skip_gating


def test_the_same_weights_act_at_any_resolution():
    """THE property of an FNO: the weights are indexed by MODE.

    A band-limited field, sampled at two resolutions, must give exactly
    the same output at the common points.
    """
    convolution = SpectralConvolution(1, (32,), 2, 2, 4, KEY)

    def field(n):
        x = scimba.xp.arange(n) / n
        return scimba.xp.stack(
            [
                scimba.xp.cos(2 * scimba.xp.pi * x)
                + 0.5 * scimba.xp.sin(4 * scimba.xp.pi * x),
                scimba.xp.cos(6 * scimba.xp.pi * x),
            ],
            axis=-1,
        )

    coarse = convolution(field(32))
    fine = convolution(field(64))
    assert scimba.xp.allclose(fine[::2], coarse, atol=1e-12)


def test_separable_removes_channel_mixing():
    """The paper's `separable` option: each channel is weighted on its own."""
    dense = SpectralConvolution(1, (16,), 3, 3, 4, KEY)
    separable = SpectralConvolution(1, (16,), 3, 3, 4, KEY, separable=True)
    assert sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(separable)) < sum(
        scimba.xp.size(leaf) for leaf in scimba.tree.leaves(dense)
    )

    u = scimba.at(scimba.xp.zeros((16, 3)))[:, 0].set(scimba.random.normal(KEY, (16,)))
    # only channel 0 is excited: with separable, the others remain zero
    assert scimba.xp.allclose(separable(u)[:, 1:], 0.0, atol=1e-12)
    assert not scimba.xp.allclose(dense(u)[:, 1:], 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("identity", 0),
        ("linear", CHANNELS**2),
        ("soft-gating", 2 * CHANNELS),
    ],
)
def test_each_skip_costs_what_the_paper_says(kind, expected):
    """The three variants, counted."""
    with_skip = FNOBlock(2, SHAPE, CHANNELS, MODES, KEY, fno_skip=kind)
    without = FNOBlock(2, SHAPE, CHANNELS, MODES, KEY, fno_skip=None)
    difference = sum(
        scimba.xp.size(leaf) for leaf in scimba.tree.leaves(with_skip)
    ) - sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(without))
    assert difference == expected


def test_the_channel_mlp_can_be_turned_off():
    """`use_channel_mlp=False` removes the mixing AND its residual path."""
    block = FNOBlock(2, SHAPE, CHANNELS, MODES, KEY, use_channel_mlp=False)
    assert block.channel_mlp is None
    assert block.channel_mlp_skip is None
    assert block(scimba.random.normal(KEY, (*SHAPE, CHANNELS))).shape == (
        *SHAPE,
        CHANNELS,
    )


def test_the_normalisation_is_applied_on_both_paths():
    """The paper denotes it N_k without fixing it: a callable is accepted."""
    calls = []

    def norm(x):
        calls.append(x.shape)
        return x

    block = FNOBlock(2, (16, 16), 4, 4, KEY, norm=norm)
    block(scimba.random.normal(KEY, (16, 16, 4)))
    assert len(calls) == 2  # one per path


# ── modulated versions ────────────────────────────────────────────────────────


def test_modulated_spectral_convolution_depends_on_mu():
    """The mode weighting changes with the parameter; the shape stays the same."""
    from scimba_jax.neural_operator.layers.grid_based.fno_block import (
        ModulatedSpectralConvolution,
    )

    conv = ModulatedSpectralConvolution(
        2, SHAPE, CHANNELS, CHANNELS, MODES, 2, KEY, latent_size=4
    )
    u = scimba.random.normal(KEY, (*SHAPE, CHANNELS))
    first = conv(u, scimba.xp.array([0.0, 1.0]))
    second = conv(u, scimba.xp.array([1.0, -1.0]))
    assert first.shape == second.shape == (*SHAPE, CHANNELS)
    assert not scimba.xp.allclose(first, second)


def test_modulated_block_matches_the_plain_one_in_structure():
    """Same skeleton: same branches, same residual paths."""
    from scimba_jax.neural_operator.layers.grid_based.fno_block import (
        ModulatedFNOBlock,
    )

    plain = FNOBlock(2, SHAPE, CHANNELS, MODES, KEY)
    modulated = ModulatedFNOBlock(
        2, SHAPE, CHANNELS, MODES, KEY, param_size=1, latent_size=4
    )
    assert (plain.channel_mlp is None) == (modulated.channel_mlp is None)
    assert (plain.fno_skip is None) == (modulated.fno_skip is None)
    u = scimba.random.normal(KEY, (*SHAPE, CHANNELS))
    assert modulated(u, scimba.xp.array([0.5])).shape == plain(u).shape


def test_the_residual_paths_are_not_modulated():
    """Deliberate choice: the shortcuts carry no phi.

    They are bandwidth paths and play no role as physical operators;
    modulating them would multiply their cost by latent_size for a role that
    the parameter does not change.
    """
    from scimba_jax.neural_operator.layers.grid_based.fno_block import (
        ModulatedFNOBlock,
    )

    block = ModulatedFNOBlock(
        2, SHAPE, CHANNELS, MODES, KEY, param_size=1, latent_size=4
    )
    assert not hasattr(block.fno_skip, "phi")
    assert not hasattr(block.channel_mlp_skip, "phi")
    # but the spectral path and the channel mixing do carry it
    assert hasattr(block.convolution.linear, "phi")
    assert hasattr(block.channel_mlp.layers[0], "phi")


@pytest.mark.parametrize("basis", ["fourier", "cosine", "sine"])
def test_a_real_spectrum_has_no_imaginary_weights_when_modulated(basis):
    """A DCT/DST spectrum is real: no imaginary weight, as in the plain layer.

    It used to be built for every basis, trained by the optimiser and without
    any effect on the output (a null direction of ENG's Gram matrix).
    """
    from scimba_jax.neural_operator.layers.grid_based.fno_block import (
        ModulatedSpectralConvolution,
    )

    conv = ModulatedSpectralConvolution(
        2, SHAPE, CHANNELS, CHANNELS, MODES, 2, KEY, basis=basis, latent_size=4
    )
    assert (conv.linear.weight_imag is not None) == (basis == "fourier")
    out = conv(
        scimba.random.normal(KEY, (*SHAPE, CHANNELS)), scimba.xp.array([0.5, -1.0])
    )
    assert out.shape == (*SHAPE, CHANNELS) and not scimba.xp.iscomplexobj(out)
