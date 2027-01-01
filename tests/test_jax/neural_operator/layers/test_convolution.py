"""Tests of the convolutions and pooling on a grid."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.layers.grid_based.convolution import (
    Convolution,
    MaxPooling,
    MeanPooling,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)


@pytest.mark.parametrize("dim, shape", [(1, (32,)), (2, (16, 16)), (3, (8, 8, 8))])
def test_shapes_in_every_dimension(dim, shape):
    """The same code serves in 1D, 2D and 3D."""
    conv = Convolution(dim, 3, 5, 3, KEY)
    out = conv(scimba.xp.ones((*shape, 3)))
    assert out.shape == (*shape, 5)  # padding SAME, stride 1
    assert MaxPooling(dim, 2)(out).shape == (*[n // 2 for n in shape], 5)
    assert MeanPooling(dim, 2)(out).shape == (*[n // 2 for n in shape], 5)


def test_ndof_is_exactly_the_declared_parameters():
    """Exactly kernel^dim * c_in * c_out + c_out."""
    conv = Convolution(2, 3, 5, 3, KEY)
    total = sum(scimba.xp.size(leaf) for leaf in scimba.tree.leaves(conv))
    assert total == 3 * 3 * 3 * 5 + 5


def test_stride_and_valid_padding():
    """The stride divides the size; VALID shrinks it by the kernel support."""
    assert Convolution(1, 1, 1, 3, KEY, stride=2)(scimba.xp.ones((32, 1))).shape == (
        16,
        1,
    )
    assert Convolution(1, 1, 1, 3, KEY, padding="VALID")(
        scimba.xp.ones((32, 1))
    ).shape == (
        30,
        1,
    )


def test_a_kernel_of_size_one_is_a_pointwise_map():
    """With a 1x1 kernel, the convolution IS a matrix product."""
    conv = Convolution(2, 3, 2, 1, KEY, use_bias=False)
    u = scimba.random.normal(KEY, (5, 7, 3))
    weight = conv.weight.reshape(3, 2)
    assert scimba.xp.allclose(conv(u), u @ weight)


def test_max_pooling_takes_the_maximum():
    """On a window of 2, the output is the max of the two values."""
    u = scimba.xp.array([[1.0], [4.0], [3.0], [2.0]])
    assert scimba.xp.allclose(MaxPooling(1, 2)(u), scimba.xp.array([[4.0], [3.0]]))


def test_mean_pooling_takes_the_mean():
    """On a window of 2, the output is the mean of the two values."""
    u = scimba.xp.array([[1.0], [4.0], [3.0], [2.0]])
    assert scimba.xp.allclose(MeanPooling(1, 2)(u), scimba.xp.array([[2.5], [2.5]]))


def test_mean_pooling_at_the_border_divides_by_what_it_saw():
    """The trap: a window straddling the edge is not full.

    With 3 points, SAME padding and a window of 2, the last window sees only
    ONE point. The mean must equal that point.
    """
    u = scimba.xp.array([[1.0], [3.0], [5.0]])
    out = MeanPooling(1, 2, stride=2, padding="SAME")(u)
    assert scimba.xp.allclose(out, scimba.xp.array([[2.0], [5.0]]))


def test_layers_batch_under_vmap():
    """Written for ONE sample, they batch through vmap."""
    conv = Convolution(2, 3, 4, 3, KEY)
    batch = scimba.xp.ones((6, 8, 8, 3))
    assert scimba.vmap(conv)(batch).shape == (6, 8, 8, 4)
    assert scimba.vmap(MaxPooling(2, 2))(scimba.vmap(conv)(batch)).shape == (6, 4, 4, 4)


def test_a_wrong_number_of_sizes_is_refused():
    """One size per axis, or a single one for all axes."""
    with pytest.raises(ValueError, match="expected 2 values"):
        Convolution(2, 1, 1, (3, 3, 3), KEY)
