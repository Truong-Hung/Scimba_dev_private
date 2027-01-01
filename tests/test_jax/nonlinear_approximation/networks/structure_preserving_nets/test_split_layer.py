"""SplittingLayer: the split sizes, the exact split and its inverse ``unsplit``."""

import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.split_layer import (  # noqa: E501
    SplittingLayer,
)

xp = scimba.xp


def test_split_sizes_values_and_unsplit():
    for size, num_splits, sizes in (
        (10, 2, [5, 5]),
        (10, 3, [3, 3, 4]),
        (10, 4, [2, 2, 2, 4]),
        (11, 2, [5, 6]),
    ):
        layer = SplittingLayer(size=size, conditional_size=0, num_splits=num_splits)
        assert layer.num_splits == num_splits and list(layer.split_sizes) == sizes
    layer = SplittingLayer(size=9, conditional_size=3, num_splits=3)
    parts = layer.split(xp.arange(9.0))
    for i, part in enumerate(parts):
        assert xp.allclose(part, xp.arange(3.0 * i, 3.0 * i + 3))
    y = scimba.random.normal(scimba.random.key(0), (4, 9))
    assert xp.allclose(scimba.vmap(layer.unsplit)(scimba.vmap(layer.split)(y)), y)
    with pytest.raises(ValueError, match="num_splits must be 2, 3, or 4"):
        SplittingLayer(size=10, conditional_size=3, num_splits=5)
