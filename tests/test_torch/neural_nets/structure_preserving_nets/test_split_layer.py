"""Unit tests for SplittingLayer class."""

import pytest
import torch

from scimba_torch.neural_nets.structure_preserving_nets.split_layer import (
    SplittingLayer,
)


@pytest.fixture
def setup_split_layer_2():
    """Fixture for SplittingLayer with 2 splits."""
    size = 10
    conditional_size = 3
    num_splits = 2
    layer = SplittingLayer(
        size=size, conditional_size=conditional_size, num_splits=num_splits
    )
    return layer, size, conditional_size, num_splits


@pytest.fixture
def setup_split_layer_3():
    """Fixture for SplittingLayer with 3 splits."""
    size = 10
    conditional_size = 3
    num_splits = 3
    layer = SplittingLayer(
        size=size, conditional_size=conditional_size, num_splits=num_splits
    )
    return layer, size, conditional_size, num_splits


class TestSplittingLayer:
    """Test suite for SplittingLayer class."""

    def test_initialization_2_splits(self, setup_split_layer_2):
        """Test initialization with 2 splits."""
        layer, size, conditional_size, num_splits = setup_split_layer_2

        assert layer.num_splits == 2
        assert sum(layer.split_sizes) == size
        assert len(layer.split_sizes) == 2

    def test_initialization_3_splits(self, setup_split_layer_3):
        """Test initialization with 3 splits."""
        layer, size, conditional_size, num_splits = setup_split_layer_3

        assert layer.num_splits == 3
        assert sum(layer.split_sizes) == size
        assert len(layer.split_sizes) == 3

    def test_invalid_num_splits(self):
        """Test that invalid num_splits raises ValueError."""
        with pytest.raises(ValueError, match="num_splits must be 2, 3, or 4"):
            SplittingLayer(size=10, conditional_size=3, num_splits=5)

    def test_split_output_shapes(self, setup_split_layer_2):
        """Test that split produces correct shapes."""
        layer, size, conditional_size, num_splits = setup_split_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)

        split_parts = layer.split(y)

        assert len(split_parts) == num_splits
        assert all(part.shape[0] == batch_size for part in split_parts)
        assert sum(part.shape[1] for part in split_parts) == size

    def test_split_3_parts_shapes(self, setup_split_layer_3):
        """Test split with 3 parts."""
        layer, size, conditional_size, num_splits = setup_split_layer_3

        batch_size = 5
        y = torch.randn(batch_size, size)

        split_parts = layer.split(y)

        assert len(split_parts) == 3
        # For size=10, splits should be [3, 3, 4]
        assert split_parts[0].shape == (batch_size, 3)
        assert split_parts[1].shape == (batch_size, 3)
        assert split_parts[2].shape == (batch_size, 4)

    def test_unsplit_reconstructs_input(self, setup_split_layer_2):
        """Test that unsplit reconstructs the original tensor."""
        layer, size, conditional_size, num_splits = setup_split_layer_2

        batch_size = 5
        y = torch.randn(batch_size, size)

        # Split and unsplit
        split_parts = layer.split(y)
        reconstructed = layer.unsplit(split_parts)

        assert reconstructed.shape == y.shape
        assert torch.allclose(reconstructed, y)

    def test_split_unsplit_invertibility(self, setup_split_layer_3):
        """Test that split and unsplit are inverse operations."""
        layer, size, conditional_size, num_splits = setup_split_layer_3

        batch_size = 8
        y = torch.randn(batch_size, size)

        # Split then unsplit
        split_parts = layer.split(y)
        reconstructed = layer.unsplit(split_parts)

        assert torch.allclose(reconstructed, y)

    @pytest.mark.parametrize(
        "size,num_splits,expected_sizes",
        [
            (10, 2, [5, 5]),
            (10, 3, [3, 3, 4]),
            (10, 4, [2, 2, 2, 4]),
            (12, 3, [4, 4, 4]),
            (11, 2, [5, 6]),
        ],
    )
    def test_split_sizes_calculation(self, size, num_splits, expected_sizes):
        """Test that split sizes are calculated correctly with remainders."""
        layer = SplittingLayer(size=size, conditional_size=0, num_splits=num_splits)

        assert layer.split_sizes == expected_sizes
        assert sum(layer.split_sizes) == size

    @pytest.mark.parametrize("batch_size", [1, 5, 10, 20])
    def test_different_batch_sizes(self, batch_size):
        """Test SplittingLayer with different batch sizes."""
        size = 12
        layer = SplittingLayer(size=size, conditional_size=0, num_splits=3)

        y = torch.randn(batch_size, size)
        split_parts = layer.split(y)
        reconstructed = layer.unsplit(split_parts)

        assert reconstructed.shape == (batch_size, size)
        assert torch.allclose(reconstructed, y)

    def test_split_preserves_values(self):
        """Test that split preserves the actual values."""
        layer = SplittingLayer(size=9, conditional_size=0, num_splits=3)

        # Create a tensor with known values
        y = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

        split_parts = layer.split(y)

        # Should split into [0,1,2], [3,4,5], [6,7,8]
        assert torch.allclose(split_parts[0], torch.tensor([[0.0, 1.0, 2.0]]))
        assert torch.allclose(split_parts[1], torch.tensor([[3.0, 4.0, 5.0]]))
        assert torch.allclose(split_parts[2], torch.tensor([[6.0, 7.0, 8.0]]))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
