# import pytest

# # TODO: Update SympNet implementation in symplectic_layers module
# pytest.skip("SympNet layer not yet fully implemented", allow_module_level=True)

# import torch
#
# from scimba_torch.neural_nets.structure_preserving_nets.symplectic_layers import (
#     SympNet,
# )
#
#
# def test_forward_output_shape():
#     """Test the forward pass to ensure the output has the correct shape."""
#     batch_size = 5
#     dim = 4
#     p_dim = 3
#     model = SympNet(dim, p_dim)
#
#     # Random test data
#     inputs = torch.randn(batch_size, dim + p_dim)
#     output = model(inputs)
#
#     # Output should have shape (batch_size, dim + p_dim)
#     assert output.shape == (5, 4)
#
#
# if __name__ == "__main__":
#     test_forward_output_shape()
#     print("all the test are ok !!!")
