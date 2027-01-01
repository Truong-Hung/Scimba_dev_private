import pytest
import torch

from scimba_torch.neural_nets.coordinates_based_nets.pirate_net import PirateNet


def test_res_net_structure():
    model = PirateNet(in_size=3, out_size=2, nb_block=2, nb_features=10)
    """Test if the Resnet model is correctly initialized with the expected structure."""
    assert isinstance(model.blocks, torch.nn.ModuleList)
    assert isinstance(model.output_layer, torch.nn.Linear)
    assert len(model.blocks) > 0


def test_forward_pass():
    """Test the forward pass of the Resnet model with a sample input."""
    model = PirateNet(in_size=3, out_size=2, nb_block=2, nb_features=10)
    inputs = torch.randn(5, 3)  # Batch of 5 samples, each with 3 features
    output = model(inputs)

    assert output.shape == (5, 2), "Output shape should match (batch_size, out_size)"
    assert torch.isfinite(output).all(), "Output should not contain NaN or inf values"


def test_forward_without_last_layer():
    """Test forward pass with 'with_last_layer=False'."""
    model = PirateNet(in_size=3, out_size=2, nb_block=2, nb_features=10)
    inputs = torch.randn(5, 3)
    output = model(inputs, with_last_layer=False)
    assert output.shape == (5, 20), "Output shape should match (batch_size, out_size)"


@pytest.mark.parametrize("last_layer_has_bias", [True, False])
def test_PirateNetparameters_get(last_layer_has_bias):
    """Test forward pass with 'with_last_layer=False'."""
    model = PirateNet(
        in_size=3,
        out_size=2,
        nb_blocks=1,
        nb_features=2,
        last_layer_has_bias=last_layer_has_bias,
    )
    model2 = PirateNet(
        in_size=3,
        out_size=2,
        nb_blocks=2,
        nb_features=2,
        last_layer_has_bias=last_layer_has_bias,
    )
    assert (
        len(model.parameters(flag_scope="all", flag_format="list"))
        == 13 + last_layer_has_bias
    )
    assert (
        len(model2.parameters(flag_scope="all", flag_format="list"))
        == 20 + last_layer_has_bias
    )


if __name__ == "__main__":
    test_res_net_structure()
    test_forward_pass()
    test_forward_without_last_layer()
    test_PirateNetparameters_get()
