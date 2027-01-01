import pytest
import torch

import scimba_torch.neural_nets.coordinates_based_nets.discontinuous_mlp as dmlp


def test_dmlp_forward():
    # Define the model
    model = dmlp.DiscontinuousMLP(
        10,
        5,
        activation_type="tanh",
        activation_output="id",
        layer_sizes=[30, 30, 30],
        layer_type=[False, True, False],
    )

    # Create a random input tensor
    x = torch.randn(8, 10)  # 8 samples, 10 features
    # Forward pass
    output = model(x)
    # Check output shape (it should be [8, 5] based on the out_size)
    output.shape == (8, 5)


@pytest.mark.parametrize("last_layer_has_bias", [True, False])
def test_DMLPparameters_get(last_layer_has_bias):
    # Create a simple MMLP without residual connections and with normal weights
    model = dmlp.DiscontinuousMLP(
        2,
        3,
        activation_type="tanh",
        activation_output="id",
        layer_sizes=[2, 3, 2],
        layer_type=[False, True, False],
        last_layer_has_bias=last_layer_has_bias,
    )
    print(len(model.parameters(flag_scope="all", flag_format="list")))
    print(len(model.parameters(flag_scope="last_layer", flag_format="list")))
    assert (
        len(model.parameters(flag_scope="all", flag_format="list"))
        == 10 + last_layer_has_bias
    )
    assert (
        len(model.parameters(flag_scope="last_layer", flag_format="list"))
        == 1 + last_layer_has_bias
    )
    assert (
        len(model.parameters(flag_scope="except_last_layer", flag_format="list")) == 9
    )


if __name__ == "__main__":
    test_dmlp_forward()
    test_DMLPparameters_get()
    print("all the tests are ok !!")
