import pytest
import torch

import scimba_torch.neural_nets.coordinates_based_nets.res_net as res_net


@pytest.mark.parametrize("weights_norm_bool", [False, True])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_ResNetforward(weights_norm_bool, last_layer_has_bias):
    # Create a simple ResNet without residual connections
    model = res_net.GenericResNet(
        10,
        5,
        layer_structure=[20, 6, [1, 3], [4, 6]],
        weights_norm_bool=weights_norm_bool,
        last_layer_has_bias=last_layer_has_bias,
    )
    x = torch.randn(32, 10)  # batch of 32 samples, each with 10 features
    output = model(x)
    assert output.shape == (32, 5)  # Expect output shape (batch_size, out_size)


@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_ResNetparameters_get(last_layer_has_bias):
    # Create a simple ResNet without residual connections and with normal weights
    model = res_net.GenericResNet(
        4,
        5,
        activation_type="tanh",
        layer_structure=[10, 2, [1, 2]],
        weights_norm_bool=False,
        last_layer_has_bias=last_layer_has_bias,
    )
    assert (
        len(model.parameters(flag_scope="all", flag_format="list"))
        == 5 + last_layer_has_bias
    )
    assert (
        len(model.parameters(flag_scope="last_layer", flag_format="list"))
        == 1 + last_layer_has_bias
    )
    assert (
        len(model.parameters(flag_scope="except_last_layer", flag_format="list")) == 4
    )
    assert (
        model.parameters(flag_scope="all", flag_format="tensor").shape[0]
        == 210 + 5 * last_layer_has_bias
    )
    assert (
        model.parameters(flag_scope="last_layer", flag_format="tensor").shape[0]
        == 50 + 5 * last_layer_has_bias
    )
    assert (
        model.parameters(flag_scope="except_last_layer", flag_format="tensor").shape[0]
        == 160
    )


def test_ResNetparameters_set():
    # Create a simple ResNet without residual connections and with normal weights
    model = res_net.GenericResNet(
        4,
        5,
        activation_type="tanh",
        layer_structure=[10, 2, [1, 2]],
        weights_norm_bool=False,
    )

    model.set_parameters(torch.ones(210) * 1.2, flag_scope="all")
    params = model.parameters(flag_scope="all", flag_format="tensor")
    assert torch.allclose(params[4], torch.tensor(1.2))
    model.set_parameters(torch.ones(50) * 1.4, flag_scope="last_layer")
    params = model.parameters(flag_scope="last_layer", flag_format="tensor")
    assert torch.allclose(params[8], torch.tensor(1.4))
    model.set_parameters(torch.ones(160) * 1.6, flag_scope="except_last_layer")
    params = model.parameters(flag_scope="except_last_layer", flag_format="tensor")
    assert torch.allclose(params[6], torch.tensor(1.6))


if __name__ == "__main__":
    test_ResNetforward()
    test_ResNetparameters_get()
    test_ResNetparameters_set()
    print("every test is ok !!!!")
