import pytest
import torch

import scimba_torch.neural_nets.coordinates_based_nets.mlp as mlp


@pytest.mark.parametrize("weights_norm_bool", [False, True])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_GenericModulationMLP_forward(weights_norm_bool, last_layer_has_bias):
    """Test the forward pass of GenericModulationMLP."""
    # Create a GenericModulationMLP model
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[64, 64],
        modulation_layer_sizes=[16, 16],
        weights_norm_bool=weights_norm_bool,
        last_layer_has_bias=last_layer_has_bias,
    )

    batch_size = 32
    x = torch.randn(batch_size, 3)  # Main input
    y = torch.randn(batch_size, 2)  # Modulation input

    # Test forward pass
    output = model(x, y)
    assert output.shape == (
        batch_size,
        1,
    ), f"Expected output shape ({batch_size}, 1), got {output.shape}"


def test_GenericModulationMLP_forward_different_sizes():
    """Test GenericModulationMLP with different input/output sizes."""
    x_size = 5
    y_size = 3
    out_size = 4
    batch_size = 16

    model = mlp.GenericModulationMLP(
        x_size=x_size,
        y_size=y_size,
        out_size=out_size,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[8],
    )

    x = torch.randn(batch_size, x_size)
    y = torch.randn(batch_size, y_size)

    output = model(x, y)
    assert output.shape == (
        batch_size,
        out_size,
    ), f"Expected output shape ({batch_size}, {out_size}), got {output.shape}"


def test_GenericModulationMLP_with_last_layer():
    """Test the with_last_layer parameter."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[8],
    )

    batch_size = 10
    x = torch.randn(batch_size, 3)
    y = torch.randn(batch_size, 2)

    # Test with last layer
    output_with = model(x, y, with_last_layer=True)
    assert output_with.shape == (batch_size, 1)

    # Test without last layer (should return features from last hidden layer)
    output_without = model(x, y, with_last_layer=False)
    assert output_without.shape == (
        batch_size,
        32,
    ), f"Expected shape ({batch_size}, 32), got {output_without.shape}"


def test_GenericModulationMLP_gradient_flow():
    """Test that gradients flow through both x and y."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[16, 16],
        modulation_layer_sizes=[8],
    )

    x = torch.randn(5, 3, requires_grad=True)
    y = torch.randn(5, 2, requires_grad=True)

    output = model(x, y)
    loss = output.sum()
    loss.backward()

    # Check that gradients exist for both inputs
    assert x.grad is not None, "Gradients should flow through x"
    assert y.grad is not None, "Gradients should flow through y"
    assert not torch.all(x.grad == 0), "Gradients for x should be non-zero"
    assert not torch.all(y.grad == 0), "Gradients for y should be non-zero"


def test_GenericModulationMLP_modulation_effect():
    """Test that modulation actually affects the output."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[16],
    )

    x = torch.randn(10, 3)
    y1 = torch.randn(10, 2)
    y2 = torch.randn(10, 2)

    output1 = model(x, y1)
    output2 = model(x, y2)

    # Outputs should be different when modulation inputs differ
    assert not torch.allclose(output1, output2), (
        "Outputs should differ when modulation inputs differ"
    )


def test_GenericModulationMLP_activation_types():
    """Test different activation types."""
    for activation_type in ["tanh", "relu", "sin", "gelu"]:
        model = mlp.GenericModulationMLP(
            x_size=3,
            y_size=2,
            out_size=1,
            layer_sizes=[16, 16],
            modulation_layer_sizes=[8],
            activation_type=activation_type,
        )

        x = torch.randn(5, 3)
        y = torch.randn(5, 2)
        output = model(x, y)

        assert output.shape == (5, 1), (
            f"Activation {activation_type} failed: expected shape (5, 1), "
            f"got {output.shape}"
        )


def test_GenericModulationMLP_random_fact_weights():
    """Test with factorized weights."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[8],
        random_fact_weights_bool=True,
    )

    x = torch.randn(10, 3)
    y = torch.randn(10, 2)
    output = model(x, y)

    assert output.shape == (10, 1), f"Expected shape (10, 1), got {output.shape}"


def test_GenericModulationMLP_str_representation():
    """Test string representation of the model."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[8],
    )

    model_str = str(model)
    assert "GenericModulationMLP" in model_str
    assert "x_size=3" in model_str
    assert "y_size=2" in model_str


def test_GenericModulationMLP_parameters_count():
    """Test that the model has the expected number of parameters."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[16, 16],
        modulation_layer_sizes=[8],
        last_layer_has_bias=False,
    )

    # Count all parameters
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params > 0, "Model should have parameters"

    # Main pathway parameters
    # Layer 1: 3*16 (weights)
    # Layer 2: 16*16 (weights)
    # Output: 16*1 (weights)
    main_params = 3 * 16 + 16 * 16 + 16 * 1

    # Modulation networks for gamma (2 hidden layers)
    # Each layer: (2*8 + 8) + (8*16 + 16) = 24 + 144 = 168
    # Total for 2 layers: 168 * 2 = 336
    gamma_params = 168 * 2

    # Modulation networks for b (2 hidden layers)
    # Same as gamma: 336
    b_params = 168 * 2

    # Total expected: main_params + gamma_params + b_params = 320 + 336 + 336 = 992
    expected_total = main_params + gamma_params + b_params

    assert total_params == expected_total, (
        f"Expected {expected_total} parameters, got {total_params}"
    )


def test_GenericModulationMLP_batch_sizes():
    """Test with different batch sizes."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[8],
    )

    for batch_size in [1, 10, 100]:
        x = torch.randn(batch_size, 3)
        y = torch.randn(batch_size, 2)
        output = model(x, y)
        assert output.shape == (batch_size, 1), (
            f"Failed for batch_size={batch_size}: "
            f"expected shape ({batch_size}, 1), got {output.shape}"
        )


def test_GenericModulationMLP_single_layer():
    """Test with a single hidden layer."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32],  # Single hidden layer
        modulation_layer_sizes=[8],
    )

    x = torch.randn(10, 3)
    y = torch.randn(10, 2)
    output = model(x, y)

    assert output.shape == (10, 1), f"Expected shape (10, 1), got {output.shape}"


def test_GenericModulationMLP_deep_network():
    """Test with a deep network."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[64, 64, 64, 64, 64],  # 5 hidden layers
        modulation_layer_sizes=[16, 16],
    )

    x = torch.randn(10, 3)
    y = torch.randn(10, 2)
    output = model(x, y)

    assert output.shape == (10, 1), f"Expected shape (10, 1), got {output.shape}"


@pytest.mark.parametrize("activation_output", ["id", "tanh", "sigmoid", "softmax"])
def test_GenericModulationMLP_output_activations(activation_output):
    """Test different output activation functions."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[32, 32],
        modulation_layer_sizes=[8],
        activation_output=activation_output,
    )

    x = torch.randn(10, 3)
    y = torch.randn(10, 2)
    output = model(x, y)

    assert output.shape == (10, 1), (
        f"Output activation {activation_output} failed: "
        f"expected shape (10, 1), got {output.shape}"
    )

    # Check properties based on activation
    if activation_output == "sigmoid":
        assert torch.all((output >= 0) & (output <= 1)), (
            "Sigmoid output should be in [0, 1]"
        )
    elif activation_output == "softmax":
        # For single output, softmax should give 1
        assert torch.allclose(output, torch.ones_like(output)), (
            "Softmax with single output should give 1"
        )


def test_GenericModulationMLP_device_compatibility():
    """Test that the model works on different devices."""
    model = mlp.GenericModulationMLP(
        x_size=3,
        y_size=2,
        out_size=1,
        layer_sizes=[16, 16],
        modulation_layer_sizes=[8],
    )

    # Test on CPU
    x_cpu = torch.randn(5, 3)
    y_cpu = torch.randn(5, 2)
    output_cpu = model(x_cpu, y_cpu)
    assert output_cpu.shape == (5, 1)

    # Test on GPU if available
    if torch.cuda.is_available():
        model_gpu = model.cuda()
        x_gpu = torch.randn(5, 3).cuda()
        y_gpu = torch.randn(5, 2).cuda()
        output_gpu = model_gpu(x_gpu, y_gpu)
        assert output_gpu.shape == (5, 1)
        assert output_gpu.is_cuda
