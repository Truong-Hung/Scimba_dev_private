import pytest
import torch

import scimba_torch.neural_nets.coordinates_based_nets.mlp as mlp


@pytest.mark.parametrize("network", [mlp.GenericMLP, mlp.GenericMMLP])
@pytest.mark.parametrize("weights_norm_bool", [False, True])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_MLPforward(network, weights_norm_bool, last_layer_has_bias):
    # Create a simple MLP
    model = network(
        10,
        5,
        layer_sizes=[64, 128],
        weights_norm_bool=weights_norm_bool,
        last_layer_has_bias=last_layer_has_bias,
    )
    x = torch.randn(32, 10)  # batch of 32 samples, each with 10 features
    output = model(x)
    assert output.shape == (32, 5)  # Expect output shape (batch_size, out_size)


@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_MLPparameters_get(last_layer_has_bias):
    # Create a simple MMLP with normal weights
    model = mlp.GenericMLP(
        4,
        5,
        activation_type="tanh",
        layer_sizes=[2, 3],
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
        == 34 + 5 * last_layer_has_bias
    )
    assert (
        model.parameters(flag_scope="last_layer", flag_format="tensor").shape[0]
        == 15 + 5 * last_layer_has_bias
    )
    assert (
        model.parameters(flag_scope="except_last_layer", flag_format="tensor").shape[0]
        == 19
    )


def test_MLPparameters_set():
    # Create a simple MMLP with normal weights
    model = mlp.GenericMLP(
        4, 5, activation_type="tanh", layer_sizes=[2, 3], weights_norm_bool=False
    )

    model.set_parameters(torch.ones(39) * 1.2, flag_scope="all")
    params = model.parameters(flag_scope="all", flag_format="tensor")
    assert torch.allclose(params[4], torch.tensor(1.2))
    model.set_parameters(torch.ones(20) * 1.4, flag_scope="last_layer")
    params = model.parameters(flag_scope="last_layer", flag_format="tensor")
    assert torch.allclose(params[8], torch.tensor(1.4))
    model.set_parameters(torch.ones(19) * 1.6, flag_scope="except_last_layer")
    params = model.parameters(flag_scope="except_last_layer", flag_format="tensor")
    assert torch.allclose(params[6], torch.tensor(1.6))


def test_MMLPparameters_get():
    # Create a simple MMLP with normal weights
    model = mlp.GenericMMLP(
        4, 5, activation_type="tanh", layer_sizes=[2, 3], weights_norm_bool=False
    )
    assert len(model.parameters(flag_scope="all", flag_format="list")) == 10
    assert len(model.parameters(flag_scope="last_layer", flag_format="list")) == 2
    assert (
        len(model.parameters(flag_scope="except_last_layer", flag_format="list")) == 8
    )
    assert model.parameters(flag_scope="all", flag_format="tensor").shape[0] == 64
    assert (
        model.parameters(flag_scope="last_layer", flag_format="tensor").shape[0] == 20
    )
    assert (
        model.parameters(flag_scope="except_last_layer", flag_format="tensor").shape[0]
        == 44
    )


def test_MMLPparameters_set():
    # Create a simple MMLP with normal weights
    model = mlp.GenericMLP(
        4, 5, activation_type="tanh", layer_sizes=[2, 3], weights_norm_bool=False
    )

    model.set_parameters(torch.ones(64) * 1.2, flag_scope="all")
    params = model.parameters(flag_scope="all", flag_format="tensor")
    assert torch.allclose(params[4], torch.tensor(1.2))
    model.set_parameters(torch.ones(20) * 1.4, flag_scope="last_layer")
    params = model.parameters(flag_scope="last_layer", flag_format="tensor")
    assert torch.allclose(params[8], torch.tensor(1.4))
    model.set_parameters(torch.ones(44) * 1.6, flag_scope="except_last_layer")
    params = model.parameters(flag_scope="except_last_layer", flag_format="tensor")
    assert torch.allclose(params[6], torch.tensor(1.6))


@pytest.mark.parametrize("weights_norm_bool", [False, True])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_MLP_forward_and_expand(weights_norm_bool, last_layer_has_bias):
    # Test simple du forward
    model = mlp.GenericMLP(
        10,
        5,
        layer_sizes=[64, 128],
        weights_norm_bool=weights_norm_bool,
        last_layer_has_bias=last_layer_has_bias,
    )
    x = torch.randn(32, 10)
    output = model(x)
    assert output.shape == (32, 5)

    # Test du grossissement
    model.expand_hidden_layers([128, 256])
    output = model(x)
    assert output.shape == (32, 5)

    # Vérifie que les nouvelles couches ont bien la taille demandée
    assert model.hidden_layers[0].weight.shape == (128, 10)
    assert model.hidden_layers[1].weight.shape == (256, 128)
    assert model.output_layer.weight.shape[1] == 256


@pytest.mark.parametrize("weights_norm_bool", [False, True])
@pytest.mark.parametrize("last_layer_has_bias", [True])
def test_expand_MLP_preserves_outputs(weights_norm_bool, last_layer_has_bias):
    torch.manual_seed(0)  # Pour reproductibilité

    # Modèle original
    model = mlp.GenericMLP(
        10,
        5,
        activation_type="relu",
        layer_sizes=[12, 12],
        weights_norm_bool=weights_norm_bool,
        last_layer_has_bias=last_layer_has_bias,
    )
    x = torch.randn(64, 10)
    with torch.no_grad():
        original_output = model(x)

    # Expansion des couches
    model.expand_hidden_layers([24, 24])
    with torch.no_grad():
        expanded_output = model(x)

    # Comparaison des sorties
    error = torch.norm(original_output - expanded_output)
    print("Erreur entre prédictions :", error.item())
    assert error < 1e-6, f"Erreur trop grande après expansion : {error.item()}"


@pytest.mark.parametrize("weights_norm_bool", [False, True])
@pytest.mark.parametrize("last_layer_has_bias", [False, True])
def test_ModulationMLPforward(weights_norm_bool, last_layer_has_bias):
    # Create a modulation MLP
    model = mlp.GenericModulationMLP(
        x_size=5,
        y_size=2,
        out_size=3,
        layer_sizes=[2, 4],
        modulation_layer_sizes=[2, 3],
        weights_norm_bool=weights_norm_bool,
        last_layer_has_bias=last_layer_has_bias,
    )

    x = torch.randn(8, 5)  # batch of 8 samples with 5 features
    y = torch.randn(8, 2)  # batch of 8 samples with 2 modulation features

    output = model(torch.cat([x, y], dim=1))
    assert output.shape == (8, 3)  # Expect output shape (batch_size, out_size)


def test_ModulationMLP_modulation_effect():
    """Test that different y values produce different outputs for same x."""
    torch.manual_seed(42)

    model = mlp.GenericModulationMLP(
        x_size=5,
        y_size=2,
        out_size=3,
        layer_sizes=[2, 4],
        modulation_layer_sizes=[2, 3],
    )

    x = torch.randn(8, 5)
    y1 = torch.randn(8, 2)
    y2 = torch.randn(8, 2)

    with torch.no_grad():
        output1 = model(torch.cat([x, y1], dim=1))
        output2 = model(torch.cat([x, y2], dim=1))

    # Different y should produce different outputs for the same x
    assert not torch.allclose(output1, output2, atol=1e-5), (
        "Different modulation inputs should produce different outputs"
    )

    # Same y should produce same output for same x
    with torch.no_grad():
        output1_bis = model(torch.cat([x, y1], dim=1))

    assert torch.allclose(output1, output1_bis), (
        "Same inputs should produce same outputs"
    )


if __name__ == "__main__":
    # Test des fonctions paramétrées avec des valeurs explicites
    test_MLPforward(mlp.GenericMLP, False, False)
    test_MLPforward(mlp.GenericMLP, True, True)
    test_MLPforward(mlp.GenericMMLP, False, False)

    test_MLPparameters_get(False)
    test_MLPparameters_get(True)

    test_MLPparameters_set()
    test_MMLPparameters_get()
    test_MMLPparameters_set()

    test_MLP_forward_and_expand(False, False)
    test_MLP_forward_and_expand(True, True)

    test_expand_MLP_preserves_outputs(False, True)
    test_expand_MLP_preserves_outputs(True, True)

    test_ModulationMLPforward(False, False)
    test_ModulationMLPforward(True, True)

    test_ModulationMLP_modulation_effect()

    print("all the test are ok !!!!")
