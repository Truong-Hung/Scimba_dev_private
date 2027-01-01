import pytest
import torch

from scimba_torch.neural_nets.coordinates_based_nets.features import (
    FourierMLP,
    FourierResNet,
    MultiScaleFourierMLP,
    MultiScaleFourierResNet,
    PeriodicMLP,
    PeriodicResNet,
)

mlps = [FourierMLP, FourierResNet, PeriodicMLP, PeriodicResNet]
periodic_nets = [PeriodicMLP, PeriodicResNet]
multiscale_mlps = [MultiScaleFourierMLP, MultiScaleFourierResNet]


def setUp(mlp):
    """Méthode pour initialiser les objets de test avant chaque test."""
    in_size = 10
    out_size = 5
    bounds = torch.tensor([(0, 1)])
    model = mlp(in_size=in_size, out_size=out_size, nb_features=2, domain_bounds=bounds)
    return in_size, out_size, model


def setUpMultiScale(mlp):
    """Méthode pour initialiser les objets de test avant chaque test."""
    in_size = 10
    out_size = 5
    means = [0.0, 0.0]
    stds = [1.0, 10.0]
    bounds = torch.tensor([(0, 1)])
    model = mlp(
        in_size=in_size,
        out_size=out_size,
        nb_features=2,
        domain_bounds=bounds,
        means=means,
        stds=stds,
    )
    return in_size, out_size, model


@pytest.mark.parametrize("mlp", mlps)
def test_init(mlp):
    in_size = 10
    out_size = 5
    bounds = torch.tensor([(0, 1)])
    mlp(in_size=in_size, out_size=out_size, nb_features=2, domain_bounds=bounds)

    if mlp is PeriodicMLP:
        with pytest.raises(KeyError):
            mlp(in_size=in_size, out_size=out_size, nb_features=2)


@pytest.mark.parametrize("mlp", mlps)
def test_forward(mlp):
    """Teste si la méthode `forward` produit un tensor de taille correcte."""
    in_size, out_size, model = setUp(mlp)
    x = torch.randn(
        4, in_size
    )  # batch de 4 échantillons avec des entrées de taille `in_size`
    output = model(x)
    # Vérifier si la sortie a la bonne taille
    assert output.shape == (
        4,
        out_size,
    )  # La sortie devrait avoir la forme (batch_size, out_size)


@pytest.mark.parametrize("mlp", multiscale_mlps)
def test_forward_MultiScaleFourierMLP(mlp):
    """Teste si la méthode `forward` produit un tensor de taille correcte."""
    in_size, out_size, model = setUpMultiScale(mlp)
    x = torch.randn(
        4, in_size
    )  # batch de 4 échantillons avec des entrées de taille `in_size`
    output = model(x)
    # Vérifier si la sortie a la bonne taille
    assert output.shape == (
        4,
        out_size,
    )  # La sortie devrait avoir la forme (batch_size, out_size)


@pytest.mark.parametrize("mlp", mlps)
def test_re_init_features(mlp):
    """Ensure that the weights of EnhancedFeatureNet are reinitialized."""
    in_size, out_size, model = setUp(mlp)
    initial_weight = (
        model.features.layer.weight.clone()
    )  # Sauvegarde des poids avant réinitialisation
    model.re_init_features(mean=0.0, std=1.0)
    reinitialized_weight = model.features.layer.weight

    # Vérifier que les poids ont changé après réinitialisation
    assert not torch.allclose(initial_weight, reinitialized_weight)


@pytest.mark.parametrize("mlp", multiscale_mlps)
def test_re_init_features_MultiScaleFourierMLP(mlp):
    """Ensure that the weights of EnhancedFeatureNet are reinitialized."""
    in_size, out_size, model = setUpMultiScale(mlp)
    initial_weight = [
        (feat.layer.weight.clone())  # Sauvegarde des poids avant réinitialisation
        for feat in model.features
    ]
    model.re_init_features(means=[2.0, 2.0], stds=[1.0, 0.1])
    reinitialized_weight = [feat.layer.weight for feat in model.features]

    # Vérifier que les poids ont changé après réinitialisation
    assert all(
        not torch.allclose(initial_weight[i], reinitialized_weight[i])
        for i, _ in enumerate(model.features)
    )


@pytest.mark.parametrize("mlp", mlps)
def test_input_output_size(mlp):
    """Tests that the I/O size is correct after concatenating the features."""
    in_size, out_size, model = setUp(mlp)
    x = torch.randn(4, in_size)
    features = model.features.forward(x)
    # Vérifier que la taille après concaténation est correcte
    assert features.shape[1] == model.features.enhanced_dim

    inputs = torch.cat([x, features], axis=1)
    assert inputs.shape[1] == in_size + model.features.enhanced_dim

    # Vérifier que la sortie de `forward` a la forme correcte
    output = model.forward(x)
    assert output.shape[1] == out_size


@pytest.mark.parametrize("mlp", multiscale_mlps)
def test_input_output_size_MultiScaleFourierMLP(mlp):
    """Tests that the I/O size is correct after concatenating the features."""
    in_size, out_size, model = setUpMultiScale(mlp)
    x = torch.randn(4, in_size)
    features = [feat.forward(x) for feat in model.features]
    # Vérifier que la taille après concaténation est correcte
    assert all(
        features[i].shape[-1] == feat.enhanced_dim
        for i, feat in enumerate(model.features)
    )

    inputs = [torch.cat([x, feat], axis=1) for feat in features]
    assert all(
        inputs[i].shape[-1] == in_size + feat.enhanced_dim
        for i, feat in enumerate(model.features)
    )

    # Vérifier que la sortie de `forward` a la forme correcte
    outputs = [net.forward(inpt) for inpt, net in zip(inputs, model.nets)]
    assert all(outputs[i].shape[-1] == out_size for i, _ in enumerate(outputs))

    output = model.forward(x)
    assert output.shape[-1] == out_size


@pytest.mark.parametrize("mlp", periodic_nets)
def test_periodicity(mlp):
    """Tests whther the periodicity of the features is respected."""
    in_size, out_size, model = setUp(mlp)
    x = torch.linspace(0, 1, 2).reshape(-1, 1)
    features = model.features.forward(x)
    y0, y1 = features
    assert torch.allclose(y0, y1)


if __name__ == "__main__":
    for mlp in mlps:
        test_forward(mlp)
        test_re_init_features(mlp)
        test_input_output_size(mlp)
    test_periodicity()
