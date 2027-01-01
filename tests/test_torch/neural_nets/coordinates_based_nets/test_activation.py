"""
This file implements differents activation layers and adaptive activation layers.

All the activation functions take **kwargs for the initializer
to have the same signature for all activation functions
"""

import pytest
import torch

import scimba_torch.neural_nets.coordinates_based_nets.activation as ac


def test_AdaptativeTanh():
    model = ac.activation_function("adaptative_tanh", mu=0.0, sigma=0.1)
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape
    assert model.a.requires_grad  # check that a is a dynamic parameter


def test_Tanh():
    model = ac.activation_function("tanh")
    x = torch.tensor([100.0, -100.0, 0.0])
    output = model(x)
    expected_output = torch.tensor([1.0, -1.0, 0.0])
    torch.testing.assert_close(output, expected_output, rtol=1e-4, atol=1e-6)


def test_Sigmoid():
    model = ac.activation_function("sigmoid")
    x = torch.tensor([100.0, -100.0, 0.0])
    output = model(x)
    expected_output = torch.tensor([1.0, 0.0, 0.5])
    torch.testing.assert_close(output, expected_output, rtol=1e-4, atol=1e-6)


def test_Silu():
    model = ac.activation_function("silu")
    x = torch.tensor([-12.0, 12.0])
    output = model(x)
    expected_output = torch.tensor([0.0, 12.0])
    torch.testing.assert_close(output, expected_output, rtol=1e-3, atol=1e-4)


def test_Swish():
    model = ac.activation_function("swish")
    x = torch.tensor([-12.0, 12.0])
    output = model(x)
    expected_output = torch.tensor([0.0, 12.0])
    torch.testing.assert_close(output, expected_output, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("k", ["", "2", "2.5"])
def test_Relu(k):
    name = "relu" + k
    model = ac.activation_function(name)
    x = torch.tensor([1.0, -1.0, 0.0])
    expected_output = torch.tensor([1.0, 0.0, 0.0]) ** (float(k) if k else 1.0)
    torch.testing.assert_close(model(x), expected_output)


def test_Hat():
    model = ac.activation_function("hat")
    x = torch.tensor([1.0, -1.0, 0.0])
    expected_output = torch.tensor([0.0, 0.0, 1.0])
    torch.testing.assert_close(model(x), expected_output)


def test_Regularized_Hat():
    model = ac.activation_function("regularized_hat")
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


def test_Sine():
    model = ac.activation_function("sine", freq=2.0)
    x = torch.tensor([0.0, torch.pi / 4.0])
    expected_output = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(model(x), expected_output, rtol=1e-4, atol=1e-6)


def test_Cosine():
    model = ac.activation_function("cosine", freq=2.0)
    x = torch.tensor([0.0, torch.pi / 2.0])
    expected_output = torch.tensor([1.0, -1.0])
    torch.testing.assert_close(model(x), expected_output, rtol=1e-4, atol=1e-5)


def test_Heaviside():
    model = ac.activation_function("heaviside", k=100.0)
    x = torch.tensor([-1.0, 0.0, 1.0])
    expected_output = torch.tensor([0.0, 0.5, 1.0])
    res = torch.testing.assert_close(model(x), expected_output, rtol=1e-4, atol=1e-6)
    return res


def test_IsotropicRadial():
    m = torch.tensor([0.0, 0.0])
    model = ac.activation_function(
        "isotropic_radial", in_size=2, m=m, type_rbf="gaussian"
    )
    x = torch.tensor([[1.0, 1.0], [0.5, 0.5]])
    output = model(x)
    assert output.shape == (2, 1)


def test_AnisotropicRadial():
    m = torch.tensor([0.0, 0.0])
    model = ac.activation_function(
        "anisotropic_radial", in_size=2, m=m, type_rbf="gaussian"
    )
    x = torch.tensor([[1.0, 1.0], [0.5, 0.5]])
    output = model(x)
    assert output.shape == (2, 1)


def test_Rational():
    model = ac.activation_function("rational")
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


@pytest.mark.parametrize("id_name", [None, "none", "id", "identity"])
def test_Identity(id_name):
    model = ac.activation_function(id_name)
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


def test_Gabor():
    model = ac.activation_function("gabor")
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


def test_BesselJ0():
    model = ac.activation_function("bessel_j0")
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


def test_PolynomialBesselJ0():
    model = ac.activation_function("polynomial_bessel_j0")
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


def test_Sinc():
    model = ac.activation_function("sinc")
    x = torch.tensor([1.0, -1.0, 0.0])
    output = model(x)
    assert output.shape == x.shape


# Ajoutez des tests similaires pour les autres classes si nécessaire.

if __name__ == "__main__":
    test_AdaptativeTanh()
    test_Tanh()
    test_Cosine()
    test_Sine()
    test_Hat()
    test_Regularized_Hat()
    test_Sigmoid()
    test_Heaviside()
    test_AnisotropicRadial()
    test_IsotropicRadial()
    test_Rational()
    test_Silu()
    test_Swish()
