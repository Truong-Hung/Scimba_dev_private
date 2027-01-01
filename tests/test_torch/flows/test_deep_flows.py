import torch

from scimba_torch.flows.deep_flows import ContinuousFlowSpace, DiscreteFlowSpace
from scimba_torch.flows.discretization_based_flows import (
    NeuralFlow,
)
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP


def test_discrete_flow_forward_shape():
    """Make sure the forward pass of DiscreteFlowSpace has the correct shape."""
    batch_size = 5
    size = 4
    param_dim = 3
    model = DiscreteFlowSpace(
        size,
        param_dim,
        flow_type=NeuralFlow,
        net_type=GenericMLP,
        layer_sizes=[21] * 3,
        rollout=1,
    )

    # Random test data
    x = torch.randn(batch_size, size)
    mu = torch.randn(batch_size, param_dim)
    output = model.forward(x, mu)

    # Output should have shape (batch_size, size)
    assert output.shape == (x.shape[0], model.nb_unknowns)


def test_continuous_flow_forward_shape():
    """Make sure the forward pass of ContinuousFlowSpace has the correct shape."""
    batch_size = 5
    size = 4
    param_dim = 3
    model = ContinuousFlowSpace(
        size,
        param_dim,
        flow_type=NeuralFlow,
        net_type=GenericMLP,
        layer_sizes=[21] * 3,
    )

    # Random test data
    t = torch.randn(batch_size, 1)  # Time tensor
    x = torch.randn(batch_size, size)  # State tensor
    mu = torch.randn(batch_size, param_dim)  # Parameters tensor
    output = model.forward(t, x, mu)

    # Output should have shape (batch_size, size)
    assert output.shape == (t.shape[0], model.nb_unknowns)


if __name__ == "__main__":
    test_discrete_flow_forward_shape()
    test_continuous_flow_forward_shape()
    print("all the test are ok !!")
