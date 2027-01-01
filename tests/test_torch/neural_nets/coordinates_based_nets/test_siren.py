import torch

import scimba_torch.neural_nets.coordinates_based_nets.siren as siren


# Example usage with ResNet enabled
def test_SirenNet():
    model = siren.SirenNet(2, 3, layer_sizes=[20, 20, 20], use_res_net=True)
    x = torch.tensor([[1.0, 1.0], [2.0, -1.0], [2.3, 1.0]])
    output = model(x)
    assert output.shape == (3, 3)
