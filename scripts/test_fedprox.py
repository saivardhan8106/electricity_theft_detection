
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from federated.fedprox import (
    snapshot_global_parameters,
    fedprox_penalty
)


def main():
    model = nn.Linear(2, 1, bias=False)

    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0]]))

    global_parameters = snapshot_global_parameters(model)

    # At initialization, local and global parameters match.
    initial_penalty = fedprox_penalty(
        model, global_parameters, mu=0.1
    )

    assert torch.allclose(
        initial_penalty, torch.tensor(0.0)
    )

    # Simulate a local parameter update.
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 4.0]]))

    # Squared distance = (2-1)^2 + (4-2)^2 = 5
    # FedProx penalty = (0.1 / 2) * 5 = 0.25
    penalty = fedprox_penalty(
        model, global_parameters, mu=0.1
    )

    assert torch.allclose(
        penalty, torch.tensor(0.25), atol=1e-6
    )

    model.zero_grad()
    penalty.backward()

    # Gradient = mu * (w_local - w_global)
    expected_gradient = torch.tensor([[0.1, 0.2]])

    assert torch.allclose(
        model.weight.grad,
        expected_gradient,
        atol=1e-6,
    )

    # mu=0 should produce zero penalty.
    zero_penalty = fedprox_penalty(
        model, global_parameters, mu=0.0
    )

    assert zero_penalty.item() == 0.0

    print("Initial penalty: 0.0")
    print("Updated penalty:", penalty.item())
    print("Gradient:", model.weight.grad.tolist())
    print("\nALL FEDPROX TESTS PASSED")


if __name__ == "__main__":
    main()
