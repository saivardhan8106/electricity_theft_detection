
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from privacy.appfl_client import (
    apply_sgd_proximal_correction,
    snapshot_parameters,
)


def main():
    model = nn.Linear(2, 1, bias=False)

    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 4.0]]))

    # Global reference from the start of the round.
    global_parameters = {
        "weight": torch.tensor([[1.0, 2.0]])
    }

    pre_step = snapshot_parameters(model)

    # Simulated already-clipped-and-noised gradient.
    private_gradient = torch.tensor([[0.3, -0.2]])

    learning_rate = 0.1
    mu = 0.5

    with torch.no_grad():
        # DP-SGD classification update.
        model.weight.sub_(
            learning_rate * private_gradient
        )

    apply_sgd_proximal_correction(
        model=model,
        pre_step_parameters=pre_step,
        global_parameters=global_parameters,
        learning_rate=learning_rate,
        mu=mu,
    )

    # Direct combined-gradient reference.
    expected = pre_step["weight"] - learning_rate * (
        private_gradient
        + mu * (
            pre_step["weight"]
            - global_parameters["weight"]
        )
    )

    assert torch.allclose(
        model.weight, expected, atol=1e-7
    )

    print("Actual:", model.weight.detach().tolist())
    print("Expected:", expected.tolist())
    print("APP-FL PROXIMAL UPDATE TEST PASSED")


if __name__ == "__main__":
    main()
