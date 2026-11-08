
"""
FedProx proximal regularization.

L_total = L_classification
          + (mu / 2) * ||w_local - w_global||^2

The global parameters are frozen reference tensors
captured at the beginning of a communication round.
"""

import torch


def snapshot_global_parameters(model):
    """
    Capture the global model's trainable parameters.

    Returns a dictionary of detached parameter tensors.
    """
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def fedprox_penalty(model, global_parameters, mu):
    """
    Compute differentiable FedProx regularization.

    Args:
        model: Current local PyTorch model.
        global_parameters: Frozen parameter snapshot.
        mu: Non-negative proximal coefficient.

    Returns:
        Scalar tensor connected to local model parameters.
    """
    if mu < 0:
        raise ValueError("FedProx mu must be non-negative.")

    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    if parameters.keys() != global_parameters.keys():
        raise ValueError(
            "Local and global parameter names do not match."
        )

    first_parameter = next(iter(parameters.values()))

    penalty = first_parameter.new_zeros(())

    if mu == 0:
        return penalty

    for name, local_parameter in parameters.items():
        global_parameter = global_parameters[name]

        if local_parameter.shape != global_parameter.shape:
            raise ValueError(
                f"Parameter shape mismatch: {name}"
            )

        if local_parameter.device != global_parameter.device:
            raise ValueError(
                f"Parameter device mismatch: {name}"
            )

        difference = local_parameter - global_parameter
        penalty = penalty + difference.square().sum()

    return 0.5 * mu * penalty



@torch.no_grad()
def compute_client_drift(model, global_parameters):
    """L2 distance from the round's initial global model."""
    squared_distance = 0.0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        difference = parameter - global_parameters[name]
        squared_distance += difference.square().sum().item()

    return squared_distance ** 0.5
