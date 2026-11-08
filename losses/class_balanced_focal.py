
"""
Binary class-balanced focal loss for APP-FL.

Supports:
- Standard BCE
- Weighted BCE (separately through PyTorch)
- Focal loss
- Class-balanced focal loss

Inputs:
    logits: [batch_size]
    targets: [batch_size], values 0 or 1

Do not apply sigmoid to logits before calling this loss.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def compute_class_balanced_weights(
    labels,
    beta=0.9999,
    normalize=True,
):
    """
    Compute effective-number class weights.

    Returns:
        Tensor of shape [2]:
        [normal_class_weight, theft_class_weight]

    Both classes must be present in the population used
    to calculate these weights.
    """

    if not 0 <= beta < 1:
        raise ValueError("beta must be in [0, 1).")

    labels = np.asarray(labels).reshape(-1)

    if len(labels) == 0:
        raise ValueError("Cannot calculate weights from empty labels.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary: 0 or 1.")

    counts = np.bincount(
        labels.astype(np.int64),
        minlength=2,
    )

    if np.any(counts == 0):
        raise ValueError(
            "Both classes must be present when calculating "
            "class-balanced weights. For federated clients "
            "with a missing class, use weights calculated "
            "from the global training labels or a declared "
            "alternative weighting policy."
        )

    if beta == 0:
        weights = np.ones(2, dtype=np.float64)
    else:
        # Numerically stable evaluation of 1 - beta**n.
        denominator = -np.expm1(
            counts * np.log(beta)
        )
        weights = (1.0 - beta) / denominator

    if normalize:
        weights = 2.0 * weights / weights.sum()

    return torch.tensor(weights, dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    """
    Binary focal loss with optional class weights.

    gamma = 0 and class_weights = [1, 1]
        -> equivalent to unweighted BCEWithLogitsLoss.

    class_weights = effective-number weights
        -> class-balanced focal loss.
    """

    def __init__(
        self,
        class_weights=None,
        gamma=2.0,
        reduction="mean",
    ):
        super().__init__()

        if gamma < 0:
            raise ValueError("gamma must be non-negative.")

        if reduction not in ("mean", "sum", "none"):
            raise ValueError("Unsupported reduction.")

        if class_weights is None:
            class_weights = torch.ones(2, dtype=torch.float32)

        weights = torch.as_tensor(
            class_weights, dtype=torch.float32
        )

        if weights.shape != (2,):
            raise ValueError(
                "class_weights must contain exactly two values."
            )

        if not torch.isfinite(weights).all():
            raise ValueError("Class weights must be finite.")

        if (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(
                "Class weights must be non-negative "
                "with a positive total."
            )

        self.register_buffer("class_weights", weights)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits, targets):
        logits = logits.reshape(-1)
        targets = targets.reshape(-1).to(
            device=logits.device,
            dtype=logits.dtype,
        )

        if logits.shape != targets.shape:
            raise ValueError("Logits and targets shape mismatch.")

        if not torch.all((targets == 0) | (targets == 1)):
            raise ValueError("Targets must contain only 0 and 1.")

        # Stable BCE calculation from logits.
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        # p_t = exp(-BCE) is the probability of the true class.
        pt = torch.exp(-bce)

        focal_factor = (1.0 - pt).pow(self.gamma)

        sample_weights = self.class_weights[
            targets.long()
        ].to(dtype=logits.dtype)

        losses = sample_weights * focal_factor * bce

        if self.reduction == "mean":
            return losses.mean()

        if self.reduction == "sum":
            return losses.sum()

        return losses


def build_loss(
    loss_name,
    training_labels,
    beta=0.9999,
    gamma=2.0,
):
    """
    Construct a loss function for controlled experiments.

    loss_name:
        bce
        weighted_bce
        focal
        cb_focal
    """

    labels = np.asarray(training_labels).reshape(-1)

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Training labels must be binary.")

    counts = np.bincount(
        labels.astype(np.int64),
        minlength=2,
    )

    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()

    if loss_name == "weighted_bce":
        if np.any(counts == 0):
            raise ValueError(
                "Weighted BCE requires both classes "
                "for this weighting policy."
            )

        positive_weight = (
            float(counts[0]) / float(counts[1])
        )

        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight)
        )

    if loss_name == "focal":
        return ClassBalancedFocalLoss(
            class_weights=[1.0, 1.0],
            gamma=gamma,
        )

    if loss_name == "cb_focal":
        weights = compute_class_balanced_weights(
            labels, beta=beta
        )

        return ClassBalancedFocalLoss(
            class_weights=weights,
            gamma=gamma,
        )

    raise ValueError(
        f"Unknown loss '{loss_name}'. "
        "Choose bce, weighted_bce, focal, or cb_focal."
    )
