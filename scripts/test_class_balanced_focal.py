
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from losses.class_balanced_focal import (
    ClassBalancedFocalLoss,
    compute_class_balanced_weights,
    build_loss,
)


def main():
    torch.manual_seed(42)

    # Illustrative imbalance: 950 normal, 50 theft.
    labels = np.array([0] * 950 + [1] * 50)

    weights = compute_class_balanced_weights(
        labels, beta=0.9999
    )

    print("Class-balanced weights:", weights.tolist())

    assert weights[1] > weights[0], (
        "The minority class should receive higher weight."
    )

    logits = torch.tensor(
        [2.0, -1.0, 0.5, -2.0],
        requires_grad=True,
    )
    targets = torch.tensor([1.0, 0.0, 1.0, 1.0])

    # Verify gamma=0 with unit weights matches BCE.
    focal_as_bce = ClassBalancedFocalLoss(
        class_weights=[1.0, 1.0],
        gamma=0.0,
    )

    expected = F.binary_cross_entropy_with_logits(
        logits, targets
    )
    actual = focal_as_bce(logits, targets)

    assert torch.allclose(
        actual, expected, atol=1e-7
    )

    # Verify all supported losses.
    for loss_name in [
        "bce",
        "weighted_bce",
        "focal",
        "cb_focal",
    ]:
        criterion = build_loss(
            loss_name,
            labels,
            beta=0.9999,
            gamma=2.0,
        )

        loss = criterion(logits, targets)

        assert torch.isfinite(loss)
        assert loss.item() >= 0

        print(f"{loss_name}: {loss.item():.6f}")

    # Verify backward propagation through CB-Focal.
    logits.grad = None

    criterion = build_loss("cb_focal", labels)
    loss = criterion(logits, targets)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    print("\nALL CLASS-IMBALANCE LOSS TESTS PASSED")


if __name__ == "__main__":
    main()
