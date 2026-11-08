
"""
Verify that the CNN-LSTM works with the prepared SGCC data.

Run from the project root:
    python scripts/test_cnn_lstm.py
"""

from pathlib import Path
import sys

import numpy as np
import torch

# Allow imports from the project root.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM


DATA_PATH = Path("data/processed/train.npz")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Run preprocessing first."
        )

    with np.load(DATA_PATH, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"].reshape(-1)

    if X.ndim != 2:
        raise ValueError(f"Expected 2D X, got {X.shape}")

    if len(X) != len(y):
        raise ValueError("X/y sample counts do not match.")

    if len(X) == 0:
        raise ValueError("Training data is empty.")

    if not np.isfinite(X).all():
        raise ValueError("Training features contain NaN or infinity.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected labels 0 and 1.")

    print("Dataset verification")
    print("--------------------")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Normal samples:", int(np.sum(y == 0)))
    print("Theft samples:", int(np.sum(y == 1)))

    # Use a small batch to test memory usage and tensor shapes.
    batch_size = min(8, len(X))
    batch_X = torch.from_numpy(
        np.asarray(X[:batch_size], dtype=np.float32)
    )
    batch_y = torch.from_numpy(
        np.asarray(y[:batch_size], dtype=np.float32)
    )

    model = CNNLSTM()
    model.train()

    # Forward pass
    logits = model(batch_X)

    assert logits.shape == (batch_size,)
    assert torch.isfinite(logits).all()

    # Initial loss and backward pass
    criterion = torch.nn.BCEWithLogitsLoss()
    loss = criterion(logits, batch_y)

    assert torch.isfinite(loss)

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert all(grad is not None for grad in gradients)
    assert all(torch.isfinite(grad).all() for grad in gradients)

    # Inference
    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(batch_X))

    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)

    print("\nModel verification")
    print("------------------")
    print("Input batch shape:", tuple(batch_X.shape))
    print("Logits shape:", tuple(logits.shape))
    print("Initial batch loss:", round(loss.item(), 6))
    print("First probabilities:", probabilities[:5].tolist())
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    print("\nCNN-LSTM FORWARD/BACKWARD TEST PASSED")


if __name__ == "__main__":
    main()
