
"""
Small CNN-LSTM training smoke test.

This is a functionality test, not a full experiment.
It trains on a small stratified subset of train.npz

Run:
    python scripts/smoke_train_cnn_lstm.py
"""

from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM


TRAIN_PATH = Path("data/processed/train.npz")
SEED = 42
BATCH_SIZE = 16
EPOCHS = 2
MAX_SAMPLES_PER_CLASS = 128


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    with np.load(TRAIN_PATH, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"].reshape(-1)

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Invalid training data dimensions.")

    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid features or labels.")

    selected = []

    for label in [0, 1]:
        indices = np.flatnonzero(y == label)

        if len(indices) == 0:
            raise ValueError(f"No samples available for class {label}.")

        count = min(MAX_SAMPLES_PER_CLASS, len(indices))

        selected.extend(
            rng.choice(indices, size=count, replace=False).tolist()
        )

    rng.shuffle(selected)

    subset_X = torch.from_numpy(
        np.asarray(X[selected], dtype=np.float32)
    )
    subset_y = torch.from_numpy(
        np.asarray(y[selected], dtype=np.float32)
    )

    dataset = TensorDataset(subset_X, subset_y)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    # CPU is the safest default for a compatibility smoke test.
    device = torch.device("cpu")

    model = CNNLSTM().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )
    criterion = torch.nn.BCEWithLogitsLoss()

    print("Device:", device)
    print("Subset size:", len(dataset))
    print("Epochs:", EPOCHS)

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss detected.")

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            total_samples += len(batch_y)

        mean_loss = total_loss / total_samples

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Mean training loss: {mean_loss:.6f}"
        )

    print("\nCNN-LSTM TRAINING SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
