
"""
Single-client DP-SGD verification for APP-FL.

Run:
    python scripts/train_dp_client.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM
from privacy.dp_training import (
    make_private_client,
    train_private_epochs,
    privacy_report,
)


TRAIN_PATH = Path("data/processed/train.npz")
PARTITION_PATH = Path(
    "data/client_partitions/clients_5_alpha_0.5.json"
)

CLIENT_INDEX = 0
BATCH_SIZE = 32
EPOCHS = 2
NOISE_MULTIPLIER = 1.2
MAX_GRAD_NORM = 1.0


def main():
    torch.manual_seed(42)

    with np.load(TRAIN_PATH, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.float32).reshape(-1)

    with PARTITION_PATH.open() as file:
        partition = json.load(file)

    client = partition["clients"][CLIENT_INDEX]
    indices = np.asarray(
        client["train_indices"], dtype=np.int64
    )

    X_local = torch.from_numpy(
        np.ascontiguousarray(X[indices])
    )
    y_local = torch.from_numpy(
        np.ascontiguousarray(y[indices])
    )

    dataset = TensorDataset(X_local, y_local)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    model = CNNLSTM()

    (
        model,
        optimizer,
        private_loader,
        privacy_engine,
    ) = make_private_client(
        model=model,
        data_loader=loader,
        noise_multiplier=NOISE_MULTIPLIER,
        max_grad_norm=MAX_GRAD_NORM,
        accountant="rdp",
    )

    criterion = nn.BCEWithLogitsLoss()

    # Illustrative local delta policy.
    # Must be documented in the research methodology.
    delta = 1.0 / (len(dataset) ** 1.1)

    print("Client:", client["client_id"])
    print("Training consumers:", len(dataset))
    print("Noise multiplier:", NOISE_MULTIPLIER)
    print("Gradient clipping:", MAX_GRAD_NORM)

    for epoch in range(1, EPOCHS + 1):
        loss = train_private_epochs(
            model=model,
            optimizer=optimizer,
            data_loader=private_loader,
            criterion=criterion,
            epochs=1,
            max_physical_batch_size=8,
        )

        report = privacy_report(
            privacy_engine,
            delta=delta,
            client_id=client["client_id"],
        )

        print(
            f"Epoch {epoch} | "
            f"Loss={loss:.5f} | "
            f"Epsilon={report['epsilon']:.4f} | "
            f"Delta={delta:.2e}"
        )

    output_dir = Path("results/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    with (
        output_dir / "dp_single_client.json"
    ).open("w") as file:
        json.dump(report, file, indent=2)

    print("\nDP-SGD CLIENT TEST COMPLETED")


if __name__ == "__main__":
    main()
