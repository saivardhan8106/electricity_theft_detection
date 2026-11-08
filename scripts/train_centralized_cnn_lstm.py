
from pathlib import Path
import json
import random
import sys
import time

import numpy as np
import torch

from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.cnn_lstm import CNNLSTM
from losses.class_balanced_focal import build_loss


SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.001

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("results/models")
METRIC_DIR = Path("results/metrics")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(name):
    with np.load(DATA_DIR / f"{name}.npz", allow_pickle=False) as data:
        X = torch.tensor(data["X"], dtype=torch.float32)
        y = torch.tensor(data["y"].reshape(-1), dtype=torch.float32)

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"Invalid shapes in {name}.")

    if not torch.isfinite(X).all():
        raise ValueError(f"Non-finite features in {name}.")

    if not torch.isin(y, torch.tensor([0.0, 1.0])).all():
        raise ValueError(f"Invalid labels in {name}.")

    return TensorDataset(X, y)


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    all_scores = []
    all_labels = []

    for X, y in loader:
        X = X.to(device)

        logits = model(X)
        scores = torch.sigmoid(logits)

        all_scores.extend(scores.cpu().numpy())
        all_labels.extend(y.numpy())

    return np.asarray(all_labels), np.asarray(all_scores)


def select_threshold(y_true, scores):
    thresholds = np.linspace(0.05, 0.95, 181)

    f1_values = [
        f1_score(y_true, scores >= t, zero_division=0)
        for t in thresholds
    ]

    return float(thresholds[int(np.argmax(f1_values))])


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "pr_auc_average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "roc_auc": (
            float(roc_auc_score(y_true, scores))
            if len(np.unique(y_true)) == 2 else None
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "threshold": threshold,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main():
    set_seed(SEED)

    # CPU is reliable for the initial baseline.
    # MPS can be tested later on supported Apple Silicon Macs.
    device = torch.device("cpu")
    print("Using device:", device)

    train_data = load_data("train")
    val_data = load_data("validation")
    test_data = load_data("test")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = CNNLSTM().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    
    # Use training labels only to calculate class weights.
    
    training_labels = train_data.tensors[1].numpy()
    LOSS_NAME = "cb_focal"
    criterion = build_loss(
        loss_name=LOSS_NAME,
        training_labels=training_labels,
        beta=0.9999,
        gamma=2.0,
    ).to(device)

    best_pr_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []

    model_path = MODEL_DIR / f"centralized_cnn_lstm_{LOSS_NAME}.pt"
    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)
            loss = criterion(logits, y)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            total_samples += len(y)

        train_loss = total_loss / total_samples

        val_y, val_scores = predict_scores(
            model, val_loader, device
        )

        val_pr_auc = float(
            average_precision_score(val_y, val_scores)
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_pr_auc": val_pr_auc,
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss={train_loss:.5f} | "
            f"Val PR-AUC={val_pr_auc:.5f}"
        )

        if val_pr_auc > best_pr_auc + 1e-5:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            patience_counter = 0

            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    training_seconds = time.perf_counter() - start

    # Restore best model selected by validation PR-AUC.
    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True,
        )
    )

    val_y, val_scores = predict_scores(model, val_loader, device)
    threshold = select_threshold(val_y, val_scores)

    test_y, test_scores = predict_scores(model, test_loader, device)

    metrics = calculate_metrics(
        test_y, test_scores, threshold
    )

    metrics.update({
        "model": "centralized_cnn_lstm",
        "best_epoch": best_epoch,
        "best_validation_pr_auc": best_pr_auc,
        "training_seconds": round(training_seconds, 2),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "loss": LOSS_NAME,
        "beta": 0.9999,
        "gamma": 2.0,
    })

    with (
        METRIC_DIR / f"centralized_cnn_lstm_{LOSS_NAME}_test.json"
    ).open("w") as file:
        json.dump(metrics, file, indent=2)

    with (
        METRIC_DIR / f"centralized_cnn_lstm_{LOSS_NAME}_history.json"
    ).open("w") as file:
        json.dump(history, file, indent=2)

    print("\nCentralized CNN-LSTM completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Validation PR-AUC: {best_pr_auc:.4f}")
    print(
        f"Test PR-AUC: "
        f"{metrics['pr_auc_average_precision']:.4f}"
    )
    print(f"Test Recall: {metrics['recall']:.4f}")
    print(f"Test F1: {metrics['f1']:.4f}")
    print(f"Test MCC: {metrics['mcc']:.4f}")
    print(f"Test FPR: {metrics['false_positive_rate']:.4f}")


if __name__ == "__main__":
    main()
