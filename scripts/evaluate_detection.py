
#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from opacus.validators import ModuleValidator

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from models.cnn_lstm import CNNLSTM
from evaluation.detection_metrics import (
    evaluate_detection,
    select_threshold,
    get_curves,
)


def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64).reshape(-1)

    if len(X) != len(y):
        raise ValueError("Feature and label counts differ.")

    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite features in {path}")

    return X, y


def make_model(dp_compatible=False):
    model = CNNLSTM()

    if dp_compatible:
        model = ModuleValidator.fix(model)
        ModuleValidator.validate(model, strict=True)

    return model


@torch.no_grad()
def predict_probabilities(model, X, batch_size=32):
    model.eval()

    dataset = TensorDataset(
        torch.from_numpy(X)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    predictions = []

    for (batch,) in loader:
        logits = model(batch)
        probabilities = torch.sigmoid(logits)

        predictions.append(
            probabilities.cpu().numpy().reshape(-1)
        )

    return np.concatenate(predictions)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-name",
        required=True,
    )

    parser.add_argument(
        "--dp-compatible",
        action="store_true",
    )

    parser.add_argument(
        "--threshold-policy",
        choices=["max_f1", "recall_at_fpr"],
        default="max_f1",
    )

    parser.add_argument(
        "--max-fpr",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/evaluation"),
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    X_val, y_val = load_dataset(
        Path("data/processed/validation.npz")
    )

    X_test, y_test = load_dataset(
        Path("data/processed/test.npz")
    )

    model = make_model(
        dp_compatible=args.dp_compatible
    )

    state = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)

    val_scores = predict_probabilities(
        model, X_val
    )

    threshold = select_threshold(
        y_val,
        val_scores,
        policy=args.threshold_policy,
        max_fpr=args.max_fpr,
    )

    val_metrics = evaluate_detection(
        y_val, val_scores, threshold
    )

    test_scores = predict_probabilities(
        model, X_test
    )

    test_metrics = evaluate_detection(
        y_test, test_scores, threshold
    )

    output_dir = args.output_dir / args.model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "predictions.npz",
        y_validation=y_val,
        validation_scores=val_scores,
        y_test=y_test,
        test_scores=test_scores,
    )

    report = {
        "model": args.model_name,
        "checkpoint": str(args.checkpoint),
        "threshold_policy": args.threshold_policy,
        "selected_threshold": threshold,
        "validation": val_metrics,
        "test": test_metrics,
    }

    with (output_dir / "report.json").open("w") as file:
        json.dump(report, file, indent=2)

    print("\nModel:", args.model_name)
    print("Selected threshold:", threshold)

    print("\nTEST METRICS")
    for key in [
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "mcc",
        "false_positive_rate",
        "balanced_accuracy",
    ]:
        print(f"{key}: {test_metrics[key]}")

    print(
        "\nConfusion matrix:",
        test_metrics["confusion_matrix"]
    )

    print("\nSaved evaluation to:", output_dir)


if __name__ == "__main__":
    main()