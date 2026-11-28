
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    roc_auc_score,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.predictions) as data:
        y = data["y_test"]
        scores = data["test_scores"]

    predicted = (scores >= args.threshold).astype(int)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y,
        predicted,
        labels=[0, 1],
        display_labels=["Normal", "Theft"],
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title("Electricity Theft Detection")
    fig.tight_layout()

    fig.savefig(
        args.output_dir / "confusion_matrix.png",
        dpi=300,
    )
    plt.close(fig)

    # Precision-recall curve
    fig, ax = plt.subplots(figsize=(7, 5))

    PrecisionRecallDisplay.from_predictions(
        y,
        scores,
        ax=ax,
        name="Model",
    )

    ap = average_precision_score(y, scores)

    ax.set_title(f"Precision–Recall Curve (AP={ap:.3f})")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        args.output_dir / "precision_recall.png",
        dpi=300,
    )
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(7, 5))

    RocCurveDisplay.from_predictions(
        y,
        scores,
        ax=ax,
        name="Model",
    )

    auc = roc_auc_score(y, scores)

    ax.plot([0, 1], [0, 1], "--", linewidth=1)
    ax.set_title(f"ROC Curve (AUC={auc:.3f})")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        args.output_dir / "roc_curve.png",
        dpi=300,
    )
    plt.close(fig)

    print("Detection plots generated successfully.")


if __name__ == "__main__":
    main()
